// SPDX-License-Identifier: Apache-2.0
#include "decode_routes.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
namespace InklingKV {
namespace es = sycl::ext::intel::esimd;
using es::simd;
template <int N> ESIMD_INLINE int count_mask(es::simd_mask<N> mask) {
  simd<int, N> values = 0;
  values.merge(1, mask);
  return es::reduce<int>(values, std::plus<>());
}
class XeDecodeRouter;
void sort_decode_routes(sycl::queue &queue, DecodeRoutes args, bool normalize) {
  queue.submit([&](sycl::handler &h) {
    h.parallel_for<XeDecodeRouter>(
        sycl::nd_range<1>(32, 32), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          // Each of the 32 workers first handles one token, then four experts.
          // Inactive entries sort after padded routes, which sort after real
          // experts.
          constexpr int padded_expert = 128, inactive_expert = 129;
          constexpr int routes_slm = 0, tiles_slm = 256 * sizeof(int);
          es::slm_init<tiles_slm + 32 * 4>();
          int token = it.get_local_linear_id();
          simd<int, 8> chosen = inactive_expert;
          if (token < args.num_tokens) {
            auto logits = es::block_load<float, 128>(args.logits + token * 128);
            auto score = 1.f / (1.f + es::exp(-logits)) +
                         es::block_load<float, 128>(args.bias);
            simd<int, 128> experts(0, 1);
            auto nan = score != score;
            bool has_nan = count_mask<128>(nan) != 0;
            es::simd_mask<128> live = 1;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              simd<float, 128> ranked = score;
              ranked.merge(__builtin_inff(), score != score);
              ranked.merge(-__builtin_inff(), !live);
              float best = es::hmax<float>(ranked);
              auto candidates = experts;
              auto eligible = live && (ranked == best);
              if (has_nan && count_mask<128>(live && nan) != 0)
                eligible = live && nan;
              candidates.merge(128, !eligible);
              int winner = es::hmin<int>(candidates);
              live[winner] = 0;
              chosen[i] = winner;
            }
            es::block_store<int, 8>(args.ids + 8 * token, chosen);
            if (args.padding && args.padding[token])
              chosen = padded_expert;
          }
          es::slm_block_store<int, 8>(routes_slm + token * 8 * 4, chosen);
          es::barrier();
          auto all = es::slm_block_load<int, 256>(routes_slm);
          simd<int, 256> index(0, 1);
          simd<int, 4> counts, starts, tiles;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            int expert = token * 4 + i;
            counts[i] = count_mask<256>(all == expert);
            starts[i] = count_mask<256>(all < expert);
            tiles[i] = (counts[i] + 7) / 8;
          }
          es::slm_block_store<int, 1>(
              tiles_slm + token * 4,
              simd<int, 1>(es::reduce<int>(tiles, std::plus<>())));
          es::block_store<int, 4>(args.counts + token * 4, counts);
          if (token < args.num_tokens) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
              int expert = chosen[i], route = token * 8 + i;
              // Stable order makes each route reproducible, including padding.
              int rank = count_mask<256>((all < expert) ||
                                         ((all == expert) && (index < route)));
              args.order[rank] = route;
              args.inverse[route] = rank;
            }
          }
          es::barrier();
          // Prefix-sum the per-worker tile counts before writing direct-map
          // descriptors.
          auto blocks = es::slm_block_load<int, 32>(tiles_slm);
          simd<int, 32> lane(0, 1);
          if (token == 31)
            args.descriptors[0] = es::reduce<int>(blocks, std::plus<>());
          blocks.merge(0, lane >= token);
          int tile_offset = es::reduce<int>(blocks, std::plus<>());
#pragma unroll
          for (int i = 0; i < 4; i++) {
            int expert = token * 4 + i;
            for (int j = 0; j < tiles[i]; j++) {
              simd<int, 4> desc;
              desc[0] = expert;
              desc[1] = starts[i];
              desc[2] = counts[i];
              desc[3] = j;
              es::block_store<int, 4>(args.descriptors + 1 + tile_offset * 4,
                                      desc);
              tile_offset++;
            }
          }
        });
  });
  if (normalize) {
    // Match the release GEMV router's scalar libm calls and addition order.
    // The oneDNN router retains its own ATen normalization in Python.
    queue.parallel_for<class DecodeRouteWeights>(
        sycl::range<1>(args.num_tokens), [=](sycl::id<1> id) {
          const int token = id[0];
          float logs[8], exp_weights[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float x = args.logits[token * 128 + args.ids[token * 8 + i]];
            logs[i] = x >= 0.f ? -sycl::log1p(sycl::exp(-x))
                               : x - sycl::log1p(sycl::exp(x));
          }
          float mx = logs[0];
#pragma unroll
          for (int i = 1; i < 8; i++)
            mx = sycl::fmax(mx, logs[i]);
          float denom = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            exp_weights[i] = sycl::exp(logs[i] - mx);
            denom += exp_weights[i];
          }
          const float inv = args.scale / denom;
#pragma unroll
          for (int i = 0; i < 8; i++)
            args.weights[token * 8 + i] = exp_weights[i] * inv;
        });
  }
}
} // namespace InklingKV

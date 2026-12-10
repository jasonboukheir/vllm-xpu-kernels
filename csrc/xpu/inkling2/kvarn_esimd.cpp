// SPDX-License-Identifier: Apache-2.0
#include "kvarn_esimd.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace InklingKV {
namespace es = sycl::ext::intel::esimd;
using bf = sycl::ext::oneapi::bfloat16;
using es::simd;

// A Stockham butterfly sends sums to the low half and differences to the
// high half. Seven passes restore natural Sylvester order. Unit-stride
// outputs keep the butterflies in SIMD instructions on Xe2.
ESIMD_INLINE simd<float, 128> rotate(simd<float, 128> v) {
#pragma unroll
  for (int level = 0; level < 7; ++level) {
    simd<float, 64> even = v.template select<64, 2>(0).read();
    simd<float, 64> odd = v.template select<64, 2>(1).read();
    v.template select<64, 1>(0) = even + odd;
    v.template select<64, 1>(64) = even - odd;
  }
  return v * 0.08838834764831844f;
}
template <int N> ESIMD_INLINE simd<float, N> load_half(const std::uint8_t *p) {
  auto x = es::block_load<std::uint16_t, N>(
      reinterpret_cast<const std::uint16_t *>(p));
  simd<sycl::half, N> h = x.template bit_cast_view<sycl::half>();
  return simd<float, N>(h);
}
// A transformed D16 block load pairs adjacent rows in each register dword.
// Form both BF16 lanes by inserting the compact codes as mantissa bits:
// B = 1 + code / (1 << Bits). Q and P absorb the denominator and subtract
// the biased dot product's constant contribution once per page.
template <int Bits>
ESIMD_INLINE simd<bf, 256> code_fragment(simd<std::uint32_t, 8 * Bits> packed) {
  constexpr int codes = 16 / Bits;
  constexpr std::uint32_t lane_mask = ((1U << Bits) - 1) * 0x00010001U;
  simd<std::uint32_t, 128> expanded =
      packed.template replicate_vs_w_hs<8 * Bits, 1, codes, 0>(0);
  const simd<std::uint32_t, 128> lane(0, 1);
  auto shift = (lane & (codes - 1)) * Bits;
  simd<std::uint32_t, 128> values =
      (((expanded >> shift) & lane_mask) << (7 - Bits)) | 0x3f803f80U;
  return values.template bit_cast_view<bf>().read();
}
template <int Bits> class VerifyPages;
template <int Bits> void verify(sycl::queue &queue, PackedVerify a) {
  const int blocks = (a.max_query * 3 + 7) / 8;
  const int size = a.batch * 8 * a.splits * blocks;
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<256>};
  queue.submit([&](sycl::handler &h) {
    h.parallel_for<VerifyPages<Bits>>(
        sycl::nd_range<1>(sycl::range<1>(size), sycl::range<1>(1)), props,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          int i = item.get_global_linear_id(), tile = i % blocks;
          i /= blocks;
          int split = i % a.splits;
          i /= a.splits;
          int kv = i % 8, req = i / 8;
          int qstart = a.cu[req], qlen = a.cu[req + 1] - qstart;
          int owner = a.owners[req];
          int seq = owner < 0 || (a.dense_key && owner >= a.dense_slots)
                        ? 0
                        : a.lengths[req];
          int past = seq - qlen;
          int pages = past > 0 ? past / 128 : 0;
          int relbase = ((seq + 127) / 128) * 128 - 1280;
          if (tile * 8 >= qlen * 3 || qstart < 0 || qlen > a.max_query ||
              qstart + qlen > a.tokens || pages > a.table_cols)
            return;
          int first = pages * split / a.splits,
              last = pages * (split + 1) / a.splits;
          int tail_tiles = a.dense_key ? (seq - pages * 128 + 15) / 16 : 0;
          bool has_tail = split < tail_tiles;
          if (first == last && !has_tail) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              int row = tile * 8 + r;
              if (row < qlen * 3) {
                auto slot =
                    (std::int64_t(split) * a.tokens + qstart + row / 3) * 24 +
                    kv * 3 + row % 3;
                a.lse[slot] = -__builtin_inff();
              }
            }
            return;
          }
          simd<bf, 1024> qrot = 0;
          auto qm = qrot.template bit_cast_view<bf, 8, 128>();
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            int row = tile * 8 + r;
            if (row < qlen * 3 && first < last) {
              int t = qstart + row / 3, head = kv * 3 + row % 3;
              auto raw = es::block_load<std::uint16_t, 128>(
                  a.query + t * a.q_stride + head * a.q_head_stride);
              simd<bf, 128> q = raw.template bit_cast_view<bf>();
              qm.row(r) = simd<bf, 128>(rotate(simd<float, 128>(q)));
            }
          }
          simd<float, 1024> acc = 0;
          auto am = acc.template bit_cast_view<float, 8, 128>();
          simd<float, 8> maximum = -__builtin_inff(), denom = 0;
          // Contiguous logical ranges promote reuse of all per-page metadata.
          for (int pg = first; pg < last; ++pg) {
            int phys = a.table[req * a.table_stride + pg];
            if (phys < 0 || phys >= a.physical_pages)
              continue;
            auto rec = a.packed + std::int64_t(phys) * a.page_stride +
                       kv * a.head_stride;
            auto value = rec + 8960;
            constexpr int vpitch = 128 * Bits / 8;
            constexpr int vm = 8960 + 128 * vpitch;
            int next_id =
                pg + 1 < last ? a.table[req * a.table_stride + pg + 1] : -1;
            const auto *next = (next_id >= 0 && next_id < a.physical_pages)
                                   ? a.packed +
                                         std::int64_t(next_id) * a.page_stride +
                                         kv * a.head_stride
                                   : nullptr;
            const auto hints =
                es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                               es::cache_hint_L2<es::cache_hint::cached>};
            if (next) {
              es::prefetch_2d<std::uint32_t, 16, 12>(
                  reinterpret_cast<const std::uint32_t *>(next + 8192),
                  63, 11, 63, 0, 0, hints);
            }
            auto kc = load_half<128>(rec + 8192);
            auto kz = load_half<128>(rec + 8448);
            // Fold the separable page scales into Q and P. A hardware tile
            // covers sixteen rows by the full packed width, reused by eight
            // DPAS instructions. Keep only one page's softmax state live.
            simd<bf, 1024> scaled_query;
            auto qa = scaled_query.template bit_cast_view<bf, 8, 128>();
            simd<float, 8> key_zero;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              simd<float, 128> qrow(qm.row(r).read());
              simd<bf, 128> folded(qrow * kc * 16.0f);
              qa.row(r) = folded;
              key_zero[r] = es::reduce<float>(
                  qrow * kz - simd<float, 128>(folded), std::plus<>());
            }
            simd<float, 1024> logits = 0;
            auto score = logits.template bit_cast_view<float, 8, 128>();
#pragma nounroll
            for (int d = 0; d < 128; d += 16) {
              if (d < 112 || next)
                es::prefetch_2d<std::uint32_t, 16, 16>(
                    reinterpret_cast<const std::uint32_t *>(d < 112 ? rec
                                                                    : next),
                    63, 127, 63, 0, (d + 16) % 128, hints);
              simd<bf, 128> query_tile =
                  qa.template select<8, 1, 16, 1>(0, d).read();
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                // Each of the four hardware blocks is already one contiguous
                // VNNI B fragment for sixteen output columns.
                auto block = es::load_2d<std::uint16_t, 4, 16, 4, false, true>(
                    reinterpret_cast<const std::uint16_t *>(rec), 63, 127, 63,
                    half * 16, d);
                auto panel =
                    block.template bit_cast_view<std::uint32_t, 4, 32>();
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                  auto c =
                      score.template select<8, 1, 16, 1>(0, half * 64 + n * 16);
                  c = es::xmx::dpas<8, 8, float>(
                      c.read(), code_fragment<4>(panel.row(n).read()),
                      query_tile);
                }
              }
            }
            auto kr = load_half<128>(rec + 8704);
            auto vr = load_half<128>(rec + vm + 256);
            auto vz = load_half<128>(rec + vm + 512);
            simd<bf, 1024> weights;
            auto wm = weights.template bit_cast_view<bf, 8, 128>();
            simd<float, 8> value_zero;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              int row = tile * 8 + r, pos = past + row / 3;
              int k0 = pg * 128;
              simd<float, 128> s =
                  (score.row(r).read() + float(key_zero[r])) * kr * a.scale;
              if (row < 3 * qlen && pos - k0 - 127 < 1024) {
                int t = qstart + row / 3, head = kv * 3 + row % 3;
                auto raw = es::block_load<std::uint16_t, 128>(
                    a.relative + t * a.rel_stride + head * 1280 + k0 - relbase);
                simd<bf, 128> bias = raw.template bit_cast_view<bf>();
                simd<float, 128> add(bias);
                simd<int, 128> distance(pos - k0, -1);
                add.merge(0.0f, distance >= 1024);
                s += add;
              }
              s *= 1.4426950408889634f;
              float m = es::hmax<float>(s), old = maximum[r];
              m = m > old ? m : old;
              float alpha = es::exp2(old - m);
              simd<float, 128> w = es::exp2(s - m);
              am.row(r) = am.row(r).read() * alpha;
              denom[r] =
                  float(denom[r]) * alpha + es::reduce<float>(w, std::plus<>());
              maximum[r] = m;
              simd<bf, 128> folded(w * vr * float(1 << Bits));
              wm.row(r) = folded;
              value_zero[r] = es::reduce<float>(
                  w * vz - simd<float, 128>(folded), std::plus<>());
            }
#pragma nounroll
            for (int half = 0; half < 2; ++half) {
              simd<float, 512> page_value = 0;
              auto pv = page_value.template bit_cast_view<float, 8, 64>();
#pragma nounroll
              for (int tok = 0; tok < 128; tok += 16) {
                constexpr int width = vpitch / 8;
                if (tok < 112 || next)
                  es::prefetch_2d<std::uint32_t, width, 16>(
                      reinterpret_cast<const std::uint32_t *>(tok < 112 ? value : next + 8960),
                      vpitch - 1, 127, vpitch - 1, half * width, (tok + 16) % 128, hints);
                simd<bf, 128> p = wm.template select<8, 1, 16, 1>(0, tok).read();
                auto block = es::load_2d<std::uint16_t, Bits, 16, 4, false, true>(
                    reinterpret_cast<const std::uint16_t *>(value),
                    vpitch - 1, 127, vpitch - 1, half * 4 * Bits, tok);
                auto panel = block.template bit_cast_view<std::uint32_t, 4, 8 * Bits>();
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                  auto c = pv.template select<8, 1, 16, 1>(0, n * 16);
                  c = es::xmx::dpas<8, 8, float>(
                      c.read(), code_fragment<Bits>(panel.row(n).read()), p);
                }
              }
              auto vc = load_half<64>(rec + vm + half * 128);
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                auto dst = am.row(r).template select<64, 1>(half * 64);
                dst = dst.read() + (pv.row(r).read() + float(value_zero[r])) * vc;
              }
            }
          }
          if (has_tail) {
            // Mix compact and staging values in the original (unrotated) frame.
            simd<bf, 1024> dense_query = 0;
            auto dq = dense_query.template bit_cast_view<bf, 8, 128>();
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              int row = tile * 8 + r;
              if (row >= qlen * 3)
                continue;
              int t = qstart + row / 3, head = kv * 3 + row % 3;
              auto raw = es::block_load<std::uint16_t, 128>(
                  a.query + t * a.q_stride + head * a.q_head_stride);
              dq.row(r) = raw.template bit_cast_view<bf>().read();
              if (float(denom[r]) > 0) {
                am.row(r) = rotate(am.row(r).read());
              }
            }
            for (int work = split; work < tail_tiles; work += a.splits) {
              int k0 = pages * 128 + work * 16;
              int y = k0 % 128;
              auto offset = std::int64_t(owner * a.ring_pages +
                                         (k0 / 128) % a.ring_pages) *
                                a.dense_block_stride +
                            kv * a.dense_head_stride;
              auto key = a.dense_key + offset, value = a.dense_value + offset;
              int pitch = int(a.dense_token_stride * 2) - 1;
              simd<float, 128> scores = 0;
#pragma unroll
              for (int d = 0; d < 128; d += 16) {
                // Each D32 is two adjacent head dimensions. Transposition
                // produces exactly the BF16 pairs DPAS needs for QK.
                auto packed_key = es::load_2d<std::uint32_t, 8, 16, 1, true>(
                    reinterpret_cast<const std::uint32_t *>(key), 255, 127,
                    pitch, d / 2, y);
                simd<bf, 256> b =
                    packed_key.template bit_cast_view<bf>().read();
                simd<bf, 128> query_tile =
                    dq.template select<8, 1, 16, 1>(0, d).read();
                scores = es::xmx::dpas<8, 8, float>(scores, b, query_tile);
              }
              auto sm = scores.template bit_cast_view<float, 8, 16>();
              simd<bf, 128> weights = 0;
              auto wm = weights.template bit_cast_view<bf, 8, 16>();
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                int row = tile * 8 + r;
                if (row >= qlen * 3)
                  continue;
                int t = qstart + row / 3, head = kv * 3 + row % 3;
                int pos = past + row / 3;
                auto raw = es::block_load<std::uint16_t, 16>(
                    a.relative + t * a.rel_stride + head * 1280 + k0 - relbase);
                simd<bf, 16> bias = raw.template bit_cast_view<bf>().read();
                simd<float, 16> score =
                    (sm.row(r).read() * a.scale + simd<float, 16>(bias)) *
                    1.4426950408889634f;
                simd<int, 16> position(k0, 1);
                score.merge(-__builtin_inff(), position > pos);
                float old = maximum[r], m = es::hmax<float>(score);
                m = m > old ? m : old;
                float safe = m == -__builtin_inff() ? 0.0f : m;
                float alpha = es::exp2(old - safe);
                simd<float, 16> w = es::exp2(score - safe);
                am.row(r) = am.row(r).read() * alpha;
                denom[r] = float(denom[r]) * alpha +
                           es::reduce<float>(w, std::plus<>());
                maximum[r] = m;
                wm.row(r) = simd<bf, 16>(w);
              }
#pragma unroll
              for (int d = 0; d < 128; d += 16) {
                auto raw = es::load_2d<std::uint16_t, 16, 16, 1, false, true>(
                    value, 255, 127, pitch, d, y);
                if (k0 + 16 > seq) {
                  // Inactive V lanes can contain NaNs. Clear the physical
                  // rows inside this final tile before multiplying by zero.
                  const simd<int, 256> i(0, 1);
                  raw.merge(std::uint16_t(0),
                            k0 + (i / 32) * 2 + (i & 1) >= seq);
                }
                simd<bf, 256> v = raw.template bit_cast_view<bf>().read();
                auto c = am.template select<8, 1, 16, 1>(0, d);
                c = es::xmx::dpas<8, 8, float>(c.read(), v, weights);
              }
            }
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            int row = tile * 8 + r;
            if (row >= qlen * 3)
              continue;
            int t = qstart + row / 3, head = kv * 3 + row % 3;
            auto slot = (std::int64_t(split) * a.tokens + t) * 24 + head;
            float sum = denom[r];
            if (sum > 0) {
              simd<float, 128> value = am.row(r).read();
              if (!has_tail)
                value = rotate(value);
              auto result = value / sum;
              es::block_store<float, 128>(a.out + slot * 128, result);
              a.lse[slot] = float(maximum[r]) + es::log2(sum);
            } else {
              a.lse[slot] = -__builtin_inff();
            }
          }
        });
  });
}
void launch(sycl::queue &queue, PackedVerify args) {
  if (args.bits == 2)
    verify<2>(queue, args);
  else
    verify<4>(queue, args);
}
} // namespace InklingKV

namespace InklingKV {
template <int Bits> class GatherKernel;
template <int Bits> void gather_impl(sycl::queue &q, GatherPages a) {
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<256>};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<GatherKernel<Bits>>(
        sycl::nd_range<1>(sycl::range<1>(a.count * 8 * 2 * 16),
                          sycl::range<1>(1)),
        props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          int i = item.get_global_linear_id(), tok = (i % 16) * 8;
          i /= 16;
          bool value = i % 2;
          i /= 2;
          int head = i % 8, local = i / 8, page = a.start + local;
          auto dest = (value ? a.value : a.key) + local * a.out_page +
                      head * a.out_head + tok * a.out_token;
          if (page >= a.sealed) {
            int owner = a.owners[a.row];
            auto source =
                a.stage +
                std::int64_t(owner >= 0 && owner < a.stage_slots ? owner : 0) *
                    a.stage_slot +
                (page % a.ring) * a.stage_page + head * a.stage_head +
                (value ? 128 : 0) + tok * a.stage_token;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              simd<std::uint16_t, 128> x = 0;
              if (owner >= 0 && owner < a.stage_slots &&
                  page * 128 + tok + r < a.seq)
                x = es::block_load<std::uint16_t, 128>(source +
                                                       r * a.stage_token);
              es::block_store<std::uint16_t, 128>(dest + r * a.out_token, x);
            }
            return;
          }
          int phys = a.table[a.row * a.table_stride + page];
          if (phys < 0 || phys >= a.physical_pages) {
            simd<std::uint16_t, 128> zero = 0;
            for (int r = 0; r < 8; ++r)
              es::block_store<std::uint16_t, 128>(dest + r * a.out_token, zero);
            return;
          }
          const auto *rec = a.packed + std::int64_t(phys) * a.page_stride +
                            head * a.head_stride;
          constexpr int values_per_worker = 8;
          if (value) {
            constexpr int pitch = 128 * Bits / 8, vm = 8960 + pitch * 128;
            auto words =
                es::load_2d<std::uint32_t, pitch / 4, values_per_worker>(
                    reinterpret_cast<const std::uint32_t *>(rec + 8960),
                    pitch - 1, 127, pitch - 1, 0, tok);
            auto payload =
                words.template bit_cast_view<std::uint8_t, values_per_worker,
                                             pitch>();
            auto scale = load_half<values_per_worker>(rec + vm + 256 + 2 * tok);
            auto zero = load_half<values_per_worker>(rec + vm + 512 + 2 * tok);
            auto channel = load_half<128>(rec + vm);
#pragma unroll
            for (int r = 0; r < values_per_worker; ++r) {
              simd<std::uint8_t, 128> codes;
              if constexpr (Bits == 4) {
                simd<std::uint16_t, 64> raw(payload.row(r).read());
                simd<std::uint16_t, 64> expanded =
                    (raw & 15) | ((raw & 240) << 4);
                codes = expanded.template bit_cast_view<std::uint8_t>();
              } else {
                simd<std::uint32_t, 32> raw(payload.row(r).read());
                simd<std::uint32_t, 32> expanded =
                    (raw & 3) | ((raw & 12) << 6) | ((raw & 48) << 12) |
                    ((raw & 192) << 18);
                codes = expanded.template bit_cast_view<std::uint8_t>();
              }
              simd<bf, 128> out(rotate(
                  (simd<float, 128>(codes) * float(scale[r]) + float(zero[r])) *
                  channel));
              es::block_store<std::uint16_t, 128>(
                  dest + r * a.out_token,
                  out.template bit_cast_view<std::uint16_t>().read());
            }
          } else {
            // Each dword is eight adjacent token nibbles. A vertical stripe
            // across dimensions supplies all eight rows without a transpose.
            simd<std::uint32_t, 128> words;
#pragma unroll
            for (int d = 0; d < 128; d += 32)
              words.template select<32, 1>(d) =
                  es::load_2d<std::uint32_t, 1, 32>(
                      reinterpret_cast<const std::uint32_t *>(rec), 63, 127, 63,
                      tok / 8, d);
            auto scale = load_half<128>(rec + 8192),
                 zero = load_half<128>(rec + 8448);
            auto row = load_half<values_per_worker>(rec + 8704 + 2 * tok);
#pragma unroll
            for (int r = 0; r < values_per_worker; ++r) {
              simd<float, 128> codes((words >> (4 * r)) & 15);
              simd<bf, 128> out(rotate((codes * scale + zero) * float(row[r])));
              es::block_store<std::uint16_t, 128>(
                  dest + r * a.out_token,
                  out.template bit_cast_view<std::uint16_t>().read());
            }
          }
        });
  });
}
void gather(sycl::queue &q, GatherPages a) {
  if (a.bits == 2)
    gather_impl<2>(q, a);
  else
    gather_impl<4>(q, a);
}

template <class T> ESIMD_INLINE T fp8_vmin(T a, T b) { return a < b ? a : b; }
template <class T> ESIMD_INLINE T fp8_vmax(T a, T b) { return a > b ? a : b; }

template <int N> ESIMD_INLINE simd<std::uint16_t, N> fp8_expand(simd<std::uint16_t, N> x) {
  simd<std::uint16_t, N> a = x & 127;
  simd<std::uint16_t, N> normal = (a << 4) + (120u << 7);
  simd<bf, N> sub = simd<float, N>(a) * (1.0f / 512.0f);
  normal.merge(sub.template bit_cast_view<std::uint16_t>().read(), a < 8);
  normal.merge(0x7fc0, a == 127);
  return normal | ((x & 128) << 8);
}

template <bool BFloatCache>
ESIMD_INLINE simd<std::uint32_t, 128> load_attention_key(
    const std::uint8_t *ptr, int pitch, int d, int y) {
  if constexpr (BFloatCache) {
    return es::load_2d<std::uint32_t, 8, 16, 1, true>(
        reinterpret_cast<const std::uint32_t *>(ptr), 255, 127, pitch, d / 2, y);
  } else {
    auto words = es::load_2d<std::uint32_t, 4, 16, 1, true>(
        reinterpret_cast<const std::uint32_t *>(ptr), 127, 127, pitch, d / 4, y);
    auto src = words.template bit_cast_view<std::uint16_t, 4, 32>();
    simd<std::uint16_t, 128> raw;
    auto pairs = raw.template bit_cast_view<std::uint16_t, 8, 16>();
    pairs.template select<4, 2, 16, 1>(0, 0) = src.template select<4, 1, 16, 2>(0, 0).read();
    pairs.template select<4, 2, 16, 1>(1, 0) = src.template select<4, 1, 16, 2>(0, 1).read();
    simd<std::uint32_t, 128> left = fp8_expand<128>(raw & 255);
    simd<std::uint32_t, 128> right = fp8_expand<128>(raw >> 8);
    return left | (right << 16);
  }
}

template <bool BFloatCache>
ESIMD_INLINE simd<std::uint32_t, 128> load_attention_value(
    const std::uint8_t *ptr, int pitch, int d, int y, int start, int seq) {
  if constexpr (BFloatCache) {
    auto words = es::load_2d<std::uint16_t, 16, 16, 1, false, true>(
        reinterpret_cast<const std::uint16_t *>(ptr), 255, 127, pitch, d, y);
    // The VNNI layout pairs adjacent token rows for each of 16 channels.
    simd<int, 256> lane(0, 1);
    words.merge(std::uint16_t(0), start + 2 * (lane / 32) + lane % 2 >= seq);
    return words.template bit_cast_view<std::uint32_t>().read();
  } else {
    auto raw = es::load_2d<std::uint8_t, 16, 16>(ptr, 127, 127, pitch, d, y);
    simd<int, 256> idx(0, 1);
    raw.merge(std::uint8_t(0), start + idx / 16 >= seq);
    auto rm = raw.template bit_cast_view<std::uint8_t, 16, 16>();
    simd<std::uint32_t, 128> l = fp8_expand<128>(simd<std::uint16_t, 128>(rm.template select<8, 2, 16, 1>(0, 0).read()));
    simd<std::uint32_t, 128> h = fp8_expand<128>(simd<std::uint16_t, 128>(rm.template select<8, 2, 16, 1>(1, 0).read()));
    return l | (h << 16);
  }
}

template <bool Draft, bool Prefill, int N> class XeFP8Attention;
class XeBF16DraftAttention;

template <bool Draft, bool Prefill, int N, bool BFloatCache = false>
void run_fp8_attention(sycl::queue &q, FP8Attention a) {
  int tiles = (a.max_q * 3 + 7) / 8;
  auto prop = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<256>};
  q.submit([&](sycl::handler &h) {
    using Kernel = std::conditional_t<BFloatCache, XeBF16DraftAttention, XeFP8Attention<Draft, Prefill, N>>;
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(a.batch * 8 * tiles * a.splits, 1), prop,
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          int i = it.get_global_linear_id(), split = i % a.splits;
          i /= a.splits;
          int tile = i % tiles;
          i /= tiles;
          int kv = i % 8, req = i / 8;
          int qs = a.cu[req], ql = a.cu[req + 1] - qs;
          int seq = a.lengths[req], past = seq - ql;
          if (tile * 8 >= ql * 3) return;
          simd<bf, 1024> qr = 0;
          auto qm = qr.template bit_cast_view<bf, 8, 128>();
#pragma unroll
          for (int r = 0; r < 8; r++) {
            int row = 8 * tile + r, t = qs + row / 3, hq = 3 * kv + row % 3;
            if (row < ql * 3) {
              auto v = es::block_load<std::uint16_t, 128>(a.query + t * a.q_pitch + hq * a.h_pitch);
              qm.row(r) = v.template bit_cast_view<bf>().read();
            }
          }
          simd<float, 1024> acc = 0;
          auto am = acc.template bit_cast_view<float, 8, 128>();
          simd<float, 8> mx = -__builtin_inff(), den = 0;
          int lo = 0;
          if constexpr (Draft) {
            if (a.window > 0) lo = fp8_vmax(0, seq - a.window) / N;
          } else {
            if (a.window > 0) lo = fp8_vmax(0, past + tile * 8 / 3 - (a.window - 1)) / N;
          }
          int hi = (Draft ? seq : fp8_vmin(seq, past + (tile * 8 + 7) / 3 + 1)) + N - 1;
          hi /= N;
          for (int kblk = lo + split; kblk < hi; kblk += a.splits) {
            int base = kblk * N;
            constexpr int element_bytes = BFloatCache ? 2 : 1;
            int pitch = int(a.token_pitch * element_bytes) - 1;
            int phys = a.table[req * a.table_pitch + base / 128];
            std::int64_t addr = (std::int64_t(phys) * a.page_pitch + kv * a.kv_pitch) * element_bytes;
            simd<float, 8 * N> scores;
            auto all = scores.template bit_cast_view<float, 8, N>();
#pragma nounroll
            for (int offset = 0; offset < N; offset += 16) {
              int y = (base + offset) % 128;
              simd<float, 128> dots = 0;
#pragma unroll
              for (int d = 0; d < 128; d += 16) {
                auto b = load_attention_key<BFloatCache>(a.key + addr, pitch, d, y);
                simd<bf, 128> qa = qm.template select<8, 1, 16, 1>(0, d).read();
                dots = es::xmx::dpas<8, 8, float>(dots, b.template bit_cast_view<bf>().read(), qa);
              }
              all.template select<8, 1, 16, 1>(0, offset) = dots.template bit_cast_view<float, 8, 16>().read();
            }
            simd<bf, 8 * N> weights = 0;
            auto wm = weights.template bit_cast_view<bf, 8, N>();
#pragma unroll
            for (int r = 0; r < 8; r++) {
              int row = 8 * tile + r, tok = row / 3, head = 3 * kv + row % 3;
              int pos = Draft ? seq - 1 : past + tok;
              if (row >= ql * 3) continue;
              simd<int, N> keys(base, 1);
              simd<float, N> s = all.row(r).read() * a.scale_log2e;
              if constexpr (Draft) {
                if (a.window > 0) s.merge(-__builtin_inff(), keys < seq - a.window);
              } else {
                int tile_end = fp8_vmin((tok / 128 + 1) * 128, ql);
                int rb = ((past + tile_end + 127) / 128) * 128 - 1280;
                if (base >= rb && base + N <= rb + 1280) {
                  auto v = es::block_load<std::uint16_t, N>(
                      a.relative + (qs + tok) * a.rel_pitch + head * 1280 + base - rb);
                  simd<float, N> rel = simd<float, N>(v.template bit_cast_view<bf>().read()) * 1.4426950408889634f;
                  rel.merge(0.f, pos - keys >= 1024);
                  s += rel;
                }
                if (a.window > 0) s.merge(-__builtin_inff(), pos - keys >= a.window);
              }
              s.merge(-__builtin_inff(), keys > pos);
              float m = fp8_vmax(float(mx[r]), es::hmax<float>(s));
              float safe = m == -__builtin_inff() ? 0.f : m;
              float alpha = es::exp2(float(mx[r]) - safe);
              auto w = es::exp2(s - safe);
              den[r] = float(den[r]) * alpha + es::reduce<float>(w, std::plus<>());
              mx[r] = m;
              am.row(r) = am.row(r).read() * alpha;
              wm.row(r) = simd<bf, N>(w);
            }
#pragma nounroll
            for (int offset = 0; offset < N; offset += 16) {
              int start = base + offset;
              int y = start % 128;
              simd<bf, 128> wt = wm.template select<8, 1, 16, 1>(0, offset).read();
#pragma unroll
              for (int d = 0; d < 128; d += 16) {
                auto bits = load_attention_value<BFloatCache>(a.value + addr, pitch, d, y, start, seq);
                auto c = am.template select<8, 1, 16, 1>(0, d);
                c = es::xmx::dpas<8, 8, float>(c.read(), bits.template bit_cast_view<bf>().read(), wt);
              }
            }
          }
#pragma unroll
          for (int r = 0; r < 8; r++) {
            int row = 8 * tile + r, t = qs + row / 3, head = 3 * kv + row % 3;
            if (row >= ql * 3) continue;
            int slot = (split * a.tokens + t) * 24 + head;
            float z = den[r], lse = z > 0 ? float(mx[r]) + es::log2(z) : -__builtin_inff();
            simd<float, 128> o = am.row(r).read() * (1.f / (z > 0 ? z : 1.f));
            if (Prefill || a.splits > 1) {
              es::block_store<float, 128>(a.partial + slot * 128, o);
              a.lse[Prefill ? head * a.tokens + t : slot] = Prefill ? lse * 0.6931471805599453f : lse;
            } else if (t >= a.num_actual_tokens) {
              es::block_store<std::uint16_t, 128>(a.output + slot * 128, simd<std::uint16_t, 128>(0));
            } else if constexpr (Draft) {
              simd<bf, 128> v = o;
              es::block_store<std::uint16_t, 128>(a.output + slot * 128, v.template bit_cast_view<std::uint16_t>().read());
            } else {
              auto g = es::block_load<std::uint16_t, 128>(a.gate + t * a.gate_pitch + head * 128);
              simd<std::uint16_t, 1> sink = a.sink[t * a.sink_pitch + head];
              simd<float, 1> sk = sink.template bit_cast_view<bf>().read();
              o *= 1.f / (1.f + es::exp2(simd<float, 128>(g.template bit_cast_view<bf>().read()) * -1.4426950408889634f));
              o *= 1.f / (1.f + es::exp2(float(sk[0]) * 1.4426950408889634f - lse));
              simd<bf, 128> v = o;
              es::block_store<std::uint16_t, 128>(a.output + slot * 128, v.template bit_cast_view<std::uint16_t>().read());
            }
          }
        });
  });
}

void fp8_attention(sycl::queue &q, FP8Attention a, int mode) {
  if (mode == 0)
    run_fp8_attention<false, false, 32>(q, a);
  else if (mode == 1)
    run_fp8_attention<false, true, 64>(q, a);
  else if (mode == 2)
    run_fp8_attention<true, false, 32>(q, a);
  else
    run_fp8_attention<true, false, 64, true>(q, a);
}
} // namespace InklingKV

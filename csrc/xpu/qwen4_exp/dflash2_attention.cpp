// SPDX-License-Identifier: Apache-2.0
// Qwen4 DFlash2 specialization of Inkling's XeBF16DraftAttention (21775fd).
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#include <torch/library.h>
namespace {
namespace es = sycl::ext::intel::esimd;
using es::simd;
using bf = sycl::ext::oneapi::bfloat16;
using u16 = std::uint16_t;
constexpr int D = 128, GQA = 8, Heads = 16, Window = 2048;
class QwenDraftAttention;
class QwenDraftReduce;
void draft_attention(const at::Tensor &query, const at::Tensor &key,
                     const at::Tensor &value, const at::Tensor &starts,
                     const at::Tensor &lengths, const at::Tensor &table,
                     at::Tensor output, double scale, int64_t splits) {
  TORCH_CHECK(query.dim() == 3 && query.size(1) == Heads &&
              query.size(2) == D && query.stride(2) == 1 &&
              output.sizes() == query.sizes() && output.stride(2) == 1);
  TORCH_CHECK(key.dim() == 4 && (key.size(1) == 8 || key.size(1) % 16 == 0) &&
              key.size(2) == 2 && key.size(3) == D &&
              key.sizes() == value.sizes() &&
              key.strides() == value.strides() && key.stride(3) == 1 &&
              key.stride(0) % 32 == 0 && key.stride(1) % 32 == 0 &&
              key.stride(2) % 32 == 0);
  TORCH_CHECK(lengths.dim() == 1 && starts.numel() == lengths.numel() + 1 &&
              lengths.is_contiguous() && starts.is_contiguous() &&
              table.dim() == 2 && table.size(0) >= lengths.numel() &&
              table.stride(1) == 1);
  for (auto t : {query, key, value, output})
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 &&
                t.device() == query.device());
  for (auto t : {starts, lengths, table})
    TORCH_CHECK(t.scalar_type() == at::kInt && t.device() == query.device());
  TORCH_CHECK(splits >= 1 && splits <= 64);
  auto *x = reinterpret_cast<const u16 *>(query.data_ptr());
  auto *k = reinterpret_cast<const u16 *>(key.data_ptr());
  auto *v = reinterpret_cast<const u16 *>(value.data_ptr());
  TORCH_CHECK((uintptr_t(k) | uintptr_t(v)) % 64 == 0);
  auto *y = reinterpret_cast<u16 *>(output.data_ptr());
  const int rows = query.size(0), nr = lengths.numel(), parts = splits,
            bs = key.size(1), pages = key.size(0);
  if (!rows || !nr)
    return;
  const int leading = key.stride(1) * 2 - 1, ncols = table.size(1);
  const auto page_pitch = key.stride(0), head_pitch = key.stride(2);
  const auto xrow = query.stride(0), xhead = query.stride(1),
             yrow = output.stride(0), yhead = output.stride(1),
             tstride = table.stride(0);
  const auto *cu = starts.data_ptr<int>(), *seq = lengths.data_ptr<int>(),
             *pt = table.data_ptr<int>();
  auto tmp =
      at::empty({rows, Heads, parts, D + 2}, query.options().dtype(at::kFloat));
  float *work = tmp.data_ptr<float>();
  const float log2scale = float(scale) * 1.4426950408889634f;
  auto &q = c10::xpu::getCurrentXPUStream(query.get_device()).queue();
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<256>};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<QwenDraftAttention>(
        sycl::nd_range<1>(nr * 8 * 4 * parts, 1), props,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int id = item.get_global_linear_id(), split = id % parts,
                    group = (id / parts) % 4, kv = group / 2,
                    step = (id / (4 * parts)) % 8, req = id / (32 * parts);
          const int begin = cu[req], count = cu[req + 1] - begin,
                    row = begin + step;
          if (step >= count || row >= rows || row < 0)
            return;
          const int pos = seq[req] - count + step;
          const int lower = (pos >= Window ? pos - Window + 1 : 0);
          simd<bf, 4 * D> qr;
          auto qm = qr.template bit_cast_view<bf, 4, D>();
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            auto z = es::block_load<u16, D>(x + row * xrow +
                                            (group * 4 + r) * xhead);
            qm.row(r) = z.template bit_cast_view<bf>().read();
          }
          simd<float, 4 * D> acc = 0;
          auto am = acc.template bit_cast_view<float, 4, D>();
          simd<float, 4> maximum = -__builtin_inff(), den = 0;
          for (int base = (lower / 16 + split) * 16; base <= pos;
               base += 16 * parts) {
            const int lp = base / bs;
            if (lp >= ncols)
              continue;
            const int phys = pt[req * tstride + lp];
            const bool has_first = phys >= 0 && phys < pages;
            const int yy = base % bs;
            const auto off =
                (has_first ? phys : 0) * page_pitch + kv * head_pitch;
            const int second = (bs == 8 && base + 8 <= pos && lp + 1 < ncols)
                                   ? pt[req * tstride + lp + 1]
                                   : -1;
            const bool has_second = second >= 0 && second < pages;
            if (!has_first && !has_second)
              continue;
            simd<float, 64> dots = 0;
#pragma unroll
            for (int d = 0; d < D; d += 16) {
              simd<uint32_t, 128> keys;
              if (bs != 8) {
                keys = es::load_2d<uint32_t, 8, 16, 1, true>(
                    reinterpret_cast<const uint32_t *>(k + off), 255, bs - 1,
                    leading, d / 2, yy);
              } else {
                auto lo = es::load_2d<uint32_t, 8, 8, 1, true>(
                    reinterpret_cast<const uint32_t *>(k + off), 255, 7,
                    leading, d / 2, 0);
                simd<uint32_t, 64> hi = 0;
                if (has_second)
                  hi = es::load_2d<uint32_t, 8, 8, 1, true>(
                      reinterpret_cast<const uint32_t *>(
                          k + second * page_pitch + kv * head_pitch),
                      255, 7, leading, d / 2, 0);
                auto mat = keys.template bit_cast_view<uint32_t, 8, 16>();
                mat.template select<8, 1, 8, 1>(0, 0) = lo;
                mat.template select<8, 1, 8, 1>(0, 8) = hi;
              }
              simd<bf, 64> qa = qm.template select<4, 1, 16, 1>(0, d).read();
              dots = es::xmx::dpas<8, 4, float>(
                  dots, keys.template bit_cast_view<bf>().read(), qa);
            }
            simd<bf, 64> weights = bf(0);
            auto wm = weights.template bit_cast_view<bf, 4, 16>();
            simd<int, 16> ids(base, 1);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              auto s = dots.template select<16, 1>(r * 16).read() * log2scale;
              auto active = (ids >= lower) & (ids <= pos);
              if (bs == 8) {
                if (!has_first)
                  active &= ids >= base + 8;
                if (!has_second)
                  active &= ids < base + 8;
              }
              if (!active.any())
                continue;
              s.merge(-__builtin_inff(), !active);
              const float mx =
                  es::max<float>(float(maximum[r]), es::hmax<float>(s));
              const float alpha = es::exp2(float(maximum[r]) - mx);
              auto p = es::exp2(s - mx);
              den[r] =
                  float(den[r]) * alpha + es::reduce<float>(p, std::plus<>());
              maximum[r] = mx;
              am.row(r) = am.row(r).read() * alpha;
              wm.row(r) = simd<bf, 16>(p);
            }
#pragma unroll
            for (int d = 0; d < D; d += 16) {
              simd<u16, 256> val;
              if (bs != 8) {
                val = es::load_2d<u16, 16, 16, 1, false, true>(
                    v + off, 255, bs - 1, leading, d, yy);
              } else {
                val.template select<128, 1>(0) =
                    es::load_2d<u16, 16, 8, 1, false, true>(v + off, 255, 7,
                                                            leading, d, 0);
                simd<u16, 128> hi = 0;
                if (has_second)
                  hi = es::load_2d<u16, 16, 8, 1, false, true>(
                      v + second * page_pitch + kv * head_pitch, 255, 7,
                      leading, d, 0);
                val.template select<128, 1>(128) = hi;
              }
              // Uninitialized V rows beyond seq may contain NaNs even at zero
              // probability.
              simd<int, 256> lane(0, 1);
              auto token = base + 2 * (lane / 32) + lane % 2;
              auto unused = (token < lower) | (token > pos);
              if (bs == 8) {
                if (!has_first)
                  unused |= token < base + 8;
                if (!has_second)
                  unused |= token >= base + 8;
              }
              val.merge(u16(0), unused);
              auto c = am.template select<4, 1, 16, 1>(0, d);
              c = es::xmx::dpas<8, 4, float>(
                  c.read(), val.template bit_cast_view<bf>().read(), weights);
            }
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            float *dst =
                work +
                ((row * Heads + group * 4 + r) * parts + split) * (D + 2);
            es::block_store<float, D>(dst, am.row(r).read());
            dst[D] = maximum[r];
            dst[D + 1] = den[r];
          }
        });
  });
  q.submit([&](sycl::handler &h) {
    h.parallel_for<QwenDraftReduce>(
        sycl::nd_range<1>(nr * 8 * Heads * 16, 16),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
          const int group = item.get_group(0), head = group % Heads,
                    step = (group / Heads) % 8, req = group / (Heads * 8);
          const int row = cu[req] + step, lane = item.get_local_linear_id();
          if (step >= cu[req + 1] - cu[req] || row < 0 || row >= rows)
            return;
          float largest = -__builtin_inff(), sum = 0;
          sycl::vec<float, 8> result(0.f);
          for (int i = 0; i < parts; ++i) {
            const float *p =
                work + ((row * Heads + head) * parts + i) * (D + 2);
            if (p[D + 1] == 0)
              continue;
            const float m = sycl::fmax(largest, p[D]),
                        alpha = sycl::exp2(largest - m),
                        weight = sycl::exp2(p[D] - m);
            sum = sum * alpha + p[D + 1] * weight;
            for (int j = 0; j < 8; ++j)
              result[j] = result[j] * alpha + p[lane * 8 + j] * weight;
            largest = m;
          }
          auto *dst = reinterpret_cast<bf *>(y + row * yrow + head * yhead);
          for (int j = 0; j < 8; ++j)
            dst[lane * 8 + j] = bf(sum > 0 ? result[j] / sum : 0);
        });
  });
}
} // namespace
TORCH_LIBRARY_FRAGMENT(_xpu_C, m) {
  m.def("qwen4_dflash2_window_attention(Tensor q, Tensor k, Tensor v, Tensor starts, "
        "Tensor lengths, Tensor table, Tensor(a!) out, float scale, int "
        "splits) -> ()");
  m.impl("qwen4_dflash2_window_attention", at::kXPU, &draft_attention);
}

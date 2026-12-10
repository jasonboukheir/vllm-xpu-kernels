// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#include <torch/library.h>

namespace {
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int dim = 256, groups = 16, heads = 16, kv_heads = 2, group_size = 16;
constexpr int partial_width = dim + 2;
auto properties() {
  return sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<128>};
}
struct Cache {
  uint8_t* data;
  int64_t page_stride, token_stride, head_stride;
  int pages, page_size;
  uint8_t* row(int page, int token, int head) const {
    return data + int64_t(page) * page_stride + token * token_stride +
           head * head_stride;
  }
};
Cache view(const at::Tensor& t) {
  TORCH_CHECK(
      t.dim() == 4 && t.size(2) == kv_heads && t.size(3) == 144 &&
      t.stride(3) == 1);
  return {
      t.data_ptr<uint8_t>(),
      t.stride(0),
      t.stride(1),
      t.stride(2),
      int(t.size(0)),
      int(t.size(1))};
}
inline float e4m3(uint8_t c) {
  if (c == 127) return __builtin_nanf("");
  return c < 8 ? float(c) * (1.f / 512.f)
               : sycl::bit_cast<float>((120u << 23) + (uint32_t(c) << 20));
}
inline float fp4(int code) {
  constexpr float magnitude[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return code & 8 ? -magnitude[code & 7] : magnitude[code];
}
using Fragment = sycl::vec<float, 16>;
inline Fragment unpack(const uint8_t* ptr, int lane) {
  const float scale = e4m3(ptr[128 + lane]);
  Fragment v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t pair = ptr[lane * 8 + i];
    v[2 * i] = fp4(pair & 15) * scale;
    v[2 * i + 1] = fp4(pair >> 4) * scale;
  }
  return v;
}
struct Selection {
  const int32_t *blocks, *pages, *req;
  const int64_t* positions;
  int64_t block_stride, page_stride;
  int width, page_columns, requests;
};
class QsaPrefill;
class QsaReduce;
// FP32 online softmax preserves the B70 model's prefill scores.
void sparse_prefill(
    sycl::queue& q,
    const bf16* query,
    int64_t qrow,
    int64_t qhead,
    Cache k,
    Cache v,
    Selection sel,
    float* partial,
    int rows,
    int splits,
    float scale) {
  q.submit([&](sycl::handler& h) {
    h.parallel_for<QsaPrefill>(
        sycl::nd_range<1>(rows * heads * splits * 16, 16),
        properties(),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int group = it.get_group(0), part = group % splits,
                    head = (group / splits) % heads,
                    row = group / (heads * splits);
          const int lane = it.get_local_linear_id(), request = sel.req[row];
          const int n = sycl::max(int(sel.positions[row]) + 1, 0),
                    visible = n / 4,
                    expanded = sycl::min(visible, sel.width) * 4,
                    count = expanded + n % 4;
          const int begin = count * part / splits,
                    end = count * (part + 1) / splits;
          Fragment x, acc(0.f);
#pragma unroll
          for (int j = 0; j < 16; ++j)
            x[j] = float(query[row * qrow + head * qhead + lane * 16 + j]);
          float m = -__builtin_inff(), s = 0;
          if (request >= 0 && request < sel.requests)
            for (int col = begin; col < end; ++col) {
              int logical = visible * 4 + col - expanded;
              if (col < expanded) {
                int block = sel.blocks[row * sel.block_stride + col / 4];
                if (block < 0 || block >= visible) continue;
                logical = block * 4 + col % 4;
              }
              const int page = logical / k.page_size;
              if (page >= sel.page_columns) continue;
              const int phys = sel.pages[request * sel.page_stride + page];
              if (phys < 0 || phys >= k.pages) continue;
              const int token = logical % k.page_size;
              auto key = unpack(k.row(phys, token, head / 8), lane);
              float score = 0;
#pragma unroll
              for (int j = 0; j < 16; ++j)
                score = sycl::fma(float(x[j]), float(key[j]), score);
              score = sycl::reduce_over_group(
                          it.get_sub_group(), score, sycl::plus<float>()) *
                      scale;
              float next = sycl::fmax(m, score),
                    old = sycl::native::exp(m - next),
                    weight = sycl::native::exp(score - next);
              auto value = unpack(v.row(phys, token, head / 8), lane);
              acc = acc * old + value * weight;
              s = s * old + weight;
              m = next;
            }
          float* dst = partial + int64_t(group) * partial_width;
          for (int j = 0; j < 16; ++j)
            dst[lane * 16 + j] = acc[j];
          if (lane == 0) {
            dst[dim] = m;
            dst[dim + 1] = s;
          }
        });
  });
}
namespace es = sycl::ext::intel::esimd;
using es::simd;
using u16 = uint16_t;

// Decode a 16-channel NVFP4 group from sixteen sparse tokens. The FP8
// multiplier times an E2M1 code is exactly representable in BF16.
template <bool Keys>
ESIMD_INLINE simd<bf16, 256> nv_panel(
    const uint8_t* ptr,
    simd<uint64_t, 16> offsets,
    int group,
    es::simd_mask<16> ok) {
  auto sc = es::gather<uint8_t, 16>(ptr, offsets + uint64_t(128 + group), ok);
  simd<uint32_t, 16> code(sc);
  simd<uint32_t, 16> bits = (120u << 23) + (code << 20);
  simd<float, 16> scale = bits.template bit_cast_view<float>().read();
  scale.merge(simd<float, 16>(code) * (1.f / 512.f), code < 8u);
  scale.merge(0.f, !ok);
  simd<bf16, 256> packed = bf16(0);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    auto word = es::gather<uint32_t, 16>(
        reinterpret_cast<const uint32_t*>(ptr),
        offsets + uint64_t(group * 8 + half * 4),
        ok);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto nib = (word >> (4 * j)) & 15u, a = nib & 7u;
      simd<float, 16> mag = simd<float, 16>(a) * .5f;
      mag.merge(3.f, a == 5u);
      mag.merge(4.f, a == 6u);
      mag.merge(6.f, a == 7u);
      mag.merge(-mag, (nib & 8u) != 0u);
      simd<bf16, 16> vals(mag * scale);
      const int channel = half * 8 + j;
      if constexpr (Keys) {
        packed.template select<16, 2>((channel / 2) * 32 + channel % 2) = vals;
      } else {
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
          packed.template select<2, 1>(pair * 32 + channel * 2) =
              vals.template select<2, 1>(pair * 2).read();
        }
      }
    }
  }
  return packed;
}

template <int N>
class QsaGqaPanel;
template <int N>
void sparse_dpas(
    sycl::queue& q,
    const bf16* x,
    int64_t xrow,
    int64_t xhead,
    Cache k,
    Cache v,
    Selection sel,
    float* partial,
    int rows,
    int parts,
    float scale) {
  constexpr int tiles = N / 16;
  const auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<256>};
  q.submit([&](sycl::handler& h) {
    h.parallel_for<QsaGqaPanel<N>>(
        sycl::range<1>(rows * kv_heads * parts),
        props,
        [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
          const int part = id[0] % parts, kv = (id[0] / parts) % kv_heads,
                    row = id[0] / (kv_heads * parts);
          const int req = sel.req[row],
                    n = es::max<int>(int(sel.positions[row]) + 1, 0);
          const int visible = n / 4,
                    expanded = es::min<int>(visible, sel.width) * 4,
                    count = expanded + n % 4;
          const int begin = part * N;
          float* dst =
              partial +
              (int64_t(row * heads + kv * 8) * parts + part) * partial_width;
          const int hstride = parts * partial_width;
          if (begin >= count || req < 0 || req >= sel.requests) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              dst[r * hstride + dim] = -__builtin_inff();
              dst[r * hstride + dim + 1] = 0.f;
            }
            return;
          }
          simd<uint64_t, N> offset_k, offset_v;
          es::simd_mask<N> valid;
          simd<float, tiles * 128> dots = 0;
#pragma unroll
          for (int t = 0; t < tiles; ++t) {
            simd<int, 16> col(begin + t * 16, 1);
            auto selmask = (col < expanded);
            auto block = es::gather<int, 16>(
                sel.blocks + row * sel.block_stride,
                simd<uint32_t, 16>((col / 4) * 4),
                selmask);
            auto logical = visible * 4 + col - expanded;
            logical.merge(block * 4 + col % 4, selmask);
            auto page = logical / k.page_size;
            auto mask = (col < count) &
                        (!selmask | ((block >= 0) & (block < visible))) &
                        (page >= 0) & (page < sel.page_columns);
            auto phys = es::gather<int, 16>(
                sel.pages + req * sel.page_stride,
                simd<uint32_t, 16>(page * 4),
                mask);
            mask = mask & (phys >= 0) & (phys < k.pages);
            valid.template select<16, 1>(16 * t) = mask;
            auto token = simd<uint64_t, 16>(logical % k.page_size);
            auto physical = simd<uint64_t, 16>(phys);
            offset_k.template select<16, 1>(16 * t) =
                physical * uint64_t(k.page_stride) +
                token * uint64_t(k.token_stride) + uint64_t(kv * k.head_stride);
            offset_v.template select<16, 1>(16 * t) =
                physical * uint64_t(v.page_stride) +
                token * uint64_t(v.token_stride) + uint64_t(kv * v.head_stride);
          }
          for (int d = 0; d < dim; d += 16) {
            simd<bf16, 128> qa;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              auto z = es::block_load<u16, 16>(reinterpret_cast<const u16*>(
                  x + row * xrow + (kv * 8 + r) * xhead + d));
              qa.template select<16, 1>(16 * r) =
                  z.template bit_cast_view<bf16>().read();
            }
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
              auto tile = nv_panel<true>(
                  k.data,
                  offset_k.template select<16, 1>(16 * t).read(),
                  d / 16,
                  valid.template select<16, 1>(16 * t).read());
              auto acc = dots.template select<128, 1>(128 * t);
              acc = es::xmx::dpas<8, 8, float>(acc.read(), tile, qa);
            }
          }
          simd<bf16, tiles * 128> weights;
          for (int r = 0; r < 8; ++r) {
            simd<float, N> score;
#pragma unroll
            for (int t = 0; t < tiles; ++t)
              score.template select<16, 1>(16 * t) =
                  dots.template select<16, 1>(128 * t + 16 * r).read() * scale;
            score.merge(-__builtin_inff(), !valid);
            const float mx = es::hmax<float>(score);
            simd<float, N> prob = es::exp2((score - mx) * 1.4426950408889634f);
            prob.merge(0.f, !valid);
            dst[r * hstride + dim] = mx;
            dst[r * hstride + dim + 1] = es::reduce<float>(prob, std::plus<>());
#pragma unroll
            for (int t = 0; t < tiles; ++t)
              weights.template select<16, 1>(128 * t + 16 * r) =
                  simd<bf16, 16>(prob.template select<16, 1>(16 * t).read());
          }
          for (int d = 0; d < dim; d += 16) {
            simd<float, 128> sums = 0;
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
              auto tile = nv_panel<false>(
                  v.data,
                  offset_v.template select<16, 1>(16 * t).read(),
                  d / 16,
                  valid.template select<16, 1>(16 * t).read());
              sums = es::xmx::dpas<8, 8, float>(
                  sums, tile, weights.template select<128, 1>(128 * t).read());
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
              es::block_store(
                  dst + r * hstride + d,
                  sums.template select<16, 1>(16 * r).read());
          }
        });
  });
}

void attention(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& blocks,
    const at::Tensor& pages,
    const at::Tensor& req,
    const at::Tensor& positions,
    const at::Tensor& gate,
    at::Tensor out,
    bool prefill,
    double scale) {
  auto k = view(key), v = view(value);
  const int rows = query.size(0);
  if (!rows) return;
  TORCH_CHECK(
      query.dim() == 3 && query.size(1) == heads && query.size(2) == dim &&
      query.stride(2) == 1);
  TORCH_CHECK(
      gate.sizes() == query.sizes() && out.sizes() == query.sizes() &&
      out.stride(2) == 1 && gate.stride(2) == 1);
  TORCH_CHECK(
      blocks.dim() == 2 && blocks.size(0) == rows && blocks.stride(1) == 1 &&
      pages.dim() == 2 && pages.stride(1) == 1);
  TORCH_CHECK(
      req.numel() >= rows && req.is_contiguous() && positions.numel() >= rows &&
      positions.is_contiguous() && key.sizes() == value.sizes());
  for (const auto& t : {key, value, blocks, pages, req, positions, gate, out})
    TORCH_CHECK(t.device() == query.device());
  Selection sel{
      blocks.data_ptr<int32_t>(),
      pages.data_ptr<int32_t>(),
      req.data_ptr<int32_t>(),
      positions.data_ptr<int64_t>(),
      blocks.stride(0),
      pages.stride(0),
      int(blocks.size(1)),
      int(pages.size(1)),
      int(pages.size(0))};
  const int splits = prefill ? 8 : (sel.width * 4 + 3 + 63) / 64;
  auto work = at::empty(
      {rows, heads, splits, partial_width}, query.options().dtype(at::kFloat));
  float* partial = work.data_ptr<float>();
  auto* x = reinterpret_cast<const bf16*>(query.data_ptr<at::BFloat16>());
  auto* g = reinterpret_cast<const bf16*>(gate.data_ptr<at::BFloat16>());
  auto* y = reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>());
  auto& q = c10::xpu::getCurrentXPUStream(query.get_device()).queue();
  if (prefill)
    sparse_prefill(
        q,
        x,
        query.stride(0),
        query.stride(1),
        k,
        v,
        sel,
        partial,
        rows,
        splits,
        scale);
  else
    sparse_dpas<64>(
        q,
        x,
        query.stride(0),
        query.stride(1),
        k,
        v,
        sel,
        partial,
        rows,
        splits,
        scale);
  const auto g0 = gate.stride(0), g1 = gate.stride(1), y0 = out.stride(0),
             y1 = out.stride(1);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<QsaReduce>(
        sycl::nd_range<1>(rows * heads * 16, 16),
        properties(),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const int rh = it.get_group(0), lane = it.get_local_linear_id(),
                    r = rh / heads, head = rh % heads;
          const float* src = partial + int64_t(rh) * splits * partial_width;
          float m = -__builtin_inff(), s = 0;
          Fragment acc(0.f);
          for (int i = 0; i < splits; ++i, src += partial_width) {
            if (src[dim + 1] == 0) continue;
            float next = sycl::fmax(m, src[dim]),
                  old = sycl::native::exp(m - next),
                  weight = sycl::native::exp(src[dim] - next);
            Fragment values;
#pragma unroll
            for (int j = 0; j < 16; ++j)
              values[j] = src[lane * 16 + j];
            acc = acc * old + values * weight;
            s = s * old + src[dim + 1] * weight;
            m = next;
          }
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            int d = lane * 16 + j;
            float a = float(bf16(s > 0 ? acc[j] / s : 0.f));
            y[r * y0 + head * y1 + d] =
                bf16(a / (1.f + sycl::exp(-float(g[r * g0 + head * g1 + d]))));
          }
        });
  });
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_xpu_C, m) {
  m.def(
      "qwen4_qsa_nvfp4_attention(Tensor query, Tensor key, Tensor value, "
      "Tensor "
      "blocks, Tensor pages, Tensor requests, Tensor positions, Tensor gate, "
      "Tensor(a!) out, bool prefill, float scale) -> ()");
  m.impl("qwen4_qsa_nvfp4_attention", at::kXPU, &attention);
}

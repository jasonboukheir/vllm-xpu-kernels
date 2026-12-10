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
using u16 = uint16_t;
constexpr int H = 2048, K = 8192, R = 256, N = 288;

// Transpose pairs of BF16 values from 16 checkpoint rows into XMX B order.
template <int B, int WeightWidth, int Stride>
ESIMD_INLINE simd<float, B * 16>
dot(simd<float, B * 16> acc, const u16 *weights, const u16 *x, int k, int len) {
  for (int s = k; s < k + len; s += 16) {
    auto bits = es::load_2d<uint32_t, 8, 16, 1, true>(
        reinterpret_cast<const uint32_t *>(weights), WeightWidth * 2 - 1, 15,
        WeightWidth * 2 - 1, s / 2, 0);
    auto wp = bits.template bit_cast_view<bf>().read();
    // Each DPAS instruction consumes up to eight activation rows. Reuse the
    // transposed weight panel for every row tile before advancing K.
    constexpr int Tile = B < 8 ? B : 8;
    static_assert(B % Tile == 0);
#pragma unroll
    for (int t = 0; t < B; t += Tile) {
      simd<bf, Tile * 16> a;
      if constexpr (B == 8) {
        auto block = es::load_2d<u16, 16, 8>(
            x, Stride * 2 - 1, B - 1, Stride * 2 - 1, s, 0);
        a = block.template bit_cast_view<bf>().read();
      } else {
        for (int m = 0; m < Tile; ++m) {
          auto xb = es::block_load<u16, 16>(x + (t + m) * Stride + s);
          a.template select<16, 1>(m * 16) =
              xb.template bit_cast_view<bf>().read();
        }
      }
      auto rows = acc.template select<Tile * 16, 1>(t * 16);
      rows = es::xmx::dpas<8, Tile, float>(rows.read(), wp, a);
    }
  }
  return acc;
}
template <int B, int Parts> class DownDPAS;
template <int B> class UpDPAS;
template <int B, int Parts>
void down_op(sycl::queue &q, const u16 *x, const u16 *w, u16 *low, int rows,
             const float *lut) {
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<128>};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DownDPAS<B, Parts>>(
        sycl::nd_range<1>(((rows + 15) / 16) * Parts, Parts), props,
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int panel = it.get_group(0), p = it.get_local_linear_id();
          auto weight = w + panel * K * 16;
          simd<float, B * 16> acc = 0;
          acc = dot<B, K, K>(acc, weight, x, p * K / Parts, K / Parts);
          es::slm_init<Parts * B * 16 * 4>();
#pragma unroll
          for (int m = 0; m < B; ++m)
            es::slm_block_store<float, 16>(
                (p * B + m) * 64, acc.template select<16, 1>(m * 16).read());
          es::barrier();
          if (p < B) {
            simd<float, 16> sums = 0;
#pragma nounroll
            for (int i = 0; i < Parts; ++i)
              sums += es::slm_block_load<float, 16>((i * B + p) * 16 * 4);
            simd<bf, 16> rounded(sums);
            if (panel == 16) {
              es::block_store<u16, 4>(low + p * N + 256,
                                      rounded.template bit_cast_view<u16>()
                                          .template select<4, 1>(0)
                                          .read());
            } else {
              simd<uint32_t, 16> idx(
                  rounded.template bit_cast_view<u16>().read());
              simd<bf, 16> activated(es::gather<float, 16>(lut, idx * 4));
              es::block_store<u16, 16>(
                  low + p * N + panel * 16,
                  activated.template bit_cast_view<u16>().read());
            }
          }
        });
  });
}
template <int B>
void up_op(sycl::queue &q, const u16 *x, const u16 *low, const u16 *w, u16 *y,
           const float *lut) {
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::intel::experimental::grf_size<128>};
  q.submit([&](sycl::handler &h) {
    h.parallel_for<UpDPAS<B>>(
        sycl::nd_range<1>(H / 16 * 4, 4), props,
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int panel = it.get_group(0), stream = it.get_local_linear_id();
          simd<float, B * 16> acc = 0;
          acc = dot<B, R, N>(acc, w + (stream * H + panel * 16) * R, low, 0, R);
          simd<bf, B * 16> gates(acc);
          es::slm_init<4 * B * 16 * 4>();
#pragma unroll
          for (int m = 0; m < B; ++m) {
            simd<uint32_t, 16> idx(gates.template bit_cast_view<u16>()
                                       .template select<16, 1>(m * 16)
                                       .read());
            auto sigmoid = es::gather<float, 16>(lut + 65536, idx * 4);
            auto xb =
                es::block_load<u16, 16>(x + m * K + stream * H + panel * 16);
            simd<float, 16> xv(xb.template bit_cast_view<bf>().read());
            es::slm_block_store<float, 16>((stream * B + m) * 64, xv * sigmoid);
          }
          es::barrier();
          for (int m = stream; m < B; m += 4) {
            simd<float, 16> mix = 0;
#pragma unroll
            for (int s = 0; s < 4; ++s)
              mix += es::slm_block_load<float, 16>((s * B + m) * 64);
            simd<bf, 16> result(mix * .25f);
            es::block_store<u16, 16>(
                y + m * H + panel * 16,
                result.template bit_cast_view<u16>().read());
          }
        });
  });
}

std::tuple<at::Tensor, at::Tensor>
hc_mix(const at::Tensor &x, const at::Tensor &down, const at::Tensor &up,
       const at::Tensor &table, bool inject) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == K && x.size(0) >= 1 &&
              x.size(0) <= 32);
  const int rows = inject ? 260 : 256;
  TORCH_CHECK(down.numel() == ((rows + 15) / 16) * 16 * K &&
              up.numel() == K * R && table.numel() == 131072);
  for (const auto &t : {x, down, up}) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous() &&
                t.scalar_type() == at::kBFloat16);
  }
  TORCH_CHECK(table.device() == x.device() && table.is_contiguous());
  auto low = at::empty({x.size(0), N}, x.options());
  auto out = at::empty({x.size(0), H}, x.options());
  // A contiguous slice may start inside its storage. Xe2 block-2D loads
  // require a 64-byte surface base for the eight-row activation tile.
  auto input = x;
  if (x.size(0) / 8 == 1 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 64)
    input = x.clone();
  const auto *a = (const u16 *)input.data_ptr(), *d = (const u16 *)down.data_ptr(),
             *u = (const u16 *)up.data_ptr();
  auto *l = (u16 *)low.data_ptr(), *y = (u16 *)out.data_ptr();
  const float *lut = table.data_ptr<float>();
  auto &q = c10::xpu::getCurrentXPUStream(x.get_device()).queue();
  int offset = 0;
  auto run = [&]<int B>() {
    down_op<B, B == 8 ? 32 : 32>(q, a + offset * K, d, l + offset * N, rows, lut);
    up_op<B>(q, a + offset * K, l + offset * N, u, y + offset * H, lut);
    offset += B;
  };
  switch (x.size(0) / 8) {
  case 4:
    run.template operator()<32>();
    break;
  case 3:
    run.template operator()<24>();
    break;
  case 2:
    run.template operator()<16>();
    break;
  case 1:
    run.template operator()<8>();
    break;
  }
  if (offset + 4 <= x.size(0))
    run.template operator()<4>();
  while (offset < x.size(0))
    run.template operator()<1>();
  return {out, low.narrow(1, R, inject ? 4 : 0)};
}
} // namespace
TORCH_LIBRARY_FRAGMENT(_xpu_C, m) {
  m.def("qwen4_hc_mix(Tensor x, Tensor down, Tensor up, Tensor table, bool inject) "
        "-> (Tensor, Tensor)");
  m.impl("qwen4_hc_mix", at::kXPU, &hc_mix);
}

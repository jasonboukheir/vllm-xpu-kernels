// SPDX-License-Identifier: Apache-2.0
// State-only specialization of vllm-xpu-kernels' gated_delta_rule_spec_kernel.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/library.h>

namespace {
using BF = sycl::ext::oneapi::bfloat16;
template <typename State> class QwenGDNCommit;
template <typename State>
void launch(sycl::queue &queue, const int64_t *layers, int nlayer, int batch,
            const int *src, const int *loc, const int *length, const int *dest,
            const int *cross_length, const int *cross_dest) {
  constexpr int KH = 16, VH = 32, D = 128, SG = 32, tile = D / SG;
  const sycl::range<3> local(1, 1, 256), groups(batch * nlayer, VH, D / 32);
  queue.parallel_for<QwenGDNCommit<State>>(
      sycl::nd_range<3>(groups * local, local),
      [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const int r = it.get_group(0) % batch;
        const int64_t *p = layers + (it.get_group(0) / batch) * 8;
        const int start = loc[r],
                  steps = sycl::min(length[r], loc[r + 1] - start);
        if (src[r] <= 0 || steps <= 0)
          return;
        auto sg = it.get_sub_group();
        const int vh = it.get_group(1);
        const int kd = sg.get_local_linear_id() * tile;
        const int vd = it.get_group(2) * 32 + sg.get_group_linear_id() * 4;
        const auto *k = reinterpret_cast<const BF *>(p[0]);
        const auto *v = reinterpret_cast<const BF *>(p[1]);
        const auto *b = reinterpret_cast<const BF *>(p[2]);
        const auto *a = reinterpret_cast<const BF *>(p[3]);
        const float decay =
            -sycl::exp(reinterpret_cast<const float *>(p[4])[vh]);
        const float bias = reinterpret_cast<const BF *>(p[5])[vh];
        auto *ssm = reinterpret_cast<State *>(p[6]) + (vh * D + vd) * D + kd;
        const int64_t stride = p[7];
        float state[4][tile];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < tile; ++i)
            state[j][i] = float(ssm[int64_t(src[r]) * stride + j * D + i]);
        for (int t = start; t < start + steps; ++t) {
          // Match the upstream bfloat16 + float overload, including its BF16
          // rounding.
          const float logit = a[t * VH + vh] + bias;
          const float beta = 1.0f / (1.0f + sycl::exp(-float(b[t * VH + vh])));
          const float g = sycl::exp(
              decay *
              (logit < 20.0f ? sycl::log(1.0f + sycl::exp(logit)) : logit));
          float key[tile], ksum = 0;
#pragma unroll
          for (int i = 0; i < tile; ++i) {
            key[i] = float(k[(t * KH + vh / (VH / KH)) * D + kd + i]);
            ksum += key[i] * key[i];
          }
          ksum = sycl::reduce_over_group(sg, ksum, sycl::plus<>()) + 0.000001f;
#pragma unroll
          for (int i = 0; i < tile; ++i)
            key[i] /= sycl::sqrt(ksum);
          const int col = t - start + 1;
          const int target = col == steps             ? dest[r]
                             : col == cross_length[r] ? cross_dest[r]
                                                      : 0;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < tile; ++i) {
              state[j][i] *= g;
              dot += state[j][i] * key[i];
            }
            dot = sycl::reduce_over_group(sg, dot, sycl::plus<>());
            const float delta =
                (float(v[(t * VH + vh) * D + vd + j]) - dot) * beta;
#pragma unroll
            for (int i = 0; i < tile; ++i) {
              state[j][i] += key[i] * delta;
              if (target > 0)
                ssm[int64_t(target) * stride + j * D + i] = State(state[j][i]);
            }
          }
        }
      });
}

void commit(const at::Tensor &layers, const at::Tensor &states,
            const at::Tensor &loc, const at::Tensor &length,
            const at::Tensor &dest, const at::Tensor &cross_length,
            const at::Tensor &cross_dest, bool fp32) {
  TORCH_CHECK(layers.is_xpu() && layers.dim() == 2 && layers.size(1) == 8 &&
              layers.is_contiguous() && layers.scalar_type() == at::kLong);
  const int batch = states.numel();
  for (auto *t : {&states, &length, &dest, &cross_length, &cross_dest, &loc})
    TORCH_CHECK(t->device() == layers.device() && t->is_contiguous() &&
                t->scalar_type() == at::kInt && t->dim() == 1 &&
                t->numel() >= batch + int(t == &loc));
  if (!batch || !layers.size(0))
    return;
  auto &q = c10::xpu::getCurrentXPUStream(layers.get_device()).queue();
  auto impl = fp32 ? &launch<float> : &launch<BF>;
  impl(q, layers.data_ptr<int64_t>(), layers.size(0), batch,
       states.data_ptr<int>(), loc.data_ptr<int>(), length.data_ptr<int>(),
       dest.data_ptr<int>(), cross_length.data_ptr<int>(),
       cross_dest.data_ptr<int>());
}
} // namespace
TORCH_LIBRARY_FRAGMENT(_xpu_C, m) {
  m.def("qwen4_gdn_commit_layers(Tensor layers, Tensor states, Tensor loc, Tensor "
        "length, Tensor dest, Tensor cross_length, Tensor cross_dest, bool "
        "fp32) -> ()");
  m.impl("qwen4_gdn_commit_layers", at::kXPU, &commit);
}

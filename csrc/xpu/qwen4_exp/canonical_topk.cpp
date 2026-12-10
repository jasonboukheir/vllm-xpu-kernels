// SPDX-License-Identifier: Apache-2.0
#include "ops.h"
#include <torch/library.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

// Native selection supplies the cutoff. All scores strictly above it are
// necessarily in the selected set, so the tie boundary needs only K reads.
void qwen4_top_k_decode(const torch::Tensor &logits, int64_t next_n,
                        const torch::Tensor &lens, torch::Tensor &indices,
                        int64_t rows, int64_t stride0, int64_t stride1,
                        int64_t k) {
  if (next_n != 1) {
    top_k_per_row_decode(logits, next_n, lens, indices, rows, stride0, stride1,
                         k);
    return;
  }
  TORCH_CHECK(
      logits.dim() == 2 && logits.size(0) == rows &&
      logits.stride(0) == stride0 && logits.stride(1) == stride1 &&
      lens.dim() == 1 && lens.size(0) == rows && indices.dim() == 2 &&
      indices.size(0) == rows && indices.size(1) == k &&
      lens.device() == logits.device() && indices.device() == logits.device() &&
      logits.scalar_type() == at::kFloat && lens.scalar_type() == at::kInt &&
      indices.scalar_type() == at::kInt && lens.is_contiguous() &&
      indices.is_contiguous());
  if (!rows || !k)
    return;
  const auto *scores = logits.data_ptr<float>();
  const auto *visible = lens.data_ptr<int>();
  auto *out = indices.data_ptr<int>();
  if (logits.size(1) > k)
    top_k_per_row_decode(logits, next_n, lens, indices, rows, stride0, stride1,
                         k);
  constexpr int width = 256;
  auto &q = c10::xpu::getCurrentXPUStream(logits.get_device()).queue();
  q.parallel_for<class QwenCanonicalDecode>(
      sycl::nd_range<1>(rows * width, width), [=](sycl::nd_item<1> item) {
        const auto g = item.get_group();
        const int tid = item.get_local_linear_id();
        const int row = item.get_group_linear_id();
        const float *values = scores + int64_t(row) * stride0;
        int *dst = out + int64_t(row) * k;
        const int n = visible[row];
        if (n <= k) {
          for (int col = tid; col < k; col += width)
            dst[col] = col < n ? col : -1;
          return;
        }
        float local_cutoff = std::numeric_limits<float>::infinity();
        for (int i = tid; i < k; i += width)
          local_cutoff =
              sycl::fmin(local_cutoff, values[int64_t(dst[i]) * stride1]);
        const float cutoff =
            sycl::reduce_over_group(g, local_cutoff, sycl::minimum<float>());
        int above = 0;
        for (int i = tid; i < k; i += width)
          above += values[int64_t(dst[i]) * stride1] > cutoff;
        const int total_above =
            sycl::reduce_over_group(g, above, sycl::plus<int>());
        sycl::group_barrier(g);
        int next_better = 0, next_equal = total_above;
        for (int base = 0; base < n; base += width) {
          const int col = base + tid;
          const float v = col < n ? values[int64_t(col) * stride1] : -INFINITY;
          const int better = col < n && v > cutoff;
          const int equal = col < n && v == cutoff;
          // Two 16-bit counters suffice for a single 256-lane tile.
          const uint32_t flags = (uint32_t(better) << 16) | uint32_t(equal);
          const auto prefix =
              sycl::exclusive_scan_over_group(g, flags, sycl::plus<uint32_t>());
          const auto totals =
              sycl::group_broadcast(g, prefix + flags, width - 1);
          if (better)
            dst[next_better + (prefix >> 16)] = col;
          if (equal && next_equal + int(prefix & 0xffff) < k)
            dst[next_equal + (prefix & 0xffff)] = col;
          next_better += totals >> 16;
          next_equal += totals & 0xffff;
          if (next_better == total_above && next_equal >= k)
            break;
        }
      });
}

TORCH_LIBRARY_FRAGMENT(_C, xpu_ops) {
  xpu_ops.def("qwen4_top_k_per_row_decode(Tensor logits, int next_n, Tensor seq_lens, "
              "Tensor(a!) indices, int num_rows, int stride0, int stride1, int topk) -> ()");
  xpu_ops.impl("qwen4_top_k_per_row_decode", torch::kXPU, &qwen4_top_k_decode);
}

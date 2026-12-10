// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kvarn_esimd.hpp"

namespace InklingKV {
void packed_verify(torch::Tensor q, torch::Tensor packed, torch::Tensor table,
                   torch::Tensor lengths, torch::Tensor cu,
                   torch::Tensor owners, torch::Tensor relative,
                   torch::Tensor partial, torch::Tensor lse, int64_t max_query,
                   int64_t splits, double scale,
                   c10::optional<torch::Tensor> dense_key,
                   c10::optional<torch::Tensor> dense_value, int ring_pages) {
  for (const auto &x :
       {q, packed, table, lengths, cu, owners, relative, partial, lse})
    TORCH_CHECK(x.is_xpu() && x.device() == q.device(),
                "all Inkling reader tensors must share an XPU");
  int64_t b = lengths.numel(), t = q.size(0);
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 24 && q.size(2) == 128 &&
                  q.stride(2) == 1 && q.scalar_type() == at::kBFloat16,
              "expected BF16 [T,24,128] queries");
  TORCH_CHECK(relative.dim() == 3 && relative.size(0) >= t &&
                  relative.size(1) == 24 && relative.size(2) == 1280 &&
                  relative.stride(2) == 1 && relative.stride(1) == 1280 &&
                  relative.scalar_type() == at::kBFloat16,
              "expected BF16 sheared relative logits");
  TORCH_CHECK(packed.dim() == 4 && packed.size(1) == 8 && packed.size(2) == 1 &&
                  (packed.size(3) == 13824 || packed.size(3) == 17920) &&
                  packed.stride(3) == 1 && packed.scalar_type() == at::kByte &&
                  packed.stride(1) % 64 == 0 && packed.stride(0) % 64 == 0 &&
                  reinterpret_cast<uintptr_t>(packed.data_ptr()) % 64 == 0,
              "unsupported packed page geometry");
  TORCH_CHECK(1 <= b && b <= 4 && 1 <= max_query && max_query <= 8 &&
                  1 <= splits && splits <= 128 && t > 0 && t <= 4096 &&
                  std::isfinite(scale) && scale > 0,
              "invalid verification geometry");
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= b && table.stride(1) == 1 &&
                  table.size(1) > 0 && table.stride(0) <= INT32_MAX &&
                  table.scalar_type() == at::kInt,
              "invalid page table");
  for (const auto &x : {lengths, cu, owners})
    TORCH_CHECK(x.scalar_type() == at::kInt && x.dim() == 1 &&
                    x.is_contiguous(),
                "invalid request metadata");
  TORCH_CHECK(cu.numel() == b + 1 && owners.numel() >= b,
              "invalid request boundaries");
  TORCH_CHECK(partial.sizes() == at::IntArrayRef({splits, t, 24, 128}) &&
                  lse.sizes() == at::IntArrayRef({splits, t, 24}) &&
                  partial.is_contiguous() && lse.is_contiguous() &&
                  partial.scalar_type() == at::kFloat &&
                  lse.scalar_type() == at::kFloat,
              "invalid partial storage");
  PackedVerify args{reinterpret_cast<const uint16_t *>(q.data_ptr()),
                    reinterpret_cast<const uint16_t *>(relative.data_ptr()),
                    packed.data_ptr<uint8_t>(),
                    table.data_ptr<int32_t>(),
                    lengths.data_ptr<int32_t>(),
                    cu.data_ptr<int32_t>(),
                    owners.data_ptr<int32_t>(),
                    partial.data_ptr<float>(),
                    lse.data_ptr<float>(),
                    packed.stride(0),
                    packed.stride(1),
                    q.stride(0),
                    q.stride(1),
                    relative.stride(0),
                    int(table.stride(0)),
                    int(table.size(1)),
                    int(packed.size(0)),
                    int(b),
                    int(t),
                    int(max_query),
                    int(splits),
                    packed.size(3) == 13824 ? 2 : 4,
                    float(scale)};
  TORCH_CHECK(dense_key.has_value() == dense_value.has_value(),
              "expected both staging views");
  if (dense_key) {
    const auto &k = *dense_key, &v = *dense_value;
    for (const auto &x : {k, v})
      TORCH_CHECK(x.is_xpu() && x.device() == q.device() &&
                      x.scalar_type() == at::kBFloat16 && x.dim() == 4 &&
                      x.size(1) == 128 && x.size(2) == 8 && x.size(3) == 128 &&
                      x.stride(3) == 1 &&
                      reinterpret_cast<uintptr_t>(x.data_ptr()) % 64 == 0 &&
                      x.stride(0) % 32 == 0 && x.stride(2) % 32 == 0 &&
                      x.stride(1) >= 128 && x.stride(1) % 8 == 0 &&
                      x.stride(1) < INT32_MAX / 2,
                  "unsupported native staging view");
    TORCH_CHECK(k.sizes() == v.sizes() && k.strides() == v.strides() &&
                    ring_pages > 0 && ring_pages <= k.size(0) &&
                    k.size(0) % ring_pages == 0,
                "invalid staging ring");
    args.dense_key = reinterpret_cast<const std::uint16_t *>(k.data_ptr());
    args.dense_value = reinterpret_cast<const std::uint16_t *>(v.data_ptr());
    args.dense_block_stride = k.stride(0);
    args.dense_token_stride = k.stride(1);
    args.dense_head_stride = k.stride(2);
    args.ring_pages = ring_pages;
    args.dense_slots = int(k.size(0) / ring_pages);
  }
  InklingKV::launch(vllm::xpu::vllmGetQueue(q.device().index()), args);
}
} // namespace InklingKV

namespace InklingKV {
void packed_gather(torch::Tensor stage, torch::Tensor packed,
                   torch::Tensor table, torch::Tensor owners, torch::Tensor key,
                   torch::Tensor value, int row, int start, int sealed,
                   int seq) {
  for (const auto &x : {stage, packed, table, owners, key, value})
    TORCH_CHECK(x.is_xpu() && x.device() == packed.device(),
                "mixed native gather devices");
  TORCH_CHECK(packed.dim() == 4 && packed.size(1) == 8 && packed.size(2) == 1 &&
                  (packed.size(3) == 13824 || packed.size(3) == 17920) &&
                  packed.stride(3) == 1 && packed.scalar_type() == at::kByte &&
                  packed.stride(1) % 64 == 0 && packed.stride(0) % 64 == 0 &&
                  reinterpret_cast<uintptr_t>(packed.data_ptr()) % 64 == 0,
              "unsupported packed page geometry");
  TORCH_CHECK(stage.dim() == 5 && stage.size(2) == 128 && stage.size(3) == 8 &&
                  stage.size(4) == 256 && stage.stride(4) == 1 &&
                  stage.scalar_type() == at::kBFloat16 && stage.size(1) > 0,
              "invalid staging ring");
  TORCH_CHECK(key.dim() == 4 && key.size(1) == 128 && key.size(2) == 8 &&
                  key.size(3) == 128 && key.stride(3) == 1 &&
                  key.scalar_type() == at::kBFloat16 &&
                  key.sizes() == value.sizes() &&
                  key.strides() == value.strides() &&
                  value.scalar_type() == at::kBFloat16,
              "invalid gather output views");
  TORCH_CHECK(table.dim() == 2 && table.stride(1) == 1 &&
                  table.scalar_type() == at::kInt && owners.dim() == 1 &&
                  owners.is_contiguous() && owners.scalar_type() == at::kInt &&
                  row >= 0 && row < owners.numel() && row < table.size(0) &&
                  start >= 0 && sealed >= 0 && seq >= 0 &&
                  start + key.size(0) <= table.size(1),
              "invalid gather range");
  GatherPages a{packed.data_ptr<uint8_t>(),
                reinterpret_cast<const uint16_t *>(stage.data_ptr()),
                table.data_ptr<int32_t>(),
                owners.data_ptr<int32_t>(),
                reinterpret_cast<uint16_t *>(key.data_ptr()),
                reinterpret_cast<uint16_t *>(value.data_ptr()),
                packed.stride(0),
                packed.stride(1),
                stage.stride(0),
                stage.stride(1),
                stage.stride(2),
                stage.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                row,
                int(table.stride(0)),
                int(packed.size(0)),
                int(stage.size(0)),
                start,
                int(key.size(0)),
                sealed,
                int(stage.size(1)),
                seq,
                packed.size(3) == 13824 ? 2 : 4};
  InklingKV::gather(vllm::xpu::vllmGetQueue(packed.device().index()), a);
}

void fp8_attention_xe2(
    torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor table, torch::Tensor lengths, torch::Tensor cu,
    c10::optional<torch::Tensor> relative, c10::optional<torch::Tensor> gate,
    c10::optional<torch::Tensor> sink, c10::optional<torch::Tensor> output,
    c10::optional<torch::Tensor> partial, c10::optional<torch::Tensor> lse,
    int64_t max_q, int64_t num_actual_tokens, int64_t splits, int64_t window,
    double scale, int64_t mode) {
  TORCH_CHECK(q.is_xpu() && q.dtype() == torch::kBFloat16 && q.dim() == 3 &&
                  q.size(1) == 24 && q.size(2) == 128 && q.stride(2) == 1,
              "fp8_attention_xe2 expects [T, 24, 128] bf16 query on XPU");
  const bool bf16_draft = mode == 3;
  const auto cache_type = bf16_draft ? torch::kBFloat16 : torch::kFloat8_e4m3fn;
  TORCH_CHECK(key_cache.is_xpu() && value_cache.is_xpu() &&
                  key_cache.dtype() == cache_type && value_cache.dtype() == cache_type &&
                  key_cache.dim() == 4 && key_cache.size(1) == 128 &&
                  key_cache.size(2) == 8 && key_cache.size(3) == 128 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(1) >= 128 && key_cache.stride(1) % 16 == 0 &&
                  key_cache.strides() == value_cache.strides(),
              "fp8_attention_xe2 expects [P, 128, 8, 128] BLNHC KV cache with the selected dtype");
  TORCH_CHECK(table.is_xpu() && table.dtype() == torch::kInt32 && table.dim() == 2 && table.stride(1) == 1,
              "fp8_attention_xe2 expects [B, cols] int32 block_table");
  TORCH_CHECK(lengths.is_xpu() && lengths.dtype() == torch::kInt32 && lengths.is_contiguous(),
              "fp8_attention_xe2 expects contiguous int32 lengths");
  TORCH_CHECK(cu.is_xpu() && cu.dtype() == torch::kInt32 && cu.is_contiguous(),
              "fp8_attention_xe2 expects contiguous int32 cu_seqlens_q");
  const int batch = int(lengths.size(0));
  const int tokens = int(q.size(0));
  TORCH_CHECK(batch > 0 && cu.size(0) >= batch + 1 && table.size(0) >= batch, "invalid batch");
  TORCH_CHECK(mode == 0 || mode == 1 || mode == 2 || bf16_draft, "invalid mode");
  TORCH_CHECK(splits >= 1 && splits <= 128 && max_q >= 1, "invalid splits/max_q");
  const bool need_part = (mode == 1 || splits > 1);
  if (need_part) {
    TORCH_CHECK(partial.has_value() && lse.has_value() &&
                    partial->dtype() == torch::kFloat32 && partial->is_contiguous() &&
                    lse->dtype() == torch::kFloat32 && lse->is_contiguous(),
                "fp8_attention_xe2 requires contiguous fp32 partial and lse");
  } else {
    TORCH_CHECK(output.has_value() && output->dtype() == torch::kBFloat16 && output->is_contiguous(),
                "fp8_attention_xe2 single-split requires contiguous bf16 output");
  }
  if (mode < 2) {
    TORCH_CHECK(relative.has_value() && relative->dtype() == torch::kBFloat16 &&
                    relative->size(1) == 24 && relative->size(2) == 1280 &&
                    relative->stride(1) == 1280 && relative->stride(2) == 1,
                "fp8_attention_xe2 target mode requires [>=T, 24, 1280] bf16 relative logits");
    if (mode == 0 && splits == 1) {
      TORCH_CHECK(gate.has_value() && sink.has_value() &&
                      gate->dtype() == torch::kBFloat16 && gate->stride(1) == 1 &&
                      sink->dtype() == torch::kBFloat16 && sink->stride(1) == 1,
                  "fp8_attention_xe2 fused single-split requires bf16 gate and sink");
    }
  }
  FP8Attention a{
      reinterpret_cast<const std::uint16_t *>(q.data_ptr()),
      relative.has_value() ? reinterpret_cast<const std::uint16_t *>(relative->data_ptr()) : nullptr,
      gate.has_value() ? reinterpret_cast<const std::uint16_t *>(gate->data_ptr()) : nullptr,
      sink.has_value() ? reinterpret_cast<const std::uint16_t *>(sink->data_ptr()) : nullptr,
      reinterpret_cast<const std::uint8_t *>(key_cache.data_ptr()),
      reinterpret_cast<const std::uint8_t *>(value_cache.data_ptr()),
      table.data_ptr<std::int32_t>(),
      lengths.data_ptr<std::int32_t>(),
      cu.data_ptr<std::int32_t>(),
      output.has_value() ? reinterpret_cast<std::uint16_t *>(output->data_ptr()) : nullptr,
      partial.has_value() ? partial->data_ptr<float>() : nullptr,
      lse.has_value() ? lse->data_ptr<float>() : nullptr,
      float(scale * 1.4426950408889634),
      batch,
      tokens,
      int(num_actual_tokens),
      int(max_q),
      int(splits),
      int(window),
      int(table.stride(0)),
      int(q.stride(0)),
      int(q.stride(1)),
      relative.has_value() ? int(relative->stride(0)) : 0,
      gate.has_value() ? int(gate->stride(0)) : 0,
      sink.has_value() ? int(sink->stride(0)) : 0,
      key_cache.stride(0),
      key_cache.stride(1),
      key_cache.stride(2),
  };
  InklingKV::fp8_attention(vllm::xpu::vllmGetQueue(q.device().index()), a, int(mode));
}
} // namespace InklingKV

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

namespace InklingKV {
struct PackedVerify {
  const std::uint16_t *query, *relative;
  const std::uint8_t *packed;
  const std::int32_t *table, *lengths, *cu, *owners;
  float *out, *lse;
  std::int64_t page_stride, head_stride, q_stride, q_head_stride, rel_stride;
  int table_stride, table_cols, physical_pages, batch, tokens, max_query,
      splits, bits;
  float scale;
  const std::uint16_t *dense_key = nullptr, *dense_value = nullptr;
  std::int64_t dense_block_stride = 0, dense_token_stride = 0,
               dense_head_stride = 0;
  int ring_pages = 0, dense_slots = 0;
};
void launch(sycl::queue &queue, PackedVerify args);

struct GatherPages {
  const std::uint8_t *packed;
  const std::uint16_t *stage;
  const std::int32_t *table, *owners;
  std::uint16_t *key, *value;
  std::int64_t page_stride, head_stride, stage_slot, stage_page, stage_token,
      stage_head;
  std::int64_t out_page, out_token, out_head;
  int row, table_stride, physical_pages, stage_slots, start, count, sealed,
      ring, seq, bits;
};
void gather(sycl::queue &queue, GatherPages args);

struct FP8Attention {
  const std::uint16_t *query, *relative, *gate, *sink;
  const std::uint8_t *key, *value;
  const std::int32_t *table, *lengths, *cu;
  std::uint16_t *output;
  float *partial, *lse;
  float scale_log2e;
  int batch, tokens, num_actual_tokens, max_q, splits, window;
  int table_pitch, q_pitch, h_pitch, rel_pitch, gate_pitch, sink_pitch;
  std::int64_t page_pitch, token_pitch, kv_pitch;
};
void fp8_attention(sycl::queue &queue, FP8Attention args, int mode);
} // namespace InklingKV

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sycl/sycl.hpp>
namespace InklingKV {
struct DecodeRoutes {
  const float *logits, *bias;
  const bool *padding;
  int *ids;
  float *weights;
  int *counts, *order, *inverse, *descriptors;
  int num_tokens;
  float scale;
};
void sort_decode_routes(sycl::queue &queue, DecodeRoutes args, bool normalize);
} // namespace InklingKV

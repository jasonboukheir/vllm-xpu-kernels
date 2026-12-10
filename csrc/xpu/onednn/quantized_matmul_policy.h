#pragma once

#include <cstdlib>
#include <string_view>
#include <type_traits>

#include <ATen/Context.h>
#include "onednn_ext.h"

namespace oneDNN {

static inline bool quantized_matmul_deterministic() {
  static const bool default_deterministic = [] {
    const char* value = std::getenv("KVARN_ONEDNN_DETERMINISTIC");
    if (value == nullptr) return true;
    const std::string_view selector(value);
    TORCH_CHECK(selector == "0" || selector == "1",
                "KVARN_ONEDNN_DETERMINISTIC must be 0 or 1");
    return selector == "1";
  }();
  const auto& context = at::globalContext();
  return default_deterministic || context.deterministicAlgorithms() ||
         context.deterministicMkldnn();
}

// The cache is templated on the attribute callback. Give each policy its
// own callback type so a Torch policy change applies to cached shapes too.
template <typename Attr, typename Create>
static inline auto& quantized_cached_primitive(Attr attr, Create create) {
  auto primitive = [&](auto deterministic) -> auto& {
    return create([&, deterministic](dnnl::primitive_attr& pattr) {
      attr(pattr);
      pattr.set_deterministic(deterministic.value);
    });
  };
  return quantized_matmul_deterministic() ? primitive(std::true_type{})
                             : primitive(std::false_type{});
}

}  // namespace oneDNN

#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <mutex>

namespace vllm::xpu {

struct RegisteredHostAllocation;

struct HostCopyRange {
  RegisteredHostAllocation* allocation = nullptr;
  bool overlaps_registration = false;
};

// Hold registration stable between classifying a batch and submitting its
// copies. Unregister drains the last copy on every stream using the arena.
class RegisteredHostCopies {
 public:
  RegisteredHostCopies(sycl::queue& queue, bool enabled);
  HostCopyRange lookup(const void* host, size_t size) const;
  void copy(
      RegisteredHostAllocation& allocation,
      void* dst,
      const void* src,
      size_t size);

 private:
  sycl::queue& queue_;
  std::unique_lock<std::mutex> lock_;
};

}  // namespace vllm::xpu

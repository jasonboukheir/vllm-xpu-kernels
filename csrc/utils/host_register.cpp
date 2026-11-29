#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <vector>

#include "ops.h"
#include "utils.h"
#include "utils/registered_host.h"

namespace vllm::xpu {

struct DeviceReferences {
  sycl::device device;
  size_t count = 1;
};

struct StreamCopy {
  sycl::queue queue;
  std::optional<sycl::event> last;
};

struct RegisteredHostAllocation {
  uintptr_t begin, end;
  sycl::context context;
  std::vector<DeviceReferences> devices;
  std::vector<StreamCopy> copies;
};

namespace {

std::mutex registration_mutex;
std::vector<RegisteredHostAllocation> registrations;

auto device_entry(
    RegisteredHostAllocation& allocation, const sycl::device& device) {
  return std::find_if(
      allocation.devices.begin(),
      allocation.devices.end(),
      [&](const auto& entry) { return entry.device == device; });
}

bool hostRegister(void* ptr, size_t bytes) {
  const auto start = reinterpret_cast<uintptr_t>(ptr);
  if (!start || !bytes || bytes > std::numeric_limits<uintptr_t>::max() - start)
    return false;
  const auto end = start + bytes;
  const auto& queue = vllmGetQueue();
  const auto ctx = queue.get_context();
  const auto device = queue.get_device();
  std::lock_guard lock(registration_mutex);
  for (auto& entry : registrations) {
    if (entry.context != ctx || start >= entry.end || entry.begin >= end)
      continue;
    // The backend releases by base address only. Distinct but overlapping
    // ranges cannot be imported and released independently.
    if (entry.begin != start || entry.end != end) return false;
    auto owner = device_entry(entry, device);
    if (owner == entry.devices.end())
      entry.devices.push_back({device});
    else
      ++owner->count;
    return true;
  }
  // Allocate tracking before the backend can own the import.
  registrations.push_back({start, end, ctx, {{device}}, {}});
  try {
    syclex::prepare_for_device_copy(ptr, bytes, ctx);
    return true;
  } catch (const sycl::exception& e) {
    registrations.pop_back();
    TORCH_WARN("prepare_for_device_copy failed: ", e.what());
    return false;
  }
}

bool hostUnregister(void* ptr) {
  const auto start = reinterpret_cast<uintptr_t>(ptr);
  const auto& queue = vllmGetQueue();
  const auto ctx = queue.get_context();
  std::lock_guard lock(registration_mutex);
  auto it = std::find_if(
      registrations.begin(), registrations.end(), [&](const auto& entry) {
        return entry.context == ctx && entry.begin == start;
      });
  if (it == registrations.end()) return false;
  auto owner = device_entry(*it, queue.get_device());
  if (owner == it->devices.end()) return false;
  try {
    for (const auto& copy : it->copies) {
      if (copy.last) copy.last->wait_and_throw();
    }
    it->copies.clear();
    if (owner->count > 1) {
      --owner->count;
    } else if (it->devices.size() == 1) {
      syclex::release_from_device_copy(ptr, ctx);
      registrations.erase(it);
    } else {
      it->devices.erase(owner);
    }
    return true;
  } catch (const sycl::exception& e) {
    TORCH_WARN("Failed to drain or release prepared host memory: ", e.what());
    return false;
  }
}

}  // namespace

RegisteredHostCopies::RegisteredHostCopies(sycl::queue& queue, bool enabled)
    : queue_(queue), lock_(registration_mutex, std::defer_lock) {
  if (enabled) {
    lock_.lock();
    if (registrations.empty()) lock_.unlock();
  }
}

HostCopyRange
RegisteredHostCopies::lookup(const void* host, size_t size) const {
  if (!lock_.owns_lock()) return {};
  const auto address = reinterpret_cast<uintptr_t>(host);
  if (size > std::numeric_limits<uintptr_t>::max() - address)
    return {nullptr, true};
  const auto end = address + size;
  bool overlaps = false;
  for (auto& entry : registrations) {
    if (address >= entry.end || entry.begin >= end) continue;
    overlaps = true;
    if (address >= entry.begin && end <= entry.end &&
        entry.context == queue_.get_context() &&
        device_entry(entry, queue_.get_device()) != entry.devices.end())
      return {&entry, true};
  }
  return {nullptr, overlaps};
}

void RegisteredHostCopies::copy(
    RegisteredHostAllocation& allocation,
    void* dst,
    const void* src,
    size_t size) {
  auto& streams = allocation.copies;
  auto where = std::find_if(streams.begin(), streams.end(), [&](const auto& s) {
    return s.queue == queue_;
  });
  if (where == streams.end()) {
    // Reserve event storage before submission can start a DMA.
    streams.push_back({queue_, std::nullopt});
    where = std::prev(streams.end());
  }
  // Torch XPU streams use in-order SYCL queues. The newest event covers all
  // earlier submissions on this queue, including a partially submitted batch.
  where->last = queue_.memcpy(dst, src, size);
}

}  // namespace vllm::xpu

bool xpu_host_register(int64_t ptr, int64_t n_bytes) {
  TORCH_CHECK(n_bytes >= 0, "n_bytes must be non-negative");
  return vllm::xpu::hostRegister(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)),
      static_cast<size_t>(n_bytes));
}

bool xpu_host_unregister(int64_t ptr) {
  if (!ptr) return false;
  return vllm::xpu::hostUnregister(
      reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
}

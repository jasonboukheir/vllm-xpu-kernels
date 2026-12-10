#include <ATen/xpu/CachingHostAllocator.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"
#include "utils/registered_host.h"

namespace vllm {
namespace xpu {

namespace {

inline void record_host_alloc_event_if_possible(void* ptr, const void* hctx) {
  // hctx is only valid when the host memory is actually allocated
  // by PyTorch’s XPU caching host allocator; otherwise,
  // calling recordEvent may be invalid.
  if (ptr != nullptr && hctx != nullptr) {
    at::getHostAllocator(at::kXPU)->record_event(
        ptr, const_cast<void*>(hctx), at::xpu::getCurrentXPUStream());
  }
}

inline void
memcpy_sync(sycl::queue& queue, void* dst, const void* src, size_t n_bytes) {
  queue.memcpy(dst, src, n_bytes).wait();
}

inline void
memcpy_async(sycl::queue& queue, void* dst, const void* src, size_t n_bytes) {
  queue.memcpy(dst, src, n_bytes);
}

inline void async_h2d_with_staging(
    sycl::queue& queue,
    void* dst_device,
    const void* src_host_pageable,
    size_t n_bytes) {
  auto staging = at::getHostAllocator(at::kXPU)->allocate(n_bytes);
  void* staging_ptr = staging.get();
  TORCH_CHECK(staging_ptr, "Failed to allocate pinned host memory for staging");

  std::memcpy(staging_ptr, src_host_pageable, n_bytes);

  memcpy_async(queue, dst_device, staging_ptr, n_bytes);

  // The staging buffer is managed by the allocator,
  // so record the event on it to ensure the staging buffer remains alive
  // until the DMA transfer completes.
  record_host_alloc_event_if_possible(staging_ptr, staging.get_context());
}

}  // namespace

void memcpyHostToDevice(
    void* dst,
    const void* src,
    size_t n_bytes,
    bool async,
    const void* hctx,
    bool is_pinned) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();

  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }

  if (is_pinned) {
    // Pinned host → device: can be transferred via direct asynchronous DMA
    memcpy_async(queue, dst, src, n_bytes);
    // Only record the event if src is pinned memory allocated
    // by the caching host allocator
    record_host_alloc_event_if_possible(const_cast<void*>(src), hctx);
    return;
  }

  // Pageable host → device: requires a staging buffer.
  async_h2d_with_staging(queue, dst, src, n_bytes);
}

void memcpyDeviceToHost(
    void* dst,
    const void* src,
    size_t n_bytes,
    bool async,
    const void* hctx,
    bool is_pinned) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();

  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }

  if (is_pinned) {
    // Device → pinned host: supports asynchronous copies;
    // use recordEvent to defer reuse until the copy completes
    memcpy_async(queue, dst, src, n_bytes);
    record_host_alloc_event_if_possible(dst, hctx);
    return;
  }

  // Device → pageable host: asynchronous copies are unsafe
  // unless you introduce staging plus a completion callback.
  // Async device-to-host copy to non-pinned memory is unsafe;
  // falling back to synchronous to avoid data corruption.");
  memcpy_sync(queue, dst, src, n_bytes);
}

void memcpyDeviceToDevice(
    void* dst, const void* src, size_t n_bytes, bool async) {
  if (n_bytes == 0) return;

  auto& queue = vllm::xpu::vllmGetQueue();
  if (!async) {
    memcpy_sync(queue, dst, src, n_bytes);
    return;
  }
  memcpy_async(queue, dst, src, n_bytes);
}

// The caller must specify whether the host pointer is pinned,
// and provide hctx if the pointer comes from the caching host allocator.
void xpuAsyncMemcpy(
    void* dst,
    const void* src,
    size_t n_bytes,
    xpuMemcpyKind kind,
    const void* hctx,
    bool is_pinned) {
  switch (kind) {
    case HostToDevice:
      memcpyHostToDevice(dst, src, n_bytes, /*async=*/true, hctx, is_pinned);
      break;
    case DeviceToHost:
      memcpyDeviceToHost(dst, src, n_bytes, /*async=*/true, hctx, is_pinned);
      break;
    case DeviceToDevice:
      memcpyDeviceToDevice(dst, src, n_bytes, /*async=*/true);
      break;
    default:
      TORCH_CHECK(false, "Unknown dpcpp memory kind");
  }
}

// Infer which XPU device a USM device pointer was allocated on.
// Returns the device index on success.
//
// NOTE: on Intel GPUs all XPU (sub-)devices share a single SYCL/Level-Zero
// context, so sycl::get_pointer_type() reports usm::alloc::device for a given
// device pointer against EVERY device's context.  A first-match loop over
// get_pointer_type() therefore always returns device 0, no matter which device
// actually owns the allocation.  The DeviceGuard installed by the caller would
// then flip the current device to 0 and vllmGetQueue() would return device 0's
// in-order queue -- a queue with no ordering relationship to the compute stream
// that produced/consumes the data on the true device.  For a D2H KV-cache store
// this silently defeats the stream.wait_stream(compute) fence in gpu_worker.py
// and races the copy against the still-live cache write (nondeterministic
// corruption).  Use get_pointer_device(), which returns the actual owning
// device, and map it back to the c10 device index.
static at::DeviceIndex infer_xpu_device_from_ptr(const void* device_ptr) {
  const int n_devs = c10::xpu::device_count();
  auto ctx = vllm::xpu::vllmGetQueue(0).get_context();
  sycl::device owner = sycl::get_pointer_device(device_ptr, ctx);
  for (int i = 0; i < n_devs; i++) {
    if (vllm::xpu::vllmGetQueue(i).get_device() == owner) {
      return static_cast<at::DeviceIndex>(i);
    }
  }
  TORCH_CHECK(false, "Cannot determine XPU device from pointer");
  return -1;
}

void xpuAsyncMemcpyBatch(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    const uint64_t* sizes,
    int64_t n,
    bool immutable_src) {
  if (n == 0) return;

  // Scan the first non-zero entry to determine copy direction.
  // Also capture the device-side pointer so we can infer which XPU to use.
  const void* device_probe = nullptr;
  bool host_to_device = false;
  bool device_to_device = false;
  for (int64_t i = 0; i < n; i++) {
    if (sizes[i] == 0) continue;
    const void* first_src = reinterpret_cast<const void*>(src_ptrs[i]);
    const void* first_dst = reinterpret_cast<const void*>(dst_ptrs[i]);

    // Use device 0's context as a probe: we only need pointer *type* here,
    // and USM pointer types are consistent across all devices on the same
    // platform (host/unknown are always host; device is always device on its
    // own platform).  The actual device index is resolved below via
    // infer_xpu_device_from_ptr().
    auto probe_ctx = vllm::xpu::vllmGetQueue(0).get_context();
    auto src_type = sycl::get_pointer_type(first_src, probe_ctx);
    auto dst_type = sycl::get_pointer_type(first_dst, probe_ctx);
    bool src_is_host =
        (src_type == sycl::usm::alloc::host ||
         src_type == sycl::usm::alloc::unknown);
    bool dst_is_device = (dst_type == sycl::usm::alloc::device);
    host_to_device = src_is_host && dst_is_device;
    device_to_device = !src_is_host && dst_is_device;
    // Device-side pointer: dst for H2D, src for D2H or D2D.
    device_probe = host_to_device ? first_dst : first_src;
    break;
  }

  if (device_probe == nullptr) return;  // all sizes are zero

  // Infer the target XPU device from the device pointer and set the guard so
  // that vllmGetQueue() returns the correct in-order queue.
  const at::DeviceIndex dev = infer_xpu_device_from_ptr(device_probe);
  const at::DeviceGuard device_guard(at::Device(at::kXPU, dev));

  auto& queue = vllm::xpu::vllmGetQueue();

  RegisteredHostCopies registered(
      queue, !device_to_device && (immutable_src || !host_to_device));
  if (host_to_device) {
    // The public default permits immediate mutation of every host source.
    // Only callers holding immutable pinned ranges through DMA completion
    // may bypass the snapshot, and batches can mix host allocation types.
    const auto ctx = queue.get_context();
    struct Source {
      RegisteredHostAllocation* prepared = nullptr;
      bool snapshot = false;
    };
    std::vector<Source> sources(n);
    size_t staging_bytes = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (sizes[i] == 0) continue;
      auto src = reinterpret_cast<const void*>(src_ptrs[i]);
      const auto range = registered.lookup(src, sizes[i]);
      auto& source = sources[i];
      source.prepared = range.allocation;
      // prepare_for_device_copy may leave get_pointer_type() == unknown.
      // Only a fully covered registration or a native USM host allocation
      // can bypass the caller's immutable-source fallback.
      source.snapshot =
          !immutable_src ||
          (!source.prepared &&
           (range.overlaps_registration ||
            sycl::get_pointer_type(src, ctx) != sycl::usm::alloc::host));
      if (source.snapshot) {
        TORCH_CHECK(
            sizes[i] <= std::numeric_limits<size_t>::max() - staging_bytes,
            "XPU staging size overflow");
        staging_bytes += sizes[i];
      }
    }
    at::DataPtr staging;
    auto* allocator = at::getHostAllocator(at::kXPU);
    if (staging_bytes) {
      staging = allocator->allocate(staging_bytes);
      // The allocator inserts the trailing event when staging is released.
      // Register the stream before enqueue so a partial submit is covered.
      TORCH_CHECK(
          allocator->record_event(
              staging.get(),
              staging.get_context(),
              at::xpu::getCurrentXPUStream(dev)),
          "Failed to register the XPU staging buffer on its copy stream");
    }
    auto* base = static_cast<char*>(staging.get());
    size_t offset = 0;
    for (int64_t i = 0; i < n; ++i) {
      const size_t bytes = sizes[i];
      if (!bytes) continue;
      auto src = reinterpret_cast<const void*>(src_ptrs[i]);
      auto dst = reinterpret_cast<void*>(dst_ptrs[i]);
      if (sources[i].prepared) {
        registered.copy(*sources[i].prepared, dst, src, bytes);
        continue;
      }
      if (sources[i].snapshot) {
        std::memcpy(base + offset, src, bytes);
        src = base + offset;
        offset += bytes;
      }
      queue.memcpy(dst, src, bytes);
    }
  } else {
    // Page classes can differ inside a D2H batch. The registered arena is
    // held through its event, while an ordinary pageable destination must
    // be readable by the caller as soon as the operator returns.
    const auto ctx = queue.get_context();
    for (int64_t i = 0; i < n; i++) {
      size_t sz = static_cast<size_t>(sizes[i]);
      if (sz == 0) continue;

      const void* src = reinterpret_cast<const void*>(src_ptrs[i]);
      void* dst = reinterpret_cast<void*>(dst_ptrs[i]);

      const auto range =
          device_to_device ? HostCopyRange{} : registered.lookup(dst, sz);
      if (range.allocation) {
        registered.copy(*range.allocation, dst, src, sz);
      } else if (
          device_to_device ||
          (!range.overlaps_registration &&
           sycl::get_pointer_type(dst, ctx) == sycl::usm::alloc::host)) {
        queue.memcpy(dst, src, sz);
      } else {
        queue.memcpy(dst, src, sz).wait();
      }
    }
  }
}

}  // namespace xpu
}  // namespace vllm

enum class MemcpyKind : int64_t {
  HostToDevice = 0,
  DeviceToHost = 1,
  DeviceToDevice = 2,
};

void xpu_memcpy_sync(
    int64_t dst_ptr,
    int64_t src_ptr,
    int64_t n_bytes,
    int64_t kind,
    int64_t device) {
  TORCH_CHECK(n_bytes >= 0, "n_bytes must be non-negative");
  if (n_bytes == 0) {
    return;
  }

  if (device >= 0) {
    c10::xpu::check_device_index(static_cast<int>(device));
    c10::xpu::set_device(static_cast<int>(device));
  }

  void* dst = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_ptr));
  const void* src =
      reinterpret_cast<const void*>(static_cast<uintptr_t>(src_ptr));

  switch (static_cast<MemcpyKind>(kind)) {
    case MemcpyKind::HostToDevice:
      vllm::xpu::memcpyHostToDevice(
          dst,
          src,
          static_cast<size_t>(n_bytes),
          /*async=*/false,
          /*hctx=*/nullptr,
          /*is_pinned=*/false);
      break;
    case MemcpyKind::DeviceToHost:
      vllm::xpu::memcpyDeviceToHost(
          dst,
          src,
          static_cast<size_t>(n_bytes),
          /*async=*/false,
          /*hctx=*/nullptr,
          /*is_pinned=*/false);
      break;
    case MemcpyKind::DeviceToDevice:
      vllm::xpu::memcpyDeviceToDevice(
          dst, src, static_cast<size_t>(n_bytes), /*async=*/false);
      break;
    default:
      TORCH_CHECK(
          false, "Unsupported memcpy kind: ", kind, " (0=H2D, 1=D2H, 2=D2D)");
  }
}

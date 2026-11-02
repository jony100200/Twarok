#include "common.cuh"

#include <atomic>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

// Pinned (page-locked) host RAM budget for the general-purpose pinned buffer
// type (ggml_backend_cuda_host_buffer_type -> ggml_cuda_host_malloc, used for
// KV cache / staging buffers). Goal-doc Phase 19: "do not allow a backend to
// page-lock most of system memory". Before this, ggml_cuda_host_malloc() would
// try to pin any requested size with no accounting at all -- the only limit
// was the OS refusing the call.
//
// Does NOT cover ggml-cuda/allreduce.cu's separate cudaHostAlloc site (mapped
// host memory for multi-GPU allreduce staging) -- out of scope while this box
// is single-GPU (see IMPLEMENTATION_PRIORITY.md P4-20).
//
// Default budget: 10% of total system RAM, clamped to [256 MiB, 8 GiB] --
// discovered from the machine, not a bare constant (the RAM query mirrors
// ggml-cpu.cpp's ggml_backend_cpu_device_get_memory()). Override with
// GGML_CUDA_MAX_PINNED_MB for a specific value.

namespace {

std::atomic<uint64_t> g_pinned_bytes{0};

uint64_t query_total_system_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return status.ullTotalPhys;
    }
    return 0;
#else
    long pages     = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return (uint64_t) pages * (uint64_t) page_size;
    }
    return 0;
#endif
}

uint64_t compute_pinned_budget_bytes() {
    const char * env = getenv("GGML_CUDA_MAX_PINNED_MB");
    if (env != nullptr) {
        uint64_t mb = (uint64_t) strtoull(env, nullptr, 10);
        return mb * 1024ull * 1024ull;
    }

    constexpr uint64_t MIN_BUDGET = 256ull * 1024 * 1024;
    constexpr uint64_t MAX_BUDGET = 8ull * 1024 * 1024 * 1024;

    uint64_t total_ram = query_total_system_ram_bytes();
    if (total_ram == 0) {
        // RAM query failed -- fall back to the conservative floor rather than
        // an unbounded budget.
        return MIN_BUDGET;
    }

    uint64_t budget = total_ram / 10; // 10% of system RAM
    if (budget < MIN_BUDGET) {
        return MIN_BUDGET;
    }
    if (budget > MAX_BUDGET) {
        return MAX_BUDGET;
    }
    return budget;
}

uint64_t pinned_budget_bytes() {
    static const uint64_t budget = compute_pinned_budget_bytes();
    return budget;
}

} // namespace

bool ggml_cuda_pinned_budget_try_reserve(size_t size) {
    const uint64_t budget = pinned_budget_bytes();
    uint64_t current = g_pinned_bytes.load(std::memory_order_relaxed);
    for (;;) {
        if (current + size > budget) {
            return false;
        }
        if (g_pinned_bytes.compare_exchange_weak(current, current + size,
                                                  std::memory_order_relaxed)) {
            return true;
        }
        // current was updated by compare_exchange_weak on failure; retry.
    }
}

void ggml_cuda_pinned_budget_release(size_t size) {
    // Never underflow: a size larger than the tracked total would indicate a
    // bug elsewhere, not something to propagate as a wrapped-around counter.
    uint64_t current = g_pinned_bytes.load(std::memory_order_relaxed);
    uint64_t released = (size_t) current < size ? current : (uint64_t) size;
    g_pinned_bytes.fetch_sub(released, std::memory_order_relaxed);
}

uint64_t ggml_cuda_pinned_budget_used_bytes() {
    return g_pinned_bytes.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_pinned_budget_total_bytes() {
    return pinned_budget_bytes();
}

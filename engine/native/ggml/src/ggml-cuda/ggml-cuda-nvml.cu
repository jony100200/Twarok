#include "common.cuh"

#include <cstdio>

// Second, independent free-VRAM probe via NVML (the NVIDIA driver's own memory
// accounting). cudaMemGetInfo can over-report free VRAM under Windows/WDDM --
// it reports what the driver could page in, not what is actually free right
// now (measured 7.8 GB gap on one box: 7455 MiB NVML/nvidia-smi vs 15233 MiB
// raw cudaMemGetInfo, same instant, same GPU). NVML queries the driver's own
// accounting directly and does not have this bias.
//
// Loaded dynamically (nvml.dll / libnvidia-ml.so.1) so a missing or failing
// NVML is a silent no-op, never an error -- see ks-planner.h's "never trust a
// single free-memory probe" rule, which this mirrors at the source.

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace {

struct nvml_memory_probe {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

using nvml_device_probe               = void *;
using nvml_init_fn                    = int (*)();
using nvml_get_handle_by_pci_bus_id_fn = int (*)(const char *, nvml_device_probe *);
using nvml_get_memory_info_fn         = int (*)(nvml_device_probe, nvml_memory_probe *);

constexpr int NVML_SUCCESS_LOCAL = 0;

struct nvml_probe_state {
    bool attempted = false;
    bool usable    = false;
    nvml_get_handle_by_pci_bus_id_fn get_handle_by_pci_bus_id = nullptr;
    nvml_get_memory_info_fn          get_memory_info          = nullptr;
};

nvml_probe_state & ggml_cuda_nvml_state() {
    static nvml_probe_state state;
    if (state.attempted) {
        return state;
    }
    state.attempted = true;

#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("nvml.dll");
    if (lib == nullptr) {
        return state;
    }
    auto init_fn   = reinterpret_cast<nvml_init_fn>(GetProcAddress(lib, "nvmlInit_v2"));
    auto handle_fn = reinterpret_cast<nvml_get_handle_by_pci_bus_id_fn>(GetProcAddress(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto memory_fn = reinterpret_cast<nvml_get_memory_info_fn>(GetProcAddress(lib, "nvmlDeviceGetMemoryInfo"));
#else
    void * lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        return state;
    }
    auto init_fn   = reinterpret_cast<nvml_init_fn>(dlsym(lib, "nvmlInit_v2"));
    auto handle_fn = reinterpret_cast<nvml_get_handle_by_pci_bus_id_fn>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto memory_fn = reinterpret_cast<nvml_get_memory_info_fn>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
#endif

    if (init_fn == nullptr || handle_fn == nullptr || memory_fn == nullptr) {
        return state;
    }
    if (init_fn() != NVML_SUCCESS_LOCAL) {
        return state;
    }

    state.get_handle_by_pci_bus_id = handle_fn;
    state.get_memory_info          = memory_fn;
    state.usable                   = true;
    return state;
}

} // namespace

bool ggml_cuda_nvml_get_free_total(int device, size_t * free, size_t * total) {
    nvml_probe_state & state = ggml_cuda_nvml_state();
    if (!state.usable) {
        return false;
    }

    // device may be a virtual id (MPS-style split); resolve to the physical
    // device the same way the rest of the CUDA backend does before reading
    // its PCI address.
    ggml_cuda_set_device(device);
    int physical_device = -1;
    if (cudaGetDevice(&physical_device) != cudaSuccess) {
        return false;
    }

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, physical_device) != cudaSuccess) {
        return false;
    }

    char pci_bus_id[32];
    snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
             (unsigned) prop.pciDomainID, (unsigned) prop.pciBusID, (unsigned) prop.pciDeviceID);

    nvml_device_probe handle = nullptr;
    if (state.get_handle_by_pci_bus_id(pci_bus_id, &handle) != NVML_SUCCESS_LOCAL) {
        return false;
    }

    nvml_memory_probe mem{};
    if (state.get_memory_info(handle, &mem) != NVML_SUCCESS_LOCAL) {
        return false;
    }

    *free  = (size_t) mem.free;
    *total = (size_t) mem.total;
    return true;
}

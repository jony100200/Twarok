#pragma once

// Multi-GPU topology strategy selection -- goal doc Phase 24. Pure decision
// function (same philosophy as ks-planner.h): no I/O, no probing, no device
// enumeration. Callers measure GPUs and workloads, this picks a strategy.
//
// "Benchmark topology first... never assume two GPUs = twice as fast" is the
// whole point of keeping this a decision function over MEASURED inputs
// rather than a rule hardcoded on GPU count. On this box (single 4060 Ti,
// no second GPU as of 2026-09), every real call degrades to single_gpu --
// that's not a stub, it's the correct answer for the actual hardware.

#include <cstdint>
#include <string>
#include <vector>

namespace ks {

struct gpu_desc {
    std::string name;
    uint64_t    usable_vram_bytes = 0;
};

enum class multi_gpu_strategy : int {
    single_gpu,       // 0 or 1 usable GPU -- nothing to split
    component_split,  // distinct workloads (LLM vs VLM, DiT vs VAE), each own GPU
    layer_split,      // one oversized model, sequential layers across GPUs
    tensor_split,      // one oversized model, split within layers -- needs real bandwidth
    reject,           // does not fit even spread across every GPU
};

const char * multi_gpu_strategy_name(multi_gpu_strategy s);

struct multi_gpu_plan {
    multi_gpu_strategy strategy = multi_gpu_strategy::single_gpu;
    std::string        reason;
};

// `component_needs`: one entry per distinct workload if the caller has more
// than one (e.g. {LLM: 8GB, VLM: 4GB}) -- empty or single-entry means "one
// workload," which rules out component_split by definition.
// `single_model_need_bytes`: the oversized-single-model case; 0 if not
// applicable.
// `inter_gpu_bandwidth_gbps`: measured, not assumed -- PCIe peer-to-peer and
// NVLink differ by an order of magnitude, and tensor_split's frequent
// all-reduce traffic only pays off above roughly the NVLink-class threshold
// (default 100 GB/s); below that, layer_split's far coarser communication
// pattern wins even though it's "less parallel" on paper.
multi_gpu_plan choose_multi_gpu_strategy(
    const std::vector<gpu_desc> & gpus,
    const std::vector<std::pair<std::string, uint64_t>> & component_needs,
    uint64_t single_model_need_bytes,
    double inter_gpu_bandwidth_gbps,
    double tensor_split_bandwidth_threshold_gbps = 100.0);

} // namespace ks

#include "ks-multi-gpu.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>

namespace ks {

const char * multi_gpu_strategy_name(multi_gpu_strategy s) {
    switch (s) {
        case multi_gpu_strategy::single_gpu:      return "single_gpu";
        case multi_gpu_strategy::component_split: return "component_split";
        case multi_gpu_strategy::layer_split:     return "layer_split";
        case multi_gpu_strategy::tensor_split:    return "tensor_split";
        case multi_gpu_strategy::reject:          return "reject";
    }
    return "unknown";
}

static std::string gb(uint64_t bytes) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f", (double) bytes / (1024.0 * 1024.0 * 1024.0));
    return std::string(buf);
}

multi_gpu_plan choose_multi_gpu_strategy(
        const std::vector<gpu_desc> & gpus,
        const std::vector<std::pair<std::string, uint64_t>> & component_needs,
        uint64_t single_model_need_bytes,
        double inter_gpu_bandwidth_gbps,
        double tensor_split_bandwidth_threshold_gbps) {
    multi_gpu_plan pl;

    if (gpus.size() < 2) {
        pl.strategy = multi_gpu_strategy::single_gpu;
        pl.reason   = gpus.empty() ? "no GPU available"
                                    : "only one usable GPU -- nothing to split across";
        return pl;
    }

    // Distinct workloads that each fit on their OWN gpu, independently --
    // component_split requires distinct 1-to-1 placement verifying per-device capacity.
    if (component_needs.size() > 1 && component_needs.size() <= gpus.size()) {
        std::vector<std::pair<std::string, uint64_t>> sorted_needs = component_needs;
        std::sort(sorted_needs.begin(), sorted_needs.end(),
                  [](const auto & a, const auto & b) { return a.second > b.second; });
        std::vector<bool> gpu_assigned(gpus.size(), false);
        bool all_assigned = true;
        for (const auto & [name, need] : sorted_needs) {
            int best_gpu = -1;
            uint64_t best_slack = std::numeric_limits<uint64_t>::max();
            for (size_t gi = 0; gi < gpus.size(); ++gi) {
                if (!gpu_assigned[gi] && gpus[gi].usable_vram_bytes >= need) {
                    uint64_t slack = gpus[gi].usable_vram_bytes - need;
                    if (slack < best_slack) {
                        best_slack = slack;
                        best_gpu = (int) gi;
                    }
                }
            }
            if (best_gpu >= 0) {
                gpu_assigned[best_gpu] = true;
            } else {
                all_assigned = false;
                break;
            }
        }
        if (all_assigned) {
            pl.strategy = multi_gpu_strategy::component_split;
            pl.reason   = std::to_string(component_needs.size()) +
                          " distinct workloads each fit on their own GPU -- "
                          "no cross-GPU communication needed per inference step";
            return pl;
        }
    }

    if (single_model_need_bytes > 0) {
        uint64_t total_vram = 0;
        for (const auto & g : gpus) {
            total_vram += g.usable_vram_bytes;
        }

        if (single_model_need_bytes > total_vram) {
            pl.strategy = multi_gpu_strategy::reject;
            pl.reason   = "model needs " + gb(single_model_need_bytes) +
                          " GB, only " + gb(total_vram) +
                          " GB usable across all GPUs combined";
            return pl;
        }

        if (inter_gpu_bandwidth_gbps >= tensor_split_bandwidth_threshold_gbps) {
            pl.strategy = multi_gpu_strategy::tensor_split;
            pl.reason   = "measured inter-GPU bandwidth (" +
                          std::to_string((int) inter_gpu_bandwidth_gbps) +
                          " GB/s) clears the tensor_split threshold (" +
                          std::to_string((int) tensor_split_bandwidth_threshold_gbps) +
                          " GB/s) -- worth the frequent all-reduce traffic";
        } else {
            pl.strategy = multi_gpu_strategy::layer_split;
            pl.reason   = "measured inter-GPU bandwidth (" +
                          std::to_string((int) inter_gpu_bandwidth_gbps) +
                          " GB/s) is below the tensor_split threshold (" +
                          std::to_string((int) tensor_split_bandwidth_threshold_gbps) +
                          " GB/s) -- layer_split's coarser communication pattern wins";
        }
        return pl;
    }

    pl.strategy = multi_gpu_strategy::single_gpu;
    pl.reason   = "multiple GPUs available but no multi-GPU workload described -- "
                  "nothing to split";
    return pl;
}

} // namespace ks

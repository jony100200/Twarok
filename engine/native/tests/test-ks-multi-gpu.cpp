// Unit tests for multi-GPU topology strategy selection. No devices, no I/O
// -- pure decision function on measured/described inputs.

#include "ks-multi-gpu.h"

#include <cstdio>
#include <string>

static int g_fail = 0;

static void ok(bool cond, const std::string & what) {
    if (!cond) {
        printf("  FAIL  %s\n", what.c_str());
        g_fail++;
    } else {
        printf("  ok    %s\n", what.c_str());
    }
}

static constexpr uint64_t GB = 1024ull * 1024 * 1024;

int main() {
    printf("choose_multi_gpu_strategy:\n");

    {
        // This box, today: one GPU, no second card.
        std::vector<ks::gpu_desc> gpus = { { "RTX 4060 Ti", 14 * GB } };
        auto pl = ks::choose_multi_gpu_strategy(gpus, {}, 0, 0.0);
        ok(pl.strategy == ks::multi_gpu_strategy::single_gpu, "one GPU -> single_gpu (this box's actual case)");
    }
    {
        auto pl = ks::choose_multi_gpu_strategy({}, {}, 0, 0.0);
        ok(pl.strategy == ks::multi_gpu_strategy::single_gpu, "zero GPUs -> single_gpu, not reject");
    }
    {
        // Two GPUs, two distinct workloads, each fits its own card.
        std::vector<ks::gpu_desc> gpus = { { "gpu0", 10 * GB }, { "gpu1", 8 * GB } };
        std::vector<std::pair<std::string, uint64_t>> components = {
            { "llm", 8 * GB }, { "vlm", 4 * GB },
        };
        auto pl = ks::choose_multi_gpu_strategy(gpus, components, 0, 0.0);
        ok(pl.strategy == ks::multi_gpu_strategy::component_split, "two workloads, each fits a GPU -> component_split");
    }
    {
        // Two GPUs, two workloads, both would fit on gpu0 individually, but gpu1 is too small.
        // MUST NOT assign both to gpu0 or select component_split.
        std::vector<ks::gpu_desc> gpus = { { "gpu0", 14 * GB }, { "gpu1", 4 * GB } };
        std::vector<std::pair<std::string, uint64_t>> components = {
            { "llm", 12 * GB }, { "vlm", 8 * GB },
        };
        auto pl = ks::choose_multi_gpu_strategy(gpus, components, 0, 0.0);
        ok(pl.strategy != ks::multi_gpu_strategy::component_split, "gpu1 too small for second workload -> no component_split");
    }
    {
        // One oversized model, low inter-GPU bandwidth (PCIe-class) -> layer_split.
        std::vector<ks::gpu_desc> gpus = { { "gpu0", 16 * GB }, { "gpu1", 16 * GB } };
        auto pl = ks::choose_multi_gpu_strategy(gpus, {}, 24 * GB, 25.0 /* GB/s, PCIe4 x16-ish */);
        ok(pl.strategy == ks::multi_gpu_strategy::layer_split, "low bandwidth + oversized model -> layer_split");
    }
    {
        // Same, but NVLink-class bandwidth -> tensor_split.
        std::vector<ks::gpu_desc> gpus = { { "gpu0", 16 * GB }, { "gpu1", 16 * GB } };
        auto pl = ks::choose_multi_gpu_strategy(gpus, {}, 24 * GB, 300.0 /* GB/s, NVLink-class */);
        ok(pl.strategy == ks::multi_gpu_strategy::tensor_split, "high bandwidth + oversized model -> tensor_split");
    }
    {
        // Model too big even for every GPU combined.
        std::vector<ks::gpu_desc> gpus = { { "gpu0", 8 * GB }, { "gpu1", 8 * GB } };
        auto pl = ks::choose_multi_gpu_strategy(gpus, {}, 64 * GB, 300.0);
        ok(pl.strategy == ks::multi_gpu_strategy::reject, "model exceeds total VRAM across all GPUs -> reject");
    }
    {
        ok(std::string(ks::multi_gpu_strategy_name(ks::multi_gpu_strategy::component_split)) == "component_split",
           "multi_gpu_strategy_name(component_split)");
    }

    if (g_fail > 0) {
        printf("%d test(s) FAILED\n", g_fail);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}

// Unit tests for the model-data taxonomy. No GPU, no I/O.

#include "ks-tensor-class.h"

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

int main() {
    printf("tensor_class:\n");

    ok(ks::default_preferred_tier(ks::tensor_class::lookup_table) == ks::tier::nvme,
       "lookup_table prefers nvme, not vram (Phase 5)");
    ok(ks::default_preferred_tier(ks::tensor_class::dense_compute) == ks::tier::vram,
       "dense_compute prefers vram");
    ok(ks::default_preferred_tier(ks::tensor_class::temp_workspace) == ks::tier::pinned_ram,
       "temp_workspace prefers pinned_ram, cheap and transient");

    ok(ks::eviction_priority(ks::tensor_class::temp_workspace) <
       ks::eviction_priority(ks::tensor_class::routed_expert),
       "temp_workspace evicts before routed_expert");
    ok(ks::eviction_priority(ks::tensor_class::routed_expert) <
       ks::eviction_priority(ks::tensor_class::vae),
       "routed_expert evicts before VAE (AGENTS.md: VAE never below FP16)");
    ok(ks::eviction_priority(ks::tensor_class::vae) <
       ks::eviction_priority(ks::tensor_class::kv_cache),
       "VAE evicts before KV cache");
    ok(ks::eviction_priority(ks::tensor_class::kv_cache) <
       ks::eviction_priority(ks::tensor_class::recurrent_state),
       "KV cache evicts before recurrent state (Phase 13: more sensitive, protect it most)");

    ok(std::string(ks::tensor_class_name(ks::tensor_class::routed_expert)) == "ROUTED_EXPERT",
       "tensor_class_name(routed_expert)");
    ok(std::string(ks::tensor_class_name(ks::tensor_class::recurrent_state)) == "RECURRENT_STATE",
       "tensor_class_name(recurrent_state)");

    if (g_fail > 0) {
        printf("%d test(s) FAILED\n", g_fail);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}

// Unit tests for KSKVManager -- a named-policy layer over existing KV
// mechanisms (cache_type_k/v, kv_unified, cache_disk_path). No GPU, no I/O.

#include "ks-kv-manager.h"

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
    {
        common_params params;
        params.n_parallel = 2;
        ok(common_context_params_to_llama(params).n_seq_max == 2, "no decisions: retain chat sequence count");
        params.n_seq_decision = 8;
        ok(common_context_params_to_llama(params).n_seq_max == 10, "decision branches: reserve extra context sequences");
    }
    printf("kv_policy:\n");
    {
        common_params params;
        ks::apply_kv_policy(params, ks::kv_policy::full);
        ok(params.cache_type_k == GGML_TYPE_F16, "full: cache_type_k == F16");
        ok(params.cache_type_v == GGML_TYPE_F16, "full: cache_type_v == F16");
    }
    {
        common_params params;
        ks::apply_kv_policy(params, ks::kv_policy::q8);
        ok(params.cache_type_k == GGML_TYPE_Q8_0, "q8: cache_type_k == Q8_0");
        ok(params.cache_type_v == GGML_TYPE_Q8_0, "q8: cache_type_v == Q8_0");
    }
    {
        common_params params;
        ks::apply_kv_policy(params, ks::kv_policy::q4);
        ok(params.cache_type_k == GGML_TYPE_Q4_0, "q4: cache_type_k == Q4_0");
        ok(params.cache_type_v == GGML_TYPE_Q4_0, "q4: cache_type_v == Q4_0");
    }
    {
        common_params params;
        ks::apply_kv_policy(params, ks::kv_policy::exact_tiered, "/tmp/kvcache");
        ok(params.cache_type_k == GGML_TYPE_F16, "exact_tiered: cache_type_k == F16 (no precision loss)");
        ok(params.kv_unified == true, "exact_tiered: kv_unified == true (cross-slot prefix reuse)");
        ok(params.cache_disk_path == "/tmp/kvcache", "exact_tiered: cache_disk_path set from arg");
    }
    {
        // exact_tiered without a disk path leaves params.cache_disk_path
        // untouched (caller's own choice, e.g. already set elsewhere or
        // deliberately GPU+RAM only).
        common_params params;
        params.cache_disk_path = "/already/set";
        ks::apply_kv_policy(params, ks::kv_policy::exact_tiered);
        ok(params.cache_disk_path == "/already/set", "exact_tiered: empty arg leaves existing cache_disk_path alone");
    }
    {
        common_params params;
        bool threw = false;
        try {
            ks::apply_kv_policy(params, ks::kv_policy::approximate_sparse);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        ok(threw, "approximate_sparse: throws rather than silently no-op'ing");
    }
    {
        ok(std::string(ks::kv_policy_name(ks::kv_policy::full)) == "FULL", "kv_policy_name(full)");
        ok(std::string(ks::kv_policy_name(ks::kv_policy::exact_tiered)) == "EXACT_TIERED", "kv_policy_name(exact_tiered)");
    }

    if (g_fail > 0) {
        printf("%d test(s) FAILED\n", g_fail);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}

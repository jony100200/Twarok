#pragma once

// KSKVManager -- named KV-cache policy levels over pieces that already exist
// (goal doc Phase 14). This is an organizing layer, not new mechanism: every
// policy below maps onto flags common/arg.cpp already parses and
// tools/server already implements (cache_type_k/v, kv_unified,
// cache_disk_path). See IMPLEMENTATION_PRIORITY.md P2-13.

#include "common.h"
#include "ks-planner.h"

#include <stdexcept>
#include <string>

namespace ks {

enum class kv_policy {
    full,               // unquantized KV, GPU-resident. Reference correctness.
    q8,                 // Q8_0 KV. Measured -12% speed vs f16 when VRAM-rich
                         // (see memory: KV doctrine flipped to f16-default) --
                         // pick this only under real VRAM pressure (n-cpu-moe).
    q4,                 // Q4_0 KV. More aggressive, same caveat as q8.
    exact_tiered,        // GPU = bounded active working set, RAM/disk = complete
                         // authoritative history, nothing deleted. Maps onto
                         // --cache-disk (already shipped, LRU-evicted, restore
                         // proven 0.596s) + --kv-unified for cross-slot reuse.
                         // Preferred path for coding/tool-use/agent work per
                         // Phase 14.
    approximate_sparse,  // NOT IMPLEMENTED. Phase 14: "Approximate/predictive
                         // KV should remain experimental until quality is
                         // proven." No approximate/predictive eviction exists
                         // in this tree. apply_kv_policy() throws rather than
                         // silently falling back to a different policy --
                         // never claim a capability that doesn't exist.
};

inline const char * kv_policy_name(kv_policy p) {
    switch (p) {
        case kv_policy::full:               return "FULL";
        case kv_policy::q8:                 return "Q8";
        case kv_policy::q4:                 return "Q4";
        case kv_policy::exact_tiered:        return "EXACT_TIERED";
        case kv_policy::approximate_sparse:  return "APPROXIMATE_SPARSE";
    }
    return "UNKNOWN";
}

// Applies `policy` onto `params` in place. `cache_disk_path` is only used by
// exact_tiered (empty = caller already set params.cache_disk_path, or is
// choosing not to enable the disk tier -- exact_tiered still works GPU+RAM
// only, just without the "complete history never deleted" disk backstop).
inline void apply_kv_policy(common_params & params, kv_policy policy,
                            const std::string & cache_disk_path = "") {
    switch (policy) {
        case kv_policy::full:
            params.cache_type_k = GGML_TYPE_F16;
            params.cache_type_v = GGML_TYPE_F16;
            return;

        case kv_policy::q8:
            params.cache_type_k = GGML_TYPE_Q8_0;
            params.cache_type_v = GGML_TYPE_Q8_0;
            return;

        case kv_policy::q4:
            params.cache_type_k = GGML_TYPE_Q4_0;
            params.cache_type_v = GGML_TYPE_Q4_0;
            return;

        case kv_policy::exact_tiered:
            params.cache_type_k = GGML_TYPE_F16;
            params.cache_type_v = GGML_TYPE_F16;
            params.kv_unified   = true;
            if (!cache_disk_path.empty()) {
                params.cache_disk_path = cache_disk_path;
            }
            return;

        case kv_policy::approximate_sparse:
            throw std::runtime_error(
                "ks::kv_policy::approximate_sparse is not implemented -- "
                "goal doc Phase 14 keeps approximate/predictive KV "
                "experimental until quality is proven. Use exact_tiered.");
    }
}

// Milestone 3: Cost-based KV restore decision.
// If reading from source_tier costs more than recomputing, returns choice == prefill.
inline kv_restore_decision should_restore_kv(
        uint64_t n_tokens,
        uint64_t bytes_per_token,
        tier source_tier,
        double prefill_tok_per_sec) {
    return choose_kv_restore_or_prefill(n_tokens, bytes_per_token, source_tier, prefill_tok_per_sec);
}

} // namespace ks

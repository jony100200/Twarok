#pragma once

// Global hot-expert cache -- goal doc Phase 6/7/8: track usage, classify
// hot/warm/cold, decide where an MoE expert request should execute.
//
// HONEST SCOPE: this is the tracking + classification MECHANISM, not a
// claim to have solved adaptive MoE placement. Both known reference
// techniques for the actual placement policy are already measured-and-
// rejected on this hardware class (Colibri-style NVMe-per-expert-copy: ~0%
// gain with AVX-512 CPU; upstream's own moe-cache-v2-pr: regresses -3% to
// -31% on GTX-1080-Ti-class hardware) -- see LLAMA_BACKEND_AUDIT.md. What
// this file provides is real usage-tracking bookkeeping and a threshold-
// based classifier a caller can start from and RE-TUNE against actual
// measurement on this box, which is the genuinely open, unsolved part.
// Nothing here is wired into a live MoE dispatch path.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ks {

enum class expert_heat : int { hot, warm, cold };

const char * expert_heat_name(expert_heat h);

// Where a request for one expert should be satisfied, and why -- mirrors
// Phase 6's exact decision list.
enum class expert_route : int {
    already_gpu,      // resident, just execute
    ram_to_gpu,       // stage from RAM then execute
    execute_on_cpu,   // skip the GPU entirely for this call
    ssd_to_ram_cpu,   // cold path, CPU execution
    ssd_to_ram_gpu,   // cold path, GPU execution
    remote_worker,    // Phase 25-adjacent; not implemented, listed for completeness
};

const char * expert_route_name(expert_route r);

struct expert_stats {
    uint64_t calls               = 0;
    uint64_t cache_hits          = 0;
    uint64_t cache_misses        = 0;
    double   last_access_s       = 0.0;  // monotonic clock, caller's units
    double   reuse_interval_s    = 0.0;  // running average gap between calls
    uint64_t bytes_transferred   = 0;
    double   cpu_compute_time_s  = 0.0;
    double   gpu_compute_time_s  = 0.0;
    double   ssd_read_time_s     = 0.0;
    uint32_t routing_heat        = 0;     // Colibrì frequency counter with half-life decay
    uint32_t last_clock_tick     = 0;     // LFRU clock counter

    double hit_rate() const {
        const uint64_t total = cache_hits + cache_misses;
        return total > 0 ? (double) cache_hits / (double) total : 0.0;
    }
};

// Thresholds a caller can override after measuring this box's actual
// behavior -- these starting values are NOT a validated tuning, only a
// reasonable place to begin (matches the file's own honest-scope note).
struct heat_thresholds {
    double hot_reuse_interval_s  = 1.0;   // reused within 1s of last call -> hot
    double warm_reuse_interval_s = 30.0;  // reused within 30s -> warm; slower -> cold
    uint64_t hot_min_calls       = 3;     // need a few calls before "hot" means anything
};

expert_heat classify_heat(const expert_stats & stats, const heat_thresholds & thresholds = {});

// Colibrì LFRU score: frequency dominates (<< 8), recency breaks close ties (0..255).
uint64_t lfru_score(const expert_stats & stats, uint32_t clock);

// Colibrì promotion hysteresis: requires cold + 25% margin + 4 hits to prevent ping-pong.
bool should_promote(uint32_t hot_heat, uint32_t cold_heat);
bool should_promote_lfru(const expert_stats & candidate, const expert_stats & incumbent, uint32_t clock);

// Half-life decay for routing heat counters.
void decay_heat(expert_stats & stats);

// Decides where to route ONE expert request given its tracked stats and
// current resource pressure. `expert_resident_on_gpu` / `expert_resident_in_ram`
// are the caller's own residency truth (this class only tracks usage, never
// owns placement state itself). `gpu_has_room` / `cpu_execution_viable` are
// likewise caller-measured, not guessed.
expert_route choose_expert_route(
    const expert_stats & stats,
    bool expert_resident_on_gpu,
    bool expert_resident_in_ram,
    bool gpu_has_room,
    bool cpu_execution_viable,
    const heat_thresholds & thresholds = {});

struct execution_timings {
    uint64_t expert_bytes           = 0;
    double   pcie_bandwidth_bytes_s = 13.22e9; // measured pinned_ram bandwidth on RTX 4060 Ti
    double   gpu_compute_time_ms    = 0.0;
    double   cpu_compute_time_ms    = 0.0;
};

// Milestone 4: FreeToken-style measured CPU/PCIe MoE balancing.
// Dynamically compares: (transfer_time + gpu_compute_time) vs cpu_compute_time.
expert_route choose_expert_route_cost_based(
    const expert_stats & stats,
    bool expert_resident_on_gpu,
    bool expert_resident_in_ram,
    bool gpu_has_room,
    const execution_timings & timings,
    const heat_thresholds & thresholds = {});

// Simple in-process tracker. Not thread-safe by design (callers already
// have their own serialization around expert dispatch); keep it that way
// rather than adding locking nothing here needs yet.
class expert_tracker {
public:
    expert_stats & record_call(const std::string & expert_id, double now_s, bool was_hit, uint32_t clock_tick = 0);
    const expert_stats * find(const std::string & expert_id) const;
    std::vector<std::pair<std::string, expert_heat>> classify_all(
        const heat_thresholds & thresholds = {}) const;

    // Apply half-life decay to all tracked experts.
    void decay_all();

    // Check if `candidate_id` warrants swapping with the coldest resident expert in `resident_ids`.
    // Returns the resident ID to evict, or empty string if no swap warrants promotion.
    std::string pick_swap_candidate(
        const std::string & candidate_id,
        const std::vector<std::string> & resident_ids,
        uint32_t current_clock) const;

private:
    std::unordered_map<std::string, expert_stats> stats_;
};

} // namespace ks

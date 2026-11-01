#pragma once

// KS Adaptive Execution & Memory Planner -- shared core.
//
// Premise: "does the model fit in VRAM" is the wrong question. VRAM is the
// fastest tier of a ladder, not a hard wall. The planner places bytes down that
// ladder and degrades on purpose instead of failing:
//
//     vram -> pinned_ram -> host_ram -> nvme -> lan
//
// Two rules the rest of the system depends on:
//
//   1. NEVER TRUST A SINGLE FREE-MEMORY PROBE. On Windows/WDDM cudaMemGetInfo
//      over-reports free VRAM (7.8 GB measured on the 4060 Ti box). ggml's
//      CUDA backend returns that number raw -- its only correction is fenced
//      behind `#if defined(__linux__)` -- and common_fit_params() plans
//      straight against it. Planning into memory that is not there does not
//      raise; it pages, at a measured 4.3x. reconcile() takes several probes
//      and keeps the SMALLEST free value, and reports the disagreement.
//
//   2. NEVER DEGRADE SILENTLY. Any choice that can change output carries a
//      non-empty quality_note and sets degraded=true. A caller may accept a
//      worse result; it may not be given one without being told.
//
// This file is deliberately dependency-free (C++17 + the standard library, no
// ggml/llama/CUDA headers) so the SAME source drops into KS_stable-diffusion.cpp
// unchanged, and so the decision logic is unit-testable with no GPU present.
// Keep it that way: probing belongs to the caller, deciding belongs here.

#include <cstdint>
#include <string>
#include <vector>

namespace ks {

// ---------------------------------------------------------------- tiers ----

// Ordered fastest-first. The planner walks DOWN this ladder.
enum class tier : int {
    vram = 0,     // device memory
    pinned_ram,   // page-locked host memory, DMA-reachable without a copy
    host_ram,     // ordinary system memory
    nvme,         // local SSD
    lan,          // another machine on the network
    COUNT,
};

const char * tier_name(tier t);

// Relative cost of reading a byte from a tier, as a multiple of vram bandwidth.
// Calibrated 2026-09-09 on THIS box (RTX 4060 Ti 16GB, 288 GB/s GDDR6 spec
// baseline) with real transfers, not assumed PCIe-spec numbers -- still only
// a starting point for other hardware, but no longer a guess for this one.
// vram/pinned_ram/host_ram: torch cudaMemcpy benchmark, 512MB, 20 reps,
// warm cache, this GPU/driver. nvme: rupayan_core.hardware.probe.
// measure_disk_throughput() sequential single-queue-depth write (both
// fsync'd and plain-buffered runs landed at ~97-141 MB/s across 128MB/
// 512MB/1024MB payloads on D:, disk 2, "EDILOCA EN855" NVMe -- consistent
// and reproducible, just far under this drive's marketed sequential spec;
// treat as this-drive-this-day, not a generic NVMe number.
//
// lan: MEASURED 2026-09-17, replacing a 250.0 estimate that was wrong by ~11x.
// 250.0 implied 1152 MB/s, i.e. 10 gigabit ethernet. The fabric is 1 GbE
// (a measured Linux helper link, with observed 1000Mb/s wired throughput), so
// the planner believed the LAN tier was NINE TIMES FASTER than local NVMe
// when it is in fact slightly SLOWER. Any placement choosing between a local
// disk spill and a remote node would have wrongly preferred the network.
//
// The value below is derived through ggml RPC itself, not from a synthetic
// transfer, because tier::lan exists to price exactly that path: the
// rpc-server journal recorded ~29 set_tensor writes in ~9 s with sampled
// payloads of 11-41 MB (7 files, 221 MB total, hash-verified), i.e. ~102 MB/s
// -- essentially 1 GbE line rate. 288 GB/s / 0.102 GB/s = 2824.
//
// Caveat worth keeping: this is SUSTAINED BULK TRANSFER of weights. It is not
// the cost of chatty per-token traffic, which upstream reports collapsing to
// 30-50 Mb/s on dense models offloading to RAM. End-to-end we measured a 2B
// dense model at 2.3 s on the local GPU, 4.3 s on local CPU and 14.1 s over
// RPC -- 6x slower than the GPU. Treat tier::lan as "cheap enough to hold
// bytes that would otherwise not fit", never as "cheap enough to compute on".
struct tier_costs {
    double relative_cost[(int) tier::COUNT] = {
        1.0,     // vram        -- 288 GB/s (spec)
        21.8,    // pinned_ram  -- measured 13.22 GB/s
        48.6,    // host_ram    -- measured 5.93 GB/s
        2268.0,  // nvme        -- measured ~127 MB/s sustained (this drive)
        2824.0,  // lan         -- measured ~102 MB/s over 1 GbE (see above)
    };
};

// ------------------------------------------------------------- probing ----

// One observation of one memory pool. Callers produce these; the planner never
// probes anything itself.
struct probe {
    std::string source;             // "cudaMemGetInfo", "nvml", "sysinfo", ...
    uint64_t    free_bytes  = 0;
    uint64_t    total_bytes = 0;
    bool        valid       = false;
};

// The reconciled, trustworthy view of one pool.
struct budget {
    uint64_t    total_bytes   = 0;
    uint64_t    free_bytes    = 0;  // MINIMUM across valid probes, never the max
    uint64_t    reserve_bytes = 0;  // headroom we refuse to plan into
    uint64_t    usable_bytes  = 0;  // free - reserve, floored at 0
    std::string free_source;        // which probe supplied free_bytes
    uint64_t    disagreement_bytes = 0;   // max free - min free
    bool        sources_disagree   = false;
    bool        measured           = false; // false => no valid probe at all
    std::string note;
};

// Combine probes conservatively. With no valid probe, measured=false and
// usable_bytes=0 -- callers must then plan for the unknown case, not assume
// room. `disagreement_warn_bytes` is the gap above which disagreement is worth
// surfacing; pass 0 to flag any disagreement at all.
budget reconcile(const std::vector<probe> & probes,
                 uint64_t reserve_bytes,
                 uint64_t disagreement_warn_bytes = 256ull * 1024 * 1024);

// ------------------------------------------------------- VRAM budget ----
//
// Why this exists: TODO item 3. A compute-time CUDA allocation that cannot grow
// the VMM pool does not return a recoverable error, it aborts the process
// (ggml_cuda_error -> GGML_ABORT). KS deliberately runs close to VRAM limits,
// so that abort is a real production risk rather than a theoretical one.
//
// The rule: the compute workspace and the emergency reserve are subtracted
// FIRST and are never available to KV growth or expert caching. A caller that
// wants a bigger KV cache than fits gets a smaller allowance, never a smaller
// compute workspace. That ordering is the whole point, so it lives here rather
// than in each caller.

struct vram_reservations {
    uint64_t weights_bytes           = 0;  // resident model
    uint64_t kv_budget_bytes         = 0;  // desired KV ceiling
    uint64_t expert_cache_bytes      = 0;  // desired MoE expert cache
    uint64_t compute_workspace_bytes = 0;  // measured, e.g. ggml_backend_sched_get_buffer_size
    uint64_t emergency_bytes         = 0;  // headroom for fragmentation and transient spikes
};

struct vram_budget {
    uint64_t total_bytes            = 0;
    uint64_t free_bytes             = 0;
    vram_reservations requested;

    // Never spendable by KV or expert caching, whatever they ask for.
    uint64_t protected_bytes         = 0;  // compute workspace + emergency
    uint64_t placement_bytes         = 0;  // what weights + KV + expert cache may use
    uint64_t kv_allowed_bytes        = 0;
    uint64_t expert_cache_allowed_bytes = 0;
    uint64_t headroom_bytes          = 0;  // placement room left over
    uint64_t shortfall_bytes         = 0;  // requested - allowed, per bucket

    bool        fits = false;
    std::string reason;
};

// Pure decision function, same rules as plan_execution(): no I/O, no globals,
// no probing. `free_bytes` is expected to already be the reconciled minimum from
// budget::free_bytes, never a raw cudaMemGetInfo number.
vram_budget plan_vram_budget(const vram_reservations & r, uint64_t free_bytes);

std::string to_json(const vram_budget & b);

// --------------------------------------------------------------- plans ----

struct tier_capacity {
    tier     t             = tier::vram;
    uint64_t usable_bytes  = 0;
    bool     available     = false;
};

enum class mode : int {
    full_residency,     // everything in vram -- fastest
    staged,             // sequential residency; output-preserving
    staged_aggressive,  // staged + tiled decode; NOT output-preserving
    spill,              // resident where it fits, remainder down the ladder
    reject,             // cannot run safely here
};

const char * mode_name(mode m);

struct placement {
    tier     t     = tier::vram;
    uint64_t bytes = 0;
};

struct plan {
    mode                   m              = mode::reject;
    bool                   staged         = false;
    bool                   tiled_decode   = false;
    std::vector<placement> placements;
    uint64_t               need_bytes     = 0;
    uint64_t               resident_bytes = 0;   // the part living in vram
    uint64_t               spilled_bytes  = 0;   // everything below vram
    double                 predicted_cost = 1.0; // 1.0 == full vram residency
    std::string            reason;
    std::string            quality_note;         // empty unless output may change
    bool                   degraded       = false;
};

struct options {
    // Peak when staged. 0 => derive from staged_ratio.
    uint64_t   staged_need_bytes = 0;
    // Measured on anima_q6k (3502/4601 MB, 2026-07-09): staged peak is 0.76 of
    // full. Model-specific -- override when the catalog knows better.
    double     staged_ratio      = 0.76;
    // Tiled decode's extra saving is model-dependent and was ~0 on anima, where
    // the VAE was not the spike. Small conservative credit so aggressive mode is
    // only picked when it plausibly changes the verdict.
    double     aggressive_ratio  = 0.70;
    bool       allow_tiled_decode = true;
    bool       allow_spill        = true;
    tier_costs costs;
};

// Pure decision function: no I/O, no globals, no probing. Same mode vocabulary
// as rupayan_core/runtime/direct/execution_planner.py so the Python and C++
// planners cannot drift apart in what they call things.
plan plan_execution(uint64_t need_bytes,
                    const std::vector<tier_capacity> & tiers,
                    const options & opts = options());

// Stable JSON for telemetry and job metadata. Hand-rolled: no json dependency,
// because this file also has to compile inside sd.cpp.
std::string to_json(const budget & b);
std::string to_json(const plan & p);

// ------------------------------------------------------- remote vs local ---
// Phase 25: "before remote state movement calculate transfer cost versus
// local recompute cost. Choose whichever is cheaper." plan_execution()
// already prices tier::lan into the ladder (2824x relative cost, measured)
// and will only spill there when nothing faster fits -- this is the
// narrower remaining piece: an explicit transfer-vs-recompute call for a
// caller that already knows both costs (e.g. "reuse this shared KV prefix
// over the network" vs "just reprocess the prompt locally").

enum class remote_choice : int { transfer, recompute };

struct remote_decision {
    remote_choice choice = remote_choice::recompute;
    std::string   reason;
};

// Pure comparison, no I/O: `bytes` at `lan_bandwidth_mbps` (megabits/sec, so
// callers can pass a directly-measured link speed) versus recompute at
// `recompute_cost_ms`. Ties go to recompute -- reprocessing locally has no
// failure mode a stalled/dropped transfer does, so it's the safer default
// when the two are equal.
remote_decision choose_transfer_or_recompute(
    uint64_t bytes, double lan_bandwidth_mbps, double recompute_cost_ms);

// ------------------------------------------------ KV restore vs prefill ---
// Milestone 3: Transfer cost > recompute cost -> re-prefill instead.
// Pure comparison, no I/O.
enum class kv_restore_choice : int { restore, prefill };

struct kv_restore_decision {
    kv_restore_choice choice = kv_restore_choice::prefill;
    double            restore_time_ms = 0.0;
    double            prefill_time_ms = 0.0;
    std::string       reason;
};

// Pure comparison, no I/O:
// Calculates estimated restore time across source_tier vs prompt recompute time at prefill_tok_per_sec.
// Ties favor prefill (safe default, avoids I/O stalls, bus contention, and warms attention weights).
kv_restore_decision choose_kv_restore_or_prefill(
    uint64_t n_tokens,
    uint64_t bytes_per_token,
    tier source_tier,
    double prefill_tok_per_sec,
    double vram_bandwidth_bytes_s = 288.0e9,
    const tier_costs & costs = tier_costs());

// --------------------------------------------- MoE expert CPU vs GPU stage ---
// Milestone 4: FreeToken-style runtime cost model:
// (transfer_cost + gpu_compute_time) vs cpu_compute_time.
enum class expert_execution_choice : int {
    stage_to_gpu,
    execute_on_cpu,
};

struct expert_execution_decision {
    expert_execution_choice choice = expert_execution_choice::execute_on_cpu;
    double                  gpu_stage_time_ms = 0.0;
    double                  cpu_time_ms = 0.0;
    std::string             reason;
};

// Pure comparison, no I/O:
// Calculates whether transferring expert_bytes across PCIe at pcie_bandwidth_bytes_s + gpu_compute_time_ms
// is faster than running directly on CPU at cpu_compute_time_ms.
expert_execution_decision choose_expert_execution(
    uint64_t expert_bytes,
    double pcie_bandwidth_bytes_s,
    double gpu_compute_time_ms,
    double cpu_compute_time_ms,
    bool gpu_has_vram_room);

// --------------------------------------------- Phase 6B: Capability Profiler ---
struct tier_measurements {
    double vram_bandwidth_bytes_s   = 288.0e9;   // RTX 4060 Ti GDDR6 baseline (288 GB/s)
    double pinned_bandwidth_bytes_s = 13.22e9;   // Measured Host DMA (13.22 GB/s)
    double host_bandwidth_bytes_s   = 5.93e9;    // Measured Host RAM copy (5.93 GB/s)
    double nvme_bandwidth_bytes_s   = 127.0e6;   // Measured sequential NVMe (127 MB/s)
    double lan_bandwidth_bytes_s    = 102.0e6;   // Measured 1 GbE LAN (102 MB/s)
    bool   measured                 = false;
};

// Calibrates relative costs in tier_costs from empirical bandwidth measurements.
tier_costs calibrate_tier_costs(const tier_measurements & m);

// ------------------------------------------ Phase 6C: Intel B60 Backend Architecture ---
enum class device_backend : int {
    cuda = 0,
    sycl_intel,
    vulkan,
    openvino,
    cpu,
    COUNT,
};

const char * backend_name(device_backend b);

struct device_profile {
    int            device_id                = 0;
    device_backend backend                  = device_backend::cuda;
    std::string    name                     = "NVIDIA GeForce RTX 4060 Ti";
    uint64_t       total_vram_bytes         = 16ull * 1024 * 1024 * 1024;
    uint64_t       free_vram_bytes          = 14ull * 1024 * 1024 * 1024;
    double         compute_tflops           = 22.0;
    double         memory_bandwidth_bytes_s = 288.0e9;
    int            pcie_lanes               = 8;
    int            pcie_gen                 = 4;
    bool           is_discrete              = true;
    bool           available                = true;
};

// Evaluates available devices and selects the optimal primary execution backend.
device_backend select_optimal_backend(
    const std::vector<device_profile> & devices,
    bool prefer_intel_if_present = false);

// ------------------------------------------ Phase 6D: Multi-Device Placement ---
struct device_placement {
    int            device_id              = 0;
    std::string    device_name;
    device_backend backend                = device_backend::cuda;
    uint64_t       assigned_weights_bytes = 0;
    uint64_t       assigned_kv_bytes      = 0;
    int            assigned_layers_start  = 0;
    int            assigned_layers_end    = 0;  // exclusive
    int            assigned_expert_count  = 0;
    double         vram_utilization_ratio = 0.0;
};

struct multi_device_plan {
    bool                          valid                      = false;
    std::vector<device_placement> placements;
    uint64_t                      total_model_bytes          = 0;
    uint64_t                      total_kv_bytes             = 0;
    double                        predicted_throughput_ratio = 1.0;
    std::string                   reason;
};

// Pure multi-device distribution planner:
// Dynamically partitions transformer layers and MoE experts across heterogeneous GPUs
// (e.g. NVIDIA RTX 4060 Ti 16GB + Intel Arc Pro B60 24GB).
multi_device_plan plan_multi_device_distribution(
    uint64_t model_bytes,
    int total_layers,
    int total_experts,
    uint64_t desired_kv_bytes,
    const std::vector<device_profile> & devices);

// ------------------------------------------ Phase 6E: Cross-Machine Fabric ---
struct fabric_node {
    std::string node_id;
    std::string ip_address;
    int         port                   = 8080;
    double      latency_ms             = 0.8;
    double      bandwidth_bytes_s      = 102.0e6; // 1 GbE
    uint64_t    remote_free_vram_bytes = 0;
    uint64_t    remote_free_ram_bytes  = 0;
    bool        alive                  = true;
};

struct fabric_spillover_plan {
    bool        spill_to_remote         = false;
    std::string target_node_id;
    uint64_t    local_bytes             = 0;
    uint64_t    remote_bytes            = 0;
    double      transfer_time_ms        = 0.0;
    double      local_recompute_time_ms = 0.0;
    std::string strategy; // "local_only", "pipeline_parallel_spill", "kv_remote_checkpoint"
    std::string reason;
};

fabric_spillover_plan plan_fabric_spillover(
    uint64_t payload_bytes,
    uint64_t local_headroom_bytes,
    double local_recompute_time_ms,
    const std::vector<fabric_node> & remote_nodes);

// Framing contract for KV / expert tensor chunks over network or disk serialization
#pragma pack(push, 1)
struct kv_chunk_packet_header {
    uint32_t magic;         // 0x4B534B56 ('K','S','K','V')
    uint32_t version;       // 1
    uint64_t chunk_id;      // monotonic sequence identifier
    uint32_t layer_index;   // transformer layer
    uint32_t token_count;   // number of KV tokens stored
    uint32_t payload_bytes; // payload length in bytes
    uint32_t checksum_crc;  // CRC32 of payload
};
#pragma pack(pop)

bool serialize_kv_chunk_header(
    const kv_chunk_packet_header & hdr,
    uint8_t * out_buffer,
    size_t buffer_size);

bool deserialize_kv_chunk_header(
    const uint8_t * in_buffer,
    size_t buffer_size,
    kv_chunk_packet_header & out_hdr);

} // namespace ks

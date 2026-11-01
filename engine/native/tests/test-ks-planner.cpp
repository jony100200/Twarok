// Unit tests for the KS adaptive execution & memory planner.
// No GPU, no ggml, no I/O -- the planner is a pure decision function on purpose.

#include "ks-planner.h"

#include <cstdio>
#include <string>
#include <vector>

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
static constexpr uint64_t MB = 1024ull * 1024;

static std::vector<ks::tier_capacity> ladder(uint64_t vram, uint64_t pinned,
                                             uint64_t host, uint64_t nvme,
                                             uint64_t lan = 0) {
    return {
        { ks::tier::vram,       vram,   vram   > 0 },
        { ks::tier::pinned_ram, pinned, pinned > 0 },
        { ks::tier::host_ram,   host,   host   > 0 },
        { ks::tier::nvme,       nvme,   nvme   > 0 },
        { ks::tier::lan,        lan,    lan    > 0 },
    };
}

// ------------------------------------------------------------ reconcile ----

static void test_reconcile() {
    printf("reconcile:\n");

    // THE case this exists for. Measured on the 4060 Ti box: ggml's
    // cudaMemGetInfo reported 7.8 GB more free VRAM than actually was. Planning
    // against the larger number does not raise -- it pages, at ~4.3x.
    {
        std::vector<ks::probe> ps = {
            { "cudaMemGetInfo", 12ull * GB,      16ull * GB, true },
            { "nvml",           12ull * GB - 7800 * MB, 16ull * GB, true },
        };
        const ks::budget b = ks::reconcile(ps, 1 * GB);
        ok(b.free_bytes == 12ull * GB - 7800 * MB, "keeps the SMALLEST free value");
        ok(b.free_source == "nvml",                "records which probe won");
        ok(b.sources_disagree,                     "flags a 7.8 GB disagreement");
        ok(b.disagreement_bytes == 7800 * MB,      "reports the exact gap");
        ok(b.usable_bytes == b.free_bytes - 1 * GB, "subtracts the reserve");
        ok(b.note.find("WDDM") != std::string::npos, "note names the cause");
    }

    // No probe at all must read as UNKNOWN, never as roomy.
    {
        std::vector<ks::probe> ps = { { "cudaMemGetInfo", 99ull * GB, 99ull * GB, false } };
        const ks::budget b = ks::reconcile(ps, 1 * GB);
        ok(!b.measured,           "no valid probe -> measured=false");
        ok(b.usable_bytes == 0,   "no valid probe -> nothing usable (not generous)");
        ok(b.free_bytes == 0,     "no valid probe -> free=0");
    }

    // Agreeing probes must not raise a false alarm.
    {
        std::vector<ks::probe> ps = {
            { "cudaMemGetInfo", 8ull * GB,        16ull * GB, true },
            { "nvml",           8ull * GB - 4*MB, 16ull * GB, true },
        };
        const ks::budget b = ks::reconcile(ps, 0);
        ok(!b.sources_disagree, "4 MB skew is below the warn threshold");
    }

    // A lone probe is usable but explicitly unverified.
    {
        std::vector<ks::probe> ps = { { "cudaMemGetInfo", 8ull * GB, 16ull * GB, true } };
        const ks::budget b = ks::reconcile(ps, 0);
        ok(b.measured,                                  "single probe still measures");
        ok(b.note.find("unverified") != std::string::npos, "single probe is flagged unverified");
    }

    // The reserve must never underflow into a huge number.
    {
        std::vector<ks::probe> ps = { { "cudaMemGetInfo", 512 * MB, 16ull * GB, true } };
        const ks::budget b = ks::reconcile(ps, 2ull * GB);
        ok(b.usable_bytes == 0, "reserve larger than free clamps to 0, no wraparound");
    }
}

// ----------------------------------------------------------------- plan ----

static void test_plan() {
    printf("plan_execution:\n");

    // fits outright
    {
        const ks::plan p = ks::plan_execution(4ull * GB, ladder(10ull*GB, 8ull*GB, 16ull*GB, 100ull*GB));
        ok(p.m == ks::mode::full_residency, "fits -> full_residency");
        ok(p.predicted_cost == 1.0,         "full residency costs 1.0x");
        ok(p.quality_note.empty(),          "fast path carries no quality note");
        ok(!p.degraded,                     "fast path is not degraded");
    }

    // staged: 9 GB full, 6.84 GB staged, 7 GB vram
    {
        const ks::plan p = ks::plan_execution(9ull * GB, ladder(7ull*GB, 0, 0, 0));
        ok(p.m == ks::mode::staged,   "too big for full, staged fits -> staged");
        ok(p.staged,                  "staged flag set");
        ok(p.quality_note.empty(),    "staged is output-preserving: NO quality note");
        ok(!p.degraded,               "staged is not a degradation");
    }

    // spill: nothing fits vram, but the ladder can hold it
    {
        const ks::plan p = ks::plan_execution(20ull * GB, ladder(6ull*GB, 4ull*GB, 12ull*GB, 0));
        ok(p.m == ks::mode::spill,          "over vram but ladder holds it -> spill");
        ok(p.resident_bytes == 6ull * GB,   "vram is filled first");
        ok(p.spilled_bytes  == 14ull * GB,  "remainder is spilled");
        ok(p.placements.size() == 3,        "spread across vram+pinned+host");
        ok(p.predicted_cost > 1.0,          "spilling costs more than residency");
        ok(p.quality_note.empty(),          "spill changes speed, not output");
        ok(!p.degraded,                     "spill is not a quality degradation");
    }

    // the ladder is walked fastest-first
    {
        const ks::plan p = ks::plan_execution(10ull * GB, ladder(2ull*GB, 2ull*GB, 2ull*GB, 100ull*GB));
        ok(p.placements.size() == 4,                     "uses all four tiers");
        ok(p.placements[0].t == ks::tier::vram,          "vram first");
        ok(p.placements[1].t == ks::tier::pinned_ram,    "then pinned_ram");
        ok(p.placements[2].t == ks::tier::host_ram,      "then host_ram");
        ok(p.placements[3].t == ks::tier::nvme,          "then nvme");
        ok(p.placements[3].bytes == 4ull * GB,           "nvme takes the remainder");
    }

    // aggressive only when spill is impossible, and it MUST announce itself
    {
        ks::options o;
        o.allow_spill = false;
        const ks::plan p = ks::plan_execution(10ull * GB, ladder(7ull*GB, 0, 0, 0), o);
        ok(p.m == ks::mode::staged_aggressive, "no spill available -> aggressive");
        ok(p.tiled_decode,                     "tiled decode engaged");
        ok(!p.quality_note.empty(),            "QUALITY NOTE IS MANDATORY here");
        ok(p.degraded,                         "degraded flag set -- never silent");
    }

    // reject beats a silent bad plan
    {
        ks::options o;
        o.allow_spill = false;
        const ks::plan p = ks::plan_execution(100ull * GB, ladder(2ull*GB, 0, 0, 0), o);
        ok(p.m == ks::mode::reject,                    "hopeless -> reject");
        ok(p.reason.find("smaller") != std::string::npos, "reject explains the way out");
    }

    // unknown need must stage, never assume it fits
    {
        const ks::plan p = ks::plan_execution(0, ladder(100ull*GB, 0, 0, 0));
        ok(p.m == ks::mode::staged, "unknown need -> staged, NOT full_residency");
    }

    // a zero-capacity ladder cannot produce a runnable plan
    {
        const ks::plan p = ks::plan_execution(4ull * GB, ladder(0, 0, 0, 0));
        ok(p.m == ks::mode::reject, "no capacity anywhere -> reject");
    }
}

// ----------------------------------------------------------------- json ----

static void test_json() {
    printf("json:\n");
    const ks::plan p = ks::plan_execution(20ull * GB, ladder(6ull*GB, 4ull*GB, 12ull*GB, 0));
    const std::string j = ks::to_json(p);
    ok(j.find("\"mode\":\"spill\"") != std::string::npos, "plan json carries the mode");
    ok(j.find("\"placements\":[")   != std::string::npos, "plan json carries placements");
    ok(j.front() == '{' && j.back() == '}',               "plan json is a single object");

    std::vector<ks::probe> ps = { { "cuda\"quoted\"", 8ull*GB, 16ull*GB, true } };
    const std::string jb = ks::to_json(ks::reconcile(ps, 0));
    ok(jb.find("cuda\\\"quoted\\\"") != std::string::npos, "json escapes quotes in source names");
}

// ------------------------------------------------- transfer vs recompute ---

static void test_transfer_vs_recompute() {
    printf("choose_transfer_or_recompute:\n");

    {
        // 100 MB over a fast 1000 Mbps link is ~800ms; recompute at 2000ms loses.
        auto d = ks::choose_transfer_or_recompute(100ull * 1024 * 1024, 1000.0, 2000.0);
        ok(d.choice == ks::remote_choice::transfer, "fast link + slow recompute -> transfer");
    }
    {
        // Same bytes over a slow 10 Mbps link (~80s) loses badly to a 500ms recompute.
        auto d = ks::choose_transfer_or_recompute(100ull * 1024 * 1024, 10.0, 500.0);
        ok(d.choice == ks::remote_choice::recompute, "slow link + fast recompute -> recompute");
    }
    {
        // No measured bandwidth -- never guess a transfer is viable.
        auto d = ks::choose_transfer_or_recompute(1024, 0.0, 100.0);
        ok(d.choice == ks::remote_choice::recompute, "no bandwidth measured -> recompute, never guess");
    }
}

// The invariant that matters: a caller asking for a KV cache far larger than
// free VRAM must get a smaller allowance, never a smaller compute workspace.
static void test_vram_budget() {
    {
        ks::vram_reservations r;
        r.weights_bytes           = 4ull << 30;
        r.kv_budget_bytes         = 1ull << 30;
        r.expert_cache_bytes      = 1ull << 30;
        r.compute_workspace_bytes = 2ull << 30;   // measured
        r.emergency_bytes         = 256ull << 20;

        const uint64_t free_vram = 12ull << 30;
        const auto b = ks::plan_vram_budget(r, free_vram);

        ok(b.protected_bytes == r.compute_workspace_bytes + r.emergency_bytes,
           "protected = compute workspace + emergency");
        ok(b.placement_bytes == free_vram - b.protected_bytes,
           "placement is what is left after protection");
        ok(b.kv_allowed_bytes == r.kv_budget_bytes, "modest request is granted in full");
        ok(b.fits, "a request that fits reports fits");

        // Now ask for more KV than can possibly exist.
        ks::vram_reservations greedy = r;
        greedy.kv_budget_bytes    = 64ull << 30;
        greedy.expert_cache_bytes = 32ull << 30;
        const auto g = ks::plan_vram_budget(greedy, free_vram);

        ok(g.protected_bytes == r.compute_workspace_bytes + r.emergency_bytes,
           "an absurd KV request cannot shrink the protected compute workspace");
        ok(g.kv_allowed_bytes <= g.placement_bytes - r.weights_bytes,
           "KV allowance never exceeds what is genuinely free");
        ok(g.expert_cache_allowed_bytes <=
               g.placement_bytes - r.weights_bytes - g.kv_allowed_bytes,
           "expert cache never eats KV allowance");
        ok(!g.fits, "an over-large request reports it does not fit");
        ok(g.shortfall_bytes > 0, "shortfall is quantified, not hidden");
        ok(g.reason.find("compute workspace") != std::string::npos,
           "the reason names the compute workspace so the caller knows what was protected");
    }

    // Weights that cannot fit at all must be reported, not silently trimmed.
    {
        ks::vram_reservations r;
        r.weights_bytes           = 64ull << 30;
        r.compute_workspace_bytes = 2ull << 30;
        const auto b = ks::plan_vram_budget(r, 8ull << 30);
        ok(!b.fits, "weights that do not fit do not report success");
        ok(b.reason.find("weights") != std::string::npos, "the reason names weights");
    }

    // A free_bytes smaller than the protected set must not underflow.
    {
        ks::vram_reservations r;
        r.compute_workspace_bytes = 4ull << 30;
        r.emergency_bytes         = 1ull << 30;
        const auto b = ks::plan_vram_budget(r, 1ull << 30);
        ok(b.protected_bytes == (1ull << 30), "protected is clamped to what exists");
        ok(b.placement_bytes == 0, "placement is zero, never a wrapped-around value");
    }

    {
        ks::vram_reservations r;
        r.weights_bytes           = 1;
        r.kv_budget_bytes         = 2;
        r.compute_workspace_bytes = 3;
        r.emergency_bytes         = 4;
        const auto j = ks::to_json(ks::plan_vram_budget(r, 100));
        ok(j.find("\"protected_bytes\"") != std::string::npos, "budget json exposes the protected amount");
        ok(j.find("\"reason\"") != std::string::npos, "budget json always carries a reason");
    }
}

static void test_kv_restore_vs_prefill() {
    printf("choose_kv_restore_or_prefill:\n");

    // Case 1: Large prompt on slow NVMe disk cache vs fast GPU prefill.
    // 2048 tokens, 512 KB/token = 1 GB total KV.
    // NVMe bandwidth (~127 MB/s) requires ~8 seconds.
    // GPU prefill at 1200 tok/s requires ~1.7 seconds.
    // Transfer cost > recompute cost -> RE-PREFILL INSTEAD!
    {
        const uint64_t n_tokens = 2048;
        const uint64_t bytes_per_token = 512 * 1024;
        const double prefill_tps = 1200.0;
        const auto d = ks::choose_kv_restore_or_prefill(
            n_tokens, bytes_per_token, ks::tier::nvme, prefill_tps);

        ok(d.choice == ks::kv_restore_choice::prefill,
           "slow NVMe transfer vs fast GPU prefill -> choose prefill");
        ok(d.restore_time_ms > d.prefill_time_ms,
           "restore time exceeds prefill time on slow disk");
    }

    // Case 2: Pinned RAM DMA transfer vs slow prefill.
    // 512 tokens, 256 KB/token = 128 MB.
    // Pinned RAM (13.22 GB/s) takes ~9.7 ms.
    // Prefill at 100 tok/s takes 5120 ms.
    // Restore is much cheaper -> RESTORE!
    {
        const uint64_t n_tokens = 512;
        const uint64_t bytes_per_token = 256 * 1024;
        const double prefill_tps = 100.0;
        const auto d = ks::choose_kv_restore_or_prefill(
            n_tokens, bytes_per_token, ks::tier::pinned_ram, prefill_tps);

        ok(d.choice == ks::kv_restore_choice::restore,
           "fast pinned RAM transfer vs slow prefill -> choose restore");
        ok(d.restore_time_ms < d.prefill_time_ms,
           "pinned RAM restore is much faster than recomputing");
    }

    // Case 3: Zero tokens or zero prefill speed
    {
        const auto d0 = ks::choose_kv_restore_or_prefill(0, 1024, ks::tier::nvme, 1000.0);
        ok(d0.choice == ks::kv_restore_choice::restore, "0 tokens -> trivial restore");

        const auto dz = ks::choose_kv_restore_or_prefill(100, 1024, ks::tier::nvme, 0.0);
        ok(dz.choice == ks::kv_restore_choice::restore, "unknown prefill speed -> restore from cache");
    }
}

static void test_expert_execution() {
    printf("choose_expert_execution:\n");

    // Case 1: Fast PCIe transfer + fast GPU execution beats slow CPU execution.
    // 50 MB expert across 13.22 GB/s PCIe = 3.78 ms + 2.0 ms GPU = 5.78 ms.
    // CPU execution takes 25.0 ms.
    {
        const uint64_t expert_bytes = 50ull * 1024 * 1024;
        const double pcie_bw = 13.22e9;
        const double gpu_ms = 2.0;
        const double cpu_ms = 25.0;
        const auto d = ks::choose_expert_execution(expert_bytes, pcie_bw, gpu_ms, cpu_ms, true);

        ok(d.choice == ks::expert_execution_choice::stage_to_gpu,
           "fast PCIe + GPU compute beats CPU execution -> stage_to_gpu");
    }

    // Case 2: GPU has no room -> MUST execute on CPU regardless of timings.
    {
        const uint64_t expert_bytes = 50ull * 1024 * 1024;
        const auto d = ks::choose_expert_execution(expert_bytes, 13.22e9, 2.0, 25.0, /*gpu_has_vram_room=*/false);

        ok(d.choice == ks::expert_execution_choice::execute_on_cpu,
           "no VRAM headroom -> execute_on_cpu");
    }

    // Case 3: Heavy PCIe transfer + GPU compute is slower than CPU execution.
    // 200 MB expert across saturated 2 GB/s bus = 100 ms + 10 ms GPU = 110 ms.
    // AVX-512 CPU execution takes 40 ms.
    {
        const uint64_t expert_bytes = 200ull * 1024 * 1024;
        const double pcie_bw = 2.0e9;
        const double gpu_ms = 10.0;
        const double cpu_ms = 40.0;
        const auto d = ks::choose_expert_execution(expert_bytes, pcie_bw, gpu_ms, cpu_ms, true);

        ok(d.choice == ks::expert_execution_choice::execute_on_cpu,
           "PCIe staging bottleneck -> execute_on_cpu");
    }
}

// --------------------------------------------- Phase 6B: Capability Profiler ---

static void test_calibrate_tier_costs() {
    printf("calibrate_tier_costs:\n");

    ks::tier_measurements m;
    m.vram_bandwidth_bytes_s   = 288.0e9;
    m.pinned_bandwidth_bytes_s = 13.22e9;
    m.host_bandwidth_bytes_s   = 5.93e9;
    m.nvme_bandwidth_bytes_s   = 127.0e6;
    m.lan_bandwidth_bytes_s    = 102.0e6;
    m.measured                 = true;

    const ks::tier_costs c = ks::calibrate_tier_costs(m);
    ok(c.relative_cost[(int) ks::tier::vram] == 1.0, "vram baseline cost is 1.0");
    ok(c.relative_cost[(int) ks::tier::pinned_ram] > 20.0 && c.relative_cost[(int) ks::tier::pinned_ram] < 23.0,
       "pinned RAM relative cost matches measured DMA speed (~21.8x)");
    ok(c.relative_cost[(int) ks::tier::host_ram] > 45.0 && c.relative_cost[(int) ks::tier::host_ram] < 52.0,
       "host RAM relative cost matches memory copy speed (~48.6x)");
    ok(c.relative_cost[(int) ks::tier::nvme] > 2200.0,
       "NVMe relative cost reflects real single-queue read (~2268x)");
    ok(c.relative_cost[(int) ks::tier::lan] > 2800.0,
       "LAN relative cost accurately reflects 1 GbE line rate (~2824x)");
}

// ------------------------------------------ Phase 6C: Intel B60 Backend Architecture ---

static void test_backend_selection() {
    printf("select_optimal_backend:\n");

    std::vector<ks::device_profile> devs = {
        { 0, ks::device_backend::cuda, "NVIDIA RTX 4060 Ti", 16ull * GB, 14ull * GB, 22.0, 288.0e9, 8, 4, true, true },
        { 1, ks::device_backend::sycl_intel, "Intel Arc Pro B60", 24ull * GB, 22ull * GB, 32.0, 480.0e9, 16, 4, true, true },
        { 2, ks::device_backend::cpu, "Host CPU", 64ull * GB, 48ull * GB, 4.0, 50.0e9, 0, 0, false, true },
    };

    // Case 1: Standard priority picks CUDA
    ok(ks::select_optimal_backend(devs, false) == ks::device_backend::cuda,
       "standard priority selects CUDA");

    // Case 2: Prefer Intel selects SYCL
    ok(ks::select_optimal_backend(devs, true) == ks::device_backend::sycl_intel,
       "prefer Intel flag selects SYCL for Intel B60");

    // Case 3: Empty device list falls back to CPU
    std::vector<ks::device_profile> empty_devs;
    ok(ks::select_optimal_backend(empty_devs, false) == ks::device_backend::cpu,
       "empty device list falls back safely to CPU");
}

// ------------------------------------------ Phase 6D: Multi-Device Placement ---

static void test_multi_device_distribution() {
    printf("plan_multi_device_distribution:\n");

    std::vector<ks::device_profile> dual_gpu = {
        { 0, ks::device_backend::cuda, "NVIDIA RTX 4060 Ti", 16ull * GB, 14ull * GB, 22.0, 288.0e9, 8, 4, true, true },
        { 1, ks::device_backend::sycl_intel, "Intel Arc Pro B60", 24ull * GB, 22ull * GB, 32.0, 480.0e9, 16, 4, true, true },
    };

    // 30B model with 48 layers and 64 MoE experts, requiring 18 GB weights + 4 GB KV = 22 GB
    const uint64_t model_bytes = 18ull * GB;
    const uint64_t kv_bytes    = 4ull * GB;
    const int total_layers     = 48;
    const int total_experts    = 64;

    const auto p = ks::plan_multi_device_distribution(model_bytes, total_layers, total_experts, kv_bytes, dual_gpu);

    ok(p.valid, "multi-device plan is valid for dual-GPU setup");
    ok(p.placements.size() == 2, "both GPUs assigned layer & expert partitions");
    ok(p.placements[0].assigned_layers_end == p.placements[1].assigned_layers_start,
       "layer boundaries are contiguous across GPUs");
    ok(p.placements[0].assigned_layers_start == 0, "GPU 0 starts from layer 0 (low latency root)");
    ok(p.placements[1].assigned_layers_end == total_layers, "GPU 1 finishes last layer");
    ok(p.placements[1].assigned_expert_count > p.placements[0].assigned_expert_count,
       "larger VRAM Intel B60 receives larger share of MoE experts");
    ok(p.predicted_throughput_ratio == 0.85, "predicts realistic pipeline parallel communication penalty");
}

// ------------------------------------------ Phase 6E: Cross-Machine Fabric ---

static void test_fabric_spillover() {
    printf("plan_fabric_spillover:\n");

    std::vector<ks::fabric_node> nodes = {
        { "node-linux-worker", "192.0.2.74", 8080, 0.8, 102.0e6, 24ull * GB, 32ull * GB, true }
    };

    // Case 1: Payload fits locally -> local_only
    {
        const auto p = ks::plan_fabric_spillover(4ull * GB, 8ull * GB, 50.0, nodes);
        ok(!p.spill_to_remote, "payload fits locally -> no network spill");
        ok(p.strategy == "local_only", "strategy is local_only");
    }

    // Case 2: Payload exceeds local headroom, remote transfer is faster than local recompute
    {
        // 500 MB state over 102 MB/s LAN takes ~4.9s = 4900 ms. Recompute takes 15000 ms.
        const uint64_t payload = 500ull * MB;
        const auto p = ks::plan_fabric_spillover(payload, 100ull * MB, 15000.0, nodes);
        ok(p.spill_to_remote, "fast remote transfer beats expensive recompute -> spill");
        ok(p.strategy == "pipeline_parallel_spill", "strategy is pipeline_parallel_spill");
        ok(p.target_node_id == "node-linux-worker", "identifies correct remote node");
    }

    // Case 3: Network transfer is slower than local fast recompute -> local_recompute
    {
        // 500 MB state over 102 MB/s LAN takes 4900 ms. Fast local recompute takes 500 ms.
        const uint64_t payload = 500ull * MB;
        const auto p = ks::plan_fabric_spillover(payload, 100ull * MB, 500.0, nodes);
        ok(!p.spill_to_remote, "slow network transfer vs fast recompute -> stay local");
        ok(p.strategy == "local_recompute", "strategy is local_recompute");
    }
}

static void test_kv_chunk_packet_header() {
    printf("serialize_kv_chunk_header:\n");

    ks::kv_chunk_packet_header hdr;
    hdr.magic         = 0x4B534B56; // "KSKV"
    hdr.version       = 1;
    hdr.chunk_id      = 42;
    hdr.layer_index   = 7;
    hdr.token_count   = 512;
    hdr.payload_bytes = 1024 * 1024;
    hdr.checksum_crc  = 0xDEADBEEF;

    uint8_t buf[sizeof(ks::kv_chunk_packet_header)];
    ok(ks::serialize_kv_chunk_header(hdr, buf, sizeof(buf)), "serialization succeeds on buffer");

    ks::kv_chunk_packet_header out_hdr;
    ok(ks::deserialize_kv_chunk_header(buf, sizeof(buf), out_hdr), "deserialization succeeds");
    ok(out_hdr.magic == 0x4B534B56, "magic verified");
    ok(out_hdr.chunk_id == 42, "chunk_id verified");
    ok(out_hdr.layer_index == 7, "layer_index verified");
    ok(out_hdr.token_count == 512, "token_count verified");
    ok(out_hdr.checksum_crc == 0xDEADBEEF, "checksum verified");

    // Corrupt magic test
    buf[0] = 0x00;
    ks::kv_chunk_packet_header corrupt_hdr;
    ok(!ks::deserialize_kv_chunk_header(buf, sizeof(buf), corrupt_hdr),
       "corrupt magic rejected by deserializer");
}

int main() {
    printf("test-ks-planner\n");
    test_reconcile();
    test_plan();
    test_json();
    test_transfer_vs_recompute();
    test_vram_budget();
    test_kv_restore_vs_prefill();
    test_expert_execution();
    test_calibrate_tier_costs();
    test_backend_selection();
    test_multi_device_distribution();
    test_fabric_spillover();
    test_kv_chunk_packet_header();
    if (g_fail) {
        printf("\n%d CHECK(S) FAILED\n", g_fail);
        return 1;
    }
    printf("\nall checks passed\n");
    return 0;
}

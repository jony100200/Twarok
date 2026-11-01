#include "ks-planner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace ks {

// ---------------------------------------------------------------- names ----

const char * tier_name(tier t) {
    switch (t) {
        case tier::vram:       return "vram";
        case tier::pinned_ram: return "pinned_ram";
        case tier::host_ram:   return "host_ram";
        case tier::nvme:       return "nvme";
        case tier::lan:        return "lan";
        default:               return "unknown";
    }
}

const char * mode_name(mode m) {
    switch (m) {
        case mode::full_residency:    return "full_residency";
        case mode::staged:            return "staged";
        case mode::staged_aggressive: return "staged_aggressive";
        case mode::spill:             return "spill";
        case mode::reject:            return "reject";
        default:                      return "unknown";
    }
}

// --------------------------------------------------------------- helpers ---

static std::string gb_str(uint64_t bytes) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f", (double) bytes / (1024.0 * 1024.0 * 1024.0));
    return std::string(buf);
}

static std::string num_str(double v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f", v);
    return std::string(buf);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char) c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

static uint64_t sat_sub(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

static uint64_t sat_add(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max()
                                                           : a + b;
}

// ------------------------------------------------------------ vram budget ---

vram_budget plan_vram_budget(const vram_reservations & r, uint64_t free_bytes) {
    vram_budget b;
    b.requested  = r;
    b.free_bytes = free_bytes;

    // Order is the contract. The compute workspace and the emergency reserve are
    // taken out of the pool before anything optional is considered, so a caller
    // asking for an enormous KV cache cannot starve compute and turn a cache
    // miss into a process abort.
    b.protected_bytes = sat_add(r.compute_workspace_bytes, r.emergency_bytes);
    if (b.protected_bytes > free_bytes) {
        b.protected_bytes = free_bytes;
    }
    b.placement_bytes = sat_sub(free_bytes, b.protected_bytes);

    const uint64_t weights = std::min(r.weights_bytes, b.placement_bytes);
    const uint64_t after_weights = sat_sub(b.placement_bytes, weights);

    // Optional consumers are served in this order; whatever is left is headroom.
    b.kv_allowed_bytes = std::min(r.kv_budget_bytes, after_weights);
    const uint64_t after_kv = sat_sub(after_weights, b.kv_allowed_bytes);
    b.expert_cache_allowed_bytes = std::min(r.expert_cache_bytes, after_kv);
    b.headroom_bytes = sat_sub(after_kv, b.expert_cache_allowed_bytes);

    b.shortfall_bytes = sat_add(sat_sub(r.kv_budget_bytes, b.kv_allowed_bytes),
                                sat_sub(r.expert_cache_bytes, b.expert_cache_allowed_bytes));

    b.fits = b.shortfall_bytes == 0 && weights == r.weights_bytes;
    if (b.fits) {
        b.reason = "requested reservations fit inside the protected compute workspace";
    } else if (weights < r.weights_bytes) {
        b.reason = "weights do not fit even with zero optional reservation; "
                   "run fewer layers on this device";
    } else if (r.kv_budget_bytes > b.kv_allowed_bytes) {
        b.reason = "KV budget trimmed to protect the compute workspace; "
                   "output is unchanged, throughput may drop";
    } else {
        b.reason = "expert cache trimmed to protect the compute workspace; "
                   "cache hit rate may drop";
    }
    return b;
}

// ------------------------------------------------------------- reconcile ---

budget reconcile(const std::vector<probe> & probes,
                 uint64_t reserve_bytes,
                 uint64_t disagreement_warn_bytes) {
    budget b;
    b.reserve_bytes = reserve_bytes;

    uint64_t min_free = std::numeric_limits<uint64_t>::max();
    uint64_t max_free = 0;
    int      n_valid  = 0;

    for (const probe & p : probes) {
        if (!p.valid) {
            continue;
        }
        n_valid++;
        if (p.free_bytes < min_free) {
            min_free      = p.free_bytes;
            b.free_source = p.source;
        }
        max_free     = std::max(max_free, p.free_bytes);
        b.total_bytes = std::max(b.total_bytes, p.total_bytes);
    }

    if (n_valid == 0) {
        // No measurement at all. Report nothing usable rather than guessing --
        // an unknown budget must never read as a generous one.
        b.measured     = false;
        b.free_bytes   = 0;
        b.usable_bytes = 0;
        b.note         = "no valid memory probe -- treat capacity as unknown, not as free";
        return b;
    }

    b.measured           = true;
    b.free_bytes         = min_free;
    b.disagreement_bytes = sat_sub(max_free, min_free);
    b.sources_disagree   = b.disagreement_bytes > disagreement_warn_bytes;
    b.usable_bytes       = sat_sub(b.free_bytes, reserve_bytes);

    if (b.sources_disagree) {
        // The whole reason this function exists. Say it loudly enough that it
        // ends up in a log someone reads.
        b.note = "probes disagree by " + gb_str(b.disagreement_bytes) +
                 " GB (using the smallest, from '" + b.free_source +
                 "'). On Windows/WDDM cudaMemGetInfo over-reports free VRAM; "
                 "planning against the larger value pages instead of failing.";
    } else if (n_valid == 1) {
        b.note = "single probe ('" + b.free_source +
                 "') -- unverified; add a second source to catch over-reporting";
    }

    return b;
}

// ----------------------------------------------------------------- plan ----

static uint64_t usable_of(const std::vector<tier_capacity> & tiers, tier t) {
    for (const tier_capacity & tc : tiers) {
        if (tc.t == t && tc.available) {
            return tc.usable_bytes;
        }
    }
    return 0;
}

// Spread `need` down the ladder, fastest tier first. Returns the placements and
// how many bytes could not be placed anywhere.
static std::vector<placement> spread(uint64_t need,
                                     const std::vector<tier_capacity> & tiers,
                                     uint64_t & unplaced) {
    std::vector<placement> out;
    uint64_t remaining = need;

    for (int i = 0; i < (int) tier::COUNT && remaining > 0; i++) {
        const tier     t   = (tier) i;
        const uint64_t cap = usable_of(tiers, t);
        if (cap == 0) {
            continue;
        }
        const uint64_t take = std::min(cap, remaining);
        out.push_back(placement{t, take});
        remaining -= take;
    }

    unplaced = remaining;
    return out;
}

// Cost of a placement relative to everything being resident in vram.
static double predict_cost(const std::vector<placement> & ps,
                           uint64_t need,
                           const tier_costs & costs) {
    if (need == 0 || ps.empty()) {
        return 1.0;
    }
    double weighted = 0.0;
    for (const placement & p : ps) {
        const double share = (double) p.bytes / (double) need;
        weighted += share * costs.relative_cost[(int) p.t];
    }
    return weighted;
}

plan plan_execution(uint64_t need_bytes,
                    const std::vector<tier_capacity> & tiers,
                    const options & opts) {
    plan pl;
    pl.need_bytes = need_bytes;

    const uint64_t vram = usable_of(tiers, tier::vram);

    // Unknown need. Staging is the conservative answer: it is output-preserving,
    // so being wrong here costs speed, not correctness.
    if (need_bytes == 0) {
        pl.m            = mode::staged;
        pl.staged       = true;
        pl.resident_bytes = 0;
        pl.reason       = "model memory need unknown -- staging for safety; "
                          "measure the peak once and record it";
        pl.predicted_cost = 1.0 / (opts.staged_ratio > 0.0 ? opts.staged_ratio : 1.0);
        return pl;
    }

    const uint64_t staged_need =
        opts.staged_need_bytes > 0
            ? opts.staged_need_bytes
            : (uint64_t) ((double) need_bytes * opts.staged_ratio);

    const uint64_t aggressive_need =
        (uint64_t) ((double) need_bytes * opts.aggressive_ratio);

    // 1. everything resident -- the fast path
    if (need_bytes <= vram) {
        pl.m              = mode::full_residency;
        pl.placements     = { placement{tier::vram, need_bytes} };
        pl.resident_bytes = need_bytes;
        pl.predicted_cost = 1.0;
        pl.reason         = "full residency fits usable VRAM (" +
                            gb_str(need_bytes) + " <= " + gb_str(vram) +
                            " GB) -- fastest mode";
        return pl;
    }

    // 2. staged -- still output-preserving, so not a degradation
    if (staged_need <= vram) {
        pl.m              = mode::staged;
        pl.staged         = true;
        pl.placements     = { placement{tier::vram, staged_need} };
        pl.resident_bytes = staged_need;
        pl.predicted_cost = 1.0 / (opts.staged_ratio > 0.0 ? opts.staged_ratio : 1.0);
        pl.reason         = "full residency needs " + gb_str(need_bytes) +
                            " GB but only " + gb_str(vram) +
                            " GB is usable -- staged fits (" + gb_str(staged_need) +
                            " GB) and is output-preserving";
        return pl;
    }

    // 3. spill down the ladder -- slower, but still bit-identical output
    if (opts.allow_spill) {
        uint64_t unplaced = 0;
        std::vector<placement> ps = spread(need_bytes, tiers, unplaced);
        if (unplaced == 0 && ps.size() > 1) {
            pl.m              = mode::spill;
            pl.placements     = ps;
            pl.resident_bytes = ps.front().t == tier::vram ? ps.front().bytes : 0;
            pl.spilled_bytes  = sat_sub(need_bytes, pl.resident_bytes);
            pl.predicted_cost = predict_cost(ps, need_bytes, opts.costs);

            std::string where;
            for (size_t i = 0; i < ps.size(); i++) {
                if (i) {
                    where += " + ";
                }
                where += gb_str(ps[i].bytes) + " GB " + tier_name(ps[i].t);
            }
            pl.reason = "does not fit VRAM (" + gb_str(need_bytes) + " GB needed, " +
                        gb_str(vram) + " GB usable) -- spilling across the tier "
                        "ladder: " + where + "; predicted ~" +
                        num_str(pl.predicted_cost) + "x the cost of full residency";
            // Slower, but the arithmetic is unchanged: no quality_note, not degraded.
            return pl;
        }
    }

    // 4. aggressive staging -- the first choice that can CHANGE THE OUTPUT
    if (opts.allow_tiled_decode && aggressive_need <= vram) {
        pl.m              = mode::staged_aggressive;
        pl.staged         = true;
        pl.tiled_decode   = true;
        pl.placements     = { placement{tier::vram, aggressive_need} };
        pl.resident_bytes = aggressive_need;
        pl.predicted_cost = 1.0 / (opts.aggressive_ratio > 0.0 ? opts.aggressive_ratio : 1.0);
        pl.degraded       = true;
        pl.reason         = "only aggressive staging (~" + gb_str(aggressive_need) +
                            " GB with tiled decode) fits the " + gb_str(vram) +
                            " GB usable budget";
        pl.quality_note   = "tiled VAE decode engaged: NOT output-preserving "
                            "(~29 dB PSNR measured) -- review output quality";
        return pl;
    }

    // 5. nothing works -- say why, in numbers
    pl.m      = mode::reject;
    pl.reason = "needs " + gb_str(need_bytes) + " GB (staged " +
                gb_str(staged_need) + " GB) but only " + gb_str(vram) +
                " GB VRAM is usable and the slower tiers cannot hold the "
                "remainder -- use a smaller or more quantized model";
    return pl;
}

// ----------------------------------------------------------------- json ----

std::string to_json(const budget & b) {
    std::string s = "{";
    s += "\"measured\":"            + std::string(b.measured ? "true" : "false");
    s += ",\"total_bytes\":"        + std::to_string(b.total_bytes);
    s += ",\"free_bytes\":"         + std::to_string(b.free_bytes);
    s += ",\"reserve_bytes\":"      + std::to_string(b.reserve_bytes);
    s += ",\"usable_bytes\":"       + std::to_string(b.usable_bytes);
    s += ",\"free_source\":\""      + json_escape(b.free_source) + "\"";
    s += ",\"disagreement_bytes\":" + std::to_string(b.disagreement_bytes);
    s += ",\"sources_disagree\":"   + std::string(b.sources_disagree ? "true" : "false");
    s += ",\"note\":\""             + json_escape(b.note) + "\"";
    s += "}";
    return s;
}

std::string to_json(const vram_budget & b) {
    std::string s = "{";
    s += "\"free_bytes\":"                   + std::to_string(b.free_bytes);
    s += ",\"compute_workspace_bytes\":"     + std::to_string(b.requested.compute_workspace_bytes);
    s += ",\"emergency_bytes\":"            + std::to_string(b.requested.emergency_bytes);
    s += ",\"protected_bytes\":"            + std::to_string(b.protected_bytes);
    s += ",\"placement_bytes\":"            + std::to_string(b.placement_bytes);
    s += ",\"kv_requested_bytes\":"         + std::to_string(b.requested.kv_budget_bytes);
    s += ",\"kv_allowed_bytes\":"           + std::to_string(b.kv_allowed_bytes);
    s += ",\"expert_cache_requested_bytes\":"+ std::to_string(b.requested.expert_cache_bytes);
    s += ",\"expert_cache_allowed_bytes\":"  + std::to_string(b.expert_cache_allowed_bytes);
    s += ",\"headroom_bytes\":"             + std::to_string(b.headroom_bytes);
    s += ",\"shortfall_bytes\":"            + std::to_string(b.shortfall_bytes);
    s += ",\"fits\":"                       + std::string(b.fits ? "true" : "false");
    s += ",\"reason\":\""                    + json_escape(b.reason) + "\"";
    s += "}";
    return s;
}

std::string to_json(const plan & p) {
    std::string s = "{";
    s += "\"mode\":\""            + std::string(mode_name(p.m)) + "\"";
    s += ",\"staged\":"           + std::string(p.staged ? "true" : "false");
    s += ",\"tiled_decode\":"     + std::string(p.tiled_decode ? "true" : "false");
    s += ",\"need_bytes\":"       + std::to_string(p.need_bytes);
    s += ",\"resident_bytes\":"   + std::to_string(p.resident_bytes);
    s += ",\"spilled_bytes\":"    + std::to_string(p.spilled_bytes);
    s += ",\"predicted_cost\":"   + num_str(p.predicted_cost);
    s += ",\"degraded\":"         + std::string(p.degraded ? "true" : "false");
    s += ",\"placements\":[";
    for (size_t i = 0; i < p.placements.size(); i++) {
        if (i) {
            s += ",";
        }
        s += "{\"tier\":\"" + std::string(tier_name(p.placements[i].t)) +
             "\",\"bytes\":" + std::to_string(p.placements[i].bytes) + "}";
    }
    s += "]";
    s += ",\"reason\":\""         + json_escape(p.reason) + "\"";
    s += ",\"quality_note\":\""   + json_escape(p.quality_note) + "\"";
    s += "}";
    return s;
}

// ------------------------------------------------------- remote vs local ---

remote_decision choose_transfer_or_recompute(
        uint64_t bytes, double lan_bandwidth_mbps, double recompute_cost_ms) {
    remote_decision d;

    if (lan_bandwidth_mbps <= 0.0) {
        d.choice = remote_choice::recompute;
        d.reason = "no usable LAN bandwidth measured -- recompute locally";
        return d;
    }

    // bytes -> megabits -> seconds -> ms, at the measured link speed.
    const double transfer_ms = ((double) bytes * 8.0 / 1'000'000.0) / lan_bandwidth_mbps * 1000.0;

    if (transfer_ms < recompute_cost_ms) {
        d.choice = remote_choice::transfer;
        d.reason = "transfer (" + num_str(transfer_ms) + " ms) is cheaper than "
                   "recompute (" + num_str(recompute_cost_ms) + " ms) at " +
                   num_str(lan_bandwidth_mbps) + " Mbps";
    } else {
        d.choice = remote_choice::recompute;
        d.reason = "recompute (" + num_str(recompute_cost_ms) + " ms) is cheaper than "
                   "or equal to transfer (" + num_str(transfer_ms) + " ms) at " +
                   num_str(lan_bandwidth_mbps) + " Mbps -- ties favor recompute, "
                   "no stalled/dropped-transfer failure mode";
    }
    return d;
}

// ------------------------------------------------ KV restore vs prefill ---

kv_restore_decision choose_kv_restore_or_prefill(
        uint64_t n_tokens,
        uint64_t bytes_per_token,
        tier source_tier,
        double prefill_tok_per_sec,
        double vram_bandwidth_bytes_s,
        const tier_costs & costs) {
    kv_restore_decision d;

    if (n_tokens == 0 || bytes_per_token == 0) {
        d.choice = kv_restore_choice::restore;
        d.reason = "zero tokens or zero bytes per token -- trivial restore";
        return d;
    }

    if (prefill_tok_per_sec <= 0.0) {
        d.choice = kv_restore_choice::restore;
        d.reason = "prefill throughput unknown or zero -- restore from cache";
        return d;
    }

    const double relative_cost = costs.relative_cost[(int) source_tier];
    if (relative_cost <= 0.0 || vram_bandwidth_bytes_s <= 0.0) {
        d.choice = kv_restore_choice::prefill;
        d.reason = "source tier bandwidth invalid -- re-prefill locally";
        return d;
    }

    const double effective_bandwidth_bytes_s = vram_bandwidth_bytes_s / relative_cost;
    const uint64_t total_bytes = n_tokens * bytes_per_token;

    const double restore_time_s = (double) total_bytes / effective_bandwidth_bytes_s;
    const double prefill_time_s = (double) n_tokens / prefill_tok_per_sec;

    d.restore_time_ms = restore_time_s * 1000.0;
    d.prefill_time_ms = prefill_time_s * 1000.0;

    if (d.restore_time_ms < d.prefill_time_ms) {
        d.choice = kv_restore_choice::restore;
        d.reason = "KV restore (" + num_str(d.restore_time_ms) + " ms from " +
                   tier_name(source_tier) + ") is faster than re-prefill (" +
                   num_str(d.prefill_time_ms) + " ms at " +
                   num_str(prefill_tok_per_sec) + " tok/s)";
    } else {
        d.choice = kv_restore_choice::prefill;
        d.reason = "re-prefill (" + num_str(d.prefill_time_ms) + " ms at " +
                   num_str(prefill_tok_per_sec) + " tok/s) is faster than or equal to KV restore (" +
                   num_str(d.restore_time_ms) + " ms from " +
                   tier_name(source_tier) + ") -- recompute instead";
    }

    return d;
}

// --------------------------------------------- MoE expert CPU vs GPU stage ---

expert_execution_decision choose_expert_execution(
        uint64_t expert_bytes,
        double pcie_bandwidth_bytes_s,
        double gpu_compute_time_ms,
        double cpu_compute_time_ms,
        bool gpu_has_vram_room) {
    expert_execution_decision d;
    d.cpu_time_ms = cpu_compute_time_ms;

    if (!gpu_has_vram_room) {
        d.choice = expert_execution_choice::execute_on_cpu;
        d.reason = "no VRAM room available to stage expert to GPU -- execute on CPU";
        return d;
    }

    if (pcie_bandwidth_bytes_s <= 0.0) {
        d.choice = expert_execution_choice::execute_on_cpu;
        d.reason = "no measured PCIe bandwidth -- execute on CPU for safety";
        return d;
    }

    const double transfer_ms = ((double) expert_bytes / pcie_bandwidth_bytes_s) * 1000.0;
    d.gpu_stage_time_ms = transfer_ms + gpu_compute_time_ms;

    if (d.gpu_stage_time_ms < cpu_compute_time_ms) {
        d.choice = expert_execution_choice::stage_to_gpu;
        d.reason = "GPU staging + compute (" + num_str(d.gpu_stage_time_ms) +
                   " ms: " + num_str(transfer_ms) + " ms transfer + " +
                   num_str(gpu_compute_time_ms) + " ms exec) is faster than CPU (" +
                   num_str(cpu_compute_time_ms) + " ms)";
    } else {
        d.choice = expert_execution_choice::execute_on_cpu;
        d.reason = "CPU execution (" + num_str(cpu_compute_time_ms) +
                   " ms) is faster than or equal to GPU staging + compute (" +
                   num_str(d.gpu_stage_time_ms) + " ms: " +
                   num_str(transfer_ms) + " ms transfer + " +
                   num_str(gpu_compute_time_ms) + " ms exec)";
    }

    return d;
}

// --------------------------------------------- Phase 6B: Capability Profiler ---

tier_costs calibrate_tier_costs(const tier_measurements & m) {
    tier_costs c;
    const double vram_bw   = std::max(1.0e6, m.vram_bandwidth_bytes_s);
    const double pinned_bw = std::max(1.0e6, m.pinned_bandwidth_bytes_s);
    const double host_bw   = std::max(1.0e6, m.host_bandwidth_bytes_s);
    const double nvme_bw   = std::max(1.0e6, m.nvme_bandwidth_bytes_s);
    const double lan_bw    = std::max(1.0e6, m.lan_bandwidth_bytes_s);

    c.relative_cost[(int) tier::vram]       = 1.0;
    c.relative_cost[(int) tier::pinned_ram] = vram_bw / pinned_bw;
    c.relative_cost[(int) tier::host_ram]   = vram_bw / host_bw;
    c.relative_cost[(int) tier::nvme]       = vram_bw / nvme_bw;
    c.relative_cost[(int) tier::lan]        = vram_bw / lan_bw;

    return c;
}

// ------------------------------------------ Phase 6C: Intel B60 Backend Architecture ---

const char * backend_name(device_backend b) {
    switch (b) {
        case device_backend::cuda:       return "cuda";
        case device_backend::sycl_intel: return "sycl_intel";
        case device_backend::vulkan:     return "vulkan";
        case device_backend::openvino:   return "openvino";
        case device_backend::cpu:        return "cpu";
        default:                         return "unknown";
    }
}

device_backend select_optimal_backend(
        const std::vector<device_profile> & devices,
        bool prefer_intel_if_present) {
    if (devices.empty()) {
        return device_backend::cpu;
    }

    if (prefer_intel_if_present) {
        for (const auto & dev : devices) {
            if (dev.available && dev.backend == device_backend::sycl_intel) {
                return device_backend::sycl_intel;
            }
        }
    }

    // Standard priority: CUDA > SYCL (Intel) > Vulkan > OpenVINO > CPU
    for (const auto & dev : devices) {
        if (dev.available && dev.backend == device_backend::cuda) {
            return device_backend::cuda;
        }
    }
    for (const auto & dev : devices) {
        if (dev.available && dev.backend == device_backend::sycl_intel) {
            return device_backend::sycl_intel;
        }
    }
    for (const auto & dev : devices) {
        if (dev.available && dev.backend == device_backend::vulkan) {
            return device_backend::vulkan;
        }
    }
    for (const auto & dev : devices) {
        if (dev.available && dev.backend == device_backend::openvino) {
            return device_backend::openvino;
        }
    }

    return device_backend::cpu;
}

// ------------------------------------------ Phase 6D: Multi-Device Placement ---

multi_device_plan plan_multi_device_distribution(
        uint64_t model_bytes,
        int total_layers,
        int total_experts,
        uint64_t desired_kv_bytes,
        const std::vector<device_profile> & devices) {
    multi_device_plan p;
    p.total_model_bytes = model_bytes;
    p.total_kv_bytes = desired_kv_bytes;

    std::vector<const device_profile *> active_devs;
    for (const auto & d : devices) {
        if (d.available && d.free_vram_bytes > 512ull * 1024 * 1024) {
            active_devs.push_back(&d);
        }
    }

    if (active_devs.empty()) {
        p.valid = false;
        p.reason = "no available devices with sufficient VRAM headroom (>512 MB)";
        return p;
    }

    const uint64_t emergency_headroom = 1024ull * 1024 * 1024; // 1 GB reserve per device

    if (active_devs.size() == 1) {
        const auto * d = active_devs[0];
        device_placement dp;
        dp.device_id = d->device_id;
        dp.device_name = d->name;
        dp.backend = d->backend;
        dp.assigned_weights_bytes = model_bytes;
        dp.assigned_kv_bytes = desired_kv_bytes;
        dp.assigned_layers_start = 0;
        dp.assigned_layers_end = total_layers;
        dp.assigned_expert_count = total_experts;

        const uint64_t total_assigned = model_bytes + desired_kv_bytes;
        dp.vram_utilization_ratio = d->total_vram_bytes > 0 ? (double) total_assigned / d->total_vram_bytes : 1.0;
        p.placements.push_back(dp);

        if (total_assigned + emergency_headroom <= d->free_vram_bytes) {
            p.valid = true;
            p.predicted_throughput_ratio = 1.0;
            p.reason = "single-device full residency on " + d->name;
        } else {
            p.valid = false;
            p.reason = "insufficient VRAM on " + d->name + " (need " + gb_str(total_assigned) + " GB, free " + gb_str(d->free_vram_bytes) + " GB)";
        }
        return p;
    }

    // Heterogeneous Multi-Device Placement (e.g. RTX 4060 Ti 16GB + Intel B60 24GB)
    uint64_t total_usable_vram = 0;
    double total_compute = 0.0;
    for (const auto * d : active_devs) {
        const uint64_t usable = d->free_vram_bytes > emergency_headroom ? d->free_vram_bytes - emergency_headroom : 0;
        total_usable_vram += usable;
        total_compute += std::max(1.0, d->compute_tflops);
    }

    const uint64_t total_required = model_bytes + desired_kv_bytes;
    if (total_required > total_usable_vram) {
        p.valid = false;
        p.reason = "combined VRAM insufficient across " + std::to_string(active_devs.size()) +
                   " devices (need " + gb_str(total_required) + " GB, usable " + gb_str(total_usable_vram) + " GB)";
        return p;
    }

    int current_layer = 0;
    int current_expert = 0;

    for (size_t i = 0; i < active_devs.size(); ++i) {
        const auto * d = active_devs[i];
        const uint64_t dev_usable = d->free_vram_bytes > emergency_headroom ? d->free_vram_bytes - emergency_headroom : 0;
        const double vram_share = (double) dev_usable / (double) total_usable_vram;
        const double compute_share = std::max(1.0, d->compute_tflops) / total_compute;

        // Weighted balance between VRAM capacity and compute throughput
        const double weight_share = 0.6 * vram_share + 0.4 * compute_share;

        device_placement dp;
        dp.device_id = d->device_id;
        dp.device_name = d->name;
        dp.backend = d->backend;

        // Layer partitioning
        int layers_count = 0;
        if (i + 1 == active_devs.size()) {
            layers_count = total_layers - current_layer;
        } else {
            layers_count = std::max(1, (int) std::round(total_layers * weight_share));
            if (current_layer + layers_count > total_layers) {
                layers_count = total_layers - current_layer;
            }
        }
        dp.assigned_layers_start = current_layer;
        dp.assigned_layers_end = current_layer + layers_count;
        current_layer += layers_count;

        // Expert partitioning (capacity-driven: larger VRAM holds more MoE experts)
        int experts_count = 0;
        if (total_experts > 0) {
            if (i + 1 == active_devs.size()) {
                experts_count = total_experts - current_expert;
            } else {
                experts_count = std::max(0, (int) std::round(total_experts * vram_share));
                if (current_expert + experts_count > total_experts) {
                    experts_count = total_experts - current_expert;
                }
            }
            dp.assigned_expert_count = experts_count;
            current_expert += experts_count;
        }

        // Byte allocations
        dp.assigned_weights_bytes = (uint64_t) (model_bytes * ((double) layers_count / std::max(1, total_layers)));
        // Low-latency GPU 0 hosts root KV cache, secondary GPU hosts sequence branch KV
        dp.assigned_kv_bytes = (uint64_t) (desired_kv_bytes * vram_share);

        const uint64_t dev_assigned = dp.assigned_weights_bytes + dp.assigned_kv_bytes;
        dp.vram_utilization_ratio = d->total_vram_bytes > 0 ? (double) dev_assigned / d->total_vram_bytes : 1.0;

        p.placements.push_back(dp);
    }

    p.valid = true;
    // Pipeline parallelism overhead estimation (~15% communication penalty across PCIe)
    p.predicted_throughput_ratio = 0.85;
    p.reason = "heterogeneous multi-device partition across " + std::to_string(active_devs.size()) +
               " devices (" + active_devs[0]->name + " + " + active_devs[1]->name + ")";

    return p;
}

// ------------------------------------------ Phase 6E: Cross-Machine Fabric ---

fabric_spillover_plan plan_fabric_spillover(
        uint64_t payload_bytes,
        uint64_t local_headroom_bytes,
        double local_recompute_time_ms,
        const std::vector<fabric_node> & remote_nodes) {
    fabric_spillover_plan p;

    if (payload_bytes <= local_headroom_bytes) {
        p.spill_to_remote = false;
        p.local_bytes = payload_bytes;
        p.remote_bytes = 0;
        p.transfer_time_ms = 0.0;
        p.local_recompute_time_ms = local_recompute_time_ms;
        p.strategy = "local_only";
        p.reason = "payload (" + gb_str(payload_bytes) + " GB) fits within local headroom (" + gb_str(local_headroom_bytes) + " GB)";
        return p;
    }

    // Must evaluate spill to network fabric
    const fabric_node * best_node = nullptr;
    double best_score = std::numeric_limits<double>::infinity();

    for (const auto & node : remote_nodes) {
        if (!node.alive || (node.remote_free_vram_bytes + node.remote_free_ram_bytes) < payload_bytes) {
            continue;
        }

        const double transfer_ms = ((double) payload_bytes / std::max(1.0e6, node.bandwidth_bytes_s)) * 1000.0 + node.latency_ms;
        if (transfer_ms < best_score) {
            best_score = transfer_ms;
            best_node = &node;
        }
    }

    if (best_node == nullptr) {
        p.spill_to_remote = false;
        p.local_bytes = payload_bytes;
        p.remote_bytes = 0;
        p.strategy = "local_degraded";
        p.reason = "no alive remote fabric nodes with sufficient capacity for " + gb_str(payload_bytes) + " GB";
        return p;
    }

    p.target_node_id = best_node->node_id;
    p.transfer_time_ms = best_score;
    p.local_recompute_time_ms = local_recompute_time_ms;

    if (p.transfer_time_ms < local_recompute_time_ms || local_recompute_time_ms <= 0.0) {
        p.spill_to_remote = true;
        p.local_bytes = local_headroom_bytes;
        p.remote_bytes = payload_bytes > local_headroom_bytes ? payload_bytes - local_headroom_bytes : payload_bytes;
        p.strategy = "pipeline_parallel_spill";
        p.reason = "remote fabric transfer (" + num_str(p.transfer_time_ms) + " ms to " + best_node->node_id +
                   ") is faster than local recompute (" + num_str(local_recompute_time_ms) + " ms)";
    } else {
        p.spill_to_remote = false;
        p.local_bytes = payload_bytes;
        p.remote_bytes = 0;
        p.strategy = "local_recompute";
        p.reason = "local recompute (" + num_str(local_recompute_time_ms) + " ms) is faster than network transfer (" +
                   num_str(p.transfer_time_ms) + " ms to " + best_node->node_id + ")";
    }

    return p;
}

// ------------------------------------------ Framing Contract ----------------

bool serialize_kv_chunk_header(
        const kv_chunk_packet_header & hdr,
        uint8_t * out_buffer,
        size_t buffer_size) {
    if (out_buffer == nullptr || buffer_size < sizeof(kv_chunk_packet_header)) {
        return false;
    }
    std::memcpy(out_buffer, &hdr, sizeof(kv_chunk_packet_header));
    return true;
}

bool deserialize_kv_chunk_header(
        const uint8_t * in_buffer,
        size_t buffer_size,
        kv_chunk_packet_header & out_hdr) {
    if (in_buffer == nullptr || buffer_size < sizeof(kv_chunk_packet_header)) {
        return false;
    }
    std::memcpy(&out_hdr, in_buffer, sizeof(kv_chunk_packet_header));
    // Verify magic 0x4B534B56 ('K','S','K','V') and version
    if (out_hdr.magic != 0x4B534B56 || out_hdr.version != 1) {
        return false;
    }
    return true;
}

} // namespace ks

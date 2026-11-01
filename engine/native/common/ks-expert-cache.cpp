#include "ks-expert-cache.h"

namespace ks {

const char * expert_heat_name(expert_heat h) {
    switch (h) {
        case expert_heat::hot:  return "hot";
        case expert_heat::warm: return "warm";
        case expert_heat::cold: return "cold";
    }
    return "unknown";
}

const char * expert_route_name(expert_route r) {
    switch (r) {
        case expert_route::already_gpu:    return "already_gpu";
        case expert_route::ram_to_gpu:      return "ram_to_gpu";
        case expert_route::execute_on_cpu:  return "execute_on_cpu";
        case expert_route::ssd_to_ram_cpu:  return "ssd_to_ram_cpu";
        case expert_route::ssd_to_ram_gpu:  return "ssd_to_ram_gpu";
        case expert_route::remote_worker:   return "remote_worker";
    }
    return "unknown";
}

expert_heat classify_heat(const expert_stats & stats, const heat_thresholds & thresholds) {
    if (stats.calls == 0) {
        return expert_heat::cold;
    }
    if (stats.calls >= thresholds.hot_min_calls &&
        stats.reuse_interval_s <= thresholds.hot_reuse_interval_s) {
        return expert_heat::hot;
    }
    if (stats.reuse_interval_s <= thresholds.warm_reuse_interval_s) {
        return expert_heat::warm;
    }
    return expert_heat::cold;
}

expert_route choose_expert_route(
        const expert_stats & stats,
        bool expert_resident_on_gpu,
        bool expert_resident_in_ram,
        bool gpu_has_room,
        bool cpu_execution_viable,
        const heat_thresholds & thresholds) {
    if (expert_resident_on_gpu) {
        return expert_route::already_gpu;
    }

    const expert_heat heat = classify_heat(stats, thresholds);

    if (expert_resident_in_ram) {
        if (heat == expert_heat::hot && gpu_has_room) {
            return expert_route::ram_to_gpu;
        }
        if (cpu_execution_viable) {
            return expert_route::execute_on_cpu;
        }
        return expert_route::ram_to_gpu;
    }

    // Cold, not even in RAM.
    if (heat == expert_heat::hot && gpu_has_room) {
        return expert_route::ssd_to_ram_gpu;
    }
    if (cpu_execution_viable) {
        return expert_route::ssd_to_ram_cpu;
    }
    return expert_route::ssd_to_ram_gpu;
}

expert_route choose_expert_route_cost_based(
        const expert_stats & stats,
        bool expert_resident_on_gpu,
        bool expert_resident_in_ram,
        bool gpu_has_room,
        const execution_timings & timings,
        const heat_thresholds & thresholds) {
    if (expert_resident_on_gpu) {
        return expert_route::already_gpu;
    }

    // Evaluate FreeToken cost balance:
    // (transfer_time + gpu_compute_time) vs cpu_compute_time
    bool stage_is_faster = false;
    if (gpu_has_room && timings.pcie_bandwidth_bytes_s > 0.0 && timings.expert_bytes > 0) {
        const double transfer_ms = ((double) timings.expert_bytes / timings.pcie_bandwidth_bytes_s) * 1000.0;
        const double total_gpu_ms = transfer_ms + timings.gpu_compute_time_ms;
        stage_is_faster = total_gpu_ms < timings.cpu_compute_time_ms;
    }

    const expert_heat heat = classify_heat(stats, thresholds);

    if (expert_resident_in_ram) {
        if ((heat == expert_heat::hot || stage_is_faster) && gpu_has_room) {
            return expert_route::ram_to_gpu;
        }
        return expert_route::execute_on_cpu;
    }

    // Cold, on SSD / disk
    if ((heat == expert_heat::hot || stage_is_faster) && gpu_has_room) {
        return expert_route::ssd_to_ram_gpu;
    }
    return expert_route::ssd_to_ram_cpu;
}

expert_stats & expert_tracker::record_call(const std::string & expert_id, double now_s, bool was_hit, uint32_t clock_tick) {
    expert_stats & s = stats_[expert_id];

    if (s.calls > 0) {
        const double gap = now_s - s.last_access_s;
        // Running average, weighted toward recent behavior (0.3/0.7 split) --
        // an expert whose access pattern shifts should reclassify within a
        // handful of calls, not be dragged down by ancient history.
        s.reuse_interval_s = s.calls == 1 ? gap : (0.3 * gap + 0.7 * s.reuse_interval_s);
    }

    s.calls++;
    s.routing_heat++;
    s.last_clock_tick = clock_tick;
    s.last_access_s = now_s;
    if (was_hit) {
        s.cache_hits++;
    } else {
        s.cache_misses++;
    }
    return s;
}

uint64_t lfru_score(const expert_stats & stats, uint32_t clock) {
    const uint64_t freq = (uint64_t) stats.routing_heat;
    const uint32_t age = (clock >= stats.last_clock_tick) ? (clock - stats.last_clock_tick) : 0;
    const uint64_t recency = (age < 255) ? (255 - age) : 0;
    return (freq << 8) | recency;
}

bool should_promote(uint32_t hot_heat, uint32_t cold_heat) {
    // Colibrì 25% + 4 hysteresis gate: requires candidate to overcome cold + 25% margin + 4 hits
    const uint32_t threshold = cold_heat + (cold_heat >> 2) + 4;
    return hot_heat >= threshold;
}

bool should_promote_lfru(const expert_stats & candidate, const expert_stats & incumbent, uint32_t clock) {
    if (should_promote(candidate.routing_heat, incumbent.routing_heat)) {
        return true;
    }
    if (candidate.routing_heat >= 4 && candidate.routing_heat == incumbent.routing_heat) {
        return lfru_score(candidate, clock) > lfru_score(incumbent, clock);
    }
    return false;
}

void decay_heat(expert_stats & stats) {
    stats.routing_heat >>= 1;
}

void expert_tracker::decay_all() {
    for (auto & kv : stats_) {
        decay_heat(kv.second);
    }
}

std::string expert_tracker::pick_swap_candidate(
        const std::string & candidate_id,
        const std::vector<std::string> & resident_ids,
        uint32_t current_clock) const {
    const expert_stats * cand_stats = find(candidate_id);
    if (!cand_stats || cand_stats->routing_heat < 4) {
        return ""; // Candidate hasn't cleared minimum admission barrier
    }

    if (resident_ids.empty()) {
        return "";
    }

    std::string coldest_id;
    uint64_t min_score = UINT64_MAX;
    uint32_t min_heat = UINT32_MAX;

    for (const auto & r_id : resident_ids) {
        const expert_stats * r_stats = find(r_id);
        uint32_t r_heat = r_stats ? r_stats->routing_heat : 0;
        uint64_t r_score = r_stats ? lfru_score(*r_stats, current_clock) : 0;

        if (r_score < min_score) {
            min_score = r_score;
            min_heat = r_heat;
            coldest_id = r_id;
        }
    }

    if (!coldest_id.empty()) {
        if (should_promote(cand_stats->routing_heat, min_heat)) {
            return coldest_id;
        }
    }

    return "";
}

const expert_stats * expert_tracker::find(const std::string & expert_id) const {
    auto it = stats_.find(expert_id);
    return it == stats_.end() ? nullptr : &it->second;
}

std::vector<std::pair<std::string, expert_heat>> expert_tracker::classify_all(
        const heat_thresholds & thresholds) const {
    std::vector<std::pair<std::string, expert_heat>> out;
    out.reserve(stats_.size());
    for (const auto & [id, stats] : stats_) {
        out.emplace_back(id, classify_heat(stats, thresholds));
    }
    return out;
}

} // namespace ks

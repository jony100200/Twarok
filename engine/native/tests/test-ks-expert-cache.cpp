// Unit tests for the global hot-expert cache tracker/classifier. No GPU, no
// I/O, no live model.

#include "ks-expert-cache.h"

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
    printf("expert_cache:\n");

    {
        // Never called -> cold, by definition (not "unknown treated as hot").
        ks::expert_stats fresh;
        ok(ks::classify_heat(fresh) == ks::expert_heat::cold, "zero calls -> cold");
    }
    {
        ks::expert_tracker tracker;
        double t = 0.0;
        for (int i = 0; i < 5; i++) {
            tracker.record_call("expert_0", t, /*was_hit=*/i > 0);
            t += 0.5;  // called every 500ms -- should read as hot
        }
        const ks::expert_stats * s = tracker.find("expert_0");
        ok(s != nullptr, "tracked expert is findable");
        ok(s->calls == 5, "call count accumulates");
        ok(ks::classify_heat(*s) == ks::expert_heat::hot, "frequent reuse -> hot");
    }
    {
        ks::expert_tracker tracker;
        tracker.record_call("expert_cold", 0.0, false);
        tracker.record_call("expert_cold", 100.0, false);  // 100s gap
        const ks::expert_stats * s = tracker.find("expert_cold");
        ok(ks::classify_heat(*s) == ks::expert_heat::cold, "100s reuse gap -> cold, past the warm threshold");
    }
    {
        ok(ks::expert_tracker{}.find("never_called") == nullptr, "unknown expert -> nullptr, not a default-constructed lie");
    }
    {
        ks::expert_stats s;
        s.cache_hits = 3;
        s.cache_misses = 1;
        ok(s.hit_rate() > 0.749 && s.hit_rate() < 0.751, "hit_rate() computes hits/(hits+misses)");
        ok(ks::expert_stats{}.hit_rate() == 0.0, "hit_rate() is 0 with no calls, not a divide-by-zero");
    }
    {
        // Resident on GPU -> trivially route there, regardless of heat.
        ks::expert_stats s;
        auto route = ks::choose_expert_route(s, /*on_gpu=*/true, false, true, true);
        ok(route == ks::expert_route::already_gpu, "resident on GPU -> already_gpu, heat irrelevant");
    }
    {
        // Hot, in RAM, GPU has room -> promote to GPU.
        ks::expert_tracker tracker;
        double t = 0.0;
        for (int i = 0; i < 5; i++) { tracker.record_call("e", t, true); t += 0.5; }
        auto route = ks::choose_expert_route(*tracker.find("e"), false, true, true, true);
        ok(route == ks::expert_route::ram_to_gpu, "hot + in RAM + GPU room -> ram_to_gpu");
    }
    {
        // Cold, not resident anywhere, CPU execution viable -> route to CPU, not GPU.
        ks::expert_stats cold;
        auto route = ks::choose_expert_route(cold, false, false, /*gpu_has_room=*/true,
                                             /*cpu_execution_viable=*/true);
        ok(route == ks::expert_route::ssd_to_ram_cpu, "cold + CPU viable -> ssd_to_ram_cpu, don't burn GPU room on it");
    }
    {
        ok(std::string(ks::expert_heat_name(ks::expert_heat::warm)) == "warm", "expert_heat_name(warm)");
        ok(std::string(ks::expert_route_name(ks::expert_route::remote_worker)) == "remote_worker",
           "expert_route_name(remote_worker)");
    }
    {
        // Colibrì LFRU scoring: frequency dominates (<< 8), recency breaks ties (0..255).
        ks::expert_stats high_freq;
        high_freq.routing_heat = 5;
        high_freq.last_clock_tick = 10;

        ks::expert_stats low_freq_fresh;
        low_freq_fresh.routing_heat = 2;
        low_freq_fresh.last_clock_tick = 50;

        uint32_t now_tick = 50;
        uint64_t score_high = ks::lfru_score(high_freq, now_tick);
        uint64_t score_low = ks::lfru_score(low_freq_fresh, now_tick);

        ok(score_high > score_low, "LFRU: higher frequency beats fresh low-frequency");

        // When frequency is equal, recent access breaks tie
        ks::expert_stats freq_tied_old;
        freq_tied_old.routing_heat = 5;
        freq_tied_old.last_clock_tick = 10;
        uint64_t score_tied_old = ks::lfru_score(freq_tied_old, now_tick);

        ks::expert_stats freq_tied_fresh;
        freq_tied_fresh.routing_heat = 5;
        freq_tied_fresh.last_clock_tick = 49;
        uint64_t score_tied_fresh = ks::lfru_score(freq_tied_fresh, now_tick);

        ok(score_tied_fresh > score_tied_old, "LFRU: recency breaks ties when frequency is equal");
    }
    {
        // Colibrì 25% + 4 hysteresis promotion gate
        // cold = 0 -> threshold is 0 + 0 + 4 = 4
        ok(!ks::should_promote(3, 0), "Hysteresis: heat 3 cannot promote over cold 0 (min barrier is 4)");
        ok(ks::should_promote(4, 0), "Hysteresis: heat 4 promotes over cold 0");

        // cold = 10 -> threshold is 10 + 2 + 4 = 16
        ok(!ks::should_promote(15, 10), "Hysteresis: heat 15 cannot promote over heat 10 (needs 16)");
        ok(ks::should_promote(16, 10), "Hysteresis: heat 16 promotes over heat 10 (25% + 4 barrier)");
    }
    {
        // Half-life decay
        ks::expert_stats s;
        s.routing_heat = 16;
        ks::decay_heat(s);
        ok(s.routing_heat == 8, "decay_heat: 16 -> 8");
        ks::decay_heat(s);
        ok(s.routing_heat == 4, "decay_heat: 8 -> 4");

        ks::expert_tracker tracker;
        tracker.record_call("e1", 0.0, true, 1);
        tracker.record_call("e1", 0.1, true, 2);
        tracker.record_call("e1", 0.2, true, 3);
        tracker.record_call("e1", 0.3, true, 4); // heat = 4
        tracker.decay_all();
        const ks::expert_stats * e1 = tracker.find("e1");
        ok(e1 && e1->routing_heat == 2, "decay_all decays all tracked experts (4 -> 2)");
    }
    {
        // Swap candidate selection
        ks::expert_tracker tracker;
        // Populate resident experts
        for (int i = 0; i < 10; i++) {
            tracker.record_call("resident_hot", 0.1 * i, true, i); // heat = 10
        }
        for (int i = 0; i < 2; i++) {
            tracker.record_call("resident_cold", 0.1 * i, true, i); // heat = 2
        }

        std::vector<std::string> residents = {"resident_hot", "resident_cold"};

        // Candidate with heat < 4 cannot swap
        for (int i = 0; i < 3; i++) {
            tracker.record_call("cand_weak", 0.1 * i, false, i); // heat = 3
        }
        ok(tracker.pick_swap_candidate("cand_weak", residents, 20).empty(),
           "pick_swap_candidate: heat 3 cannot clear minimum admission barrier");

        // Candidate with heat >= cold + cold/4 + 4 = 2 + 0 + 4 = 6
        for (int i = 0; i < 7; i++) {
            tracker.record_call("cand_strong", 0.1 * i, false, i); // heat = 7
        }
        std::string evict_id = tracker.pick_swap_candidate("cand_strong", residents, 20);
        ok(evict_id == "resident_cold", "pick_swap_candidate: correctly targets resident_cold for eviction");
    }
    {
        // FreeToken cost-based route selection
        ks::expert_stats stats;
        stats.calls = 1; // cold

        ks::execution_timings fast_stage;
        fast_stage.expert_bytes = 20ull * 1024 * 1024; // 20 MB
        fast_stage.pcie_bandwidth_bytes_s = 13.22e9;    // 13.22 GB/s -> ~1.5 ms transfer
        fast_stage.gpu_compute_time_ms = 1.0;           // total GPU = 2.5 ms
        fast_stage.cpu_compute_time_ms = 15.0;          // CPU = 15.0 ms

        auto route_fast = ks::choose_expert_route_cost_based(
            stats, false, true, true, fast_stage);
        ok(route_fast == ks::expert_route::ram_to_gpu,
           "cost_based: GPU staging faster -> ram_to_gpu");

        ks::execution_timings slow_stage;
        slow_stage.expert_bytes = 200ull * 1024 * 1024; // 200 MB
        slow_stage.pcie_bandwidth_bytes_s = 2.0e9;       // 2 GB/s -> 100 ms transfer
        slow_stage.gpu_compute_time_ms = 5.0;            // total GPU = 105 ms
        slow_stage.cpu_compute_time_ms = 20.0;           // CPU = 20.0 ms

        auto route_slow = ks::choose_expert_route_cost_based(
            stats, false, true, true, slow_stage);
        ok(route_slow == ks::expert_route::execute_on_cpu,
           "cost_based: CPU execution faster -> execute_on_cpu");
    }

    if (g_fail > 0) {
        printf("%d test(s) FAILED\n", g_fail);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}

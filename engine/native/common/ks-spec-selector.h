#pragma once

// KS speculative-mode selector -- goal doc Phase 15: "never enable them
// merely because supported... measure... then automatically choose."
//
// This is a PURE DECISION FUNCTION over already-measured stats (same
// philosophy as ks-planner.h: no I/O, no globals, no probing, no live
// drafter-swapping). Swapping the active speculative strategy mid-session is
// real new server infrastructure (model/drafter lifecycle, slot state) that
// this file deliberately does NOT attempt -- selecting a mode from measured
// candidates is the bounded, honest piece; wiring it to actually swap a live
// server's drafter is separate, larger work, not done here.
//
// Existing telemetry this is designed to consume (tools/server/server-task.cpp):
// n_draft_tokens, n_draft_accepted, n_draft_verif_steps, n_accepted_per_pos.

#include <cstdint>
#include <string>
#include <vector>

namespace ks {

enum class spec_mode : int {
    none = 0,
    mtp,
    dflash,
    eagle,
    ngram,
    combination,
};

const char * spec_mode_name(spec_mode m);

// One measured run of one candidate mode on one workload.
struct spec_mode_stats {
    spec_mode mode          = spec_mode::none;
    uint64_t  proposed      = 0;   // tokens the drafter proposed
    uint64_t  accepted      = 0;   // tokens the target model accepted
    double    drafter_vram_mb = 0.0;
    double    lost_kv_capacity_mb = 0.0; // KV space the drafter's own context costs
    double    verification_cost_ms = 0.0;
    double    final_tok_s   = 0.0; // the number that actually matters
    bool      measured      = false; // false => this candidate was not run

    double acceptance_rate() const {
        return proposed > 0 ? (double) accepted / (double) proposed : 0.0;
    }
};

struct selection {
    spec_mode   mode = spec_mode::none;
    std::string reason;
};

// Picks the candidate with the highest measured final_tok_s among `measured`
// entries. `none` (no speculation) is always a valid fallback baseline --
// pass it explicitly as one of the candidates if you want it considered, the
// same way ks-planner treats "reject" as a real outcome, not an omission.
// Unmeasured candidates (measured=false) are ignored, never guessed at:
// Phase 15 forbids enabling a method "merely because supported."
selection choose_spec_mode(const std::vector<spec_mode_stats> & candidates);

// Live per-slot draft-size controller (ported from Strata src/spec/controller.cpp + draft_policy.cpp, MIT).
// Each step pick k in [0, k_max] maximising  E[tokens committed | k] / T(k):
//   E(k) = 1 + p0 + p0*p1 + ...       p_i = EMA of position i's conditional acceptance
//   T(k) = measured round time of a k-draft step on this machine (EMA; unseen k scaled from seen ones)
// k = 0 (plain decoding) unless the best k beats it by `min_gain`. While idle at k = 0 the acceptance is never
// observed, so after `probe_every` idle steps one small draft is tried. Only WHICH drafts are verified changes;
// the output is identical. This is why MTP stops costing time on prose and keeps its gain on code.
class spec_controller {
public:
    static constexpr int K_MAX = 8;

    explicit spec_controller(int k_max = 3, double min_gain = 0.05, double ema = 0.1, int probe_every = 16);

    int  choose();                                            // draft size for this step, 0 = do not draft
    void observe(int k, int accepted, double round_ms);       // after the step: k drafted, `accepted` kept
    void reset_acceptance();                                  // new request: content changes, costs stay

    double accept(int pos) const { return p_[pos]; }
    double cost_ms(int k) const;

private:
    double expected(int k) const;

    int    k_max_;
    double min_gain_, ema_;
    int    probe_every_, idle_ = 0;
    double p_[K_MAX]          = {};
    double cost_[K_MAX + 1]   = {};
    double cost_n_[K_MAX + 1] = {};
};

} // namespace ks

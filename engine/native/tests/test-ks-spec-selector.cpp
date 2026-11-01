// Unit tests for the KS speculative-mode selector.
// No GPU, no I/O -- pure decision function on measured stats, same
// philosophy as test-ks-planner.cpp.

#include "ks-spec-selector.h"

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
    printf("choose_spec_mode:\n");

    {
        // No candidates measured at all -- must default to NONE, not guess.
        auto sel = ks::choose_spec_mode({});
        ok(sel.mode == ks::spec_mode::none, "empty input -> NONE");
    }
    {
        // Only unmeasured entries -- still NONE, never picks an unmeasured mode.
        std::vector<ks::spec_mode_stats> candidates = {
            { ks::spec_mode::mtp, 100, 80, 500, 200, 1.0, 999.0, /*measured=*/false },
        };
        auto sel = ks::choose_spec_mode(candidates);
        ok(sel.mode == ks::spec_mode::none, "unmeasured-only -> NONE, ignores its own high final_tok_s");
    }
    {
        // Highest final_tok_s wins, even with a lower acceptance rate.
        std::vector<ks::spec_mode_stats> candidates = {
            { ks::spec_mode::none,   0,   0,   0,   0,   0.0,  50.0, true },
            { ks::spec_mode::ngram,  1000, 550, 300, 100, 2.0, 378.8, true }, // measured 5.5x from memory
            { ks::spec_mode::mtp,    1000, 900, 500, 200, 3.0, 200.0, true }, // higher acceptance, lower final speed
        };
        auto sel = ks::choose_spec_mode(candidates);
        ok(sel.mode == ks::spec_mode::ngram, "ngram wins on final_tok_s despite lower acceptance than mtp");
        ok(sel.reason.find("NGRAM") != std::string::npos, "reason names the winning mode");
    }
    {
        // NONE baseline beats a speculative mode that's actually slower
        // (verification overhead exceeded the benefit).
        std::vector<ks::spec_mode_stats> candidates = {
            { ks::spec_mode::none,   0,  0,  0,   0,   0.0, 100.0, true },
            { ks::spec_mode::eagle,  1000, 200, 800, 400, 5.0, 60.0, true }, // low acceptance, net loss
        };
        auto sel = ks::choose_spec_mode(candidates);
        ok(sel.mode == ks::spec_mode::none, "NONE wins when speculation nets a real slowdown");
    }
    {
        double rate = ks::spec_mode_stats{ ks::spec_mode::mtp, 100, 55 }.acceptance_rate();
        ok(rate > 0.549 && rate < 0.551, "acceptance_rate() computes accepted/proposed");
        double zero_rate = ks::spec_mode_stats{}.acceptance_rate();
        ok(zero_rate == 0.0, "acceptance_rate() is 0 when proposed == 0, not a divide-by-zero");
    }
    {
        ok(std::string(ks::spec_mode_name(ks::spec_mode::dflash)) == "DFlash", "spec_mode_name(dflash)");
        ok(std::string(ks::spec_mode_name(ks::spec_mode::combination)) == "COMBINATION", "spec_mode_name(combination)");
    }

    printf("spec_controller:\n");

    // A machine where verifying k drafts costs 40 ms * shape(k); each drafted position is accepted with probability
    // `p` (deterministic: position i is accepted while i < floor of an accumulator) -- runs N steps, returns the mean k.
    auto run = [](double p, int steps) {
        ks::spec_controller ctl(3);
        static const double shape[] = { 1.0, 1.35, 1.7, 2.05 };
        double acc = 0.0, sum_k = 0.0;
        for (int s = 0; s < steps; ++s) {
            const int k = ctl.choose();
            int accepted = 0;
            for (int i = 0; i < k; ++i) {
                acc += p;
                if (acc < 1.0) break;
                acc -= 1.0;
                accepted++;
            }
            ctl.observe(k, accepted, 40.0 * shape[k]);
            sum_k += k;
        }
        return sum_k / steps;
    };
    {
        const double prose = run(0.35, 400);   // like the 40% acceptance measured on prose
        ok(prose < 0.5, "low acceptance (prose) -> mostly plain decoding, mean k " + std::to_string(prose));
        const double code = run(0.9, 400);     // like the 80%+ measured on code
        ok(code > 2.0, "high acceptance (code) -> drafts deep, mean k " + std::to_string(code));
    }
    {
        ks::spec_controller ctl(3, 0.05, 0.1, /*probe_every=*/4);
        ctl.observe(0, 0, 40.0);
        for (int i = 0; i < 30; ++i) ctl.observe(1, 0, 54.0);   // drafting has been useless
        int draws = 0;
        for (int i = 0; i < 8; ++i) draws += ctl.choose() > 0;
        ok(draws == 2, "idle controller still probes every 4th step (got " + std::to_string(draws) + " of 8)");
    }
    {
        ks::spec_controller ctl(0);
        ok(ctl.choose() == 0, "k_max 0 never drafts, never probes");
    }

    if (g_fail > 0) {
        printf("%d test(s) FAILED\n", g_fail);
        return 1;
    }
    printf("all tests passed\n");
    return 0;
}

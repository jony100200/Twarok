#include "ks-spec-selector.h"

#include <algorithm>
#include <cstdio>

namespace ks {

const char * spec_mode_name(spec_mode m) {
    switch (m) {
        case spec_mode::none:        return "NONE";
        case spec_mode::mtp:         return "MTP";
        case spec_mode::dflash:      return "DFlash";
        case spec_mode::eagle:       return "EAGLE";
        case spec_mode::ngram:       return "NGRAM";
        case spec_mode::combination: return "COMBINATION";
    }
    return "UNKNOWN";
}

selection choose_spec_mode(const std::vector<spec_mode_stats> & candidates) {
    const spec_mode_stats * best = nullptr;

    for (const auto & c : candidates) {
        if (!c.measured) {
            continue;
        }
        if (best == nullptr || c.final_tok_s > best->final_tok_s) {
            best = &c;
        }
    }

    if (best == nullptr) {
        return { spec_mode::none,
                 "no measured candidates -- defaulting to NONE rather than "
                 "guessing (Phase 15: never enable speculation merely "
                 "because it exists)" };
    }

    char buf[256];
    snprintf(buf, sizeof(buf),
             "%s measured fastest at %.1f tok/s (acceptance %.1f%%, %.0f MB "
             "drafter VRAM, %.0f MB KV lost, %.2f ms verify)",
             spec_mode_name(best->mode), best->final_tok_s,
             best->acceptance_rate() * 100.0, best->drafter_vram_mb,
             best->lost_kv_capacity_mb, best->verification_cost_ms);

    return { best->mode, std::string(buf) };
}

// Relative round cost by k (1 + drafts verified), used only for k not measured yet; from Strata's measured curve.
static const double k_shape[spec_controller::K_MAX + 1] = { 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6, 4.0 };
static const double k_prior_accept = 0.7;

spec_controller::spec_controller(int k_max, double min_gain, double ema, int probe_every)
    : k_max_(std::clamp(k_max, 0, K_MAX)), min_gain_(min_gain), ema_(ema), probe_every_(probe_every) {
    reset_acceptance();
}

void spec_controller::reset_acceptance() {
    std::fill(p_, p_ + K_MAX, k_prior_accept);
    idle_ = 0;
}

double spec_controller::cost_ms(int k) const {
    k = std::clamp(k, 0, K_MAX);
    if (cost_n_[k] > 0) {
        return cost_[k];
    }
    double num = 0.0, den = 0.0;                     // scale from measured sizes, weighted by how often seen
    for (int u = 0; u <= K_MAX; ++u) {
        if (cost_n_[u] > 0) {
            const double w = std::min(cost_n_[u], 20.0);
            num += w * cost_[u] * k_shape[k] / k_shape[u];
            den += w;
        }
    }
    return den > 0 ? num / den : k_shape[k];
}

double spec_controller::expected(int k) const {
    double e = 1.0, run = 1.0;                       // the verify pass always commits one token
    for (int i = 0; i < k; ++i) {
        run *= p_[i];
        e += run;
    }
    return e;
}

int spec_controller::choose() {
    const double base = 1.0 / cost_ms(0);
    int    best_k    = 0;
    double best_rate = base;
    for (int k = 1; k <= k_max_; ++k) {
        const double rate = expected(k) / cost_ms(k);
        if (rate > best_rate) {
            best_rate = rate;
            best_k    = k;
        }
    }
    if (best_k > 0 && best_rate >= base * (1.0 + min_gain_)) {
        idle_ = 0;
        return best_k;
    }
    if (k_max_ > 0 && ++idle_ >= probe_every_) {     // re-measure: the content may have turned predictable
        idle_ = 0;
        return std::min(2, k_max_);
    }
    return 0;
}

void spec_controller::observe(int k, int accepted, double round_ms) {
    k = std::clamp(k, 0, K_MAX);
    if (round_ms > 0) {
        cost_[k] = cost_n_[k] > 0 ? (1.0 - ema_) * cost_[k] + ema_ * round_ms : round_ms;
        cost_n_[k] += 1.0;
    }
    if (k == 0) {
        return;
    }
    accepted = std::clamp(accepted, 0, k);
    const int seen = std::min(k, accepted + 1);      // positions < accepted hit; position `accepted` missed
    for (int i = 0; i < seen; ++i) {
        p_[i] += ema_ * ((i < accepted ? 1.0 : 0.0) - p_[i]);
    }
    if (accepted == k) {                             // never-tested deeper positions drift toward the deepest seen
        for (int i = k; i < K_MAX; ++i) {
            p_[i] += ema_ * (p_[k - 1] - p_[i]);
        }
    }
}

} // namespace ks

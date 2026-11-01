// llama-ks-plan -- show what the KS adaptive planner would decide on THIS box.
//
// Why this exists: ggml reports free VRAM from a bare cudaMemGetInfo, and its
// only correction is fenced behind `#if defined(__linux__)`. On Windows/WDDM
// that number can be far larger than reality (7.8 GB measured on the 4060 Ti),
// and common_fit_params() plans directly against it. Over-committing VRAM does
// not raise -- it pages, at a measured 4.3x. So this tool asks ggml AND an
// independent source, keeps the smaller, and shows the gap.
//
// Usage:
//   llama-ks-plan [--need-gb N] [--reserve-gb N] [--host-ram-gb N]
//                 [--nvme-gb N] [--lan-gb N] [--json]
//
// --lan-gb feeds the tier::lan placeholder below with a caller-measured RPC
// worker capacity (e.g. from `llama-server --rpc host:port --list-devices`).
// Left at 0 (the default) the tier stays unavailable, same as before.

#include "ggml-backend.h"
#include "ks-planner.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint64_t GB = 1024ull * 1024 * 1024;

static uint64_t gb_to_bytes(double gb) {
    return (uint64_t) (gb * (double) GB);
}

static double bytes_to_gb(uint64_t b) {
    return (double) b / (double) GB;
}

// Independent second opinion on free VRAM. nvidia-smi reports what the driver
// actually has committed, including other processes; it is the check on
// cudaMemGetInfo, not a replacement for it. Absent/failed => no probe, and the
// planner will say the single remaining source is unverified.
static bool probe_nvidia_smi(uint64_t & free_bytes, uint64_t & total_bytes) {
#if defined(_WIN32)
    FILE * pipe = _popen("nvidia-smi --query-gpu=memory.used,memory.total "
                         "--format=csv,noheader,nounits 2>NUL", "r");
#else
    FILE * pipe = popen("nvidia-smi --query-gpu=memory.used,memory.total "
                        "--format=csv,noheader,nounits 2>/dev/null", "r");
#endif
    if (!pipe) {
        return false;
    }
    char buf[256] = {0};
    const bool got = fgets(buf, sizeof(buf), pipe) != nullptr;
#if defined(_WIN32)
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    if (!got) {
        return false;
    }
    double used_mb = 0.0;
    double total_mb = 0.0;
    if (sscanf(buf, "%lf , %lf", &used_mb, &total_mb) != 2 || total_mb <= 0.0) {
        return false;
    }
    total_bytes = (uint64_t) (total_mb * 1024.0 * 1024.0);
    const double free_mb = total_mb - used_mb;
    free_bytes = free_mb > 0.0 ? (uint64_t) (free_mb * 1024.0 * 1024.0) : 0;
    return true;
}

int main(int argc, char ** argv) {
    double need_gb     = 0.0;   // 0 => unknown; planner stages for safety
    double reserve_gb  = 1.0;
    double host_ram_gb = 0.0;
    double nvme_gb     = 0.0;
    double lan_gb      = 0.0;
    bool   as_json     = false;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](double & dst) {
            if (i + 1 < argc) {
                dst = atof(argv[++i]);
            }
        };
        if      (a == "--need-gb")     { next(need_gb); }
        else if (a == "--reserve-gb")  { next(reserve_gb); }
        else if (a == "--host-ram-gb") { next(host_ram_gb); }
        else if (a == "--nvme-gb")     { next(nvme_gb); }
        else if (a == "--lan-gb")      { next(lan_gb); }
        else if (a == "--json")        { as_json = true; }
        else if (a == "-h" || a == "--help") {
            printf("usage: %s [--need-gb N] [--reserve-gb N] [--host-ram-gb N] "
                   "[--nvme-gb N] [--lan-gb N] [--json]\n", argv[0]);
            return 0;
        }
    }

    ggml_backend_load_all();

    // ---- probe every GPU device ggml can see ----
    uint64_t ggml_free = 0;
    uint64_t ggml_total = 0;
    bool     have_ggml = false;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t f = 0;
        size_t t = 0;
        ggml_backend_dev_memory(dev, &f, &t);
        if (t > 0) {
            ggml_free  = f;
            ggml_total = t;
            have_ggml  = true;
            break;   // single-GPU box; multi-GPU planning is a later deliverable
        }
    }

    uint64_t smi_free = 0;
    uint64_t smi_total = 0;
    const bool have_smi = probe_nvidia_smi(smi_free, smi_total);

    std::vector<ks::probe> probes = {
        { "ggml/cudaMemGetInfo", ggml_free, ggml_total, have_ggml },
        { "nvidia-smi",          smi_free,  smi_total,  have_smi  },
    };

    const ks::budget b = ks::reconcile(probes, gb_to_bytes(reserve_gb));

    std::vector<ks::tier_capacity> tiers = {
        { ks::tier::vram,       b.usable_bytes,            b.usable_bytes > 0 },
        { ks::tier::pinned_ram, 0,                         false },
        { ks::tier::host_ram,   gb_to_bytes(host_ram_gb),  host_ram_gb > 0 },
        { ks::tier::nvme,       gb_to_bytes(nvme_gb),      nvme_gb > 0 },
        { ks::tier::lan,        gb_to_bytes(lan_gb),       lan_gb > 0 },
    };

    const ks::plan p = ks::plan_execution(gb_to_bytes(need_gb), tiers);

    if (as_json) {
        printf("{\"budget\":%s,\"plan\":%s}\n",
               ks::to_json(b).c_str(), ks::to_json(p).c_str());
        return 0;
    }

    printf("\nKS adaptive planner\n");
    printf("-------------------\n");
    printf("probes:\n");
    for (const ks::probe & pr : probes) {
        if (pr.valid) {
            printf("  %-22s free %7.2f GB   total %7.2f GB\n",
                   pr.source.c_str(), bytes_to_gb(pr.free_bytes), bytes_to_gb(pr.total_bytes));
        } else {
            printf("  %-22s unavailable\n", pr.source.c_str());
        }
    }

    printf("\nbudget:\n");
    if (!b.measured) {
        printf("  NOT MEASURED -- %s\n", b.note.c_str());
    } else {
        printf("  free    %7.2f GB   (from '%s' -- the smallest of %d source(s))\n",
               bytes_to_gb(b.free_bytes), b.free_source.c_str(),
               (int) (have_ggml + have_smi));
        printf("  reserve %7.2f GB\n", bytes_to_gb(b.reserve_bytes));
        printf("  usable  %7.2f GB\n", bytes_to_gb(b.usable_bytes));
        if (b.sources_disagree) {
            printf("\n  *** SOURCES DISAGREE BY %.2f GB ***\n", bytes_to_gb(b.disagreement_bytes));
            printf("  %s\n", b.note.c_str());
        } else if (!b.note.empty()) {
            printf("  note: %s\n", b.note.c_str());
        }
    }

    printf("\nplan:\n");
    printf("  mode      %s\n", ks::mode_name(p.m));
    printf("  reason    %s\n", p.reason.c_str());
    if (!p.placements.empty()) {
        printf("  placement ");
        for (size_t i = 0; i < p.placements.size(); i++) {
            printf("%s%.2f GB %s", i ? " + " : "",
                   bytes_to_gb(p.placements[i].bytes), ks::tier_name(p.placements[i].t));
        }
        printf("\n");
    }
    printf("  cost      %.2fx full residency\n", p.predicted_cost);
    if (p.degraded) {
        printf("\n  !! QUALITY: %s\n", p.quality_note.c_str());
    }
    printf("\n");
    return 0;
}

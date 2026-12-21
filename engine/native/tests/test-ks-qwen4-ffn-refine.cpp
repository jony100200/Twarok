#include "../src/ks-qwen4-ffn-refine.h"

#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
    check(!ks_qwen4_ffn_refine::parse(nullptr, 40).enabled(), "default must be off");
    check(!ks_qwen4_ffn_refine::parse("", 40).enabled(), "empty must be off");
    const auto plan = ks_qwen4_ffn_refine::parse("12:50", 40);
    check(plan.enabled() && plan.layer == 12 && plan.scale == 0.5f, "valid plan rejected");
    for (const char * bad : {"0:50", "39:50", "40:50", "12:0", "12:101", "12:-5", "12:50:2", "4294967296:50", " 12:50", "12:", "abc"}) {
        bool rejected = false;
        try {
            (void) ks_qwen4_ffn_refine::parse(bad, 40);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, bad);
    }
    std::puts("QWEN4_FFN_REFINE_CONFIG_PASS");
}

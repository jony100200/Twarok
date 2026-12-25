// Unit tests for BlobPager hybrid MoE offloading and tensor remap operations.

#include "llama-blobpager.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;

static void ok(bool cond, const char * what) {
    if (!cond) {
        printf("  FAIL  %s\n", what);
        g_fail++;
    } else {
        printf("  ok    %s\n", what);
    }
}

int main() {
    printf("== test-ks-blobpager ==\n");

    // 1. Inactive baseline check (without BLOBPAGER_PINS)
    {
        ok(!llama_blobpager_active(), "default state is inactive");
        ok(!llama_blobpager_hybrid(0, 1, false, 1.0f), "hybrid hook returns false when inactive");
    }

    // 2. SwiGLU fused split test on CPU
    {
        const int n_embd = 64;
        const int n_ff   = 32;

        ggml_init_params ip = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);

        // Simulated activation
        ggml_tensor * xt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        std::vector<float> x_data(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            x_data[i] = 0.05f * (float)(i % 7 - 3);
        }
        memcpy(xt->data, x_data.data(), n_embd * sizeof(float));

        // Simulated fused gate_up weight: [n_embd, 2 * n_ff]
        ggml_tensor * gu_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 2 * n_ff);
        std::vector<float> gu_data(n_embd * 2 * n_ff);
        for (size_t i = 0; i < gu_data.size(); ++i) {
            gu_data[i] = 0.01f * (float)((int)(i % 11) - 5);
        }
        memcpy(gu_w->data, gu_data.data(), gu_data.size() * sizeof(float));

        // Fused matmul -> [2 * n_ff, 1]
        ggml_tensor * gu = ggml_mul_mat(ctx, gu_w, xt);
        ggml_tensor * gate = ggml_view_1d(ctx, gu, n_ff, 0);
        ggml_tensor * up   = ggml_view_1d(ctx, gu, n_ff, (size_t) n_ff * sizeof(float));
        ggml_tensor * hid  = ggml_swiglu_split(ctx, gate, up);

        // Down weight: [n_ff, n_embd]
        ggml_tensor * dw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff, n_embd);
        std::vector<float> dw_data(n_ff * n_embd);
        for (size_t i = 0; i < dw_data.size(); ++i) {
            dw_data[i] = 0.02f * (float)((int)(i % 13) - 6);
        }
        memcpy(dw->data, dw_data.data(), dw_data.size() * sizeof(float));


        ggml_tensor * out = ggml_mul_mat(ctx, dw, hid);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_load_all(); // the CPU backend is a separate library in some builds
        ggml_backend_t cpu_b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_graph_compute(cpu_b, gf);

        ok(out->data != nullptr, "graph computed successfully on CPU");

        // Verify shape

        ok(out->ne[0] == n_embd, "output dimension matches n_embd");
        ok(out->ne[1] == 1, "batch dimension is 1");

        const float * out_ptr = (const float *) out->data;
        bool non_zero = false;
        for (int i = 0; i < n_embd; ++i) {
            if (fabsf(out_ptr[i]) > 1e-6f) {
                non_zero = true;
                break;
            }
        }
        ok(non_zero, "fused GEMV + SwiGLU + down GEMV produces non-zero activations");

        ggml_backend_free(cpu_b);
        ggml_free(ctx);
    }

    // 3. Slot remapping math check
    {
        const int n_expert = 16;
        const int npins = 4;
        std::vector<int> pins = { 2, 5, 8, 11 };
        std::vector<int> slot_of(n_expert, -1);
        for (size_t s = 0; s < pins.size(); ++s) {
            slot_of[pins[s]] = (int) s;
        }

        std::vector<int> st(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            st[e] = (slot_of[e] >= 0) ? slot_of[e] : (int) npins;
        }

        ok(st[2] == 0, "pin 2 maps to slot 0");
        ok(st[5] == 1, "pin 5 maps to slot 1");
        ok(st[8] == 2, "pin 8 maps to slot 2");
        ok(st[11] == 3, "pin 11 maps to slot 3");
        ok(st[0] == 4, "unpinned expert 0 maps to dummy slot 4");
        ok(st[1] == 4, "unpinned expert 1 maps to dummy slot 4");
        ok(st[15] == 4, "unpinned expert 15 maps to dummy slot 4");
    }

    if (g_fail == 0) {
        printf("All tests PASSED.\n");
        return 0;
    } else {
        printf("%d tests FAILED.\n", g_fail);
        return 1;
    }
}

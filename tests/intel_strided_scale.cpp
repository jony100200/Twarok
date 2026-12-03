// Small opt-in native acceptance probe. No model load or external services.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

static bool check_scale(ggml_backend_t backend, bool strided) {
    ggml_init_params params{};
    params.mem_size = 12 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false) + 4096;
    params.no_alloc = true;
    context_ptr ctx(ggml_init(params), ggml_free);
    if (!ctx) return false;

    const int k = 13, n = 3, p = 2, q = 2;
    const int b0 = strided ? 27 : k, b1 = strided ? 5 : n;
    const int b2 = strided ? 4 : p, b3 = strided ? 3 : q;
    auto * base = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, b0, b1, b2, b3);
    const size_t offset = strided ? sizeof(float) : 0;
    auto * src = strided
        ? ggml_view_4d(ctx.get(), base, k, n, p, q, base->nb[1], base->nb[2], base->nb[3], offset)
        : base;
    if (ggml_is_contiguous(src) == strided) return false;
    auto * out = ggml_scale_bias(ctx.get(), src, 2.0f, -0.25f);
    if (!ggml_is_contiguous(out) || !ggml_backend_supports_op(backend, out)) {
        std::fprintf(stderr, "out-of-place SCALE unsupported\n");
        return false;
    }
    if (strided) {
        auto * inplace = ggml_scale_bias_inplace(ctx.get(), src, 2.0f, -0.25f);
        if (ggml_backend_supports_op(backend, inplace)) {
            std::fprintf(stderr, "unsupported strided in-place SCALE was accepted\n");
            return false;
        }
    }

    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, out);
    buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) return false;
    std::vector<float> input(static_cast<size_t>(b0) * b1 * b2 * b3);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 113) - 56) / 8.0f;
    }
    ggml_backend_tensor_set(base, input.data(), 0, input.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(backend);
    std::vector<float> result(k * n * p * q);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));

    size_t index = 0;
    for (int d = 0; d < q; ++d) {
        for (int c = 0; c < p; ++c) {
            for (int b = 0; b < n; ++b) {
                for (int a = 0; a < k; ++a) {
                    size_t source = offset / sizeof(float) + a + b0 * (b + b1 * (c + b2 * d));
                    float expected = 2.0f * input[source] - 0.25f;
                    if (result[index++] != expected) {
                        std::fprintf(stderr, "SCALE result mismatch\n");
                        return false;
                    }
                }
            }
        }
    }
    std::vector<float> unchanged(input.size());
    ggml_backend_tensor_get(base, unchanged.data(), 0, unchanged.size() * sizeof(float));
    return input == unchanged;
}

int main(int argc, char ** argv) {
    // Require explicit GPU selection; no CPU fallback and no arbitrary adapter.
    if (argc != 2 || std::strlen(argv[1]) == 0) return 2;
    int chosen = -1;
    for (int i = 0; i < ggml_backend_sycl_get_device_count(); ++i) {
        char desc[256]{};
        ggml_backend_sycl_get_device_description(i, desc, sizeof(desc));
        if (std::strstr(desc, argv[1])) {
            if (chosen >= 0) return 3;
            chosen = i;
        }
    }
    if (chosen < 0) return 4;
    backend_ptr backend(ggml_backend_sycl_init(chosen), ggml_backend_free);
    if (!backend || !ggml_backend_is_sycl(backend.get())) return 5;
    if (!check_scale(backend.get(), false)) return 6;
    if (!check_scale(backend.get(), true)) return 7;
    std::puts("PASS: contiguous and strided SCALE exact on selected SYCL GPU; source preserved; unsupported in-place layout rejected.");
    return 0;
}

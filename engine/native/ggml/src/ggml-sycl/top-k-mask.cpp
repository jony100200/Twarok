#include "top-k-mask.hpp"

#include <cmath>
#include <cstdint>

static constexpr size_t SYCL_TOP_K_MASK_BLOCK_SIZE = 256;

// One work-group per row: fill the row with -inf, synchronize global memory across the
// work-group, then copy mask cells selected by top_k (optionally filtered by score and
// expanded through blocks) plus any extra cells.
template <typename T>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    const bool vec = (n_kv * sizeof(T)) % sizeof(sycl::uint4) == 0 &&
        dst->nb[1] % sizeof(sycl::uint4) == 0 &&
        dst->nb[2] % sizeof(sycl::uint4) == 0 &&
        dst->nb[3] % sizeof(sycl::uint4) == 0 &&
        (uintptr_t) dst->data % sizeof(sycl::uint4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const T *       mask_p   = (const T *) mask->data;
    const int32_t * top_k_p  = (const int32_t *) top_k->data;
    const float *   score_p  = score  ? (const float *) score->data    : nullptr;
    const int32_t * blocks_p = blocks ? (const int32_t *) blocks->data : nullptr;
    const int32_t * extra_p  = extra  ? (const int32_t *) extra->data  : nullptr;
    T *             dst_p    = (T *) dst->data;

    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t m1      = mask->ne[1];
    const int64_t m2      = mask->ne[2];
    const int64_t m3      = mask->ne[3];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    const int64_t sm1 = (int64_t) (mask->nb[1] / sizeof(T));
    const int64_t sm2 = (int64_t) (mask->nb[2] / sizeof(T));
    const int64_t sm3 = (int64_t) (mask->nb[3] / sizeof(T));
    const int64_t sd1 = (int64_t) (dst->nb[1]  / sizeof(T));
    const int64_t sd2 = (int64_t) (dst->nb[2]  / sizeof(T));
    const int64_t sd3 = (int64_t) (dst->nb[3]  / sizeof(T));

    const int64_t sk0 = (int64_t) (top_k->nb[0] / si);
    const int64_t sk1 = (int64_t) (top_k->nb[1] / si);
    const int64_t sk2 = (int64_t) (top_k->nb[2] / si);
    const int64_t sk3 = (int64_t) (top_k->nb[3] / si);

    const int64_t ss0 = score  ? (int64_t) (score->nb[0]  / sf) : 0;
    const int64_t ss1 = score  ? (int64_t) (score->nb[1]  / sf) : 0;
    const int64_t ss2 = score  ? (int64_t) (score->nb[2]  / sf) : 0;
    const int64_t ss3 = score  ? (int64_t) (score->nb[3]  / sf) : 0;

    const int64_t sb0 = blocks ? (int64_t) (blocks->nb[0] / si) : 0;
    const int64_t sb1 = blocks ? (int64_t) (blocks->nb[1] / si) : 0;

    const int64_t se0 = extra  ? (int64_t) (extra->nb[0]  / si) : 0;
    const int64_t se1 = extra  ? (int64_t) (extra->nb[1]  / si) : 0;
    const int64_t se2 = extra  ? (int64_t) (extra->nb[2]  / si) : 0;
    const int64_t se3 = extra  ? (int64_t) (extra->nb[3]  / si) : 0;

    const int64_t nrows = ggml_nrows(dst);
    if (nrows == 0) {
        return;
    }

    const size_t wg     = SYCL_TOP_K_MASK_BLOCK_SIZE;
    const size_t global = (size_t) nrows * wg;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = (int64_t) item.get_group(0);
            const int64_t i1 = ir % ne1;
            const int64_t i2 = (ir / ne1) % ne2;
            const int64_t i3 = ir / (ne1 * ne2);
            const int64_t tid = (int64_t) item.get_local_id(0);
            const int64_t bdim = (int64_t) item.get_local_range(0);

            const T *       mask_row  = mask_p  + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
            T *             dst_row   = dst_p   + i1 * sd1 + i2 * sd2 + i3 * sd3;
            const int32_t * top_k_row = top_k_p + i1 * sk1 + i2 * sk2 + i3 * sk3;

            const T ninf = static_cast<T>(-INFINITY);
            if (vec) {
                constexpr int nv = (int) (sizeof(sycl::uint4) / sizeof(T));
                T fill_vals[nv];
#pragma unroll
                for (int j = 0; j < nv; ++j) {
                    fill_vals[j] = ninf;
                }
                sycl::uint4 fill4;
                std::memcpy(&fill4, fill_vals, sizeof(sycl::uint4));
                sycl::uint4 * dst4 = reinterpret_cast<sycl::uint4 *>(dst_row);
                for (int64_t i = tid; i < n_kv / nv; i += bdim) {
                    dst4[i] = fill4;
                }
            } else {
                for (int64_t i = tid; i < n_kv; i += bdim) {
                    dst_row[i] = ninf;
                }
            }

            // Global memory fence+barrier required before threads scatter into dst_row slots
            // that other work-items just filled with -inf.
            item.barrier(sycl::access::fence_space::global_space);

            for (int64_t i = tid; i < n_top + n_extra; i += bdim) {
                if (i >= n_top) {
                    const int32_t c = extra_p[(i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                    if (c >= 0 && c < n_kv) {
                        dst_row[c] = mask_row[c];
                    }
                    continue;
                }

                const int32_t p = top_k_row[i * sk0];
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score_p && !(score_p[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                    continue;
                }
                if (!blocks_p) {
                    if (p < n_kv) {
                        dst_row[p] = mask_row[p];
                    }
                    continue;
                }
                for (int64_t k = 0; k < n_blk; ++k) {
                    const int32_t c = blocks_p[k * sb0 + p * sb1];
                    if (c >= 0 && c < n_kv) {
                        dst_row[c] = mask_row[c];
                    }
                }
            }
        });
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type in ggml_sycl_op_top_k_mask");
    }
}

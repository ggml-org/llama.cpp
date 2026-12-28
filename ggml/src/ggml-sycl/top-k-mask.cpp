#include "top-k-mask.hpp"
#include "ggml-impl.h"

#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstdint>

static constexpr int SYCL_TOP_K_MASK_BLOCK_SIZE = 512;

// one work-group per row: fill row with -inf, then copy mask cells for live picks and extra cells
template <typename T>
static void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec,
        const sycl::nd_item<1> & item) {
    const int64_t ir         = item.get_group(0);
    const int64_t tid        = item.get_local_id(0);
    const int64_t block_size = item.get_local_range(0);

    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);

    const T       * mask_row  = mask  + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
    T             * dst_row   = dst   + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const int32_t * top_k_row = top_k + i1 * sk1 + i2 * sk2 + i3 * sk3;

    const T ninf = static_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = 16 / sizeof(T);
        using vec_t = sycl::vec<T, nv>;
        const vec_t fill_vec(ninf);
        vec_t * dst_row_vec = reinterpret_cast<vec_t *>(dst_row);
        for (int64_t i = tid; i < n_kv / nv; i += block_size) {
            dst_row_vec[i] = fill_vec;
        }
    } else {
        for (int64_t i = tid; i < n_kv; i += block_size) {
            dst_row[i] = ninf;
        }
    }

    sycl::group_barrier(item.get_group());

    // one work-item per pick or extra cell; cells kept twice get the same value
    for (int64_t i = tid; i < n_top + n_extra; i += block_size) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv   = mask->ne[0];
    const int64_t n_rows = ggml_nrows(dst);
    if (n_rows == 0) {
        return;
    }

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores require every dst row to be aligned
    const bool vec = (n_kv * sizeof(T)) % 16 == 0 &&
        dst->nb[1] % 16 == 0 && dst->nb[2] % 16 == 0 && dst->nb[3] % 16 == 0 &&
        reinterpret_cast<uintptr_t>(dst->data) % 16 == 0;

    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const T       * mask_d   = static_cast<const T *>(mask->data);
    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t m1  = mask->ne[1];
    const int64_t m2  = mask->ne[2];
    const int64_t m3  = mask->ne[3];

    const int64_t sm1 = mask->nb[1] / sizeof(T);
    const int64_t sm2 = mask->nb[2] / sizeof(T);
    const int64_t sm3 = mask->nb[3] / sizeof(T);
    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score ? score->nb[0] / sf : 0;
    const int64_t ss1 = score ? score->nb[1] / sf : 0;
    const int64_t ss2 = score ? score->nb[2] / sf : 0;
    const int64_t ss3 = score ? score->nb[3] / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra ? extra->nb[0] / si : 0;
    const int64_t se1 = extra ? extra->nb[1] / si : 0;
    const int64_t se2 = extra ? extra->nb[2] / si : 0;
    const int64_t se3 = extra ? extra->nb[3] / si : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_rows) * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            top_k_mask_kernel<T>(
                mask_d, top_k_d, score_d, blocks_d, extra_d, dst_d,
                n_kv, ne1, ne2,
                m1, m2, m3,
                n_top, n_pick, n_blk, n_extra,
                sm1, sm2, sm3,
                sd1, sd2, sd3,
                sk0, sk1, sk2, sk3,
                ss0, ss1, ss2, ss3,
                sb0, sb1,
                se0, se1, se2, se3,
                vec, item);
        });
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[1] != nullptr && op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[2] != nullptr && op->src[2]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->src[3] != nullptr && op->src[3]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    const int n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    return n_group >= 1 && n_group <= 32;
}

template <typename T>
static void top_k_rows_grouped_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res    = dst->ne[0];
    const int64_t dst_ne1  = dst->ne[1];
    const int64_t ne1      = top_k->ne[1];
    const int64_t ne2      = top_k->ne[2];
    const int64_t n_pick   = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1   = (ne1 + n_group - 1) / n_group;
    const int64_t n_groups = n_grp1 * ne2 * top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if (n_groups == 0 || n_res == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<uint32_t> rows_of_alloc(ctx.pool(), std::max<int64_t>(1, n_groups * n_pick));
    uint32_t * rows_of_all = rows_of_alloc.get();

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_groups) * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ig  = item.get_group(0);
            const int64_t g   = ig % n_grp1;
            const int64_t i2  = (ig / n_grp1) % ne2;
            const int64_t i3  = ig / (n_grp1 * ne2);
            const int64_t tid = item.get_local_id(0);
            const int64_t wg  = item.get_local_range(0);
            auto          grp = item.get_group();

            uint32_t * rows_of = rows_of_all + ig * n_pick;

            auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
                if (e >= n_res) {
                    return;
                }
                c = (c >= 0 && c < n_kv) ? c : -1;
                if constexpr (std::is_same_v<T, int32_t>) {
                    dst_d[g * sd1 + i2 * sd2 + i3 * sd3 + e] = c;
                } else {
                    for (int j = 0; j < n_group; ++j) {
                        const int64_t row = g * n_group + j;
                        if (row < dst_ne1) {
                            dst_d[row * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                static_cast<T>((c >= 0 && ((rows >> j) & 1u) != 0) ? 0.0f : -INFINITY);
                        }
                    }
                }
            };

            for (int64_t p = tid; p < n_pick; p += wg) {
                rows_of[p] = 0;
            }
            sycl::group_barrier(grp);

            for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_top; k += wg) {
                const int     j  = static_cast<int>(k / n_top);
                const int64_t i1 = g * n_group + j;
                if (i1 >= ne1) {
                    break;
                }
                const int32_t p = top_k_d[(k % n_top) * sk0 + i1 * sk1 + i2 * sk2 + i3 * sk3];
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score_d && !(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                    continue;
                }
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::global_space>(rows_of[p])
                    .fetch_or(1u << j);
            }
            sycl::group_barrier(grp);

            int64_t n_listed = 0;
            for (int64_t p0 = 0; p0 < n_pick; p0 += wg) {
                const int64_t  p    = p0 + tid;
                const uint32_t rows = p < n_pick ? rows_of[p] : 0;
                const int      flag = rows != 0 ? 1 : 0;

                const int rank  = sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                const int total = sycl::group_broadcast(grp, rank + flag, static_cast<size_t>(wg - 1));

                if (rows != 0) {
                    const int64_t e0 = (n_listed + rank) * n_blk;
                    for (int64_t i = 0; i < n_blk; ++i) {
                        emit(e0 + i, blocks_d ? blocks_d[i * sb0 + p * sb1] : static_cast<int32_t>(p), rows);
                    }
                }
                n_listed += total;
            }

            const int64_t e_extra = n_listed * n_blk;
            for (int64_t k = tid; k < static_cast<int64_t>(n_group) * n_extra; k += wg) {
                const int     j  = static_cast<int>(k / n_extra);
                const int64_t i1 = g * n_group + j;
                emit(e_extra + k,
                     i1 < ne1 ? extra_d[(k % n_extra) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1,
                     1u << j);
            }
            for (int64_t e = e_extra + static_cast<int64_t>(n_group) * n_extra + tid; e < n_res; e += wg) {
                emit(e, -1, 0);
            }
        });
}

template <typename T>
static void top_k_rows_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_sycl<T>(ctx, dst);
        return;
    }

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t nrows   = ggml_nrows(dst);
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0);
    if (nrows == 0 || n_res == 0) {
        return;
    }

    const int32_t * top_k_d  = static_cast<const int32_t *>(top_k->data);
    const float   * score_d  = score  ? static_cast<const float *>(score->data)    : nullptr;
    const int32_t * blocks_d = blocks ? static_cast<const int32_t *>(blocks->data) : nullptr;
    const int32_t * extra_d  = extra  ? static_cast<const int32_t *>(extra->data)  : nullptr;
    T             * dst_d    = static_cast<T *>(dst->data);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const int max_wg_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    const size_t block_size = static_cast<size_t>(
        max_wg_size > 0 ? std::min(SYCL_TOP_K_MASK_BLOCK_SIZE, max_wg_size) : SYCL_TOP_K_MASK_BLOCK_SIZE);

    const size_t n_blocks_y = static_cast<size_t>((n_res + static_cast<int64_t>(block_size) - 1) / static_cast<int64_t>(block_size));
    const bool   use_slm    = n_top <= 4096;
    const size_t slm_elems  = use_slm ? static_cast<size_t>(std::max<int64_t>(1, n_top)) : 1;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> picks(sycl::range<1>(slm_elems), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(nrows), n_blocks_y * block_size),
                              sycl::range<2>(1, block_size)),
            [=](sycl::nd_item<2> item) {
                const int64_t ir  = item.get_group(0);
                const int64_t by  = item.get_group(1);
                const int64_t tid = item.get_local_id(1);
                const int64_t wg  = item.get_local_range(1);
                const int64_t i1  = ir % ne1;
                const int64_t i2  = (ir / ne1) % ne2;
                const int64_t i3  = ir / (ne1 * ne2);

                T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                if (use_slm) {
                    for (int64_t j = tid; j < n_top; j += wg) {
                        picks[j] = top_k_row[j * sk0];
                    }
                    sycl::group_barrier(item.get_group());
                }

                const int64_t e = by * wg + tid;
                if (e < n_res) {
                    int32_t c = -1;
                    int64_t d = e;
                    if (e < n_top * n_blk) {
                        const int64_t k = e / n_blk;
                        const int32_t p = use_slm ? picks[k] : top_k_row[k * sk0];
                        int64_t r = 0;
                        for (int64_t j = 0; j < n_top; ++j) {
                            const int32_t pj = use_slm ? picks[j] : top_k_row[j * sk0];
                            r += (pj < p || (pj == p && j < k)) ? 1 : 0;
                        }
                        d = r * n_blk + (e % n_blk);
                        bool live = (p >= 0 && p < n_pick);
                        if (live && score_d) {
                            live = score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY;
                        }
                        if (live) {
                            c = blocks_d ? blocks_d[(e % n_blk) * sb0 + p * sb1] : p;
                        }
                    } else if (e < n_top * n_blk + n_extra) {
                        c = extra_d[(e - n_top * n_blk) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                    }
                    if (c < 0 || c >= n_kv) {
                        c = -1;
                    }

                    if constexpr (std::is_same_v<T, int32_t>) {
                        dst_row[d] = c;
                    } else {
                        dst_row[d] = static_cast<T>(c >= 0 ? 0.0f : -INFINITY);
                    }
                }
            });
    });
}

void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_sycl<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

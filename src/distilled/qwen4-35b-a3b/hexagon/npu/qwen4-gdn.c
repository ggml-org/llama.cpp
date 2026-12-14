#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen4-npu.h"

// ---------------------------------------------------------------------------
// Gated Delta Net HMX/HVX prefill recurrence
// ---------------------------------------------------------------------------

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// Asymmetric master-worker barrier in L2-cached DDR (separate cache lines, zero syncht)
typedef struct __attribute__((aligned(128))) {
    atomic_uint done_count;
    uint8_t     pad0[124];
    atomic_uint go_seq;
    uint8_t     pad1[124];
} gdn_barrier_t;

static inline void gdn_barrier_init(gdn_barrier_t * b) {
    atomic_init(&b->done_count, 0u);
    atomic_init(&b->go_seq, 0u);
}

// Worker 0 calls wait_workers(), does serial HMX/DMA sync, then calls release_workers().
// Workers 1..n-1 call worker_sync().
static inline void gdn_barrier_wait_workers(gdn_barrier_t * b, uint32_t n_workers) {
    if (n_workers <= 1u) {
        return;
    }
    const uint32_t target = n_workers - 1u;
    while (atomic_load_explicit(&b->done_count, memory_order_acquire) != target) {
        hex_pause();
    }
    atomic_store_explicit(&b->done_count, 0u, memory_order_relaxed);
}

static inline void gdn_barrier_release_workers(gdn_barrier_t * b, uint32_t * seq) {
    const uint32_t next = *seq + 1u;
    *seq = next;
    atomic_store_explicit(&b->go_seq, next, memory_order_release);
}

static inline void gdn_barrier_worker_sync(gdn_barrier_t * b, uint32_t * seq) {
    const uint32_t next = *seq + 1u;
    *seq = next;
    atomic_fetch_add_explicit(&b->done_count, 1u, memory_order_release);
    while (atomic_load_explicit(&b->go_seq, memory_order_acquire) != next) {
        hex_pause();
    }
}

static inline void gdn_barrier_all(gdn_barrier_t * b, uint32_t * seq, uint32_t i, uint32_t n_workers) {
    if (i == 0u) {
        gdn_barrier_wait_workers(b, n_workers);
        gdn_barrier_release_workers(b, seq);
    } else {
        gdn_barrier_worker_sync(b, seq);
    }
}

struct htp_gdn_head_ptrs {
    float *  s_state;
    __fp16 * s_col_tiles;
    __fp16 * s_update_tiles;

    __fp16 * q_f16[2];
    __fp16 * k_f16_in[2];
    __fp16 * v_f16[2];
    __fp16 * o_f16[2];
    float *  g_f32;
    float *  b_f32;

    __fp16 * q_row_tiles;
    __fp16 * q_prime_row_tiles;
    __fp16 * k_row_tiles;
    __fp16 * k_col_tiles;
    __fp16 * k_prime_row_tiles;
    __fp16 * k_col_tiles_64x128[2];
    __fp16 * kk_tiles;
    __fp16 * qk_tiles;
    __fp16 * v_inter_tiles;
    __fp16 * o_inter_tiles;
    __fp16 * inv_row_tiles;
    __fp16 * a_row_tiles;
    __fp16 * v_prime_col_tiles;
    __fp16 * delta_tiles;
    __fp16 * o_intra_tiles;
    __fp16 * d_row_tiles;

    __fp16 * gamma;
    __fp16 * lambda_init_f16;
    float *  lambda_init[2];
    __fp16 * decay_a;

    HVX_Vector * vtcm_m;
    HVX_Vector * vtcm_tmp;

    uint32_t   iv1;
    uint32_t   iq1;
    uint32_t   ik1;
    dma_addr_t state_dma;
};

struct gdn_pp_vtcm_layout {
    size_t off_s_state;
    size_t off_s_col_tiles;
    size_t off_s_update_tiles;

    size_t off_q_f16[2];
    size_t off_k_f16[2];
    size_t off_v_f16[2];
    size_t off_o_f16[2];
    size_t off_g_f32;
    size_t off_b_f32;
    size_t off_g_raw[2][2];
    size_t off_b_raw[2][2];

    size_t off_k_row_tiles;
    size_t off_k_prime_row_tiles;
    size_t off_k_col_tiles;
    size_t off_k_col_tiles_64x128[2];
    size_t off_q_row_tiles;
    size_t off_q_prime_row_tiles;
    size_t off_v_inter_tiles;
    size_t off_o_inter_tiles;
    size_t off_o_intra_tiles;
    size_t off_d_row_tiles;

    size_t off_kk_tiles;
    size_t off_qk_tiles;
    size_t off_inv_row_tiles;
    size_t off_a_row_tiles;

    size_t off_gamma;
    size_t off_lambda_init[2];
    size_t off_decay_a;

    size_t off_hvx_scratch;
    size_t off_scales_1;

    size_t state_f32_bytes;
    size_t state_tiles_bytes;
    size_t act_f16_bytes;
    size_t dma_scalar_bytes;
    size_t tile_64xSv_bytes;
    size_t tile_64x64_bytes;
    size_t decay_bytes;
    size_t hvx_scratch_bytes;
    size_t hmx_group_pad;
    size_t total_bytes;
    bool   separate_aliases;
};

enum gdn_hmx_op {
    GDN_HMX_OP_H1_FULL = 0,
    GDN_HMX_OP_H1      = 1,
    GDN_HMX_OP_H2      = 2,
    GDN_HMX_OP_H3      = 3,
    GDN_HMX_OP_H3_NEXT = 4,
};

struct htp_gdn_hmx_batch_task {
    const struct htp_gdn_head_ptrs * heads;
    uint32_t                         n_batch;
    uint32_t                         n_sv_tiles;
    uint32_t                         op;
    uint32_t                         buf_idx;
    uint8_t *                        hmx_scales;
};

static inline void gdn_hmx_dot_tile_deep(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    uint32_t       dot_range
) {
    asm volatile(
        HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
        HMX_STORE_AFTER_F16("%3", "%4")
        :
        : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
        : "memory"
    );
}

static inline void gdn_hmx_run_gemm(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tiles,
    uint32_t       n_row_tiles,
    uint32_t       n_col_tiles,
    uint32_t       n_dot_tiles
) {
    const size_t   dot_stride = (size_t) n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range  = n_dot_tiles * HMX_FP16_TILE_SIZE - 1u;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * r_tiles = row_tiles + r * dot_stride;
        const __fp16 * c_tiles = col_tiles;
        __fp16 *       o_tile  = out_tiles + r * n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range);
            c_tiles += dot_stride;
            o_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

static void htp_gdn_hmx_batch_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_hmx_batch_task * task = (const struct htp_gdn_hmx_batch_task *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) task->hmx_scales));

    const struct htp_gdn_head_ptrs * heads      = task->heads;
    const uint32_t                   n_batch    = task->n_batch;
    const uint32_t                   n_sv_tiles = task->n_sv_tiles;
    const uint32_t                   buf_idx    = task->buf_idx;

    const size_t   dot_stride_sv = (size_t) n_sv_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range_sv  = n_sv_tiles * HMX_FP16_TILE_SIZE - 1u;

    switch (task->op) {
        case GDN_HMX_OP_H1_FULL:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].k_row_tiles,       heads[h].k_col_tiles, heads[h].kk_tiles,      2u, 2u,         n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, n_sv_tiles, n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].q_row_tiles,       heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u,         n_sv_tiles);
                // Split O_inter col 0 into H1 to balance H1 (448 td) vs H2 (464 td)
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles,                 heads[h].s_col_tiles, heads[h].o_inter_tiles,                                   dot_range_sv);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles + dot_stride_sv, heads[h].s_col_tiles, heads[h].o_inter_tiles + n_sv_tiles * HMX_FP16_TILE_N_ELMS, dot_range_sv);
            }
            break;
        case GDN_HMX_OP_H1:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, n_sv_tiles, n_sv_tiles);
                gdn_hmx_run_gemm(heads[h].q_row_tiles,       heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u,         n_sv_tiles);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles,                 heads[h].s_col_tiles, heads[h].o_inter_tiles,                                   dot_range_sv);
                gdn_hmx_dot_tile_deep(heads[h].q_prime_row_tiles + dot_stride_sv, heads[h].s_col_tiles, heads[h].o_inter_tiles + n_sv_tiles * HMX_FP16_TILE_N_ELMS, dot_range_sv);
            }
            break;
        case GDN_HMX_OP_H2:
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_fa_qk_dot_tile(
                    (const __fp16 *) heads[h].vtcm_m,
                    heads[h].inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    1u
                );
                hmx_fa_qk_dot_tile(
                    (const __fp16 *) heads[h].vtcm_m + HMX_FP16_TILE_N_ELMS,
                    (const __fp16 *) heads[h].vtcm_tmp,
                    heads[h].inv_row_tiles + 2 * HMX_FP16_TILE_N_ELMS,
                    1u
                );

                // Write delta_tiles in col-major tile order [c][r] so O_INTRA reads it without a copy
                const size_t   dot_stride = 2u * HMX_FP16_TILE_N_ELMS;
                const uint32_t dot_range  = 2u * HMX_FP16_TILE_SIZE - 1u;
                for (uint32_t r = 0; r < 2u; ++r) {
                    const __fp16 * r_tiles = heads[h].inv_row_tiles + r * dot_stride;
                    const __fp16 * c_tiles = heads[h].v_prime_col_tiles;
                    for (uint32_t c = 0; c < n_sv_tiles; ++c) {
                        __fp16 * o_tile = heads[h].delta_tiles + (c * 2u + r) * HMX_FP16_TILE_N_ELMS;
                        gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range);
                        c_tiles += dot_stride;
                    }
                }

                gdn_hmx_run_gemm(heads[h].a_row_tiles, heads[h].delta_tiles, heads[h].o_intra_tiles, 2u, n_sv_tiles, 2u);
                for (uint32_t r = 0; r < 2u; ++r) {
                    const __fp16 * r_tiles = heads[h].q_prime_row_tiles + r * dot_stride_sv;
                    const __fp16 * c_tiles = heads[h].s_col_tiles + dot_stride_sv;
                    __fp16 *       o_tile  = heads[h].o_inter_tiles + (r * n_sv_tiles + 1u) * HMX_FP16_TILE_N_ELMS;
                    for (uint32_t c = 1u; c < n_sv_tiles; ++c) {
                        gdn_hmx_dot_tile_deep(r_tiles, c_tiles, o_tile, dot_range_sv);
                        c_tiles += dot_stride_sv;
                        o_tile  += HMX_FP16_TILE_N_ELMS;
                    }
                }
            }
            break;
        case GDN_HMX_OP_H3:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].d_row_tiles, heads[h].k_col_tiles_64x128[buf_idx], heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2u);
            }
            break;
        case GDN_HMX_OP_H3_NEXT:
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_hmx_run_gemm(heads[h].d_row_tiles, heads[h].k_col_tiles_64x128[buf_idx], heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2u);
                gdn_hmx_run_gemm(heads[h].k_row_tiles, heads[h].k_col_tiles,                 heads[h].kk_tiles,       2u,         2u,         n_sv_tiles);
            }
            break;
        default:
            break;
    }
}

static inline void htp_gdn_push_hmx_batch(
    hmx_queue_t                      q,
    struct htp_gdn_hmx_batch_task *  task,
    const struct htp_gdn_head_ptrs * heads,
    uint32_t                         n_batch,
    uint32_t                         n_sv_tiles,
    uint32_t                         op,
    uint32_t                         buf_idx,
    uint8_t *                        scales
) {
    task->heads      = heads;
    task->n_batch    = n_batch;
    task->n_sv_tiles = n_sv_tiles;
    task->op         = op;
    task->buf_idx    = buf_idx;
    task->hmx_scales = scales;

    hmx_queue_push(q, hmx_queue_make_desc(htp_gdn_hmx_batch_worker, task));
}

static inline void gdn_transpose_stage1_8rows(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1,
    uint32_t              g,
    HVX_Vector            r0,
    HVX_Vector            r1,
    HVX_Vector            r2,
    HVX_Vector            r3,
    HVX_Vector            r4,
    HVX_Vector            r5,
    HVX_Vector            r6,
    HVX_Vector            r7
) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
    HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
    HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
    r0 = Q6_V_lo_W(p01); r1 = Q6_V_hi_W(p01);
    r2 = Q6_V_lo_W(p23); r3 = Q6_V_hi_W(p23);
    r4 = Q6_V_lo_W(p45); r5 = Q6_V_hi_W(p45);
    r6 = Q6_V_lo_W(p67); r7 = Q6_V_hi_W(p67);

    HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
    HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
    HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
    HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
    r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
    r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
    r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
    r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

    HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
    HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
    HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
    HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);

    dst_tile0[ 0 + g] = Q6_V_lo_W(p04); dst_tile0[ 4 + g] = Q6_V_hi_W(p04);
    dst_tile1[ 0 + g] = Q6_V_lo_W(p15); dst_tile1[ 4 + g] = Q6_V_hi_W(p15);
    dst_tile0[ 8 + g] = Q6_V_lo_W(p26); dst_tile0[12 + g] = Q6_V_hi_W(p26);
    dst_tile1[ 8 + g] = Q6_V_lo_W(p37); dst_tile1[12 + g] = Q6_V_hi_W(p37);
}

static inline void gdn_transpose_stage2_pair(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1
) {
    for (uint32_t t = 0; t < 2; ++t) {
        HVX_Vector * dst = t ? dst_tile1 : dst_tile0;
        for (uint32_t p0 = 0; p0 < 16; p0 += 4) {
            HVX_Vector a = dst[p0 + 0];
            HVX_Vector b = dst[p0 + 1];
            HVX_Vector c = dst[p0 + 2];
            HVX_Vector d = dst[p0 + 3];

            HVX_VectorPair pab  = Q6_W_vshuff_VVR(b, a, -32);
            HVX_VectorPair pcd  = Q6_W_vshuff_VVR(d, c, -32);
            HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
            HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);

            dst[p0 + 0] = Q6_V_lo_W(out0);
            dst[p0 + 1] = Q6_V_hi_W(out0);
            dst[p0 + 2] = Q6_V_lo_W(out1);
            dst[p0 + 3] = Q6_V_hi_W(out1);
        }
    }
}

static inline void gdn_transpose_k_pair_tiles_vshuff(
    HVX_Vector * restrict    dst_tile0,
    HVX_Vector * restrict    dst_tile1,
    const uint8_t * restrict src_base,
    size_t                   row_byte_stride
) {
    for (uint32_t g = 0; g < 4; ++g) {
        const uint8_t * p = src_base + (size_t) (8 * g) * row_byte_stride;
        HVX_Vector r0 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r1 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r2 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r3 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r4 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r5 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r6 = hvx_vmem(p); p += row_byte_stride;
        HVX_Vector r7 = hvx_vmem(p);

        gdn_transpose_stage1_8rows(dst_tile0, dst_tile1, g, r0, r1, r2, r3, r4, r5, r6, r7);
    }

    gdn_transpose_stage2_pair(dst_tile0, dst_tile1);
}

static inline void gdn_interleave_rows_to_tiles_vshuff(
    __fp16 * restrict       vtcm_dst,
    const __fp16 * restrict vtcm_src,
    uint32_t                n_rows,
    uint32_t                n_cols
) {
    const uint32_t n_k_tiles       = n_cols >> 5;
    const uint32_t n_c_iters       = n_k_tiles >> 1;
    const size_t   row_byte_stride = (size_t) n_cols * sizeof(__fp16);
    const size_t   tile_pair_vecs  = 2u * (HMX_FP16_TILE_SIZE / sizeof(HVX_Vector));

    for (uint32_t r_base = 0; r_base < n_rows; r_base += HMX_FP16_TILE_N_ROWS) {
        const uint32_t  ct        = r_base >> 5;
        HVX_Vector *    tile_base = (HVX_Vector *) (vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS);
        const uint8_t * row_src   = (const uint8_t *) (vtcm_src + (size_t) r_base * n_cols);

        for (uint32_t i = 0; i < n_c_iters; ++i) {
            gdn_transpose_k_pair_tiles_vshuff(tile_base, tile_base + 16, row_src + (size_t) i * 128u, row_byte_stride);
            tile_base += tile_pair_vecs;
        }
    }
}

static inline void gdn_f16_to_hmx_row_tiles_impl(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_col_tiles,
    const __fp16 * restrict src,
    const __fp16 * restrict scale_per_row_f16,
    uint32_t n_rows,
    uint32_t n_cols,
    const bool write_col
) {
    const uint32_t n_col_tiles = n_cols >> 5;
    const uint32_t n_row_tiles = n_rows >> 5;

    uint32_t scale_pairs[32] __attribute__((aligned(128)));
    uint32_t * sp_l1 = scale_pairs;
    asm("" : "+r"(sp_l1));
    hvx_vmem(sp_l1) = hvx_vmem(scale_per_row_f16);

    for (uint32_t c = 0; c < n_col_tiles; c += 2) {
        for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
            HVX_Vector * restrict     tile0   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1   = (HVX_Vector *) (dst_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile0_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     tile1_s = (HVX_Vector *) (dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict     col0    = write_col ? (HVX_Vector *) (dst_col_tiles + ((c + 0) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            HVX_Vector * restrict     col1    = write_col ? (HVX_Vector *) (dst_col_tiles + ((c + 1) * n_row_tiles + r0) * HMX_FP16_TILE_N_ELMS) : NULL;
            const __fp16 * restrict   p0      = src + (r0 * 32u) * n_cols + c * 32u;
            const uint32_t * restrict sp      = sp_l1 + r0 * 16u;

            #pragma nounroll
            for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                const HVX_Vector v_scale_pair = Q6_V_vsplat_R(sp[r1]);
                const HVX_Vector v_in0        = hvx_vmem(p0);
                const HVX_Vector v_in1        = hvx_vmem(p0 + n_cols);
                p0 += 2u * n_cols;

                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_in1, v_in0, -2);
                const HVX_Vector     lo = Q6_V_lo_W(vp);
                const HVX_Vector     hi = Q6_V_hi_W(vp);
                tile0[r1]   = lo;
                tile1[r1]   = hi;
                if (write_col) {
                    col0[r1] = lo;
                    col1[r1] = hi;
                }
                tile0_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(lo, v_scale_pair));
                tile1_s[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hi, v_scale_pair));
            }
        }
    }
}

// Solve (I + L) * A = I for 32x32 unit lower-triangular L in L1-cached DDR.
// Uses caller-supplied a_l1[16] in L1D so inner-loop reads avoid VTCM contention with HMX.
static inline void gdn_invert_lower_32x32_impl(
    HVX_Vector * restrict     dst_tile,
    HVX_Vector * restrict     neg_tile,
    const uint16_t * restrict l_l2,
    HVX_Vector * restrict     a_l1,
    const bool                write_neg
) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_sign    = Q6_Vh_vsplat_R(0x8000);

    {
        const HVX_Vector     a0     = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);
        const HVX_Vector     neg_l1 = Q6_Vh_vsplat_R(l_l2[32u] ^ 0x8000u);
        const HVX_VectorPred q1_0   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(4), Q6_Q_vsetq2_R(2));
        const HVX_VectorPred q1_1   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8), Q6_Q_vsetq2_R(6));
        HVX_Vector           t0_out = Q6_V_vmux_QVV(q1_0, neg_l1, a0);
        t0_out                      = Q6_V_vmux_QVV(q1_1, v_one_f16, t0_out);
        a_l1[0]                     = t0_out;
        dst_tile[0]                 = t0_out;
        if (write_neg) {
            neg_tile[0] = Q6_V_vxor_VV(t0_out, v_sign);
        }
    }

    for (uint32_t r = 1u; r < 16u; ++r) {
        const uint32_t t0 = 2u * r;
        const uint32_t t1 = t0 + 1u;
        const uint32_t * restrict l0_u32 = (const uint32_t *) (l_l2 + t0 * 32u);
        const uint32_t * restrict l1_u32 = (const uint32_t *) (l_l2 + t1 * 32u);

        HVX_Vector inv0_lo = v_zero;
        HVX_Vector inv0_hi = v_zero;
        HVX_Vector inv1_lo = v_zero;
        HVX_Vector inv1_hi = v_zero;

        #pragma nounroll
        for (uint32_t k2 = 0u; k2 < r; ++k2) {
            const HVX_Vector     ak = a_l1[k2];
            const HVX_Vector     w0 = Q6_V_vsplat_R(l0_u32[k2]);
            const HVX_Vector     w1 = Q6_V_vsplat_R(l1_u32[k2]);
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0, ak);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w1, ak);
            inv0_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_lo, Q6_V_lo_W(p0));
            inv0_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_hi, Q6_V_hi_W(p0));
            inv1_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_lo, Q6_V_lo_W(p1));
            inv1_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_hi, Q6_V_hi_W(p1));
        }

        const HVX_Vector     v_inv0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv0_lo, inv0_hi);
        const HVX_Vector     v_row0    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_zero, v_inv0_qf));
        const HVX_VectorPred q_diag0   = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 2u), Q6_Q_vsetq2_R(8u * r));
        const HVX_Vector     a_even    = Q6_V_vmux_QVV(q_diag0, v_one_f16, v_row0);

        const HVX_Vector     lk_diag   = Q6_Vh_vsplat_R(l_l2[t1 * 32u + t0]);
        HVX_Vector           v_inv1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv1_lo, inv1_hi);
        v_inv1_qf = Q6_Vqf32_vsub_Vqf32Vqf32(v_inv1_qf, Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(lk_diag, a_even)));
        const HVX_Vector     v_row1    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_inv1_qf, v_zero));
        const HVX_VectorPred q_diag1   = (r == 15u) ? Q6_Q_not_Q(Q6_Q_vsetq2_R(126)) : Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 8u), Q6_Q_vsetq2_R(8u * r + 6u));
        const HVX_Vector     t_out     = Q6_V_vmux_QVV(q_diag1, v_one_f16, Q6_V_vor_VV(a_even, v_row1));

        a_l1[r]     = t_out;
        dst_tile[r] = t_out;
        if (write_neg) {
            neg_tile[r] = Q6_V_vxor_VV(t_out, v_sign);
        }
    }
}

static __attribute__((noinline)) void gdn_invert_lower_32x32_pos(
    HVX_Vector * restrict     dst_tile,
    const uint16_t * restrict l_l2,
    HVX_Vector * restrict     a_l1
) {
    gdn_invert_lower_32x32_impl(dst_tile, NULL, l_l2, a_l1, false);
}

static __attribute__((noinline)) void gdn_invert_lower_32x32_both(
    HVX_Vector * restrict     dst_tile,
    HVX_Vector * restrict     neg_tile,
    const uint16_t * restrict l_l2,
    HVX_Vector * restrict     a_l1
) {
    gdn_invert_lower_32x32_impl(dst_tile, neg_tile, l_l2, a_l1, true);
}

// l_l2_buf holds [0..1023] l00/l11 (reused), [1024..1087] beta_u16, [1088..2111] a_l1 in L1-cached DDR
static __attribute__((noinline)) void gdn_build_inv_l_blocks(
    __fp16 * restrict inv_row_tiles,
    const __fp16 * restrict kk_tiles,
    const __fp16 * restrict decay_a,
    const float * restrict beta,
    __fp16 * restrict l10_tile,
    __fp16 * restrict neg_a11_tile,
    uint16_t * restrict l_l2_buf
) {
    HVX_Vector * restrict p_l_blk    = (HVX_Vector *) (l_l2_buf + 0);
    uint16_t * restrict   beta_u16   = l_l2_buf + 1024;
    HVX_Vector * restrict a_l1       = (HVX_Vector *) (l_l2_buf + 1088);
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *) l10_tile;

    const HVX_Vector * kk00 = (const HVX_Vector *) (kk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk01 = (const HVX_Vector *) (kk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk10 = (const HVX_Vector *) (kk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * kk11 = (const HVX_Vector *) (kk_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    HVX_Vector * restrict tile00    = (HVX_Vector *) (inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile01    = (HVX_Vector *) (inv_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile11    = (HVX_Vector *) (inv_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict p_neg_a11 = (HVX_Vector *) neg_a11_tile;

    hvx_vmem(beta_u16) = hvx_vec_f32_to_f16(hvx_vmem(beta + 0), hvx_vmem(beta + 32));

    for (uint32_t r = 0; r < 16; ++r) {
        tile01[r] = Q6_V_vzero();
    }

    const HVX_VectorPred q_mask64 = Q6_Q_vsetq2_R(64);
    const uint32_t * restrict beta_u32 = (const uint32_t *) beta_u16;

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 2 * r;
        uint32_t t1 = t0 + 1;

        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk01[r], kk00[r], -2);
        HVX_Vector v_d0 = hvx_vmem(decay_a + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_a + t1 * 64);
        const uint32_t bw = beta_u32[r];
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(bw & 0xFFFFu);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(bw >> 16);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(kk_p), v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(kk_p), v_d1), v_b1);

        p_l_blk[r] = Q6_V_vmux_QVV(q_mask64, r0, Q6_V_vror_VR(r1, 64));
    }

    gdn_invert_lower_32x32_pos(tile00, l_l2_buf + 0, a_l1);

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 32 + 2 * r;
        uint32_t t1 = t0 + 1;

        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk11[r], kk10[r], -2);
        HVX_Vector v_d0 = hvx_vmem(decay_a + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_a + t1 * 64);
        const uint32_t bw = beta_u32[16 + r];
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(bw & 0xFFFFu);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(bw >> 16);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(kk_p), v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(kk_p), v_d1), v_b1);

        HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1, r0, -2);
        p_l10_tile[r] = Q6_V_lo_W(vp_l10);
        p_l_blk[r] = Q6_V_vmux_QVV(q_mask64, Q6_V_vror_VR(r0, 64), r1);
    }

    gdn_invert_lower_32x32_both(tile11, p_neg_a11, l_l2_buf + 0, a_l1);
}

static inline void gdn_dma_push_chunk_inputs(
    dma_queue * dma_q,
    __fp16 * vtcm_q,
    __fp16 * vtcm_k,
    __fp16 * vtcm_v,
    uint64_t q_addr,
    uint64_t k_addr,
    uint64_t v_addr,
    uint32_t iq1,
    uint32_t ik1,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_tokens
) {
    const uint32_t head_bytes  = Q35_GDN_D_HEAD * (uint32_t) sizeof(__fp16);
    const uint64_t head_stride = (uint64_t) n_tokens * head_bytes;
    const uint32_t burst_bytes = chunk_size * head_bytes;
    const uint64_t t_off       = (uint64_t) t_chunk * head_bytes;

    const dma_addr_t q_dma = q_addr + (uint64_t) iq1 * head_stride + t_off;
    const dma_addr_t k_dma = k_addr + (uint64_t) ik1 * head_stride + t_off;
    const dma_addr_t v_dma = v_addr + (uint64_t) iv1 * head_stride + t_off;

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), burst_bytes, burst_bytes, burst_bytes, 1u);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), burst_bytes, burst_bytes, burst_bytes, 1u);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), burst_bytes, burst_bytes, burst_bytes, 1u);
}

static inline void gdn_dma_push_chunk_gb(
    dma_queue * dma_q,
    float * vtcm_g_raw,
    float * vtcm_b_raw,
    uint64_t gate_addr,
    uint64_t beta_addr,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_batch
) {
    const uint32_t gb_tok_nb  = Q35_GDN_N_HEAD_V * (uint32_t) sizeof(float);
    const dma_addr_t g_dma    = gate_addr + (uint64_t) t_chunk * gb_tok_nb + (uint64_t) iv1 * sizeof(float);
    const dma_addr_t beta_dma = beta_addr + (uint64_t) t_chunk * gb_tok_nb + (uint64_t) iv1 * sizeof(float);
    const uint32_t row_bytes  = n_batch * (uint32_t) sizeof(float);
    const uint32_t dst_stride = (n_batch > 1u) ? row_bytes + (uint32_t) sizeof(float) : row_bytes;

    dma_queue_push(dma_q, dma_make_data(vtcm_g_raw, g_dma),    dst_stride, gb_tok_nb, row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_b_raw, beta_dma), dst_stride, gb_tok_nb, row_bytes, chunk_size);
}

static __attribute__((noinline)) void gdn_unpack_s_f16_and_pack_col_tiles(
    float * restrict       vtcm_s_state,
    __fp16 * restrict      vtcm_s_col_tiles,
    const __fp16 * restrict vtcm_s_f16,
    uint32_t               S_v
) {
    const uint32_t     n_vecs = (S_v * S_v) >> 6;
    const HVX_Vector * src    = (const HVX_Vector *) vtcm_s_f16;
    HVX_Vector *       dst    = (HVX_Vector *) vtcm_s_state;
    for (uint32_t i = 0u; i < n_vecs; ++i) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(src[i]);
        dst[2u * i + 0u]       = Q6_V_lo_W(p);
        dst[2u * i + 1u]       = Q6_V_hi_W(p);
    }
    gdn_interleave_rows_to_tiles_vshuff(vtcm_s_col_tiles, vtcm_s_f16, S_v, S_v);
}

static inline void gdn_pp_vtcm_layout_build(
    struct gdn_pp_vtcm_layout * L,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t n_group_heads,
    uint32_t n_groups,
    bool     pad_hmx_banks,
    bool     separate_aliases
) {
    memset(L, 0, sizeof(*L));
    L->separate_aliases = separate_aliases;

    const size_t total_h        = (size_t) n_group_heads * n_groups;
    const size_t n_sv_tiles     = S_v >> 5;
    // Odd vector strides for HVX buffers and odd tile strides for HMX buffers eliminate VTCM bank aliasing
    const size_t hmx_pad        = pad_hmx_banks ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t hmx_group_pad  = (pad_hmx_banks && n_groups >= 2u) ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t state_f32_sz   = hex_round_up(S_v * S_v * sizeof(float), 128) + 128u;
    const size_t state_tiles_sz = n_sv_tiles * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t act_f16_sz     = hex_round_up(chunk_size * S_v * sizeof(__fp16), 128) + 128u;
    const size_t dma_scalar_sz  = hex_round_up(chunk_size * sizeof(float), 128) + 128u;
    const size_t tile_64xSv_sz  = 2u * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t tile_64x64_sz  = 4u * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t decay_sz       = 64u * 64u * sizeof(__fp16) + 128u;
    const size_t hvx_scratch_sz = 64u * 128u + hmx_pad;
    const size_t raw_gb_sz      = hex_round_up((size_t) (n_group_heads + 1u) * chunk_size * sizeof(float), 128);

    L->state_f32_bytes   = state_f32_sz;
    L->state_tiles_bytes = state_tiles_sz;
    L->act_f16_bytes     = act_f16_sz;
    L->dma_scalar_bytes  = dma_scalar_sz;
    L->tile_64xSv_bytes  = tile_64xSv_sz;
    L->tile_64x64_bytes  = tile_64x64_sz;
    L->decay_bytes       = decay_sz;
    L->hvx_scratch_bytes = hvx_scratch_sz;
    L->hmx_group_pad     = hmx_group_pad;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_s_state,        total_h * state_f32_sz);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_col_tiles,    total_h * state_tiles_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_update_tiles, total_h * state_tiles_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_q_f16[0], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_q_f16[1], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_f16[0], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_f16[1], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_f16[0], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_f16[1], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_f16[0], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_f16[1], total_h * act_f16_sz);
    VTCM_LAYOUT_ALLOC(off, off_g_f32,    total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_f32,    total_h * dma_scalar_sz);

    for (uint32_t g = 0u; g < 2u; ++g) {
        const bool alloc_g = (g < n_groups);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][1], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][1], raw_gb_sz, alloc_g);
    }

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_k_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[0], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[1], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_v_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_o_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_o_intra_tiles, total_h * tile_64xSv_sz + hmx_group_pad, separate_aliases);
    VTCM_LAYOUT_ALLOC(off, off_d_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_kk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_qk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_inv_row_tiles, total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_a_row_tiles, total_h * tile_64x64_sz + hmx_group_pad, separate_aliases);

    VTCM_LAYOUT_ALLOC(off, off_gamma,          total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[0], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[1], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_decay_a,        total_h * decay_sz);

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_hvx_scratch, total_h * hvx_scratch_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_scales_1, HMX_FP16_TILE_SIZE);

    L->total_bytes = off;
}

static inline bool gdn_pp_solve_layout(
    struct gdn_pp_vtcm_layout * layout_out,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t total_heads,
    size_t   vtcm_budget,
    uint32_t n_hvx,
    uint32_t * group_size_out,
    uint32_t * n_groups_out
) {
    static const uint32_t candidates[] = { 8u, 6u, 4u, 2u, 1u };

    // Prefer 2-group ping-pong when at least 2 heads exist, with HMX bank padding when it fits
    for (uint32_t ng = (total_heads >= 2u) ? 2u : 1u; ng >= 1u; --ng) {
        uint32_t max_g = 8u;
        if (max_g > n_hvx) {
            max_g = n_hvx;
        }
        if (max_g > total_heads / ng) {
            max_g = total_heads / ng;
        }
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
            const uint32_t gs = candidates[i];
            if (gs > max_g) {
                continue;
            }
            const bool sep = (n_hvx >= 2u * gs);
            for (int pad = 1; pad >= 0; --pad) {
                struct gdn_pp_vtcm_layout L;
                gdn_pp_vtcm_layout_build(&L, S_v, chunk_size, gs, ng, pad != 0, sep);
                if (L.total_bytes <= vtcm_budget) {
                    *layout_out     = L;
                    *group_size_out = gs;
                    *n_groups_out   = ng;
                    return true;
                }
            }
        }
    }
    return false;
}

static inline void gdn_init_head_ptrs(
    struct htp_gdn_head_ptrs * head,
    const struct gdn_pp_vtcm_layout * L,
    uint8_t * vtcm_base,
    uint32_t slot,
    uint32_t group_idx,
    uint32_t iv1,
    uint64_t ssm_state_addr
) {
    const size_t g_pad = (size_t) group_idx * L->hmx_group_pad;

    head->s_state        = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_s_state + slot * L->state_f32_bytes);
    head->s_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_col_tiles + slot * L->state_tiles_bytes + g_pad);
    head->s_update_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_update_tiles + slot * L->state_tiles_bytes + g_pad);

    head->q_f16[0]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_f16[0] + slot * L->act_f16_bytes);
    head->q_f16[1]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_f16[1] + slot * L->act_f16_bytes);
    head->k_f16_in[0] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_f16[0] + slot * L->act_f16_bytes);
    head->k_f16_in[1] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_f16[1] + slot * L->act_f16_bytes);
    head->v_f16[0]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_f16[0] + slot * L->act_f16_bytes);
    head->v_f16[1]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_f16[1] + slot * L->act_f16_bytes);
    head->o_f16[0]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_f16[0] + slot * L->act_f16_bytes);
    head->o_f16[1]    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_f16[1] + slot * L->act_f16_bytes);
    head->g_f32       = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_g_f32 + slot * L->dma_scalar_bytes);
    head->b_f32       = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_b_f32 + slot * L->dma_scalar_bytes);

    head->k_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_prime_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles_64x128[0] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[0] + slot * L->tile_64xSv_bytes + g_pad);
    head->k_col_tiles_64x128[1] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[1] + slot * L->tile_64xSv_bytes + g_pad);
    head->q_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->q_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_prime_row_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->v_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_inter_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->o_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_inter_tiles + slot * L->tile_64xSv_bytes + g_pad);
    head->d_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_row_tiles + slot * L->tile_64xSv_bytes + g_pad);

    // Non-overlapping lifetime aliases (separate buffers when dual_hvx runs overlapping phases)
    head->v_prime_col_tiles = head->q_row_tiles;
    head->delta_tiles       = head->v_inter_tiles;
    head->o_intra_tiles     = L->separate_aliases
        ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_intra_tiles + slot * L->tile_64xSv_bytes + g_pad)
        : head->k_prime_row_tiles;

    head->kk_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_kk_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->qk_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_qk_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->inv_row_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_inv_row_tiles + slot * L->tile_64x64_bytes + g_pad);
    head->a_row_tiles   = L->separate_aliases
        ? VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_a_row_tiles + slot * L->tile_64x64_bytes + g_pad)
        : head->kk_tiles;

    head->gamma           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + slot * L->dma_scalar_bytes);
    head->lambda_init_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + slot * L->dma_scalar_bytes + 128);
    head->lambda_init[0]  = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_lambda_init[0] + slot * L->dma_scalar_bytes);
    head->lambda_init[1]  = VTCM_LAYOUT_PTR(float,  vtcm_base, L->off_lambda_init[1] + slot * L->dma_scalar_bytes);
    head->decay_a         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_a + slot * L->decay_bytes);

    head->vtcm_m   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_hvx_scratch + slot * L->hvx_scratch_bytes + g_pad);
    head->vtcm_tmp = head->vtcm_m + 32;

    head->iv1       = iv1;
    head->iq1       = iv1 & (Q35_GDN_N_HEAD_K - 1u);
    head->ik1       = head->iq1;
    head->state_dma = ssm_state_addr + (uint64_t) iv1 * Q35_GDN_D_HEAD * Q35_GDN_D_HEAD * sizeof(__fp16);
}

static inline HVX_Vector hvx_clamp_neg20_0(HVX_Vector v, HVX_Vector v_zero, HVX_Vector v_neg20) {
    return Q6_Vsf_vmax_VsfVsf(v_neg20, Q6_Vsf_vmin_VsfVsf(v_zero, v));
}

static inline HVX_Vector hvx_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();

    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    v = hvx_vec_add_f32_f32(v, carry_in);

    return v;
}

static inline HVX_Vector hvx_splat_last_f32(HVX_Vector v) {
    return hvx_vec_repl4(Q6_V_vror_VR(v, 124));
}

static __attribute__((noinline)) void gdn_hvx_phase1a(
    struct htp_gdn_head_ptrs * head,
    const float *              vtcm_g_raw,
    const float *              vtcm_b_raw,
    uint32_t                   buf_idx,
    uint32_t                   chunk_idx,
    uint32_t                   n_batch,
    uint32_t                   n_tokens,
    uint32_t                   S_v,
    uint32_t                   head_idx
) {
    __builtin_assume(S_v == Q35_GDN_D_HEAD);
    if (n_batch == 1u) {
        hvx_vmem(head->g_f32 + 0)  = hvx_vmem(vtcm_g_raw + 0);
        hvx_vmem(head->g_f32 + 32) = hvx_vmem(vtcm_g_raw + 32);
        hvx_vmem(head->b_f32 + 0)  = hvx_vmem(vtcm_b_raw + 0);
        hvx_vmem(head->b_f32 + 32) = hvx_vmem(vtcm_b_raw + 32);
    } else {
        const uint32_t vtcm_stride = (n_batch + 1u) * sizeof(float);
        const HVX_Vector vv = hvx_vec_gather_offsets_w(vtcm_stride);
        const size_t rt_g = (size_t) ((const uint8_t *) vtcm_g_raw + head_idx * sizeof(float));
        const size_t rt_b = (size_t) ((const uint8_t *) vtcm_b_raw + head_idx * sizeof(float));
        const size_t mu   = 64 * vtcm_stride;

        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32 + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32 + 32), rt_g + 32 * vtcm_stride, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32 + 0),  rt_b, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32 + 32), rt_b + 32 * vtcm_stride, mu, vv);
        hvx_gather_sync(head->b_f32 + 32);
    }

    const uint32_t t_chunk      = chunk_idx * 64u;
    const uint32_t valid_tokens = hex_smin(64u, n_tokens - t_chunk);
    if (valid_tokens < 64u) {
        const HVX_Vector vzero = Q6_V_vzero();
        if (valid_tokens <= 32u) {
            HVX_VectorPred q0 = Q6_Q_vsetq2_R(valid_tokens * sizeof(float));
            hvx_vmem(head->g_f32 + 0)  = (valid_tokens == 0u) ? vzero : Q6_V_vand_QV(q0, hvx_vmem(head->g_f32 + 0));
            hvx_vmem(head->g_f32 + 32) = vzero;
            hvx_vmem(head->b_f32 + 0)  = (valid_tokens == 0u) ? vzero : Q6_V_vand_QV(q0, hvx_vmem(head->b_f32 + 0));
            hvx_vmem(head->b_f32 + 32) = vzero;
        } else {
            HVX_VectorPred q1 = Q6_Q_vsetq2_R((valid_tokens - 32u) * sizeof(float));
            hvx_vmem(head->g_f32 + 32) = Q6_V_vand_QV(q1, hvx_vmem(head->g_f32 + 32));
            hvx_vmem(head->b_f32 + 32) = Q6_V_vand_QV(q1, hvx_vmem(head->b_f32 + 32));
        }
        for (uint32_t t = valid_tokens; t < 64u; ++t) {
            for (uint32_t j = 0; j < S_v; j += 64u) {
                hvx_vmem(head->q_f16[buf_idx]    + t * S_v + j) = vzero;
                hvx_vmem(head->k_f16_in[buf_idx] + t * S_v + j) = vzero;
                hvx_vmem(head->v_f16[buf_idx]    + t * S_v + j) = vzero;
            }
        }
    }

    const HVX_Vector v_g0 = hvx_vmem(head->g_f32 + 0);
    const HVX_Vector v_g1 = hvx_vmem(head->g_f32 + 32);

    HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    HVX_Vector v_carry  = hvx_splat_last_f32(v_gamma0);
    HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, v_carry);

    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg20 = hvx_vec_splat_f32(-20.0f);

    hvx_vmem(head->gamma) = hvx_vec_f32_to_f16(v_gamma0, v_gamma1);

    HVX_Vector v_l0 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    HVX_Vector v_l1 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));

    hvx_vmem(head->lambda_init[buf_idx] + 0)  = v_l0;
    hvx_vmem(head->lambda_init[buf_idx] + 32) = v_l1;
    hvx_vmem(head->lambda_init_f16)           = hvx_vec_f32_to_f16(v_l0, v_l1);

    gdn_f16_to_hmx_row_tiles_impl(head->k_row_tiles, head->k_prime_row_tiles, head->k_col_tiles_64x128[buf_idx],
                                  head->k_f16_in[buf_idx], head->lambda_init_f16, 64u, S_v, true);
    gdn_interleave_rows_to_tiles_vshuff(head->k_col_tiles, head->k_f16_in[buf_idx], 64u, S_v);
}

static __attribute__((noinline)) void gdn_hvx_phase1b(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   buf_idx,
    uint32_t                   S_v
) {
    __builtin_assume(S_v == Q35_GDN_D_HEAD);
    gdn_f16_to_hmx_row_tiles_impl(head->q_row_tiles, head->q_prime_row_tiles, NULL,
                                  head->q_f16[buf_idx], head->lambda_init_f16, 64u, S_v, false);

    const HVX_Vector v_zero_f16  = Q6_V_vzero();
    const HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_log2e_f16 = hvx_vec_splat_f16(1.4426950408889634f);
    const HVX_Vector v_neg20_l2e = hvx_vec_splat_f16(-28.853900817779268f);
    const HVX_Vector v_gamma_l2e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hvx_vmem(head->gamma), v_log2e_f16));

    uint16_t gamma_l1[64] __attribute__((aligned(128)));
    hvx_vmem(gamma_l1) = v_gamma_l2e;

    HVX_Vector * restrict p_decay_a = (HVX_Vector *) head->decay_a;

    p_decay_a[0] = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);

    #pragma nounroll
    for (uint32_t t = 1u; t < 63u; ++t) {
        const HVX_Vector v_gamma_t  = Q6_Vh_vsplat_R(gamma_l1[t]);
        HVX_Vector       diff_log2e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_gamma_t, v_gamma_l2e));
        diff_log2e = Q6_Vhf_vmax_VhfVhf(v_neg20_l2e, Q6_Vhf_vmin_VhfVhf(v_zero_f16, diff_log2e));

#if __HVX_ARCH__ >= 81
        const HVX_Vector v_exp = hvx_vec_exp2_neg_f16(diff_log2e);
#else
        const HVX_Vector v_exp = hvx_vec_exp2_f16(diff_log2e);
#endif

        const HVX_VectorPred mask_lt   = Q6_Q_vsetq2_R(2u * t);
        const HVX_VectorPred mask_le   = Q6_Q_vsetq2_R(2u * (t + 1u));
        const HVX_VectorPred mask_diag = Q6_Q_and_QQn(mask_le, mask_lt);

        p_decay_a[t] = Q6_V_vmux_QVV(mask_diag, v_one_f16, Q6_V_vand_QV(mask_lt, v_exp));
    }

    {
        const HVX_Vector v_gamma_t  = Q6_Vh_vsplat_R(gamma_l1[63]);
        HVX_Vector       diff_log2e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_gamma_t, v_gamma_l2e));
        diff_log2e = Q6_Vhf_vmax_VhfVhf(v_neg20_l2e, Q6_Vhf_vmin_VhfVhf(v_zero_f16, diff_log2e));
#if __HVX_ARCH__ >= 81
        const HVX_Vector v_exp = hvx_vec_exp2_neg_f16(diff_log2e);
#else
        const HVX_Vector v_exp = hvx_vec_exp2_f16(diff_log2e);
#endif

        const HVX_VectorPred mask_lt_t = Q6_Q_vsetq2_R(2 * 63);
        const HVX_Vector     v_m       = Q6_V_vand_QV(mask_lt_t, v_exp);

        const HVX_VectorPred mask_le_t = Q6_Q_vcmp_eq_VhVh(v_zero_f16, v_zero_f16);
        const HVX_VectorPred mask_diag = Q6_Q_and_QQn(mask_le_t, mask_lt_t);

        p_decay_a[63] = Q6_V_vmux_QVV(mask_diag, v_one_f16, v_m);
    }
}

static __attribute__((noinline)) void gdn_hvx_phase2(
    struct htp_gdn_head_ptrs * head,
    uint16_t * restrict        l_l2_buf
) {
    gdn_build_inv_l_blocks(
        head->inv_row_tiles,
        head->kk_tiles,
        head->decay_a,
        head->b_f32,
        (__fp16 *) head->vtcm_m,
        (__fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS,
        l_l2_buf
    );
}

static __attribute__((noinline)) void gdn_hvx_phase3(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   S_v
) {
    __builtin_assume(S_v == Q35_GDN_D_HEAD);
    const uint32_t          n_col_tiles = S_v >> 5;
    const __fp16 * restrict v_inter     = head->v_inter_tiles;
    const __fp16 * restrict v_in        = head->v_f16[curr_buf];
    __fp16 * restrict       v_prime_col = head->v_prime_col_tiles;

    uint32_t b_pairs_l1[32] __attribute__((aligned(128)));
    hvx_vmem(b_pairs_l1) = hvx_vec_f32_to_f16(hvx_vmem(head->b_f32 + 0), hvx_vmem(head->b_f32 + 32));

    for (uint32_t d = 0; d < (S_v >> 6); ++d) {
        const uint32_t c0 = 2u * d;
        for (uint32_t r0 = 0; r0 < 2u; ++r0) {
            const HVX_Vector * restrict t_vi0 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict t_vi1 = (const HVX_Vector *) (v_inter + (r0 * n_col_tiles + c0 + 1) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict       t_vp0 = (HVX_Vector *) (v_prime_col + ((c0 + 0) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict       t_vp1 = (HVX_Vector *) (v_prime_col + ((c0 + 1) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
            const __fp16 * restrict     p_v   = v_in + (r0 * 32u) * S_v + d * 64u;
            const uint32_t * restrict   p_b   = b_pairs_l1 + r0 * 16u;

            #pragma nounroll
            for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                const HVX_Vector v_beta_pair = Q6_V_vsplat_R(p_b[r1]);
                const HVX_Vector v_row0      = hvx_vmem(p_v);
                const HVX_Vector v_row1      = hvx_vmem(p_v + S_v);
                p_v += 2u * S_v;

                const HVX_VectorPair vp_v = Q6_W_vshuff_VVR(v_row1, v_row0, -2);
                t_vp0[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(vp_v), t_vi0[r1]), v_beta_pair));
                t_vp1[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_hi_W(vp_v), t_vi1[r1]), v_beta_pair));
            }
        }
    }

    const HVX_Vector * restrict p_decay_a = (const HVX_Vector *) head->decay_a;
    const HVX_Vector * restrict qk00      = (const HVX_Vector *) (head->qk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk01      = (const HVX_Vector *) (head->qk_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk10      = (const HVX_Vector *) (head->qk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict qk11      = (const HVX_Vector *) (head->qk_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a00       = (HVX_Vector *) (head->a_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a01       = (HVX_Vector *) (head->a_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a10       = (HVX_Vector *) (head->a_row_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict       a11       = (HVX_Vector *) (head->a_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16u; ++r) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_decay_a[2u * r + 1u], p_decay_a[2u * r + 0u], -2);
        a00[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk00[r], Q6_V_lo_W(ds)));
        a01[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk01[r], Q6_V_hi_W(ds)));
    }
    for (uint32_t r = 0; r < 16u; ++r) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_decay_a[32u + 2u * r + 1u], p_decay_a[32u + 2u * r + 0u], -2);
        a10[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk10[r], Q6_V_lo_W(ds)));
        a11[r] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qk11[r], Q6_V_hi_W(ds)));
    }
}

static __attribute__((noinline)) void gdn_hvx_phase4_range(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   S_v,
    uint32_t                   tile_start,
    uint32_t                   tile_end
);

static inline void gdn_hvx_phase4(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   S_v
) {
    gdn_hvx_phase4_range(head, S_v, 0u, S_v >> 5);
}

static __attribute__((noinline)) void gdn_hvx_phase4_range(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   S_v,
    uint32_t                   tile_start,
    uint32_t                   tile_end
) {
    __builtin_assume(S_v == Q35_GDN_D_HEAD);
    uint32_t decay_last_u32[32] __attribute__((aligned(128)));
    uint32_t * dl_l1 = decay_last_u32;
    asm("" : "+r"(dl_l1));
    hvx_vmem(dl_l1) = hvx_vmem(head->decay_a + 63 * 64);

    const HVX_Vector        vzero = Q6_V_vzero();
    const __fp16 * restrict delta = head->delta_tiles;
    __fp16 * restrict       d_row = head->d_row_tiles;

    #pragma nounroll
    for (uint32_t tile = tile_start; tile < tile_end; ++tile) {
        const uint32_t col_half = tile >> 1;
        const uint32_t c0       = tile & 1u;
        const uint32_t r0_base  = col_half * 2u;

        const HVX_Vector * restrict src0 = (const HVX_Vector *) (delta + ((2u * col_half + 0u) * 2u + c0) * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector * restrict src1 = (const HVX_Vector *) (delta + ((2u * col_half + 1u) * 2u + c0) * HMX_FP16_TILE_N_ELMS);
        const uint32_t *            dl   = dl_l1 + c0 * 16u;

        const uint32_t        tile0_idx = (r0_base + 0u) * 2u + c0;
        const uint32_t        tile1_idx = (r0_base + 1u) * 2u + c0;
        HVX_Vector * restrict dst0      = (HVX_Vector *) (d_row + tile0_idx * HMX_FP16_TILE_N_ELMS);
        HVX_Vector * restrict dst1      = (HVX_Vector *) (d_row + tile1_idx * HMX_FP16_TILE_N_ELMS);

        #pragma nounroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            HVX_Vector rows[8];
            #pragma unroll(4)
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t       r    = g * 4u + j;
                const HVX_VectorPair vp   = Q6_W_vdeal_VVR(src1[r], src0[r], -2);
                const uint32_t       w    = dl[r];
                const HVX_Vector     vs0  = Q6_Vh_vsplat_R(w & 0xFFFFu);
                const HVX_Vector     vs1  = Q6_Vh_vsplat_R(w >> 16);
                const HVX_VectorPred p_z0 = Q6_Q_vcmp_eq_VhVh(vs0, vzero);
                const HVX_VectorPred p_z1 = Q6_Q_vcmp_eq_VhVh(vs1, vzero);

                rows[2u * j + 0u] = Q6_V_vmux_QVV(p_z0, vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(vp), vs0)));
                rows[2u * j + 1u] = Q6_V_vmux_QVV(p_z1, vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(vp), vs1)));
            }
            gdn_transpose_stage1_8rows(dst0, dst1, g,
                                       rows[0], rows[1], rows[2], rows[3],
                                       rows[4], rows[5], rows[6], rows[7]);
        }

        gdn_transpose_stage2_pair(dst0, dst1);
    }
}

static __attribute__((noinline)) void gdn_hvx_phase5(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   S_v,
    float                      scale
) {
    __builtin_assume(S_v == Q35_GDN_D_HEAD);
    const uint32_t          n_col_tiles = S_v >> 5;
    const HVX_Vector        vscale_f32  = hvx_vec_splat_f32(scale);
    const HVX_Vector        vscale_hf   = hvx_vec_f32_to_f16_shuff(vscale_f32, vscale_f32);
    const __fp16 * restrict o_inter     = head->o_inter_tiles;
    const __fp16 * restrict o_intra     = head->o_intra_tiles;
    __fp16 * restrict       o_out       = head->o_f16[curr_buf];

    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            const HVX_Vector * restrict ti0 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict ti1 = (const HVX_Vector *) (o_inter + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict ta0 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * restrict ta1 = (const HVX_Vector *) (o_intra + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
            __fp16 * restrict out0 = o_out + (r0 * 32u) * S_v + d * 64u;
            __fp16 * restrict out1 = out0 + S_v;

            #pragma nounroll
            for (uint32_t r = 0; r < 16u; r += 2u) {
                const HVX_Vector     o0a    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti0[r + 0u], ta0[r + 0u]), vscale_hf));
                const HVX_Vector     o1a    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti1[r + 0u], ta1[r + 0u]), vscale_hf));
                const HVX_Vector     o0b    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti0[r + 1u], ta0[r + 1u]), vscale_hf));
                const HVX_Vector     o1b    = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti1[r + 1u], ta1[r + 1u]), vscale_hf));
                const HVX_VectorPair dealta = Q6_W_vdeal_VVR(o1a, o0a, -2);
                const HVX_VectorPair dealtb = Q6_W_vdeal_VVR(o1b, o0b, -2);
                hvx_vmem(out0)              = Q6_V_lo_W(dealta);
                hvx_vmem(out1)              = Q6_V_hi_W(dealta);
                hvx_vmem(out0 + 2u * S_v)   = Q6_V_lo_W(dealtb);
                hvx_vmem(out1 + 2u * S_v)   = Q6_V_hi_W(dealtb);
                out0 += 4u * S_v;
                out1 += 4u * S_v;
            }
        }
    }
}

static __attribute__((noinline)) void gdn_hvx_phase6(
    struct htp_gdn_head_ptrs * head,
    uint32_t                   curr_buf,
    uint32_t                   c,
    uint32_t                   n_chunks,
    uint32_t                   S_v
) {
    const uint32_t          n_tiles   = S_v >> 5;
    const HVX_Vector        v_l_final = hvx_splat_last_f32(hvx_vmem(head->lambda_init[curr_buf] + 32));
    const HVX_Vector        v_one_hf  = Q6_Vh_vsplat_R(0x3C00);
    const bool              pack_next = (c + 1 < n_chunks);
    const __fp16 * restrict s_upd     = head->s_update_tiles;
    float * restrict        s_state   = head->s_state;

    if (pack_next) {
        const HVX_Vector  v_max_f16  = hvx_vec_splat_f32(65504.0f);
        const HVX_Vector  v_min_f16  = hvx_vec_splat_f32(-65504.0f);
        __fp16 * restrict s_col_base = head->s_col_tiles;
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict t0 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t1 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                float * restrict s0 = s_state + (r0 * 32u) * S_v + d * 64u;
                float * restrict s1 = s0 + S_v;
                HVX_Vector * restrict tile_base = (HVX_Vector *) (s_col_base + (size_t) (r0 * n_tiles + 2 * d) * HMX_FP16_TILE_N_ELMS);

                // Fuse FP16 conversion + transpose stage 1 per 8 rows to eliminate vtcm_m roundtrip
                #pragma nounroll
                for (uint32_t g = 0u; g < 4u; ++g) {
                    HVX_Vector rows[8];
                    #pragma unroll(4)
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t       r    = g * 4u + j;
                        const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                        const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);

                        const HVX_Vector q0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 0),  v_l_final), Q6_V_lo_W(p_t0));
                        const HVX_Vector q0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p_t1));
                        const HVX_Vector q1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 0),  v_l_final), Q6_V_hi_W(p_t0));
                        const HVX_Vector q1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p_t1));

                        const HVX_Vector s0_lo = Q6_Vsf_equals_Vqf32(q0_lo);
                        const HVX_Vector s0_hi = Q6_Vsf_equals_Vqf32(q0_hi);
                        const HVX_Vector s1_lo = Q6_Vsf_equals_Vqf32(q1_lo);
                        const HVX_Vector s1_hi = Q6_Vsf_equals_Vqf32(q1_hi);
                        hvx_vmem(s0 + 0)  = s0_lo;
                        hvx_vmem(s0 + 32) = s0_hi;
                        hvx_vmem(s1 + 0)  = s1_lo;
                        hvx_vmem(s1 + 32) = s1_hi;
                        s0 += 2u * S_v;
                        s1 += 2u * S_v;

                        rows[2u * j + 0u] = hvx_vec_f32_to_f16(
                            Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(s0_lo, v_max_f16), v_min_f16),
                            Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(s0_hi, v_max_f16), v_min_f16));
                        rows[2u * j + 1u] = hvx_vec_f32_to_f16(
                            Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(s1_lo, v_max_f16), v_min_f16),
                            Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(s1_hi, v_max_f16), v_min_f16));
                    }
                    gdn_transpose_stage1_8rows(tile_base, tile_base + 16, g,
                                               rows[0], rows[1], rows[2], rows[3],
                                               rows[4], rows[5], rows[6], rows[7]);
                }

                gdn_transpose_stage2_pair(tile_base, tile_base + 16);
            }
        }
    } else {
        // Last chunk: fuse FP32->FP16 clamp+pack directly into dead s_col_tiles for state DMA store
        const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
        const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
        __fp16 * restrict s_out  = head->s_col_tiles;
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict t0 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t1 = (const HVX_Vector *) (s_upd + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                float *                     s0 = s_state + (r0 * 32u) * S_v + d * 64u;
                __fp16 *                    o0 = s_out   + (r0 * 32u) * S_v + d * 64u;

                for (uint32_t r = 0; r < 16u; ++r) {
                    const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                    const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);
                    float *              s1   = s0 + S_v;
                    __fp16 *             o1   = o0 + S_v;

                    const HVX_Vector q0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 0),  v_l_final), Q6_V_lo_W(p_t0));
                    const HVX_Vector q0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p_t1));
                    const HVX_Vector q1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 0),  v_l_final), Q6_V_hi_W(p_t0));
                    const HVX_Vector q1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p_t1));

                    const HVX_Vector f0_lo = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, Q6_Vsf_equals_Vqf32(q0_lo)));
                    const HVX_Vector f0_hi = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, Q6_Vsf_equals_Vqf32(q0_hi)));
                    const HVX_Vector f1_lo = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, Q6_Vsf_equals_Vqf32(q1_lo)));
                    const HVX_Vector f1_hi = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, Q6_Vsf_equals_Vqf32(q1_hi)));

                    hvx_vmem(o0) = hvx_vec_f32_to_f16(f0_lo, f0_hi);
                    hvx_vmem(o1) = hvx_vec_f32_to_f16(f1_lo, f1_hi);
                    s0 += 2u * S_v;
                    o0 += 2u * S_v;
                }
            }
        }
    }
}

struct htp_gdn_persistent_ctx {
    const struct gdn_pp_vtcm_layout * L;
    uint8_t *                         vtcm_base;
    uint16_t *                        ddr_spad;
    float *                           vtcm_g_raw[2][2];
    float *                           vtcm_b_raw[2][2];
    uint8_t *                         vtcm_scales_1;
    hmx_queue_t                       hmx_q;
    gdn_barrier_t *                   barrier;
    struct htp_gdn_head_ptrs *        heads_a;
    struct htp_gdn_head_ptrs *        heads_b;
    struct htp_gdn_hmx_batch_task *   hmx_tasks;

    uint64_t q_norm_addr;
    uint64_t k_norm_addr;
    uint64_t v_in_addr;
    uint64_t gate_addr;
    uint64_t beta_addr;
    uint64_t ssm_state_addr;
    uint64_t gdn_out_addr;

    uint32_t n_tokens;
    uint32_t n_chunks;
    uint32_t n_heads_group;
    uint32_t n_groups;
    uint32_t h_start;
    uint32_t h_end;
    uint32_t H;
    uint32_t S_v;
    uint32_t n_sv_tiles;
    uint32_t out_tok_nb;
    float    scale;
};

static inline __attribute__((always_inline)) void gdn_hvx_persistent_worker_impl(const htp_thread_t * th, unsigned int n, unsigned int i, void * data, const bool dual_hvx) {
    struct htp_gdn_persistent_ctx * pctx      = (struct htp_gdn_persistent_ctx *) data;
    dma_queue *                     dma_q     = th->dma_q;
    hmx_queue_t                     hmx_q     = pctx->hmx_q;
    gdn_barrier_t *                 barrier   = pctx->barrier;
    const uint32_t                  n_workers = (uint32_t) n;
    const uint32_t                  H         = pctx->H;
    const uint32_t                  S_v       = pctx->S_v;
    const uint32_t                  n_sv_t    = pctx->n_sv_tiles;
    const uint32_t                  n_tokens  = pctx->n_tokens;
    const uint32_t                  n_chunks  = pctx->n_chunks;
    const uint32_t                  max_group = pctx->n_heads_group;
    const uint32_t                  n_groups  = pctx->n_groups;
    const uint32_t                  out_nb    = pctx->out_tok_nb;
    const float                     scale     = pctx->scale;
    uint8_t * const                 scales_1  = pctx->vtcm_scales_1;
    struct htp_gdn_head_ptrs *      heads_a   = pctx->heads_a;
    struct htp_gdn_head_ptrs *      heads_b   = pctx->heads_b;
    struct htp_gdn_hmx_batch_task * tasks     = pctx->hmx_tasks;
    uint32_t                        seq       = 0u;
    uint16_t * const                l_l2_buf  = pctx->ddr_spad + (size_t) i * 2176u;

    const uint32_t sub      = (dual_hvx && i >= max_group) ? 1u : 0u;
    const uint32_t h        = dual_hvx ? (i - sub * max_group) : i;

    uint32_t step_heads = 1u;
    for (uint32_t head_in_seq = pctx->h_start; head_in_seq < pctx->h_end; head_in_seq += step_heads) {
        const uint32_t rem   = pctx->h_end - head_in_seq;
        const uint32_t cur_a = hex_smin(max_group, rem);
        const uint32_t cur_b = (n_groups >= 2u) ? hex_smin(max_group, rem - cur_a) : 0u;
        step_heads           = cur_a + cur_b;

        const bool active_a = (h < cur_a);
        const bool active_b = (h < cur_b);
        struct htp_gdn_head_ptrs * head_a = active_a ? &heads_a[h] : NULL;
        struct htp_gdn_head_ptrs * head_b = active_b ? &heads_b[h] : NULL;

        // Prologue: DMA state + chunk 0 for both groups, overlap B setup/phase1 with H1_FULL(A, 0)
        const uint32_t chunk0_tokens = hex_smin(HTP_GDN_CHUNK_SIZE, n_tokens);
        const uint32_t chunk1_tokens = (n_chunks > 1u) ? hex_smin(HTP_GDN_CHUNK_SIZE, n_tokens - HTP_GDN_CHUNK_SIZE) : 0u;

        if (active_a && sub == 0u) {
            gdn_init_head_ptrs(head_a, pctx->L, pctx->vtcm_base, h, 0u, head_in_seq + h, pctx->ssm_state_addr);
            dma_queue_push(dma_q, dma_make_data(head_a->s_update_tiles, head_a->state_dma),
                           S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
            gdn_dma_push_chunk_inputs(dma_q, head_a->q_f16[0], head_a->k_f16_in[0], head_a->v_f16[0],
                                      pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                      head_a->iq1, head_a->ik1, head_a->iv1, 0u, chunk0_tokens, n_tokens);
            if (i == 0u) {
                gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][0], pctx->vtcm_b_raw[0][0],
                                      pctx->gate_addr, pctx->beta_addr, head_in_seq, 0u, chunk0_tokens, cur_a);
            }
        }
        if (active_b && sub == 0u) {
            gdn_init_head_ptrs(head_b, pctx->L, pctx->vtcm_base, max_group + h, 1u, head_in_seq + cur_a + h, pctx->ssm_state_addr);
            dma_queue_push(dma_q, dma_make_data(head_b->s_update_tiles, head_b->state_dma),
                           S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
            gdn_dma_push_chunk_inputs(dma_q, head_b->q_f16[0], head_b->k_f16_in[0], head_b->v_f16[0],
                                      pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                      head_b->iq1, head_b->ik1, head_b->iv1, 0u, chunk0_tokens, n_tokens);
            if (i == 0u) {
                gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][0], pctx->vtcm_b_raw[1][0],
                                      pctx->gate_addr, pctx->beta_addr, head_in_seq + cur_a, 0u, chunk0_tokens, cur_b);
            }
        }

        if (active_a && sub == 0u) {
            dma_queue_pop(dma_q); // state A
            gdn_unpack_s_f16_and_pack_col_tiles(head_a->s_state, head_a->s_col_tiles, head_a->s_update_tiles, S_v);
            dma_queue_pop(dma_q); // Q A0
            dma_queue_pop(dma_q); // K A0
            dma_queue_pop(dma_q); // V A0
            if (i == 0u) {
                dma_queue_pop(dma_q); // g A0
                dma_queue_pop(dma_q); // b A0
            }
            if (n_chunks > 1u) {
                gdn_dma_push_chunk_inputs(dma_q, head_a->q_f16[1], head_a->k_f16_in[1], head_a->v_f16[1],
                                          pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                          head_a->iq1, head_a->ik1, head_a->iv1, HTP_GDN_CHUNK_SIZE, chunk1_tokens, n_tokens);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][1], pctx->vtcm_b_raw[0][1],
                                          pctx->gate_addr, pctx->beta_addr, head_in_seq, HTP_GDN_CHUNK_SIZE, chunk1_tokens, cur_a);
                }
            }
        }
        gdn_barrier_all(barrier, &seq, i, n_workers);

        if (active_a && sub == 0u) {
            gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][0], pctx->vtcm_b_raw[0][0], 0u, 0u, cur_a, n_tokens, S_v, h);
            gdn_hvx_phase1b(head_a, 0u, S_v);
        }
        if (i == 0u) {
            gdn_barrier_wait_workers(barrier, n_workers);
            htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H1_FULL, 0u, scales_1);
            gdn_barrier_release_workers(barrier, &seq);
        } else {
            gdn_barrier_worker_sync(barrier, &seq);
        }

        if (cur_b > 0u) {
            if (active_b && sub == 0u) {
                dma_queue_pop(dma_q); // state B
                gdn_unpack_s_f16_and_pack_col_tiles(head_b->s_state, head_b->s_col_tiles, head_b->s_update_tiles, S_v);
                dma_queue_pop(dma_q); // Q B0
                dma_queue_pop(dma_q); // K B0
                dma_queue_pop(dma_q); // V B0
                if (i == 0u) {
                    dma_queue_pop(dma_q); // g B0
                    dma_queue_pop(dma_q); // b B0
                }
                if (n_chunks > 1u) {
                    gdn_dma_push_chunk_inputs(dma_q, head_b->q_f16[1], head_b->k_f16_in[1], head_b->v_f16[1],
                                              pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                              head_b->iq1, head_b->ik1, head_b->iv1, HTP_GDN_CHUNK_SIZE, chunk1_tokens, n_tokens);
                    if (i == 0u) {
                        gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][1], pctx->vtcm_b_raw[1][1],
                                              pctx->gate_addr, pctx->beta_addr, head_in_seq + cur_a, HTP_GDN_CHUNK_SIZE, chunk1_tokens, cur_b);
                    }
                }
            }
            gdn_barrier_all(barrier, &seq, i, n_workers);

            if (active_b && sub == 0u) {
                gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][0], pctx->vtcm_b_raw[1][0], 0u, 0u, cur_b, n_tokens, S_v, h);
                gdn_hvx_phase1b(head_b, 0u, S_v);
            }
        }
        if (i == 0u) {
            gdn_barrier_wait_workers(barrier, n_workers);
            hmx_queue_pop(hmx_q); // H1_FULL(A, 0)
            if (cur_b > 0u) {
                htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H1_FULL, 0u, scales_1);
            }
            gdn_barrier_release_workers(barrier, &seq);
        } else {
            gdn_barrier_worker_sync(barrier, &seq);
        }

        // 2-group ping-pong chunk loop: 6 barriers across both groups (3 per group)
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t curr_buf     = c & 1u;
            const uint32_t next_buf     = (c + 1u) & 1u;
            const uint32_t t_chunk      = c * HTP_GDN_CHUNK_SIZE;
            const uint32_t valid_tokens = hex_smin(HTP_GDN_CHUNK_SIZE, n_tokens - t_chunk);
            const bool     has_next     = (c + 1u < n_chunks);
            const bool     has_c2       = (c + 2u < n_chunks);
            const uint32_t t_c2         = (c + 2u) * HTP_GDN_CHUNK_SIZE;
            const uint32_t c2_tokens    = has_c2 ? hex_smin(HTP_GDN_CHUNK_SIZE, n_tokens - t_c2) : 0u;

            // Step 1: HVX phase2+3(A, c) + DMA(A) || HMX H1(B, c)
            if (active_a) {
                if (!dual_hvx) {
                    gdn_hvx_phase2(head_a, l_l2_buf);
                    gdn_hvx_phase3(head_a, curr_buf, S_v);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                    if (has_c2) {
                        gdn_dma_push_chunk_inputs(dma_q, head_a->q_f16[curr_buf], head_a->k_f16_in[curr_buf], head_a->v_f16[curr_buf],
                                                  pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                                  head_a->iq1, head_a->ik1, head_a->iv1, t_c2, c2_tokens, n_tokens);
                        if (i == 0u) {
                            gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][curr_buf], pctx->vtcm_b_raw[0][curr_buf],
                                                  pctx->gate_addr, pctx->beta_addr, head_in_seq, t_c2, c2_tokens, cur_a);
                        }
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase2(head_a, l_l2_buf);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else {
                    gdn_hvx_phase3(head_a, curr_buf, S_v);
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H1(B, c)
                }
                htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H2, curr_buf, scales_1);
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 2: HVX phase2+3(B, c) + DMA(B) + pop O(c-1) || HMX H2(A, c)
            if (dual_hvx && active_a && sub == 0u && has_c2) {
                // phase3(A, curr_buf) finished before Step 1 barrier; safe to reuse curr_buf for A(c+2)
                gdn_dma_push_chunk_inputs(dma_q, head_a->q_f16[curr_buf], head_a->k_f16_in[curr_buf], head_a->v_f16[curr_buf],
                                          pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                          head_a->iq1, head_a->ik1, head_a->iv1, t_c2, c2_tokens, n_tokens);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[0][curr_buf], pctx->vtcm_b_raw[0][curr_buf],
                                          pctx->gate_addr, pctx->beta_addr, head_in_seq, t_c2, c2_tokens, cur_a);
                }
            }
            if (active_b) {
                if (!dual_hvx) {
                    gdn_hvx_phase2(head_b, l_l2_buf);
                    gdn_hvx_phase3(head_b, curr_buf, S_v);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase2(head_b, l_l2_buf);
                    if (has_next) {
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                        if (i == 0u) {
                            dma_queue_pop(dma_q);
                            dma_queue_pop(dma_q);
                        }
                    }
                } else {
                    gdn_hvx_phase3(head_b, curr_buf, S_v);
                }
            }
            if (c > 0u && sub == 0u) {
                if (active_a) {
                    dma_queue_pop(dma_q); // O(A, c-1)
                }
                if (active_b) {
                    dma_queue_pop(dma_q); // O(B, c-1)
                }
            }
            if (!dual_hvx && active_b && has_c2) {
                gdn_dma_push_chunk_inputs(dma_q, head_b->q_f16[curr_buf], head_b->k_f16_in[curr_buf], head_b->v_f16[curr_buf],
                                          pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                          head_b->iq1, head_b->ik1, head_b->iv1, t_c2, c2_tokens, n_tokens);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][curr_buf], pctx->vtcm_b_raw[1][curr_buf],
                                          pctx->gate_addr, pctx->beta_addr, head_in_seq + cur_a, t_c2, c2_tokens, cur_b);
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                hmx_queue_pop(hmx_q); // H2(A, c)
                if (cur_b > 0u) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H2, curr_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 3: HVX phase4+5(A, c) + DMA O(A, c) + phase1a(A, c+1) || HMX H2(B, c)
            if (dual_hvx && active_b && sub == 0u && has_c2) {
                // phase3(B, curr_buf) finished before Step 2 barrier; safe to reuse curr_buf for B(c+2)
                gdn_dma_push_chunk_inputs(dma_q, head_b->q_f16[curr_buf], head_b->k_f16_in[curr_buf], head_b->v_f16[curr_buf],
                                          pctx->q_norm_addr, pctx->k_norm_addr, pctx->v_in_addr,
                                          head_b->iq1, head_b->ik1, head_b->iv1, t_c2, c2_tokens, n_tokens);
                if (i == 0u) {
                    gdn_dma_push_chunk_gb(dma_q, pctx->vtcm_g_raw[1][curr_buf], pctx->vtcm_b_raw[1][curr_buf],
                                          pctx->gate_addr, pctx->beta_addr, head_in_seq + cur_a, t_c2, c2_tokens, cur_b);
                }
            }
            if (active_a) {
                if (!dual_hvx) {
                    gdn_hvx_phase4(head_a, S_v);
                    gdn_hvx_phase5(head_a, curr_buf, S_v, scale);

                    const dma_addr_t attn_dma = pctx->gdn_out_addr +
                        ((uint64_t) t_chunk * H + head_a->iv1) * S_v * sizeof(__fp16);
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_a->o_f16[curr_buf]),
                                   out_nb, S_v * sizeof(__fp16), S_v * sizeof(__fp16), valid_tokens);

                    if (has_next) {
                        gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][next_buf], pctx->vtcm_b_raw[0][next_buf],
                                        next_buf, c + 1u, cur_a, n_tokens, S_v, h);
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase5(head_a, curr_buf, S_v, scale);

                    const dma_addr_t attn_dma = pctx->gdn_out_addr +
                        ((uint64_t) t_chunk * H + head_a->iv1) * S_v * sizeof(__fp16);
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_a->o_f16[curr_buf]),
                                   out_nb, S_v * sizeof(__fp16), S_v * sizeof(__fp16), valid_tokens);

                    gdn_hvx_phase4_range(head_a, S_v, 0u, 2u);
                } else {
                    gdn_hvx_phase4_range(head_a, S_v, 2u, 4u);
                    if (has_next) {
                        gdn_hvx_phase1a(head_a, pctx->vtcm_g_raw[0][next_buf], pctx->vtcm_b_raw[0][next_buf],
                                        next_buf, c + 1u, cur_a, n_tokens, S_v, h);
                    }
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H2(B, c)
                }
                htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t,
                                       has_next ? GDN_HMX_OP_H3_NEXT : GDN_HMX_OP_H3, curr_buf, scales_1);
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 4: HVX phase4+5(B, c) + DMA O(B, c) + phase1a(B, c+1) || HMX H3(A, c) [+ KK(A, c+1)]
            if (active_b) {
                if (!dual_hvx) {
                    gdn_hvx_phase4(head_b, S_v);
                    gdn_hvx_phase5(head_b, curr_buf, S_v, scale);

                    const dma_addr_t attn_dma = pctx->gdn_out_addr +
                        ((uint64_t) t_chunk * H + head_b->iv1) * S_v * sizeof(__fp16);
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_b->o_f16[curr_buf]),
                                   out_nb, S_v * sizeof(__fp16), S_v * sizeof(__fp16), valid_tokens);

                    if (has_next) {
                        gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][next_buf], pctx->vtcm_b_raw[1][next_buf],
                                        next_buf, c + 1u, cur_b, n_tokens, S_v, h);
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase5(head_b, curr_buf, S_v, scale);

                    const dma_addr_t attn_dma = pctx->gdn_out_addr +
                        ((uint64_t) t_chunk * H + head_b->iv1) * S_v * sizeof(__fp16);
                    dma_queue_push(dma_q, dma_make_data(attn_dma, head_b->o_f16[curr_buf]),
                                   out_nb, S_v * sizeof(__fp16), S_v * sizeof(__fp16), valid_tokens);

                    gdn_hvx_phase4_range(head_b, S_v, 0u, 2u);
                } else {
                    gdn_hvx_phase4_range(head_b, S_v, 2u, 4u);
                    if (has_next) {
                        gdn_hvx_phase1a(head_b, pctx->vtcm_g_raw[1][next_buf], pctx->vtcm_b_raw[1][next_buf],
                                        next_buf, c + 1u, cur_b, n_tokens, S_v, h);
                    }
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                hmx_queue_pop(hmx_q); // H3(A, c)
                if (cur_b > 0u) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t,
                                           has_next ? GDN_HMX_OP_H3_NEXT : GDN_HMX_OP_H3, curr_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 5: HVX phase6(A, c) + phase1b(A, c+1) [or state DMA store] || HMX H3(B, c) [+ KK(B, c+1)]
            if (active_a) {
                if (!dual_hvx) {
                    gdn_hvx_phase6(head_a, curr_buf, c, n_chunks, S_v);
                    if (has_next) {
                        gdn_hvx_phase1b(head_a, next_buf, S_v);
                    } else {
                        dma_queue_push(dma_q, dma_make_data(head_a->state_dma, head_a->s_col_tiles),
                                       S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase6(head_a, curr_buf, c, n_chunks, S_v);
                    if (!has_next) {
                        dma_queue_push(dma_q, dma_make_data(head_a->state_dma, head_a->s_col_tiles),
                                       S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
                    }
                } else if (has_next) {
                    gdn_hvx_phase1b(head_a, next_buf, S_v);
                }
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (cur_b > 0u) {
                    hmx_queue_pop(hmx_q); // H3(B, c)
                }
                if (has_next) {
                    htp_gdn_push_hmx_batch(hmx_q, &tasks[0], heads_a, cur_a, n_sv_t, GDN_HMX_OP_H1, next_buf, scales_1);
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }

            // Step 6: HVX phase6(B, c) + phase1b(B, c+1) [or state DMA store + flush] || HMX H1(A, c+1)
            if (active_b) {
                if (!dual_hvx) {
                    gdn_hvx_phase6(head_b, curr_buf, c, n_chunks, S_v);
                    if (has_next) {
                        gdn_hvx_phase1b(head_b, next_buf, S_v);
                    } else {
                        dma_queue_push(dma_q, dma_make_data(head_b->state_dma, head_b->s_col_tiles),
                                       S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
                    }
                } else if (sub == 0u) {
                    gdn_hvx_phase6(head_b, curr_buf, c, n_chunks, S_v);
                    if (!has_next) {
                        dma_queue_push(dma_q, dma_make_data(head_b->state_dma, head_b->s_col_tiles),
                                       S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v * sizeof(__fp16), S_v);
                    }
                } else if (has_next) {
                    gdn_hvx_phase1b(head_b, next_buf, S_v);
                }
            }
            if (!has_next && sub == 0u && (active_a || active_b)) {
                dma_queue_flush(dma_q);
            }
            if (i == 0u) {
                gdn_barrier_wait_workers(barrier, n_workers);
                if (has_next) {
                    hmx_queue_pop(hmx_q); // H1(A, c+1)
                    if (cur_b > 0u) {
                        htp_gdn_push_hmx_batch(hmx_q, &tasks[1], heads_b, cur_b, n_sv_t, GDN_HMX_OP_H1, next_buf, scales_1);
                    }
                }
                gdn_barrier_release_workers(barrier, &seq);
            } else {
                gdn_barrier_worker_sync(barrier, &seq);
            }
        }
    }
}

static void gdn_hvx_persistent_worker_single(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    gdn_hvx_persistent_worker_impl(th, n, i, data, false);
}

static void gdn_hvx_persistent_worker_dual(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    gdn_hvx_persistent_worker_impl(th, n, i, data, true);
}

static int q35_stage_gdn_conv_rec_range(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_in_addr,
        uint64_t             gate_addr,
        uint64_t             beta_addr,
        uint64_t             ssm_state_addr,
        uint64_t             gdn_out_addr,
        uint32_t             h_start,
        uint32_t             h_count) {
    if (n_tokens == 0u || h_count == 0u) {
        return HTP_STATUS_OK;
    }
#if __HVX_ARCH__ <= 79
    if (((q_norm_addr | k_norm_addr | v_in_addr | gate_addr | beta_addr | ssm_state_addr | gdn_out_addr) >> 32) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
#endif

    const uint32_t S_v        = Q35_GDN_D_HEAD;
    const uint32_t H          = Q35_GDN_N_HEAD_V;
    const uint32_t chunk_size = HTP_GDN_CHUNK_SIZE;
    const uint32_t n_chunks   = (n_tokens + chunk_size - 1u) >> 6;
    const uint32_t n_sv_tiles = S_v >> 5;
    const uint32_t out_tok_nb = Q35_GDN_D_INNER * (uint32_t) sizeof(__fp16);
    const uint32_t n_hvx      = (ctx->n_hvx < h_count) ? ctx->n_hvx : h_count;

    if (!ctx->ddr_spad_base || ctx->ddr_spad_size < (size_t) n_hvx * 2176u * sizeof(uint16_t)) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    struct gdn_pp_vtcm_layout L;
    uint32_t n_heads_group = 1u;
    uint32_t n_groups      = 1u;
    if (!gdn_pp_solve_layout(&L, S_v, chunk_size, h_count, ctx->vtcm_size, n_hvx, &n_heads_group, &n_groups)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const vtcm_base = (uint8_t *) ctx->vtcm_base;

    uint8_t * vtcm_scales_1 = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, L.off_scales_1);
    hmx_init_column_scales(vtcm_scales_1, Q6_V_vsplat_R(0x3c00));

    gdn_barrier_t barrier;
    gdn_barrier_init(&barrier);

    struct htp_gdn_head_ptrs      heads_a[8];
    struct htp_gdn_head_ptrs      heads_b[8];
    struct htp_gdn_hmx_batch_task hmx_tasks[2];

    struct htp_gdn_persistent_ctx pctx;
    pctx.L                 = &L;
    pctx.vtcm_base         = vtcm_base;
    pctx.ddr_spad          = (uint16_t *) ctx->ddr_spad_base;
    pctx.vtcm_g_raw[0][0]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0][0]);
    pctx.vtcm_g_raw[0][1]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0][1]);
    pctx.vtcm_b_raw[0][0]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0][0]);
    pctx.vtcm_b_raw[0][1]  = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0][1]);
    pctx.vtcm_g_raw[1][0]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_g_raw[1][0], n_groups >= 2u);
    pctx.vtcm_g_raw[1][1]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_g_raw[1][1], n_groups >= 2u);
    pctx.vtcm_b_raw[1][0]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_b_raw[1][0], n_groups >= 2u);
    pctx.vtcm_b_raw[1][1]  = VTCM_LAYOUT_PTR_OPTIONAL(float, vtcm_base, L.off_b_raw[1][1], n_groups >= 2u);
    pctx.vtcm_scales_1     = vtcm_scales_1;
    pctx.hmx_q             = ctx->hmx_queue;
    pctx.barrier           = &barrier;
    pctx.heads_a           = heads_a;
    pctx.heads_b           = heads_b;
    pctx.hmx_tasks         = hmx_tasks;
    pctx.q_norm_addr       = q_norm_addr;
    pctx.k_norm_addr       = k_norm_addr;
    pctx.v_in_addr         = v_in_addr;
    pctx.gate_addr         = gate_addr;
    pctx.beta_addr         = beta_addr;
    pctx.ssm_state_addr    = ssm_state_addr;
    pctx.gdn_out_addr      = gdn_out_addr;
    pctx.n_tokens          = n_tokens;
    pctx.n_chunks          = n_chunks;
    pctx.n_heads_group     = n_heads_group;
    pctx.n_groups          = n_groups;
    pctx.h_start           = h_start;
    pctx.h_end             = h_start + h_count;
    pctx.H                 = H;
    pctx.S_v               = S_v;
    pctx.n_sv_tiles        = n_sv_tiles;
    pctx.out_tok_nb        = out_tok_nb;
    pctx.scale             = Q35_GDN_SCALE;

    const bool     dual_hvx  = (n_hvx >= 2u * n_heads_group);
    const uint32_t n_workers = dual_hvx ? (2u * n_heads_group) : n_heads_group;
    q35_spmd_run(ctx, dual_hvx ? gdn_hvx_persistent_worker_dual : gdn_hvx_persistent_worker_single, &pctx, n_workers);

    return HTP_STATUS_OK;
}

static int q35_stage_gdn_conv_rec(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_in_addr,
        uint64_t             gate_addr,
        uint64_t             beta_addr,
        uint64_t             ssm_state_addr,
        uint64_t             gdn_out_addr) {
    return q35_stage_gdn_conv_rec_range(
        ctx, n_tokens,
        q_norm_addr, k_norm_addr, v_in_addr,
        gate_addr, beta_addr, ssm_state_addr, gdn_out_addr,
        0u, Q35_GDN_N_HEAD_V);
}

// ---------------------------------------------------------------------------
// Qwen4 PLE + GDN layers
// ---------------------------------------------------------------------------

static inline HVX_Vector q4_gdn_softplus_f32(HVX_Vector x) {
    const HVX_Vector     v_20  = hvx_vec_splat_f32(20.0f);
    const HVX_Vector     v_1   = hvx_vec_splat_f32(1.0f);
    const HVX_Vector     v_n40 = hvx_vec_splat_f32(-40.0f);
    const HVX_VectorPred p_hi  = Q6_Q_vcmp_gt_VsfVsf(x, v_20);
    const HVX_VectorPred p_lo  = Q6_Q_vcmp_gt_VsfVsf(v_n40, x);
    const HVX_Vector     xc    = Q6_Vsf_vmax_VsfVsf(v_n40, Q6_Vsf_vmin_VsfVsf(v_20, x));
    const HVX_Vector     sp    = hvx_vec_log_f32(hvx_vec_add_f32_f32(v_1, hvx_vec_exp_f32(xc)));
    return Q6_V_vmux_QVV(p_hi, x, Q6_V_vmux_QVV(p_lo, Q6_V_vzero(), sp));
}

// ---------------------------------------------------------------------------
// PLE (blk.1): Key/Value Proj + Gate + Norm + Causal Dilated Conv1d (K=4, dil=3, hist=9, ch=8192)
// ---------------------------------------------------------------------------

typedef struct {
    const float * vtcm_norm_key;
    const float * vtcm_norm_query;
    const float * vtcm_norm_conv;
    uint8_t *     vtcm_work;
    uint64_t      ple_key_addr;   // [T, 8192] FP16
    uint64_t      ple_val_addr;   // [T, 2048] FP16
    uint64_t      res_hc_addr;    // [T, 8192] FP16
    uint64_t      dst_gated_addr; // [T, 8192] FP16
    uint64_t      dst_norm_addr;  // [T, 8192] FP16
    uint32_t      T;
} q4_ple_gate_ctx;

static void q4_ple_gate_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_ple_gate_ctx * st = (const q4_ple_gate_ctx *) data;
    dma_queue *             dq = th->dma_q;

    const size_t   emb_bytes   = Q4_N_EMBD * sizeof(__fp16);
    const size_t   w_stride    = 5u * emb_bytes;
    const uint32_t total_tasks = st->T * Q4_HC_MULT;

    uint8_t * base   = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  kp     = (__fp16 *) base;
    __fp16 *  qp     = kp + Q4_N_EMBD;
    __fp16 *  vp     = qp + Q4_N_EMBD;
    __fp16 *  gd     = vp + Q4_N_EMBD;
    __fp16 *  nd     = gd + Q4_N_EMBD;

    const HVX_Vector v_inv_sqrt_e = hvx_vec_splat_f32(0.0220970869f); // 1 / sqrt(2048)
    const HVX_Vector v_inv_e      = hvx_vec_splat_f32(1.0f / (float) Q4_N_EMBD);
    const HVX_Vector v_eps        = hvx_vec_splat_f32(Q4_RMS_EPS);
    const HVX_Vector v_min_mag    = hvx_vec_splat_f32(1e-6f);

    for (uint32_t task = ith; task < total_tasks; task += nth) {
        const uint32_t t = task / Q4_HC_MULT;
        const uint32_t s = task & (Q4_HC_MULT - 1u);

        dma_queue_push(dq, dma_make_data(kp, st->ple_key_addr + (uint64_t) task * emb_bytes), emb_bytes, emb_bytes, emb_bytes, 1u);
        dma_queue_push(dq, dma_make_data(qp, st->res_hc_addr  + (uint64_t) task * emb_bytes), emb_bytes, emb_bytes, emb_bytes, 1u);
        dma_queue_push(dq, dma_make_data(vp, st->ple_val_addr + (uint64_t) t    * emb_bytes), emb_bytes, emb_bytes, emb_bytes, 1u);
        dma_queue_flush(dq);

        const HVX_Vector * vkp = (const HVX_Vector *) kp;
        const HVX_Vector * vqp = (const HVX_Vector *) qp;
        const HVX_Vector * vvp = (const HVX_Vector *) vp;
        const HVX_Vector * vwk = (const HVX_Vector *) (st->vtcm_norm_key   + (size_t) s * Q4_N_EMBD);
        const HVX_Vector * vwq = (const HVX_Vector *) (st->vtcm_norm_query + (size_t) s * Q4_N_EMBD);
        const HVX_Vector * vwc = (const HVX_Vector *) (st->vtcm_norm_conv  + (size_t) s * Q4_N_EMBD);

        HVX_Vector vk2 = Q6_V_vzero();
        HVX_Vector vq2 = Q6_V_vzero();
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair kf = hvx_vec_f16_to_f32(vkp[v]);
            const HVX_VectorPair qf = hvx_vec_f16_to_f32(vqp[v]);
            vk2 = hvx_vec_add_f32_f32(vk2, hvx_vec_mul_f32_f32(Q6_V_lo_W(kf), Q6_V_lo_W(kf)));
            vk2 = hvx_vec_add_f32_f32(vk2, hvx_vec_mul_f32_f32(Q6_V_hi_W(kf), Q6_V_hi_W(kf)));
            vq2 = hvx_vec_add_f32_f32(vq2, hvx_vec_mul_f32_f32(Q6_V_lo_W(qf), Q6_V_lo_W(qf)));
            vq2 = hvx_vec_add_f32_f32(vq2, hvx_vec_mul_f32_f32(Q6_V_hi_W(qf), Q6_V_hi_W(qf)));
        }
        const HVX_Vector v_ik = hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vk2), v_inv_e), v_eps));
        const HVX_Vector v_iq = hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vq2), v_inv_e), v_eps));

        HVX_Vector vdot = Q6_V_vzero();
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair kf = hvx_vec_f16_to_f32(vkp[v]);
            const HVX_VectorPair qf = hvx_vec_f16_to_f32(vqp[v]);
            const HVX_Vector kn0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(kf), v_ik), vwk[2u * v + 0u]);
            const HVX_Vector kn1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(kf), v_ik), vwk[2u * v + 1u]);
            const HVX_Vector qn0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(qf), v_iq), vwq[2u * v + 0u]);
            const HVX_Vector qn1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(qf), v_iq), vwq[2u * v + 1u]);
            vdot = hvx_vec_add_f32_f32(vdot, hvx_vec_mul_f32_f32(kn0, qn0));
            vdot = hvx_vec_add_f32_f32(vdot, hvx_vec_mul_f32_f32(kn1, qn1));
        }

        const HVX_Vector v_s    = hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vdot), v_inv_sqrt_e);
        const HVX_Vector v_abs  = Q6_Vsf_vmax_VsfVsf(hvx_vec_abs_f32(v_s), v_min_mag);
        const HVX_Vector v_mag  = hvx_vec_mul_f32_f32(v_abs, hvx_vec_rsqrt_f32(v_abs));
        const HVX_Vector v_gate = hvx_vec_sigmoid_f32(hvx_vec_mul_f32_f32(hvx_vec_sgn_f32(v_s), v_mag));

        HVX_Vector vg2 = Q6_V_vzero();
        HVX_Vector * vgd = (HVX_Vector *) gd;
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair vf = hvx_vec_f16_to_f32(vvp[v]);
            const HVX_Vector g0 = hvx_vec_mul_f32_f32(Q6_V_lo_W(vf), v_gate);
            const HVX_Vector g1 = hvx_vec_mul_f32_f32(Q6_V_hi_W(vf), v_gate);
            vg2 = hvx_vec_add_f32_f32(vg2, hvx_vec_mul_f32_f32(g0, g0));
            vg2 = hvx_vec_add_f32_f32(vg2, hvx_vec_mul_f32_f32(g1, g1));
            vgd[v] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(g0), q4_clamp_f16_vec(g1));
        }
        const HVX_Vector v_ig = hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vg2), v_inv_e), v_eps));

        HVX_Vector * vnd = (HVX_Vector *) nd;
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair gf = hvx_vec_f16_to_f32(vgd[v]);
            const HVX_Vector n0 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(gf), v_ig), vwc[2u * v + 0u]));
            const HVX_Vector n1 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(gf), v_ig), vwc[2u * v + 1u]));
            vnd[v] = hvx_vec_f32_to_f16(n0, n1);
        }

        dma_queue_push(dq, dma_make_data(st->dst_gated_addr + (uint64_t) task * emb_bytes, gd), emb_bytes, emb_bytes, emb_bytes, 1u);
        dma_queue_push(dq, dma_make_data(st->dst_norm_addr  + (uint64_t) task * emb_bytes, nd), emb_bytes, emb_bytes, emb_bytes, 1u);
        dma_queue_flush(dq);
    }
}

typedef struct {
    const float *           vtcm_conv_w;
    uint8_t *               vtcm_work;
    const q4_state_layout * sl;
    uint64_t                state_addr;
    uint64_t                conv_st_addr;
    uint64_t                src_gated_addr;
    uint64_t                src_norm_addr;
    uint64_t                res_hc_addr;
    uint32_t                T;
    uint32_t                seq_id;
    bool                    snap_enable;
    uint32_t                snap_ring_idx;
} q4_ple_conv_ctx;

static inline void q4_gdn_deinterleave_4f32_hvx(
        float * restrict w0,
        float * restrict w1,
        float * restrict w2,
        float * restrict w3,
        const float * restrict src,
        uint32_t ch_per_w) {
    const HVX_Vector * vs = (const HVX_Vector *) src;
    HVX_Vector *       v0 = (HVX_Vector *) w0;
    HVX_Vector *       v1 = (HVX_Vector *) w1;
    HVX_Vector *       v2 = (HVX_Vector *) w2;
    HVX_Vector *       v3 = (HVX_Vector *) w3;
    const uint32_t     nv = ch_per_w >> 5;
    for (uint32_t i = 0u; i < nv; ++i) {
        const HVX_VectorPair p0 = Q6_W_vdeal_VVR(vs[4u * i + 1u], vs[4u * i + 0u], -4);
        const HVX_VectorPair p1 = Q6_W_vdeal_VVR(vs[4u * i + 3u], vs[4u * i + 2u], -4);
        const HVX_VectorPair e  = Q6_W_vdeal_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -4);
        const HVX_VectorPair o  = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -4);
        v0[i] = Q6_V_lo_W(e);
        v2[i] = Q6_V_hi_W(e);
        v1[i] = Q6_V_lo_W(o);
        v3[i] = Q6_V_hi_W(o);
    }
}

static inline void q4_gdn_vtcm_copy_vecs(void * dst, const void * src, size_t nbytes) {
    HVX_Vector *       vd = (HVX_Vector *) dst;
    const HVX_Vector * vs = (const HVX_Vector *) src;
    const size_t       nv = nbytes >> 7;
    for (size_t i = 0u; i < nv; ++i) {
        vd[i] = vs[i];
    }
}

static inline void q4_gdn_vtcm_f16_to_f32_vecs(float * restrict dst, const __fp16 * restrict src, uint32_t n_elems) {
    const HVX_Vector * vs = (const HVX_Vector *) src;
    HVX_Vector *       vd = (HVX_Vector *) dst;
    const uint32_t     nv = n_elems >> 6;
    for (uint32_t i = 0u; i < nv; ++i) {
        const HVX_VectorPair fp = hvx_vec_f16_to_f32(vs[i]);
        vd[2u * i + 0u] = Q6_V_lo_W(fp);
        vd[2u * i + 1u] = Q6_V_hi_W(fp);
    }
}

#define Q4_PLE_CONV_CHUNK 32u

static void q4_ple_conv_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_ple_conv_ctx * st = (const q4_ple_conv_ctx *) data;
    dma_queue *             dq = th->dma_q;

    const uint32_t ch_per_w  = Q4_HC_DIM / nth; // 1024 channels per worker for nth=8
    const uint32_t ch0       = ith * ch_per_w;
    const size_t   ch_bytes  = (size_t) ch_per_w * sizeof(__fp16);
    const size_t   ch0_bytes = (size_t) ch0 * sizeof(__fp16);
    const size_t   hc_bytes  = Q4_HC_DIM * sizeof(__fp16);
    const size_t   w_f32_b   = (size_t) ch_per_w * sizeof(float);

    // Per-worker VTCM (226 KB for nth=8, 8 * 226 KB + 128 KB < 2 MB, fits 4 MB v81):
    //   9 history taps (18 KB) + 4 transposed F32 weight arrays (16 KB) + 3 * 32-tok FP16 chunks (192 KB)
    const size_t hist_b   = (size_t) Q4_PLE_CONV_HIST * ch_bytes;
    const size_t chunk_b  = (size_t) Q4_PLE_CONV_CHUNK * ch_bytes;
    const size_t w_stride = hist_b + 4u * w_f32_b + 3u * chunk_b;
    uint8_t *    base     = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *     hist     = (__fp16 *) base;
    float *      w0       = (float *) (base + hist_b);
    float *      w1       = w0 + ch_per_w;
    float *      w2       = w1 + ch_per_w;
    float *      w3       = w2 + ch_per_w;
    __fp16 *     norm_buf = (__fp16 *) (base + hist_b + 4u * w_f32_b);
    __fp16 *     gate_buf = norm_buf + (size_t) Q4_PLE_CONV_CHUNK * ch_per_w;
    __fp16 *     res_buf  = gate_buf + (size_t) Q4_PLE_CONV_CHUNK * ch_per_w;

    // Transpose [ch_per_w][4] weights into 4 contiguous channel arrays once for unit-stride HVX FMAs
    q4_gdn_deinterleave_4f32_hvx(w0, w1, w2, w3, st->vtcm_conv_w + (size_t) ch0 * Q4_PLE_CONV_KERNEL, ch_per_w);

    // Load 9-tap history in one 2D DMA
    dma_queue_push(dq, dma_make_data(hist, st->conv_st_addr + (uint64_t) ch0_bytes),
                   ch_bytes, hc_bytes, ch_bytes, Q4_PLE_CONV_HIST);
    dma_queue_flush(dq);

    const HVX_Vector * vw0    = (const HVX_Vector *) w0;
    const HVX_Vector * vw1    = (const HVX_Vector *) w1;
    const HVX_Vector * vw2    = (const HVX_Vector *) w2;
    const HVX_Vector * vw3    = (const HVX_Vector *) w3;
    const uint32_t     nvecs  = ch_per_w / 64u;
    uint32_t           h_head = 0u;

    for (uint32_t t0 = 0u; t0 < st->T; t0 += Q4_PLE_CONV_CHUNK) {
        const uint32_t nt       = hex_smin(Q4_PLE_CONV_CHUNK, st->T - t0);
        const uint64_t tok0_off = (uint64_t) t0 * hc_bytes + (uint64_t) ch0_bytes;

        dma_queue_push(dq, dma_make_data(norm_buf, st->src_norm_addr  + tok0_off), ch_bytes, hc_bytes, ch_bytes, nt);
        dma_queue_push(dq, dma_make_data(gate_buf, st->src_gated_addr + tok0_off), ch_bytes, hc_bytes, ch_bytes, nt);
        dma_queue_push(dq, dma_make_data(res_buf,  st->res_hc_addr    + tok0_off), ch_bytes, hc_bytes, ch_bytes, nt);
        dma_queue_flush(dq);

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t t     = t0 + ti;
            const __fp16 * cur_n = norm_buf + (size_t) ti * ch_per_w;
            const __fp16 * cur_g = gate_buf + (size_t) ti * ch_per_w;
            __fp16 *       cur_r = res_buf  + (size_t) ti * ch_per_w;

            // Dilated taps in ring buffer: t-9 (h_head), t-6 (+3), t-3 (+6), t (cur_n)
            const uint32_t idx0 = h_head;
            const uint32_t idx3 = (h_head + 3u >= Q4_PLE_CONV_HIST) ? (h_head + 3u - Q4_PLE_CONV_HIST) : (h_head + 3u);
            const uint32_t idx6 = (h_head + 6u >= Q4_PLE_CONV_HIST) ? (h_head + 6u - Q4_PLE_CONV_HIST) : (h_head + 6u);

            const HVX_Vector * vh0 = (const HVX_Vector *) (hist + (size_t) idx0 * ch_per_w);
            const HVX_Vector * vh3 = (const HVX_Vector *) (hist + (size_t) idx3 * ch_per_w);
            const HVX_Vector * vh6 = (const HVX_Vector *) (hist + (size_t) idx6 * ch_per_w);
            const HVX_Vector * vn  = (const HVX_Vector *) cur_n;
            const HVX_Vector * vg  = (const HVX_Vector *) cur_g;
            HVX_Vector *       vr  = (HVX_Vector *) cur_r;

            const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
            const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
            const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

            #pragma clang loop unroll(disable)
            for (uint32_t v = 0u; v < nvecs; ++v) {
                const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vh0[v]);
                const HVX_VectorPair p3 = hvx_vec_f16_to_f32(vh3[v]);
                const HVX_VectorPair p6 = hvx_vec_f16_to_f32(vh6[v]);
                const HVX_VectorPair pn = hvx_vec_f16_to_f32(vn[v]);

                const uint32_t v0 = 2u * v + 0u;
                const uint32_t v1 = 2u * v + 1u;

                const HVX_Vector acc0 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[v0], Q6_V_lo_W(p0)), hvx_vec_mul_f32_f32(vw1[v0], Q6_V_lo_W(p3))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[v0], Q6_V_lo_W(p6)), hvx_vec_mul_f32_f32(vw3[v0], Q6_V_lo_W(pn))));
                const HVX_Vector acc1 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[v1], Q6_V_hi_W(p0)), hvx_vec_mul_f32_f32(vw1[v1], Q6_V_hi_W(p3))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[v1], Q6_V_hi_W(p6)), hvx_vec_mul_f32_f32(vw3[v1], Q6_V_hi_W(pn))));

                const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(acc0, acc1, v_one, v_max_exp, v_min_exp);
                const HVX_Vector     cv0   = hvx_vec_mul_f32_f32(acc0, Q6_V_lo_W(sig01));
                const HVX_Vector     cv1   = hvx_vec_mul_f32_f32(acc1, Q6_V_hi_W(sig01));

                const HVX_VectorPair pg = hvx_vec_f16_to_f32(vg[v]);
                const HVX_VectorPair pr = hvx_vec_f16_to_f32(vr[v]);

                const HVX_Vector o0 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(hvx_vec_add_f32_f32(Q6_V_lo_W(pr), Q6_V_lo_W(pg)), cv0));
                const HVX_Vector o1 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(hvx_vec_add_f32_f32(Q6_V_hi_W(pr), Q6_V_hi_W(pg)), cv1));
                vr[v] = hvx_vec_f32_to_f16(o0, o1);
            }

            // Overwrite oldest tap with cur_n and advance ring head
            q4_gdn_vtcm_copy_vecs(hist + (size_t) idx0 * ch_per_w, cur_n, ch_bytes);
            h_head = (h_head + 1u == Q4_PLE_CONV_HIST) ? 0u : (h_head + 1u);

            if (st->snap_enable) {
                const uint32_t slot      = (st->snap_ring_idx + t) % Q4_GDN_SNAP_SLOTS;
                const uint64_t snap_base = q4_snap_ple_conv_addr(st->state_addr, st->sl, st->seq_id, slot);
                for (uint32_t h = 0u; h < Q4_PLE_CONV_HIST; ++h) {
                    const uint32_t ridx = (h_head + h >= Q4_PLE_CONV_HIST) ? (h_head + h - Q4_PLE_CONV_HIST) : (h_head + h);
                    dma_queue_push(dq,
                                   dma_make_data(snap_base + (uint64_t) h * hc_bytes + (uint64_t) ch0_bytes,
                                                 hist + (size_t) ridx * ch_per_w),
                                   ch_bytes, ch_bytes, ch_bytes, 1u);
                }
                dma_queue_flush(dq);
            }
        }

        dma_queue_push(dq, dma_make_data(st->res_hc_addr + tok0_off, res_buf), hc_bytes, ch_bytes, ch_bytes, nt);
        dma_queue_flush(dq);
    }

    // Store updated 9-tap history in logical chronological order
    for (uint32_t h = 0u; h < Q4_PLE_CONV_HIST; ++h) {
        const uint32_t ridx = (h_head + h >= Q4_PLE_CONV_HIST) ? (h_head + h - Q4_PLE_CONV_HIST) : (h_head + h);
        dma_queue_push(dq,
                       dma_make_data(st->conv_st_addr + (uint64_t) h * hc_bytes + (uint64_t) ch0_bytes,
                                     hist + (size_t) ridx * ch_per_w),
                       ch_bytes, ch_bytes, ch_bytes, 1u);
    }
    dma_queue_flush(dq);
}

int q4_ple_execute(
        struct htp_context *    ctx,
        const uint64_t *        weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout * sl,
        uint64_t                state_addr,
        uint64_t                ple_in_addr,
        uint64_t                res_hc_addr,
        uint64_t                x_in_addr,
        uint64_t                buf_a_addr,
        uint64_t                buf_b_addr,
        uint64_t                buf_c_addr,
        uint32_t                T,
        uint32_t                seq_id,
        bool                    snap_enable,
        uint32_t                snap_ring_idx,
        bool                    use_fp16_hmx) {
    if (T == 0u || !lw->has_ple) {
        return HTP_STATUS_OK;
    }

    // 1. Project ple_in [T, 2048] -> ple_key [T, 8192] (buf_a) and ple_value [T, 2048] (x_in)
    const uint64_t ple_key_addr = buf_a_addr;
    const uint64_t ple_val_addr = x_in_addr;

    int rc = q4_linear_desc(ctx, weights_addrs, &lw->ple_key, ple_in_addr, ple_key_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }
    rc = q4_linear_desc(ctx, weights_addrs, &lw->ple_value, ple_in_addr, ple_val_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    const size_t nw_bytes = Q4_HC_DIM * sizeof(float);
    float * vtcm_nk = (float *) ctx->vtcm_base;
    float * vtcm_nq = (float *) (ctx->vtcm_base + 1u * nw_bytes);
    float * vtcm_nc = (float *) (ctx->vtcm_base + 2u * nw_bytes);

    dma_queue * dq = ctx->dma[0];
    dma_sync_read(dq, vtcm_nk, weights_addrs[lw->ple_norm_key.slab_idx]   + lw->ple_norm_key.off,   nw_bytes);
    dma_sync_read(dq, vtcm_nq, weights_addrs[lw->ple_norm_query.slab_idx] + lw->ple_norm_query.off, nw_bytes);
    dma_sync_read(dq, vtcm_nc, weights_addrs[lw->ple_norm_conv.slab_idx]  + lw->ple_norm_conv.off,  nw_bytes);

    // gated [nt, 8192] FP16 lives in buf_b; derive max_chunk from actual buf_b capacity (buf_c_off - buf_b_off)
    const uint32_t max_chunk = (buf_c_addr > buf_b_addr)
        ? (uint32_t) ((buf_c_addr - buf_b_addr) / (Q4_HC_DIM * sizeof(__fp16)))
        : 0u;
    if (max_chunk == 0u) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    const uint64_t conv_st_addr = state_addr + sl->ple_conv_base_off + (uint64_t) seq_id * sl->ple_conv_seq_bytes;

    for (uint32_t t0 = 0u; t0 < T; t0 += max_chunk) {
        const uint32_t nt       = hex_smin(max_chunk, T - t0);
        const uint64_t gated_a  = buf_b_addr;
        const uint64_t normed_a = buf_c_addr;

        q4_ple_gate_ctx gst = {
            .vtcm_norm_key   = vtcm_nk,
            .vtcm_norm_query = vtcm_nq,
            .vtcm_norm_conv  = vtcm_nc,
            .vtcm_work       = ctx->vtcm_base + 3u * nw_bytes,
            .ple_key_addr    = ple_key_addr + (uint64_t) t0 * Q4_HC_DIM * sizeof(__fp16),
            .ple_val_addr    = ple_val_addr + (uint64_t) t0 * Q4_N_EMBD * sizeof(__fp16),
            .res_hc_addr     = res_hc_addr  + (uint64_t) t0 * Q4_HC_DIM * sizeof(__fp16),
            .dst_gated_addr  = gated_a,
            .dst_norm_addr   = normed_a,
            .T               = nt,
        };
        q4_spmd_dispatch(ctx->spmd, q4_ple_gate_worker, &gst, hex_smin(Q4_N_WORKERS, nt * Q4_HC_MULT));

        // Load ple_conv1d [8192, 4] F32 (or F16 converted to F32)
        const size_t cw_f32_bytes = Q4_HC_DIM * Q4_PLE_CONV_KERNEL * sizeof(float);
        float *      vtcm_cw      = (float *) ctx->vtcm_base;
        if (lw->ple_conv1d.type == HTP_TYPE_F16) {
            __fp16 * tmp_h = (__fp16 *) (ctx->vtcm_base + cw_f32_bytes);
            dma_sync_read(dq, tmp_h, weights_addrs[lw->ple_conv1d.slab_idx] + lw->ple_conv1d.off,
                          Q4_HC_DIM * Q4_PLE_CONV_KERNEL * sizeof(__fp16));
            q4_gdn_vtcm_f16_to_f32_vecs(vtcm_cw, tmp_h, Q4_HC_DIM * Q4_PLE_CONV_KERNEL);
        } else {
            dma_sync_read(dq, vtcm_cw, weights_addrs[lw->ple_conv1d.slab_idx] + lw->ple_conv1d.off, cw_f32_bytes);
        }

        q4_ple_conv_ctx cst = {
            .vtcm_conv_w    = vtcm_cw,
            .vtcm_work      = ctx->vtcm_base + cw_f32_bytes,
            .sl             = sl,
            .state_addr     = state_addr,
            .conv_st_addr   = conv_st_addr,
            .src_gated_addr = gated_a,
            .src_norm_addr  = normed_a,
            .res_hc_addr    = res_hc_addr + (uint64_t) t0 * Q4_HC_DIM * sizeof(__fp16),
            .T              = nt,
            .seq_id         = seq_id,
            .snap_enable    = snap_enable,
            .snap_ring_idx  = snap_ring_idx + t0,
        };
        q4_spmd_dispatch(ctx->spmd, q4_ple_conv_worker, &cst, Q4_N_WORKERS);

        // Reload norm weights for next chunk if T > max_chunk
        if (t0 + nt < T) {
            dma_sync_read(dq, vtcm_nk, weights_addrs[lw->ple_norm_key.slab_idx]   + lw->ple_norm_key.off,   nw_bytes);
            dma_sync_read(dq, vtcm_nq, weights_addrs[lw->ple_norm_query.slab_idx] + lw->ple_norm_query.off, nw_bytes);
            dma_sync_read(dq, vtcm_nc, weights_addrs[lw->ple_norm_conv.slab_idx]  + lw->ple_norm_conv.off,  nw_bytes);
        }
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// GDN: Conv1d + SiLU + L2-norm + Recurrence + Sigmoid-Gated RMSNorm
// ---------------------------------------------------------------------------

typedef struct {
    const float *           vtcm_conv_w;
    uint8_t *               vtcm_work;
    const q4_state_layout * sl;
    uint64_t                state_addr;
    uint64_t                conv_st_addr;
    uint64_t                qkvz_addr;
    uint64_t                conv_out_addr; // [T, 8192] FP16 (when !split_qkv)
    uint64_t                q_norm_addr;   // [T, 2048] FP16 (when split_qkv)
    uint64_t                k_norm_addr;   // [T, 2048] FP16 (when split_qkv)
    uint64_t                v_out_addr;    // [T, 4096] FP16 (when split_qkv)
    uint32_t                gdn_idx;
    uint32_t                T;
    uint32_t                seq_id;
    bool                    snap_enable;
    uint32_t                snap_ring_idx;
    bool                    split_qkv;
} q4_gdn_conv_ctx;

#define Q4_GDN_CONV_CHUNK 64u

static inline HVX_Vector q4_gdn_head128_sumsq_f32(const HVX_Vector * restrict hp) {
    const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hp[0], hp[0]);
    const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hp[1], hp[1]);
    const HVX_Vector     s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    const HVX_Vector     s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector q4_gdn_conv4_silu_vec_f16(
        HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
        HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3) {
    const HVX_VectorPair p0     = Q6_Wqf32_vmpy_VhfVhf(x0, w0);
    const HVX_VectorPair p1     = Q6_Wqf32_vmpy_VhfVhf(x1, w1);
    const HVX_VectorPair p2     = Q6_Wqf32_vmpy_VhfVhf(x2, w2);
    const HVX_VectorPair p3     = Q6_Wqf32_vmpy_VhfVhf(x3, w3);
    const HVX_Vector     acc_lo = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
    const HVX_Vector     acc_hi = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));
    const HVX_Vector     u_f16  = q4_clamp_vhf_finite(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(acc_hi, acc_lo)));
    return hvx_vec_fast_silu_f16(u_f16);
}
#endif

#if __HVX_ARCH__ >= 81
static __attribute__((noinline)) void q4_gdn_conv_silu_all_f16(
        const HVX_Vector * restrict vh0,
        const HVX_Vector * restrict vh1,
        const HVX_Vector * restrict vh2,
        const HVX_Vector * restrict vin,
        const HVX_Vector * restrict vw0,
        const HVX_Vector * restrict vw1,
        const HVX_Vector * restrict vw2,
        const HVX_Vector * restrict vw3,
        __fp16 * restrict           cur_out,
        uint32_t                    out_head_stride_elms,
        uint32_t                    h_per_w) {
    #pragma clang loop unroll(disable)
    for (uint32_t lh = 0u; lh < h_per_w; ++lh) {
        const uint32_t vh   = lh * 2u;
        HVX_Vector *   vout = (HVX_Vector *) (cur_out + (size_t) lh * out_head_stride_elms);
        vout[0] = q4_gdn_conv4_silu_vec_f16(
            vh0[vh + 0u], vh1[vh + 0u], vh2[vh + 0u], vin[vh + 0u],
            vw0[vh + 0u], vw1[vh + 0u], vw2[vh + 0u], vw3[vh + 0u]);
        vout[1] = q4_gdn_conv4_silu_vec_f16(
            vh0[vh + 1u], vh1[vh + 1u], vh2[vh + 1u], vin[vh + 1u],
            vw0[vh + 1u], vw1[vh + 1u], vw2[vh + 1u], vw3[vh + 1u]);
    }
}

static __attribute__((noinline)) void q4_gdn_l2norm_heads_f16(
        __fp16 * restrict cur_out,
        uint32_t          out_head_stride_elms,
        uint32_t          h_per_w,
        HVX_Vector        v_eps) {
    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    uint32_t lh = 0u;
    #pragma clang loop unroll(disable)
    for (; lh + 3u < h_per_w; lh += 4u) {
        HVX_Vector * vo0 = (HVX_Vector *) (cur_out + (size_t) (lh + 0u) * out_head_stride_elms);
        HVX_Vector * vo1 = (HVX_Vector *) (cur_out + (size_t) (lh + 1u) * out_head_stride_elms);
        HVX_Vector * vo2 = (HVX_Vector *) (cur_out + (size_t) (lh + 2u) * out_head_stride_elms);
        HVX_Vector * vo3 = (HVX_Vector *) (cur_out + (size_t) (lh + 3u) * out_head_stride_elms);

        HVX_Vector_x4 sums_x4 = {
            .v = {
                q4_gdn_head128_sumsq_f32(vo0),
                q4_gdn_head128_sumsq_f32(vo1),
                q4_gdn_head128_sumsq_f32(vo2),
                q4_gdn_head128_sumsq_f32(vo3),
            }
        };
        const HVX_Vector     sum4    = hvx_vec_reduce_sum_f32x4(sums_x4);
        const HVX_Vector     scale4  = Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(sum4, v_eps)), f16_max);
        const HVX_Vector     scale_h = hvx_vec_f32_to_f16(scale4, scale4);
        const HVX_Vector     v02     = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
        const HVX_Vector     v13     = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
        const HVX_VectorPair p02     = Q6_W_vdeal_VVR(v02, v02, -4);
        const HVX_VectorPair p13     = Q6_W_vdeal_VVR(v13, v13, -4);
        const HVX_Vector     sh0     = Q6_V_lo_W(p02);
        const HVX_Vector     sh1     = Q6_V_lo_W(p13);
        const HVX_Vector     sh2     = Q6_V_hi_W(p02);
        const HVX_Vector     sh3     = Q6_V_hi_W(p13);

        vo0[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo0[0], sh0));
        vo0[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo0[1], sh0));
        vo1[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo1[0], sh1));
        vo1[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo1[1], sh1));
        vo2[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo2[0], sh2));
        vo2[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo2[1], sh2));
        vo3[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo3[0], sh3));
        vo3[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vo3[1], sh3));
    }
    #pragma clang loop unroll(disable)
    for (; lh < h_per_w; ++lh) {
        HVX_Vector *     vout    = (HVX_Vector *) (cur_out + (size_t) lh * out_head_stride_elms);
        const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(q4_gdn_head128_sumsq_f32(vout));
        const HVX_Vector scale_v = Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(sum_sf, v_eps)), f16_max);
        const HVX_Vector scale_h = hvx_vec_f32_to_f16(scale_v, scale_v);
        vout[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vout[0], scale_h));
        vout[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vout[1], scale_h));
    }
}
#endif

static inline void q4_gdn_conv_compute_token(
        const __fp16 *     tap0,
        const __fp16 *     tap1,
        const __fp16 *     tap2,
        const __fp16 *     tap3,
        __fp16 *           cur_out,
        uint32_t           out_head_stride_elms,
        const HVX_Vector * vw0,
        const HVX_Vector * vw1,
        const HVX_Vector * vw2,
        const HVX_Vector * vw3,
        uint32_t           h_per_w,
        bool               do_l2norm,
        HVX_Vector         v_eps) {
    const HVX_Vector * vh0 = (const HVX_Vector *) tap0;
    const HVX_Vector * vh1 = (const HVX_Vector *) tap1;
    const HVX_Vector * vh2 = (const HVX_Vector *) tap2;
    const HVX_Vector * vin = (const HVX_Vector *) tap3;

#if __HVX_ARCH__ >= 81
    // vw0..vw3 hold pre-packed FP16 tap weights on v81+
    q4_gdn_conv_silu_all_f16(vh0, vh1, vh2, vin, vw0, vw1, vw2, vw3, cur_out, out_head_stride_elms, h_per_w);
    if (do_l2norm) {
        q4_gdn_l2norm_heads_f16(cur_out, out_head_stride_elms, h_per_w, v_eps);
    }
#else
    const HVX_Vector   v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector   v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector   v_min_exp = hvx_vec_splat_f32(-87.0f);

    if (do_l2norm) {
        for (uint32_t lh = 0u; lh < h_per_w; ++lh) {
            const uint32_t c_off = lh * Q4_GDN_HEAD_DIM;
            const uint32_t vh    = c_off / 64u;
            const uint32_t vf    = c_off / 32u;
            HVX_Vector *   vout  = (HVX_Vector *) (cur_out + (size_t) lh * out_head_stride_elms);

            HVX_Vector u0, u1, u2, u3;
            {
                const HVX_VectorPair p0a = hvx_vec_f16_to_f32(vh0[vh + 0u]);
                const HVX_VectorPair p1a = hvx_vec_f16_to_f32(vh1[vh + 0u]);
                const HVX_VectorPair p2a = hvx_vec_f16_to_f32(vh2[vh + 0u]);
                const HVX_VectorPair p3a = hvx_vec_f16_to_f32(vin[vh + 0u]);

                u0 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 0u], Q6_V_lo_W(p0a)), hvx_vec_mul_f32_f32(vw1[vf + 0u], Q6_V_lo_W(p1a))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 0u], Q6_V_lo_W(p2a)), hvx_vec_mul_f32_f32(vw3[vf + 0u], Q6_V_lo_W(p3a))));
                u1 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 1u], Q6_V_hi_W(p0a)), hvx_vec_mul_f32_f32(vw1[vf + 1u], Q6_V_hi_W(p1a))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 1u], Q6_V_hi_W(p2a)), hvx_vec_mul_f32_f32(vw3[vf + 1u], Q6_V_hi_W(p3a))));
            }
            {
                const HVX_VectorPair p0b = hvx_vec_f16_to_f32(vh0[vh + 1u]);
                const HVX_VectorPair p1b = hvx_vec_f16_to_f32(vh1[vh + 1u]);
                const HVX_VectorPair p2b = hvx_vec_f16_to_f32(vh2[vh + 1u]);
                const HVX_VectorPair p3b = hvx_vec_f16_to_f32(vin[vh + 1u]);

                u2 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 2u], Q6_V_lo_W(p0b)), hvx_vec_mul_f32_f32(vw1[vf + 2u], Q6_V_lo_W(p1b))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 2u], Q6_V_lo_W(p2b)), hvx_vec_mul_f32_f32(vw3[vf + 2u], Q6_V_lo_W(p3b))));
                u3 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 3u], Q6_V_hi_W(p0b)), hvx_vec_mul_f32_f32(vw1[vf + 3u], Q6_V_hi_W(p1b))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 3u], Q6_V_hi_W(p2b)), hvx_vec_mul_f32_f32(vw3[vf + 3u], Q6_V_hi_W(p3b))));
            }

            const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(u0, u1, v_one, v_max_exp, v_min_exp);
            const HVX_VectorPair sig23 = hvx_vec_fast_sigmoid_f32_guard_pair(u2, u3, v_one, v_max_exp, v_min_exp);
            HVX_Vector           v0    = hvx_vec_mul_f32_f32(u0, Q6_V_lo_W(sig01));
            HVX_Vector           v1    = hvx_vec_mul_f32_f32(u1, Q6_V_hi_W(sig01));
            HVX_Vector           v2    = hvx_vec_mul_f32_f32(u2, Q6_V_lo_W(sig23));
            HVX_Vector           v3    = hvx_vec_mul_f32_f32(u3, Q6_V_hi_W(sig23));

            const HVX_Vector vsum2 = hvx_vec_add_f32_f32(
                hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v0, v0), hvx_vec_mul_f32_f32(v1, v1)),
                hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v2, v2), hvx_vec_mul_f32_f32(v3, v3)));
            const HVX_Vector v_inv = hvx_vec_rsqrt_f32(
                hvx_vec_add_f32_f32(hvx_vec_reduce_sum_f32(vsum2), v_eps));
            v0 = hvx_vec_mul_f32_f32(v0, v_inv);
            v1 = hvx_vec_mul_f32_f32(v1, v_inv);
            v2 = hvx_vec_mul_f32_f32(v2, v_inv);
            v3 = hvx_vec_mul_f32_f32(v3, v_inv);
            vout[0] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(v0), q4_clamp_f16_vec(v1));
            vout[1] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(v2), q4_clamp_f16_vec(v3));
        }
    } else {
        for (uint32_t lh = 0u; lh < h_per_w; ++lh) {
            const uint32_t c_off = lh * Q4_GDN_HEAD_DIM;
            const uint32_t vh    = c_off / 64u;
            const uint32_t vf    = c_off / 32u;
            HVX_Vector *   vout  = (HVX_Vector *) (cur_out + (size_t) lh * out_head_stride_elms);

            HVX_Vector x0, x1;
            {
                const HVX_VectorPair p0a = hvx_vec_f16_to_f32(vh0[vh + 0u]);
                const HVX_VectorPair p1a = hvx_vec_f16_to_f32(vh1[vh + 0u]);
                const HVX_VectorPair p2a = hvx_vec_f16_to_f32(vh2[vh + 0u]);
                const HVX_VectorPair p3a = hvx_vec_f16_to_f32(vin[vh + 0u]);

                const HVX_Vector u0 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 0u], Q6_V_lo_W(p0a)), hvx_vec_mul_f32_f32(vw1[vf + 0u], Q6_V_lo_W(p1a))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 0u], Q6_V_lo_W(p2a)), hvx_vec_mul_f32_f32(vw3[vf + 0u], Q6_V_lo_W(p3a))));
                const HVX_Vector u1 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 1u], Q6_V_hi_W(p0a)), hvx_vec_mul_f32_f32(vw1[vf + 1u], Q6_V_hi_W(p1a))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 1u], Q6_V_hi_W(p2a)), hvx_vec_mul_f32_f32(vw3[vf + 1u], Q6_V_hi_W(p3a))));
                x0 = hvx_vec_f32_to_f16(q4_clamp_f16_vec(u0), q4_clamp_f16_vec(u1));
            }
            {
                const HVX_VectorPair p0b = hvx_vec_f16_to_f32(vh0[vh + 1u]);
                const HVX_VectorPair p1b = hvx_vec_f16_to_f32(vh1[vh + 1u]);
                const HVX_VectorPair p2b = hvx_vec_f16_to_f32(vh2[vh + 1u]);
                const HVX_VectorPair p3b = hvx_vec_f16_to_f32(vin[vh + 1u]);

                const HVX_Vector u2 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 2u], Q6_V_lo_W(p0b)), hvx_vec_mul_f32_f32(vw1[vf + 2u], Q6_V_lo_W(p1b))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 2u], Q6_V_lo_W(p2b)), hvx_vec_mul_f32_f32(vw3[vf + 2u], Q6_V_lo_W(p3b))));
                const HVX_Vector u3 = hvx_vec_add_f32_f32(
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw0[vf + 3u], Q6_V_hi_W(p0b)), hvx_vec_mul_f32_f32(vw1[vf + 3u], Q6_V_hi_W(p1b))),
                    hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vw2[vf + 3u], Q6_V_hi_W(p2b)), hvx_vec_mul_f32_f32(vw3[vf + 3u], Q6_V_hi_W(p3b))));
                x1 = hvx_vec_f32_to_f16(q4_clamp_f16_vec(u2), q4_clamp_f16_vec(u3));
            }

            const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(x0, x1);
            vout[0] = hvx_vec_mul_f16_f16(x0, Q6_V_lo_W(sig));
            vout[1] = hvx_vec_mul_f16_f16(x1, Q6_V_hi_W(sig));
        }
    }
#endif
}

static inline void q4_gdn_conv_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 snap_enable) {
    const q4_gdn_conv_ctx * st = (const q4_gdn_conv_ctx *) data;
    dma_queue *             dq = th->dma_q;

    // 64 heads of dim 128 = 8192 channels; 8 heads (1024 ch) per worker for nth=8
    const uint32_t ch_per_w  = Q4_GDN_CONV_CH / nth;
    const uint32_t ch0       = ith * ch_per_w;
    const uint32_t h_per_w   = ch_per_w / Q4_GDN_HEAD_DIM;
    const uint32_t h0        = ch0 / Q4_GDN_HEAD_DIM;
    const bool     do_l2norm = (h0 < 32u); // nth=8 => workers 0..3 are wholly Q/K (0..31), 4..7 are wholly V (32..63)
    const size_t   ch_bytes  = (size_t) ch_per_w * sizeof(__fp16);
    const size_t   ch0_bytes = (size_t) ch0 * sizeof(__fp16);
    const size_t   qkvz_row  = Q4_GDN_QKVZ_DIM * sizeof(__fp16);
    const size_t   conv_row  = Q4_GDN_CONV_CH  * sizeof(__fp16);
    const size_t   w_f32_b   = (size_t) ch_per_w * sizeof(float);

    // Pad out_buf head stride by +64 FP16s (128 B) to avoid 16 KB VTCM bank aliasing
    const size_t hist_b      = (size_t) Q4_GDN_CONV_HIST * ch_bytes;
    const size_t chunk_b     = (size_t) Q4_GDN_CONV_CHUNK * ch_bytes;
    const size_t out_chunk_b = chunk_b + (size_t) h_per_w * 128u;
    const size_t w_stride    = hist_b + 4u * w_f32_b + 2u * chunk_b + 2u * out_chunk_b;
    uint8_t *    base        = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *     hist        = (__fp16 *) base;
    float *      w0          = (float *) (base + hist_b);
    float *      w1          = w0 + ch_per_w;
    float *      w2          = w1 + ch_per_w;
    float *      w3          = w2 + ch_per_w;
    __fp16 *     in_buf[2]   = {
        (__fp16 *) (base + hist_b + 4u * w_f32_b + 0u * chunk_b),
        (__fp16 *) (base + hist_b + 4u * w_f32_b + 1u * chunk_b),
    };
    __fp16 *     out_buf[2]  = {
        (__fp16 *) (base + hist_b + 4u * w_f32_b + 2u * chunk_b + 0u * out_chunk_b),
        (__fp16 *) (base + hist_b + 4u * w_f32_b + 2u * chunk_b + 1u * out_chunk_b),
    };

    // Transpose [ch_per_w][4] weights into 4 contiguous channel arrays once for unit-stride HVX FMAs
    q4_gdn_deinterleave_4f32_hvx(w0, w1, w2, w3, st->vtcm_conv_w + (size_t) ch0 * Q4_GDN_D_CONV, ch_per_w);
#if __HVX_ARCH__ >= 81
    // Pack tap weights in-place to FP16 for Wqf32 conv multiplies
    {
        HVX_Vector * const taps[4] = { (HVX_Vector *) w0, (HVX_Vector *) w1, (HVX_Vector *) w2, (HVX_Vector *) w3 };
        const uint32_t     n_vf16  = ch_per_w >> 6;
        for (uint32_t t = 0u; t < 4u; ++t) {
            HVX_Vector * wp = taps[t];
            for (uint32_t v = 0u; v < n_vf16; ++v) {
                wp[v] = hvx_vec_f32_to_f16(wp[2u * v + 0u], wp[2u * v + 1u]);
            }
        }
    }
#endif

    // Load 3-tap history in chronological order
    dma_queue_push(dq, dma_make_data(hist, st->conv_st_addr + (uint64_t) ch0_bytes),
                   ch_bytes, conv_row, ch_bytes, Q4_GDN_CONV_HIST);
    dma_queue_flush(dq);

    const HVX_Vector * vw0   = (const HVX_Vector *) w0;
    const HVX_Vector * vw1   = (const HVX_Vector *) w1;
    const HVX_Vector * vw2   = (const HVX_Vector *) w2;
    const HVX_Vector * vw3   = (const HVX_Vector *) w3;
    const HVX_Vector   v_eps = hvx_vec_splat_f32(Q4_RMS_EPS);

    // When split_qkv is set, write head-major [H][T][128] FP16 for 1D 16 KB bursts into HMX GDN
    const uint64_t head_stride = (uint64_t) st->T * Q4_GDN_HEAD_DIM * sizeof(__fp16);
    uint64_t       dst_base    = st->conv_out_addr + (uint64_t) ch0_bytes;
    size_t         dst_stride  = conv_row;
    if (st->split_qkv) {
        if (ch0 < Q4_GDN_K_DIM) {
            dst_base = st->q_norm_addr + (uint64_t) h0 * head_stride;
        } else if (ch0 < 2u * Q4_GDN_K_DIM) {
            dst_base = st->k_norm_addr + (uint64_t) (h0 - Q4_GDN_K_HEADS) * head_stride;
        } else {
            dst_base = st->v_out_addr + (uint64_t) (h0 - 2u * Q4_GDN_K_HEADS) * head_stride;
        }
    }

    if (!snap_enable) {
        const uint32_t n_wr = st->split_qkv ? h_per_w : 1u;
        uint32_t       pref = 0u;
        for (uint32_t i = 0u; i < 2u && pref < st->T; ++i) {
            const uint32_t nt = hex_smin(Q4_GDN_CONV_CHUNK, st->T - pref);
            dma_queue_push(dq,
                           dma_make_data(in_buf[i], st->qkvz_addr + (uint64_t) pref * qkvz_row + (uint64_t) ch0_bytes),
                           ch_bytes, qkvz_row, ch_bytes, nt);
            pref += nt;
        }

        uint32_t t0   = 0u;
        uint32_t cidx = 0u;
        uint32_t slot = 0u;
        while (t0 < st->T) {
            const uint32_t nt = hex_smin(Q4_GDN_CONV_CHUNK, st->T - t0);

            if (cidx >= 2u) {
                for (uint32_t w = 0u; w < n_wr; ++w) {
                    dma_queue_pop(dq);
                }
            }
            dma_queue_pop(dq);

            const __fp16 * cur_in_chunk  = in_buf[slot];
            __fp16 *       cur_out_chunk = out_buf[slot];
            const uint32_t out_h_stride  = st->split_qkv ? (nt * Q4_GDN_HEAD_DIM + 64u) : Q4_GDN_HEAD_DIM;
            const uint32_t out_t_stride  = st->split_qkv ? Q4_GDN_HEAD_DIM : ch_per_w;

            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const __fp16 * tap0 = (ti >= 3u) ? (cur_in_chunk + (size_t) (ti - 3u) * ch_per_w) : (hist + (size_t) ti        * ch_per_w);
                const __fp16 * tap1 = (ti >= 2u) ? (cur_in_chunk + (size_t) (ti - 2u) * ch_per_w) : (hist + (size_t) (ti + 1u) * ch_per_w);
                const __fp16 * tap2 = (ti >= 1u) ? (cur_in_chunk + (size_t) (ti - 1u) * ch_per_w) : (hist + (size_t) (ti + 2u) * ch_per_w);
                const __fp16 * tap3 = cur_in_chunk + (size_t) ti * ch_per_w;
                q4_gdn_conv_compute_token(
                    tap0, tap1, tap2, tap3,
                    cur_out_chunk + (size_t) ti * out_t_stride,
                    out_h_stride,
                    vw0, vw1, vw2, vw3, h_per_w, do_l2norm, v_eps);
            }

            // Update 3-tap chronological history once per chunk
            if (nt >= Q4_GDN_CONV_HIST) {
                q4_gdn_vtcm_copy_vecs(hist, cur_in_chunk + (size_t) (nt - Q4_GDN_CONV_HIST) * ch_per_w, hist_b);
            } else {
                const uint32_t keep = Q4_GDN_CONV_HIST - nt;
                q4_gdn_vtcm_copy_vecs(hist, hist + (size_t) nt * ch_per_w, (size_t) keep * ch_bytes);
                q4_gdn_vtcm_copy_vecs(hist + (size_t) keep * ch_per_w, cur_in_chunk, (size_t) nt * ch_bytes);
            }

            if (st->split_qkv) {
                const size_t   h_bytes = (size_t) nt * Q4_GDN_HEAD_DIM * sizeof(__fp16);
                const uint64_t t_off   = (uint64_t) t0 * Q4_GDN_HEAD_DIM * sizeof(__fp16);
                for (uint32_t lh = 0u; lh < h_per_w; ++lh) {
                    dma_queue_push(dq,
                                   dma_make_data(dst_base + (uint64_t) lh * head_stride + t_off,
                                                 cur_out_chunk + (size_t) lh * out_h_stride),
                                   h_bytes, h_bytes, h_bytes, 1u);
                }
            } else {
                dma_queue_push(dq,
                               dma_make_data(dst_base + (uint64_t) t0 * dst_stride, cur_out_chunk),
                               dst_stride, ch_bytes, ch_bytes, nt);
            }
            if (pref < st->T) {
                const uint32_t nnt = hex_smin(Q4_GDN_CONV_CHUNK, st->T - pref);
                dma_queue_push(dq,
                               dma_make_data(in_buf[slot], st->qkvz_addr + (uint64_t) pref * qkvz_row + (uint64_t) ch0_bytes),
                               ch_bytes, qkvz_row, ch_bytes, nnt);
                pref += nnt;
            }

            t0   += nt;
            cidx += 1u;
            slot ^= 1u;
        }

        // Store updated 3-tap history in one 2D DMA
        dma_queue_push(dq, dma_make_data(st->conv_st_addr + (uint64_t) ch0_bytes, hist),
                       conv_row, ch_bytes, ch_bytes, Q4_GDN_CONV_HIST);
        dma_queue_flush(dq);
        return;
    }

    uint32_t h_head = 0u;
    for (uint32_t t0 = 0u; t0 < st->T; t0 += Q4_GDN_CONV_CHUNK) {
        const uint32_t nt = hex_smin(Q4_GDN_CONV_CHUNK, st->T - t0);
        dma_queue_push(dq,
                       dma_make_data(in_buf[0], st->qkvz_addr + (uint64_t) t0 * qkvz_row + (uint64_t) ch0_bytes),
                       ch_bytes, qkvz_row, ch_bytes, nt);
        dma_queue_flush(dq);

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t t       = t0 + ti;
            const __fp16 * cur_in  = in_buf[0]  + (size_t) ti * ch_per_w;
            __fp16 *       cur_out = out_buf[0] + (size_t) ti * ch_per_w;

            const uint32_t idx0 = h_head;
            const uint32_t idx1 = (h_head + 1u == Q4_GDN_CONV_HIST) ? 0u : (h_head + 1u);
            const uint32_t idx2 = (h_head + 2u >= Q4_GDN_CONV_HIST) ? (h_head + 2u - Q4_GDN_CONV_HIST) : (h_head + 2u);

            q4_gdn_conv_compute_token(
                hist + (size_t) idx0 * ch_per_w,
                hist + (size_t) idx1 * ch_per_w,
                hist + (size_t) idx2 * ch_per_w,
                cur_in, cur_out, Q4_GDN_HEAD_DIM,
                vw0, vw1, vw2, vw3, h_per_w, do_l2norm, v_eps);

            q4_gdn_vtcm_copy_vecs(hist + (size_t) idx0 * ch_per_w, cur_in, ch_bytes);
            h_head = idx1;

            const uint32_t slot_s    = (st->snap_ring_idx + t) % Q4_GDN_SNAP_SLOTS;
            const uint64_t snap_base = q4_snap_gdn_conv_addr(st->state_addr, st->sl, st->seq_id, slot_s, st->gdn_idx);
            for (uint32_t h = 0u; h < Q4_GDN_CONV_HIST; ++h) {
                const uint32_t ridx = (h_head + h >= Q4_GDN_CONV_HIST) ? (h_head + h - Q4_GDN_CONV_HIST) : (h_head + h);
                dma_queue_push(dq,
                               dma_make_data(snap_base + (uint64_t) h * conv_row + (uint64_t) ch0_bytes,
                                             hist + (size_t) ridx * ch_per_w),
                               ch_bytes, ch_bytes, ch_bytes, 1u);
            }
            dma_queue_flush(dq);
        }

        dma_queue_push(dq,
                       dma_make_data(dst_base + (uint64_t) t0 * dst_stride, out_buf[0]),
                       dst_stride, ch_bytes, ch_bytes, nt);
        dma_queue_flush(dq);
    }

    // Store updated 3-tap history in logical chronological order
    for (uint32_t h = 0u; h < Q4_GDN_CONV_HIST; ++h) {
        const uint32_t ridx = (h_head + h >= Q4_GDN_CONV_HIST) ? (h_head + h - Q4_GDN_CONV_HIST) : (h_head + h);
        dma_queue_push(dq,
                       dma_make_data(st->conv_st_addr + (uint64_t) h * conv_row + (uint64_t) ch0_bytes,
                                     hist + (size_t) ridx * ch_per_w),
                       ch_bytes, ch_bytes, ch_bytes, 1u);
    }
    dma_queue_flush(dq);
}

static void q4_gdn_conv_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_gdn_conv_worker_impl(th, nth, ith, data, false);
}

static void q4_gdn_conv_snap_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_gdn_conv_worker_impl(th, nth, ith, data, true);
}

typedef struct {
    const float *           vtcm_ssm_a;
    const float *           vtcm_dt_bias;
    const float *           vtcm_ssm_norm;
    uint8_t *               vtcm_work;
    const q4_state_layout * sl;
    uint64_t                state_addr;
    uint64_t                ssm_st_addr;
    uint64_t                conv_out_addr;
    uint64_t                qkvz_addr;
    uint64_t                ba_addr;
    uint64_t                out_addr;
    uint32_t                gdn_idx;
    uint32_t                T;
    uint32_t                seq_id;
    bool                    snap_enable;
    uint32_t                snap_ring_idx;
} q4_gdn_rec_ctx;

#define Q4_GDN_REC_CHUNK 64u

static inline HVX_Vector q4_gdn_pack_f32_to_f16_clamped(HVX_Vector v0, HVX_Vector v1) {
    return hvx_vec_f32_to_f16(q4_clamp_f16_vec(v0), q4_clamp_f16_vec(v1));
}

static __attribute__((noinline)) void q4_gdn_dec_upd_row4_f16(
        HVX_Vector * restrict rows,
        HVX_Vector            k0,
        HVX_Vector            k1,
        HVX_Vector            vgate,
        HVX_Vector            vdelta) {
    const HVX_VectorPair pk0     = hvx_vec_f16_to_f32_shuff(k0);
    const HVX_VectorPair pk1     = hvx_vec_f16_to_f32_shuff(k1);
    const HVX_Vector     kf0     = Q6_V_lo_W(pk0);
    const HVX_Vector     kf1     = Q6_V_hi_W(pk0);
    const HVX_Vector     kf2     = Q6_V_lo_W(pk1);
    const HVX_Vector     kf3     = Q6_V_hi_W(pk1);
    const HVX_Vector     max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector     min_f16 = hvx_vec_splat_f32(-65504.0f);

    const HVX_Vector     d8     = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), vdelta, Q6_V_vror_VR(vdelta, 112));
    const HVX_Vector     d16    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), d8,     Q6_V_vror_VR(d8,     96));
    const HVX_Vector     d32    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), d16,    Q6_V_vror_VR(d16,    64));
    const HVX_VectorPair d02_13 = Q6_W_vdeal_VVR(d32, d32, -4);
    const HVX_VectorPair p02    = Q6_W_vdeal_VVR(Q6_V_lo_W(d02_13), Q6_V_lo_W(d02_13), -4);
    const HVX_VectorPair p13    = Q6_W_vdeal_VVR(Q6_V_hi_W(d02_13), Q6_V_hi_W(d02_13), -4);
    const HVX_Vector     sc0    = Q6_V_lo_W(p02);
    const HVX_Vector     sc1    = Q6_V_lo_W(p13);
    const HVX_Vector     sc2    = Q6_V_hi_W(p02);
    const HVX_Vector     sc3    = Q6_V_hi_W(p13);

    #define Q4_GDN_UPD_ROW(idx, sc)                                                                           \
        do {                                                                                                  \
            const HVX_VectorPair pa = hvx_vec_f16_to_f32_shuff(rows[(idx) * 2u + 0u]);                        \
            HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pa), vgate), Q6_Vsf_vmpy_VsfVsf(kf0, sc)); \
            HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pa), vgate), Q6_Vsf_vmpy_VsfVsf(kf1, sc)); \
            o0 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o0));                                \
            o1 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o1));                                \
            rows[(idx) * 2u + 0u] = hvx_vec_f32_to_f16_shuff(o0, o1);                                         \
            const HVX_VectorPair pb = hvx_vec_f16_to_f32_shuff(rows[(idx) * 2u + 1u]);                        \
            HVX_Vector o2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pb), vgate), Q6_Vsf_vmpy_VsfVsf(kf2, sc)); \
            HVX_Vector o3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pb), vgate), Q6_Vsf_vmpy_VsfVsf(kf3, sc)); \
            o2 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o2));                                \
            o3 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o3));                                \
            rows[(idx) * 2u + 1u] = hvx_vec_f32_to_f16_shuff(o2, o3);                                         \
        } while (0)

    Q4_GDN_UPD_ROW(0u, sc0);
    Q4_GDN_UPD_ROW(1u, sc1);
    Q4_GDN_UPD_ROW(2u, sc2);
    Q4_GDN_UPD_ROW(3u, sc3);

    #undef Q4_GDN_UPD_ROW
}

static __attribute__((noinline)) void q4_gdn_dec_step_head_f16(
        __fp16 * restrict       s_work,
        float * restrict        s_row8_f32,
        float * restrict        y_f32,
        const __fp16 * restrict q_t,
        const __fp16 * restrict k_t,
        const __fp16 * restrict v_t,
        uint32_t                g_bits,
        uint32_t                beta_bits) {
    const HVX_Vector vgate  = Q6_V_vsplat_R((int32_t) g_bits);
    const HVX_Vector vbeta  = Q6_V_vsplat_R((int32_t) beta_bits);
    const HVX_Vector vscale = hvx_vec_splat_f32(Q4_GDN_SCALE);

    (void) s_row8_f32;
    const HVX_Vector * const vk_in = (const HVX_Vector *) k_t;
    const HVX_Vector * const vq_in = (const HVX_Vector *) q_t;
    const HVX_Vector * const vv_in = (const HVX_Vector *) v_t;

    const HVX_Vector k0 = vk_in[0];
    const HVX_Vector k1 = vk_in[1];
    const HVX_Vector q0 = vq_in[0];
    const HVX_Vector q1 = vq_in[1];

    HVX_VectorPair pkq = Q6_Wsf_vmpy_VhfVhf(k0, q0);
    pkq                = Q6_Wsf_vmpyacc_WsfVhfVhf(pkq, k1, q1);
    const HVX_Vector vkq = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pkq), Q6_V_hi_W(pkq)));

    HVX_Vector * rows = (HVX_Vector *) s_work;

    #pragma clang loop unroll(disable)
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const HVX_VectorPair pv = hvx_vec_f16_to_f32(vv_in[blk >> 1]);
        HVX_Vector vv_cur       = (blk & 1u) ? Q6_V_hi_W(pv) : Q6_V_lo_W(pv);

        #pragma clang loop unroll(disable)
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t j = (blk << 5) + (sub << 2);

            HVX_VectorPair p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[0], k0), rows[1], k1);
            HVX_Vector     a0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
            HVX_VectorPair p1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[2], k0), rows[3], k1);
            HVX_Vector     a1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
            HVX_VectorPair p2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[4], k0), rows[5], k1);
            HVX_Vector     a2 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
            HVX_VectorPair p3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[6], k0), rows[7], k1);
            HVX_Vector     a3 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p3), Q6_V_hi_W(p3));
            HVX_Vector_x4  acck = { .v = { a0, a1, a2, a3 } };
            const HVX_Vector vsk = hvx_vec_reduce_sum_f32x4(acck);

            HVX_VectorPair b0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[0], q0), rows[1], q1);
            HVX_Vector     c0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(b0), Q6_V_hi_W(b0));
            HVX_VectorPair b1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[2], q0), rows[3], q1);
            HVX_Vector     c1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(b1), Q6_V_hi_W(b1));
            HVX_VectorPair b2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[4], q0), rows[5], q1);
            HVX_Vector     c2 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(b2), Q6_V_hi_W(b2));
            HVX_VectorPair b3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[6], q0), rows[7], q1);
            HVX_Vector     c3 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(b3), Q6_V_hi_W(b3));
            HVX_Vector_x4  accq = { .v = { c0, c1, c2, c3 } };
            const HVX_Vector vsq = hvx_vec_reduce_sum_f32x4(accq);

            const HVX_Vector vdelta = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vv_cur, Q6_Vsf_vmpy_VsfVsf(vgate, vsk)), vbeta);
            const HVX_Vector vattn  = Q6_Vsf_vmpy_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vgate, vsq), Q6_Vsf_vmpy_VsfVsf(vdelta, vkq)), vscale);
            hvx_vec_store_u(y_f32 + j, 4u * sizeof(float), vattn);
            vv_cur = Q6_V_vror_VR(vv_cur, 16);

            q4_gdn_dec_upd_row4_f16(rows, k0, k1, vgate, vdelta);
            rows += 8u;
        }
    }
}

// RMSNorm_128(y_f32, ssm_norm) * sigmoid(z_f16) -> 128 FP16s
static __attribute__((noinline)) void q4_gdn_dec_norm128_sigmoid_head(
        const HVX_Vector * restrict vy,
        const HVX_Vector * restrict vz,
        const HVX_Vector * restrict v_norm,
        HVX_Vector * restrict       vout) {
    const HVX_Vector ys2 = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vy[0], vy[0]), hvx_vec_mul_f32_f32(vy[1], vy[1])),
        hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vy[2], vy[2]), hvx_vec_mul_f32_f32(vy[3], vy[3])));
    const HVX_Vector v_yi = hvx_vec_rsqrt_f32(
        hvx_vec_add_f32_f32(
            hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(ys2), hvx_vec_splat_f32(1.0f / (float) Q4_GDN_HEAD_DIM)),
            hvx_vec_splat_f32(Q4_RMS_EPS)));
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    {
        const HVX_VectorPair zp0   = hvx_vec_f16_to_f32(vz[0]);
        const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(zp0), Q6_V_hi_W(zp0), v_one, v_max_exp, v_min_exp);
        const HVX_Vector     o0    = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vy[0], v_yi), v_norm[0]), Q6_V_lo_W(sig01));
        const HVX_Vector     o1    = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vy[1], v_yi), v_norm[1]), Q6_V_hi_W(sig01));
        vout[0]                    = q4_gdn_pack_f32_to_f16_clamped(o0, o1);
    }

    {
        const HVX_VectorPair zp1   = hvx_vec_f16_to_f32(vz[1]);
        const HVX_VectorPair sig23 = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(zp1), Q6_V_hi_W(zp1), v_one, v_max_exp, v_min_exp);
        const HVX_Vector     o2    = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vy[2], v_yi), v_norm[2]), Q6_V_lo_W(sig23));
        const HVX_Vector     o3    = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vy[3], v_yi), v_norm[3]), Q6_V_hi_W(sig23));
        vout[1]                    = q4_gdn_pack_f32_to_f16_clamped(o2, o3);
    }
}

static __attribute__((noinline)) void q4_gdn_dec_compute_gates_1tok(
        const HVX_Vector * restrict v_ba,
        HVX_Vector                  v_ssm_a,
        HVX_Vector                  v_dt_bias,
        uint32_t * restrict         beta_l1,
        uint32_t * restrict         gate_l1) {
    // buf_ba order: [beta (0..31), alpha (32..63)]
    HVX_Vector v_beta = hvx_vec_sigmoid_f32(v_ba[0]);
    hvx_vmem(beta_l1) = v_beta;

    const HVX_Vector     v_garg = hvx_vec_mul_f32_f32(
        q4_gdn_softplus_f32(hvx_vec_add_f32_f32(v_ba[1], v_dt_bias)),
        v_ssm_a);
    const HVX_Vector     v_n40 = hvx_vec_splat_f32(-40.0f);
    const HVX_VectorPred p_ok  = Q6_Q_vcmp_gt_VsfVsf(v_garg, v_n40);
    const HVX_Vector     v_g   = Q6_V_vmux_QVV(p_ok, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(v_garg, v_n40)), Q6_V_vzero());
    hvx_vmem(gate_l1) = v_g;
}

static inline void q4_gdn_rec_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 snap_enable) {
    const q4_gdn_rec_ctx * st = (const q4_gdn_rec_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const uint32_t heads_per_w = Q4_GDN_V_HEADS / nth; // 4 heads/worker
    const uint32_t h_start     = ith * heads_per_w;
    const uint32_t h_end       = hex_smin(h_start + heads_per_w, Q4_GDN_V_HEADS);
    if (h_start >= h_end) {
        return;
    }
    const uint32_t n_h = h_end - h_start;

    const size_t s_f16_bytes  = Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * sizeof(__fp16); // 32 KB
    const size_t row8_bytes   = 8u * Q4_GDN_HEAD_DIM * sizeof(float);               // 4 KB
    const size_t head_f16_b   = Q4_GDN_HEAD_DIM * sizeof(__fp16);                   // 256 B
    const size_t ba_bytes     = Q4_GDN_BA_DIM * sizeof(float);                      // 256 B
    const size_t conv_row     = Q4_GDN_CONV_CH  * sizeof(__fp16);
    const size_t qkvz_row     = Q4_GDN_QKVZ_DIM * sizeof(__fp16);
    const size_t out_row      = Q4_GDN_D_INNER  * sizeof(__fp16);

    const HVX_Vector   v_ssm_a   = *(const HVX_Vector *) st->vtcm_ssm_a;
    const HVX_Vector   v_dt_bias = *(const HVX_Vector *) st->vtcm_dt_bias;
    const HVX_Vector * v_norm    = (const HVX_Vector *)  st->vtcm_ssm_norm;

    const uint32_t hk_start = h_start & (Q4_GDN_K_HEADS - 1u);
    const bool     k_contig = (hk_start + n_h <= Q4_GDN_K_HEADS);

    float y_f32[Q4_GDN_HEAD_DIM] __attribute__((aligned(128)));

    // Fast path for decode and MTP verify (T <= 32, contiguous K heads, <= 4 heads/worker)
    if (st->T <= 32u && k_contig && n_h <= 4u) {
        const size_t batch_row_b  = (size_t) n_h * head_f16_b;
        const size_t batch_buf_b  = hex_align_up((size_t) st->T * batch_row_b, 128u);
        const size_t ba_buf_b     = hex_align_up((size_t) st->T * ba_bytes, 128u);
        // 3x 32 KB S_f16 + 4 KB s_row8_f32 + 5x batch_buf + ba_buf (<= 268 KB/worker)
        const size_t w_stride     = 3u * s_f16_bytes + row8_bytes + 5u * batch_buf_b + ba_buf_b;

        uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
        __fp16 *  S_f16[3]   = {
            (__fp16 *) (base + 0u * s_f16_bytes),
            (__fp16 *) (base + 1u * s_f16_bytes),
            (__fp16 *) (base + 2u * s_f16_bytes),
        };
        float *   s_row8_f32 = (float *)  (base + 3u * s_f16_bytes);
        __fp16 *  q_all      = (__fp16 *) (base + 3u * s_f16_bytes + row8_bytes);
        __fp16 *  k_all      = (__fp16 *) ((uint8_t *) q_all + batch_buf_b);
        __fp16 *  v_all      = (__fp16 *) ((uint8_t *) k_all + batch_buf_b);
        __fp16 *  z_all      = (__fp16 *) ((uint8_t *) v_all + batch_buf_b);
        __fp16 *  out_all    = (__fp16 *) ((uint8_t *) z_all + batch_buf_b);
        float *   ba_all     = (float *)  ((uint8_t *) out_all + batch_buf_b);

        // Fetch all n_h heads of q/k/v/z + ba in 5 batched 2D DMAs, overlapped with initial S_f16 fetch
        dma_queue_push(dq, dma_make_data(q_all,  st->conv_out_addr + (uint64_t) (hk_start * Q4_GDN_HEAD_DIM) * sizeof(__fp16)),         batch_row_b, conv_row, batch_row_b, st->T);
        dma_queue_push(dq, dma_make_data(k_all,  st->conv_out_addr + (uint64_t) (2048u + hk_start * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), batch_row_b, conv_row, batch_row_b, st->T);
        dma_queue_push(dq, dma_make_data(v_all,  st->conv_out_addr + (uint64_t) (4096u + h_start  * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), batch_row_b, conv_row, batch_row_b, st->T);
        dma_queue_push(dq, dma_make_data(z_all,  st->qkvz_addr     + (uint64_t) (8192u + h_start  * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), batch_row_b, qkvz_row, batch_row_b, st->T);
        dma_queue_push(dq, dma_make_data(ba_all, st->ba_addr),                                                                          ba_bytes,    ba_bytes, ba_bytes,    st->T);

        const uint64_t s_ddr0 = st->ssm_st_addr + (uint64_t) h_start * s_f16_bytes;
        dma_queue_push(dq, dma_make_data(S_f16[0], s_ddr0), s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
        if (!snap_enable && n_h > 1u) {
            dma_queue_push(dq, dma_make_data(S_f16[1], s_ddr0 + s_f16_bytes), s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
        }

        // Wait for q/k/v/z/ba inputs and precompute per-head gates on L1D stack while S_f16[0] finishes
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        uint32_t beta_h[4][32];
        uint32_t gate_h[4][32];
        uint32_t tmp_b[32] __attribute__((aligned(128)));
        uint32_t tmp_g[32] __attribute__((aligned(128)));
        for (uint32_t t = 0u; t < st->T; ++t) {
            q4_gdn_dec_compute_gates_1tok((const HVX_Vector *) (ba_all + (size_t) t * Q4_GDN_BA_DIM),
                                          v_ssm_a, v_dt_bias, tmp_b, tmp_g);
            for (uint32_t lh = 0u; lh < n_h; ++lh) {
                beta_h[lh][t] = tmp_b[h_start + lh];
                gate_h[lh][t] = tmp_g[h_start + lh];
            }
        }

        const size_t tok_h_stride = (size_t) n_h * Q4_GDN_HEAD_DIM;

        if (!snap_enable) {
            // 3-slot pipeline: overlaps next-head read and previous-head writeback with current-head compute
            for (uint32_t lh = 0u; lh < n_h; ++lh) {
                const uint32_t cur_slot = lh % 3u;
                const uint64_t s_ddr    = s_ddr0 + (uint64_t) lh * s_f16_bytes;
                __fp16 * const s_cur    = S_f16[cur_slot];

                dma_queue_pop(dq); // S_rd(lh)

                for (uint32_t t = 0u; t < st->T; ++t) {
                    const size_t off = (size_t) t * tok_h_stride + (size_t) lh * Q4_GDN_HEAD_DIM;
                    q4_gdn_dec_step_head_f16(s_cur, s_row8_f32, y_f32,
                                             q_all + off, k_all + off, v_all + off,
                                             gate_h[lh][t], beta_h[lh][t]);
                    q4_gdn_dec_norm128_sigmoid_head((const HVX_Vector *) y_f32,
                                                    (const HVX_Vector *) (z_all + off),
                                                    v_norm,
                                                    (HVX_Vector *) (out_all + off));
                }

                if (lh >= 1u) {
                    dma_queue_pop(dq); // S_wr(lh - 1), freeing S_f16[(lh - 1) % 3]
                }
                dma_queue_push(dq, dma_make_data(s_ddr, s_cur), s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                if (lh + 2u < n_h) {
                    const uint32_t pf_slot = (lh + 2u) % 3u;
                    dma_queue_push(dq, dma_make_data(S_f16[pf_slot], s_ddr0 + (uint64_t) (lh + 2u) * s_f16_bytes),
                                   s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                }
            }
        } else {
            // 2-slot ping-pong with per-token FP16 rollback snapshots
            uint32_t prev_writes = 0u;
            for (uint32_t lh = 0u; lh < n_h; ++lh) {
                const uint32_t hv       = h_start + lh;
                const uint32_t cur_slot = lh & 1u;
                const uint64_t s_ddr    = s_ddr0 + (uint64_t) lh * s_f16_bytes;
                __fp16 * const s_cur    = S_f16[cur_slot];

                dma_queue_pop(dq); // S_rd(lh)

                for (uint32_t t = 0u; t + 1u < st->T; ++t) {
                    const size_t off = (size_t) t * tok_h_stride + (size_t) lh * Q4_GDN_HEAD_DIM;
                    q4_gdn_dec_step_head_f16(s_cur, s_row8_f32, y_f32,
                                             q_all + off, k_all + off, v_all + off,
                                             gate_h[lh][t], beta_h[lh][t]);
                    q4_gdn_dec_norm128_sigmoid_head((const HVX_Vector *) y_f32,
                                                    (const HVX_Vector *) (z_all + off),
                                                    v_norm,
                                                    (HVX_Vector *) (out_all + off));

                    const uint32_t sslot     = (st->snap_ring_idx + t) % Q4_GDN_SNAP_SLOTS;
                    const uint64_t snap_base = q4_snap_gdn_ssm_addr(st->state_addr, st->sl, st->seq_id, sslot, st->gdn_idx);
                    dma_queue_push(dq, dma_make_data(snap_base + (uint64_t) hv * s_f16_bytes, s_cur),
                                   s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                    while (prev_writes > 0u) {
                        dma_queue_pop(dq);
                        --prev_writes;
                    }
                    dma_queue_pop(dq); // wait for snap(lh, t) before token t+1 modifies s_cur
                }

                // Last token: overlap next head read into alternate slot
                while (prev_writes > 0u) {
                    dma_queue_pop(dq);
                    --prev_writes;
                }
                if (lh + 1u < n_h) {
                    dma_queue_push(dq, dma_make_data(S_f16[cur_slot ^ 1u], s_ddr0 + (uint64_t) (lh + 1u) * s_f16_bytes),
                                   s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                }

                const uint32_t t_last = st->T - 1u;
                const size_t   off_l  = (size_t) t_last * tok_h_stride + (size_t) lh * Q4_GDN_HEAD_DIM;
                q4_gdn_dec_step_head_f16(s_cur, s_row8_f32, y_f32,
                                         q_all + off_l, k_all + off_l, v_all + off_l,
                                         gate_h[lh][t_last], beta_h[lh][t_last]);
                q4_gdn_dec_norm128_sigmoid_head((const HVX_Vector *) y_f32,
                                                (const HVX_Vector *) (z_all + off_l),
                                                v_norm,
                                                (HVX_Vector *) (out_all + off_l));

                const uint32_t sslot     = (st->snap_ring_idx + t_last) % Q4_GDN_SNAP_SLOTS;
                const uint64_t snap_base = q4_snap_gdn_ssm_addr(st->state_addr, st->sl, st->seq_id, sslot, st->gdn_idx);
                dma_queue_push(dq, dma_make_data(snap_base + (uint64_t) hv * s_f16_bytes, s_cur),
                               s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                dma_queue_push(dq, dma_make_data(s_ddr, s_cur), s_f16_bytes, s_f16_bytes, s_f16_bytes, 1u);
                prev_writes = 2u;
            }
        }

        // Write all n_h output heads in one batched 2D DMA and drain remaining state writebacks
        dma_queue_push(dq,
                       dma_make_data(st->out_addr + (uint64_t) (h_start * Q4_GDN_HEAD_DIM) * sizeof(__fp16), out_all),
                       out_row, batch_row_b, batch_row_b, st->T);
        dma_queue_flush(dq);
        return;
    }

    // General fallback for T > 32 or non-contiguous head assignment (132 KB/worker)
    const size_t qk_chunk_b = (size_t) Q4_GDN_REC_CHUNK * head_f16_b; // 16 KB
    const size_t ba_chunk_b = (size_t) Q4_GDN_REC_CHUNK * ba_bytes;   // 16 KB
    const size_t w_stride   = s_f16_bytes + row8_bytes + 5u * qk_chunk_b + ba_chunk_b;

    uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  S_f16      = (__fp16 *) base;
    float *   s_row8_f32 = (float *)  (base + s_f16_bytes);
    __fp16 *  q_buf      = (__fp16 *) (base + s_f16_bytes + row8_bytes);
    __fp16 *  k_buf      = q_buf + (size_t) Q4_GDN_REC_CHUNK * Q4_GDN_HEAD_DIM;
    __fp16 *  v_buf      = k_buf + (size_t) Q4_GDN_REC_CHUNK * Q4_GDN_HEAD_DIM;
    __fp16 *  z_buf      = v_buf + (size_t) Q4_GDN_REC_CHUNK * Q4_GDN_HEAD_DIM;
    __fp16 *  out_buf    = z_buf + (size_t) Q4_GDN_REC_CHUNK * Q4_GDN_HEAD_DIM;
    float *   ba_buf     = (float *) (out_buf + (size_t) Q4_GDN_REC_CHUNK * Q4_GDN_HEAD_DIM);

    uint32_t tmp_b[32] __attribute__((aligned(128)));
    uint32_t tmp_g[32] __attribute__((aligned(128)));

    for (uint32_t hv = h_start; hv < h_end; ++hv) {
        const uint32_t hk    = hv & (Q4_GDN_K_HEADS - 1u);
        const uint64_t s_ddr = st->ssm_st_addr + (uint64_t) hv * s_f16_bytes;

        dma_sync_read(dq, S_f16, s_ddr, s_f16_bytes);

        for (uint32_t t0 = 0u; t0 < st->T; t0 += Q4_GDN_REC_CHUNK) {
            const uint32_t nt      = hex_smin(Q4_GDN_REC_CHUNK, st->T - t0);
            const uint64_t conv_t0 = st->conv_out_addr + (uint64_t) t0 * conv_row;
            const uint64_t qkvz_t0 = st->qkvz_addr     + (uint64_t) t0 * qkvz_row;
            const uint64_t ba_t0   = st->ba_addr       + (uint64_t) t0 * ba_bytes;
            const uint64_t out_t0  = st->out_addr      + (uint64_t) t0 * out_row;

            dma_queue_push(dq, dma_make_data(q_buf,  conv_t0 + (uint64_t) (hk * Q4_GDN_HEAD_DIM) * sizeof(__fp16)),         head_f16_b, conv_row, head_f16_b, nt);
            dma_queue_push(dq, dma_make_data(k_buf,  conv_t0 + (uint64_t) (2048u + hk * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), head_f16_b, conv_row, head_f16_b, nt);
            dma_queue_push(dq, dma_make_data(v_buf,  conv_t0 + (uint64_t) (4096u + hv * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), head_f16_b, conv_row, head_f16_b, nt);
            dma_queue_push(dq, dma_make_data(z_buf,  qkvz_t0 + (uint64_t) (8192u + hv * Q4_GDN_HEAD_DIM) * sizeof(__fp16)), head_f16_b, qkvz_row, head_f16_b, nt);
            dma_queue_push(dq, dma_make_data(ba_buf, ba_t0),                                                                ba_bytes,   ba_bytes, ba_bytes,   nt);
            dma_queue_flush(dq);

            for (uint32_t ti = 0u; ti < nt; ++ti) {
                const uint32_t t   = t0 + ti;
                const __fp16 * qt  = q_buf   + (size_t) ti * Q4_GDN_HEAD_DIM;
                const __fp16 * kt  = k_buf   + (size_t) ti * Q4_GDN_HEAD_DIM;
                const __fp16 * vt  = v_buf   + (size_t) ti * Q4_GDN_HEAD_DIM;
                const __fp16 * zt  = z_buf   + (size_t) ti * Q4_GDN_HEAD_DIM;
                __fp16 *       ot  = out_buf + (size_t) ti * Q4_GDN_HEAD_DIM;

                q4_gdn_dec_compute_gates_1tok((const HVX_Vector *) (ba_buf + (size_t) ti * Q4_GDN_BA_DIM),
                                              v_ssm_a, v_dt_bias, tmp_b, tmp_g);

                q4_gdn_dec_step_head_f16(S_f16, s_row8_f32, y_f32, qt, kt, vt, tmp_g[hv], tmp_b[hv]);

                if (snap_enable) {
                    const uint32_t slot      = (st->snap_ring_idx + t) % Q4_GDN_SNAP_SLOTS;
                    const uint64_t snap_base = q4_snap_gdn_ssm_addr(st->state_addr, st->sl, st->seq_id, slot, st->gdn_idx);
                    dma_sync_write(dq, snap_base + (uint64_t) hv * s_f16_bytes, S_f16, s_f16_bytes);
                }

                q4_gdn_dec_norm128_sigmoid_head((const HVX_Vector *) y_f32, (const HVX_Vector *) zt, v_norm, (HVX_Vector *) ot);
            }

            dma_queue_push(dq,
                           dma_make_data(out_t0 + (uint64_t) (hv * Q4_GDN_HEAD_DIM) * sizeof(__fp16), out_buf),
                           out_row, head_f16_b, head_f16_b, nt);
            dma_queue_flush(dq);
        }

        dma_sync_write(dq, s_ddr, S_f16, s_f16_bytes);
    }
}

static void q4_gdn_rec_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_gdn_rec_worker_impl(th, nth, ith, data, false);
}

static void q4_gdn_rec_snap_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_gdn_rec_worker_impl(th, nth, ith, data, true);
}

typedef struct {
    const float * vtcm_ssm_a;
    const float * vtcm_dt_bias;
    uint8_t *     vtcm_work;
    uint64_t      ba_addr;
    uint64_t      beta_addr;
    uint64_t      gate_addr;
    uint32_t      T;
} q4_gdn_gates_ctx;

#define Q4_GDN_GATES_CHUNK 64u

static void q4_gdn_gates_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_gdn_gates_ctx * st = (const q4_gdn_gates_ctx *) data;
    dma_queue *              dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    const size_t ba_row   = Q4_GDN_BA_DIM  * sizeof(float); // 256 B
    const size_t head_row = Q4_GDN_V_HEADS * sizeof(float); // 128 B
    const size_t ba_cb    = (size_t) Q4_GDN_GATES_CHUNK * ba_row;
    const size_t head_cb  = (size_t) Q4_GDN_GATES_CHUNK * head_row;
    const size_t w_stride = 2u * (ba_cb + 2u * head_cb); // 64 KB/worker

    uint8_t * base        = st->vtcm_work + (size_t) ith * w_stride;
    float *   ba_in[2]    = { (float *) base, (float *) (base + ba_cb) };
    float *   beta_out[2] = { (float *) (base + 2u * ba_cb), (float *) (base + 2u * ba_cb + head_cb) };
    float *   gate_out[2] = { (float *) (base + 2u * ba_cb + 2u * head_cb), (float *) (base + 2u * ba_cb + 3u * head_cb) };

    const HVX_Vector v_dt  = *(const HVX_Vector *) st->vtcm_dt_bias;
    const HVX_Vector v_a   = *(const HVX_Vector *) st->vtcm_ssm_a;
    const HVX_Vector v_n40 = hvx_vec_splat_f32(-40.0f);

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t nt = hex_smin(Q4_GDN_GATES_CHUNK, t_end - pref);
        const size_t   ib = (size_t) nt * ba_row;
        dma_queue_push(dq, dma_make_data(st->beta_addr, beta_out[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(st->gate_addr, gate_out[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(ba_in[i], st->ba_addr + (uint64_t) pref * ba_row), ib, ib, ib, 1u);
        pref += nt;
    }

    uint32_t t0   = t_start;
    uint32_t slot = 0u;
    while (t0 < t_end) {
        const uint32_t nt = hex_smin(Q4_GDN_GATES_CHUNK, t_end - t0);
        const size_t   ob = (size_t) nt * head_row;

        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const float * bat = ba_in[slot]    + (size_t) ti * Q4_GDN_BA_DIM;
            float *       bt  = beta_out[slot] + (size_t) ti * Q4_GDN_V_HEADS;
            float *       gt  = gate_out[slot] + (size_t) ti * Q4_GDN_V_HEADS;

            // buf_ba order: [beta (0..31), alpha (32..63)] - all 32 heads in one HVX vector
            *(HVX_Vector *) bt      = hvx_vec_sigmoid_f32(*(const HVX_Vector *) bat);
            const HVX_Vector v_al   = hvx_vec_add_f32_f32(*(const HVX_Vector *) (bat + Q4_GDN_V_HEADS), v_dt);
            const HVX_Vector v_garg = hvx_vec_mul_f32_f32(q4_gdn_softplus_f32(v_al), v_a);
            *(HVX_Vector *) gt      = Q6_Vsf_vmax_VsfVsf(v_garg, v_n40);
        }

        dma_queue_push(dq, dma_make_data(st->beta_addr + (uint64_t) t0 * head_row, beta_out[slot]), ob, ob, ob, 1u);
        dma_queue_push(dq, dma_make_data(st->gate_addr + (uint64_t) t0 * head_row, gate_out[slot]), ob, ob, ob, 1u);
        if (pref < t_end) {
            const uint32_t nnt = hex_smin(Q4_GDN_GATES_CHUNK, t_end - pref);
            const size_t   nib = (size_t) nnt * ba_row;
            dma_queue_push(dq, dma_make_data(ba_in[slot], st->ba_addr + (uint64_t) pref * ba_row), nib, nib, nib, 1u);
            pref += nnt;
        }

        t0   += nt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

typedef struct {
    const float * vtcm_ssm_norm;
    uint8_t *     vtcm_work;
    uint64_t      gdn_out_addr;
    uint64_t      qkvz_addr;
    uint32_t      T;
} q4_gdn_norm_gate_ctx;

#define Q4_GDN_NORM_CHUNK 8u

#if __HVX_ARCH__ >= 81
static __attribute__((noinline)) void q4_gdn_norm_gate_apply4_f16(
        const HVX_Vector * restrict hp,
        const HVX_Vector * restrict hzp,
        HVX_Vector * restrict       hop,
        HVX_Vector                  scale4,
        HVX_Vector                  wh0,
        HVX_Vector                  wh1) {
    const HVX_Vector     scale_h   = hvx_vec_f32_to_f16(scale4, scale4);
    const HVX_Vector     v02       = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
    const HVX_Vector     v13       = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
    const HVX_VectorPair p02       = Q6_W_vdeal_VVR(v02, v02, -4);
    const HVX_VectorPair p13       = Q6_W_vdeal_VVR(v13, v13, -4);
    const HVX_Vector     v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector     v_min_f16 = Q6_Vh_vsplat_R(0xfbff);

    // Stage scale*norm*y first, then multiply by sigmoid(z) in a 1-vec loop to avoid vector spills
    hop[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[0], Q6_V_lo_W(p02)), wh0));
    hop[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[1], Q6_V_lo_W(p02)), wh1));
    hop[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[2], Q6_V_lo_W(p13)), wh0));
    hop[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[3], Q6_V_lo_W(p13)), wh1));
    hop[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[4], Q6_V_hi_W(p02)), wh0));
    hop[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[5], Q6_V_hi_W(p02)), wh1));
    hop[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[6], Q6_V_hi_W(p13)), wh0));
    hop[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[7], Q6_V_hi_W(p13)), wh1));

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 8u; ++i) {
        const HVX_Vector s = hvx_vec_fast_sigmoid_f16(hzp[i]);
        const HVX_Vector o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hop[i], s));
        hop[i]             = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(o, v_max_f16), v_min_f16);
    }
}
#endif

static __attribute__((noinline)) void q4_gdn_norm_gate_chunk_f16(
        const __fp16 * restrict     y_in,
        const __fp16 * restrict     z_in,
        __fp16 * restrict           y_out,
        const HVX_Vector * restrict vw,
        uint32_t                    nt) {
    const HVX_Vector v_inv_d = hvx_vec_splat_f32(1.0f / (float) Q4_GDN_HEAD_DIM);
    const HVX_Vector v_eps   = hvx_vec_splat_f32(Q4_RMS_EPS);
#if __HVX_ARCH__ >= 81
    const HVX_Vector wh0 = hvx_vec_f32_to_f16(vw[0], vw[1]);
    const HVX_Vector wh1 = hvx_vec_f32_to_f16(vw[2], vw[3]);
#endif

    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const HVX_Vector * vyi = (const HVX_Vector *) (y_in  + (size_t) ti * Q4_GDN_D_INNER);
        const HVX_Vector * vz  = (const HVX_Vector *) (z_in  + (size_t) ti * Q4_GDN_D_INNER);
        HVX_Vector *       vyo = (HVX_Vector *)       (y_out + (size_t) ti * Q4_GDN_D_INNER);

#if __HVX_ARCH__ >= 81
        // Batch 8 heads per iter (2x 4-way reduce + 2 interleaved rsqrt_f32)
        #pragma clang loop unroll(disable)
        for (uint32_t hv = 0u; hv < Q4_GDN_V_HEADS; hv += 8u) {
            const HVX_Vector * hp  = vyi + hv * 2u;
            const HVX_Vector * hzp = vz  + hv * 2u;
            HVX_Vector *       hop = vyo + hv * 2u;

            HVX_Vector_x4 sums_a = {
                .v = {
                    q4_gdn_head128_sumsq_f32(hp + 0u),
                    q4_gdn_head128_sumsq_f32(hp + 2u),
                    q4_gdn_head128_sumsq_f32(hp + 4u),
                    q4_gdn_head128_sumsq_f32(hp + 6u),
                }
            };
            HVX_Vector sum4_a = hvx_vec_reduce_sum_f32x4(sums_a);

            HVX_Vector_x4 sums_b = {
                .v = {
                    q4_gdn_head128_sumsq_f32(hp + 8u),
                    q4_gdn_head128_sumsq_f32(hp + 10u),
                    q4_gdn_head128_sumsq_f32(hp + 12u),
                    q4_gdn_head128_sumsq_f32(hp + 14u),
                }
            };
            HVX_Vector sum4_b = hvx_vec_reduce_sum_f32x4(sums_b);

            HVX_Vector mean4_a = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_a, v_inv_d), v_eps));
            HVX_Vector mean4_b = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_b, v_inv_d), v_eps));

            HVX_Vector scale4_a = hvx_vec_rsqrt_f32(mean4_a);
            HVX_Vector scale4_b = hvx_vec_rsqrt_f32(mean4_b);

            q4_gdn_norm_gate_apply4_f16(hp + 0u, hzp + 0u, hop + 0u, scale4_a, wh0, wh1);
            q4_gdn_norm_gate_apply4_f16(hp + 8u, hzp + 8u, hop + 8u, scale4_b, wh0, wh1);
        }
#else
        const HVX_Vector vn0 = vw[0];
        const HVX_Vector vn1 = vw[1];
        const HVX_Vector vn2 = vw[2];
        const HVX_Vector vn3 = vw[3];

        #pragma clang loop unroll(disable)
        for (uint32_t hv = 0u; hv < Q4_GDN_V_HEADS; ++hv) {
            const HVX_Vector * hp  = vyi + hv * 2u;
            HVX_Vector *       ho  = vyo + hv * 2u;
            const HVX_Vector * hz  = vz  + hv * 2u;

            const HVX_VectorPair yp0 = hvx_vec_f16_to_f32(hp[0]);
            const HVX_VectorPair yp1 = hvx_vec_f16_to_f32(hp[1]);
            const HVX_Vector     y0  = Q6_V_lo_W(yp0), y1 = Q6_V_hi_W(yp0);
            const HVX_Vector     y2  = Q6_V_lo_W(yp1), y3 = Q6_V_hi_W(yp1);

            const HVX_Vector ys2 = hvx_vec_add_f32_f32(
                hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(y0, y0), hvx_vec_mul_f32_f32(y1, y1)),
                hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(y2, y2), hvx_vec_mul_f32_f32(y3, y3)));
            const HVX_Vector v_yi = hvx_vec_rsqrt_f32(
                hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(ys2), v_inv_d), v_eps));

            const HVX_VectorPair sz  = hvx_vec_fast_sigmoid_f16_pair(hz[0], hz[1]);
            const HVX_VectorPair zp0 = hvx_vec_f16_to_f32(Q6_V_lo_W(sz));
            const HVX_VectorPair zp1 = hvx_vec_f16_to_f32(Q6_V_hi_W(sz));
            const HVX_Vector o0 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(y0, v_yi), vn0), Q6_V_lo_W(zp0)));
            const HVX_Vector o1 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(y1, v_yi), vn1), Q6_V_hi_W(zp0)));
            const HVX_Vector o2 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(y2, v_yi), vn2), Q6_V_lo_W(zp1)));
            const HVX_Vector o3 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(y3, v_yi), vn3), Q6_V_hi_W(zp1)));

            ho[0] = hvx_vec_f32_to_f16(o0, o1);
            ho[1] = hvx_vec_f32_to_f16(o2, o3);
        }
#endif
    }
}

static void q4_gdn_norm_gate_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_gdn_norm_gate_ctx * st = (const q4_gdn_norm_gate_ctx *) data;
    dma_queue *                  dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    // 2-slot ping-pong: y_in[2] + y_out[2] + z_in[2] = 6 * 64 KB = 384 KB/worker (3.0 MB for 8 workers)
    const size_t out_row  = Q4_GDN_D_INNER  * sizeof(__fp16); // 8192 B
    const size_t qkvz_row = Q4_GDN_QKVZ_DIM * sizeof(__fp16); // 24576 B
    const size_t z_off    = Q4_GDN_CONV_CH  * sizeof(__fp16); // 16384 B
    const size_t chunk_b  = (size_t) Q4_GDN_NORM_CHUNK * out_row; // 64 KB
    const size_t w_stride = 6u * chunk_b;

    uint8_t * base     = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  y_in[2]  = { (__fp16 *) (base + 0u * chunk_b), (__fp16 *) (base + 1u * chunk_b) };
    __fp16 *  y_out[2] = { (__fp16 *) (base + 2u * chunk_b), (__fp16 *) (base + 3u * chunk_b) };
    __fp16 *  z_in[2]  = { (__fp16 *) (base + 4u * chunk_b), (__fp16 *) (base + 5u * chunk_b) };

    const HVX_Vector * vw = (const HVX_Vector *) st->vtcm_ssm_norm;

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t nt = hex_smin(Q4_GDN_NORM_CHUNK, t_end - pref);
        const size_t   yb = (size_t) nt * out_row;
        dma_queue_push(dq, dma_make_data(st->gdn_out_addr, y_out[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(y_in[i], st->gdn_out_addr + (uint64_t) pref * out_row), yb, yb, yb, 1u);
        dma_queue_push(dq, dma_make_data(z_in[i], st->qkvz_addr + (uint64_t) pref * qkvz_row + (uint64_t) z_off),
                       out_row, qkvz_row, out_row, nt);
        pref += nt;
    }

    uint32_t t0   = t_start;
    uint32_t slot = 0u;
    while (t0 < t_end) {
        const uint32_t nt = hex_smin(Q4_GDN_NORM_CHUNK, t_end - t0);
        const size_t   yb = (size_t) nt * out_row;

        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        q4_gdn_norm_gate_chunk_f16(y_in[slot], z_in[slot], y_out[slot], vw, nt);

        dma_queue_push(dq, dma_make_data(st->gdn_out_addr + (uint64_t) t0 * out_row, y_out[slot]), yb, yb, yb, 1u);
        if (pref < t_end) {
            const uint32_t nnt = hex_smin(Q4_GDN_NORM_CHUNK, t_end - pref);
            const size_t   nyb = (size_t) nnt * out_row;
            dma_queue_push(dq, dma_make_data(y_in[slot], st->gdn_out_addr + (uint64_t) pref * out_row), nyb, nyb, nyb, 1u);
            dma_queue_push(dq, dma_make_data(z_in[slot], st->qkvz_addr + (uint64_t) pref * qkvz_row + (uint64_t) z_off),
                           out_row, qkvz_row, out_row, nnt);
            pref += nnt;
        }

        t0   += nt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

int q4_gdn_layer(
        struct htp_context *    ctx,
        const uint64_t *        weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout * sl,
        uint64_t                state_addr,
        uint64_t                x_in_addr,
        uint64_t                inj_addr,
        uint64_t                res_hc_addr,
        uint64_t                buf_a_addr,
        uint64_t                buf_b_addr,
        uint64_t                buf_c_addr,
        uint64_t                buf_s0_addr,
        uint32_t                gdn_idx,
        uint32_t                T,
        uint32_t                seq_id,
        bool                    snap_enable,
        uint32_t                snap_ring_idx,
        bool                    use_fp16_hmx,
        uint64_t                comm_addr,
        uint64_t                comm_slot_bytes,
        uint32_t                n_npu,
        uint32_t                rank,
        uint32_t *              comm_seq) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }

    // 1. attn_qkv_gate (2048 -> 12288) -> buf_a [T, 12288] FP16
    int rc = q4_linear_desc_sharded(ctx, weights_addrs, &lw->attn_qkv_gate, x_in_addr, buf_a_addr, T, false, use_fp16_hmx,
                                    comm_addr, comm_slot_bytes, n_npu, rank, comm_seq);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    // 2. ssm_beta_alpha (2048 -> 64) -> buf_s0 [T, 64] F32
    rc = q4_linear_desc(ctx, weights_addrs, &lw->ssm_beta_alpha, x_in_addr, buf_s0_addr, T, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    // 3. Conv1d (k=4, ch=8192) + SiLU + L2-norm(Q, K) -> buf_c (requires T * 8192 * 2 B; process in chunks <= 512 if needed)
    // buf_b + buf_c are contiguous or separate [max_ubatch, 4096] FP16 each; process in chunks of max_ubatch/2 (512)
    // using buf_c for conv_out [nt, 8192] FP16 (fits in buf_c when nt <= Q4_MAX_UBATCH / 2) and buf_b for y_out [nt, 4096] FP16!
    const uint64_t conv_st_addr = state_addr + sl->conv_base_off + (uint64_t) gdn_idx * sl->conv_layer_bytes + (uint64_t) seq_id * sl->conv_seq_bytes;
    const uint64_t ssm_st_addr  = state_addr + sl->ssm_base_off  + (uint64_t) gdn_idx * sl->ssm_layer_bytes  + (uint64_t) seq_id * sl->ssm_seq_bytes;

    dma_queue * dq = ctx->dma[0];

    if (T >= 32u && !snap_enable && ctx->hmx_enabled) {
        // 3a. Conv1d (k=4, ch=8192) + SiLU + L2-norm(Q, K) -> split Q/K/V in buf_c (T * 8192 * 2 <= 16 MB)
        const uint64_t q_norm_addr = buf_c_addr;
        const uint64_t k_norm_addr = q_norm_addr + (uint64_t) T * Q4_GDN_K_DIM * sizeof(__fp16);
        const uint64_t v_in_addr   = k_norm_addr + (uint64_t) T * Q4_GDN_K_DIM * sizeof(__fp16);

        const size_t cw_bytes = Q4_GDN_CONV_CH * Q4_GDN_D_CONV * sizeof(float);
        float *      vtcm_cw  = (float *) ctx->vtcm_base;
        if (lw->ssm_conv1d.type == HTP_TYPE_F16) {
            __fp16 * tmp_h = (__fp16 *) (ctx->vtcm_base + cw_bytes);
            dma_sync_read(dq, tmp_h, weights_addrs[lw->ssm_conv1d.slab_idx] + lw->ssm_conv1d.off,
                          Q4_GDN_CONV_CH * Q4_GDN_D_CONV * sizeof(__fp16));
            q4_gdn_vtcm_f16_to_f32_vecs(vtcm_cw, tmp_h, Q4_GDN_CONV_CH * Q4_GDN_D_CONV);
        } else {
            dma_sync_read(dq, vtcm_cw, weights_addrs[lw->ssm_conv1d.slab_idx] + lw->ssm_conv1d.off, cw_bytes);
        }

        q4_gdn_conv_ctx cst = {
            .vtcm_conv_w   = vtcm_cw,
            .vtcm_work     = ctx->vtcm_base + cw_bytes,
            .sl            = sl,
            .state_addr    = state_addr,
            .conv_st_addr  = conv_st_addr,
            .qkvz_addr     = buf_a_addr,
            .conv_out_addr = 0u,
            .q_norm_addr   = q_norm_addr,
            .k_norm_addr   = k_norm_addr,
            .v_out_addr    = v_in_addr,
            .gdn_idx       = gdn_idx,
            .T             = T,
            .seq_id        = seq_id,
            .snap_enable   = false,
            .snap_ring_idx = snap_ring_idx,
            .split_qkv     = true,
        };
        q4_spmd_dispatch(ctx->spmd, snap_enable ? q4_gdn_conv_snap_worker : q4_gdn_conv_worker, &cst, Q4_N_WORKERS);

        // 3b. Scalar gates into x_in_addr (dead between ssm_beta_alpha and ssm_out; T * 256 B <= 256 KB << 4 MB)
        const uint64_t beta_addr = x_in_addr;
        const uint64_t gate_addr = beta_addr + (uint64_t) T * Q4_GDN_V_HEADS * sizeof(float);

        float * vtcm_a  = (float *) ctx->vtcm_base;
        float * vtcm_dt = (float *) (ctx->vtcm_base + 128u);
        dma_sync_read(dq, vtcm_a,  weights_addrs[lw->ssm_a.slab_idx]       + lw->ssm_a.off,       Q4_GDN_V_HEADS * sizeof(float));
        dma_sync_read(dq, vtcm_dt, weights_addrs[lw->ssm_dt_bias.slab_idx] + lw->ssm_dt_bias.off, Q4_GDN_V_HEADS * sizeof(float));

        q4_gdn_gates_ctx gst = {
            .vtcm_ssm_a   = vtcm_a,
            .vtcm_dt_bias = vtcm_dt,
            .vtcm_work    = ctx->vtcm_base + 256u,
            .ba_addr      = buf_s0_addr,
            .beta_addr    = beta_addr,
            .gate_addr    = gate_addr,
            .T            = T,
        };
        q4_spmd_dispatch(ctx->spmd, q4_gdn_gates_worker, &gst, Q4_N_WORKERS);

        // 4a. Chunkwise HMX GDN recurrence -> buf_b [T, 4096] FP16 (scaled by 1/sqrt(128))
        rc = q35_stage_gdn_conv_rec(
                ctx, T,
                q_norm_addr, k_norm_addr, v_in_addr,
                gate_addr, beta_addr, ssm_st_addr, buf_b_addr);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        // 4b. Gated RMSNorm with sigmoid(z) in-place in buf_b
        float * vtcm_norm = (float *) ctx->vtcm_base;
        dma_sync_read(dq, vtcm_norm, weights_addrs[lw->ssm_norm.slab_idx] + lw->ssm_norm.off, Q4_GDN_HEAD_DIM * sizeof(float));

        q4_gdn_norm_gate_ctx nst = {
            .vtcm_ssm_norm = vtcm_norm,
            .vtcm_work     = ctx->vtcm_base + 512u,
            .gdn_out_addr  = buf_b_addr,
            .qkvz_addr     = buf_a_addr,
            .T             = T,
        };
        q4_spmd_dispatch(ctx->spmd, q4_gdn_norm_gate_worker, &nst, Q4_N_WORKERS);
    } else {
        const uint32_t max_chunk = Q4_MAX_UBATCH / 2u; // 512 tokens -> 512 * 8192 * 2 = 8 MB

        for (uint32_t t0 = 0u; t0 < T; t0 += max_chunk) {
            const uint32_t nt = hex_smin(max_chunk, T - t0);

            // Load ssm_conv1d [8192, 4] F32
            const size_t cw_bytes = Q4_GDN_CONV_CH * Q4_GDN_D_CONV * sizeof(float);
            float *      vtcm_cw  = (float *) ctx->vtcm_base;
            if (lw->ssm_conv1d.type == HTP_TYPE_F16) {
                __fp16 * tmp_h = (__fp16 *) (ctx->vtcm_base + cw_bytes);
                dma_sync_read(dq, tmp_h, weights_addrs[lw->ssm_conv1d.slab_idx] + lw->ssm_conv1d.off,
                              Q4_GDN_CONV_CH * Q4_GDN_D_CONV * sizeof(__fp16));
                q4_gdn_vtcm_f16_to_f32_vecs(vtcm_cw, tmp_h, Q4_GDN_CONV_CH * Q4_GDN_D_CONV);
            } else {
                dma_sync_read(dq, vtcm_cw, weights_addrs[lw->ssm_conv1d.slab_idx] + lw->ssm_conv1d.off, cw_bytes);
            }

            q4_gdn_conv_ctx cst = {
                .vtcm_conv_w   = vtcm_cw,
                .vtcm_work     = ctx->vtcm_base + cw_bytes,
                .sl            = sl,
                .state_addr    = state_addr,
                .conv_st_addr  = conv_st_addr,
                .qkvz_addr     = buf_a_addr + (uint64_t) t0 * Q4_GDN_QKVZ_DIM * sizeof(__fp16),
                .conv_out_addr = buf_c_addr,
                .q_norm_addr   = 0u,
                .k_norm_addr   = 0u,
                .v_out_addr    = 0u,
                .gdn_idx       = gdn_idx,
                .T             = nt,
                .seq_id        = seq_id,
                .snap_enable   = snap_enable,
                .snap_ring_idx = snap_ring_idx + t0,
                .split_qkv     = false,
            };
            q4_spmd_dispatch(ctx->spmd, snap_enable ? q4_gdn_conv_snap_worker : q4_gdn_conv_worker, &cst, Q4_N_WORKERS);

            // 4. Recurrence + Gated RMSNorm (sigmoid) -> buf_b[t0..t0+nt-1]
            float * vtcm_a    = (float *) ctx->vtcm_base;
            float * vtcm_dt   = (float *) (ctx->vtcm_base + 128u);
            float * vtcm_norm = (float *) (ctx->vtcm_base + 256u);
            dma_sync_read(dq, vtcm_a,    weights_addrs[lw->ssm_a.slab_idx]       + lw->ssm_a.off,       Q4_GDN_V_HEADS  * sizeof(float));
            dma_sync_read(dq, vtcm_dt,   weights_addrs[lw->ssm_dt_bias.slab_idx] + lw->ssm_dt_bias.off, Q4_GDN_V_HEADS  * sizeof(float));
            dma_sync_read(dq, vtcm_norm, weights_addrs[lw->ssm_norm.slab_idx]    + lw->ssm_norm.off,    Q4_GDN_HEAD_DIM * sizeof(float));

            q4_gdn_rec_ctx rst = {
                .vtcm_ssm_a    = vtcm_a,
                .vtcm_dt_bias  = vtcm_dt,
                .vtcm_ssm_norm = vtcm_norm,
                .vtcm_work     = ctx->vtcm_base + 1024u,
                .sl            = sl,
                .state_addr    = state_addr,
                .ssm_st_addr   = ssm_st_addr,
                .conv_out_addr = buf_c_addr,
                .qkvz_addr     = buf_a_addr  + (uint64_t) t0 * Q4_GDN_QKVZ_DIM * sizeof(__fp16),
                .ba_addr       = buf_s0_addr + (uint64_t) t0 * Q4_GDN_BA_DIM   * sizeof(float),
                .out_addr      = buf_b_addr  + (uint64_t) t0 * Q4_GDN_D_INNER  * sizeof(__fp16),
                .gdn_idx       = gdn_idx,
                .T             = nt,
                .seq_id        = seq_id,
                .snap_enable   = snap_enable,
                .snap_ring_idx = snap_ring_idx + t0,
            };
            q4_spmd_dispatch(ctx->spmd, snap_enable ? q4_gdn_rec_snap_worker : q4_gdn_rec_worker, &rst, Q4_N_WORKERS);
        }
    }

    // 5. ssm_out (4096 -> 2048) -> x_in_addr, then hc_combine into res_hc
    rc = q4_linear_desc_sharded(ctx, weights_addrs, &lw->ssm_out, buf_b_addr, x_in_addr, T, false, use_fp16_hmx,
                                comm_addr, comm_slot_bytes, n_npu, rank, comm_seq);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    return q4_hc_combine(ctx, x_in_addr, inj_addr, res_hc_addr, T);
}

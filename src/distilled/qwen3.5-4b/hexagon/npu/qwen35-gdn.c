#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen35-npu.h"
#include "qwen35-prefill-common.h"

#include <HAP_farf.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef q35_fp16_wt_plan_t            q35_gdn_wt_plan_t;
typedef q35_w8a8_wt_plan_t            q35_gdn_w8a8_wt_plan_t;
typedef q35_w8a8_norm_pack_state_t    q35_gdn_w8a8_norm_state_t;
typedef q35_fp16_epilogue_state_t     q35_gdn_out_epilogue_state_t;
typedef q35_w8a8_handoff_norm_state_t q35_gdn_w8a8_handoff_norm_state_t;
#define q35_gdn_init_wt_plan                q35_fp16_init_wt_plan
#define q35_gdn_pack_f32_to_f16_clamped     q35_pack_f32_to_f16_clamped
#define q35_gdn_pack_qf32_to_f16_clamped    q35_pack_qf32_to_f16_clamped
#define q35_gdn_stage_act_scales_to_l1d     q35_stage_act_scales_to_l1d
#define q35_gdn_w8a8_quant_quad_f16_sb_vmax q35_w8a8_quant_quad_f16_sb_vmax
#define q35_gdn_w8a8_zero_quad_tiles        q35_w8a8_zero_quad_tiles
#define q35_gdn_w8a8_init_wt_plan           q35_w8a8_init_wt_plan
#define q35_gdn_w8a8_norm_pack_worker       q35_w8a8_norm_pack_worker
#define q35_gdn_out_epilogue_worker         q35_fp16_epilogue_worker
#define q35_gdn_w8a8_handoff_norm_worker    q35_w8a8_handoff_norm_worker

#define Q35_GDN_K_EMBD              2560u
#define Q35_GDN_K_INNER             4096u
#define Q35_GDN_K_TILES_EMBD        80u
#define Q35_GDN_K_TILES_INNER       128u
#define Q35_GDN_QKV_STEPS           32u
#define Q35_GDN_Z_STEPS             16u
#define Q35_GDN_PROJ_STEP_COLS      256u
#define Q35_GDN_PROJ_STEP_CT        8u
#define Q35_GDN_BA_COLS             32u
#define Q35_GDN_BA_CT               1u
#define Q35_GDN_OUT_STEPS           40u
#define Q35_GDN_OUT_COLS            64u
#define Q35_GDN_OUT_CT              2u
#define Q35_GDN_EMBD_ROW_BYTES      (Q35_GDN_K_EMBD * sizeof(__fp16))
#define Q35_GDN_EMBD_PAIR_BYTES     (2u * Q35_GDN_EMBD_ROW_BYTES)
#define Q35_GDN_EMBD_QUAD_BYTES     (4u * Q35_GDN_EMBD_ROW_BYTES)
#define Q35_GDN_INNER_ROW_BYTES     (Q35_GDN_K_INNER * sizeof(__fp16))
#define Q35_GDN_INNER_PAIR_BYTES    (2u * Q35_GDN_INNER_ROW_BYTES)
#define Q35_GDN_INNER_QUAD_BYTES    (4u * Q35_GDN_INNER_ROW_BYTES)
#define Q35_GDN_QKV_ROW_BYTES       (Q35_GDN_CONV_CHANNELS * sizeof(__fp16))
#define Q35_GDN_Z_ROW_BYTES         (Q35_GDN_D_INNER * sizeof(__fp16))
#define Q35_GDN_BA_ROW_BYTES        (Q35_GDN_N_HEAD_V * sizeof(__fp16))
#define Q35_GDN_ANORM_BYTES         (Q35_GDN_K_EMBD * sizeof(float))
#define Q35_GDN_SNORM_BYTES         (Q35_GDN_D_HEAD * sizeof(float))
#define Q35_GDN_SB_COLS             HTP_MM_HMX_W8A8_KGROUP
#define Q35_GDN_NGROUPS             2u
#define Q35_GDN_W8A8_PROJ_STEP_COLS 128u
#define Q35_GDN_W8A8_PROJ_STEP_CT   4u
#define Q35_GDN_W8A8_QKV_STEPS      64u
#define Q35_GDN_W8A8_Z_STEPS        32u
#define Q35_GDN_W8A8_OUT_STEPS      20u
#define Q35_GDN_W8A8_OUT_COLS       128u
#define Q35_GDN_W8A8_OUT_CT         4u

typedef struct {
    dma_addr_t    cur_h_addr;
    const float * vtcm_anorm;
    __fp16 *      vtcm_act_in;
    uint8_t *     vtcm_scratch;
    uint32_t      n_rows;
    uint32_t      n_row_tiles;
} q35_gdn_norm_pack_state_t;

static inline HVX_Vector q35_gdn_rms_scale_f16_2560(const HVX_Vector * restrict v_src) {
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum_v     = Q6_V_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_VectorPair p  = Q6_Wsf_vmpy_VhfVhf(v_src[i], v_one_f16);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }

    sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
    const HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) Q35_N_EMBD);
    const HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    const HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS));
    return hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
}

static __attribute__((noinline)) void q35_gdn_norm_and_pack_row_pair(
        __fp16 * restrict        act_row_tiles,
        const uint8_t * restrict cur_buf,
        const float * restrict   vtcm_anorm,
        uint32_t                 r1_idx,
        bool                     r0_valid,
        bool                     r1_valid) {
    const HVX_Vector vz = Q6_V_vzero();
    if (!r0_valid) {
        for (uint32_t kt = 0u; kt < Q35_GDN_K_TILES_EMBD; ++kt) {
            HVX_Vector * dst = (HVX_Vector *) (act_row_tiles + (size_t) kt * HTP_MM_HMX_TILE_N_ELMS);
            dst[r1_idx]      = vz;
        }
        return;
    }

    const HVX_Vector * restrict vr0 = (const HVX_Vector *) cur_buf;
    const HVX_Vector * restrict vr1 = r1_valid ? (const HVX_Vector *) (cur_buf + Q35_GDN_EMBD_ROW_BYTES) : vr0;
    const HVX_Vector * restrict vw  = (const HVX_Vector *) vtcm_anorm;

    const HVX_Vector scale0 = q35_gdn_rms_scale_f16_2560(vr0);
    const HVX_Vector scale1 = r1_valid ? q35_gdn_rms_scale_f16_2560(vr1) : vz;

    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_Vector w_lo  = vw[2u * i + 0u];
        const HVX_Vector w_hi  = vw[2u * i + 1u];
        const HVX_Vector ws0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_lo, scale0));
        const HVX_Vector ws0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_hi, scale0));
        const HVX_Vector ws1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_lo, scale1));
        const HVX_Vector ws1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_hi, scale1));

        const HVX_VectorPair p0   = hvx_vec_f16_to_f32(vr0[i]);
        const HVX_Vector     v0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), ws0_0));
        const HVX_Vector     v0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), ws0_1));

        const HVX_VectorPair p1   = hvx_vec_f16_to_f32(vr1[i]);
        const HVX_Vector     v1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), ws1_0));
        const HVX_Vector     v1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), ws1_1));

        HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
        HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);
        dst0[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_0, v1_0);
        dst1[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_1, v1_1);
    }
}

static void q35_gdn_norm_pack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_norm_pack_state_t * st = (const q35_gdn_norm_pack_state_t *) data;
    struct htp_thread_trace *         tr = th->trace;
    dma_queue *                       dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t n_row_tiles = st->n_row_tiles;
    const uint32_t total_pairs = n_row_tiles << 4;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    const uint32_t n_steps = pair_end - pair_start;

    uint8_t * worker_base = st->vtcm_scratch + (size_t) ith * (2u * Q35_GDN_EMBD_PAIR_BYTES);
    uint8_t * dma_slot[2] = {
        worker_base,
        worker_base + Q35_GDN_EMBD_PAIR_BYTES,
    };

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);

    {
        const uint32_t r_p0 = pair_start << 1;
        if (r_p0 < n_rows) {
            const uint32_t fetch0 = (r_p0 + 1u < n_rows) ? 2u : 1u;
            const size_t   bytes0 = (size_t) fetch0 * Q35_GDN_EMBD_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(dma_slot[0], st->cur_h_addr + (uint64_t) r_p0 * Q35_GDN_EMBD_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
        }
        if (n_steps > 1u) {
            const uint32_t r_p1 = (pair_start + 1u) << 1;
            if (r_p1 < n_rows) {
                const uint32_t fetch1 = (r_p1 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes1 = (size_t) fetch1 * Q35_GDN_EMBD_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(dma_slot[1], st->cur_h_addr + (uint64_t) r_p1 * Q35_GDN_EMBD_ROW_BYTES),
                               bytes1, bytes1, bytes1, 1u);
            }
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t pair_idx = pair_start + s;
        const uint32_t row0     = pair_idx << 1;
        const uint32_t row1     = row0 + 1u;
        const bool     r0_valid = (row0 < n_rows);
        const bool     r1_valid = (row1 < n_rows);

        uint8_t * cur_buf = dma_slot[s & 1u];
        if (r0_valid) {
            cur_buf = (uint8_t *) dma_queue_pop(dq).dst;
        }

        const uint32_t rt      = pair_idx >> 4;
        const uint32_t r1_idx  = pair_idx & 15u;
        __fp16 *       act_row = st->vtcm_act_in + (size_t) rt * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_N_ELMS;

        q35_gdn_norm_and_pack_row_pair(act_row, cur_buf, st->vtcm_anorm, r1_idx, r0_valid, r1_valid);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_row0 = (pair_start + next_s) << 1;
            if (next_row0 < n_rows) {
                const uint32_t fetch_next = (next_row0 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes_next = (size_t) fetch_next * Q35_GDN_EMBD_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_buf, st->cur_h_addr + (uint64_t) next_row0 * Q35_GDN_EMBD_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);
}

static __attribute__((noinline)) void q35_gdn_proj256_unpack_rows(
        __fp16 * restrict       vtcm_flat_out,
        const __fp16 * restrict vtcm_hmx_out,
        uint32_t                pair_start,
        uint32_t                pair_end) {
    HVX_Vector * restrict out_vec = (HVX_Vector *) vtcm_flat_out;

    for (uint32_t pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
        const uint32_t rt     = pair_idx >> 4;
        const uint32_t r1_idx = pair_idx & 15u;
        const uint32_t r0     = pair_idx << 1;
        const uint32_t r1     = r0 + 1u;

        const __fp16 * rt_base = vtcm_hmx_out + (size_t) rt * Q35_GDN_PROJ_STEP_CT * HTP_MM_HMX_TILE_N_ELMS;

        #pragma unroll(4)
        for (uint32_t c = 0u; c < 4u; ++c) {
            const HVX_Vector * tile0 = (const HVX_Vector *) (rt_base + (size_t) (2u * c + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            const HVX_Vector * tile1 = (const HVX_Vector *) (rt_base + (size_t) (2u * c + 1u) * HTP_MM_HMX_TILE_N_ELMS);
            const HVX_VectorPair dealt = Q6_W_vdeal_VVR(tile1[r1_idx], tile0[r1_idx], -2);
            out_vec[r0 * 4u + c] = Q6_V_lo_W(dealt);
            out_vec[r1 * 4u + c] = Q6_V_hi_W(dealt);
        }
    }
}

typedef struct {
    const __fp16 * vtcm_hmx_out;
    __fp16 *       vtcm_flat_out;
    uint32_t       n_rows;
} q35_gdn_proj256_unpack_state_t;

static void q35_gdn_proj256_unpack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_proj256_unpack_state_t * st = (const q35_gdn_proj256_unpack_state_t *) data;
    struct htp_thread_trace *              tr = th->trace;

    const uint32_t total_pairs = (st->n_rows + 1u) >> 1;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
    q35_gdn_proj256_unpack_rows(st->vtcm_flat_out, st->vtcm_hmx_out, pair_start, pair_end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
}

static __attribute__((noinline)) void q35_gdn_ba_unpack_rows(
        __fp16 * restrict       vtcm_flat_out,
        const __fp16 * restrict vtcm_hmx_out,
        uint32_t                pair_start,
        uint32_t                pair_end) {
    HVX_Vector * restrict out_vec = (HVX_Vector *) vtcm_flat_out;

    for (uint32_t pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
        const uint32_t     rt     = pair_idx >> 4;
        const uint32_t     r1_idx = pair_idx & 15u;
        const HVX_Vector * tile0  = (const HVX_Vector *) (vtcm_hmx_out + (size_t) rt * HTP_MM_HMX_TILE_N_ELMS);
        out_vec[pair_idx]         = Q6_Vh_vdeal_Vh(tile0[r1_idx]);
    }
}

typedef struct {
    const __fp16 * vtcm_hmx_out;
    __fp16 *       vtcm_flat_out;
    uint32_t       n_rows;
} q35_gdn_ba_unpack_state_t;

static void q35_gdn_ba_unpack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_ba_unpack_state_t * st = (const q35_gdn_ba_unpack_state_t *) data;
    struct htp_thread_trace *         tr = th->trace;

    const uint32_t total_pairs = (st->n_rows + 1u) >> 1;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
    q35_gdn_ba_unpack_rows(st->vtcm_flat_out, st->vtcm_hmx_out, pair_start, pair_end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
}

static void q35_gdn_run_proj256_chunk(
        struct htp_context *      ctx,
        dma_addr_t                w_addr,
        const q35_gdn_wt_plan_t * pw,
        dma_addr_t                dst_chunk_addr,
        size_t                    dst_stride,
        uint64_t                  dst_worker_stride,
        uint32_t                  n_steps,
        uint32_t                  n_rows,
        uint32_t                  n_row_tiles,
        const __fp16 *            vtcm_act_in,
        __fp16 *                  vtcm_scales,
        uint8_t *                 vtcm_work_base) {
    dma_queue * dma = ctx->dma[0];

    const size_t step_col_bytes = Q35_GDN_PROJ_STEP_COLS * sizeof(__fp16);
    const size_t hmx_out_bytes  = (size_t) n_row_tiles * Q35_GDN_PROJ_STEP_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t flat_out_bytes = (size_t) (n_row_tiles << 5) * step_col_bytes;

    size_t   off = 0u;
    __fp16 * vtcm_hmx_out[2];
    __fp16 * vtcm_flat_out[2];
    __fp16 * w_f16[3];
    void *   w_raw[3];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b]  = (__fp16 *) (vtcm_work_base + off); off += hmx_out_bytes;
        vtcm_flat_out[b] = (__fp16 *) (vtcm_work_base + off); off += flat_out_bytes;
    }
    if (pw->needs_dequant) {
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pw->fp16_buf_bytes;
            w_raw[b] = (void *)   (vtcm_work_base + off); off += pw->raw_buf_bytes;
        }
        w_f16[2] = w_f16[0];
        w_raw[2] = w_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pw->fp16_buf_bytes;
            w_raw[b] = (void *) w_f16[b];
        }
    }

    q35_hmx_job_t hmx_job;

    dma_queue_push(dma,
                   dma_make_data(w_raw[0], w_addr),
                   pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
    if (1u < n_steps) {
        dma_queue_push(dma,
                       dma_make_data(w_raw[1], w_addr + pw->step_src_bytes),
                       pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
    }

    uint32_t w_slot      = 0u;
    uint32_t w_next_slot = pw->needs_dequant ? 0u : 2u;

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_w = (void *) dma_queue_pop(dma).dst;
        if (pw->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_f16[w_slot], raw_w, Q35_GDN_PROJ_STEP_COLS, Q35_GDN_K_EMBD, pw->type, pw->div_n_k_tiles);
        }

        if (s == 0u) {
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_in, w_f16[w_slot],
                                  vtcm_scales, n_row_tiles, Q35_GDN_PROJ_STEP_CT, Q35_GDN_K_TILES_EMBD);
            if (2u < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_raw[w_next_slot], w_addr + 2u * pw->step_src_bytes),
                               pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_in, w_f16[w_slot],
                                  vtcm_scales, n_row_tiles, Q35_GDN_PROJ_STEP_CT, Q35_GDN_K_TILES_EMBD);

            if (s >= 2u) {
                dma_queue_pop(dma);
            }

            q35_gdn_proj256_unpack_state_t up_st = {
                .vtcm_hmx_out  = vtcm_hmx_out[prev],
                .vtcm_flat_out = vtcm_flat_out[prev],
                .n_rows        = n_rows,
            };
            q35_spmd_run(ctx, q35_gdn_proj256_unpack_worker, &up_st, Q35_N_HVX);

            const uint32_t col_idx  = (s - 1u) * Q35_GDN_PROJ_STEP_COLS;
            const uint64_t col_base = (dst_worker_stride != 0u)
                ? (dst_chunk_addr + (uint64_t) (col_idx >> 10) * dst_worker_stride + (uint64_t) (col_idx & 1023u) * sizeof(__fp16))
                : (dst_chunk_addr + (uint64_t) (s - 1u) * step_col_bytes);
            dma_queue_push(dma,
                           dma_make_data(col_base, vtcm_flat_out[prev]),
                           dst_stride, step_col_bytes, step_col_bytes, n_rows);

            const uint32_t next_w = s + 2u;
            if (next_w < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_raw[w_next_slot], w_addr + (uint64_t) next_w * pw->step_src_bytes),
                               pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
            }
        }

        w_slot      = pw->needs_dequant ? (cur ^ 1u) : ((w_slot + 1u == 3u) ? 0u : (w_slot + 1u));
        w_next_slot = pw->needs_dequant ? (cur ^ 1u) : ((w_next_slot + 1u == 3u) ? 0u : (w_next_slot + 1u));
    }

    {
        const uint32_t last = (n_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);

        q35_gdn_proj256_unpack_state_t up_st = {
            .vtcm_hmx_out  = vtcm_hmx_out[last],
            .vtcm_flat_out = vtcm_flat_out[last],
            .n_rows        = n_rows,
        };
        q35_spmd_run(ctx, q35_gdn_proj256_unpack_worker, &up_st, Q35_N_HVX);

        const uint32_t last_col = (n_steps - 1u) * Q35_GDN_PROJ_STEP_COLS;
        const uint64_t last_dst = (dst_worker_stride != 0u)
            ? (dst_chunk_addr + (uint64_t) (last_col >> 10) * dst_worker_stride + (uint64_t) (last_col & 1023u) * sizeof(__fp16))
            : (dst_chunk_addr + (uint64_t) (n_steps - 1u) * step_col_bytes);
        dma_queue_push(dma,
                       dma_make_data(last_dst, vtcm_flat_out[last]),
                       dst_stride, step_col_bytes, step_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

static void q35_gdn_run_ba_pair_chunk(
        struct htp_context *      ctx,
        dma_addr_t                w_beta_addr,
        const q35_gdn_wt_plan_t * pb,
        dma_addr_t                dst_beta_addr,
        dma_addr_t                w_alpha_addr,
        const q35_gdn_wt_plan_t * pa,
        dma_addr_t                dst_alpha_addr,
        uint32_t                  n_rows,
        uint32_t                  n_row_tiles,
        const __fp16 *            vtcm_act_in,
        __fp16 *                  vtcm_scales,
        uint8_t *                 vtcm_work_base) {
    dma_queue * dma = ctx->dma[0];

    const size_t hmx_out_bytes  = (size_t) n_row_tiles * HTP_MM_HMX_TILE_SIZE;
    const size_t flat_out_bytes = (size_t) n_row_tiles * HTP_MM_HMX_TILE_SIZE;

    size_t   off = 0u;
    __fp16 * vtcm_hmx_out[2];
    __fp16 * vtcm_flat_out[2];
    __fp16 * w_beta_f16;
    __fp16 * w_alpha_f16;
    void *   w_beta_raw;
    void *   w_alpha_raw;

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b]  = (__fp16 *) (vtcm_work_base + off); off += hmx_out_bytes;
        vtcm_flat_out[b] = (__fp16 *) (vtcm_work_base + off); off += flat_out_bytes;
    }

    w_beta_f16  = (__fp16 *) (vtcm_work_base + off); off += pb->fp16_buf_bytes;
    w_beta_raw  = pb->needs_dequant ? (void *) (vtcm_work_base + off) : (void *) w_beta_f16;
    if (pb->needs_dequant) {
        off += pb->raw_buf_bytes;
    }

    w_alpha_f16 = (__fp16 *) (vtcm_work_base + off); off += pa->fp16_buf_bytes;
    w_alpha_raw = pa->needs_dequant ? (void *) (vtcm_work_base + off) : (void *) w_alpha_f16;

    q35_hmx_job_t hmx_jobs[2];

    dma_queue_push(dma,
                   dma_make_data(w_beta_raw, w_beta_addr),
                   pb->aligned_tile_size, pb->tile_size, pb->tile_size, pb->dma_height);
    dma_queue_push(dma,
                   dma_make_data(w_alpha_raw, w_alpha_addr),
                   pa->aligned_tile_size, pa->tile_size, pa->tile_size, pa->dma_height);

    void * raw_b = (void *) dma_queue_pop(dma).dst;
    if (pb->needs_dequant) {
        q35_hmx_dequant_tiled_weight_chunk(ctx, w_beta_f16, raw_b, Q35_GDN_BA_COLS, Q35_GDN_K_EMBD, pb->type, pb->div_n_k_tiles);
    }
    q35_hmx_submit_matmul(ctx, &hmx_jobs[0], vtcm_hmx_out[0], vtcm_act_in, w_beta_f16,
                          vtcm_scales, n_row_tiles, Q35_GDN_BA_CT, Q35_GDN_K_TILES_EMBD);

    void * raw_a = (void *) dma_queue_pop(dma).dst;
    if (pa->needs_dequant) {
        q35_hmx_dequant_tiled_weight_chunk(ctx, w_alpha_f16, raw_a, Q35_GDN_BA_COLS, Q35_GDN_K_EMBD, pa->type, pa->div_n_k_tiles);
    }

    hmx_queue_pop(ctx->hmx_queue);
    q35_hmx_submit_matmul(ctx, &hmx_jobs[1], vtcm_hmx_out[1], vtcm_act_in, w_alpha_f16,
                          vtcm_scales, n_row_tiles, Q35_GDN_BA_CT, Q35_GDN_K_TILES_EMBD);

    const size_t out_bytes = (size_t) n_rows * Q35_GDN_BA_ROW_BYTES;

    q35_gdn_ba_unpack_state_t ub_st = {
        .vtcm_hmx_out  = vtcm_hmx_out[0],
        .vtcm_flat_out = vtcm_flat_out[0],
        .n_rows        = n_rows,
    };
    q35_spmd_run(ctx, q35_gdn_ba_unpack_worker, &ub_st, Q35_N_HVX);
    dma_queue_push(dma,
                   dma_make_data(dst_beta_addr, vtcm_flat_out[0]),
                   out_bytes, out_bytes, out_bytes, 1u);

    hmx_queue_pop(ctx->hmx_queue);
    dma_queue_pop(dma);

    q35_gdn_ba_unpack_state_t ua_st = {
        .vtcm_hmx_out  = vtcm_hmx_out[1],
        .vtcm_flat_out = vtcm_flat_out[1],
        .n_rows        = n_rows,
    };
    q35_spmd_run(ctx, q35_gdn_ba_unpack_worker, &ua_st, Q35_N_HVX);
    dma_queue_push(dma,
                   dma_make_data(dst_alpha_addr, vtcm_flat_out[1]),
                   out_bytes, out_bytes, out_bytes, 1u);
    dma_queue_pop(dma);
}

static inline size_t q35_gdn_proj_vtcm_req(
        uint32_t                  r_tiles,
        const q35_gdn_wt_plan_t * pqkv,
        const q35_gdn_wt_plan_t * pz,
        const q35_gdn_wt_plan_t * pb,
        const q35_gdn_wt_plan_t * pa) {
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t anorm_bytes  = hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t act_in_bytes = (size_t) r_tiles * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t norm_scratch = (size_t) Q35_N_HVX * 2u * Q35_GDN_EMBD_PAIR_BYTES;

    const size_t proj_out_bufs = 4u * (size_t) r_tiles * Q35_GDN_PROJ_STEP_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t qkv_wt_bytes  = 2u * (pqkv->fp16_buf_bytes + pqkv->raw_buf_bytes);
    const size_t z_wt_bytes    = 2u * (pz->fp16_buf_bytes + pz->raw_buf_bytes);
    const size_t proj256_work  = proj_out_bufs + hex_smax(qkv_wt_bytes, z_wt_bytes);

    const size_t ba_work = 4u * (size_t) r_tiles * HTP_MM_HMX_TILE_SIZE +
                           pb->fp16_buf_bytes + (pb->needs_dequant ? pb->raw_buf_bytes : 0u) +
                           pa->fp16_buf_bytes + (pa->needs_dequant ? pa->raw_buf_bytes : 0u);

    const size_t work_bytes = hex_smax(norm_scratch, hex_smax(proj256_work, ba_work));
    return scales_bytes + anorm_bytes + act_in_bytes + work_bytes;
}

// Fused 2-group lo+hi tile dequant + FP16 pack keeping lo0..3 in registers (no stack lo_qf_buf)
static __attribute__((noinline)) void q35_gdn_w8a8_eval_2g_blk_pack_f16(
        const uint8_t * restrict  p0_lo,
        const uint8_t * restrict  p1_lo,
        const float * restrict    dw0,
        const float * restrict    dw1,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     dst_f16,
        uint32_t                  dst_vec_stride,
        uint32_t                  n_rows_blk) {
    const HVX_Vector sign_80  = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0_lo = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 0u));
    const HVX_Vector v_dw1_lo = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 32u));
    const HVX_Vector v_dw0_hi = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw1 + 0u));
    const HVX_Vector v_dw1_hi = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw1 + 32u));
    const uint8_t *  p0_hi    = p0_lo + 2u * HTP_MM_HMX_TILE_SIZE;
    const uint8_t *  p1_hi    = p1_lo + 2u * HTP_MM_HMX_TILE_SIZE;
    const uint32_t   n_full   = n_rows_blk >> 2;
    const uint32_t   tail     = n_rows_blk & 3u;

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_full; ++q) {
        const uint32_t a0_0 = da0[0];
        const uint32_t a0_1 = da0[1];
        const uint32_t a0_2 = da0[2];
        const uint32_t a0_3 = da0[3];
        const uint32_t a1_0 = da1[0];
        const uint32_t a1_1 = da1[1];
        const uint32_t a1_2 = da1[2];
        const uint32_t a1_3 = da1[3];

        const HVX_VectorPair lo_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_lo, sign_80),
            *(const HVX_Vector *) (p0_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_lo, sign_80),
            *(const HVX_Vector *) (p1_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_0));
        const HVX_VectorPair lo_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_0));
        const HVX_VectorPair lo_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_1));
        const HVX_VectorPair lo_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_1));

        const HVX_Vector lo0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_01)), a0_0), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_01)), a1_0), v_dw1_lo));
        const HVX_Vector lo1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_01)), a0_1), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_01)), a1_1), v_dw1_lo));
        const HVX_Vector lo2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_23)), a0_2), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_23)), a1_2), v_dw1_lo));
        const HVX_Vector lo3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_23)), a0_3), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_23)), a1_3), v_dw1_lo));

        const HVX_VectorPair hi_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_hi, sign_80),
            *(const HVX_Vector *) (p0_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_hi, sign_80),
            *(const HVX_Vector *) (p1_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_0));
        const HVX_VectorPair hi_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_0));
        const HVX_VectorPair hi_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_1));
        const HVX_VectorPair hi_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_01)), a0_0), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_01)), a1_0), v_dw1_hi));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_01)), a0_1), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_01)), a1_1), v_dw1_hi));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_23)), a0_2), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_23)), a1_2), v_dw1_hi));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_23)), a0_3), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_23)), a1_3), v_dw1_hi));

        dst_f16[0u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo0, hi0);
        dst_f16[1u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo1, hi1);
        dst_f16[2u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo2, hi2);
        dst_f16[3u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo3, hi3);

        p0_lo   += 128u;
        p1_lo   += 128u;
        p0_hi   += 128u;
        p1_hi   += 128u;
        da0     += 4u;
        da1     += 4u;
        dst_f16 += 4u * dst_vec_stride;
    }

    if (tail > 0u) {
        const HVX_VectorPair lo_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_lo, sign_80),
            *(const HVX_Vector *) (p0_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_lo, sign_80),
            *(const HVX_Vector *) (p1_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_0));
        const HVX_VectorPair lo_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_0));
        const HVX_VectorPair lo_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_1));
        const HVX_VectorPair lo_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_1));

        const HVX_VectorPair hi_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_hi, sign_80),
            *(const HVX_Vector *) (p0_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_hi, sign_80),
            *(const HVX_Vector *) (p1_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_0));
        const HVX_VectorPair hi_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_0));
        const HVX_VectorPair hi_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_1));
        const HVX_VectorPair hi_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_1));

        const HVX_Vector lo0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_01)), da0[0]), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_01)), da1[0]), v_dw1_lo));
        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_01)), da0[0]), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_01)), da1[0]), v_dw1_hi));
        dst_f16[0u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo0, hi0);

        if (tail > 1u) {
            const HVX_Vector lo1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_01)), da0[1]), v_dw0_lo),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_01)), da1[1]), v_dw1_lo));
            const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_01)), da0[1]), v_dw0_hi),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_01)), da1[1]), v_dw1_hi));
            dst_f16[1u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo1, hi1);
        }
        if (tail > 2u) {
            const HVX_Vector lo2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_23)), da0[2]), v_dw0_lo),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_23)), da1[2]), v_dw1_lo));
            const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_23)), da0[2]), v_dw0_hi),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_23)), da1[2]), v_dw1_hi));
            dst_f16[2u * dst_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(lo2, hi2);
        }
    }
}

static inline void q35_gdn_w8a8_eval_pack_blk_2g(
        const uint8_t * restrict  base_tp0,
        size_t                    group_stride,
        size_t                    row_tile_stride,
        const float * restrict    dw0,
        const float * restrict    dw1,
        const uint32_t * restrict da0_blk,
        const uint32_t * restrict da1_blk,
        HVX_Vector * restrict     dst_f16,
        uint32_t                  dst_vec_stride,
        uint32_t                  r_base,
        uint32_t                  r_end) {
    const uint32_t  n_rows_blk = r_end - r_base;
    const size_t    r0         = r_base >> 6;
    const size_t    rg0        = (r_base & 63u) >> 2;
    const size_t    lane0      = r_base & 31u;
    const uint8_t * p0_lo      = base_tp0 + r0 * row_tile_stride + rg0 * 128u;
    const uint8_t * p1_lo      = p0_lo + group_stride;

    q35_gdn_w8a8_eval_2g_blk_pack_f16(
        p0_lo, p1_lo, dw0, dw1, &da0_blk[lane0], &da1_blk[lane0],
        dst_f16, dst_vec_stride, n_rows_blk);
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    __fp16 *        vtcm_flat_out;
    uint32_t        step_ct;
    uint32_t        row_start;
    uint32_t        row_end;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
} q35_gdn_w8a8_proj_ep_state_t;

static void q35_gdn_w8a8_proj_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q35_gdn_w8a8_proj_ep_state_t * st = (const q35_gdn_w8a8_proj_ep_state_t *) data;
    struct htp_thread_trace *            tr = th->trace;

    const uint32_t n_rows    = st->row_end - st->row_start;
    const uint32_t n_quads   = (n_rows + 3u) >> 2;
    const uint32_t q_first   = (n_quads <= nth) ? ith : ((n_quads * ith) >> 3);
    const uint32_t q_last    = (n_quads <= nth) ? (ith + 1u) : ((n_quads * (ith + 1u)) >> 3);
    const uint32_t r_start   = st->row_start + (q_first << 2);
    const uint32_t r_end     = hex_smin(st->row_end, st->row_start + (q_last << 2));

    if (r_start >= r_end) {
        return;
    }

    const uint32_t step_ct         = st->step_ct;
    const uint32_t n_pairs         = step_ct >> 1;
    const size_t   row_tile_stride = (size_t) step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   group_stride    = (size_t) st->n_rt64 * row_tile_stride;

    uint32_t da_buf[2][32] __attribute__((aligned(128)));

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, r_start);

    for (uint32_t r_base = r_start; r_base < r_end; ) {
        const uint32_t r_blk     = r_base >> 5;
        const uint32_t r_step    = hex_smin(r_end - r_base, 32u - (r_base & 31u));
        const uint32_t r_blk_end = r_base + r_step;
        uint32_t (*da_ptr)[32]   = q35_gdn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, 2u);
        HVX_Vector * dst_row0    = (HVX_Vector *) st->vtcm_flat_out + (size_t) (r_base - st->row_start) * n_pairs;

        #pragma clang loop unroll(disable)
        for (uint32_t cp = 0u; cp < n_pairs; ++cp) {
            const uint32_t ct0 = cp << 1;
            const float *  dw0 = st->vtcm_wt_scales + (size_t) ct0 * 64u;
            const float *  dw1 = dw0 + 64u;
            const size_t   off = (size_t) ct0 * 2u * HTP_MM_HMX_TILE_SIZE;

            q35_gdn_w8a8_eval_pack_blk_2g(
                st->vtcm_hmx_out + off, group_stride, row_tile_stride,
                dw0, dw1, da_ptr[0], da_ptr[1],
                dst_row0 + cp, n_pairs, r_base, r_blk_end);
        }
        r_base = r_blk_end;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, r_start);
}

static __attribute__((noinline)) void q35_gdn_w8a8_ba_eval_pack_blk_2g(
        const uint8_t * restrict  base_tp0,
        size_t                    group_stride,
        size_t                    row_tile_stride,
        const float * restrict    dw0,
        const uint32_t * restrict da0_blk,
        const uint32_t * restrict da1_blk,
        HVX_Vector * restrict     dst_f16_pairs,
        uint32_t                  r_base,
        uint32_t                  r_end) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0_0 = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 0u));
    const HVX_Vector v_dw0_1 = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t r = r_base; r < r_end; r += 4u) {
        const uint32_t valid_rows = (r + 4u <= r_end) ? 4u : (r_end - r);
        const size_t   r0         = r >> 6;
        const size_t   rg         = (r & 63u) >> 2;
        const size_t   lane       = r & 31u;

        const uint32_t * da0    = &da0_blk[lane];
        const uint32_t * da1    = &da1_blk[lane];
        const uint8_t *  tp0_g0 = base_tp0 + r0 * row_tile_stride + rg * 128u;
        const uint8_t *  tp0_g1 = tp0_g0 + group_stride;

        const HVX_VectorPair vp0_i16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp0_g0, sign_80),
            *(const HVX_Vector *) (tp0_g0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair vp0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp0_i16));
        const HVX_VectorPair vp0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp0_i16));

        const HVX_VectorPair vp1_i16 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp0_g1, sign_80),
            *(const HVX_Vector *) (tp0_g1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair vp1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp1_i16));
        const HVX_VectorPair vp1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp1_i16));

        const HVX_Vector v0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_01)), da0[0]), v_dw0_0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_01)), da1[0]), v_dw0_1));
        const HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_01)), da0[1]), v_dw0_0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_01)), da1[1]), v_dw0_1));
        const HVX_Vector v2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_23)), da0[2]), v_dw0_0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_23)), da1[2]), v_dw0_1));
        const HVX_Vector v3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_23)), da0[3]), v_dw0_0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_23)), da1[3]), v_dw0_1));

        // Pack two 32-col rows per 128B vector -> contiguous [2, 32] FP16
        dst_f16_pairs[(lane >> 1) + 0u] = q35_gdn_pack_qf32_to_f16_clamped(v0, v1);
        if (valid_rows > 2u) {
            dst_f16_pairs[(lane >> 1) + 1u] = q35_gdn_pack_qf32_to_f16_clamped(v2, v3);
        }
    }
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    __fp16 *        vtcm_flat_out;
    uint32_t        n_rows;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
} q35_gdn_w8a8_ba_ep_state_t;

static void q35_gdn_w8a8_ba_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_w8a8_ba_ep_state_t * st = (const q35_gdn_w8a8_ba_ep_state_t *) data;
    struct htp_thread_trace *          tr = th->trace;

    const uint32_t n_rows          = st->n_rows;
    const uint32_t n_rblk          = (n_rows + 31u) >> 5;
    const size_t   row_tile_stride = 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   group_stride    = (size_t) st->n_rt64 * row_tile_stride;

    uint32_t da_buf[2][32] __attribute__((aligned(128)));

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, ith);

    for (uint32_t r_blk = ith; r_blk < n_rblk; r_blk += Q35_N_HVX) {
        const uint32_t r_base = r_blk << 5;
        const uint32_t r_end  = (r_base + 32u < n_rows) ? (r_base + 32u) : n_rows;

        uint32_t (*da_ptr)[32] = q35_gdn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + r_base, st->mc_pad, 2u);
        HVX_Vector * dst_pairs = (HVX_Vector *) st->vtcm_flat_out + (size_t) (r_base >> 1);
        q35_gdn_w8a8_ba_eval_pack_blk_2g(
            st->vtcm_hmx_out, group_stride, row_tile_stride,
            st->vtcm_wt_scales, da_ptr[0], da_ptr[1], dst_pairs, r_base, r_end);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, ith);
}

static void q35_gdn_w8a8_run_ba_pair_chunk(
        struct htp_context *           ctx,
        dma_addr_t                     w_beta_addr,
        const q35_gdn_w8a8_wt_plan_t * pb,
        dma_addr_t                     dst_beta_addr,
        dma_addr_t                     w_alpha_addr,
        const q35_gdn_w8a8_wt_plan_t * pa,
        dma_addr_t                     dst_alpha_addr,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const uint8_t *                vtcm_act_u8,
        const float *                  vtcm_act_scales,
        uint8_t *                      vtcm_work_base) {
    dma_queue *    dma            = ctx->dma[0];
    const uint32_t mc_pad         = n_rt64 << 6;
    const size_t   hmx_out_bytes  = (size_t) Q35_GDN_NGROUPS * n_rt64 * Q35_GDN_BA_CT * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   flat_out_bytes = hex_align_up((size_t) mc_pad * Q35_GDN_BA_ROW_BYTES, HTP_MM_HMX_TILE_SIZE);

    size_t    off             = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_flat_out[2];
    uint8_t * w_beta_rescaled;
    void *    w_beta_raw;
    uint8_t * w_alpha_rescaled;
    void *    w_alpha_raw;

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b]  = vtcm_work_base + off; off += hmx_out_bytes;
        vtcm_flat_out[b] = (__fp16 *) (vtcm_work_base + off); off += flat_out_bytes;
    }
    w_beta_rescaled  = vtcm_work_base + off; off += pb->rescaled_buf_bytes;
    w_beta_raw       = (void *) (vtcm_work_base + off); off += pb->raw_buf_bytes;
    w_alpha_rescaled = vtcm_work_base + off; off += pa->rescaled_buf_bytes;
    w_alpha_raw      = (void *) (vtcm_work_base + off);

    q35_hmx_job_t hmx_jobs[2];

    dma_queue_push(dma,
                   dma_make_data(w_beta_raw, w_beta_addr),
                   pb->aligned_tile_size, pb->tile_size, pb->tile_size, pb->dma_height);
    dma_queue_push(dma,
                   dma_make_data(w_alpha_raw, w_alpha_addr),
                   pa->aligned_tile_size, pa->tile_size, pa->tile_size, pa->dma_height);

    void * raw_b = (void *) dma_queue_pop(dma).dst;
    q35_hmx_rescale_int_weight_chunk(
        ctx, w_beta_rescaled, pb->weight_bias_offset, pb->weight_scales_offset,
        raw_b, Q35_GDN_BA_COLS, Q35_GDN_K_EMBD, Q35_GDN_NGROUPS,
        &pb->div_n_groups, pb->aligned_tile_size, pb->type);
    q35_hmx_submit_matmul_w8a8(
        ctx, &hmx_jobs[0], vtcm_hmx_out[0], vtcm_act_u8, w_beta_rescaled,
        pb->weight_bias_offset, n_rt64, Q35_GDN_BA_CT, Q35_GDN_K_TILES_EMBD, Q35_GDN_NGROUPS);

    void * raw_a = (void *) dma_queue_pop(dma).dst;
    q35_hmx_rescale_int_weight_chunk(
        ctx, w_alpha_rescaled, pa->weight_bias_offset, pa->weight_scales_offset,
        raw_a, Q35_GDN_BA_COLS, Q35_GDN_K_EMBD, Q35_GDN_NGROUPS,
        &pa->div_n_groups, pa->aligned_tile_size, pa->type);

    hmx_queue_pop(ctx->hmx_queue);
    q35_hmx_submit_matmul_w8a8(
        ctx, &hmx_jobs[1], vtcm_hmx_out[1], vtcm_act_u8, w_alpha_rescaled,
        pa->weight_bias_offset, n_rt64, Q35_GDN_BA_CT, Q35_GDN_K_TILES_EMBD, Q35_GDN_NGROUPS);

    const size_t ba_bytes = (size_t) n_rows * Q35_GDN_BA_ROW_BYTES;
    q35_gdn_w8a8_ba_ep_state_t ep_b = {
        .vtcm_hmx_out    = vtcm_hmx_out[0],
        .vtcm_act_scales = vtcm_act_scales,
        .vtcm_wt_scales  = (const float *) (w_beta_rescaled + pb->weight_scales_offset),
        .vtcm_flat_out   = vtcm_flat_out[0],
        .n_rows          = n_rows,
        .n_rt64          = n_rt64,
        .mc_pad          = mc_pad,
    };
    q35_spmd_run(ctx, q35_gdn_w8a8_ba_epilogue_worker, &ep_b, Q35_N_HVX);
    dma_queue_push(dma, dma_make_data(dst_beta_addr, vtcm_flat_out[0]),
                   ba_bytes, ba_bytes, ba_bytes, 1u);

    hmx_queue_pop(ctx->hmx_queue);
    q35_gdn_w8a8_ba_ep_state_t ep_a = {
        .vtcm_hmx_out    = vtcm_hmx_out[1],
        .vtcm_act_scales = vtcm_act_scales,
        .vtcm_wt_scales  = (const float *) (w_alpha_rescaled + pa->weight_scales_offset),
        .vtcm_flat_out   = vtcm_flat_out[1],
        .n_rows          = n_rows,
        .n_rt64          = n_rt64,
        .mc_pad          = mc_pad,
    };
    q35_spmd_run(ctx, q35_gdn_w8a8_ba_epilogue_worker, &ep_a, Q35_N_HVX);
    dma_queue_push(dma, dma_make_data(dst_alpha_addr, vtcm_flat_out[1]),
                   ba_bytes, ba_bytes, ba_bytes, 1u);

    dma_queue_pop(dma);
    dma_queue_pop(dma);
}

static void q35_gdn_w8a8_run_proj_chunk(
        struct htp_context *           ctx,
        dma_addr_t                     w_addr,
        const q35_gdn_w8a8_wt_plan_t * pw,
        uint32_t                       step_cols,
        dma_addr_t                     dst_chunk_addr,
        size_t                         dst_stride,
        uint64_t                       dst_worker_stride,
        uint32_t                       n_steps,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const uint8_t *                vtcm_act_u8,
        const float *                  vtcm_act_scales,
        uint8_t *                      vtcm_work_base,
        uint32_t                       wt_mode,
        bool                           preissued_w0) {
    dma_queue *    dma            = ctx->dma[0];
    const uint32_t step_ct        = step_cols >> 5;
    const uint32_t mc_pad         = n_rt64 << 6;
    const uint32_t half_rows      = (step_cols == 256u && mc_pad > 1024u) ? 1024u : mc_pad;
    const bool     two_halves     = (n_rows > half_rows);
    const size_t   step_col_bytes = (size_t) step_cols * sizeof(__fp16);
    const size_t   hmx_out_bytes  = (size_t) Q35_GDN_NGROUPS * n_rt64 * step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   flat_buf_bytes = hex_align_up((size_t) half_rows * step_col_bytes, HTP_MM_HMX_TILE_SIZE);
    const bool     dual_resc      = (wt_mode >= 1u);
    const bool     dual_raw       = (wt_mode >= 2u);

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_flat_out[2];
    uint8_t * w_rescaled[2];
    void *    w_raw[2];

    vtcm_hmx_out[0]  = vtcm_work_base + off; off += hmx_out_bytes;
    vtcm_hmx_out[1]  = vtcm_work_base + off; off += hmx_out_bytes;
    vtcm_flat_out[0] = (__fp16 *) (vtcm_work_base + off); off += flat_buf_bytes;
    vtcm_flat_out[1] = (__fp16 *) (vtcm_work_base + off); off += flat_buf_bytes;

    size_t        wt_sc_off[2];
    const float * wt_dw[2];
    if (dual_resc) {
        w_rescaled[0] = vtcm_work_base + off; off += pw->rescaled_buf_bytes;
        w_rescaled[1] = vtcm_work_base + off; off += pw->rescaled_buf_bytes;
        wt_sc_off[0]  = pw->weight_scales_offset;
        wt_sc_off[1]  = pw->weight_scales_offset;
        wt_dw[0]      = (const float *) (w_rescaled[0] + pw->weight_scales_offset);
        wt_dw[1]      = (const float *) (w_rescaled[1] + pw->weight_scales_offset);
    } else {
        w_rescaled[0] = vtcm_work_base + off;
        w_rescaled[1] = w_rescaled[0];
        off          += pw->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE;
        wt_sc_off[0]  = pw->weight_scales_offset;
        wt_sc_off[1]  = pw->weight_scales_offset + HTP_MM_HMX_TILE_SIZE;
        wt_dw[0]      = (const float *) (w_rescaled[0] + wt_sc_off[0]);
        wt_dw[1]      = (const float *) (w_rescaled[0] + wt_sc_off[1]);
    }
    w_raw[0] = (void *) (vtcm_work_base + off);
    w_raw[1] = dual_raw ? (void *) (vtcm_work_base + off + pw->raw_buf_bytes) : w_raw[0];

    q35_hmx_job_t hmx_job;

    if (!preissued_w0) {
        dma_queue_push(dma,
                       dma_make_data(w_raw[0], w_addr),
                       pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
        if (dual_raw && n_steps > 1u) {
            dma_queue_push(dma,
                           dma_make_data(w_raw[1], w_addr + pw->step_src_bytes),
                           pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t cur = s & 1u;

        if (!dual_resc && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        void * raw_w = (void *) dma_queue_pop(dma).dst;
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_rescaled[cur], pw->weight_bias_offset, wt_sc_off[cur],
            raw_w, step_cols, Q35_GDN_K_EMBD, Q35_GDN_NGROUPS,
            &pw->div_n_groups, pw->aligned_tile_size, pw->type);
        if (dual_resc && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_submit_matmul_w8a8(
            ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_rescaled[cur],
            pw->weight_bias_offset, n_rt64, step_ct, Q35_GDN_K_TILES_EMBD, Q35_GDN_NGROUPS);

        if (!dual_raw && s + 1u < n_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_raw[0], w_addr + (uint64_t) (s + 1u) * pw->step_src_bytes),
                           pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
        } else if (dual_raw && s == 0u && 2u < n_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_raw[0], w_addr + 2u * pw->step_src_bytes),
                           pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
        }

        // Overlap HVX epilogue(s-1) with HMX(s) + weight DMA + out(s-2) DMA
        if (s > 0u) {
            const uint32_t prev     = (s - 1u) & 1u;
            const uint32_t col_idx  = (s - 1u) * step_cols;
            const uint64_t col_base = (dst_worker_stride != 0u)
                ? (dst_chunk_addr + (uint64_t) (col_idx >> 10) * dst_worker_stride + (uint64_t) (col_idx & 1023u) * sizeof(__fp16))
                : (dst_chunk_addr + (uint64_t) (s - 1u) * step_col_bytes);

            if (!two_halves) {
                q35_gdn_w8a8_proj_ep_state_t ep_st = {
                    .vtcm_hmx_out    = vtcm_hmx_out[prev],
                    .vtcm_act_scales = vtcm_act_scales,
                    .vtcm_wt_scales  = wt_dw[prev],
                    .vtcm_flat_out   = vtcm_flat_out[prev],
                    .step_ct         = step_ct,
                    .row_start       = 0u,
                    .row_end         = n_rows,
                    .n_rt64          = n_rt64,
                    .mc_pad          = mc_pad,
                };
                q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep_st, Q35_N_HVX);

                if (s >= 2u) {
                    dma_queue_pop(dma);
                }
                dma_queue_push(dma,
                               dma_make_data(col_base, vtcm_flat_out[prev]),
                               dst_stride, step_col_bytes, step_col_bytes, n_rows);
            } else {
                if (s >= 2u) {
                    dma_queue_pop(dma); // out(s-2, half0) -> frees vtcm_flat_out[0]
                }
                q35_gdn_w8a8_proj_ep_state_t ep0 = {
                    .vtcm_hmx_out    = vtcm_hmx_out[prev],
                    .vtcm_act_scales = vtcm_act_scales,
                    .vtcm_wt_scales  = wt_dw[prev],
                    .vtcm_flat_out   = vtcm_flat_out[0],
                    .step_ct         = step_ct,
                    .row_start       = 0u,
                    .row_end         = half_rows,
                    .n_rt64          = n_rt64,
                    .mc_pad          = mc_pad,
                };
                q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep0, Q35_N_HVX);
                dma_queue_push(dma,
                               dma_make_data(col_base, vtcm_flat_out[0]),
                               dst_stride, step_col_bytes, step_col_bytes, half_rows);

                if (s >= 2u) {
                    dma_queue_pop(dma); // out(s-2, half1) -> frees vtcm_flat_out[1]
                }
                q35_gdn_w8a8_proj_ep_state_t ep1 = {
                    .vtcm_hmx_out    = vtcm_hmx_out[prev],
                    .vtcm_act_scales = vtcm_act_scales,
                    .vtcm_wt_scales  = wt_dw[prev],
                    .vtcm_flat_out   = vtcm_flat_out[1],
                    .step_ct         = step_ct,
                    .row_start       = half_rows,
                    .row_end         = n_rows,
                    .n_rt64          = n_rt64,
                    .mc_pad          = mc_pad,
                };
                q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep1, Q35_N_HVX);
                dma_queue_push(dma,
                               dma_make_data((col_base + (uint64_t) half_rows * dst_stride), vtcm_flat_out[1]),
                               dst_stride, step_col_bytes, step_col_bytes, n_rows - half_rows);
            }

            if (dual_raw && s + 2u < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_raw[cur], w_addr + (uint64_t) (s + 2u) * pw->step_src_bytes),
                               pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
            }
        }
    }

    {
        const uint32_t last     = (n_steps - 1u) & 1u;
        const uint32_t col_idx  = (n_steps - 1u) * step_cols;
        const uint64_t col_base = (dst_worker_stride != 0u)
            ? (dst_chunk_addr + (uint64_t) (col_idx >> 10) * dst_worker_stride + (uint64_t) (col_idx & 1023u) * sizeof(__fp16))
            : (dst_chunk_addr + (uint64_t) (n_steps - 1u) * step_col_bytes);
        hmx_queue_pop(ctx->hmx_queue);

        if (!two_halves) {
            if (n_steps >= 2u) {
                dma_queue_pop(dma);
            }
            q35_gdn_w8a8_proj_ep_state_t ep_st = {
                .vtcm_hmx_out    = vtcm_hmx_out[last],
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_wt_scales  = wt_dw[last],
                .vtcm_flat_out   = vtcm_flat_out[last],
                .step_ct         = step_ct,
                .row_start       = 0u,
                .row_end         = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep_st, Q35_N_HVX);
            dma_queue_push(dma,
                           dma_make_data(col_base, vtcm_flat_out[last]),
                           dst_stride, step_col_bytes, step_col_bytes, n_rows);
            dma_queue_pop(dma);
        } else {
            if (n_steps >= 2u) {
                dma_queue_pop(dma);
            }
            q35_gdn_w8a8_proj_ep_state_t ep0 = {
                .vtcm_hmx_out    = vtcm_hmx_out[last],
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_wt_scales  = wt_dw[last],
                .vtcm_flat_out   = vtcm_flat_out[0],
                .step_ct         = step_ct,
                .row_start       = 0u,
                .row_end         = half_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep0, Q35_N_HVX);
            dma_queue_push(dma,
                           dma_make_data(col_base, vtcm_flat_out[0]),
                           dst_stride, step_col_bytes, step_col_bytes, half_rows);

            if (n_steps >= 2u) {
                dma_queue_pop(dma);
            }
            q35_gdn_w8a8_proj_ep_state_t ep1 = {
                .vtcm_hmx_out    = vtcm_hmx_out[last],
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_wt_scales  = wt_dw[last],
                .vtcm_flat_out   = vtcm_flat_out[1],
                .step_ct         = step_ct,
                .row_start       = half_rows,
                .row_end         = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_proj_epilogue_worker, &ep1, Q35_N_HVX);
            dma_queue_push(dma,
                           dma_make_data((col_base + (uint64_t) half_rows * dst_stride), vtcm_flat_out[1]),
                           dst_stride, step_col_bytes, step_col_bytes, n_rows - half_rows);
            dma_queue_pop(dma);
            dma_queue_pop(dma);
        }
    }
}

static inline size_t q35_gdn_w8a8_proj_vtcm_req(
        uint32_t                       r64,
        uint32_t                       step_cols,
        const q35_gdn_w8a8_wt_plan_t * pqkv,
        const q35_gdn_w8a8_wt_plan_t * pz,
        const q35_gdn_w8a8_wt_plan_t * pb_i8,
        const q35_gdn_w8a8_wt_plan_t * pa_i8,
        uint32_t                       wt_mode) {
    const uint32_t step_ct      = step_cols >> 5;
    const uint32_t mc_pad       = r64 << 6;
    const uint32_t half_rows    = (step_cols == 256u && mc_pad > 1024u) ? 1024u : mc_pad;
    const size_t   scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t   anorm_bytes  = hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   act_u8_bytes = (size_t) r64 * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_GDN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   norm_scratch = (size_t) Q35_N_HVX * 2u * Q35_GDN_EMBD_QUAD_BYTES;

    const size_t hmx_out  = 2u * (size_t) Q35_GDN_NGROUPS * r64 * step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t flat_out = 2u * hex_align_up((size_t) half_rows * step_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t qkv_resc = (wt_mode >= 1u) ? (2u * pqkv->rescaled_buf_bytes) : (pqkv->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE);
    const size_t qkv_raw  = (wt_mode >= 2u) ? (2u * pqkv->raw_buf_bytes) : pqkv->raw_buf_bytes;
    const size_t z_resc   = (wt_mode >= 1u) ? (2u * pz->rescaled_buf_bytes) : (pz->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE);
    const size_t z_raw    = (wt_mode >= 2u) ? (2u * pz->raw_buf_bytes) : pz->raw_buf_bytes;
    size_t       proj_wrk = hmx_out + flat_out + hex_smax(qkv_resc + qkv_raw, z_resc + z_raw);
    if (pb_i8 && pa_i8) {
        const size_t ba_hmx  = 2u * (size_t) Q35_GDN_NGROUPS * r64 * 2u * HTP_MM_HMX_TILE_SIZE;
        const size_t ba_flat = 2u * hex_align_up((size_t) mc_pad * Q35_GDN_BA_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
        const size_t ba_wrk  = ba_hmx + ba_flat +
                               pb_i8->rescaled_buf_bytes + pb_i8->raw_buf_bytes +
                               pa_i8->rescaled_buf_bytes + pa_i8->raw_buf_bytes;
        proj_wrk = hex_smax(proj_wrk, ba_wrk);
    }

    return scales_bytes + anorm_bytes + act_u8_bytes + act_sc_bytes + hex_smax(norm_scratch, proj_wrk);
}

static inline size_t q35_gdn_ba_vtcm_req(
        uint32_t                  r_tiles,
        const q35_gdn_wt_plan_t * pb,
        const q35_gdn_wt_plan_t * pa) {
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t anorm_bytes  = hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t act_in_bytes = (size_t) r_tiles * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t norm_scratch = (size_t) Q35_N_HVX * 2u * Q35_GDN_EMBD_PAIR_BYTES;
    const size_t ba_work      = 4u * (size_t) r_tiles * HTP_MM_HMX_TILE_SIZE +
                                pb->fp16_buf_bytes + (pb->needs_dequant ? pb->raw_buf_bytes : 0u) +
                                pa->fp16_buf_bytes + (pa->needs_dequant ? pa->raw_buf_bytes : 0u);
    return scales_bytes + anorm_bytes + act_in_bytes + hex_smax(norm_scratch, ba_work);
}

static uint32_t q35_stage_gdn_proj_prefill_w8a8(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint32_t                  t_total,
        uint64_t                  cur_h_addr,
        uint64_t                  buf_a_addr,
        uint64_t                  buf_b_addr,
        uint64_t                  buf_s0_addr,
        uint64_t                  buf_s1_addr) {
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;

    const dma_addr_t w_anorm_addr = weights_addrs[lw->attn_norm.slab_idx]  + lw->attn_norm.off;
    const dma_addr_t w_qkv_addr   = weights_addrs[lw->gdn_wqkv.slab_idx]   + lw->gdn_wqkv.off;
    const dma_addr_t w_z_addr     = weights_addrs[lw->gdn_wz.slab_idx]     + lw->gdn_wz.off;
    const dma_addr_t w_beta_addr  = weights_addrs[lw->gdn_wbeta.slab_idx]  + lw->gdn_wbeta.off;
    const dma_addr_t w_alpha_addr = weights_addrs[lw->gdn_walpha.slab_idx] + lw->gdn_walpha.off;

    const struct fastdiv_values div_g2 = { 1u, 1u };

    const uint32_t r64_total   = (m_rows + 63u) >> 6;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    const bool ba_w8a8 = htp_is_int_hmx_weight_type((int) lw->gdn_wbeta.type) &&
                         htp_is_int_hmx_weight_type((int) lw->gdn_walpha.type);
    q35_gdn_w8a8_wt_plan_t pb_i8, pa_i8;
    q35_gdn_wt_plan_t      pb, pa;
    if (ba_w8a8) {
        q35_gdn_w8a8_init_wt_plan(&pb_i8, (int) lw->gdn_wbeta.type,  Q35_GDN_K_EMBD, Q35_GDN_BA_COLS, Q35_GDN_NGROUPS, div_g2);
        q35_gdn_w8a8_init_wt_plan(&pa_i8, (int) lw->gdn_walpha.type, Q35_GDN_K_EMBD, Q35_GDN_BA_COLS, Q35_GDN_NGROUPS, div_g2);
    } else {
        q35_gdn_init_wt_plan(&pb, (int) lw->gdn_wbeta.type,  Q35_GDN_K_EMBD, Q35_GDN_BA_COLS);
        q35_gdn_init_wt_plan(&pa, (int) lw->gdn_walpha.type, Q35_GDN_K_EMBD, Q35_GDN_BA_COLS);
    }
    const q35_gdn_w8a8_wt_plan_t * pb_req = ba_w8a8 ? &pb_i8 : NULL;
    const q35_gdn_w8a8_wt_plan_t * pa_req = ba_w8a8 ? &pa_i8 : NULL;

    // Pick (step_cols, r64_proj, wt_mode): minimize weight passes, prefer larger step_cols (256->128->64)
    static const uint32_t  k_step_cols[3] = { 256u, Q35_GDN_W8A8_PROJ_STEP_COLS, 64u };
    uint32_t               step_cols      = 64u;
    uint32_t               r64_proj       = 0u;
    uint32_t               best_chunks    = UINT32_MAX;
    uint32_t               wt_mode        = 0u;
    q35_gdn_w8a8_wt_plan_t pqkv, pz;
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t         sc = k_step_cols[ci];
        q35_gdn_w8a8_wt_plan_t cqkv, cz;
        q35_gdn_w8a8_init_wt_plan(&cqkv, (int) lw->gdn_wqkv.type, Q35_GDN_K_EMBD, sc, Q35_GDN_NGROUPS, div_g2);
        q35_gdn_w8a8_init_wt_plan(&cz,   (int) lw->gdn_wz.type,   Q35_GDN_K_EMBD, sc, Q35_GDN_NGROUPS, div_g2);
        uint32_t r = r64_total;
        while (r > 1u && q35_gdn_w8a8_proj_vtcm_req(r, sc, &cqkv, &cz, pb_req, pa_req, 0u) > vtcm_budget) {
            --r;
        }
        if (q35_gdn_w8a8_proj_vtcm_req(r, sc, &cqkv, &cz, pb_req, pa_req, 0u) <= vtcm_budget) {
            const uint32_t n_chunks = (r64_total + r - 1u) / r;
            if (n_chunks < best_chunks) {
                const uint32_t r_bal = (r64_total + n_chunks - 1u) / n_chunks;
                uint32_t       mode  = 0u;
                if (q35_gdn_w8a8_proj_vtcm_req(r_bal, sc, &cqkv, &cz, pb_req, pa_req, 2u) <= vtcm_budget) {
                    mode = 2u;
                } else if (q35_gdn_w8a8_proj_vtcm_req(r_bal, sc, &cqkv, &cz, pb_req, pa_req, 1u) <= vtcm_budget) {
                    mode = 1u;
                }
                best_chunks = n_chunks;
                step_cols   = sc;
                r64_proj    = r_bal;
                wt_mode     = mode;
                pqkv        = cqkv;
                pz          = cz;
            }
        }
    }
    if (r64_proj == 0u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t qkv_steps = Q35_GDN_CONV_CHANNELS / step_cols;
    const uint32_t z_steps   = Q35_GDN_D_INNER / step_cols;

    uint32_t r_ba = 0u;
    if (!ba_w8a8) {
        const uint32_t r32_total = (m_rows + 31u) >> 5;
        r_ba                     = r32_total;
        while (r_ba > 1u && q35_gdn_ba_vtcm_req(r_ba, &pb, &pa) > vtcm_budget) {
            --r_ba;
        }
        if (q35_gdn_ba_vtcm_req(r_ba, &pb, &pa) > vtcm_budget) {
            return Q35_STATUS_COMPUTE_ERR;
        }
    }

    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t anorm_bytes  = hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);

    __fp16 * vtcm_scales = (__fp16 *) vtcm_base;
    float *  vtcm_anorm  = (float *) (vtcm_base + scales_bytes);

    if (!ba_w8a8) {
        q35_hmx_init_unit_scales(vtcm_scales);
    }
    dma_sync_read(ctx->dma[0], vtcm_anorm, w_anorm_addr, Q35_GDN_ANORM_BYTES);

    // 1. W8A8 wqkv + wz (+ wbeta/walpha when Q8_0/INT-HMX) projections
    {
        const uint32_t mc_proj      = r64_proj << 6;
        const size_t   act_u8_bytes = (size_t) r64_proj * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        const size_t   act_sc_bytes = hex_align_up((size_t) Q35_GDN_NGROUPS * mc_proj * sizeof(float), HTP_MM_HMX_TILE_SIZE);

        size_t    off             = scales_bytes + anorm_bytes;
        uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
        float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
        uint8_t * vtcm_work       = vtcm_base + off;

        for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_proj) {
            const uint32_t n_rows = (m0 + mc_proj <= m_rows) ? mc_proj : (m_rows - m0);
            const uint32_t n_rt64 = (n_rows + 63u) >> 6;
            const uint32_t mc_pad = n_rt64 << 6;

            const uint32_t step_ct      = step_cols >> 5;
            const uint32_t half_rows    = (step_cols == 256u && mc_pad > 1024u) ? 1024u : mc_pad;
            const size_t   norm_scratch = (size_t) Q35_N_HVX * 2u * Q35_GDN_EMBD_QUAD_BYTES;
            const size_t   qkv_res_sz   = (wt_mode >= 1u) ? (2u * pqkv.rescaled_buf_bytes) : (pqkv.rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE);
            const size_t   qkv_raw_off  = 2u * (size_t) Q35_GDN_NGROUPS * n_rt64 * step_ct * 2u * HTP_MM_HMX_TILE_SIZE +
                                          2u * hex_align_up((size_t) half_rows * step_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE) +
                                          qkv_res_sz;
            const bool     preissue_qkv = (qkv_raw_off >= norm_scratch);

            if (preissue_qkv) {
                dma_queue_push(ctx->dma[0],
                               dma_make_data(vtcm_work + qkv_raw_off, w_qkv_addr),
                               pqkv.aligned_tile_size, pqkv.tile_size, pqkv.tile_size, pqkv.dma_height);
                if (wt_mode >= 2u && qkv_steps > 1u) {
                    dma_queue_push(ctx->dma[0],
                                   dma_make_data(vtcm_work + qkv_raw_off + pqkv.raw_buf_bytes, w_qkv_addr + pqkv.step_src_bytes),
                                   pqkv.aligned_tile_size, pqkv.tile_size, pqkv.tile_size, pqkv.dma_height);
                }
                dma_queue_save(ctx->dma[0]);
            }

            q35_gdn_w8a8_norm_state_t norm_st = {
                .cur_h_addr      = cur_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
                .vtcm_norm       = vtcm_anorm,
                .vtcm_act_u8     = vtcm_act_u8,
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_scratch    = vtcm_work,
                .n_rows          = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_norm_pack_worker, &norm_st, Q35_N_HVX);

            if (preissue_qkv) {
                dma_queue_restore(ctx->dma[0]);
            }

            const uint64_t qkv_worker_stride = (uint64_t) t_total * (1024u * sizeof(__fp16));
            q35_gdn_w8a8_run_proj_chunk(
                ctx,
                w_qkv_addr,
                &pqkv,
                step_cols,
                buf_a_addr + (uint64_t) m0 * (1024u * sizeof(__fp16)),
                1024u * sizeof(__fp16),
                qkv_worker_stride,
                qkv_steps,
                n_rows,
                n_rt64,
                vtcm_act_u8,
                vtcm_act_scales,
                vtcm_work,
                wt_mode,
                preissue_qkv);

            q35_gdn_w8a8_run_proj_chunk(
                ctx,
                w_z_addr,
                &pz,
                step_cols,
                buf_b_addr + (uint64_t) m0 * Q35_GDN_Z_ROW_BYTES,
                Q35_GDN_Z_ROW_BYTES,
                0u,
                z_steps,
                n_rows,
                n_rt64,
                vtcm_act_u8,
                vtcm_act_scales,
                vtcm_work,
                wt_mode,
                false);

            if (ba_w8a8) {
                q35_gdn_w8a8_run_ba_pair_chunk(
                    ctx,
                    w_beta_addr,
                    &pb_i8,
                    buf_s0_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
                    w_alpha_addr,
                    &pa_i8,
                    buf_s1_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
                    n_rows,
                    n_rt64,
                    vtcm_act_u8,
                    vtcm_act_scales,
                    vtcm_work);
            }
        }
    }

    // 2. Fallback FP16 HMX wbeta + walpha when not INT-HMX
    if (!ba_w8a8) {
        const uint32_t mc_ba        = r_ba << 5;
        const size_t   act_in_bytes = (size_t) r_ba * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        __fp16 *       vtcm_act_in  = (__fp16 *) (vtcm_base + scales_bytes + anorm_bytes);
        uint8_t *      vtcm_work    = vtcm_base + scales_bytes + anorm_bytes + act_in_bytes;

        for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_ba) {
            const uint32_t n_rows = (m0 + mc_ba <= m_rows) ? mc_ba : (m_rows - m0);
            const uint32_t n_rt   = (n_rows + 31u) >> 5;

            q35_gdn_norm_pack_state_t norm_st = {
                .cur_h_addr   = cur_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
                .vtcm_anorm   = vtcm_anorm,
                .vtcm_act_in  = vtcm_act_in,
                .vtcm_scratch = vtcm_work,
                .n_rows       = n_rows,
                .n_row_tiles  = n_rt,
            };
            q35_spmd_run(ctx, q35_gdn_norm_pack_worker, &norm_st, Q35_N_HVX);

            q35_gdn_run_ba_pair_chunk(
                ctx,
                w_beta_addr,
                &pb,
                buf_s0_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
                w_alpha_addr,
                &pa,
                buf_s1_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
                n_rows,
                n_rt,
                vtcm_act_in,
                vtcm_scales,
                vtcm_work);
        }
    }

    return Q35_STATUS_OK;
}

uint32_t q35_stage_gdn_proj_prefill_hmx(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint32_t                  t_total,
        uint64_t                  cur_h_addr,
        uint64_t                  buf_a_addr,
        uint64_t                  buf_b_addr,
        uint64_t                  buf_s0_addr,
        uint64_t                  buf_s1_addr) {
    const bool use_w8a8 = env->step_ops->use_w8a8;
    if (use_w8a8 &&
        htp_is_int_hmx_weight_type((int) lw->gdn_wqkv.type) &&
        htp_is_int_hmx_weight_type((int) lw->gdn_wz.type)) {
        return q35_stage_gdn_proj_prefill_w8a8(
            env, lw, m_rows, t_total, cur_h_addr, buf_a_addr, buf_b_addr, buf_s0_addr, buf_s1_addr);
    }

    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;

    const dma_addr_t w_anorm_addr = weights_addrs[lw->attn_norm.slab_idx]  + lw->attn_norm.off;
    const dma_addr_t w_qkv_addr   = weights_addrs[lw->gdn_wqkv.slab_idx]   + lw->gdn_wqkv.off;
    const dma_addr_t w_z_addr     = weights_addrs[lw->gdn_wz.slab_idx]     + lw->gdn_wz.off;
    const dma_addr_t w_beta_addr  = weights_addrs[lw->gdn_wbeta.slab_idx]  + lw->gdn_wbeta.off;
    const dma_addr_t w_alpha_addr = weights_addrs[lw->gdn_walpha.slab_idx] + lw->gdn_walpha.off;

    q35_gdn_wt_plan_t pqkv, pz, pb, pa;
    q35_gdn_init_wt_plan(&pqkv, (int) lw->gdn_wqkv.type,   Q35_GDN_K_EMBD, Q35_GDN_PROJ_STEP_COLS);
    q35_gdn_init_wt_plan(&pz,   (int) lw->gdn_wz.type,     Q35_GDN_K_EMBD, Q35_GDN_PROJ_STEP_COLS);
    q35_gdn_init_wt_plan(&pb,   (int) lw->gdn_wbeta.type,  Q35_GDN_K_EMBD, Q35_GDN_BA_COLS);
    q35_gdn_init_wt_plan(&pa,   (int) lw->gdn_walpha.type, Q35_GDN_K_EMBD, Q35_GDN_BA_COLS);

    const uint32_t r_total     = (m_rows + 31u) >> 5;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    uint32_t r_proj = r_total;
    while (r_proj > 1u && q35_gdn_proj_vtcm_req(r_proj, &pqkv, &pz, &pb, &pa) > vtcm_budget) {
        --r_proj;
    }
    if (q35_gdn_proj_vtcm_req(r_proj, &pqkv, &pz, &pb, &pa) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_proj      = r_proj << 5;
    const size_t   scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t   anorm_bytes  = hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   act_in_bytes = (size_t) r_proj * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;

    __fp16 *  vtcm_scales = (__fp16 *) vtcm_base;
    float *   vtcm_anorm  = (float *)  (vtcm_base + scales_bytes);
    __fp16 *  vtcm_act_in = (__fp16 *) (vtcm_base + scales_bytes + anorm_bytes);
    uint8_t * vtcm_work   = vtcm_base + scales_bytes + anorm_bytes + act_in_bytes;

    q35_hmx_init_unit_scales(vtcm_scales);
    dma_sync_read(ctx->dma[0], vtcm_anorm, w_anorm_addr, Q35_GDN_ANORM_BYTES);

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_proj) {
        const uint32_t n_rows = (m0 + mc_proj <= m_rows) ? mc_proj : (m_rows - m0);
        const uint32_t n_rt   = (n_rows + 31u) >> 5;

        q35_gdn_norm_pack_state_t norm_st = {
            .cur_h_addr   = cur_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
            .vtcm_anorm   = vtcm_anorm,
            .vtcm_act_in  = vtcm_act_in,
            .vtcm_scratch = vtcm_work,
            .n_rows       = n_rows,
            .n_row_tiles  = n_rt,
        };
        q35_spmd_run(ctx, q35_gdn_norm_pack_worker, &norm_st, Q35_N_HVX);

        const uint64_t qkv_worker_stride = (uint64_t) t_total * (1024u * sizeof(__fp16));
        q35_gdn_run_proj256_chunk(
            ctx,
            w_qkv_addr,
            &pqkv,
            buf_a_addr + (uint64_t) m0 * (1024u * sizeof(__fp16)),
            1024u * sizeof(__fp16),
            qkv_worker_stride,
            Q35_GDN_QKV_STEPS,
            n_rows,
            n_rt,
            vtcm_act_in,
            vtcm_scales,
            vtcm_work);

        q35_gdn_run_proj256_chunk(
            ctx,
            w_z_addr,
            &pz,
            buf_b_addr + (uint64_t) m0 * Q35_GDN_Z_ROW_BYTES,
            Q35_GDN_Z_ROW_BYTES,
            0u,
            Q35_GDN_Z_STEPS,
            n_rows,
            n_rt,
            vtcm_act_in,
            vtcm_scales,
            vtcm_work);

        q35_gdn_run_ba_pair_chunk(
            ctx,
            w_beta_addr,
            &pb,
            buf_s0_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
            w_alpha_addr,
            &pa,
            buf_s1_addr + (uint64_t) m0 * Q35_GDN_BA_ROW_BYTES,
            n_rows,
            n_rt,
            vtcm_act_in,
            vtcm_scales,
            vtcm_work);
    }

    return Q35_STATUS_OK;
}

static __attribute__((noinline)) void q35_gdn_zero_act_row_pair(
        __fp16 * restrict act_row_tiles,
        uint32_t          r1_idx) {
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t kt = 0u; kt < Q35_GDN_K_TILES_INNER; ++kt) {
        HVX_Vector * dst = (HVX_Vector *) (act_row_tiles + (size_t) kt * HTP_MM_HMX_TILE_N_ELMS);
        dst[r1_idx]      = v_zero;
    }
}

static __attribute__((noinline)) void q35_gdn_norm128_row_pair_to_vtcm_f32(
        HVX_Vector * restrict       dst0_f32,
        HVX_Vector * restrict       dst1_f32,
        const HVX_Vector * restrict vg0,
        const HVX_Vector * restrict vg1,
        const HVX_Vector * restrict vw) {
    const HVX_Vector w0        = vw[0];
    const HVX_Vector w1        = vw[1];
    const HVX_Vector w2        = vw[2];
    const HVX_Vector w3        = vw[3];
    const HVX_Vector v_inv_128 = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(Q35_RMS_EPS);

    #pragma nounroll
    for (uint32_t h = 0u; h < Q35_GDN_N_HEAD_V; ++h) {
        const HVX_VectorPair pg0_0 = hvx_vec_f16_to_f32(vg0[2u * h + 0u]);
        const HVX_VectorPair pg0_1 = hvx_vec_f16_to_f32(vg0[2u * h + 1u]);
        const HVX_Vector     g0_0  = Q6_V_lo_W(pg0_0);
        const HVX_Vector     g0_1  = Q6_V_hi_W(pg0_0);
        const HVX_Vector     g0_2  = Q6_V_lo_W(pg0_1);
        const HVX_Vector     g0_3  = Q6_V_hi_W(pg0_1);

        const HVX_VectorPair pg1_0 = hvx_vec_f16_to_f32(vg1[2u * h + 0u]);
        const HVX_VectorPair pg1_1 = hvx_vec_f16_to_f32(vg1[2u * h + 1u]);
        const HVX_Vector     g1_0  = Q6_V_lo_W(pg1_0);
        const HVX_Vector     g1_1  = Q6_V_hi_W(pg1_0);
        const HVX_Vector     g1_2  = Q6_V_lo_W(pg1_1);
        const HVX_Vector     g1_3  = Q6_V_hi_W(pg1_1);

        HVX_Vector s0_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_0, g0_0), Q6_Vqf32_vmpy_VsfVsf(g0_1, g0_1));
        HVX_Vector s0_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_2, g0_2), Q6_Vqf32_vmpy_VsfVsf(g0_3, g0_3));
        HVX_Vector s1_01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_0, g1_0), Q6_Vqf32_vmpy_VsfVsf(g1_1, g1_1));
        HVX_Vector s1_23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_2, g1_2), Q6_Vqf32_vmpy_VsfVsf(g1_3, g1_3));

        HVX_Vector sum0  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0_01, s0_23)));
        HVX_Vector sum1  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s1_01, s1_23)));

        HVX_Vector me0   = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum0, v_inv_128), v_eps);
        HVX_Vector me1   = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum1, v_inv_128), v_eps);

        HVX_Vector sc0   = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(me0));
        HVX_Vector sc1   = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(me1));

        dst0_f32[4u * h + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_0, sc0)), w0));
        dst0_f32[4u * h + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_1, sc0)), w1));
        dst0_f32[4u * h + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_2, sc0)), w2));
        dst0_f32[4u * h + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g0_3, sc0)), w3));

        dst1_f32[4u * h + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_0, sc1)), w0));
        dst1_f32[4u * h + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_1, sc1)), w1));
        dst1_f32[4u * h + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_2, sc1)), w2));
        dst1_f32[4u * h + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g1_3, sc1)), w3));
    }
}

static __attribute__((noinline)) void q35_gdn_swiglu_pack_row_pair_from_vtcm_f32(
        __fp16 * restrict           act_row_tiles,
        const HVX_Vector * restrict norm0_f32,
        const HVX_Vector * restrict norm1_f32,
        const HVX_Vector * restrict vz0,
        const HVX_Vector * restrict vz1,
        uint32_t                    r1_idx,
        bool                        r1_valid) {
    if (r1_valid) {
        #pragma nounroll
        for (uint32_t i = 0u; i < 64u; ++i) {
            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);

            const HVX_Vector     z0_f16 = vz0[i];
            const HVX_Vector     s0_f16 = hvx_vec_mul_f16_f16(z0_f16, hvx_vec_fast_sigmoid_f16(z0_f16));
            const HVX_VectorPair ps0    = hvx_vec_f16_to_f32(s0_f16);
            const HVX_Vector     o0_0   = hvx_vec_mul_f32_f32(Q6_V_lo_W(ps0), norm0_f32[2u * i + 0u]);
            const HVX_Vector     o0_1   = hvx_vec_mul_f32_f32(Q6_V_hi_W(ps0), norm0_f32[2u * i + 1u]);

            const HVX_Vector     z1_f16 = vz1[i];
            const HVX_Vector     s1_f16 = hvx_vec_mul_f16_f16(z1_f16, hvx_vec_fast_sigmoid_f16(z1_f16));
            const HVX_VectorPair ps1    = hvx_vec_f16_to_f32(s1_f16);
            const HVX_Vector     o1_0   = hvx_vec_mul_f32_f32(Q6_V_lo_W(ps1), norm1_f32[2u * i + 0u]);
            const HVX_Vector     o1_1   = hvx_vec_mul_f32_f32(Q6_V_hi_W(ps1), norm1_f32[2u * i + 1u]);

            dst0[r1_idx] = hvx_vec_f32_to_f16_shuff(o0_0, o1_0);
            dst1[r1_idx] = hvx_vec_f32_to_f16_shuff(o0_1, o1_1);
        }
    } else {
        const HVX_Vector v_zero = Q6_V_vzero();
        #pragma nounroll
        for (uint32_t i = 0u; i < 64u; ++i) {
            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);

            const HVX_Vector     z0_f16 = vz0[i];
            const HVX_Vector     s0_f16 = hvx_vec_mul_f16_f16(z0_f16, hvx_vec_fast_sigmoid_f16(z0_f16));
            const HVX_VectorPair ps0    = hvx_vec_f16_to_f32(s0_f16);
            const HVX_Vector     o0_0   = hvx_vec_mul_f32_f32(Q6_V_lo_W(ps0), norm0_f32[2u * i + 0u]);
            const HVX_Vector     o0_1   = hvx_vec_mul_f32_f32(Q6_V_hi_W(ps0), norm0_f32[2u * i + 1u]);

            dst0[r1_idx] = hvx_vec_f32_to_f16_shuff(o0_0, v_zero);
            dst1[r1_idx] = hvx_vec_f32_to_f16_shuff(o0_1, v_zero);
        }
    }
}

typedef struct {
    dma_addr_t    gdn_out_addr;
    dma_addr_t    z_addr;
    const float * vtcm_snorm;
    __fp16 *      vtcm_act_in;
    uint8_t *     vtcm_scratch;
    uint32_t      n_rows;
    uint32_t      n_row_tiles;
} q35_gdn_out_prep_state_t;

static void q35_gdn_out_norm_swiglu_pack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_out_prep_state_t * st = (const q35_gdn_out_prep_state_t *) data;
    struct htp_thread_trace *        tr = th->trace;
    dma_queue *                      dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t n_row_tiles = st->n_row_tiles;
    const uint32_t total_pairs = n_row_tiles << 4;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    const uint32_t n_steps = pair_end - pair_start;

    uint8_t * worker_base = st->vtcm_scratch + (size_t) ith * (6u * Q35_GDN_INNER_PAIR_BYTES);
    uint8_t * gdn_slot[2] = {
        worker_base + 0u * Q35_GDN_INNER_PAIR_BYTES,
        worker_base + 1u * Q35_GDN_INNER_PAIR_BYTES,
    };
    uint8_t * z_slot[2] = {
        worker_base + 2u * Q35_GDN_INNER_PAIR_BYTES,
        worker_base + 3u * Q35_GDN_INNER_PAIR_BYTES,
    };
    HVX_Vector * norm0_f32 = (HVX_Vector *) (worker_base + 4u * Q35_GDN_INNER_PAIR_BYTES);
    HVX_Vector * norm1_f32 = (HVX_Vector *) (worker_base + 5u * Q35_GDN_INNER_PAIR_BYTES);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);

    {
        const uint32_t r_p0 = pair_start << 1;
        if (r_p0 < n_rows) {
            const uint32_t fetch0 = (r_p0 + 1u < n_rows) ? 2u : 1u;
            const size_t   bytes0 = (size_t) fetch0 * Q35_GDN_INNER_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(gdn_slot[0], st->gdn_out_addr + (uint64_t) r_p0 * Q35_GDN_INNER_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
            dma_queue_push(dq, dma_make_data(z_slot[0], st->z_addr + (uint64_t) r_p0 * Q35_GDN_INNER_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
        }
        if (n_steps > 1u) {
            const uint32_t r_p1 = (pair_start + 1u) << 1;
            if (r_p1 < n_rows) {
                const uint32_t fetch1 = (r_p1 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes1 = (size_t) fetch1 * Q35_GDN_INNER_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(gdn_slot[1], st->gdn_out_addr + (uint64_t) r_p1 * Q35_GDN_INNER_ROW_BYTES),
                               bytes1, bytes1, bytes1, 1u);
                dma_queue_push(dq, dma_make_data(z_slot[1], st->z_addr + (uint64_t) r_p1 * Q35_GDN_INNER_ROW_BYTES),
                               bytes1, bytes1, bytes1, 1u);
            }
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t pair_idx = pair_start + s;
        const uint32_t row0     = pair_idx << 1;
        const uint32_t row1     = row0 + 1u;
        const bool     r0_valid = (row0 < n_rows);
        const bool     r1_valid = (row1 < n_rows);

        uint8_t * cur_gdn = gdn_slot[s & 1u];
        uint8_t * cur_z   = z_slot[s & 1u];
        if (r0_valid) {
            cur_gdn = (uint8_t *) dma_queue_pop(dq).dst;
            cur_z   = (uint8_t *) dma_queue_pop(dq).dst;
        }

        const uint32_t rt      = pair_idx >> 4;
        const uint32_t r1_idx  = pair_idx & 15u;
        __fp16 *       act_row = st->vtcm_act_in + (size_t) rt * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_N_ELMS;

        if (!r0_valid) {
            q35_gdn_zero_act_row_pair(act_row, r1_idx);
        } else {
            const HVX_Vector * vw  = (const HVX_Vector *) st->vtcm_snorm;
            const HVX_Vector * vg0 = (const HVX_Vector *) cur_gdn;
            const HVX_Vector * vg1 = r1_valid ? (const HVX_Vector *) (cur_gdn + Q35_GDN_INNER_ROW_BYTES) : vg0;
            const HVX_Vector * vz0 = (const HVX_Vector *) cur_z;
            const HVX_Vector * vz1 = (const HVX_Vector *) (cur_z + Q35_GDN_INNER_ROW_BYTES);

            q35_gdn_norm128_row_pair_to_vtcm_f32(norm0_f32, norm1_f32, vg0, vg1, vw);
            q35_gdn_swiglu_pack_row_pair_from_vtcm_f32(act_row, norm0_f32, norm1_f32, vz0, vz1, r1_idx, r1_valid);
        }

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_row0 = (pair_start + next_s) << 1;
            if (next_row0 < n_rows) {
                const uint32_t fetch_next = (next_row0 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes_next = (size_t) fetch_next * Q35_GDN_INNER_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_gdn, st->gdn_out_addr + (uint64_t) next_row0 * Q35_GDN_INNER_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
                dma_queue_push(dq, dma_make_data(cur_z, st->z_addr + (uint64_t) next_row0 * Q35_GDN_INNER_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);
}

static void q35_gdn_run_out_chunk(
        struct htp_context *      ctx,
        dma_addr_t                w_out_addr,
        const q35_gdn_wt_plan_t * po,
        dma_addr_t                cur_h_chunk_addr,
        dma_addr_t                alt_h_chunk_addr,
        uint32_t                  n_rows,
        uint32_t                  n_row_tiles,
        const __fp16 *            vtcm_f16_act,
        __fp16 *                  vtcm_scales,
        uint8_t *                 vtcm_work_base) {
    dma_queue * dma = ctx->dma[0];

    const size_t hmx_out_bytes = (size_t) n_row_tiles * Q35_GDN_OUT_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_buf_bytes = hex_align_up((size_t) (n_row_tiles << 5) * Q35_GDN_OUT_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t   off = 0u;
    __fp16 * vtcm_hmx_out[2];
    __fp16 * vtcm_res_in[2];
    __fp16 * vtcm_res_out[2];
    __fp16 * w_out_f16[3];
    void *   w_out_raw[3];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = (__fp16 *) (vtcm_work_base + off); off += hmx_out_bytes;
        vtcm_res_in[b]  = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        vtcm_res_out[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
    }
    if (po->needs_dequant) {
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_out_f16[b] = (__fp16 *) (vtcm_work_base + off); off += po->fp16_buf_bytes;
            w_out_raw[b] = (void *)   (vtcm_work_base + off); off += po->raw_buf_bytes;
        }
        w_out_f16[2] = w_out_f16[0];
        w_out_raw[2] = w_out_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_out_f16[b] = (__fp16 *) (vtcm_work_base + off); off += po->fp16_buf_bytes;
            w_out_raw[b] = (void *) w_out_f16[b];
        }
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = Q35_GDN_OUT_COLS * sizeof(__fp16);

    dma_queue_push(dma,
                   dma_make_data(w_out_raw[0], w_out_addr),
                   po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    if (1u < Q35_GDN_OUT_STEPS) {
        dma_queue_push(dma,
                       dma_make_data(w_out_raw[1], w_out_addr + po->step_src_bytes),
                       po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_in[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);

    uint32_t o_slot      = 0u;
    uint32_t o_next_slot = po->needs_dequant ? 0u : 2u;

    for (uint32_t s = 0u; s < Q35_GDN_OUT_STEPS; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_o = (void *) dma_queue_pop(dma).dst;
        if (po->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_out_f16[o_slot], raw_o, Q35_GDN_OUT_COLS, Q35_GDN_K_INNER, po->type, po->div_n_k_tiles);
        }

        if (s == 0u) {
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[0], vtcm_f16_act, w_out_f16[o_slot],
                                  vtcm_scales, n_row_tiles, Q35_GDN_OUT_CT, Q35_GDN_K_TILES_INNER);
            if (2u < Q35_GDN_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[o_next_slot], w_out_addr + 2u * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }
            if (1u < Q35_GDN_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_f16_act, w_out_f16[o_slot],
                                  vtcm_scales, n_row_tiles, Q35_GDN_OUT_CT, Q35_GDN_K_TILES_INNER);

            dma_queue_pop(dma);
            if (s >= 2u) {
                dma_queue_pop(dma);
            }

            q35_gdn_out_epilogue_state_t ep_st = {
                .vtcm_hmx_out = vtcm_hmx_out[prev],
                .vtcm_res_in  = vtcm_res_in[prev],
                .vtcm_res_out = vtcm_res_out[prev],
                .n_rows       = n_rows,
            };
            q35_spmd_run(ctx, q35_gdn_out_epilogue_worker, &ep_st, Q35_N_HVX);

            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_out[prev]),
                           Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);

            const uint32_t next_w = s + 2u;
            if (next_w < Q35_GDN_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[o_next_slot], w_out_addr + (uint64_t) next_w * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }

            const uint32_t next_r = s + 1u;
            if (next_r < Q35_GDN_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[prev], cur_h_chunk_addr + (uint64_t) next_r * res_col_bytes),
                               res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        }

        o_slot      = po->needs_dequant ? (cur ^ 1u) : ((o_slot + 1u == 3u) ? 0u : (o_slot + 1u));
        o_next_slot = po->needs_dequant ? (cur ^ 1u) : ((o_next_slot + 1u == 3u) ? 0u : (o_next_slot + 1u));
    }

    {
        const uint32_t last = (Q35_GDN_OUT_STEPS - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        q35_gdn_out_epilogue_state_t ep_st = {
            .vtcm_hmx_out = vtcm_hmx_out[last],
            .vtcm_res_in  = vtcm_res_in[last],
            .vtcm_res_out = vtcm_res_out[last],
            .n_rows       = n_rows,
        };
        q35_spmd_run(ctx, q35_gdn_out_epilogue_worker, &ep_st, Q35_N_HVX);

        dma_queue_push(dma,
                       dma_make_data((alt_h_chunk_addr + (uint64_t) (Q35_GDN_OUT_STEPS - 1u) * res_col_bytes), vtcm_res_out[last]),
                       Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

static inline size_t q35_gdn_out_vtcm_req(
        uint32_t                  r_tiles,
        const q35_gdn_wt_plan_t * po) {
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t snorm_bytes  = hex_align_up(Q35_GDN_SNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t act_in_bytes = (size_t) r_tiles * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_SIZE;
    const size_t prep_scratch = (size_t) Q35_N_HVX * 6u * Q35_GDN_INNER_PAIR_BYTES;

    const size_t hmx_out   = 2u * (size_t) r_tiles * Q35_GDN_OUT_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_bufs  = 4u * hex_align_up((size_t) (r_tiles << 5) * Q35_GDN_OUT_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t wt_bytes  = 2u * (po->fp16_buf_bytes + po->raw_buf_bytes);
    const size_t out_work  = hmx_out + res_bufs + wt_bytes;

    return scales_bytes + snorm_bytes + act_in_bytes + hex_smax(prep_scratch, out_work);
}

static inline HVX_Vector q35_gdn_head128_sumsq_f32(const HVX_Vector * restrict hp) {
    const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hp[0], hp[0]);
    const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hp[1], hp[1]);
    const HVX_Vector     s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    const HVX_Vector     s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
}

static inline void q35_gdn_norm128_scale4_f16(
        HVX_Vector * restrict hp,
        HVX_Vector            scale4,
        HVX_Vector            wh0,
        HVX_Vector            wh1) {
    // scale4 lanes repeat [sc0, sc1, sc2, sc3]; broadcast each to a full FP16 vector without vextract
    const HVX_Vector     scale_h = hvx_vec_f32_to_f16(scale4, scale4);
    const HVX_Vector     v02     = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
    const HVX_Vector     v13     = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
    const HVX_VectorPair p02     = Q6_W_vdeal_VVR(v02, v02, -4);
    const HVX_VectorPair p13     = Q6_W_vdeal_VVR(v13, v13, -4);
    const HVX_Vector     sh0     = Q6_V_lo_W(p02);
    const HVX_Vector     sh2     = Q6_V_hi_W(p02);
    const HVX_Vector     sh1     = Q6_V_lo_W(p13);
    const HVX_Vector     sh3     = Q6_V_hi_W(p13);

    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);
    hp[0] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[0], sh0), wh0)), v_max_f16), v_min_f16);
    hp[1] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[1], sh0), wh1)), v_max_f16), v_min_f16);
    hp[2] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[2], sh1), wh0)), v_max_f16), v_min_f16);
    hp[3] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[3], sh1), wh1)), v_max_f16), v_min_f16);
    hp[4] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[4], sh2), wh0)), v_max_f16), v_min_f16);
    hp[5] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[5], sh2), wh1)), v_max_f16), v_min_f16);
    hp[6] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[6], sh3), wh0)), v_max_f16), v_min_f16);
    hp[7] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[7], sh3), wh1)), v_max_f16), v_min_f16);
}

static __attribute__((noinline)) void q35_gdn_out_w8a8_norm128_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vw,
        uint32_t                    n_heads) {
    const HVX_Vector v_inv_128 = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(Q35_RMS_EPS);

#if __HVX_ARCH__ >= 81
    const HVX_Vector wh0 = hvx_vec_f32_to_f16(vw[0], vw[1]);
    const HVX_Vector wh1 = hvx_vec_f32_to_f16(vw[2], vw[3]);

    // Batch 8 heads per iter (2x 4-way reduce + 2 interleaved rsqrt_f32; n_heads is a multiple of 32)
    #pragma clang loop unroll(disable)
    for (uint32_t h = 0u; h < n_heads; h += 8u) {
        HVX_Vector * hp = vg + h * 2u;

        HVX_Vector_x4 sums_a = {
            .v = {
                q35_gdn_head128_sumsq_f32(hp + 0u),
                q35_gdn_head128_sumsq_f32(hp + 2u),
                q35_gdn_head128_sumsq_f32(hp + 4u),
                q35_gdn_head128_sumsq_f32(hp + 6u),
            }
        };
        HVX_Vector sum4_a = hvx_vec_reduce_sum_f32x4(sums_a);

        HVX_Vector_x4 sums_b = {
            .v = {
                q35_gdn_head128_sumsq_f32(hp + 8u),
                q35_gdn_head128_sumsq_f32(hp + 10u),
                q35_gdn_head128_sumsq_f32(hp + 12u),
                q35_gdn_head128_sumsq_f32(hp + 14u),
            }
        };
        HVX_Vector sum4_b = hvx_vec_reduce_sum_f32x4(sums_b);

        HVX_Vector mean4_a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_a, v_inv_128), v_eps));
        HVX_Vector mean4_b = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_b, v_inv_128), v_eps));

        HVX_Vector scale4_a = hvx_vec_rsqrt_f32(mean4_a);
        HVX_Vector scale4_b = hvx_vec_rsqrt_f32(mean4_b);

        HVX_Vector * hp_w = hp;
        __asm__ volatile("" : "+r"(hp_w));
        q35_gdn_norm128_scale4_f16(hp_w + 0u, scale4_a, wh0, wh1);
        q35_gdn_norm128_scale4_f16(hp_w + 8u, scale4_b, wh0, wh1);
    }
#else
    const HVX_Vector w0 = vw[0];
    const HVX_Vector w1 = vw[1];
    const HVX_Vector w2 = vw[2];
    const HVX_Vector w3 = vw[3];

    #pragma nounroll
    for (uint32_t h = 0u; h < n_heads; ++h) {
        HVX_Vector *         hp  = vg + h * 2u;
        const HVX_VectorPair pg0 = hvx_vec_f16_to_f32(hp[0]);
        const HVX_VectorPair pg1 = hvx_vec_f16_to_f32(hp[1]);
        const HVX_Vector     s01 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg0), Q6_V_lo_W(pg0)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg0), Q6_V_hi_W(pg0)));
        const HVX_Vector     s23 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg1), Q6_V_lo_W(pg1)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg1), Q6_V_hi_W(pg1)));
        const HVX_Vector     sum = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23)));
        const HVX_Vector     sc  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum, v_inv_128), v_eps)));

        const HVX_Vector n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg0), sc)), w0));
        const HVX_Vector n1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg0), sc)), w1));
        const HVX_Vector n2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg1), sc)), w2));
        const HVX_Vector n3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg1), sc)), w3));
        hp[0]               = q35_gdn_pack_f32_to_f16_clamped(n0, n1);
        hp[1]               = q35_gdn_pack_f32_to_f16_clamped(n2, n3);
    }
#endif
}

static __attribute__((noinline)) HVX_Vector q35_gdn_out_w8a8_swiglu_half_2048_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz) {
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);
    HVX_Vector       vmax_hf   = Q6_V_vzero();

#if __HVX_ARCH__ >= 81
    // 1-vec loop allows LLVM software pipelining on v81+
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 32u; ++i) {
        const HVX_Vector z   = vz[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(z);
        const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(z, sig), vg[i]));
        const HVX_Vector o   = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
        vg[i]                = o;
        vmax_hf              = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(o, v_abs_f16));
    }
#else
    #pragma clang loop unroll(disable) pipeline(disable)
    for (uint32_t i = 0u; i < 32u; i += 2u) {
        const HVX_Vector     z0  = vz[i + 0u];
        const HVX_Vector     z1  = vz[i + 1u];
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(z0, z1);
        const HVX_Vector     r0  = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(z0, Q6_V_lo_W(sig)), vg[i + 0u]);
        const HVX_Vector     r1  = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(z1, Q6_V_hi_W(sig)), vg[i + 1u]);
        const HVX_Vector     o0  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r0, v_max_f16), v_min_f16);
        const HVX_Vector     o1  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r1, v_max_f16), v_min_f16);
        vg[i + 0u] = o0;
        vg[i + 1u] = o1;
        vmax_hf    = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(o0, v_abs_f16));
        vmax_hf    = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(o1, v_abs_f16));
    }
#endif

    return vmax_hf;
}

typedef struct {
    dma_addr_t    gdn_out_addr;
    dma_addr_t    z_addr;
    const float * vtcm_snorm;
    uint8_t *     vtcm_act_u8;
    float *       vtcm_act_scales;
    uint8_t *     vtcm_scratch;
    uint32_t      n_rows;
    uint32_t      n_rt64;
    uint32_t      mc_pad;
} q35_gdn_out_w8a8_prep_state_t;

static void q35_gdn_out_w8a8_prep_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_out_w8a8_prep_state_t * st = (const q35_gdn_out_w8a8_prep_state_t *) data;
    struct htp_thread_trace *             tr = th->trace;
    dma_queue *                           dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = st->n_rt64 << 4;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t n_steps     = q_end - q_start;
    uint8_t *      worker_base = st->vtcm_scratch + (size_t) ith * (4u * Q35_GDN_INNER_QUAD_BYTES);
    uint8_t *      gdn_slot[2] = {
        worker_base + 0u * Q35_GDN_INNER_QUAD_BYTES,
        worker_base + 1u * Q35_GDN_INNER_QUAD_BYTES,
    };
    uint8_t *      z_slot[2]   = {
        worker_base + 2u * Q35_GDN_INNER_QUAD_BYTES,
        worker_base + 3u * Q35_GDN_INNER_QUAD_BYTES,
    };

    for (uint32_t p = 0u; p < 2u && p < n_steps; ++p) {
        const uint32_t r0 = (q_start + p) << 2;
        if (r0 < n_rows) {
            const uint32_t vr    = (n_rows - r0 < 4u) ? (n_rows - r0) : 4u;
            const size_t   bytes = (size_t) vr * Q35_GDN_INNER_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(gdn_slot[p], st->gdn_out_addr + (uint64_t) r0 * Q35_GDN_INNER_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
            dma_queue_push(dq, dma_make_data(z_slot[p], st->z_addr + (uint64_t) r0 * Q35_GDN_INNER_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
        }
    }

    const HVX_Vector * restrict vw = (const HVX_Vector *) st->vtcm_snorm;

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t q          = q_start + s;
        const uint32_t row0       = q << 2;
        const uint32_t valid_rows = (row0 < n_rows) ? ((n_rows - row0 < 4u) ? (n_rows - row0) : 4u) : 0u;

        uint8_t * cur_gdn = gdn_slot[s & 1u];
        uint8_t * cur_z   = z_slot[s & 1u];
        if (valid_rows > 0u) {
            cur_gdn = (uint8_t *) dma_queue_pop(dq).dst;
            cur_z   = (uint8_t *) dma_queue_pop(dq).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t r0            = q >> 4;
        const uint32_t rg            = q & 15u;
        uint8_t *      tile_row_base = st->vtcm_act_u8 + (size_t) r0 * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_SIZE;

        if (valid_rows == 0u) {
            q35_gdn_w8a8_zero_quad_tiles(tile_row_base, st->vtcm_act_scales + row0,
                                         st->mc_pad, Q35_GDN_NGROUPS, Q35_GDN_K_TILES_INNER, rg);
        } else {
            q35_gdn_out_w8a8_norm128_inplace((HVX_Vector *) cur_gdn, vw, valid_rows * Q35_GDN_N_HEAD_V);

            HVX_Vector vmax_g0[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            HVX_Vector vmax_g1[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (uint32_t k = 0u; k < valid_rows; ++k) {
                HVX_Vector *       vg_row = (HVX_Vector *) (cur_gdn + (size_t) k * Q35_GDN_INNER_ROW_BYTES);
                const HVX_Vector * vz_row = (const HVX_Vector *) (cur_z + (size_t) k * Q35_GDN_INNER_ROW_BYTES);
                vmax_g0[k] = q35_gdn_out_w8a8_swiglu_half_2048_inplace(vg_row,       vz_row);
                vmax_g1[k] = q35_gdn_out_w8a8_swiglu_half_2048_inplace(vg_row + 32u, vz_row + 32u);
            }

            const __fp16 * p0 = (const __fp16 *) cur_gdn;
            const __fp16 * p1 = (valid_rows > 1u) ? (const __fp16 *) (cur_gdn + 1u * Q35_GDN_INNER_ROW_BYTES) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (const __fp16 *) (cur_gdn + 2u * Q35_GDN_INNER_ROW_BYTES) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (const __fp16 *) (cur_gdn + 3u * Q35_GDN_INNER_ROW_BYTES) : p0;

            q35_gdn_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base,
                st->vtcm_act_scales + row0,
                p0, p1, p2, p3,
                vmax_g0[0], vmax_g0[1], vmax_g0[2], vmax_g0[3],
                rg, 32u, valid_rows);

            q35_gdn_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base + (size_t) HTP_MM_HMX_W8A8_KGROUP_TILES * HTP_MM_HMX_TILE_SIZE,
                st->vtcm_act_scales + st->mc_pad + row0,
                p0 + Q35_GDN_SB_COLS, p1 + Q35_GDN_SB_COLS, p2 + Q35_GDN_SB_COLS, p3 + Q35_GDN_SB_COLS,
                vmax_g1[0], vmax_g1[1], vmax_g1[2], vmax_g1[3],
                rg, 32u, valid_rows);
        }

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_r0 = (q_start + next_s) << 2;
            if (next_r0 < n_rows) {
                const uint32_t vr_n    = (n_rows - next_r0 < 4u) ? (n_rows - next_r0) : 4u;
                const size_t   bytes_n = (size_t) vr_n * Q35_GDN_INNER_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_gdn, st->gdn_out_addr + (uint64_t) next_r0 * Q35_GDN_INNER_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
                dma_queue_push(dq, dma_make_data(cur_z, st->z_addr + (uint64_t) next_r0 * Q35_GDN_INNER_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
            }
        }
    }
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    const __fp16 *  vtcm_res_in;
    __fp16 *        vtcm_res_out;
    uint32_t        res_out_vec_stride;
    uint32_t        out_cols;
    uint32_t        n_rows;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
} q35_gdn_w8a8_out_ep_state_t;

// Fused 2-group lo+hi tile dequant + residual add + FP16 pack keeping lo0..3 in registers
static __attribute__((noinline)) void q35_gdn_w8a8_eval_2g_blk_add_pack_f16(
        const uint8_t * restrict    p0_lo,
        const uint8_t * restrict    p1_lo,
        const float * restrict      dw0,
        const float * restrict      dw1,
        const uint32_t * restrict   da0,
        const uint32_t * restrict   da1,
        const HVX_Vector * restrict res_in,
        HVX_Vector * restrict       res_out,
        uint32_t                    in_vec_stride,
        uint32_t                    out_vec_stride,
        uint32_t                    n_rows_blk) {
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_dw0_lo  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 0u));
    const HVX_Vector v_dw1_lo  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw0 + 32u));
    const HVX_Vector v_dw0_hi  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw1 + 0u));
    const HVX_Vector v_dw1_hi  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw1 + 32u));
    const uint8_t *  p0_hi     = p0_lo + 2u * HTP_MM_HMX_TILE_SIZE;
    const uint8_t *  p1_hi     = p1_lo + 2u * HTP_MM_HMX_TILE_SIZE;
    const uint32_t   n_full    = n_rows_blk >> 2;
    const uint32_t   tail      = n_rows_blk & 3u;

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_full; ++q) {
        const uint32_t a0_0 = da0[0];
        const uint32_t a0_1 = da0[1];
        const uint32_t a0_2 = da0[2];
        const uint32_t a0_3 = da0[3];
        const uint32_t a1_0 = da1[0];
        const uint32_t a1_1 = da1[1];
        const uint32_t a1_2 = da1[2];
        const uint32_t a1_3 = da1[3];

        const HVX_VectorPair lo_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_lo, sign_80),
            *(const HVX_Vector *) (p0_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_lo, sign_80),
            *(const HVX_Vector *) (p1_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_0));
        const HVX_VectorPair lo_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_0));
        const HVX_VectorPair lo_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_1));
        const HVX_VectorPair lo_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_1));

        const HVX_Vector lo0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_01)), a0_0), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_01)), a1_0), v_dw1_lo));
        const HVX_Vector lo1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_01)), a0_1), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_01)), a1_1), v_dw1_lo));
        const HVX_Vector lo2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_23)), a0_2), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_23)), a1_2), v_dw1_lo));
        const HVX_Vector lo3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_23)), a0_3), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_23)), a1_3), v_dw1_lo));

        const HVX_VectorPair hi_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_hi, sign_80),
            *(const HVX_Vector *) (p0_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_hi, sign_80),
            *(const HVX_Vector *) (p1_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_0));
        const HVX_VectorPair hi_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_0));
        const HVX_VectorPair hi_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_1));
        const HVX_VectorPair hi_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_01)), a0_0), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_01)), a1_0), v_dw1_hi));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_01)), a0_1), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_01)), a1_1), v_dw1_hi));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_23)), a0_2), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_23)), a1_2), v_dw1_hi));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_23)), a0_3), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_23)), a1_3), v_dw1_hi));

        const HVX_VectorPair r0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[0u * in_vec_stride]), v_one_f16);
        res_out[0u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo0, Q6_V_lo_W(r0)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi0, Q6_V_hi_W(r0)));

        const HVX_VectorPair r1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[1u * in_vec_stride]), v_one_f16);
        res_out[1u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo1, Q6_V_lo_W(r1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi1, Q6_V_hi_W(r1)));

        const HVX_VectorPair r2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[2u * in_vec_stride]), v_one_f16);
        res_out[2u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo2, Q6_V_lo_W(r2)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi2, Q6_V_hi_W(r2)));

        const HVX_VectorPair r3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[3u * in_vec_stride]), v_one_f16);
        res_out[3u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo3, Q6_V_lo_W(r3)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi3, Q6_V_hi_W(r3)));

        p0_lo   += 128u;
        p1_lo   += 128u;
        p0_hi   += 128u;
        p1_hi   += 128u;
        da0     += 4u;
        da1     += 4u;
        res_in  += 4u * in_vec_stride;
        res_out += 4u * out_vec_stride;
    }

    if (tail > 0u) {
        const HVX_VectorPair lo_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_lo, sign_80),
            *(const HVX_Vector *) (p0_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_lo, sign_80),
            *(const HVX_Vector *) (p1_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_0));
        const HVX_VectorPair lo_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_0));
        const HVX_VectorPair lo_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_i16_1));
        const HVX_VectorPair lo_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_i16_1));

        const HVX_VectorPair hi_i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0_hi, sign_80),
            *(const HVX_Vector *) (p0_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1_hi, sign_80),
            *(const HVX_Vector *) (p1_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair hi_p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_0));
        const HVX_VectorPair hi_p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_0));
        const HVX_VectorPair hi_p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_i16_1));
        const HVX_VectorPair hi_p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_i16_1));

        const HVX_Vector lo0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_01)), da0[0]), v_dw0_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_01)), da1[0]), v_dw1_lo));
        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_01)), da0[0]), v_dw0_hi),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_01)), da1[0]), v_dw1_hi));
        const HVX_VectorPair r0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[0u * in_vec_stride]), v_one_f16);
        res_out[0u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo0, Q6_V_lo_W(r0)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi0, Q6_V_hi_W(r0)));

        if (tail > 1u) {
            const HVX_Vector lo1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p0_01)), da0[1]), v_dw0_lo),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_p1_01)), da1[1]), v_dw1_lo));
            const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p0_01)), da0[1]), v_dw0_hi),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_p1_01)), da1[1]), v_dw1_hi));
            const HVX_VectorPair r1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[1u * in_vec_stride]), v_one_f16);
            res_out[1u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
                Q6_Vqf32_vadd_Vqf32Vqf32(lo1, Q6_V_lo_W(r1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(hi1, Q6_V_hi_W(r1)));
        }
        if (tail > 2u) {
            const HVX_Vector lo2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p0_23)), da0[2]), v_dw0_lo),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_p1_23)), da1[2]), v_dw1_lo));
            const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p0_23)), da0[2]), v_dw0_hi),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_p1_23)), da1[2]), v_dw1_hi));
            const HVX_VectorPair r2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[2u * in_vec_stride]), v_one_f16);
            res_out[2u * out_vec_stride] = q35_gdn_pack_qf32_to_f16_clamped(
                Q6_Vqf32_vadd_Vqf32Vqf32(lo2, Q6_V_lo_W(r2)),
                Q6_Vqf32_vadd_Vqf32Vqf32(hi2, Q6_V_hi_W(r2)));
        }
    }
}

static void q35_gdn_w8a8_out_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_gdn_w8a8_out_ep_state_t * st = (const q35_gdn_w8a8_out_ep_state_t *) data;
    struct htp_thread_trace *           tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = (n_rows + 3u) >> 2;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t r_start            = q_start << 2;
    const uint32_t r_end              = hex_smin(n_rows, q_end << 2);
    const uint32_t out_ct             = st->out_cols >> 5;
    const uint32_t n_cp               = st->out_cols >> 6;
    const size_t   row_tile_stride    = (size_t) out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   group_stride       = (size_t) st->n_rt64 * row_tile_stride;
    const uint32_t res_out_vec_stride = st->res_out_vec_stride;

    const HVX_Vector * restrict res_in  = (const HVX_Vector *) st->vtcm_res_in;
    HVX_Vector * restrict       res_out = (HVX_Vector *) st->vtcm_res_out;
    uint32_t da_buf[2][32] __attribute__((aligned(128)));

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, r_start);

    for (uint32_t r_base = r_start; r_base < r_end; ) {
        const uint32_t r_blk     = r_base >> 5;
        const uint32_t r_step    = hex_smin(r_end - r_base, 32u - (r_base & 31u));
        const uint32_t r_blk_end = r_base + r_step;
        uint32_t (*da_ptr)[32]   = q35_gdn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, 2u);

        const size_t       r0      = r_base >> 6;
        const size_t       rg0     = (r_base & 63u) >> 2;
        const size_t       lane0   = r_base & 31u;
        const size_t       base_r  = r0 * row_tile_stride + rg0 * 128u;
        const HVX_Vector * in_row0 = res_in  + (size_t) r_base * n_cp;
        HVX_Vector *       dst_r0  = res_out + (size_t) r_base * res_out_vec_stride;

        #pragma clang loop unroll(disable)
        for (uint32_t cp = 0u; cp < n_cp; ++cp) {
            const uint32_t  ct0   = cp << 1;
            const float *   dw0   = st->vtcm_wt_scales + (size_t) ct0 * 64u;
            const float *   dw1   = dw0 + 64u;
            const uint8_t * p0_lo = st->vtcm_hmx_out + base_r + (size_t) ct0 * 2u * HTP_MM_HMX_TILE_SIZE;

            q35_gdn_w8a8_eval_2g_blk_add_pack_f16(
                p0_lo, p0_lo + group_stride, dw0, dw1,
                &da_ptr[0][lane0], &da_ptr[1][lane0],
                in_row0 + cp, dst_r0 + cp,
                n_cp, res_out_vec_stride, r_blk_end - r_base);
        }
        r_base = r_blk_end;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, r_start);
}

static void q35_gdn_w8a8_run_out_chunk(
        struct htp_context *           ctx,
        dma_addr_t                     w_out_addr,
        const q35_gdn_w8a8_wt_plan_t * po,
        uint32_t                       out_cols,
        dma_addr_t                     cur_h_chunk_addr,
        dma_addr_t                     alt_h_chunk_addr,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const uint8_t *                vtcm_act_u8,
        const float *                  vtcm_act_scales,
        uint8_t *                      vtcm_work_base,
        bool                           vtcm_handoff,
        uint8_t *                      vtcm_next_u8,
        float *                        vtcm_next_scales,
        dma_addr_t                     next_norm_addr,
        bool                           preissued_w) {
    dma_queue *    dma           = ctx->dma[0];
    const uint32_t mc_pad        = n_rt64 << 6;
    const uint32_t out_ct        = out_cols >> 5;
    const uint32_t out_steps     = (out_cols == 128u) ? 20u : 40u;
    const uint32_t res_out_str   = vtcm_handoff ? 40u : (out_cols >> 6);
    const size_t   hmx_out_bytes = (size_t) Q35_GDN_NGROUPS * n_rt64 * out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   res_buf_bytes = hex_align_up((size_t) mc_pad * out_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_res_buf[2];
    uint8_t * w_out_rescaled[2];
    void *    w_out_raw[2];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = vtcm_work_base + off; off += hmx_out_bytes;
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_res_buf[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
        w_out_rescaled[b] = vtcm_work_base + off; off += po->rescaled_buf_bytes;
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
        w_out_raw[b] = (void *) (vtcm_work_base + off); off += po->raw_buf_bytes;
    }

    __fp16 * vtcm_alt_h = NULL;
    float *  vtcm_pnorm = NULL;
    if (vtcm_handoff) {
        const size_t alt_h_bytes = hex_align_up((size_t) mc_pad * Q35_GDN_EMBD_ROW_BYTES, HTP_MM_HMX_TILE_SIZE);
        vtcm_alt_h               = (__fp16 *) (vtcm_work_base + off); off += alt_h_bytes;
        vtcm_pnorm               = (float *) (vtcm_work_base + off);
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = out_cols * sizeof(__fp16);

    if (!preissued_w) {
        dma_queue_push(dma,
                       dma_make_data(w_out_raw[0], w_out_addr),
                       po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
        if (1u < out_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_out_raw[1], w_out_addr + po->step_src_bytes),
                           po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
        }
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_buf[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);

    for (uint32_t s = 0u; s < out_steps; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_o = (void *) dma_queue_pop(dma).dst;
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_out_rescaled[cur], po->weight_bias_offset, po->weight_scales_offset,
            raw_o, out_cols, Q35_GDN_K_INNER, Q35_GDN_NGROUPS,
            &po->div_n_groups, po->aligned_tile_size, po->type);

        if (s == 0u) {
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_u8, w_out_rescaled[0],
                po->weight_bias_offset, n_rt64, out_ct, Q35_GDN_K_TILES_INNER, Q35_GDN_NGROUPS);
            if (2u < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[0], w_out_addr + 2u * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }
            if (1u < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_buf[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_out_rescaled[cur],
                po->weight_bias_offset, n_rt64, out_ct, Q35_GDN_K_TILES_INNER, Q35_GDN_NGROUPS);

            dma_queue_pop(dma); // pop r_{s-1}
            if (!vtcm_handoff && s >= 2u) {
                dma_queue_pop(dma); // pop out_{s-2}, freeing vtcm_res_buf[cur]
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_buf[cur], cur_h_chunk_addr + (uint64_t) s * res_col_bytes),
                               res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }

            q35_gdn_w8a8_out_ep_state_t ep_st = {
                .vtcm_hmx_out       = vtcm_hmx_out[prev],
                .vtcm_act_scales    = vtcm_act_scales,
                .vtcm_wt_scales     = (const float *) (w_out_rescaled[prev] + po->weight_scales_offset),
                .vtcm_res_in        = vtcm_res_buf[prev],
                .vtcm_res_out       = vtcm_handoff ? (vtcm_alt_h + (size_t) (s - 1u) * out_cols) : vtcm_res_buf[prev],
                .res_out_vec_stride = res_out_str,
                .out_cols           = out_cols,
                .n_rows             = n_rows,
                .n_rt64             = n_rt64,
                .mc_pad             = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_out_epilogue_worker, &ep_st, Q35_N_HVX);

            if (!vtcm_handoff) {
                dma_queue_push(dma,
                               dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_buf[prev]),
                               Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
            }

            const uint32_t next_w = s + 2u;
            if (next_w < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[cur], w_out_addr + (uint64_t) next_w * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }

            if (vtcm_handoff) {
                const uint32_t next_r = s + 1u;
                if (next_r < out_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(vtcm_res_buf[prev], cur_h_chunk_addr + (uint64_t) next_r * res_col_bytes),
                                   res_col_bytes, Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
                }
            }
        }
    }

    {
        const uint32_t last = (out_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        if (!vtcm_handoff) {
            dma_queue_pop(dma);
        }

        q35_gdn_w8a8_out_ep_state_t ep_st = {
            .vtcm_hmx_out       = vtcm_hmx_out[last],
            .vtcm_act_scales    = vtcm_act_scales,
            .vtcm_wt_scales     = (const float *) (w_out_rescaled[last] + po->weight_scales_offset),
            .vtcm_res_in        = vtcm_res_buf[last],
            .vtcm_res_out       = vtcm_handoff ? (vtcm_alt_h + (size_t) (out_steps - 1u) * out_cols) : vtcm_res_buf[last],
            .res_out_vec_stride = res_out_str,
            .out_cols           = out_cols,
            .n_rows             = n_rows,
            .n_rt64             = n_rt64,
            .mc_pad             = mc_pad,
        };
        q35_spmd_run(ctx, q35_gdn_w8a8_out_epilogue_worker, &ep_st, Q35_N_HVX);

        if (vtcm_handoff) {
            dma_sync_read(dma, vtcm_pnorm, next_norm_addr, Q35_GDN_ANORM_BYTES);
            // Overlap contiguous alt_h DDR write with next-sublayer norm + U8 SM quant from VTCM
            dma_queue_push(dma,
                           dma_make_data(alt_h_chunk_addr, vtcm_alt_h),
                           Q35_GDN_EMBD_ROW_BYTES, Q35_GDN_EMBD_ROW_BYTES, Q35_GDN_EMBD_ROW_BYTES, n_rows);

            q35_gdn_w8a8_handoff_norm_state_t hst = {
                .vtcm_alt_h       = vtcm_alt_h,
                .vtcm_pnorm       = vtcm_pnorm,
                .vtcm_next_u8     = vtcm_next_u8,
                .vtcm_next_scales = vtcm_next_scales,
                .vtcm_scratch     = vtcm_work_base,
                .n_rows           = n_rows,
                .n_rt64           = n_rt64,
                .mc_pad           = mc_pad,
            };
            q35_spmd_run(ctx, q35_gdn_w8a8_handoff_norm_worker, &hst, Q35_N_HVX);
            dma_queue_pop(dma);
        } else {
            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (out_steps - 1u) * res_col_bytes), vtcm_res_buf[last]),
                           Q35_GDN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
            dma_queue_pop(dma);
        }
    }
}

static inline size_t q35_gdn_w8a8_out_vtcm_req(
        uint32_t                       r64,
        uint32_t                       out_cols,
        const q35_gdn_w8a8_wt_plan_t * po,
        bool                           vtcm_handoff) {
    const uint32_t mc_pad       = r64 << 6;
    const uint32_t out_ct       = out_cols >> 5;
    const size_t   snorm_bytes  = hex_align_up(Q35_GDN_SNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   act_u8_bytes = (size_t) r64 * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_GDN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   prep_scratch = (size_t) Q35_N_HVX * 4u * Q35_GDN_INNER_QUAD_BYTES;

    const size_t hmx_out  = 2u * (size_t) Q35_GDN_NGROUPS * r64 * out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t res_bufs = 2u * hex_align_up((size_t) mc_pad * out_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t wt_bytes = 2u * (po->rescaled_buf_bytes + po->raw_buf_bytes);
    const size_t handoff_extra = vtcm_handoff
                                     ? (hex_align_up((size_t) mc_pad * Q35_GDN_EMBD_ROW_BYTES, HTP_MM_HMX_TILE_SIZE) +
                                        hex_align_up(Q35_GDN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE))
                                     : 0u;
    const size_t out_work = hmx_out + res_bufs + wt_bytes + handoff_extra;

    return snorm_bytes + act_u8_bytes + act_sc_bytes + hex_smax(prep_scratch, out_work);
}

static uint32_t q35_stage_gdn_out_prefill_w8a8(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint64_t                  gdn_out_addr,
        uint64_t                  z_addr,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        const q35_wt_desc *       next_norm_desc,
        bool *                    preq_u8_in_vtcm_out) {
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    if (preq_u8_in_vtcm_out != NULL) {
        *preq_u8_in_vtcm_out = false;
    }

    const dma_addr_t w_snorm_addr = weights_addrs[lw->ssm_norm.slab_idx] + lw->ssm_norm.off;
    const dma_addr_t w_out_addr   = weights_addrs[lw->ssm_out.slab_idx]  + lw->ssm_out.off;

    const struct fastdiv_values div_g2 = { 1u, 1u };

    const uint32_t r64_total   = (m_rows + 63u) >> 6;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    static const uint32_t out_cands[2] = { 128u, 64u };
    uint32_t              out_cols     = 64u;
    uint32_t              r64_out      = 0u;
    uint32_t              best_chunks  = UINT32_MAX;
    q35_gdn_w8a8_wt_plan_t po;
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t         sc = out_cands[ci];
        q35_gdn_w8a8_wt_plan_t cand;
        q35_gdn_w8a8_init_wt_plan(&cand, (int) lw->ssm_out.type, Q35_GDN_K_INNER, sc, Q35_GDN_NGROUPS, div_g2);
        uint32_t r = r64_total;
        while (r > 1u && q35_gdn_w8a8_out_vtcm_req(r, sc, &cand, false) > vtcm_budget) {
            --r;
        }
        if (q35_gdn_w8a8_out_vtcm_req(r, sc, &cand, false) <= vtcm_budget) {
            const uint32_t n_chunks = (r64_total + r - 1u) / r;
            if (n_chunks < best_chunks) {
                best_chunks = n_chunks;
                out_cols    = sc;
                r64_out     = (r64_total + n_chunks - 1u) / n_chunks;
                po          = cand;
            }
        }
    }
    if (r64_out == 0u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const bool vtcm_handoff = (next_norm_desc != NULL) && (preq_u8_in_vtcm_out != NULL) &&
                              (r64_out == r64_total) &&
                              (q35_gdn_w8a8_out_vtcm_req(r64_total, out_cols, &po, true) <= vtcm_budget);

    const uint32_t mc_out       = r64_out << 6;
    const size_t   snorm_bytes  = hex_align_up(Q35_GDN_SNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   act_u8_bytes = (size_t) r64_out * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_GDN_NGROUPS * mc_out * sizeof(float), HTP_MM_HMX_TILE_SIZE);

    size_t    off             = 0u;
    float *   vtcm_snorm      = (float *) (vtcm_base + off); off += snorm_bytes;
    uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
    float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
    uint8_t * vtcm_work       = vtcm_base + off;

    uint8_t *  vtcm_next_u8     = vtcm_base;
    float *    vtcm_next_scales = (float *) (vtcm_base + (size_t) r64_out * Q35_GDN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE);
    dma_addr_t next_norm_addr   = vtcm_handoff ? (weights_addrs[next_norm_desc->slab_idx] + next_norm_desc->off) : 0u;

    dma_sync_read(ctx->dma[0], vtcm_snorm, w_snorm_addr, Q35_GDN_SNORM_BYTES);

    const size_t   prep_scratch = (size_t) Q35_N_HVX * 4u * Q35_GDN_INNER_QUAD_BYTES;
    const uint32_t out_ct       = out_cols >> 5;

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_out) {
        const uint32_t n_rows = (m0 + mc_out <= m_rows) ? mc_out : (m_rows - m0);
        const uint32_t n_rt64 = (n_rows + 63u) >> 6;
        const uint32_t mc_pad = n_rt64 << 6;

        const size_t w_raw_off  = 2u * (size_t) Q35_GDN_NGROUPS * n_rt64 * out_ct * 2u * HTP_MM_HMX_TILE_SIZE +
                                  2u * hex_align_up((size_t) mc_pad * out_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE) +
                                  2u * po.rescaled_buf_bytes;
        const bool   preissue_w = (w_raw_off >= prep_scratch);

        if (preissue_w) {
            dma_queue_push(ctx->dma[0],
                           dma_make_data(vtcm_work + w_raw_off, w_out_addr),
                           po.aligned_tile_size, po.tile_size, po.tile_size, po.dma_height);
            dma_queue_push(ctx->dma[0],
                           dma_make_data(vtcm_work + w_raw_off + po.raw_buf_bytes, w_out_addr + po.step_src_bytes),
                           po.aligned_tile_size, po.tile_size, po.tile_size, po.dma_height);
            dma_queue_save(ctx->dma[0]);
        }

        q35_gdn_out_w8a8_prep_state_t prep_st = {
            .gdn_out_addr    = gdn_out_addr + (uint64_t) m0 * Q35_GDN_INNER_ROW_BYTES,
            .z_addr          = z_addr       + (uint64_t) m0 * Q35_GDN_INNER_ROW_BYTES,
            .vtcm_snorm      = vtcm_snorm,
            .vtcm_act_u8     = vtcm_act_u8,
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_scratch    = vtcm_work,
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
        };
        q35_spmd_run(ctx, q35_gdn_out_w8a8_prep_worker, &prep_st, Q35_N_HVX);

        if (preissue_w) {
            dma_queue_restore(ctx->dma[0]);
        }

        q35_gdn_w8a8_run_out_chunk(
            ctx,
            w_out_addr,
            &po,
            out_cols,
            cur_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
            alt_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
            n_rows,
            n_rt64,
            vtcm_act_u8,
            vtcm_act_scales,
            vtcm_work,
            vtcm_handoff,
            vtcm_next_u8,
            vtcm_next_scales,
            next_norm_addr,
            preissue_w);
    }

    if (vtcm_handoff) {
        *preq_u8_in_vtcm_out = true;
    }

    *cur_h_addr_io = alt_h_addr;
    *alt_h_addr_io = cur_h_addr;

    return Q35_STATUS_OK;
}

uint32_t q35_stage_gdn_out_prefill_hmx(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint64_t                  gdn_out_addr,
        uint64_t                  z_addr,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        const q35_wt_desc *       next_norm_desc,
        bool *                    preq_u8_in_vtcm_out) {
    const bool use_w8a8 = env->step_ops->use_w8a8;
    if (use_w8a8 && htp_is_int_hmx_weight_type((int) lw->ssm_out.type)) {
        return q35_stage_gdn_out_prefill_w8a8(
            env, lw, m_rows, gdn_out_addr, z_addr, cur_h_addr_io, alt_h_addr_io,
            next_norm_desc, preq_u8_in_vtcm_out);
    }
    if (preq_u8_in_vtcm_out != NULL) {
        *preq_u8_in_vtcm_out = false;
    }

    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    const dma_addr_t w_snorm_addr = weights_addrs[lw->ssm_norm.slab_idx] + lw->ssm_norm.off;
    const dma_addr_t w_out_addr   = weights_addrs[lw->ssm_out.slab_idx]  + lw->ssm_out.off;

    q35_gdn_wt_plan_t po;
    q35_gdn_init_wt_plan(&po, (int) lw->ssm_out.type, Q35_GDN_K_INNER, Q35_GDN_OUT_COLS);

    const uint32_t r_total     = (m_rows + 31u) >> 5;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    uint32_t r_out = r_total;
    while (r_out > 1u && q35_gdn_out_vtcm_req(r_out, &po) > vtcm_budget) {
        --r_out;
    }
    if (q35_gdn_out_vtcm_req(r_out, &po) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_out       = r_out << 5;
    const size_t   scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t   snorm_bytes  = hex_align_up(Q35_GDN_SNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   act_in_bytes = (size_t) r_out * Q35_GDN_K_TILES_INNER * HTP_MM_HMX_TILE_SIZE;

    __fp16 *  vtcm_scales = (__fp16 *) vtcm_base;
    float *   vtcm_snorm  = (float *)  (vtcm_base + scales_bytes);
    __fp16 *  vtcm_act_in = (__fp16 *) (vtcm_base + scales_bytes + snorm_bytes);
    uint8_t * vtcm_work   = vtcm_base + scales_bytes + snorm_bytes + act_in_bytes;

    q35_hmx_init_unit_scales(vtcm_scales);
    dma_sync_read(ctx->dma[0], vtcm_snorm, w_snorm_addr, Q35_GDN_SNORM_BYTES);

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_out) {
        const uint32_t n_rows = (m0 + mc_out <= m_rows) ? mc_out : (m_rows - m0);
        const uint32_t n_rt   = (n_rows + 31u) >> 5;

        q35_gdn_out_prep_state_t prep_st = {
            .gdn_out_addr = gdn_out_addr + (uint64_t) m0 * Q35_GDN_INNER_ROW_BYTES,
            .z_addr       = z_addr       + (uint64_t) m0 * Q35_GDN_INNER_ROW_BYTES,
            .vtcm_snorm   = vtcm_snorm,
            .vtcm_act_in  = vtcm_act_in,
            .vtcm_scratch = vtcm_work,
            .n_rows       = n_rows,
            .n_row_tiles  = n_rt,
        };
        q35_spmd_run(ctx, q35_gdn_out_norm_swiglu_pack_worker, &prep_st, Q35_N_HVX);

        q35_gdn_run_out_chunk(
            ctx,
            w_out_addr,
            &po,
            cur_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
            alt_h_addr + (uint64_t) m0 * Q35_GDN_EMBD_ROW_BYTES,
            n_rows,
            n_rt,
            vtcm_act_in,
            vtcm_scales,
            vtcm_work);
    }

    *cur_h_addr_io = alt_h_addr;
    *alt_h_addr_io = cur_h_addr;

    return Q35_STATUS_OK;
}

// -----------------------------------------------------------------------------
// Gated delta net HMX/HVX ops (merged from gated-delta-net-ops.c)
// -----------------------------------------------------------------------------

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
    // q_norm [16][T][128], k_norm [16][T][128], v_out [32][T][128] are head-major for flat 1D burst DMAs
    const uint32_t head_bytes  = Q35_GDN_D_HEAD * (uint32_t) sizeof(__fp16);
    const uint64_t head_stride = (uint64_t) n_tokens * head_bytes;
    const uint32_t chunk_bytes = chunk_size * head_bytes;

    const dma_addr_t q_dma = q_addr + (uint64_t) iq1 * head_stride + (uint64_t) t_chunk * head_bytes;
    const dma_addr_t k_dma = k_addr + (uint64_t) ik1 * head_stride + (uint64_t) t_chunk * head_bytes;
    const dma_addr_t v_dma = v_addr + (uint64_t) iv1 * head_stride + (uint64_t) t_chunk * head_bytes;

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), chunk_bytes, chunk_bytes, chunk_bytes, 1u);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), chunk_bytes, chunk_bytes, chunk_bytes, 1u);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), chunk_bytes, chunk_bytes, chunk_bytes, 1u);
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
                const HVX_Vector     d0   = Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(vp_v), t_vi0[r1]);
                const HVX_Vector     d1   = Q6_Vqf16_vsub_VhfVhf(Q6_V_hi_W(vp_v), t_vi1[r1]);

                t_vp0[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d0, v_beta_pair));
                t_vp1[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(d1, v_beta_pair));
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
                        const uint32_t r = g * 4u + j;
                        const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                        const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);

                        const HVX_Vector s0_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 0),  v_l_final), Q6_V_lo_W(p_t0)));
                        const HVX_Vector s0_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s0 + 32), v_l_final), Q6_V_lo_W(p_t1)));
                        const HVX_Vector s1_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 0),  v_l_final), Q6_V_hi_W(p_t0)));
                        const HVX_Vector s1_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(s1 + 32), v_l_final), Q6_V_hi_W(p_t1)));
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
                    float *  s1 = s0 + S_v;
                    __fp16 * o1 = o0 + S_v;
                    const HVX_VectorPair p_t0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], v_one_hf);
                    const HVX_VectorPair p_t1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], v_one_hf);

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

int q35_stage_gdn_conv_rec_range(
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

int q35_stage_gdn_conv_rec(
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

// -----------------------------------------------------------------------------
// SSM conv and scalar gate ops (merged from ssm-conv.c)
// -----------------------------------------------------------------------------

#define Q35_GDN_WORKER_CH       1024u
#define Q35_GDN_WORKER_VECS_F32 32u
#define Q35_GDN_WORKER_VECS_F16 16u
#define Q35_GDN_WORKER_Q        256u
#define Q35_GDN_WORKER_K        256u
#define Q35_GDN_WORKER_V        512u
#define Q35_GDN_CHUNK_TOK       64u

struct q35_gdn_pre_core_ctx {
    struct htp_context * ctx;
    uint32_t             n_tokens;
    uint64_t             beta_raw_addr;
    uint64_t             alpha_raw_addr;
    uint64_t             dt_bias_addr;
    uint64_t             ssm_a_addr;
    uint64_t             beta_out_addr;
    uint64_t             gate_out_addr;
    uint64_t             qkv_addr;
    uint64_t             conv_w_addr;
    uint64_t             conv_state_addr;
    uint64_t             conv_worker_bytes;
    uint64_t             q_norm_addr;
    uint64_t             k_norm_addr;
    uint64_t             v_out_addr;
    uint32_t             w_start;
    uint32_t             w_count;
};

static __attribute__((noinline)) void hvx_gdn_widen_scalar_gates_f16(
        const HVX_Vector * restrict v_in_f16,
        HVX_Vector * restrict       v_out_f32,
        uint32_t                    n_tok) {
    const uint32_t n_pairs = (n_tok + 1u) >> 1;
    for (uint32_t i = 0; i < n_pairs; ++i) {
        HVX_VectorPair p          = hvx_vec_f16_to_f32(v_in_f16[i]);
        v_out_f32[2u * i + 0u]    = Q6_V_lo_W(p);
        if (2u * i + 1u < n_tok) {
            v_out_f32[2u * i + 1u] = Q6_V_hi_W(p);
        }
    }
}

static __attribute__((noinline)) void hvx_gdn_beta_vec(
        HVX_Vector * restrict       v_dst,
        const HVX_Vector * restrict v_src,
        uint32_t                    nvec) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    #pragma unroll(2)
    for (uint32_t i = 0; i < nvec; ++i) {
        v_dst[i] = hvx_vec_fast_sigmoid_f32_guard(v_src[i], one, max_exp, min_exp);
    }
}

static __attribute__((noinline)) void hvx_gdn_softplus_vec(
        HVX_Vector * restrict       v_dst,
        const HVX_Vector * restrict v_src,
        uint32_t                    nvec) {
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector x             = v_src[i];
        HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, hvx_vec_splat_f32(20.0f));
        HVX_Vector expx          = hvx_vec_exp_f32(x);
        HVX_Vector logv          = hvx_vec_log_f32(hvx_vec_add_f32_f32(hvx_vec_splat_f32(1.0f), expx));
        v_dst[i]                 = Q6_V_vmux_QVV(pred_gt20, x, logv);
    }
}

static __attribute__((noinline)) void hvx_gdn_scalar_gates_chunk(
        const HVX_Vector * restrict v_beta_raw,
        HVX_Vector * restrict       v_alpha_raw,
        HVX_Vector                  v_dt_bias,
        HVX_Vector                  v_ssm_a,
        HVX_Vector * restrict       v_beta_out,
        HVX_Vector * restrict       v_gate_out,
        uint32_t                    n_tok) {
    hvx_gdn_beta_vec(v_beta_out, v_beta_raw, n_tok);

    for (uint32_t t = 0; t < n_tok; ++t) {
        v_alpha_raw[t] = hvx_vec_add_f32_f32(v_alpha_raw[t], v_dt_bias);
    }

    hvx_gdn_softplus_vec(v_gate_out, v_alpha_raw, n_tok);

    for (uint32_t t = 0; t < n_tok; ++t) {
        v_gate_out[t] = hvx_vec_mul_f32_f32(v_gate_out[t], v_ssm_a);
    }
}

static __attribute__((noinline)) void hvx_gdn_conv4_strip_f16(
        const HVX_Vector * restrict x_win_f16,
        const HVX_Vector * restrict w_buf_f32,
        HVX_Vector * restrict       dst_f16,
        uint32_t                    ch_vec_off_f16,
        uint32_t                    n_ch_vecs_f16,
        uint32_t                    nt) {
    for (uint32_t v = 0u; v < n_ch_vecs_f16; ++v) {
        const uint32_t     w_idx = 2u * (ch_vec_off_f16 + v);
        const HVX_Vector * xp    = x_win_f16 + ch_vec_off_f16 + v;
        // Write head-major [n_heads][nt][2 vectors] so each head is contiguous for flat 1D DMA
        HVX_Vector *       dp    = dst_f16 + (size_t) (v >> 1) * (nt * 2u) + (v & 1u);

        const HVX_Vector wh0 = hvx_vec_f32_to_f16(w_buf_f32[0u * Q35_GDN_WORKER_VECS_F32 + w_idx + 0u],
                                                  w_buf_f32[0u * Q35_GDN_WORKER_VECS_F32 + w_idx + 1u]);
        const HVX_Vector wh1 = hvx_vec_f32_to_f16(w_buf_f32[1u * Q35_GDN_WORKER_VECS_F32 + w_idx + 0u],
                                                  w_buf_f32[1u * Q35_GDN_WORKER_VECS_F32 + w_idx + 1u]);
        const HVX_Vector wh2 = hvx_vec_f32_to_f16(w_buf_f32[2u * Q35_GDN_WORKER_VECS_F32 + w_idx + 0u],
                                                  w_buf_f32[2u * Q35_GDN_WORKER_VECS_F32 + w_idx + 1u]);
        const HVX_Vector wh3 = hvx_vec_f32_to_f16(w_buf_f32[3u * Q35_GDN_WORKER_VECS_F32 + w_idx + 0u],
                                                  w_buf_f32[3u * Q35_GDN_WORKER_VECS_F32 + w_idx + 1u]);

        HVX_Vector xm3 = xp[0u * Q35_GDN_WORKER_VECS_F16];
        HVX_Vector xm2 = xp[1u * Q35_GDN_WORKER_VECS_F16];
        HVX_Vector xm1 = xp[2u * Q35_GDN_WORKER_VECS_F16];
        xp += 3u * Q35_GDN_WORKER_VECS_F16;

        #pragma nounroll
        for (uint32_t t = 0u; t < nt; ++t) {
            const HVX_Vector     x0 = *xp;
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(xm3, wh0);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(xm2, wh1);
            const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(xm1, wh2);
            const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(x0,  wh3);

            const HVX_Vector acc_lo = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
            const HVX_Vector acc_hi = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));

            xm3 = xm2;
            xm2 = xm1;
            xm1 = x0;

            *dp = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(acc_hi, acc_lo));
            xp += Q35_GDN_WORKER_VECS_F16;
            dp += 2u;
        }
    }
}

static __attribute__((noinline)) void hvx_gdn_conv4_strip_strided_f16(
        const HVX_Vector * restrict x_win_f16,
        const HVX_Vector * restrict w_buf_f32,
        HVX_Vector * restrict       dst_f16,
        uint32_t                    ch_vec_off_f16,
        uint32_t                    n_ch_vecs_f16,
        uint32_t                    nt,
        uint32_t                    x_stride_vecs_f16,
        uint32_t                    w_stride_vecs_f32) {
    for (uint32_t v = 0u; v < n_ch_vecs_f16; ++v) {
        const uint32_t     w_idx = 2u * (ch_vec_off_f16 + v);
        const HVX_Vector * xp    = x_win_f16 + ch_vec_off_f16 + v;
        HVX_Vector *       dp    = dst_f16 + (size_t) (v >> 1) * (nt * 2u) + (v & 1u);

        const HVX_Vector wh0 = hvx_vec_f32_to_f16(w_buf_f32[0u * w_stride_vecs_f32 + w_idx + 0u],
                                                  w_buf_f32[0u * w_stride_vecs_f32 + w_idx + 1u]);
        const HVX_Vector wh1 = hvx_vec_f32_to_f16(w_buf_f32[1u * w_stride_vecs_f32 + w_idx + 0u],
                                                  w_buf_f32[1u * w_stride_vecs_f32 + w_idx + 1u]);
        const HVX_Vector wh2 = hvx_vec_f32_to_f16(w_buf_f32[2u * w_stride_vecs_f32 + w_idx + 0u],
                                                  w_buf_f32[2u * w_stride_vecs_f32 + w_idx + 1u]);
        const HVX_Vector wh3 = hvx_vec_f32_to_f16(w_buf_f32[3u * w_stride_vecs_f32 + w_idx + 0u],
                                                  w_buf_f32[3u * w_stride_vecs_f32 + w_idx + 1u]);

        HVX_Vector xm3 = xp[0u * x_stride_vecs_f16];
        HVX_Vector xm2 = xp[1u * x_stride_vecs_f16];
        HVX_Vector xm1 = xp[2u * x_stride_vecs_f16];
        xp += 3u * x_stride_vecs_f16;

        #pragma nounroll
        for (uint32_t t = 0u; t < nt; ++t) {
            const HVX_Vector     x0 = *xp;
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(xm3, wh0);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(xm2, wh1);
            const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(xm1, wh2);
            const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(x0,  wh3);

            const HVX_Vector acc_lo = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
            const HVX_Vector acc_hi = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));

            xm3 = xm2;
            xm2 = xm1;
            xm1 = x0;

            *dp = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(acc_hi, acc_lo));
            xp += x_stride_vecs_f16;
            dp += 2u;
        }
    }
}

static __attribute__((noinline)) void hvx_gdn_l2norm128_inplace_f16(
        HVX_Vector * restrict buf_f16,
        uint32_t              n_heads) {
    const HVX_Vector eps_sq  = hvx_vec_splat_f32(Q35_RMS_EPS * Q35_RMS_EPS);
#if __HVX_ARCH__ >= 79
    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    uint32_t h = 0u;

    // Batch 4 heads per rsqrt_f32 using 4-way F32 reduction
    #pragma clang loop unroll(disable)
    for (; h + 3u < n_heads; h += 4u) {
        HVX_Vector * hp = buf_f16 + h * 2u;

        HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(hp[0], hp[0]);
        HVX_VectorPair p0b = Q6_Wqf32_vmpy_VhfVhf(hp[1], hp[1]);
        HVX_Vector     s0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b))));

        HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(hp[2], hp[2]);
        HVX_VectorPair p1b = Q6_Wqf32_vmpy_VhfVhf(hp[3], hp[3]);
        HVX_Vector     s1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b))));

        HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(hp[4], hp[4]);
        HVX_VectorPair p2b = Q6_Wqf32_vmpy_VhfVhf(hp[5], hp[5]);
        HVX_Vector     s2  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2b), Q6_V_hi_W(p2b))));

        HVX_VectorPair p3a = Q6_Wqf32_vmpy_VhfVhf(hp[6], hp[6]);
        HVX_VectorPair p3b = Q6_Wqf32_vmpy_VhfVhf(hp[7], hp[7]);
        HVX_Vector     s3  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3a), Q6_V_hi_W(p3a)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3b), Q6_V_hi_W(p3b))));

        HVX_Vector_x4 sums_x4 = { .v = { s0, s1, s2, s3 } };
        HVX_Vector    sum4    = hvx_vec_reduce_sum_f32x4(sums_x4);
        HVX_Vector    scale4  = Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum4, eps_sq)), f16_max);
        HVX_Vector     scale_h = hvx_vec_f32_to_f16(scale4, scale4);
        HVX_Vector     v02     = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
        HVX_Vector     v13     = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
        HVX_VectorPair p02     = Q6_W_vdeal_VVR(v02, v02, -4);
        HVX_VectorPair p13     = Q6_W_vdeal_VVR(v13, v13, -4);

        const HVX_Vector sh0 = Q6_V_lo_W(p02);
        const HVX_Vector sh1 = Q6_V_lo_W(p13);
        const HVX_Vector sh2 = Q6_V_hi_W(p02);
        const HVX_Vector sh3 = Q6_V_hi_W(p13);

        hp[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[0], sh0));
        hp[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[1], sh0));
        hp[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[2], sh1));
        hp[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[3], sh1));
        hp[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[4], sh2));
        hp[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[5], sh2));
        hp[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[6], sh3));
        hp[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hp[7], sh3));
    }

    #pragma clang loop unroll(disable)
    for (; h < n_heads; ++h) {
        HVX_Vector * hp          = buf_f16 + h * 2u;
        const HVX_Vector y0      = hp[0];
        const HVX_Vector y1      = hp[1];
        HVX_VectorPair   sum_p   = Q6_Wsf_vmpy_VhfVhf(y0, y0);
        sum_p                    = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, y1, y1);
        const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
        const HVX_Vector scale_v = Q6_Vsf_vmin_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps_sq)), f16_max);
        const HVX_Vector scale_h = hvx_vec_f32_to_f16(scale_v, scale_v);
        hp[0]                    = hvx_vec_mul_f16_f16(y0, scale_h);
        hp[1]                    = hvx_vec_mul_f16_f16(y1, scale_h);
    }
#else
    #pragma clang loop unroll(disable) pipeline(disable)
    for (uint32_t h = 0u; h < n_heads; ++h) {
        HVX_Vector * hp         = buf_f16 + h * 2u;
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(hp[0]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(hp[1]);
        const HVX_Vector     s0 = Q6_V_lo_W(p0);
        const HVX_Vector     s1 = Q6_V_hi_W(p0);
        const HVX_Vector     s2 = Q6_V_lo_W(p1);
        const HVX_Vector     s3 = Q6_V_hi_W(p1);

        HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(s0, s0),
            Q6_Vqf32_vmpy_VsfVsf(s1, s1));
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(
            sum_v,
            Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(s2, s2),
                Q6_Vqf32_vmpy_VsfVsf(s3, s3)));

        const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        const HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps_sq));

        const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, scale_v));
        const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, scale_v));
        const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, scale_v));
        const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, scale_v));

        hp[0] = hvx_vec_f32_to_f16(o0, o1);
        hp[1] = hvx_vec_f32_to_f16(o2, o3);
    }
#endif
}

static __attribute__((noinline)) void hvx_gdn_silu_inplace_f16(
        HVX_Vector * restrict buf_f16,
        uint32_t              n_vecs) {
#if __HVX_ARCH__ >= 81
    // 1-vec loop allows LLVM software pipelining on v81+
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < n_vecs; ++i) {
        buf_f16[i] = hvx_vec_fast_silu_f16(buf_f16[i]);
    }
#else
    uint32_t i = 0u;
    #pragma clang loop unroll(disable) pipeline(disable)
    for (; i + 1u < n_vecs; i += 2u) {
        const HVX_Vector     u0  = buf_f16[i + 0u];
        const HVX_Vector     u1  = buf_f16[i + 1u];
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(u0, u1);
        buf_f16[i + 0u]          = hvx_vec_mul_f16_f16(u0, Q6_V_lo_W(sig));
        buf_f16[i + 1u]          = hvx_vec_mul_f16_f16(u1, Q6_V_hi_W(sig));
    }
    if (i < n_vecs) {
        const HVX_Vector u = buf_f16[i];
        buf_f16[i]         = hvx_vec_mul_f16_f16(u, hvx_vec_fast_sigmoid_f16(u));
    }
#endif
}

static inline void hvx_gdn_conv_silu_l2norm128_chunk_prefill_f16(
        const HVX_Vector * restrict x_win_f16,
        const HVX_Vector * restrict w_buf_f32,
        HVX_Vector * restrict       dst_f16,
        uint32_t                    ch_vec_off_f16,
        uint32_t                    nt) {
    hvx_gdn_conv4_strip_f16(x_win_f16, w_buf_f32, dst_f16, ch_vec_off_f16, 4u, nt);
    hvx_gdn_silu_inplace_f16(dst_f16, nt * 4u);
    hvx_gdn_l2norm128_inplace_f16(dst_f16, nt * 2u);
}

static inline void hvx_gdn_conv_silu_chunk_prefill_f16_to_f16(
        const HVX_Vector * restrict x_win_f16,
        const HVX_Vector * restrict w_buf_f32,
        HVX_Vector * restrict       v_vtcm_out,
        uint32_t                    ch_vec_off_f16,
        uint32_t                    n_ch_vecs_f16,
        uint32_t                    nt) {
    hvx_gdn_conv4_strip_f16(x_win_f16, w_buf_f32, v_vtcm_out, ch_vec_off_f16, n_ch_vecs_f16, nt);
    hvx_gdn_silu_inplace_f16(v_vtcm_out, nt * n_ch_vecs_f16);
}

// Multi-token prefill worker
static void q35_gdn_pre_core_prefill_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct q35_gdn_pre_core_ctx * gctx  = (const struct q35_gdn_pre_core_ctx *) data;
    struct htp_context *                ctx   = gctx->ctx;
    dma_queue *                         dma_q = th->dma_q;
    const uint32_t                      T     = gctx->n_tokens;

    // Per-worker VTCM layout for Q35_GDN_CHUNK_TOK == 64 (540.25 KB/worker = 4.22 MB across 8 workers):
    //   [0 .. 16384):       w_buf      [4][1024]  F32 (16384 B)
    //   [16384 .. 153600):  qkv_win[0] [67][1024] F16 (137216 B: 3 history rows + 64 token rows)
    //   [153600 .. 290816): qkv_win[1] [67][1024] F16 (137216 B: 3 history rows + 64 token rows)
    //   [290816 .. 323584): q_out[0]   [64][256]  F16 (32768 B)
    //   [323584 .. 356352): q_out[1]   [64][256]  F16 (32768 B)
    //   [356352 .. 389120): k_out[0]   [64][256]  F16 (32768 B)
    //   [389120 .. 421888): k_out[1]   [64][256]  F16 (32768 B)
    //   [421888 .. 487424): v_out[0]   [64][512]  F16 (65536 B)
    //   [487424 .. 552960): v_out[1]   [64][512]  F16 (65536 B)
    //   [552960 .. 553216): dt_bias + ssm_a vectors (256 B; gate scratch reuses q_out..v_out)
    const size_t worker_vtcm_stride = 553216u;
    uint8_t *    w_base             = ctx->vtcm_base + (size_t) ith * worker_vtcm_stride;

    HVX_Vector * w_buf      = (HVX_Vector *) (w_base + 0u);
    HVX_Vector * qkv_win[2] = {
        (HVX_Vector *) (w_base + 16384u),
        (HVX_Vector *) (w_base + 153600u),
    };
    HVX_Vector * q_out[2] = {
        (HVX_Vector *) (w_base + 290816u),
        (HVX_Vector *) (w_base + 323584u),
    };
    HVX_Vector * k_out[2] = {
        (HVX_Vector *) (w_base + 356352u),
        (HVX_Vector *) (w_base + 389120u),
    };
    HVX_Vector * v_out[2] = {
        (HVX_Vector *) (w_base + 421888u),
        (HVX_Vector *) (w_base + 487424u),
    };

    const uint64_t st_ddr      = gctx->conv_state_addr + (uint64_t) ith * gctx->conv_worker_bytes;
    const uint64_t w_ddr       = gctx->conv_w_addr     + (uint64_t) ith * 16384u;
    const uint64_t qkv_ddr     = gctx->qkv_addr        + (uint64_t) ith * ((uint64_t) T * 2048u);
    const uint64_t head_stride = (uint64_t) T * 256u;

    // Overlap initial conv_state + conv_w DMAs with scalar gate setup
    dma_queue_push(dma_q, dma_make_data(qkv_win[0], st_ddr), 6144u,  6144u,  6144u,  1u);
    dma_queue_push(dma_q, dma_make_data(w_buf,      w_ddr),  16384u, 16384u, 16384u, 1u);

    // Partition scalar gates beta[T, 32] and gate[T, 32] across all 8 workers using free q_out..v_out scratch (262 KB)
    const uint32_t t_per_w = (((T + Q35_N_WORKERS - 1u) >> 3) + 1u) & ~1u;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = (t_start + t_per_w <= T) ? (t_start + t_per_w) : (t_start < T ? T : t_start);
    bool           sc_inflight = false;

    if (t_start < t_end) {
        HVX_Vector * v_dt_bias      = (HVX_Vector *) (w_base + 552960u);
        HVX_Vector * v_ssm_a        = (HVX_Vector *) (w_base + 553088u);
        uint8_t *    sc_buf         = (uint8_t *) q_out[0];
        HVX_Vector * v_beta_in_f16  = (HVX_Vector *) (sc_buf + 0u);
        HVX_Vector * v_alpha_in_f16 = (HVX_Vector *) (sc_buf + 16384u);
        HVX_Vector * v_beta_in      = (HVX_Vector *) (sc_buf + 32768u);
        HVX_Vector * v_alpha_in     = (HVX_Vector *) (sc_buf + 65536u);
        HVX_Vector * v_beta_out     = (HVX_Vector *) (sc_buf + 98304u);
        HVX_Vector * v_gate_out     = (HVX_Vector *) (sc_buf + 131072u);

        dma_queue_push(dma_q, dma_make_data(v_dt_bias, gctx->dt_bias_addr), 128u, 128u, 128u, 1u);
        dma_queue_push(dma_q, dma_make_data(v_ssm_a,   gctx->ssm_a_addr),   128u, 128u, 128u, 1u);
        dma_queue_pop(dma_q); // st_buf
        dma_queue_pop(dma_q); // w_buf
        dma_queue_pop(dma_q); // v_dt_bias
        dma_queue_pop(dma_q); // v_ssm_a

        const HVX_Vector dt_b = v_dt_bias[0];
        const HVX_Vector s_a  = v_ssm_a[0];

        for (uint32_t t0 = t_start; t0 < t_end; t0 += 256u) {
            const uint32_t nt        = (t0 + 256u <= t_end) ? 256u : (t_end - t0);
            const size_t   bytes_in  = (size_t) nt * 64u;
            const size_t   bytes_out = (size_t) nt * 128u;
            const uint64_t off_in    = (uint64_t) t0 * 64u;
            const uint64_t off_out   = (uint64_t) t0 * 128u;

            if (sc_inflight) {
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);
            }
            dma_queue_push(dma_q, dma_make_data(v_beta_in_f16,  gctx->beta_raw_addr  + off_in), bytes_in, bytes_in, bytes_in, 1u);
            dma_queue_push(dma_q, dma_make_data(v_alpha_in_f16, gctx->alpha_raw_addr + off_in), bytes_in, bytes_in, bytes_in, 1u);
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);

            hvx_gdn_widen_scalar_gates_f16(v_beta_in_f16,  v_beta_in,  nt);
            hvx_gdn_widen_scalar_gates_f16(v_alpha_in_f16, v_alpha_in, nt);
            hvx_gdn_scalar_gates_chunk(v_beta_in, v_alpha_in, dt_b, s_a, v_beta_out, v_gate_out, nt);

            dma_queue_push(dma_q, dma_make_data(gctx->beta_out_addr + off_out, v_beta_out), bytes_out, bytes_out, bytes_out, 1u);
            dma_queue_push(dma_q, dma_make_data(gctx->gate_out_addr + off_out, v_gate_out), bytes_out, bytes_out, bytes_out, 1u);
            sc_inflight = true;
        }
    } else {
        dma_queue_pop(dma_q); // st_buf
        dma_queue_pop(dma_q); // w_buf
    }

    const uint32_t n_chunks = (T + Q35_GDN_CHUNK_TOK - 1u) / Q35_GDN_CHUNK_TOK;

    // Queue first 1-2 chunks of worker-major wqkv (1D contiguous burst) overlapping final scalar gate writebacks
    for (uint32_t c = 0u; c < n_chunks && c < 2u; ++c) {
        const uint32_t t0    = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt    = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        const size_t   bytes = (size_t) nt * 2048u;
        dma_queue_push(dma_q,
            dma_make_data(qkv_win[c & 1u] + 3u * Q35_GDN_WORKER_VECS_F16, qkv_ddr + (uint64_t) t0 * 2048u),
            bytes, bytes, bytes, 1u);
    }

    if (sc_inflight) {
        dma_queue_pop(dma_q); // beta_out
        dma_queue_pop(dma_q); // gate_out
    }

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t0  = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt  = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        const uint32_t buf = c & 1u;

        if (c >= 2u) {
            for (uint32_t d = 0u; d < 8u; ++d) {
                dma_queue_pop(dma_q);
            }
        }
        dma_queue_pop(dma_q); // qkv_win[buf][3 .. 3 + nt - 1]

        HVX_Vector * x_win   = qkv_win[buf];
        HVX_Vector * q_chunk = q_out[buf];
        HVX_Vector * k_chunk = k_out[buf];
        HVX_Vector * v_chunk = v_out[buf];

        const uint32_t h_bytes = nt * 256u;
        const uint64_t t_off   = (uint64_t) t0 * 256u;
        const uint64_t q_base  = gctx->q_norm_addr + (uint64_t) (ith * 2u) * head_stride + t_off;
        const uint64_t k_base  = gctx->k_norm_addr + (uint64_t) (ith * 2u) * head_stride + t_off;
        const uint64_t v_base  = gctx->v_out_addr  + (uint64_t) (ith * 4u) * head_stride + t_off;

        hvx_gdn_conv_silu_l2norm128_chunk_prefill_f16(x_win, w_buf, q_chunk, 0u, nt);
        dma_queue_push(dma_q, dma_make_data(q_base + 0u * head_stride, q_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
        dma_queue_push(dma_q, dma_make_data(q_base + 1u * head_stride, q_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);

        hvx_gdn_conv_silu_l2norm128_chunk_prefill_f16(x_win, w_buf, k_chunk, 4u, nt);
        dma_queue_push(dma_q, dma_make_data(k_base + 0u * head_stride, k_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
        dma_queue_push(dma_q, dma_make_data(k_base + 1u * head_stride, k_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);

        hvx_gdn_conv_silu_chunk_prefill_f16_to_f16(x_win, w_buf, v_chunk, 8u, 8u, nt);
        for (uint32_t vh = 0u; vh < 4u; ++vh) {
            dma_queue_push(dma_q, dma_make_data(v_base + (uint64_t) vh * head_stride, v_chunk + (size_t) vh * (nt * 2u)),
                           h_bytes, h_bytes, h_bytes, 1u);
        }

        // Save the 3 tail rows [nt .. nt + 2] into next chunk's history [0..2] before queuing c+2 DMA
        if (c + 1u < n_chunks) {
            HVX_Vector *       next_hist = qkv_win[(c + 1u) & 1u];
            const HVX_Vector * cur_tail  = x_win + (size_t) nt * Q35_GDN_WORKER_VECS_F16;
            for (uint32_t v = 0u; v < 3u * Q35_GDN_WORKER_VECS_F16; ++v) {
                next_hist[v] = cur_tail[v];
            }
        }

        if (c + 2u < n_chunks) {
            const uint32_t t_next   = (c + 2u) * Q35_GDN_CHUNK_TOK;
            const uint32_t nt_next  = (t_next + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t_next);
            const size_t   bytes_n  = (size_t) nt_next * 2048u;
            const uint64_t qkv_next = qkv_ddr + (uint64_t) t_next * 2048u;
            dma_queue_push(dma_q,
                dma_make_data(qkv_win[(c + 2u) & 1u] + 3u * Q35_GDN_WORKER_VECS_F16, qkv_next),
                bytes_n, bytes_n, bytes_n, 1u);
        } else if (c + 1u == n_chunks) {
            const HVX_Vector * final_st = x_win + (size_t) nt * Q35_GDN_WORKER_VECS_F16;
            dma_queue_push(dma_q, dma_make_data(st_ddr, final_st), 6144u, 6144u, 6144u, 1u);
        }
    }

    dma_queue_flush(dma_q);
}

int q35_gdn_pre_core_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             beta_raw_addr,
        uint64_t             alpha_raw_addr,
        uint64_t             dt_bias_addr,
        uint64_t             ssm_a_addr,
        uint64_t             beta_out_addr,
        uint64_t             gate_out_addr,
        uint64_t             qkv_addr,
        uint64_t             conv_w_addr,
        uint64_t             conv_state_addr,
        uint64_t             conv_worker_bytes,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_out_addr) {
    if (n_tokens == 0u) {
        return HTP_STATUS_OK;
    }

    struct q35_gdn_pre_core_ctx gctx = {
        .ctx               = ctx,
        .n_tokens          = n_tokens,
        .beta_raw_addr     = beta_raw_addr,
        .alpha_raw_addr    = alpha_raw_addr,
        .dt_bias_addr      = dt_bias_addr,
        .ssm_a_addr        = ssm_a_addr,
        .beta_out_addr     = beta_out_addr,
        .gate_out_addr     = gate_out_addr,
        .qkv_addr          = qkv_addr,
        .conv_w_addr       = conv_w_addr,
        .conv_state_addr   = conv_state_addr,
        .conv_worker_bytes = conv_worker_bytes,
        .q_norm_addr       = q_norm_addr,
        .k_norm_addr       = k_norm_addr,
        .v_out_addr        = v_out_addr,
    };

    if (ctx->vtcm_size < (size_t) Q35_N_WORKERS * 553216u) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    q35_spmd_run(ctx, q35_gdn_pre_core_prefill_worker, &gctx, Q35_N_WORKERS);
    return HTP_STATUS_OK;
}

static void q35_gdn_scalar_gates_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct q35_gdn_pre_core_ctx * gctx  = (const struct q35_gdn_pre_core_ctx *) data;
    struct htp_context *                ctx   = gctx->ctx;
    dma_queue *                         dma_q = th->dma_q;
    const uint32_t                      T     = gctx->n_tokens;

    const uint32_t t_per_w = (((T + Q35_N_WORKERS - 1u) >> 3) + 1u) & ~1u;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = (t_start + t_per_w <= T) ? (t_start + t_per_w) : (t_start < T ? T : t_start);
    if (t_start >= t_end) {
        return;
    }

    uint8_t *    sc_base           = ctx->vtcm_base + (size_t) ith * 65792u;
    HVX_Vector * v_dt_bias         = (HVX_Vector *) (sc_base + 0u);
    HVX_Vector * v_ssm_a           = (HVX_Vector *) (sc_base + 128u);
    HVX_Vector * v_beta_in_f16[2]  = { (HVX_Vector *) (sc_base + 256u),   (HVX_Vector *) (sc_base + 4352u) };
    HVX_Vector * v_alpha_in_f16[2] = { (HVX_Vector *) (sc_base + 8448u),  (HVX_Vector *) (sc_base + 12544u) };
    HVX_Vector * v_beta_in         = (HVX_Vector *) (sc_base + 16640u);
    HVX_Vector * v_alpha_in        = (HVX_Vector *) (sc_base + 24832u);
    HVX_Vector * v_beta_out[2]     = { (HVX_Vector *) (sc_base + 33024u), (HVX_Vector *) (sc_base + 41216u) };
    HVX_Vector * v_gate_out[2]     = { (HVX_Vector *) (sc_base + 49408u), (HVX_Vector *) (sc_base + 57600u) };

    dma_queue_push(dma_q, dma_make_data(v_dt_bias, gctx->dt_bias_addr), 128u, 128u, 128u, 1u);
    dma_queue_push(dma_q, dma_make_data(v_ssm_a,   gctx->ssm_a_addr),   128u, 128u, 128u, 1u);
    dma_queue_pop(dma_q);
    dma_queue_pop(dma_q);

    const HVX_Vector dt_b     = v_dt_bias[0];
    const HVX_Vector s_a      = v_ssm_a[0];
    const uint32_t   n_chunks = (t_end - t_start + Q35_GDN_CHUNK_TOK - 1u) / Q35_GDN_CHUNK_TOK;

    // Prologue: push dummy outputs + first 1..2 input chunks
    for (uint32_t c = 0u; c < n_chunks && c < 2u; ++c) {
        const uint32_t t0       = t_start + c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt       = (t0 + Q35_GDN_CHUNK_TOK <= t_end) ? Q35_GDN_CHUNK_TOK : (t_end - t0);
        const size_t   bytes_in = (size_t) nt * 64u;
        const uint64_t off_in   = (uint64_t) t0 * 64u;
        dma_queue_push(dma_q, dma_make_data(0u, v_beta_out[c]), 0u, 0u, 0u, 0u);
        dma_queue_push(dma_q, dma_make_data(0u, v_gate_out[c]), 0u, 0u, 0u, 0u);
        dma_queue_push(dma_q, dma_make_data(v_beta_in_f16[c],  gctx->beta_raw_addr  + off_in), bytes_in, bytes_in, bytes_in, 1u);
        dma_queue_push(dma_q, dma_make_data(v_alpha_in_f16[c], gctx->alpha_raw_addr + off_in), bytes_in, bytes_in, bytes_in, 1u);
    }

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t0        = t_start + c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt        = (t0 + Q35_GDN_CHUNK_TOK <= t_end) ? Q35_GDN_CHUNK_TOK : (t_end - t0);
        const size_t   bytes_out = (size_t) nt * 128u;
        const uint64_t off_out   = (uint64_t) t0 * 128u;

        HVX_Vector * const ob_beta = (HVX_Vector *) dma_queue_pop(dma_q).src;
        HVX_Vector * const ob_gate = (HVX_Vector *) dma_queue_pop(dma_q).src;
        HVX_Vector * const ib_beta = (HVX_Vector *) dma_queue_pop(dma_q).dst;
        HVX_Vector * const ib_alph = (HVX_Vector *) dma_queue_pop(dma_q).dst;

        hvx_gdn_widen_scalar_gates_f16(ib_beta, v_beta_in,  nt);
        hvx_gdn_widen_scalar_gates_f16(ib_alph, v_alpha_in, nt);
        hvx_gdn_scalar_gates_chunk(v_beta_in, v_alpha_in, dt_b, s_a, ob_beta, ob_gate, nt);

        dma_queue_push(dma_q, dma_make_data(gctx->beta_out_addr + off_out, ob_beta), bytes_out, bytes_out, bytes_out, 1u);
        dma_queue_push(dma_q, dma_make_data(gctx->gate_out_addr + off_out, ob_gate), bytes_out, bytes_out, bytes_out, 1u);

        if (c + 2u < n_chunks) {
            const uint32_t t_next   = t_start + (c + 2u) * Q35_GDN_CHUNK_TOK;
            const uint32_t nt_next  = (t_next + Q35_GDN_CHUNK_TOK <= t_end) ? Q35_GDN_CHUNK_TOK : (t_end - t_next);
            const size_t   bytes_in = (size_t) nt_next * 64u;
            const uint64_t off_in   = (uint64_t) t_next * 64u;
            dma_queue_push(dma_q, dma_make_data(ib_beta, gctx->beta_raw_addr  + off_in), bytes_in, bytes_in, bytes_in, 1u);
            dma_queue_push(dma_q, dma_make_data(ib_alph, gctx->alpha_raw_addr + off_in), bytes_in, bytes_in, bytes_in, 1u);
        }
    }

    dma_queue_flush(dma_q);
}

static void q35_gdn_conv_range_prefill_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct q35_gdn_pre_core_ctx * gctx  = (const struct q35_gdn_pre_core_ctx *) data;
    struct htp_context *                ctx   = gctx->ctx;
    dma_queue *                         dma_q = th->dma_q;
    const uint32_t                      T     = gctx->n_tokens;
    const uint32_t                      w     = gctx->w_start + ith;

    const size_t worker_vtcm_stride = 552960u;
    uint8_t *    w_base             = ctx->vtcm_base + (size_t) ith * worker_vtcm_stride;

    HVX_Vector * w_buf      = (HVX_Vector *) (w_base + 0u);
    HVX_Vector * qkv_win[2] = {
        (HVX_Vector *) (w_base + 16384u),
        (HVX_Vector *) (w_base + 153600u),
    };
    HVX_Vector * q_out[2] = {
        (HVX_Vector *) (w_base + 290816u),
        (HVX_Vector *) (w_base + 323584u),
    };
    HVX_Vector * k_out[2] = {
        (HVX_Vector *) (w_base + 356352u),
        (HVX_Vector *) (w_base + 389120u),
    };
    HVX_Vector * v_out[2] = {
        (HVX_Vector *) (w_base + 421888u),
        (HVX_Vector *) (w_base + 487424u),
    };

    const uint64_t st_ddr      = gctx->conv_state_addr + (uint64_t) w * gctx->conv_worker_bytes;
    const uint64_t w_ddr       = gctx->conv_w_addr     + (uint64_t) w * 16384u;
    const uint64_t qkv_ddr     = gctx->qkv_addr        + (uint64_t) w * ((uint64_t) T * 2048u);
    const uint64_t head_stride = (uint64_t) T * 256u;

    const uint32_t n_chunks = (T + Q35_GDN_CHUNK_TOK - 1u) / Q35_GDN_CHUNK_TOK;

    dma_queue_push(dma_q, dma_make_data(qkv_win[0], st_ddr), 6144u,  6144u,  6144u,  1u);
    dma_queue_push(dma_q, dma_make_data(w_buf,      w_ddr),  16384u, 16384u, 16384u, 1u);

    for (uint32_t c = 0u; c < n_chunks && c < 2u; ++c) {
        const uint32_t t0    = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt    = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        const size_t   bytes = (size_t) nt * 2048u;
        dma_queue_push(dma_q,
            dma_make_data(qkv_win[c & 1u] + 3u * Q35_GDN_WORKER_VECS_F16, qkv_ddr + (uint64_t) t0 * 2048u),
            bytes, bytes, bytes, 1u);
    }

    dma_queue_pop(dma_q);
    dma_queue_pop(dma_q);

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t0  = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt  = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        const uint32_t buf = c & 1u;

        if (c >= 2u) {
            for (uint32_t d = 0u; d < 8u; ++d) {
                dma_queue_pop(dma_q);
            }
        }
        dma_queue_pop(dma_q);

        HVX_Vector * x_win   = qkv_win[buf];
        HVX_Vector * q_chunk = q_out[buf];
        HVX_Vector * k_chunk = k_out[buf];
        HVX_Vector * v_chunk = v_out[buf];

        const uint32_t h_bytes = nt * 256u;
        const uint64_t t_off   = (uint64_t) t0 * 256u;
        const uint64_t q_base  = gctx->q_norm_addr + (uint64_t) (w * 2u) * head_stride + t_off;
        const uint64_t k_base  = gctx->k_norm_addr + (uint64_t) (w * 2u) * head_stride + t_off;
        const uint64_t v_base  = gctx->v_out_addr  + (uint64_t) (w * 4u) * head_stride + t_off;

        hvx_gdn_conv_silu_l2norm128_chunk_prefill_f16(x_win, w_buf, q_chunk, 0u, nt);
        dma_queue_push(dma_q, dma_make_data(q_base + 0u * head_stride, q_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
        dma_queue_push(dma_q, dma_make_data(q_base + 1u * head_stride, q_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);

        hvx_gdn_conv_silu_l2norm128_chunk_prefill_f16(x_win, w_buf, k_chunk, 4u, nt);
        dma_queue_push(dma_q, dma_make_data(k_base + 0u * head_stride, k_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
        dma_queue_push(dma_q, dma_make_data(k_base + 1u * head_stride, k_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);

        hvx_gdn_conv_silu_chunk_prefill_f16_to_f16(x_win, w_buf, v_chunk, 8u, 8u, nt);
        for (uint32_t vh = 0u; vh < 4u; ++vh) {
            dma_queue_push(dma_q, dma_make_data(v_base + (uint64_t) vh * head_stride, v_chunk + (size_t) vh * (nt * 2u)),
                           h_bytes, h_bytes, h_bytes, 1u);
        }

        if (c + 1u < n_chunks) {
            HVX_Vector *       next_hist = qkv_win[(c + 1u) & 1u];
            const HVX_Vector * cur_tail  = x_win + (size_t) nt * Q35_GDN_WORKER_VECS_F16;
            for (uint32_t v = 0u; v < 3u * Q35_GDN_WORKER_VECS_F16; ++v) {
                next_hist[v] = cur_tail[v];
            }
        }

        if (c + 2u < n_chunks) {
            const uint32_t t_next   = (c + 2u) * Q35_GDN_CHUNK_TOK;
            const uint32_t nt_next  = (t_next + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t_next);
            const size_t   bytes_n  = (size_t) nt_next * 2048u;
            const uint64_t qkv_next = qkv_ddr + (uint64_t) t_next * 2048u;
            dma_queue_push(dma_q,
                dma_make_data(qkv_win[(c + 2u) & 1u] + 3u * Q35_GDN_WORKER_VECS_F16, qkv_next),
                bytes_n, bytes_n, bytes_n, 1u);
        } else if (c + 1u == n_chunks) {
            const HVX_Vector * final_st = x_win + (size_t) nt * Q35_GDN_WORKER_VECS_F16;
            dma_queue_push(dma_q, dma_make_data(st_ddr, final_st), 6144u, 6144u, 6144u, 1u);
        }
    }

    dma_queue_flush(dma_q);
}

// 8-thread split conv1d worker for multi-NPU (w_count == 2 -> 4 threads/group x 256 ch; w_count == 4 -> 2 threads/group x 512 ch)
static inline __attribute__((always_inline)) void q35_gdn_conv_range_split_worker_impl(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data, const bool is_w2) {
    (void) nth;
    const struct q35_gdn_pre_core_ctx * gctx  = (const struct q35_gdn_pre_core_ctx *) data;
    struct htp_context *                ctx   = gctx->ctx;
    dma_queue *                         dma_q = th->dma_q;
    const uint32_t                      T     = gctx->n_tokens;

    const uint32_t sub_shift     = is_w2 ? 2u : 1u;
    const uint32_t w             = gctx->w_start + (ith >> sub_shift);
    const uint32_t sub           = ith & ((1u << sub_shift) - 1u);
    const uint32_t sub_vecs_f16  = is_w2 ? 4u : 8u;
    const uint32_t sub_vecs_f32  = sub_vecs_f16 << 1;
    const uint32_t sub_f16_bytes = sub_vecs_f16 << 7;
    const uint32_t sub_f32_bytes = sub_vecs_f32 << 7;
    const uint32_t sub_f16_off   = sub * sub_f16_bytes;
    const uint32_t sub_f32_off   = sub * sub_f32_bytes;

    // Per-worker VTCM layout (276480 B/worker = 2.11 MB across 8 workers)
    const size_t worker_vtcm_stride = 276480u;
    uint8_t *    w_base             = ctx->vtcm_base + (size_t) ith * worker_vtcm_stride;

    HVX_Vector * w_buf      = (HVX_Vector *) (w_base + 0u);
    HVX_Vector * qkv_win[2] = {
        (HVX_Vector *) (w_base + 8192u),
        (HVX_Vector *) (w_base + 76800u),
    };
    HVX_Vector * out_buf[2] = {
        (HVX_Vector *) (w_base + 145408u),
        (HVX_Vector *) (w_base + 210944u),
    };

    const uint64_t st_ddr      = gctx->conv_state_addr + (uint64_t) w * gctx->conv_worker_bytes + sub_f16_off;
    const uint64_t w_ddr       = gctx->conv_w_addr     + (uint64_t) w * 16384u + sub_f32_off;
    const uint64_t qkv_ddr     = gctx->qkv_addr        + (uint64_t) w * ((uint64_t) T * 2048u) + sub_f16_off;
    const size_t   qkv_nb1     = 2048u;
    const uint64_t head_stride = (uint64_t) T * 256u;

    const uint32_t n_chunks   = (T + Q35_GDN_CHUNK_TOK - 1u) >> 6;
    const uint32_t n_out_dmas = is_w2 ? 2u : 4u;

    dma_queue_push(dma_q, dma_make_data(qkv_win[0], st_ddr), sub_f16_bytes, 2048u, sub_f16_bytes, 3u);
    dma_queue_push(dma_q, dma_make_data(w_buf,      w_ddr),  sub_f32_bytes, 4096u, sub_f32_bytes, 4u);

    for (uint32_t c = 0u; c < n_chunks && c < 2u; ++c) {
        const uint32_t t0 = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        dma_queue_push(dma_q,
            dma_make_data(qkv_win[c & 1u] + 3u * sub_vecs_f16, qkv_ddr + (uint64_t) t0 * qkv_nb1),
            sub_f16_bytes, qkv_nb1, sub_f16_bytes, nt);
    }

    dma_queue_pop(dma_q);
    dma_queue_pop(dma_q);

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t0  = c * Q35_GDN_CHUNK_TOK;
        const uint32_t nt  = (t0 + Q35_GDN_CHUNK_TOK <= T) ? Q35_GDN_CHUNK_TOK : (T - t0);
        const uint32_t buf = c & 1u;

        if (c >= 2u) {
            for (uint32_t d = 0u; d < n_out_dmas; ++d) {
                dma_queue_pop(dma_q);
            }
        }
        dma_queue_pop(dma_q);

        HVX_Vector * x_win = qkv_win[buf];
        HVX_Vector * obuf  = out_buf[buf];

        const uint32_t h_bytes = nt * 256u;
        const uint64_t t_off   = (uint64_t) t0 * 256u;
        const uint64_t q_base  = gctx->q_norm_addr + (uint64_t) (w * 2u) * head_stride + t_off;
        const uint64_t k_base  = gctx->k_norm_addr + (uint64_t) (w * 2u) * head_stride + t_off;
        const uint64_t v_base  = gctx->v_out_addr  + (uint64_t) (w * 4u) * head_stride + t_off;

        if (is_w2) {
            hvx_gdn_conv4_strip_strided_f16(x_win, w_buf, obuf, 0u, 4u, nt, 4u, 8u);
            hvx_gdn_silu_inplace_f16(obuf, nt * 4u);
            if (sub < 2u) {
                hvx_gdn_l2norm128_inplace_f16(obuf, nt * 2u);
                const uint64_t dst_base = (sub == 0u) ? q_base : k_base;
                dma_queue_push(dma_q, dma_make_data(dst_base + 0u * head_stride, obuf + 0u),      h_bytes, h_bytes, h_bytes, 1u);
                dma_queue_push(dma_q, dma_make_data(dst_base + 1u * head_stride, obuf + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);
            } else {
                const uint64_t dst_base = v_base + (uint64_t) ((sub - 2u) * 2u) * head_stride;
                dma_queue_push(dma_q, dma_make_data(dst_base + 0u * head_stride, obuf + 0u),      h_bytes, h_bytes, h_bytes, 1u);
                dma_queue_push(dma_q, dma_make_data(dst_base + 1u * head_stride, obuf + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);
            }
        } else if (sub == 0u) {
            HVX_Vector * q_chunk = obuf;
            HVX_Vector * k_chunk = obuf + 256u;

            hvx_gdn_conv4_strip_strided_f16(x_win, w_buf, q_chunk, 0u, 4u, nt, 8u, 16u);
            hvx_gdn_silu_inplace_f16(q_chunk, nt * 4u);
            hvx_gdn_l2norm128_inplace_f16(q_chunk, nt * 2u);
            dma_queue_push(dma_q, dma_make_data(q_base + 0u * head_stride, q_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
            dma_queue_push(dma_q, dma_make_data(q_base + 1u * head_stride, q_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);

            hvx_gdn_conv4_strip_strided_f16(x_win, w_buf, k_chunk, 4u, 4u, nt, 8u, 16u);
            hvx_gdn_silu_inplace_f16(k_chunk, nt * 4u);
            hvx_gdn_l2norm128_inplace_f16(k_chunk, nt * 2u);
            dma_queue_push(dma_q, dma_make_data(k_base + 0u * head_stride, k_chunk + 0u),      h_bytes, h_bytes, h_bytes, 1u);
            dma_queue_push(dma_q, dma_make_data(k_base + 1u * head_stride, k_chunk + nt * 2u), h_bytes, h_bytes, h_bytes, 1u);
        } else {
            hvx_gdn_conv4_strip_strided_f16(x_win, w_buf, obuf, 0u, 8u, nt, 8u, 16u);
            hvx_gdn_silu_inplace_f16(obuf, nt * 8u);
            for (uint32_t vh = 0u; vh < 4u; ++vh) {
                dma_queue_push(dma_q, dma_make_data(v_base + (uint64_t) vh * head_stride, obuf + (size_t) vh * (nt * 2u)),
                               h_bytes, h_bytes, h_bytes, 1u);
            }
        }

        if (c + 1u < n_chunks) {
            HVX_Vector *       next_hist = qkv_win[(c + 1u) & 1u];
            const HVX_Vector * cur_tail  = x_win + (size_t) nt * sub_vecs_f16;
            for (uint32_t v = 0u; v < 3u * sub_vecs_f16; ++v) {
                next_hist[v] = cur_tail[v];
            }
        }

        if (c + 2u < n_chunks) {
            const uint32_t nt_next = ((c + 2u) * Q35_GDN_CHUNK_TOK + Q35_GDN_CHUNK_TOK <= T)
                ? Q35_GDN_CHUNK_TOK
                : (T - (c + 2u) * Q35_GDN_CHUNK_TOK);
            const uint64_t qkv_next = qkv_ddr + (uint64_t) ((c + 2u) * Q35_GDN_CHUNK_TOK) * qkv_nb1;
            dma_queue_push(dma_q,
                dma_make_data(qkv_win[(c + 2u) & 1u] + 3u * sub_vecs_f16, qkv_next),
                sub_f16_bytes, qkv_nb1, sub_f16_bytes, nt_next);
        } else if (c + 1u == n_chunks) {
            const HVX_Vector * final_st = x_win + (size_t) nt * sub_vecs_f16;
            dma_queue_push(dma_q, dma_make_data(st_ddr, final_st), 2048u, sub_f16_bytes, sub_f16_bytes, 3u);
        }
    }

    dma_queue_flush(dma_q);
}

static void q35_gdn_conv_range_split_w2_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_gdn_conv_range_split_worker_impl(th, nth, ith, data, true);
}

static void q35_gdn_conv_range_split_w4_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_gdn_conv_range_split_worker_impl(th, nth, ith, data, false);
}

int q35_gdn_scalar_gates_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             beta_raw_addr,
        uint64_t             alpha_raw_addr,
        uint64_t             dt_bias_addr,
        uint64_t             ssm_a_addr,
        uint64_t             beta_out_addr,
        uint64_t             gate_out_addr) {
    if (n_tokens == 0u) {
        return HTP_STATUS_OK;
    }

    struct q35_gdn_pre_core_ctx gctx;
    memset(&gctx, 0, sizeof(gctx));
    gctx.ctx            = ctx;
    gctx.n_tokens       = n_tokens;
    gctx.beta_raw_addr  = beta_raw_addr;
    gctx.alpha_raw_addr = alpha_raw_addr;
    gctx.dt_bias_addr   = dt_bias_addr;
    gctx.ssm_a_addr     = ssm_a_addr;
    gctx.beta_out_addr  = beta_out_addr;
    gctx.gate_out_addr  = gate_out_addr;

    q35_spmd_run(ctx, q35_gdn_scalar_gates_worker, &gctx, Q35_N_WORKERS);
    return HTP_STATUS_OK;
}

int q35_gdn_conv_range_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             qkv_addr,
        uint64_t             conv_w_addr,
        uint64_t             conv_state_addr,
        uint64_t             conv_worker_bytes,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_out_addr,
        uint32_t             w_start,
        uint32_t             w_count) {
    if (n_tokens == 0u || w_count == 0u) {
        return HTP_STATUS_OK;
    }

    struct q35_gdn_pre_core_ctx gctx;
    memset(&gctx, 0, sizeof(gctx));
    gctx.ctx               = ctx;
    gctx.n_tokens          = n_tokens;
    gctx.qkv_addr          = qkv_addr;
    gctx.conv_w_addr       = conv_w_addr;
    gctx.conv_state_addr   = conv_state_addr;
    gctx.conv_worker_bytes = conv_worker_bytes;
    gctx.q_norm_addr       = q_norm_addr;
    gctx.k_norm_addr       = k_norm_addr;
    gctx.v_out_addr        = v_out_addr;
    gctx.w_start           = w_start;
    gctx.w_count           = w_count;

    if (w_count == 2u || w_count == 4u) {
        if (ctx->vtcm_size < (size_t) Q35_N_WORKERS * 276480u) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        q35_spmd_run(ctx, (w_count == 2u) ? q35_gdn_conv_range_split_w2_worker : q35_gdn_conv_range_split_w4_worker, &gctx, Q35_N_WORKERS);
    } else {
        if (ctx->vtcm_size < (size_t) w_count * 552960u) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
        q35_spmd_run(ctx, q35_gdn_conv_range_prefill_worker, &gctx, w_count);
    }
    return HTP_STATUS_OK;
}

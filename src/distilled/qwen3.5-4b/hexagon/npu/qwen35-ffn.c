#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen35-npu.h"
#include "qwen35-prefill-common.h"

typedef q35_w8a8_wt_plan_t         q35_ffn_w8a8_wt_plan_t;
typedef q35_w8a8_norm_pack_state_t q35_ffn_w8a8_norm_state_t;
typedef q35_fp16_wt_plan_t         q35_ffn_wt_plan_t;
typedef q35_fp16_epilogue_state_t  q35_ffn_down_epilogue_state_t;
#define q35_ffn_down_epilogue_worker        q35_fp16_epilogue_worker
#define q35_ffn_init_wt_plan                q35_fp16_init_wt_plan
#define q35_ffn_pack_qf32_to_f16_clamped    q35_pack_qf32_to_f16_clamped
#define q35_ffn_stage_act_scales_to_l1d     q35_stage_act_scales_to_l1d
#define q35_ffn_w8a8_quant_quad_f16_sb_vmax q35_w8a8_quant_quad_f16_sb_vmax
#define q35_ffn_w8a8_norm_pack_worker       q35_w8a8_norm_pack_worker
#define q35_ffn_w8a8_zero_quad_tiles        q35_w8a8_zero_quad_tiles
#define q35_ffn_w8a8_init_wt_plan           q35_w8a8_init_wt_plan

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <string.h>

typedef q35_stage_snap q35_ffn_stage_snap;
#define ffn_stage_begin q35_stage_begin
#define ffn_stage_end   q35_stage_end

#define Q35_FFN_K_EMBD       2560u
#define Q35_FFN_K_FF         9216u
#define Q35_FFN_K_TILES_EMBD 80u
#define Q35_FFN_K_TILES_FF   288u
#define Q35_FFN_GU_STEPS     36u
#define Q35_FFN_GU_STEP_COLS 256u
#define Q35_FFN_GU_STEP_CT   8u
#define Q35_FFN_DOWN_STEPS   40u
#define Q35_FFN_DOWN_COLS    64u
#define Q35_FFN_DOWN_CT      2u
#define Q35_FFN_ROW_BYTES    (Q35_FFN_K_EMBD * sizeof(__fp16))
#define Q35_FFN_PAIR_BYTES   (2u * Q35_FFN_ROW_BYTES)
#define Q35_FFN_QUAD_BYTES   (4u * Q35_FFN_ROW_BYTES)
#define Q35_FFN_FF_ROW_BYTES  (Q35_FFN_K_FF * sizeof(__fp16))
#define Q35_FFN_FF_QUAD_BYTES (4u * Q35_FFN_FF_ROW_BYTES)
#define Q35_FFN_WNORM_BYTES  (Q35_FFN_K_EMBD * sizeof(float))
#define Q35_FFN_GU_NGROUPS   2u
#define Q35_FFN_DOWN_NGROUPS 5u
#define Q35_FFN_SB_COLS      HTP_MM_HMX_W8A8_KGROUP

typedef struct {
    dma_addr_t    cur_h_addr;
    const float * vtcm_pnorm;
    __fp16 *      vtcm_act_in;
    uint8_t *     vtcm_scratch;
    uint32_t      n_rows;
    uint32_t      n_row_tiles;
} q35_ffn_norm_pack_state_t;

static inline HVX_Vector q35_ffn_rms_scale_f16_2560(const HVX_Vector * restrict v_src) {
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

static __attribute__((noinline)) void q35_ffn_norm_and_pack_row_pair(
        __fp16 * restrict       act_row_tiles,
        const uint8_t * restrict cur_buf,
        const float * restrict  vtcm_pnorm,
        uint32_t                r1_idx,
        bool                    r0_valid,
        bool                    r1_valid) {
    const HVX_Vector * restrict vr0 = (const HVX_Vector *) cur_buf;
    const HVX_Vector * restrict vr1 = (const HVX_Vector *) (cur_buf + Q35_FFN_ROW_BYTES);
    const HVX_Vector * restrict vw  = (const HVX_Vector *) vtcm_pnorm;
    const HVX_Vector            vz  = Q6_V_vzero();

    if (r0_valid && r1_valid) {
        const HVX_Vector scale0 = q35_ffn_rms_scale_f16_2560(vr0);
        const HVX_Vector scale1 = q35_ffn_rms_scale_f16_2560(vr1);
        for (uint32_t i = 0u; i < 40u; ++i) {
            const HVX_Vector w_lo  = vw[2u * i + 0u];
            const HVX_Vector w_hi  = vw[2u * i + 1u];
            const HVX_Vector ws0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_lo, scale0));
            const HVX_Vector ws0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_hi, scale0));
            const HVX_Vector ws1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_lo, scale1));
            const HVX_Vector ws1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w_hi, scale1));

            const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vr0[i]);
            const HVX_Vector v0_0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), ws0_0));
            const HVX_Vector v0_1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), ws0_1));

            const HVX_VectorPair p1 = hvx_vec_f16_to_f32(vr1[i]);
            const HVX_Vector v1_0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), ws1_0));
            const HVX_Vector v1_1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), ws1_1));

            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);
            dst0[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_0, v1_0);
            dst1[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_1, v1_1);
        }
    } else if (r0_valid) {
        const HVX_Vector scale0 = q35_ffn_rms_scale_f16_2560(vr0);
        for (uint32_t i = 0u; i < 40u; ++i) {
            const HVX_Vector ws0_0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw[2u * i + 0u], scale0));
            const HVX_Vector ws0_1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw[2u * i + 1u], scale0));
            const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vr0[i]);
            const HVX_Vector v0_0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), ws0_0));
            const HVX_Vector v0_1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), ws0_1));

            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);
            dst0[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_0, vz);
            dst1[r1_idx] = hvx_vec_f32_to_f16_shuff(v0_1, vz);
        }
    } else {
        for (uint32_t i = 0u; i < 40u; ++i) {
            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);
            dst0[r1_idx] = vz;
            dst1[r1_idx] = vz;
        }
    }
}

static void q35_ffn_norm_pack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_ffn_norm_pack_state_t * st = (const q35_ffn_norm_pack_state_t *) data;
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

    // Per-worker VTCM scratch: 2 DMA slots (10 KB each = 20 KB per worker, 80 KB ping-pong across 8 workers)
    uint8_t * worker_base = st->vtcm_scratch + (size_t) ith * (2u * Q35_FFN_PAIR_BYTES);
    uint8_t * dma_slot[2] = {
        worker_base,
        worker_base + Q35_FFN_PAIR_BYTES,
    };

    // Prologue: push step 0 and step 1 if valid rows exist
    {
        const uint32_t r_p0 = pair_start << 1;
        if (r_p0 < n_rows) {
            const uint32_t fetch0 = (r_p0 + 1u < n_rows) ? 2u : 1u;
            const size_t   bytes0 = (size_t) fetch0 * Q35_FFN_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(dma_slot[0], st->cur_h_addr + (uint64_t) r_p0 * Q35_FFN_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
        }
        if (n_steps > 1u) {
            const uint32_t r_p1 = (pair_start + 1u) << 1;
            if (r_p1 < n_rows) {
                const uint32_t fetch1 = (r_p1 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes1 = (size_t) fetch1 * Q35_FFN_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(dma_slot[1], st->cur_h_addr + (uint64_t) r_p1 * Q35_FFN_ROW_BYTES),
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

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t rt      = pair_idx >> 4;
        const uint32_t r1_idx  = pair_idx & 15u;
        __fp16 *       act_row = st->vtcm_act_in + (size_t) rt * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_N_ELMS;

        q35_ffn_norm_and_pack_row_pair(act_row, cur_buf, st->vtcm_pnorm, r1_idx, r0_valid, r1_valid);

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_row0 = (pair_start + next_s) << 1;
            if (next_row0 < n_rows) {
                const uint32_t fetch_next = (next_row0 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes_next = (size_t) fetch_next * Q35_FFN_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_buf, st->cur_h_addr + (uint64_t) next_row0 * Q35_FFN_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
            }
        }
    }
}

static __attribute__((noinline)) void q35_ffn_crouton_swiglu_col_tile(
        HVX_Vector * restrict       dst_tile,
        const HVX_Vector * restrict gate_tile,
        const HVX_Vector * restrict up_tile,
        uint32_t                    rt_row_base,
        uint32_t                    n_rows) {
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    if (rt_row_base + 32u <= n_rows) {
        for (uint32_t r1 = 0u; r1 < 16u; ++r1) {
            const HVX_VectorPair gp = Q6_Wsf_vmpy_VhfVhf(gate_tile[r1], v_one_f16);
            const HVX_VectorPair up = Q6_Wsf_vmpy_VhfVhf(up_tile[r1],   v_one_f16);

            const HVX_Vector g0   = Q6_V_lo_W(gp);
            const HVX_Vector u0   = Q6_V_lo_W(up);
            const HVX_Vector sig0 = hvx_vec_fast_sigmoid_f32_guard(g0, v_one, v_max_exp, v_min_exp);
            const HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, sig0), u0);

            const HVX_Vector g1   = Q6_V_hi_W(gp);
            const HVX_Vector u1   = Q6_V_hi_W(up);
            const HVX_Vector sig1 = hvx_vec_fast_sigmoid_f32_guard(g1, v_one, v_max_exp, v_min_exp);
            const HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, sig1), u1);

            dst_tile[r1] = hvx_vec_f32_to_f16_shuff(out0, out1);
        }
        return;
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r1 = 0u; r1 < 16u; ++r1) {
        const uint32_t row0 = rt_row_base + (r1 << 1);
        const uint32_t row1 = row0 + 1u;

        if (row0 >= n_rows) {
            dst_tile[r1] = v_zero;
            continue;
        }

        const HVX_VectorPair gp = Q6_Wsf_vmpy_VhfVhf(gate_tile[r1], v_one_f16);
        const HVX_VectorPair up = Q6_Wsf_vmpy_VhfVhf(up_tile[r1],   v_one_f16);

        const HVX_Vector g0   = Q6_V_lo_W(gp);
        const HVX_Vector u0   = Q6_V_lo_W(up);
        const HVX_Vector sig0 = hvx_vec_fast_sigmoid_f32_guard(g0, v_one, v_max_exp, v_min_exp);
        const HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, sig0), u0);

        HVX_Vector out1 = v_zero;
        if (row1 < n_rows) {
            const HVX_Vector g1   = Q6_V_hi_W(gp);
            const HVX_Vector u1   = Q6_V_hi_W(up);
            const HVX_Vector sig1 = hvx_vec_fast_sigmoid_f32_guard(g1, v_one, v_max_exp, v_min_exp);
            out1                  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, sig1), u1);
        }

        dst_tile[r1] = hvx_vec_f32_to_f16_shuff(out0, out1);
    }
}

typedef struct {
    const __fp16 * vtcm_gate;
    const __fp16 * vtcm_up;
    __fp16 *       vtcm_dst;
    uint32_t       n_rows;
    uint32_t       n_row_tiles;
    uint32_t       dst_row_tile_stride;
    uint32_t       dst_col_tile_base;
} q35_ffn_crouton_swiglu_state_t;

static void q35_ffn_crouton_swiglu_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_ffn_crouton_swiglu_state_t * st = (const q35_ffn_crouton_swiglu_state_t *) data;
    struct htp_thread_trace *              tr = th->trace;

    const uint32_t ct         = ith;
    const uint32_t dst_ct     = st->dst_col_tile_base + ct;
    const uint32_t n_rows     = st->n_rows;
    const uint32_t n_rt       = st->n_row_tiles;
    const uint32_t dst_stride = st->dst_row_tile_stride;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, dst_ct);

    for (uint32_t rt = 0u; rt < n_rt; ++rt) {
        const size_t src_off = ((size_t) rt * Q35_FFN_GU_STEP_CT + ct) * HTP_MM_HMX_TILE_N_ELMS;
        const size_t dst_off = ((size_t) rt * dst_stride + dst_ct) * HTP_MM_HMX_TILE_N_ELMS;

        q35_ffn_crouton_swiglu_col_tile(
            (HVX_Vector *) (st->vtcm_dst + dst_off),
            (const HVX_Vector *) (st->vtcm_gate + src_off),
            (const HVX_Vector *) (st->vtcm_up + src_off),
            rt << 5,
            n_rows);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, dst_ct);
}

static inline size_t q35_ffn_gu_vtcm_req(
        uint32_t                  r_tiles,
        const q35_ffn_wt_plan_t * pg,
        const q35_ffn_wt_plan_t * pu,
        bool                      full_mid) {
    const size_t mid_bytes    = (size_t) r_tiles * (full_mid ? Q35_FFN_K_TILES_FF : (2u * Q35_FFN_GU_STEP_CT)) * HTP_MM_HMX_TILE_SIZE;
    const size_t act_in_bytes = (size_t) r_tiles * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t pnorm_bytes  = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t gu_out_bytes = 4u * (size_t) r_tiles * Q35_FFN_GU_STEP_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t g_wt_bytes   = pg->needs_dequant ? (pg->fp16_buf_bytes + 2u * pg->raw_buf_bytes) : (3u * pg->fp16_buf_bytes);
    const size_t u_wt_bytes   = pu->needs_dequant ? (pu->fp16_buf_bytes + 2u * pu->raw_buf_bytes) : (3u * pu->fp16_buf_bytes);
    const size_t wt_bytes     = g_wt_bytes + u_wt_bytes;
    const size_t norm_scratch = (size_t) Q35_N_HVX * 4u * Q35_FFN_ROW_BYTES;
    const size_t work_bytes   = hex_smax(gu_out_bytes + wt_bytes, norm_scratch);
    return mid_bytes + act_in_bytes + scales_bytes + pnorm_bytes + work_bytes;
}

static inline size_t q35_ffn_down_vtcm_req(
        uint32_t                  r_tiles,
        const q35_ffn_wt_plan_t * pd) {
    const size_t mid_bytes    = (size_t) r_tiles * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t hmx_out      = 2u * (size_t) r_tiles * Q35_FFN_DOWN_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_bufs     = 4u * hex_align_up((size_t) (r_tiles << 5) * Q35_FFN_DOWN_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t wt_bytes     = 2u * (pd->raw_buf_bytes + pd->fp16_buf_bytes);
    return mid_bytes + scales_bytes + hmx_out + res_bufs + wt_bytes;
}

static void q35_ffn_run_gu_chunk(
        struct htp_context *      ctx,
        dma_addr_t                cur_h_chunk_addr,
        dma_addr_t                w_gate_addr,
        dma_addr_t                w_up_addr,
        const q35_ffn_wt_plan_t * pg,
        const q35_ffn_wt_plan_t * pu,
        uint32_t                  n_rows,
        uint32_t                  n_row_tiles,
        const float *             vtcm_pnorm,
        __fp16 *                  vtcm_scales,
        __fp16 *                  vtcm_act_in,
        uint8_t *                 vtcm_work_base,
        __fp16 *                  vtcm_mid_full,
        __fp16 *                  vtcm_mid_out0,
        __fp16 *                  vtcm_mid_out1,
        dma_addr_t                buf_a_chunk_addr) {
    dma_queue * dma = ctx->dma[0];

    // 1. Fused post_attn_norm + FP16 crouton pack into vtcm_act_in
    q35_ffn_norm_pack_state_t norm_st = {
        .cur_h_addr   = cur_h_chunk_addr,
        .vtcm_pnorm   = vtcm_pnorm,
        .vtcm_act_in  = vtcm_act_in,
        .vtcm_scratch = vtcm_work_base,
        .n_rows       = n_rows,
        .n_row_tiles  = n_row_tiles,
    };
    q35_spmd_run(ctx, q35_ffn_norm_pack_worker, &norm_st, Q35_N_HVX);

    // 2. Partition vtcm_work_base for gate/up double-buffered HMX + weight pipelines
    size_t       off       = 0u;
    const size_t out_bytes = (size_t) n_row_tiles * Q35_FFN_GU_STEP_CT * HTP_MM_HMX_TILE_SIZE;
    __fp16 *     vtcm_gate[2];
    __fp16 *     vtcm_up[2];
    __fp16 *     w_gate_f16[3];
    __fp16 *     w_up_f16[3];
    void *       w_gate_raw[3];
    void *       w_up_raw[3];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_gate[b] = (__fp16 *) (vtcm_work_base + off); off += out_bytes;
        vtcm_up[b]   = (__fp16 *) (vtcm_work_base + off); off += out_bytes;
    }
    if (pg->needs_dequant) {
        w_gate_f16[0] = (__fp16 *) (vtcm_work_base + off); off += pg->fp16_buf_bytes;
        w_gate_f16[1] = w_gate_f16[0];
        w_gate_f16[2] = w_gate_f16[0];
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_gate_raw[b] = (void *) (vtcm_work_base + off); off += pg->raw_buf_bytes;
        }
        w_gate_raw[2] = w_gate_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_gate_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pg->fp16_buf_bytes;
            w_gate_raw[b] = (void *) w_gate_f16[b];
        }
    }
    if (pu->needs_dequant) {
        w_up_f16[0] = (__fp16 *) (vtcm_work_base + off); off += pu->fp16_buf_bytes;
        w_up_f16[1] = w_up_f16[0];
        w_up_f16[2] = w_up_f16[0];
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_up_raw[b] = (void *) (vtcm_work_base + off); off += pu->raw_buf_bytes;
        }
        w_up_raw[2] = w_up_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_up_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pu->fp16_buf_bytes;
            w_up_raw[b] = (void *) w_up_f16[b];
        }
    }

    q35_hmx_job_t hmx_jobs[2];

    // Prologue: push s = 0 and s = 1 weight DMAs on single strict FIFO dma[0]
    for (uint32_t s = 0u; s < 2u; ++s) {
        dma_queue_push(dma,
                       dma_make_data(w_gate_raw[s], w_gate_addr + (uint64_t) s * pg->step_src_bytes),
                       pg->aligned_tile_size, pg->tile_size, pg->tile_size, pg->dma_height);
        dma_queue_push(dma,
                       dma_make_data(w_up_raw[s], w_up_addr + (uint64_t) s * pu->step_src_bytes),
                       pu->aligned_tile_size, pu->tile_size, pu->tile_size, pu->dma_height);
    }

    const size_t mid_2d_width      = Q35_FFN_GU_STEP_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t mid_2d_dst_stride = Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
    __fp16 *     mid_out_bufs[2]   = { vtcm_mid_out0, vtcm_mid_out1 };
    uint32_t     g_slot            = 0u;
    uint32_t     u_slot            = 0u;
    uint32_t     g_next_slot       = pg->needs_dequant ? 0u : 2u;
    uint32_t     u_next_slot       = pu->needs_dequant ? 0u : 2u;

    for (uint32_t s = 0u; s < Q35_FFN_GU_STEPS; ++s) {
        const uint32_t cur = s & 1u;

        // 1. Pop gate_s raw weight and dequantize to FP16 while HMX finishes up_{s-1}
        void * raw_g = (void *) dma_queue_pop(dma).dst;
        if (pg->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_gate_f16[g_slot], raw_g, Q35_FFN_GU_STEP_COLS, Q35_FFN_K_EMBD, pg->type, pg->div_n_k_tiles);
        }

        // 2. Pop up_s raw weight and (in Regime 2, s >= 3) mid_{s-3} writebacks in exact FIFO order
        void * raw_u = (void *) dma_queue_pop(dma).dst;
        if (!vtcm_mid_full && s >= 3u) {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                dma_queue_pop(dma);
            }
        }

        // 3. Wait for HMX(up_{s-1}) before submitting HMX(gate_s)
        if (s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_submit_matmul(ctx, &hmx_jobs[0], vtcm_gate[cur], vtcm_act_in, w_gate_f16[g_slot],
                              vtcm_scales, n_row_tiles, Q35_FFN_GU_STEP_CT, Q35_FFN_K_TILES_EMBD);

        // 4. Overlap HVX dequant(up_s) + HVX Crouton SwiGLU(s - 1) while HMX computes gate_s
        if (pu->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_up_f16[u_slot], raw_u, Q35_FFN_GU_STEP_COLS, Q35_FFN_K_EMBD, pu->type, pu->div_n_k_tiles);
        }

        const uint32_t next_s = s + 2u;
        if (next_s < Q35_FFN_GU_STEPS) {
            dma_queue_push(dma,
                           dma_make_data(w_gate_raw[g_next_slot], w_gate_addr + (uint64_t) next_s * pg->step_src_bytes),
                           pg->aligned_tile_size, pg->tile_size, pg->tile_size, pg->dma_height);
            dma_queue_push(dma,
                           dma_make_data(w_up_raw[u_next_slot], w_up_addr + (uint64_t) next_s * pu->step_src_bytes),
                           pu->aligned_tile_size, pu->tile_size, pu->tile_size, pu->dma_height);
        }

        if (s > 0u) {
            const uint32_t prev = (s - 1u) & 1u;
            if (vtcm_mid_full) {
                q35_ffn_crouton_swiglu_state_t sw_st = {
                    .vtcm_gate           = vtcm_gate[prev],
                    .vtcm_up             = vtcm_up[prev],
                    .vtcm_dst            = vtcm_mid_full,
                    .n_rows              = n_rows,
                    .n_row_tiles         = n_row_tiles,
                    .dst_row_tile_stride = Q35_FFN_K_TILES_FF,
                    .dst_col_tile_base   = (s - 1u) * Q35_FFN_GU_STEP_CT,
                };
                q35_spmd_run(ctx, q35_ffn_crouton_swiglu_worker, &sw_st, Q35_N_HVX);
            } else {
                q35_ffn_crouton_swiglu_state_t sw_st = {
                    .vtcm_gate           = vtcm_gate[prev],
                    .vtcm_up             = vtcm_up[prev],
                    .vtcm_dst            = mid_out_bufs[prev],
                    .n_rows              = n_rows,
                    .n_row_tiles         = n_row_tiles,
                    .dst_row_tile_stride = Q35_FFN_GU_STEP_CT,
                    .dst_col_tile_base   = 0u,
                };
                q35_spmd_run(ctx, q35_ffn_crouton_swiglu_worker, &sw_st, Q35_N_HVX);

                const uint64_t col_off = (uint64_t) (s - 1u) * mid_2d_width;
                const uint8_t * src_b  = (const uint8_t *) mid_out_bufs[prev];
                for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                    dma_queue_push(dma,
                                   dma_make_data((buf_a_chunk_addr + (uint64_t) rt * mid_2d_dst_stride + col_off),
                                                 src_b + (size_t) rt * mid_2d_width),
                                   mid_2d_width, mid_2d_width, mid_2d_width, 1u);
                }
            }
        }

        // 5. Wait for HMX(gate_s) then submit HMX(up_s)
        hmx_queue_pop(ctx->hmx_queue);
        q35_hmx_submit_matmul(ctx, &hmx_jobs[1], vtcm_up[cur], vtcm_act_in, w_up_f16[u_slot],
                              vtcm_scales, n_row_tiles, Q35_FFN_GU_STEP_CT, Q35_FFN_K_TILES_EMBD);

        g_slot      = pg->needs_dequant ? 0u : ((g_slot + 1u == 3u) ? 0u : (g_slot + 1u));
        u_slot      = pu->needs_dequant ? 0u : ((u_slot + 1u == 3u) ? 0u : (u_slot + 1u));
        g_next_slot = pg->needs_dequant ? (cur ^ 1u) : ((g_next_slot + 1u == 3u) ? 0u : (g_next_slot + 1u));
        u_next_slot = pu->needs_dequant ? (cur ^ 1u) : ((u_next_slot + 1u == 3u) ? 0u : (u_next_slot + 1u));
    }

    // Epilogue for s = 35
    {
        const uint32_t last = (Q35_FFN_GU_STEPS - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);

        if (vtcm_mid_full) {
            q35_ffn_crouton_swiglu_state_t sw_st = {
                .vtcm_gate           = vtcm_gate[last],
                .vtcm_up             = vtcm_up[last],
                .vtcm_dst            = vtcm_mid_full,
                .n_rows              = n_rows,
                .n_row_tiles         = n_row_tiles,
                .dst_row_tile_stride = Q35_FFN_K_TILES_FF,
                .dst_col_tile_base   = (Q35_FFN_GU_STEPS - 1u) * Q35_FFN_GU_STEP_CT,
            };
            q35_spmd_run(ctx, q35_ffn_crouton_swiglu_worker, &sw_st, Q35_N_HVX);
        } else {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                dma_queue_pop(dma);
            }

            q35_ffn_crouton_swiglu_state_t sw_st = {
                .vtcm_gate           = vtcm_gate[last],
                .vtcm_up             = vtcm_up[last],
                .vtcm_dst            = mid_out_bufs[last],
                .n_rows              = n_rows,
                .n_row_tiles         = n_row_tiles,
                .dst_row_tile_stride = Q35_FFN_GU_STEP_CT,
                .dst_col_tile_base   = 0u,
            };
            q35_spmd_run(ctx, q35_ffn_crouton_swiglu_worker, &sw_st, Q35_N_HVX);

            const uint64_t col_off = (uint64_t) (Q35_FFN_GU_STEPS - 1u) * mid_2d_width;
            const uint8_t * src_b  = (const uint8_t *) mid_out_bufs[last];
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                dma_queue_push(dma,
                               dma_make_data((buf_a_chunk_addr + (uint64_t) rt * mid_2d_dst_stride + col_off),
                                             src_b + (size_t) rt * mid_2d_width),
                               mid_2d_width, mid_2d_width, mid_2d_width, 1u);
            }
            for (uint32_t rt = 0u; rt < 2u * n_row_tiles; ++rt) {
                dma_queue_pop(dma);
            }
        }
    }
}

static void q35_ffn_run_down_chunk(
        struct htp_context *      ctx,
        dma_addr_t                w_down_addr,
        const q35_ffn_wt_plan_t * pd,
        dma_addr_t                cur_h_chunk_addr,
        dma_addr_t                alt_h_chunk_addr,
        uint32_t                  n_rows,
        uint32_t                  n_row_tiles,
        const __fp16 *            vtcm_f16_act,
        __fp16 *                  vtcm_scales,
        uint8_t *                 vtcm_work_base) {
    dma_queue * dma = ctx->dma[0];

    const size_t hmx_out_bytes = (size_t) n_row_tiles * Q35_FFN_DOWN_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_buf_bytes = hex_align_up((size_t) (n_row_tiles << 5) * Q35_FFN_DOWN_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t   off = 0u;
    __fp16 * vtcm_hmx_out[2];
    __fp16 * vtcm_res_in[2];
    __fp16 * vtcm_res_out[2];
    __fp16 * w_down_f16[3];
    void *   w_down_raw[3];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = (__fp16 *) (vtcm_work_base + off); off += hmx_out_bytes;
        vtcm_res_in[b]  = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        vtcm_res_out[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
    }
    if (pd->needs_dequant) {
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_down_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pd->fp16_buf_bytes;
            w_down_raw[b] = (void *)   (vtcm_work_base + off); off += pd->raw_buf_bytes;
        }
        w_down_f16[2] = w_down_f16[0];
        w_down_raw[2] = w_down_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_down_f16[b] = (__fp16 *) (vtcm_work_base + off); off += pd->fp16_buf_bytes;
            w_down_raw[b] = (void *) w_down_f16[b];
        }
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = Q35_FFN_DOWN_COLS * sizeof(__fp16);

    // Prologue on single strict FIFO dma[0]: [w0, w1, r0]
    dma_queue_push(dma,
                   dma_make_data(w_down_raw[0], w_down_addr),
                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
    if (1u < Q35_FFN_DOWN_STEPS) {
        dma_queue_push(dma,
                       dma_make_data(w_down_raw[1], w_down_addr + pd->step_src_bytes),
                       pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_in[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);

    uint32_t d_slot      = 0u;
    uint32_t d_next_slot = pd->needs_dequant ? 0u : 2u;

    for (uint32_t s = 0u; s < Q35_FFN_DOWN_STEPS; ++s) {
        const uint32_t cur = s & 1u;

        // 1. Pop w_down_s and dequantize to FP16 tiles
        void * raw_d = (void *) dma_queue_pop(dma).dst;
        if (pd->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_down_f16[d_slot], raw_d, Q35_FFN_DOWN_COLS, Q35_FFN_K_FF, pd->type, pd->div_n_k_tiles);
        }

        if (s == 0u) {
            // Submit HMX(0), then push w2 and r1 -> queue becomes [w1, r0, w2, r1]
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[0], vtcm_f16_act, w_down_f16[d_slot],
                                  vtcm_scales, n_row_tiles, Q35_FFN_DOWN_CT, Q35_FFN_K_TILES_FF);
            if (2u < Q35_FFN_DOWN_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_down_raw[d_next_slot], w_down_addr + 2u * pd->step_src_bytes),
                               pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
            }
            if (1u < Q35_FFN_DOWN_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            // Wait for HMX(s - 1), then immediately submit HMX(s)
            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_f16_act, w_down_f16[d_slot],
                                  vtcm_scales, n_row_tiles, Q35_FFN_DOWN_CT, Q35_FFN_K_TILES_FF);

            // Pop r_{s-1} and (for s >= 2) out_{s-2} in exact FIFO order
            dma_queue_pop(dma);
            if (s >= 2u) {
                dma_queue_pop(dma);
            }

            // Run HVX unpack + residual ADD for s - 1 while HMX computes s
            q35_ffn_down_epilogue_state_t ep_st = {
                .vtcm_hmx_out = vtcm_hmx_out[prev],
                .vtcm_res_in  = vtcm_res_in[prev],
                .vtcm_res_out = vtcm_res_out[prev],
                .n_rows       = n_rows,
            };
            q35_spmd_run(ctx, q35_ffn_down_epilogue_worker, &ep_st, Q35_N_HVX);

            // Push out_{s-1}, w_{s+2}, r_{s+1} in exact FIFO order
            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_out[prev]),
                           Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);

            const uint32_t next_w = s + 2u;
            if (next_w < Q35_FFN_DOWN_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_down_raw[d_next_slot], w_down_addr + (uint64_t) next_w * pd->step_src_bytes),
                               pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
            }

            const uint32_t next_r = s + 1u;
            if (next_r < Q35_FFN_DOWN_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[prev], cur_h_chunk_addr + (uint64_t) next_r * res_col_bytes),
                               res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
            }
        }

        d_slot      = pd->needs_dequant ? (cur ^ 1u) : ((d_slot + 1u == 3u) ? 0u : (d_slot + 1u));
        d_next_slot = pd->needs_dequant ? (cur ^ 1u) : ((d_next_slot + 1u == 3u) ? 0u : (d_next_slot + 1u));
    }

    // Epilogue for s = 39: queue holds [r39, out38]
    {
        const uint32_t last = (Q35_FFN_DOWN_STEPS - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        q35_ffn_down_epilogue_state_t ep_st = {
            .vtcm_hmx_out = vtcm_hmx_out[last],
            .vtcm_res_in  = vtcm_res_in[last],
            .vtcm_res_out = vtcm_res_out[last],
            .n_rows       = n_rows,
        };
        q35_spmd_run(ctx, q35_ffn_down_epilogue_worker, &ep_st, Q35_N_HVX);

        dma_queue_push(dma,
                       dma_make_data((alt_h_chunk_addr + (uint64_t) (Q35_FFN_DOWN_STEPS - 1u) * res_col_bytes), vtcm_res_out[last]),
                       Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

static __attribute__((noinline)) void q35_ffn_w8a8_quant_quad_f16_sb(
        uint8_t * restrict      tile_dst_base,
        float * restrict        d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t                rg,
        uint32_t                n_steps_64,
        uint32_t                valid_rows) {
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector       vmax_hf0  = Q6_V_vzero();
    HVX_Vector       vmax_hf1  = Q6_V_vzero();
    HVX_Vector       vmax_hf2  = Q6_V_vzero();
    HVX_Vector       vmax_hf3  = Q6_V_vzero();

    for (uint32_t step = 0u; step < n_steps_64; ++step) {
        const uint32_t off = step * 64u;
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(hvx_vmem(p0 + off), v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(hvx_vmem(p1 + off), v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(hvx_vmem(p2 + off), v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(hvx_vmem(p3 + off), v_abs_f16));
    }

    q35_ffn_w8a8_quant_quad_f16_sb_vmax(tile_dst_base, d_a_out, p0, p1, p2, p3,
                                        vmax_hf0, vmax_hf1, vmax_hf2, vmax_hf3,
                                        rg, n_steps_64, valid_rows);
}

static __attribute__((noinline)) void q35_ffn_w8a8_add_pack_quad_f16(
        HVX_Vector * restrict       res_out,
        const HVX_Vector * restrict res_in,
        const HVX_Vector * restrict lo_qf,
        const HVX_Vector * restrict hi_qf,
        uint32_t                    valid_rows) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < valid_rows; ++k) {
        const HVX_VectorPair vp_res = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[k]), v_one_f16);
        const HVX_Vector     s0     = Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[k], Q6_V_lo_W(vp_res));
        const HVX_Vector     s1     = Q6_Vqf32_vadd_Vqf32Vqf32(hi_qf[k], Q6_V_hi_W(vp_res));
        res_out[k]                  = q35_ffn_pack_qf32_to_f16_clamped(s0, s1);
    }
}

typedef struct {
    const uint8_t *       vtcm_gate;
    const uint8_t *       vtcm_up;
    const float *         vtcm_act_scales;
    const float *         vtcm_gate_dw;
    const float *         vtcm_up_dw;
    __fp16 *              vtcm_dst;
    HVX_Vector *          ddr_spad;
    uint32_t              n_rows;
    uint32_t              n_rt64;
    uint32_t              mc_pad;
    uint32_t              step_ct;
    struct fastdiv_values div_n_col_pairs;
    uint32_t              dst_row_stride_f16;
    uint32_t              dst_col_base;
} q35_ffn_w8a8_swiglu_state_t;

static __attribute__((noinline)) void q35_ffn_w8a8_eval_2g_tile_qf32(
        const uint8_t * restrict        p0,
        const uint8_t * restrict        p1,
        const float * restrict          dwp,
        const uint32_t (* restrict da_ptr)[32],
        HVX_Vector * restrict           out_qf,
        uint32_t                        n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));
    const uint32_t * da0     = da_ptr[0];
    const uint32_t * da1     = da_ptr[1];

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        out_qf[0] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        out_qf[1] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        out_qf[2] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        out_qf[3] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        p0     += 128u;
        p1     += 128u;
        da0    += 4u;
        da1    += 4u;
        out_qf += 4u;
    }
}

static __attribute__((noinline)) void q35_ffn_w8a8_eval_2g_tile_pack_f16(
        const uint8_t * restrict        p0,
        const uint8_t * restrict        p1,
        const float * restrict          dwp,
        const uint32_t (* restrict da_ptr)[32],
        const HVX_Vector * restrict     lo_qf,
        HVX_Vector * restrict           out_f16,
        uint32_t                        n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));
    const uint32_t * da0     = da_ptr[0];
    const uint32_t * da1     = da_ptr[1];

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        out_f16[0] = q35_ffn_pack_qf32_to_f16_clamped(lo_qf[0], hi0);
        out_f16[1] = q35_ffn_pack_qf32_to_f16_clamped(lo_qf[1], hi1);
        out_f16[2] = q35_ffn_pack_qf32_to_f16_clamped(lo_qf[2], hi2);
        out_f16[3] = q35_ffn_pack_qf32_to_f16_clamped(lo_qf[3], hi3);

        p0      += 128u;
        p1      += 128u;
        da0     += 4u;
        da1     += 4u;
        lo_qf   += 4u;
        out_f16 += 4u;
    }
}

static inline void q35_ffn_w8a8_eval_2g_chunk_f16(
        const uint8_t * restrict        p0_lo,
        const uint8_t * restrict        p1_lo,
        const float * restrict          dwp,
        const uint32_t (* restrict da_ptr)[32],
        HVX_Vector * restrict           lo_qf_buf,
        HVX_Vector * restrict           out_f16,
        uint32_t                        n_quads) {
    q35_ffn_w8a8_eval_2g_tile_qf32(p0_lo, p1_lo, dwp, da_ptr, lo_qf_buf, n_quads);
    q35_ffn_w8a8_eval_2g_tile_pack_f16(
        p0_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        p1_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        dwp + 64u, da_ptr, lo_qf_buf, out_f16, n_quads);
}

static __attribute__((noinline)) void q35_ffn_w8a8_add_pack_quad_f16_strided(
        HVX_Vector * restrict       res_out,
        const HVX_Vector * restrict res_in,
        const HVX_Vector * restrict lo_qf,
        const HVX_Vector * restrict hi_qf,
        uint32_t                    stride_vecs,
        uint32_t                    valid_rows) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < valid_rows; ++k) {
        const size_t         idx    = (size_t) k * stride_vecs;
        const HVX_VectorPair vp_res = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[idx]), v_one_f16);
        const HVX_Vector     s0     = Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[k], Q6_V_lo_W(vp_res));
        const HVX_Vector     s1     = Q6_Vqf32_vadd_Vqf32Vqf32(hi_qf[k], Q6_V_hi_W(vp_res));
        res_out[idx]                = q35_ffn_pack_qf32_to_f16_clamped(s0, s1);
    }
}

static __attribute__((noinline)) void q35_ffn_w8a8_swiglu_chunk_f16(
        __fp16 * restrict           dst_base,
        size_t                      dst_stride,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        uint32_t                    n_chunk_rows) {
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < n_chunk_rows; ++k) {
        const HVX_Vector g   = g_f16[k];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(g);
        const HVX_Vector raw = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(g, sig), u_f16[k]));
        const HVX_Vector out = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
        *(HVX_Vector *) (dst_base + (size_t) k * dst_stride) = out;
    }
}

static void q35_ffn_w8a8_gu_swiglu_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q35_ffn_w8a8_swiglu_state_t * st = (const q35_ffn_w8a8_swiglu_state_t *) data;
    struct htp_thread_trace *           tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t n_rblk      = (n_rows + 31u) >> 5;
    const uint32_t step_ct     = st->step_ct;
    const uint32_t n_pairs     = step_ct >> 1;
    const uint32_t total_units = n_rblk * n_pairs;
    const uint32_t u_first     = (total_units <= nth) ? ith : ((total_units * ith) >> 3);
    const uint32_t u_last      = (total_units <= nth) ? (ith + 1u) : ((total_units * (ith + 1u)) >> 3);
    const uint32_t u_end       = (u_last < total_units) ? u_last : total_units;

    if (u_first >= u_end) {
        return;
    }

    const size_t row_tile_stride = (size_t) step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t group_stride    = (size_t) st->n_rt64 * row_tile_stride;
    const size_t dst_stride      = (size_t) st->dst_row_stride_f16;

    uint32_t     da_buf[2][32] __attribute__((aligned(128)));
    HVX_Vector * spad      = st->ddr_spad + (size_t) ith * (3u * 32u);
    HVX_Vector * g_f16_buf = spad + 0u;
    HVX_Vector * u_f16_buf = spad + 32u;
    HVX_Vector * lo_qf_buf = spad + 64u;
    uint32_t (*da_ptr)[32] = da_buf;
    uint32_t   cur_rblk    = 0xffffffffu;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, u_first);

    for (uint32_t u = u_first; u < u_end; ++u) {
        const uint32_t r_blk = fastdiv(u, &st->div_n_col_pairs);
        const uint32_t cp    = u - r_blk * n_pairs;
        if (r_blk != cur_rblk) {
            da_ptr   = q35_ffn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, 2u);
            cur_rblk = r_blk;
        }

        const uint32_t  r_base   = r_blk << 5;
        const uint32_t  r_end    = (r_base + 32u < n_rows) ? (r_base + 32u) : n_rows;
        const uint32_t  n_quads  = (r_end - r_base + 3u) >> 2;
        const size_t    r0       = r_blk >> 1;
        const size_t    rg_off   = (size_t) ((r_blk & 1u) << 3) * 128u;
        const size_t    cp_off   = r0 * row_tile_stride + (size_t) cp * (4u * HTP_MM_HMX_TILE_SIZE) + rg_off;
        const uint8_t * g_cp     = st->vtcm_gate + cp_off;
        const uint8_t * u_cp     = st->vtcm_up   + cp_off;
        const float *   g_dw     = st->vtcm_gate_dw + ((size_t) cp << 7);
        const float *   u_dw     = st->vtcm_up_dw   + ((size_t) cp << 7);
        __fp16 *        dst_base = st->vtcm_dst + (size_t) r_base * dst_stride + st->dst_col_base + ((size_t) cp << 6);

        q35_ffn_w8a8_eval_2g_chunk_f16(g_cp, g_cp + group_stride, g_dw, da_ptr, lo_qf_buf, g_f16_buf, n_quads);
        q35_ffn_w8a8_eval_2g_chunk_f16(u_cp, u_cp + group_stride, u_dw, da_ptr, lo_qf_buf, u_f16_buf, n_quads);
        q35_ffn_w8a8_swiglu_chunk_f16(dst_base, dst_stride, g_f16_buf, u_f16_buf, r_end - r_base);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, u_first);
}

typedef struct {
    const __fp16 * vtcm_sb_f16;
    uint8_t *      vtcm_mid_u8;
    float *        vtcm_mid_scales;
    uint32_t       n_rows;
    uint32_t       n_rt64;
    uint32_t       mc_pad;
    uint32_t       group_idx;
    uint32_t       n_steps_64;
} q35_ffn_w8a8_quant_sb_state_t;

static void q35_ffn_w8a8_quant_sb_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_ffn_w8a8_quant_sb_state_t * st = (const q35_ffn_w8a8_quant_sb_state_t *) data;
    struct htp_thread_trace *             tr = th->trace;

    const uint32_t total_quads = st->n_rt64 << 4;
    const uint32_t kt_base     = st->group_idx << 6;
    const uint32_t n_kt        = st->n_steps_64 << 1;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, st->group_idx);

    for (uint32_t q = ith; q < total_quads; q += Q35_N_HVX) {
        const uint32_t row0       = q << 2;
        const uint32_t r0         = q >> 4;
        const uint32_t rg         = q & 15u;
        const uint32_t valid_rows = (row0 < st->n_rows) ? ((st->n_rows - row0 < 4u) ? (st->n_rows - row0) : 4u) : 0u;

        uint8_t * tile_dst_base = st->vtcm_mid_u8 +
                                  ((size_t) r0 * Q35_FFN_K_TILES_FF + kt_base) * HTP_MM_HMX_TILE_SIZE;
        float *   d_a_out       = st->vtcm_mid_scales + (size_t) st->group_idx * st->mc_pad + row0;

        if (valid_rows == 0u) {
            const HVX_Vector v_zero = Q6_V_vzero();
            const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
            hvx_vec_store_u(d_a_out, 4u * sizeof(float), v_zero);
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                ((HVX_Vector *) (tile_dst_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
            }
        } else {
            const __fp16 * p0 = st->vtcm_sb_f16 + (size_t) (row0 + 0u) * Q35_FFN_SB_COLS;
            const __fp16 * p1 = (valid_rows > 1u) ? (st->vtcm_sb_f16 + (size_t) (row0 + 1u) * Q35_FFN_SB_COLS) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (st->vtcm_sb_f16 + (size_t) (row0 + 2u) * Q35_FFN_SB_COLS) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (st->vtcm_sb_f16 + (size_t) (row0 + 3u) * Q35_FFN_SB_COLS) : p0;

            q35_ffn_w8a8_quant_quad_f16_sb(tile_dst_base, d_a_out, p0, p1, p2, p3, rg, st->n_steps_64, valid_rows);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, st->group_idx);
}

typedef struct {
    dma_addr_t buf_a_chunk_addr;
    uint8_t *  vtcm_act_u8;
    float *    vtcm_act_scales;
    uint8_t *  vtcm_scratch;
    uint32_t   n_rows;
    uint32_t   n_rt64;
    uint32_t   mc_pad;
} q35_ffn_w8a8_down_act_state_t;

static void q35_ffn_w8a8_down_act_quant_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_ffn_w8a8_down_act_state_t * st = (const q35_ffn_w8a8_down_act_state_t *) data;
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
    uint8_t *      worker_base = st->vtcm_scratch + (size_t) ith * (2u * Q35_FFN_FF_QUAD_BYTES);
    uint8_t *      dma_slot[2] = { worker_base, worker_base + Q35_FFN_FF_QUAD_BYTES };

    for (uint32_t p = 0u; p < 2u && p < n_steps; ++p) {
        const uint32_t r0 = (q_start + p) << 2;
        if (r0 < n_rows) {
            const uint32_t vr    = (n_rows - r0 < 4u) ? (n_rows - r0) : 4u;
            const size_t   bytes = (size_t) vr * Q35_FFN_FF_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(dma_slot[p], st->buf_a_chunk_addr + (uint64_t) r0 * Q35_FFN_FF_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t q          = q_start + s;
        const uint32_t row0       = q << 2;
        const uint32_t valid_rows = (row0 < n_rows) ? ((n_rows - row0 < 4u) ? (n_rows - row0) : 4u) : 0u;

        uint8_t * cur_buf = dma_slot[s & 1u];
        if (valid_rows > 0u) {
            cur_buf = (uint8_t *) dma_queue_pop(dq).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t r0            = q >> 4;
        const uint32_t rg            = q & 15u;
        uint8_t *      tile_row_base = st->vtcm_act_u8 + (size_t) r0 * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;

        if (valid_rows == 0u) {
            q35_ffn_w8a8_zero_quad_tiles(tile_row_base, st->vtcm_act_scales + row0,
                                         st->mc_pad, Q35_FFN_DOWN_NGROUPS, Q35_FFN_K_TILES_FF, rg);
        } else {
            const __fp16 * p0 = (const __fp16 *) cur_buf;
            const __fp16 * p1 = (valid_rows > 1u) ? (const __fp16 *) (cur_buf + 1u * Q35_FFN_FF_ROW_BYTES) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (const __fp16 *) (cur_buf + 2u * Q35_FFN_FF_ROW_BYTES) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (const __fp16 *) (cur_buf + 3u * Q35_FFN_FF_ROW_BYTES) : p0;

            for (uint32_t g = 0u; g < Q35_FFN_DOWN_NGROUPS; ++g) {
                const uint32_t k_start    = g * Q35_FFN_SB_COLS;
                const uint32_t n_steps_64 = (g < 4u) ? 32u : 16u;
                uint8_t *      tile_dst   = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;
                float *        d_a_out    = st->vtcm_act_scales + (size_t) g * st->mc_pad + row0;

                q35_ffn_w8a8_quant_quad_f16_sb(
                    tile_dst, d_a_out,
                    p0 + k_start, p1 + k_start, p2 + k_start, p3 + k_start,
                    rg, n_steps_64, valid_rows);
            }
        }

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_r0 = (q_start + next_s) << 2;
            if (next_r0 < n_rows) {
                const uint32_t vr_n    = (n_rows - next_r0 < 4u) ? (n_rows - next_r0) : 4u;
                const size_t   bytes_n = (size_t) vr_n * Q35_FFN_FF_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_buf, st->buf_a_chunk_addr + (uint64_t) next_r0 * Q35_FFN_FF_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
            }
        }
    }
}

static __attribute__((noinline)) void q35_ffn_w8a8_eval_5g_quad(
        const uint8_t * restrict  tp,
        const float * restrict    dw,
        size_t                    group_stride,
        const uint32_t * restrict da,
        HVX_Vector * restrict     out) {
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);
    HVX_Vector       v_acc0_qf = Q6_V_vzero();
    HVX_Vector       v_acc1_qf = Q6_V_vzero();
    HVX_Vector       v_acc2_qf = Q6_V_vzero();
    HVX_Vector       v_acc3_qf = Q6_V_vzero();

    for (uint32_t g = 0u; g < Q35_FFN_DOWN_NGROUPS; ++g) {
        const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);
        const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);
        const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dw);
        HVX_VectorPair   vp_i16   = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
        HVX_VectorPair   vp_i32_0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
        HVX_VectorPair   vp_i32_2 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
        v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc0_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_0)), da[0]), v_dw_qf));
        v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc1_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_0)), da[1]), v_dw_qf));
        v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc2_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_2)), da[2]), v_dw_qf));
        v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc3_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_2)), da[3]), v_dw_qf));
        tp += group_stride;
        dw += 32u;
        da += 32u;
    }

    out[0] = v_acc0_qf;
    out[1] = v_acc1_qf;
    out[2] = v_acc2_qf;
    out[3] = v_acc3_qf;
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    const __fp16 *  vtcm_res_in;
    __fp16 *        vtcm_res_out;
    uint32_t        n_rows;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
    uint32_t        down_ct;
} q35_ffn_w8a8_down_ep_state_t;

static void q35_ffn_w8a8_down_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_ffn_w8a8_down_ep_state_t * st = (const q35_ffn_w8a8_down_ep_state_t *) data;
    struct htp_thread_trace *            tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = (n_rows + 3u) >> 2;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t down_ct         = st->down_ct;
    const uint32_t n_col_pairs     = down_ct >> 1;
    const size_t   row_tile_stride = (size_t) down_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   group_stride    = (size_t) st->n_rt64 * row_tile_stride;

    const HVX_Vector * restrict res_in  = (const HVX_Vector *) st->vtcm_res_in;
    HVX_Vector * restrict       res_out = (HVX_Vector *) st->vtcm_res_out;

    uint32_t   da_buf[Q35_FFN_DOWN_NGROUPS][32] __attribute__((aligned(128)));
    HVX_Vector out_lo[4] __attribute__((aligned(128)));
    HVX_Vector out_hi[4] __attribute__((aligned(128)));
    uint32_t (*da_ptr)[32] = da_buf;
    uint32_t   cur_rblk    = 0xffffffffu;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);

    for (uint32_t q = q_start; q < q_end; ++q) {
        const uint32_t r     = q << 2;
        const uint32_t r_blk = r >> 5;
        if (r_blk != cur_rblk) {
            da_ptr   = q35_ffn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, Q35_FFN_DOWN_NGROUPS);
            cur_rblk = r_blk;
        }

        const uint32_t valid_rows = (r + 4u <= n_rows) ? 4u : (n_rows - r);
        const size_t   r0         = r >> 6;
        const size_t   rg         = (r & 63u) >> 2;
        const size_t   lane       = r & 31u;

        const uint8_t *  tp_row = st->vtcm_hmx_out + r0 * row_tile_stride + rg * 128u;
        const uint32_t * da     = &da_ptr[0][lane];

        if (n_col_pairs == 1u) {
            const float * dw0 = st->vtcm_wt_scales;
            const float * dw1 = st->vtcm_wt_scales + (size_t) Q35_FFN_DOWN_NGROUPS * 32u;
            q35_ffn_w8a8_eval_5g_quad(tp_row, dw0, group_stride, da, out_lo);
            q35_ffn_w8a8_eval_5g_quad(tp_row + 2u * HTP_MM_HMX_TILE_SIZE, dw1, group_stride, da, out_hi);
            q35_ffn_w8a8_add_pack_quad_f16(res_out + r, res_in + r, out_lo, out_hi, valid_rows);
        } else {
            for (uint32_t cp = 0u; cp < n_col_pairs; ++cp) {
                const uint32_t c0  = cp << 1;
                const uint8_t * tp0 = tp_row + (size_t) c0 * 2u * HTP_MM_HMX_TILE_SIZE;
                const uint8_t * tp1 = tp0 + 2u * HTP_MM_HMX_TILE_SIZE;
                const float *   dw0 = st->vtcm_wt_scales + (size_t) c0 * Q35_FFN_DOWN_NGROUPS * 32u;
                const float *   dw1 = dw0 + (size_t) Q35_FFN_DOWN_NGROUPS * 32u;
                q35_ffn_w8a8_eval_5g_quad(tp0, dw0, group_stride, da, out_lo);
                q35_ffn_w8a8_eval_5g_quad(tp1, dw1, group_stride, da, out_hi);
                const size_t base_idx = (size_t) r * n_col_pairs + cp;
                q35_ffn_w8a8_add_pack_quad_f16_strided(res_out + base_idx, res_in + base_idx, out_lo, out_hi, n_col_pairs, valid_rows);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);
}

static inline size_t q35_ffn_w8a8_gu_vtcm_req(
        uint32_t                       r64,
        const q35_ffn_w8a8_wt_plan_t * pg,
        const q35_ffn_w8a8_wt_plan_t * pu,
        uint32_t                       step_cols,
        bool                           regime1,
        bool                           dual_wt) {
    const uint32_t mc_pad       = r64 << 6;
    const uint32_t step_ct      = step_cols >> 5;
    const size_t   mid_u8_bytes = regime1 ? ((size_t) r64 * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE) : 0u;
    const size_t   mid_sc_bytes = regime1 ? hex_align_up((size_t) Q35_FFN_DOWN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE) : 0u;
    const size_t   act_u8_bytes = (size_t) r64 * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_FFN_GU_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   pnorm_bytes  = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   stage_bytes  = regime1
                                      ? hex_align_up((size_t) mc_pad * Q35_FFN_SB_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE)
                                      : (2u * hex_align_up((size_t) mc_pad * step_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE));
    const size_t   gu_out_bytes = 4u * (size_t) Q35_FFN_GU_NGROUPS * r64 * step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   wt_bytes     = dual_wt
                                      ? ((2u * pg->rescaled_buf_bytes + pg->raw_buf_bytes) +
                                         (2u * pu->rescaled_buf_bytes + pu->raw_buf_bytes))
                                      : ((pg->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE + pg->raw_buf_bytes) +
                                         (pu->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE + pu->raw_buf_bytes));
    const size_t   norm_scratch = (size_t) Q35_N_HVX * 2u * Q35_FFN_QUAD_BYTES;
    const size_t   work_bytes   = hex_smax(gu_out_bytes + wt_bytes, norm_scratch);
    return mid_u8_bytes + mid_sc_bytes + pnorm_bytes + act_u8_bytes + act_sc_bytes + stage_bytes + work_bytes;
}

// mode: 0 = dual (2 in-place res_buf, 2 raw, 2 rescaled), 1 = compact_dual_raw (2 res_buf, 2 raw, 1 rescaled), 2 = compact_single_raw (2 res_buf, 1 raw, 1 rescaled)
static inline size_t q35_ffn_w8a8_down_vtcm_req(
        uint32_t                       r64,
        uint32_t                       down_cols,
        const q35_ffn_w8a8_wt_plan_t * pd,
        bool                           regime1,
        uint32_t                       mode) {
    const uint32_t mc_pad       = r64 << 6;
    const uint32_t down_ct      = down_cols >> 5;
    const size_t   act_u8_bytes = (size_t) r64 * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_FFN_DOWN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   hmx_out      = 2u * (size_t) Q35_FFN_DOWN_NGROUPS * r64 * down_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   res_bufs     = 2u * hex_align_up((size_t) mc_pad * down_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t   sc_slot      = hex_align_up((size_t) down_ct * Q35_FFN_DOWN_NGROUPS * 128u, HTP_MM_HMX_TILE_SIZE);
    const size_t   wt_bytes     = (mode == 0u)
                                      ? (2u * (pd->raw_buf_bytes + pd->rescaled_buf_bytes))
                                      : (((mode == 1u) ? (2u * pd->raw_buf_bytes) : pd->raw_buf_bytes) + pd->rescaled_buf_bytes + sc_slot);
    const size_t   act_scratch  = regime1 ? 0u : ((size_t) Q35_N_HVX * 2u * Q35_FFN_FF_QUAD_BYTES);
    const size_t   work_bytes   = hex_smax(hmx_out + res_bufs + wt_bytes, act_scratch);
    return act_u8_bytes + act_sc_bytes + work_bytes;
}

static void q35_ffn_w8a8_run_gu_chunk(
        struct htp_context *           ctx,
        dma_addr_t                     cur_h_chunk_addr,
        dma_addr_t                     w_gate_addr,
        dma_addr_t                     w_up_addr,
        const q35_ffn_w8a8_wt_plan_t * pg,
        const q35_ffn_w8a8_wt_plan_t * pu,
        uint32_t                       step_cols,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const float *                  vtcm_pnorm,
        uint8_t *                      vtcm_act_u8,
        float *                        vtcm_act_scales,
        uint8_t *                      vtcm_work_base,
        uint8_t *                      vtcm_mid_u8_full,
        float *                        vtcm_mid_scales_full,
        __fp16 *                       vtcm_sb_f16,
        __fp16 *                       vtcm_mid_out0,
        __fp16 *                       vtcm_mid_out1,
        dma_addr_t                     buf_a_chunk_addr,
        bool                           dual_wt) {
    dma_queue *                 dma             = ctx->dma[0];
    const uint32_t              mc_pad          = n_rt64 << 6;
    const uint32_t              step_ct         = step_cols >> 5;
    const uint32_t              n_steps         = (step_cols == 256u) ? 36u : ((step_cols == 192u) ? 48u : 72u);
    const uint32_t              sb_mask         = (step_cols == 256u) ? 7u : 15u;
    const uint32_t              sb_shift        = (step_cols == 256u) ? 3u : 4u;
    const struct fastdiv_values div_n_col_pairs = ctx->n_hvx_divs[step_ct >> 1];

    size_t       off       = 0u;
    const size_t out_bytes = (size_t) Q35_FFN_GU_NGROUPS * n_rt64 * step_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    uint8_t *    vtcm_gate[2];
    uint8_t *    vtcm_up[2];
    uint8_t *    w_gate_rescaled[2];
    uint8_t *    w_up_rescaled[2];
    void *       w_gate_raw;
    void *       w_up_raw;

    vtcm_gate[0] = vtcm_work_base + off; off += out_bytes;
    vtcm_gate[1] = vtcm_work_base + off; off += out_bytes;
    vtcm_up[0]   = vtcm_work_base + off; off += out_bytes;
    vtcm_up[1]   = vtcm_work_base + off; off += out_bytes;
    if (dual_wt) {
        w_gate_rescaled[0] = vtcm_work_base + off; off += pg->rescaled_buf_bytes;
        w_gate_rescaled[1] = vtcm_work_base + off; off += pg->rescaled_buf_bytes;
        w_gate_raw         = (void *) (vtcm_work_base + off); off += pg->raw_buf_bytes;
        w_up_rescaled[0]   = vtcm_work_base + off; off += pu->rescaled_buf_bytes;
        w_up_rescaled[1]   = vtcm_work_base + off; off += pu->rescaled_buf_bytes;
        w_up_raw           = (void *) (vtcm_work_base + off); off += pu->raw_buf_bytes;
    } else {
        w_gate_rescaled[0] = vtcm_work_base + off;
        w_gate_rescaled[1] = w_gate_rescaled[0];
        off += pg->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE;
        w_gate_raw         = (void *) (vtcm_work_base + off); off += pg->raw_buf_bytes;
        w_up_rescaled[0]   = vtcm_work_base + off;
        w_up_rescaled[1]   = w_up_rescaled[0];
        off += pu->rescaled_buf_bytes + HTP_MM_HMX_TILE_SIZE;
        w_up_raw           = (void *) (vtcm_work_base + off); off += pu->raw_buf_bytes;
    }

    // 2. Fused post_attn_norm + W8A8 U8 SM quant into vtcm_act_u8 + vtcm_act_scales
    const size_t norm_scratch  = (size_t) Q35_N_HVX * 2u * Q35_FFN_QUAD_BYTES;
    const bool   preissue_gate = (vtcm_pnorm != NULL) &&
                                 ((uintptr_t) w_gate_raw >= (uintptr_t) (vtcm_work_base + norm_scratch));
    if (vtcm_pnorm != NULL) {
        if (preissue_gate) {
            dma_queue_push(dma,
                           dma_make_data(w_gate_raw, w_gate_addr),
                           pg->aligned_tile_size, pg->tile_size, pg->tile_size, pg->dma_height);
            dma_queue_save(dma);
        }
        q35_ffn_w8a8_norm_state_t norm_st = {
            .cur_h_addr      = cur_h_chunk_addr,
            .vtcm_norm       = vtcm_pnorm,
            .vtcm_act_u8     = vtcm_act_u8,
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_scratch    = vtcm_work_base,
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
        };
        q35_spmd_run(ctx, q35_ffn_w8a8_norm_pack_worker, &norm_st, Q35_N_HVX);
        if (preissue_gate) {
            dma_queue_restore(dma);
        }
    }

    const size_t  gate_sc_off[2] = {
        pg->weight_scales_offset,
        dual_wt ? pg->weight_scales_offset : (pg->weight_scales_offset + HTP_MM_HMX_TILE_SIZE),
    };
    const size_t  up_sc_off[2]   = {
        pu->weight_scales_offset,
        dual_wt ? pu->weight_scales_offset : (pu->weight_scales_offset + HTP_MM_HMX_TILE_SIZE),
    };
    const float * gate_dw[2]     = {
        (const float *) (w_gate_rescaled[0] + gate_sc_off[0]),
        (const float *) (w_gate_rescaled[1] + gate_sc_off[1]),
    };
    const float * up_dw[2]       = {
        (const float *) (w_up_rescaled[0] + up_sc_off[0]),
        (const float *) (w_up_rescaled[1] + up_sc_off[1]),
    };

    q35_hmx_job_t hmx_gate_jobs[2];
    q35_hmx_job_t hmx_up_jobs[2];

    // Prologue: push s = 0 gate (if not pre-issued) and up weight DMAs
    if (!preissue_gate) {
        dma_queue_push(dma,
                       dma_make_data(w_gate_raw, w_gate_addr),
                       pg->aligned_tile_size, pg->tile_size, pg->tile_size, pg->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(w_up_raw, w_up_addr),
                   pu->aligned_tile_size, pu->tile_size, pu->tile_size, pu->dma_height);

    const size_t slice_row_bytes = (size_t) step_cols * sizeof(__fp16);
    __fp16 *     mid_out_bufs[2] = { vtcm_mid_out0, vtcm_mid_out1 };

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_g = (void *) dma_queue_pop(dma).dst;
        if (!dual_wt && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_gate_rescaled[cur], pg->weight_bias_offset, gate_sc_off[cur],
            raw_g, step_cols, Q35_FFN_K_EMBD, Q35_FFN_GU_NGROUPS,
            &pg->div_n_groups, pg->aligned_tile_size, pg->type);
        if (dual_wt && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_submit_matmul_w8a8(
            ctx, &hmx_gate_jobs[cur], vtcm_gate[cur], vtcm_act_u8, w_gate_rescaled[cur],
            pg->weight_bias_offset, n_rt64, step_ct, Q35_FFN_K_TILES_EMBD, Q35_FFN_GU_NGROUPS);
        if (s + 1u < n_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_gate_raw, w_gate_addr + (uint64_t) (s + 1u) * pg->step_src_bytes),
                           pg->aligned_tile_size, pg->tile_size, pg->tile_size, pg->dma_height);
        }

        void * raw_u = (void *) dma_queue_pop(dma).dst;
        if (!dual_wt && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_up_rescaled[cur], pu->weight_bias_offset, up_sc_off[cur],
            raw_u, step_cols, Q35_FFN_K_EMBD, Q35_FFN_GU_NGROUPS,
            &pu->div_n_groups, pu->aligned_tile_size, pu->type);
        if (dual_wt && s > 0u) {
            hmx_queue_pop(ctx->hmx_queue);
        }
        q35_hmx_submit_matmul_w8a8(
            ctx, &hmx_up_jobs[cur], vtcm_up[cur], vtcm_act_u8, w_up_rescaled[cur],
            pu->weight_bias_offset, n_rt64, step_ct, Q35_FFN_K_TILES_EMBD, Q35_FFN_GU_NGROUPS);
        if (s + 1u < n_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_up_raw, w_up_addr + (uint64_t) (s + 1u) * pu->step_src_bytes),
                           pu->aligned_tile_size, pu->tile_size, pu->tile_size, pu->dma_height);
        }

        // 3. Overlap HVX SwiGLU(s - 1) with HMX(gate_s) + HMX(up_s), then pop mid_{s-2} and push mid_{s-1}
        if (s > 0u) {
            const uint32_t prev   = (s - 1u) & 1u;
            const uint32_t prev_s = s - 1u;
            if (vtcm_mid_u8_full) {
                q35_ffn_w8a8_swiglu_state_t sw_st = {
                    .vtcm_gate          = vtcm_gate[prev],
                    .vtcm_up            = vtcm_up[prev],
                    .vtcm_act_scales    = vtcm_act_scales,
                    .vtcm_gate_dw       = gate_dw[prev],
                    .vtcm_up_dw         = up_dw[prev],
                    .vtcm_dst           = vtcm_sb_f16,
                    .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
                    .n_rows             = n_rows,
                    .n_rt64             = n_rt64,
                    .mc_pad             = mc_pad,
                    .step_ct            = step_ct,
                    .div_n_col_pairs    = div_n_col_pairs,
                    .dst_row_stride_f16 = Q35_FFN_SB_COLS,
                    .dst_col_base       = (prev_s & sb_mask) * step_cols,
                };
                q35_spmd_run(ctx, q35_ffn_w8a8_gu_swiglu_worker, &sw_st, Q35_N_HVX);

                if ((prev_s & sb_mask) == sb_mask) {
                    q35_ffn_w8a8_quant_sb_state_t qsb_st = {
                        .vtcm_sb_f16     = vtcm_sb_f16,
                        .vtcm_mid_u8     = vtcm_mid_u8_full,
                        .vtcm_mid_scales = vtcm_mid_scales_full,
                        .n_rows          = n_rows,
                        .n_rt64          = n_rt64,
                        .mc_pad          = mc_pad,
                        .group_idx       = prev_s >> sb_shift,
                        .n_steps_64      = 32u,
                    };
                    q35_spmd_run(ctx, q35_ffn_w8a8_quant_sb_worker, &qsb_st, Q35_N_HVX);
                }
            } else {
                q35_ffn_w8a8_swiglu_state_t sw_st = {
                    .vtcm_gate          = vtcm_gate[prev],
                    .vtcm_up            = vtcm_up[prev],
                    .vtcm_act_scales    = vtcm_act_scales,
                    .vtcm_gate_dw       = gate_dw[prev],
                    .vtcm_up_dw         = up_dw[prev],
                    .vtcm_dst           = mid_out_bufs[prev],
                    .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
                    .n_rows             = n_rows,
                    .n_rt64             = n_rt64,
                    .mc_pad             = mc_pad,
                    .step_ct            = step_ct,
                    .div_n_col_pairs    = div_n_col_pairs,
                    .dst_row_stride_f16 = step_cols,
                    .dst_col_base       = 0u,
                };
                q35_spmd_run(ctx, q35_ffn_w8a8_gu_swiglu_worker, &sw_st, Q35_N_HVX);

                if (s >= 2u) {
                    dma_queue_pop(dma);
                }
                const uint64_t col_off = (uint64_t) prev_s * slice_row_bytes;
                dma_queue_push(dma,
                               dma_make_data((buf_a_chunk_addr + col_off), mid_out_bufs[prev]),
                               Q35_FFN_FF_ROW_BYTES, slice_row_bytes, slice_row_bytes, n_rows);
            }
        }
    }

    // Epilogue for last step
    {
        const uint32_t last_s = n_steps - 1u;
        const uint32_t last   = last_s & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        hmx_queue_pop(ctx->hmx_queue);

        if (vtcm_mid_u8_full) {
            q35_ffn_w8a8_swiglu_state_t sw_st = {
                .vtcm_gate          = vtcm_gate[last],
                .vtcm_up            = vtcm_up[last],
                .vtcm_act_scales    = vtcm_act_scales,
                .vtcm_gate_dw       = gate_dw[last],
                .vtcm_up_dw         = up_dw[last],
                .vtcm_dst           = vtcm_sb_f16,
                .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
                .n_rows             = n_rows,
                .n_rt64             = n_rt64,
                .mc_pad             = mc_pad,
                .step_ct            = step_ct,
                .div_n_col_pairs    = div_n_col_pairs,
                .dst_row_stride_f16 = Q35_FFN_SB_COLS,
                .dst_col_base       = (last_s & sb_mask) * step_cols,
            };
            q35_spmd_run(ctx, q35_ffn_w8a8_gu_swiglu_worker, &sw_st, Q35_N_HVX);

            q35_ffn_w8a8_quant_sb_state_t qsb_st = {
                .vtcm_sb_f16     = vtcm_sb_f16,
                .vtcm_mid_u8     = vtcm_mid_u8_full,
                .vtcm_mid_scales = vtcm_mid_scales_full,
                .n_rows          = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
                .group_idx       = 4u,
                .n_steps_64      = 16u,
            };
            q35_spmd_run(ctx, q35_ffn_w8a8_quant_sb_worker, &qsb_st, Q35_N_HVX);
        } else {
            if (n_steps >= 2u) {
                dma_queue_pop(dma);
            }

            q35_ffn_w8a8_swiglu_state_t sw_st = {
                .vtcm_gate          = vtcm_gate[last],
                .vtcm_up            = vtcm_up[last],
                .vtcm_act_scales    = vtcm_act_scales,
                .vtcm_gate_dw       = gate_dw[last],
                .vtcm_up_dw         = up_dw[last],
                .vtcm_dst           = mid_out_bufs[last],
                .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
                .n_rows             = n_rows,
                .n_rt64             = n_rt64,
                .mc_pad             = mc_pad,
                .step_ct            = step_ct,
                .div_n_col_pairs    = div_n_col_pairs,
                .dst_row_stride_f16 = step_cols,
                .dst_col_base       = 0u,
            };
            q35_spmd_run(ctx, q35_ffn_w8a8_gu_swiglu_worker, &sw_st, Q35_N_HVX);

            const uint64_t col_off = (uint64_t) last_s * slice_row_bytes;
            dma_queue_push(dma,
                           dma_make_data((buf_a_chunk_addr + col_off), mid_out_bufs[last]),
                           Q35_FFN_FF_ROW_BYTES, slice_row_bytes, slice_row_bytes, n_rows);
            dma_queue_pop(dma);
        }
    }
}

static void q35_ffn_w8a8_run_down_chunk(
        struct htp_context *           ctx,
        dma_addr_t                     w_down_addr,
        const q35_ffn_w8a8_wt_plan_t * pd,
        uint32_t                       down_cols,
        dma_addr_t                     cur_h_chunk_addr,
        dma_addr_t                     alt_h_chunk_addr,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const uint8_t *                vtcm_act_u8,
        const float *                  vtcm_act_scales,
        uint8_t *                      vtcm_work_base) {
    dma_queue *    dma           = ctx->dma[0];
    const uint32_t mc_pad        = n_rt64 << 6;
    const uint32_t down_ct       = down_cols >> 5;
    const uint32_t n_steps       = (down_cols == 128u) ? 20u : 40u;
    const size_t   hmx_out_bytes = (size_t) Q35_FFN_DOWN_NGROUPS * n_rt64 * down_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   res_buf_bytes = hex_align_up((size_t) mc_pad * down_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_res_buf[2];
    uint8_t * w_down_rescaled[2];
    void *    w_down_raw[2];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b]    = vtcm_work_base + off; off += hmx_out_bytes;
        vtcm_res_buf[b]    = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        w_down_rescaled[b] = vtcm_work_base + off; off += pd->rescaled_buf_bytes;
        w_down_raw[b]      = (void *) (vtcm_work_base + off); off += pd->raw_buf_bytes;
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = (size_t) down_cols * sizeof(__fp16);

    // Prologue on strict FIFO dma[0]: [w0, w1, r0]
    dma_queue_push(dma,
                   dma_make_data(w_down_raw[0], w_down_addr),
                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
    if (1u < n_steps) {
        dma_queue_push(dma,
                       dma_make_data(w_down_raw[1], w_down_addr + pd->step_src_bytes),
                       pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_buf[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t cur = s & 1u;

        // 1. Pop w_down_s and rescale to INT8 tiles (overlapped with HMX(s-1))
        void * raw_d = (void *) dma_queue_pop(dma).dst;
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_down_rescaled[cur], pd->weight_bias_offset, pd->weight_scales_offset,
            raw_d, down_cols, Q35_FFN_K_FF, Q35_FFN_DOWN_NGROUPS,
            &pd->div_n_groups, pd->aligned_tile_size, pd->type);

        if (s == 0u) {
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_u8, w_down_rescaled[0],
                pd->weight_bias_offset, n_rt64, down_ct, Q35_FFN_K_TILES_FF, Q35_FFN_DOWN_NGROUPS);
            if (2u < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_down_raw[0], w_down_addr + 2u * pd->step_src_bytes),
                               pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
            }
            if (1u < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_buf[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_down_rescaled[cur],
                pd->weight_bias_offset, n_rt64, down_ct, Q35_FFN_K_TILES_FF, Q35_FFN_DOWN_NGROUPS);

            dma_queue_pop(dma); // pop r_{s-1}
            if (s >= 2u) {
                dma_queue_pop(dma); // pop out_{s-2}, freeing vtcm_res_buf[cur]
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_buf[cur], cur_h_chunk_addr + (uint64_t) s * res_col_bytes),
                               res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
            }

            q35_ffn_w8a8_down_ep_state_t ep_st = {
                .vtcm_hmx_out    = vtcm_hmx_out[prev],
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_wt_scales  = (const float *) (w_down_rescaled[prev] + pd->weight_scales_offset),
                .vtcm_res_in     = vtcm_res_buf[prev],
                .vtcm_res_out    = vtcm_res_buf[prev],
                .n_rows          = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
                .down_ct         = down_ct,
            };
            q35_spmd_run(ctx, q35_ffn_w8a8_down_epilogue_worker, &ep_st, Q35_N_HVX);

            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_buf[prev]),
                           Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);

            const uint32_t next_w = s + 2u;
            if (next_w < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_down_raw[cur], w_down_addr + (uint64_t) next_w * pd->step_src_bytes),
                               pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
            }
        }
    }

    // Epilogue for s = n_steps - 1: queue holds [r_{last}, out_{last-1}]
    {
        const uint32_t last = (n_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        q35_ffn_w8a8_down_ep_state_t ep_st = {
            .vtcm_hmx_out    = vtcm_hmx_out[last],
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_wt_scales  = (const float *) (w_down_rescaled[last] + pd->weight_scales_offset),
            .vtcm_res_in     = vtcm_res_buf[last],
            .vtcm_res_out    = vtcm_res_buf[last],
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
            .down_ct         = down_ct,
        };
        q35_spmd_run(ctx, q35_ffn_w8a8_down_epilogue_worker, &ep_st, Q35_N_HVX);

        dma_queue_push(dma,
                       dma_make_data((alt_h_chunk_addr + (uint64_t) (n_steps - 1u) * res_col_bytes), vtcm_res_buf[last]),
                       Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

// Compact ffn_down pipeline: 1 or 2 raw + 1 rescaled weight buffer (double-buffered scales) + 2 in-place residual buffers
static void q35_ffn_w8a8_run_down_chunk_compact(
        struct htp_context *           ctx,
        dma_addr_t                     w_down_addr,
        const q35_ffn_w8a8_wt_plan_t * pd,
        uint32_t                       down_cols,
        bool                           dual_raw,
        dma_addr_t                     cur_h_chunk_addr,
        dma_addr_t                     alt_h_chunk_addr,
        uint32_t                       n_rows,
        uint32_t                       n_rt64,
        const uint8_t *                vtcm_act_u8,
        const float *                  vtcm_act_scales,
        uint8_t *                      vtcm_work_base) {
    dma_queue *    dma           = ctx->dma[0];
    const uint32_t mc_pad        = n_rt64 << 6;
    const uint32_t down_ct       = down_cols >> 5;
    const uint32_t n_steps       = (down_cols == 128u) ? 20u : 40u;
    const size_t   hmx_out_bytes = (size_t) Q35_FFN_DOWN_NGROUPS * n_rt64 * down_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   res_buf_bytes = hex_align_up((size_t) mc_pad * down_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_res_buf[2];
    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = vtcm_work_base + off; off += hmx_out_bytes;
        vtcm_res_buf[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
    }
    const size_t sc_slot      = hex_align_up((size_t) down_ct * Q35_FFN_DOWN_NGROUPS * 128u, HTP_MM_HMX_TILE_SIZE);
    uint8_t * w_down_rescaled = vtcm_work_base + off; off += pd->rescaled_buf_bytes + sc_slot;
    void *    w_down_raw[2];
    w_down_raw[0] = (void *) (vtcm_work_base + off); off += pd->raw_buf_bytes;
    w_down_raw[1] = dual_raw ? (void *) (vtcm_work_base + off) : w_down_raw[0];

    const size_t  down_sc_off[2] = { pd->weight_scales_offset, pd->weight_scales_offset + sc_slot };
    const float * down_dw[2]     = {
        (const float *) (w_down_rescaled + down_sc_off[0]),
        (const float *) (w_down_rescaled + down_sc_off[1]),
    };

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = (size_t) down_cols * sizeof(__fp16);

    if (dual_raw) {
        // Prologue: [w0, w1, r0]
        dma_queue_push(dma,
                       dma_make_data(w_down_raw[0], w_down_addr),
                       pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
        if (1u < n_steps) {
            dma_queue_push(dma,
                           dma_make_data(w_down_raw[1], w_down_addr + pd->step_src_bytes),
                           pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
        }
        dma_queue_push(dma,
                       dma_make_data(vtcm_res_buf[0], cur_h_chunk_addr),
                       res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);

        for (uint32_t s = 0u; s < n_steps; ++s) {
            const uint32_t cur = s & 1u;

            void * raw_d = (void *) dma_queue_pop(dma).dst;
            if (s > 0u) {
                hmx_queue_pop(ctx->hmx_queue);
            }
            q35_hmx_rescale_int_weight_chunk(
                ctx, w_down_rescaled, pd->weight_bias_offset, down_sc_off[cur],
                raw_d, down_cols, Q35_FFN_K_FF, Q35_FFN_DOWN_NGROUPS,
                &pd->div_n_groups, pd->aligned_tile_size, pd->type);
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_down_rescaled,
                pd->weight_bias_offset, n_rt64, down_ct, Q35_FFN_K_TILES_FF, Q35_FFN_DOWN_NGROUPS);

            if (s == 0u) {
                if (2u < n_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(w_down_raw[0], w_down_addr + 2u * pd->step_src_bytes),
                                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
                }
                if (1u < n_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(vtcm_res_buf[1], cur_h_chunk_addr + res_col_bytes),
                                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
                }
            } else {
                const uint32_t prev = (s - 1u) & 1u;
                dma_queue_pop(dma); // pop r_{s-1}
                if (s >= 2u) {
                    dma_queue_pop(dma); // pop out_{s-2}
                    dma_queue_push(dma,
                                   dma_make_data(vtcm_res_buf[cur], cur_h_chunk_addr + (uint64_t) s * res_col_bytes),
                                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
                }

                q35_ffn_w8a8_down_ep_state_t ep_st = {
                    .vtcm_hmx_out    = vtcm_hmx_out[prev],
                    .vtcm_act_scales = vtcm_act_scales,
                    .vtcm_wt_scales  = down_dw[prev],
                    .vtcm_res_in     = vtcm_res_buf[prev],
                    .vtcm_res_out    = vtcm_res_buf[prev],
                    .n_rows          = n_rows,
                    .n_rt64          = n_rt64,
                    .mc_pad          = mc_pad,
                    .down_ct         = down_ct,
                };
                q35_spmd_run(ctx, q35_ffn_w8a8_down_epilogue_worker, &ep_st, Q35_N_HVX);

                dma_queue_push(dma,
                               dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_buf[prev]),
                               Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);

                const uint32_t next_w = s + 2u;
                if (next_w < n_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(w_down_raw[cur], w_down_addr + (uint64_t) next_w * pd->step_src_bytes),
                                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
                }
            }
        }
    } else {
        // Prologue on strict FIFO dma[0]: [w0, r0]
        dma_queue_push(dma,
                       dma_make_data(w_down_raw[0], w_down_addr),
                       pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
        dma_queue_push(dma,
                       dma_make_data(vtcm_res_buf[0], cur_h_chunk_addr),
                       res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);

        for (uint32_t s = 0u; s < n_steps; ++s) {
            const uint32_t cur = s & 1u;

            if (s == 0u) {
                void * raw_d = (void *) dma_queue_pop(dma).dst; // pop w0 -> [r0]
                q35_hmx_rescale_int_weight_chunk(
                    ctx, w_down_rescaled, pd->weight_bias_offset, down_sc_off[0],
                    raw_d, down_cols, Q35_FFN_K_FF, Q35_FFN_DOWN_NGROUPS,
                    &pd->div_n_groups, pd->aligned_tile_size, pd->type);
                q35_hmx_submit_matmul_w8a8(
                    ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_u8, w_down_rescaled,
                    pd->weight_bias_offset, n_rt64, down_ct, Q35_FFN_K_TILES_FF, Q35_FFN_DOWN_NGROUPS);
                if (1u < n_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(w_down_raw[0], w_down_addr + pd->step_src_bytes),
                                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
                    dma_queue_push(dma,
                                   dma_make_data(vtcm_res_buf[1], cur_h_chunk_addr + res_col_bytes),
                                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
                }
            } else {
                const uint32_t prev = (s - 1u) & 1u;

                if (s <= 2u) {
                    dma_queue_pop(dma); // pop r_{s-1}
                }
                void * raw_d = (void *) dma_queue_pop(dma).dst; // pop w_s
                hmx_queue_pop(ctx->hmx_queue);
                q35_hmx_rescale_int_weight_chunk(
                    ctx, w_down_rescaled, pd->weight_bias_offset, down_sc_off[cur],
                    raw_d, down_cols, Q35_FFN_K_FF, Q35_FFN_DOWN_NGROUPS,
                    &pd->div_n_groups, pd->aligned_tile_size, pd->type);
                q35_hmx_submit_matmul_w8a8(
                    ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_down_rescaled,
                    pd->weight_bias_offset, n_rt64, down_ct, Q35_FFN_K_TILES_FF, Q35_FFN_DOWN_NGROUPS);

                if (s + 1u < n_steps) {
                    dma_queue_push(dma,
                                   dma_make_data(w_down_raw[0], w_down_addr + (uint64_t) (s + 1u) * pd->step_src_bytes),
                                   pd->aligned_tile_size, pd->tile_size, pd->tile_size, pd->dma_height);
                }

                if (s >= 3u) {
                    dma_queue_pop(dma); // pop r_{s-1}
                }
                if (s >= 2u) {
                    dma_queue_pop(dma); // pop out_{s-2}, freeing vtcm_res_buf[cur]
                    dma_queue_push(dma,
                                   dma_make_data(vtcm_res_buf[cur], cur_h_chunk_addr + (uint64_t) s * res_col_bytes),
                                   res_col_bytes, Q35_FFN_ROW_BYTES, res_col_bytes, n_rows);
                }

                q35_ffn_w8a8_down_ep_state_t ep_st = {
                    .vtcm_hmx_out    = vtcm_hmx_out[prev],
                    .vtcm_act_scales = vtcm_act_scales,
                    .vtcm_wt_scales  = down_dw[prev],
                    .vtcm_res_in     = vtcm_res_buf[prev],
                    .vtcm_res_out    = vtcm_res_buf[prev],
                    .n_rows          = n_rows,
                    .n_rt64          = n_rt64,
                    .mc_pad          = mc_pad,
                    .down_ct         = down_ct,
                };
                q35_spmd_run(ctx, q35_ffn_w8a8_down_epilogue_worker, &ep_st, Q35_N_HVX);

                dma_queue_push(dma,
                               dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_buf[prev]),
                               Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
            }
        }
    }

    // Epilogue for s = n_steps - 1: queue holds [r_{last}, out_{last-1}]
    {
        const uint32_t last = (n_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        q35_ffn_w8a8_down_ep_state_t ep_st = {
            .vtcm_hmx_out    = vtcm_hmx_out[last],
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_wt_scales  = down_dw[last],
            .vtcm_res_in     = vtcm_res_buf[last],
            .vtcm_res_out    = vtcm_res_buf[last],
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
            .down_ct         = down_ct,
        };
        q35_spmd_run(ctx, q35_ffn_w8a8_down_epilogue_worker, &ep_st, Q35_N_HVX);

        dma_queue_push(dma,
                       dma_make_data((alt_h_chunk_addr + (uint64_t) (n_steps - 1u) * res_col_bytes), vtcm_res_buf[last]),
                       Q35_FFN_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

static uint32_t q35_stage_ffn_prefill_w8a8(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  il,
        uint32_t                  m_ffn,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        uint64_t                  buf_a_addr,
        bool                      preq_u8_in_vtcm) {
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    const dma_addr_t w_pnorm_addr = weights_addrs[lw->post_attn_norm.slab_idx] + lw->post_attn_norm.off;
    const dma_addr_t w_gate_addr  = weights_addrs[lw->ffn_gate.slab_idx]       + lw->ffn_gate.off;
    const dma_addr_t w_up_addr    = weights_addrs[lw->ffn_up.slab_idx]         + lw->ffn_up.off;
    const dma_addr_t w_down_addr  = weights_addrs[lw->ffn_down.slab_idx]       + lw->ffn_down.off;

    const struct fastdiv_values div_g2 = { 1u, 1u };
    const struct fastdiv_values div_g5 = { 0x9999999Au, 3u };

    const uint32_t r64_total   = (m_ffn + 63u) >> 6;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    q35_ffn_w8a8_wt_plan_t pg, pu, pd;
    uint32_t gu_step_cols   = 256u;
    uint32_t down_r1_cols   = 128u;
    uint32_t down_r1_mode   = 0u;
    bool     down_r1_fit    = false;

    const size_t r1_preq_prefix = preq_u8_in_vtcm
                                      ? ((size_t) r64_total * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE +
                                         hex_align_up((size_t) Q35_FFN_GU_NGROUPS * (r64_total << 6) * sizeof(float), HTP_MM_HMX_TILE_SIZE))
                                      : 0u;

    static const uint32_t down_cands[2] = { 128u, 64u };
    for (uint32_t mode = 0u; mode < 3u && !down_r1_fit; ++mode) {
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            const uint32_t dc = down_cands[ci];
            q35_ffn_w8a8_wt_plan_t cd;
            q35_ffn_w8a8_init_wt_plan(&cd, (int) lw->ffn_down.type, Q35_FFN_K_FF, dc, Q35_FFN_DOWN_NGROUPS, div_g5);
            if (r1_preq_prefix + q35_ffn_w8a8_down_vtcm_req(r64_total, dc, &cd, true, mode) <= vtcm_budget) {
                down_r1_fit  = true;
                down_r1_cols = dc;
                down_r1_mode = mode;
                pd           = cd;
                break;
            }
        }
    }

    bool regime1_fit = false;
    if (down_r1_fit) {
        static const uint32_t r1_gu_cands[2] = { 256u, 128u };
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            const uint32_t sc = r1_gu_cands[ci];
            q35_ffn_w8a8_init_wt_plan(&pg, (int) lw->ffn_gate.type, Q35_FFN_K_EMBD, sc, Q35_FFN_GU_NGROUPS, div_g2);
            q35_ffn_w8a8_init_wt_plan(&pu, (int) lw->ffn_up.type,   Q35_FFN_K_EMBD, sc, Q35_FFN_GU_NGROUPS, div_g2);
            if (q35_ffn_w8a8_gu_vtcm_req(r64_total, &pg, &pu, sc, true, false) <= vtcm_budget) {
                gu_step_cols = sc;
                regime1_fit  = true;
                break;
            }
        }
    }

    q35_ffn_stage_snap snap;

    if (regime1_fit) {
        // Regime 1: Full VTCM residency (0 intermediate DDR bytes)
        const uint32_t mc_pad       = r64_total << 6;
        const size_t   mid_u8_bytes = (size_t) r64_total * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
        const size_t   mid_sc_bytes = hex_align_up((size_t) Q35_FFN_DOWN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
        const size_t   pnorm_bytes  = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
        const size_t   act_u8_bytes = (size_t) r64_total * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        const size_t   act_sc_bytes = hex_align_up((size_t) Q35_FFN_GU_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
        const size_t   sb_f16_bytes = hex_align_up((size_t) mc_pad * Q35_FFN_SB_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

        size_t    off = 0u;
        uint8_t * vtcm_act_u8;
        float *   vtcm_act_scales;
        uint8_t * vtcm_mid_u8;
        float *   vtcm_mid_scales;
        uint8_t * vtcm_down_work;
        float *   vtcm_pnorm;
        __fp16 *  vtcm_sb_f16;
        uint8_t * vtcm_gu_work;

        if (preq_u8_in_vtcm) {
            vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
            vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
            vtcm_mid_u8     = vtcm_base + off; off += mid_u8_bytes;
            vtcm_mid_scales = (float *) (vtcm_base + off); off += mid_sc_bytes;
            vtcm_down_work  = vtcm_base + off;
            vtcm_pnorm      = NULL;
            vtcm_sb_f16     = (__fp16 *) (vtcm_base + off); off += sb_f16_bytes;
            vtcm_gu_work    = vtcm_base + off;
        } else {
            vtcm_mid_u8     = vtcm_base + off; off += mid_u8_bytes;
            vtcm_mid_scales = (float *) (vtcm_base + off); off += mid_sc_bytes;
            vtcm_down_work  = vtcm_base + off;
            vtcm_pnorm      = (float *) (vtcm_base + off); off += pnorm_bytes;
            vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
            vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
            vtcm_sb_f16     = (__fp16 *) (vtcm_base + off); off += sb_f16_bytes;
            vtcm_gu_work    = vtcm_base + off;
        }

        ffn_stage_begin(env, &snap);
        if (vtcm_pnorm != NULL) {
            dma_sync_read(ctx->dma[0], vtcm_pnorm, w_pnorm_addr, Q35_FFN_WNORM_BYTES);
        }

        const bool r1_gu_dual = (q35_ffn_w8a8_gu_vtcm_req(r64_total, &pg, &pu, gu_step_cols, true, true) <= vtcm_budget);
        q35_ffn_w8a8_run_gu_chunk(
            ctx, cur_h_addr, w_gate_addr, w_up_addr, &pg, &pu,
            gu_step_cols, m_ffn, r64_total, vtcm_pnorm, vtcm_act_u8, vtcm_act_scales,
            vtcm_gu_work, vtcm_mid_u8, vtcm_mid_scales, vtcm_sb_f16,
            NULL, NULL, 0u, r1_gu_dual);
        ffn_stage_end(env, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) il, m_ffn, 1u);

        ffn_stage_begin(env, &snap);
        if (down_r1_mode == 0u) {
            q35_ffn_w8a8_run_down_chunk(
                ctx, w_down_addr, &pd, down_r1_cols, cur_h_addr, alt_h_addr,
                m_ffn, r64_total, vtcm_mid_u8, vtcm_mid_scales, vtcm_down_work);
        } else {
            q35_ffn_w8a8_run_down_chunk_compact(
                ctx, w_down_addr, &pd, down_r1_cols, down_r1_mode == 1u, cur_h_addr, alt_h_addr,
                m_ffn, r64_total, vtcm_mid_u8, vtcm_mid_scales, vtcm_down_work);
        }
        *cur_h_addr_io = alt_h_addr;
        *alt_h_addr_io = cur_h_addr;
        ffn_stage_end(env, &snap, Q35_STAGE_FFN_DOWN, (int16_t) il, m_ffn, 1u);

        return Q35_STATUS_OK;
    }

    // Regime 2: Large-M 2D-DMA FP16 slice streaming via scratch_arena buf_a
    // Pick (gu_step_cols, r64_gu, gu_dual_wt) minimizing weight passes, checking dual_wt at the balanced chunk size
    static const uint32_t gu_cands[3] = { 256u, 192u, 128u };
    uint32_t              r64_gu      = 0u;
    uint32_t              best_chunks = UINT32_MAX;
    bool                  gu_dual_wt  = false;
    gu_step_cols                      = 128u;
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const uint32_t         sc = gu_cands[ci];
        q35_ffn_w8a8_wt_plan_t cg, cu;
        q35_ffn_w8a8_init_wt_plan(&cg, (int) lw->ffn_gate.type, Q35_FFN_K_EMBD, sc, Q35_FFN_GU_NGROUPS, div_g2);
        q35_ffn_w8a8_init_wt_plan(&cu, (int) lw->ffn_up.type,   Q35_FFN_K_EMBD, sc, Q35_FFN_GU_NGROUPS, div_g2);
        uint32_t r = r64_total;
        while (r > 1u && q35_ffn_w8a8_gu_vtcm_req(r, &cg, &cu, sc, false, false) > vtcm_budget) {
            --r;
        }
        if (q35_ffn_w8a8_gu_vtcm_req(r, &cg, &cu, sc, false, false) <= vtcm_budget) {
            const uint32_t n_chunks = (r64_total + r - 1u) / r;
            const uint32_t r_bal    = (r64_total + n_chunks - 1u) / n_chunks;
            const bool     can_dual = (q35_ffn_w8a8_gu_vtcm_req(r_bal, &cg, &cu, sc, false, true) <= vtcm_budget);
            if (n_chunks < best_chunks || (n_chunks == best_chunks && can_dual && !gu_dual_wt)) {
                best_chunks  = n_chunks;
                gu_step_cols = sc;
                r64_gu       = r_bal;
                gu_dual_wt   = can_dual;
                pg           = cg;
                pu           = cu;
            }
        }
    }
    if (r64_gu == 0u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    // Pick ffn_down (down_cols, mode, r64_down): prefer full-overlap mode 0 (128 cols then 64 cols) minimizing weight passes.
    // Only use compact (mode 1/2) when it strictly reduces weight passes on wider weight types where saving a pass wins net cycles.
    uint32_t r64_down         = 0u;
    uint32_t down_cols        = 64u;
    uint32_t down_mode        = 0u;
    uint32_t best_down_chunks = UINT32_MAX;
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t         dc = down_cands[ci];
        q35_ffn_w8a8_wt_plan_t cd;
        q35_ffn_w8a8_init_wt_plan(&cd, (int) lw->ffn_down.type, Q35_FFN_K_FF, dc, Q35_FFN_DOWN_NGROUPS, div_g5);
        uint32_t r = r64_total;
        while (r > 1u && q35_ffn_w8a8_down_vtcm_req(r, dc, &cd, false, 0u) > vtcm_budget) {
            --r;
        }
        if (q35_ffn_w8a8_down_vtcm_req(r, dc, &cd, false, 0u) <= vtcm_budget) {
            const uint32_t n_chunks = (r64_total + r - 1u) / r;
            if (n_chunks < best_down_chunks) {
                best_down_chunks = n_chunks;
                down_cols        = dc;
                down_mode        = 0u;
                r64_down         = (r64_total + n_chunks - 1u) / n_chunks;
                pd               = cd;
            }
        }
    }
    // Check mode 1 (2 raw + 1 rescaled) and mode 2 (1 raw + 1 rescaled) for wider weights (or if mode 0 failed)
    {
        q35_ffn_w8a8_wt_plan_t cd64;
        q35_ffn_w8a8_init_wt_plan(&cd64, (int) lw->ffn_down.type, Q35_FFN_K_FF, 64u, Q35_FFN_DOWN_NGROUPS, div_g5);
        if (r64_down == 0u || cd64.step_src_bytes >= 400u * 1024u) {
            for (uint32_t mode = 1u; mode <= 2u; ++mode) {
                uint32_t r = r64_total;
                while (r > 1u && q35_ffn_w8a8_down_vtcm_req(r, 64u, &cd64, false, mode) > vtcm_budget) {
                    --r;
                }
                if (q35_ffn_w8a8_down_vtcm_req(r, 64u, &cd64, false, mode) <= vtcm_budget) {
                    const uint32_t n_chunks = (r64_total + r - 1u) / r;
                    if (n_chunks < best_down_chunks) {
                        best_down_chunks = n_chunks;
                        down_cols        = 64u;
                        down_mode        = mode;
                        r64_down         = (r64_total + n_chunks - 1u) / n_chunks;
                        pd               = cd64;
                    }
                }
            }
        }
    }
    if (r64_down == 0u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_gu   = r64_gu << 6;
    const uint32_t mc_down = r64_down << 6;

    // Stage 1: post_attn_norm + W8A8 gate/up + SwiGLU -> 2D bypass DMA into buf_a
    ffn_stage_begin(env, &snap);
    {
        const size_t pnorm_bytes   = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
        const size_t act_u8_bytes  = (size_t) r64_gu * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        const size_t act_sc_bytes  = hex_align_up((size_t) Q35_FFN_GU_NGROUPS * mc_gu * sizeof(float), HTP_MM_HMX_TILE_SIZE);
        const size_t mid_out_bytes = hex_align_up((size_t) mc_gu * gu_step_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

        size_t    off             = 0u;
        uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
        float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
        float *   vtcm_pnorm      = (float *) (vtcm_base + off); off += pnorm_bytes;
        __fp16 *  vtcm_mid_out0   = (__fp16 *) (vtcm_base + off); off += mid_out_bytes;
        __fp16 *  vtcm_mid_out1   = (__fp16 *) (vtcm_base + off); off += mid_out_bytes;
        uint8_t * vtcm_gu_work    = vtcm_base + off;

        const bool use_preq = preq_u8_in_vtcm && (m_ffn <= mc_gu);
        if (!use_preq) {
            dma_sync_read(ctx->dma[0], vtcm_pnorm, w_pnorm_addr, Q35_FFN_WNORM_BYTES);
        }

        for (uint32_t m0 = 0u; m0 < m_ffn; m0 += mc_gu) {
            const uint32_t n_rows = (m0 + mc_gu <= m_ffn) ? mc_gu : (m_ffn - m0);
            const uint32_t n_rt64 = (n_rows + 63u) >> 6;

            q35_ffn_w8a8_run_gu_chunk(
                ctx,
                cur_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                w_gate_addr,
                w_up_addr,
                &pg,
                &pu,
                gu_step_cols,
                n_rows,
                n_rt64,
                use_preq ? NULL : vtcm_pnorm,
                vtcm_act_u8,
                vtcm_act_scales,
                vtcm_gu_work,
                NULL,
                NULL,
                NULL,
                vtcm_mid_out0,
                vtcm_mid_out1,
                buf_a_addr + (uint64_t) m0 * Q35_FFN_FF_ROW_BYTES,
                gu_dual_wt);
        }
    }
    ffn_stage_end(env, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) il, m_ffn, 2u);

    // Stage 2: buf_a FP16 -> W8A8 U8 SM quant + ffn_down + 2D bypass DMA residual ADD
    ffn_stage_begin(env, &snap);
    {
        const size_t act_u8_bytes = (size_t) r64_down * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
        const size_t act_sc_bytes = hex_align_up((size_t) Q35_FFN_DOWN_NGROUPS * mc_down * sizeof(float), HTP_MM_HMX_TILE_SIZE);

        size_t    off             = 0u;
        uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
        float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
        uint8_t * vtcm_down_work  = vtcm_base + off;

        for (uint32_t m0 = 0u; m0 < m_ffn; m0 += mc_down) {
            const uint32_t n_rows = (m0 + mc_down <= m_ffn) ? mc_down : (m_ffn - m0);
            const uint32_t n_rt64 = (n_rows + 63u) >> 6;
            const uint32_t mc_pad = n_rt64 << 6;

            q35_ffn_w8a8_down_act_state_t act_st = {
                .buf_a_chunk_addr = buf_a_addr + (uint64_t) m0 * Q35_FFN_FF_ROW_BYTES,
                .vtcm_act_u8      = vtcm_act_u8,
                .vtcm_act_scales  = vtcm_act_scales,
                .vtcm_scratch     = vtcm_down_work,
                .n_rows           = n_rows,
                .n_rt64           = n_rt64,
                .mc_pad           = mc_pad,
            };
            q35_spmd_run(ctx, q35_ffn_w8a8_down_act_quant_worker, &act_st, Q35_N_HVX);

            if (down_mode == 0u) {
                q35_ffn_w8a8_run_down_chunk(
                    ctx,
                    w_down_addr,
                    &pd,
                    down_cols,
                    cur_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                    alt_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                    n_rows,
                    n_rt64,
                    vtcm_act_u8,
                    vtcm_act_scales,
                    vtcm_down_work);
            } else {
                q35_ffn_w8a8_run_down_chunk_compact(
                    ctx,
                    w_down_addr,
                    &pd,
                    down_cols,
                    down_mode == 1u,
                    cur_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                    alt_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                    n_rows,
                    n_rt64,
                    vtcm_act_u8,
                    vtcm_act_scales,
                    vtcm_down_work);
            }
        }

        *cur_h_addr_io = alt_h_addr;
        *alt_h_addr_io = cur_h_addr;
    }
    ffn_stage_end(env, &snap, Q35_STAGE_FFN_DOWN, (int16_t) il, m_ffn, 2u);

    return Q35_STATUS_OK;
}

uint32_t q35_stage_ffn_prefill_hmx(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  il,
        uint32_t                  m_ffn,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        uint64_t                  buf_a_addr,
        bool                      preq_u8_in_vtcm) {
    const bool use_w8a8 = env->step_ops->use_w8a8;
    if (use_w8a8 &&
        htp_is_int_hmx_weight_type((int) lw->ffn_gate.type) &&
        htp_is_int_hmx_weight_type((int) lw->ffn_up.type) &&
        htp_is_int_hmx_weight_type((int) lw->ffn_down.type)) {
        return q35_stage_ffn_prefill_w8a8(env, lw, il, m_ffn, cur_h_addr_io, alt_h_addr_io, buf_a_addr, preq_u8_in_vtcm);
    }

    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    const dma_addr_t w_pnorm_addr = weights_addrs[lw->post_attn_norm.slab_idx] + lw->post_attn_norm.off;
    const dma_addr_t w_gate_addr  = weights_addrs[lw->ffn_gate.slab_idx]       + lw->ffn_gate.off;
    const dma_addr_t w_up_addr    = weights_addrs[lw->ffn_up.slab_idx]         + lw->ffn_up.off;
    const dma_addr_t w_down_addr  = weights_addrs[lw->ffn_down.slab_idx]       + lw->ffn_down.off;

    q35_ffn_wt_plan_t pg, pu, pd;
    q35_ffn_init_wt_plan(&pg, (int) lw->ffn_gate.type, Q35_FFN_K_EMBD, Q35_FFN_GU_STEP_COLS);
    q35_ffn_init_wt_plan(&pu, (int) lw->ffn_up.type,   Q35_FFN_K_EMBD, Q35_FFN_GU_STEP_COLS);
    q35_ffn_init_wt_plan(&pd, (int) lw->ffn_down.type, Q35_FFN_K_FF,   Q35_FFN_DOWN_COLS);

    const uint32_t r_total     = (m_ffn + 31u) >> 5;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    const bool regime1_fit =
        (q35_ffn_gu_vtcm_req(r_total, &pg, &pu, true) <= vtcm_budget) &&
        (q35_ffn_down_vtcm_req(r_total, &pd)          <= vtcm_budget);

    q35_ffn_stage_snap snap;

    if (regime1_fit) {
        // Regime 1: Full VTCM residency (0 intermediate DDR bytes)
        const size_t mid_bytes    = (size_t) r_total * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;
        const size_t act_in_bytes = (size_t) r_total * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
        const size_t pnorm_bytes  = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);

        __fp16 *  vtcm_ffn_mid = (__fp16 *) vtcm_base;
        __fp16 *  vtcm_scales  = (__fp16 *) (vtcm_base + mid_bytes);
        float *   vtcm_pnorm   = (float *)  (vtcm_base + mid_bytes + scales_bytes);
        __fp16 *  vtcm_act_in  = (__fp16 *) (vtcm_base + mid_bytes + scales_bytes + pnorm_bytes);
        uint8_t * vtcm_gu_work = vtcm_base + mid_bytes + scales_bytes + pnorm_bytes + act_in_bytes;

        ffn_stage_begin(env, &snap);
        q35_hmx_init_unit_scales(vtcm_scales);
        dma_sync_read(ctx->dma[0], vtcm_pnorm, w_pnorm_addr, Q35_FFN_WNORM_BYTES);

        q35_ffn_run_gu_chunk(
            ctx, cur_h_addr, w_gate_addr, w_up_addr, &pg, &pu,
            m_ffn, r_total, vtcm_pnorm, vtcm_scales, vtcm_act_in,
            vtcm_gu_work, vtcm_ffn_mid, NULL, NULL, 0u);
        ffn_stage_end(env, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) il, m_ffn, 1u);

        ffn_stage_begin(env, &snap);
        uint8_t * vtcm_down_work = vtcm_base + mid_bytes + scales_bytes;
        q35_ffn_run_down_chunk(
            ctx, w_down_addr, &pd, cur_h_addr, alt_h_addr,
            m_ffn, r_total, vtcm_ffn_mid, vtcm_scales, vtcm_down_work);
        *cur_h_addr_io = alt_h_addr;
        *alt_h_addr_io = cur_h_addr;
        ffn_stage_end(env, &snap, Q35_STAGE_FFN_DOWN, (int16_t) il, m_ffn, 1u);

        return Q35_STATUS_OK;
    }

    // Regime 2: Large-M 2D-DMA FP16 crouton streaming via scratch_arena buf_a
    uint32_t r_gu = r_total;
    while (r_gu > 1u && q35_ffn_gu_vtcm_req(r_gu, &pg, &pu, false) > vtcm_budget) {
        --r_gu;
    }
    if (q35_ffn_gu_vtcm_req(r_gu, &pg, &pu, false) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    uint32_t r_down = r_total;
    while (r_down > 1u && q35_ffn_down_vtcm_req(r_down, &pd) > vtcm_budget) {
        --r_down;
    }
    if (q35_ffn_down_vtcm_req(r_down, &pd) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_gu   = r_gu << 5;
    const uint32_t mc_down = r_down << 5;

    // Stage 1: post_attn_norm + gate/up + Crouton SwiGLU -> buf_a
    ffn_stage_begin(env, &snap);
    {
        const size_t scales_bytes  = HTP_MM_HMX_TILE_SIZE;
        const size_t pnorm_bytes   = hex_align_up(Q35_FFN_WNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
        const size_t act_in_bytes  = (size_t) r_gu * Q35_FFN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
        const size_t mid_out_bytes = (size_t) r_gu * Q35_FFN_GU_STEP_CT * HTP_MM_HMX_TILE_SIZE;

        __fp16 *  vtcm_scales   = (__fp16 *) vtcm_base;
        float *   vtcm_pnorm    = (float *)  (vtcm_base + scales_bytes);
        __fp16 *  vtcm_act_in   = (__fp16 *) (vtcm_base + scales_bytes + pnorm_bytes);
        __fp16 *  vtcm_mid_out0 = (__fp16 *) (vtcm_base + scales_bytes + pnorm_bytes + act_in_bytes);
        __fp16 *  vtcm_mid_out1 = (__fp16 *) (vtcm_base + scales_bytes + pnorm_bytes + act_in_bytes + mid_out_bytes);
        uint8_t * vtcm_gu_work  = vtcm_base + scales_bytes + pnorm_bytes + act_in_bytes + 2u * mid_out_bytes;

        q35_hmx_init_unit_scales(vtcm_scales);
        dma_sync_read(ctx->dma[0], vtcm_pnorm, w_pnorm_addr, Q35_FFN_WNORM_BYTES);

        const size_t mid_row_tile_bytes = Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;

        for (uint32_t m0 = 0u; m0 < m_ffn; m0 += mc_gu) {
            const uint32_t n_rows = (m0 + mc_gu <= m_ffn) ? mc_gu : (m_ffn - m0);
            const uint32_t n_rt   = (n_rows + 31u) >> 5;
            const uint32_t rt0    = m0 >> 5;

            q35_ffn_run_gu_chunk(
                ctx,
                cur_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                w_gate_addr,
                w_up_addr,
                &pg,
                &pu,
                n_rows,
                n_rt,
                vtcm_pnorm,
                vtcm_scales,
                vtcm_act_in,
                vtcm_gu_work,
                NULL,
                vtcm_mid_out0,
                vtcm_mid_out1,
                buf_a_addr + (uint64_t) rt0 * mid_row_tile_bytes);
        }
    }
    ffn_stage_end(env, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) il, m_ffn, 2u);

    // Stage 2: ffn_down + fused residual ADD via 2D bypass DMA
    ffn_stage_begin(env, &snap);
    {
        const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
        const size_t mid_in_bytes = (size_t) r_down * Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;

        __fp16 *  vtcm_scales    = (__fp16 *) vtcm_base;
        __fp16 *  vtcm_f16_act   = (__fp16 *) (vtcm_base + scales_bytes);
        uint8_t * vtcm_down_work = vtcm_base + scales_bytes + mid_in_bytes;

        q35_hmx_init_unit_scales(vtcm_scales);

        const size_t mid_row_tile_bytes = Q35_FFN_K_TILES_FF * HTP_MM_HMX_TILE_SIZE;

        for (uint32_t m0 = 0u; m0 < m_ffn; m0 += mc_down) {
            const uint32_t n_rows = (m0 + mc_down <= m_ffn) ? mc_down : (m_ffn - m0);
            const uint32_t n_rt   = (n_rows + 31u) >> 5;
            const uint32_t rt0    = m0 >> 5;

            dma_sync_read(ctx->dma[0],
                          vtcm_f16_act,
                          buf_a_addr + (uint64_t) rt0 * mid_row_tile_bytes,
                          (size_t) n_rt * mid_row_tile_bytes);

            q35_ffn_run_down_chunk(
                ctx,
                w_down_addr,
                &pd,
                cur_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                alt_h_addr + (uint64_t) m0 * Q35_FFN_ROW_BYTES,
                n_rows,
                n_rt,
                vtcm_f16_act,
                vtcm_scales,
                vtcm_down_work);
        }

        *cur_h_addr_io = alt_h_addr;
        *alt_h_addr_io = cur_h_addr;
    }
    ffn_stage_end(env, &snap, Q35_STAGE_FFN_DOWN, (int16_t) il, m_ffn, 2u);

    return Q35_STATUS_OK;
}

#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#include "qwen4-npu.h"
#include "htp-base.h"
#include "hvx-ops.h"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <string.h>

// ---------------------------------------------------------------------------
// SwiGLU elementwise: dst[M, ff] = silu(gate[M, ff]) * up[M, ff]
// ---------------------------------------------------------------------------

typedef struct {
    __fp16 *       g_buf;
    const __fp16 * u_buf;
    uint32_t       n_vecs;
} q4_moe_swiglu_ctx;

static void q4_moe_swiglu_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_moe_swiglu_ctx * st = (const q4_moe_swiglu_ctx *) data;
    HVX_Vector *              vg = (HVX_Vector *) st->g_buf;
    const HVX_Vector *        vu = (const HVX_Vector *) st->u_buf;
#if __HVX_ARCH__ >= 81
    const HVX_Vector v_max_hf = Q6_Vh_vsplat_R(0x7BFF);
    const HVX_Vector v_min_hf = Q6_Vh_vsplat_R(0xFBFF);

    #pragma clang loop unroll(disable)
    for (uint32_t v = ith; v < st->n_vecs; v += nth) {
        const HVX_Vector silu_q = hvx_vec_fast_silu_qf16(vg[v]);
        const HVX_Vector y      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(silu_q, vu[v]));
        vg[v] = Q6_Vhf_vmin_VhfVhf(v_max_hf, Q6_Vhf_vmax_VhfVhf(v_min_hf, y));
    }
#else
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    #pragma clang loop unroll(disable)
    for (uint32_t v = ith; v < st->n_vecs; v += nth) {
        const HVX_VectorPair gp    = hvx_vec_f16_to_f32_shuff(vg[v]);
        const HVX_Vector     g0    = Q6_V_lo_W(gp);
        const HVX_Vector     g1    = Q6_V_hi_W(gp);
        const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(g0, g1, v_one, v_max_exp, v_min_exp);
        const HVX_VectorPair up    = hvx_vec_f16_to_f32_shuff(vu[v]);
        const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, Q6_V_lo_W(sig01)), Q6_V_lo_W(up)));
        const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, Q6_V_hi_W(sig01)), Q6_V_hi_W(up)));
        vg[v] = hvx_vec_f32_to_f16_shuff(y0, y1);
    }
#endif
}

void q4_moe_swiglu_vtcm(struct htp_context * ctx, __fp16 * g_buf, const __fp16 * u_buf, uint32_t M, uint32_t ff) {
    const uint32_t n_vecs = (M * ff) / 64u;
    if (n_vecs == 0u) {
        return;
    }
    q4_moe_swiglu_ctx st = {
        .g_buf  = g_buf,
        .u_buf  = u_buf,
        .n_vecs = n_vecs,
    };
    q4_spmd_dispatch(ctx->spmd, q4_moe_swiglu_worker, &st, hex_smin(Q4_N_WORKERS, n_vecs));
}

static void q4_moe_swiglu_f16(
        struct htp_context * ctx,
        uint64_t             gate_addr,
        uint64_t             up_addr,
        uint64_t             dst_addr,
        uint32_t             M,
        uint32_t             ff) {
    dma_queue *    dq    = ctx->dma[0];
    const size_t   row_b = (size_t) ff * sizeof(__fp16);
    const uint32_t max_m = 512u; // 2 * 512 * 1024 B = 1 MB VTCM (fits 4 MB v81)

    for (uint32_t m0 = 0u; m0 < M; m0 += max_m) {
        const uint32_t cm    = hex_smin(max_m, M - m0);
        const size_t   total = (size_t) cm * row_b;
        const uint64_t off_b = (uint64_t) m0 * row_b;
        __fp16 *       g_buf = (__fp16 *) ctx->vtcm_base;
        __fp16 *       u_buf = (__fp16 *) (ctx->vtcm_base + hex_align_up(total, 128u));

        dma_queue_push(dq, dma_make_data(g_buf, gate_addr + off_b), total, total, total, 1u);
        dma_queue_push(dq, dma_make_data(u_buf, up_addr   + off_b), total, total, total, 1u);
        dma_queue_flush(dq);

        const uint32_t n_vecs = (cm * ff) / 64u;
        q4_moe_swiglu_ctx st = {
            .g_buf  = g_buf,
            .u_buf  = u_buf,
            .n_vecs = n_vecs,
        };
        q4_spmd_dispatch(ctx->spmd, q4_moe_swiglu_worker, &st, hex_smin(Q4_N_WORKERS, n_vecs));

        dma_sync_write(dq, dst_addr + off_b, g_buf, total);
    }
}

// ---------------------------------------------------------------------------
// Weighted accumulate: acc_f32[tok, 2048] += w * out_f16[row, 2048]
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t         acc_f32_addr;
    uint64_t         out_f16_addr;
    const __fp16 *   vtcm_out_f16;
    const uint32_t * tok_indices;
    const float *    weights;
    uint8_t *        vtcm_work;
    uint32_t         M;
} q4_moe_accum_ctx;

static void q4_moe_accum_ddr_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_accum_ctx * st      = (const q4_moe_accum_ctx *) data;
    dma_queue *              dq      = th->dma_q;
    const size_t             f32_row = Q4_N_EMBD * sizeof(float);
    const size_t             f16_row = Q4_N_EMBD * sizeof(__fp16);
    const size_t             stride  = f32_row + f16_row;
    float *                  acc_buf = (float *) (st->vtcm_work + (size_t) ith * stride);
    __fp16 *                 out_buf = (__fp16 *) (st->vtcm_work + (size_t) ith * stride + f32_row);

    for (uint32_t m = ith; m < st->M; m += nth) {
        const uint32_t   tok = st->tok_indices[m];
        const HVX_Vector v_w = hvx_vec_splat_f32(st->weights[m]);

        dma_queue_push(dq, dma_make_data(acc_buf, st->acc_f32_addr + (uint64_t) tok * f32_row), f32_row, f32_row, f32_row, 1u);
        dma_queue_push(dq, dma_make_data(out_buf, st->out_f16_addr + (uint64_t) m   * f16_row), f16_row, f16_row, f16_row, 1u);
        dma_queue_flush(dq);

        HVX_Vector *       va = (HVX_Vector *) acc_buf;
        const HVX_Vector * vo = (const HVX_Vector *) out_buf;
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair op = hvx_vec_f16_to_f32(vo[v]);
            va[2u * v + 0u] = hvx_vec_add_f32_f32(va[2u * v + 0u], hvx_vec_mul_f32_f32(Q6_V_lo_W(op), v_w));
            va[2u * v + 1u] = hvx_vec_add_f32_f32(va[2u * v + 1u], hvx_vec_mul_f32_f32(Q6_V_hi_W(op), v_w));
        }
        dma_sync_write(dq, st->acc_f32_addr + (uint64_t) tok * f32_row, acc_buf, f32_row);
    }
}

static void q4_moe_accum_vtcm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_accum_ctx * st = (const q4_moe_accum_ctx *) data;
    if (ith >= st->M) {
        return;
    }
    dma_queue *  dq         = th->dma_q;
    const size_t f32_row    = Q4_N_EMBD * sizeof(float);
    float *      acc_buf[2] = {
        (float *) (st->vtcm_work + (size_t) (ith * 2u + 0u) * f32_row),
        (float *) (st->vtcm_work + (size_t) (ith * 2u + 1u) * f32_row),
    };

    // 2-slot ping-pong: prime initial read and dummy write so main loop has fixed FIFO pops
    dma_queue_push(dq, dma_make_data(acc_buf[0], st->acc_f32_addr + (uint64_t) st->tok_indices[ith] * f32_row),
                   f32_row, f32_row, f32_row, 1u);
    dma_queue_push(dq, dma_make_data(0, acc_buf[1]), 0u, 0u, 0u, 0u);

    for (uint32_t m = ith, cur = 0u; m < st->M; m += nth, cur ^= 1u) {
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        const uint32_t nxt_m = m + nth;
        if (nxt_m < st->M) {
            const uint32_t nxt = cur ^ 1u;
            dma_queue_push(dq, dma_make_data(acc_buf[nxt], st->acc_f32_addr + (uint64_t) st->tok_indices[nxt_m] * f32_row),
                           f32_row, f32_row, f32_row, 1u);
        }

        const HVX_Vector   v_w = hvx_vec_splat_f32(st->weights[m]);
        HVX_Vector *       va  = (HVX_Vector *) acc_buf[cur];
        const HVX_Vector * vo  = (const HVX_Vector *) (st->vtcm_out_f16 + (size_t) m * Q4_N_EMBD);
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair op = hvx_vec_f16_to_f32(vo[v]);
            va[2u * v + 0u] = hvx_vec_add_f32_f32(va[2u * v + 0u], hvx_vec_mul_f32_f32(Q6_V_lo_W(op), v_w));
            va[2u * v + 1u] = hvx_vec_add_f32_f32(va[2u * v + 1u], hvx_vec_mul_f32_f32(Q6_V_hi_W(op), v_w));
        }

        dma_queue_push(dq, dma_make_data(st->acc_f32_addr + (uint64_t) st->tok_indices[m] * f32_row, acc_buf[cur]),
                       f32_row, f32_row, f32_row, 1u);
    }
    dma_queue_pop(dq);
}

static void q4_moe_init_vtcm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_accum_ctx * st = (const q4_moe_accum_ctx *) data;
    if (ith >= st->M) {
        return;
    }
    dma_queue *  dq      = th->dma_q;
    const size_t f32_row = Q4_N_EMBD * sizeof(float);
    float *      buf[2]  = {
        (float *) (st->vtcm_work + (size_t) (ith * 2u + 0u) * f32_row),
        (float *) (st->vtcm_work + (size_t) (ith * 2u + 1u) * f32_row),
    };

    dma_queue_push(dq, dma_make_data(0, buf[0]), 0u, 0u, 0u, 0u);
    dma_queue_push(dq, dma_make_data(0, buf[1]), 0u, 0u, 0u, 0u);

    for (uint32_t m = ith; m < st->M; m += nth) {
        float *            out_buf = (float *) (uintptr_t) dma_queue_pop(dq).src;
        const HVX_Vector   v_w     = hvx_vec_splat_f32(st->weights[m]);
        const HVX_Vector * vo      = (const HVX_Vector *) (st->vtcm_out_f16 + (size_t) m * Q4_N_EMBD);
        HVX_Vector *       va      = (HVX_Vector *) out_buf;
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair op = hvx_vec_f16_to_f32(vo[v]);
            va[2u * v + 0u] = hvx_vec_mul_f32_f32(Q6_V_lo_W(op), v_w);
            va[2u * v + 1u] = hvx_vec_mul_f32_f32(Q6_V_hi_W(op), v_w);
        }
        dma_queue_push(dq, dma_make_data(st->acc_f32_addr + (uint64_t) m * f32_row, out_buf),
                       f32_row, f32_row, f32_row, 1u);
    }
    dma_queue_flush(dq);
}

static void q4_moe_accum_rows(
        struct htp_context * ctx,
        uint64_t             acc_f32_addr,
        uint64_t             out_f16_addr,
        const __fp16 *       vtcm_out_f16,
        uint8_t *            vtcm_work,
        const uint32_t *     tok_indices,
        const float *        weights,
        uint32_t             M) {
    q4_moe_accum_ctx st = {
        .acc_f32_addr = acc_f32_addr,
        .out_f16_addr = out_f16_addr,
        .vtcm_out_f16 = vtcm_out_f16,
        .tok_indices  = tok_indices,
        .weights      = weights,
        .vtcm_work    = vtcm_work,
        .M            = M,
    };
    q4_spmd_fn_t fn = (vtcm_out_f16 != NULL)
        ? (tok_indices == NULL ? q4_moe_init_vtcm_worker : q4_moe_accum_vtcm_worker)
        : q4_moe_accum_ddr_worker;
    q4_spmd_dispatch(ctx->spmd, fn, &st, hex_smin(Q4_N_WORKERS, M));
}

void q4_moe_accum_rows_vtcm(
        struct htp_context * ctx,
        uint64_t             acc_f32_addr,
        const __fp16 *       vtcm_out_f16,
        uint8_t *            vtcm_work,
        const uint32_t *     tok_indices,
        const float *        weights,
        uint32_t             M) {
    q4_moe_accum_rows(ctx, acc_f32_addr, 0u, vtcm_out_f16, vtcm_work, tok_indices, weights, M);
}

// Run one expert (gate + up + SwiGLU + down) for a gathered mini-batch of M tokens
static int q4_moe_run_one_expert(
        struct htp_context *  ctx,
        const q4_exp_layout * el,
        const q4_exp_plan *   ep,
        uint64_t              exp_base_addr,
        uint64_t              x_in_addr,
        uint64_t *            x_u8_addr_p,
        const float *         x_da,
        uint64_t              acc_f32_addr,
        uint64_t              tmp_x_addr,
        uint64_t              tmp_gate_addr,
        uint64_t              tmp_up_addr,
        uint64_t              tmp_down_addr,
        const uint32_t *      tok_indices,
        const float *         tok_weights,
        uint32_t              M,
        bool                  use_fp16_hmx) {
    if (M == 0u) {
        return HTP_STATUS_OK;
    }

    const size_t   emb_row   = Q4_N_EMBD * sizeof(__fp16);
    const uint64_t x_u8_addr = x_u8_addr_p ? *x_u8_addr_p : 0u;

    // Fast VTCM-resident path for M <= 4 (avoids tmp_x / tmp_gate / tmp_up / tmp_down DDR traffic)
    if (M <= 4u && ep && ep->hvx_q8_supported) {
        const uint32_t x_tok_stride = (uint32_t) hex_align_up((size_t) (Q4_N_EMBD >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0, 128u);
        uint8_t *      vtcm_x_q8    = ctx->vtcm_base;
        __fp16 *       vtcm_down    = (__fp16 *) (vtcm_x_q8 + (size_t) M * x_tok_stride);
        __fp16 *       vtcm_x_f16   = (__fp16 *) ((uint8_t *) vtcm_down + hex_align_up((size_t) M * emb_row, 128u));
        uint8_t *      vtcm_scratch = (uint8_t *) vtcm_x_f16;

        dma_queue * dq = ctx->dma[0];
        for (uint32_t m = 0u; m < M; ++m) {
            dma_queue_push(dq, dma_make_data(vtcm_x_f16 + (size_t) m * Q4_N_EMBD,
                                             x_in_addr + (uint64_t) tok_indices[m] * emb_row),
                           emb_row, emb_row, emb_row, 1u);
        }
        dma_queue_flush(dq);

        uint32_t local_idx[4];
        for (uint32_t m = 0u; m < M; ++m) {
            local_idx[m] = m;
            q4_quant_act_q8_0_tiled(vtcm_x_f16 + (size_t) m * Q4_N_EMBD,
                                    vtcm_x_q8 + (size_t) m * x_tok_stride,
                                    Q4_N_EMBD);
        }

        const size_t scratch_used = (size_t) (vtcm_scratch - ctx->vtcm_base);
        int rc = q4_moe_expert_vtcm_hvx(
            ctx,
            exp_base_addr + el->gate_off,
            exp_base_addr + el->up_off,
            exp_base_addr + el->down_off,
            ep,
            vtcm_x_q8, x_tok_stride, local_idx, local_idx, tok_weights,
            M, NULL, false, vtcm_down,
            vtcm_scratch, ctx->vtcm_size - scratch_used);
        if (rc != HTP_STATUS_OK) return rc;

        q4_moe_accum_rows(ctx, acc_f32_addr, 0u, vtcm_down, vtcm_scratch, tok_indices, tok_weights, M);
        return HTP_STATUS_OK;
    }

    // Fused VTCM-resident W8A8 HMX path for M > 4 (avoids tmp_x/gate/up/down DDR traffic)
    if (M > 4u && ctx->hmx_enabled && !use_fp16_hmx &&
        q4_moe_type_supported_hmx_w8a8(el->gate_type) &&
        q4_moe_type_supported_hmx_w8a8(el->up_type) &&
        q4_moe_type_supported_hmx_w8a8(el->down_type)) {
        const int rc = q4_moe_expert_vtcm_hmx_w8a8(
            ctx,
            exp_base_addr + el->gate_off,
            exp_base_addr + el->up_off,
            exp_base_addr + el->down_off,
            el->gate_type, el->up_type, el->down_type,
            x_in_addr, x_u8_addr, x_da, acc_f32_addr, tok_indices, tok_weights, M);
        if (rc == HTP_STATUS_OK) {
            return HTP_STATUS_OK;
        }
    }

    uint64_t exp_x = tmp_x_addr;
    if (M == 1u) {
        exp_x = x_in_addr + (uint64_t) tok_indices[0] * emb_row;
    } else {
        // Invalidate prequantized x_u8 alias before overwriting tmp_x_addr
        if (x_u8_addr_p && *x_u8_addr_p == tmp_x_addr) {
            *x_u8_addr_p = 0u;
        }
        dma_queue * dq        = ctx->dma[0];
        uint8_t *   gather_b  = ctx->vtcm_base;
        // Keep chunk <= 128 so we never exceed dma_queue ring capacity (255 usable slots)
        const uint32_t max_cm = hex_smin(M, 128u);
        for (uint32_t m0 = 0u; m0 < M; m0 += max_cm) {
            const uint32_t cm = hex_smin(max_cm, M - m0);
            for (uint32_t m = 0u; m < cm; ++m) {
                dma_queue_push(dq, dma_make_data(gather_b + (size_t) m * emb_row,
                                                 x_in_addr + (uint64_t) tok_indices[m0 + m] * emb_row),
                               emb_row, emb_row, emb_row, 1u);
            }
            dma_queue_flush(dq);
            dma_sync_write(dq, tmp_x_addr + (uint64_t) m0 * emb_row, gather_b, (size_t) cm * emb_row);
        }
    }

    // Gate (2048 -> 512) & Up (2048 -> 512)
    int rc = q4_linear_f16(ctx, exp_x, exp_base_addr + el->gate_off, el->gate_type, Q4_BUF_TILED,
                           tmp_gate_addr, M, Q4_N_EMBD, Q4_N_FF_EXP, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    rc = q4_linear_f16(ctx, exp_x, exp_base_addr + el->up_off, el->up_type, Q4_BUF_TILED,
                       tmp_up_addr, M, Q4_N_EMBD, Q4_N_FF_EXP, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    // SwiGLU in-place into tmp_gate_addr
    q4_moe_swiglu_f16(ctx, tmp_gate_addr, tmp_up_addr, tmp_gate_addr, M, Q4_N_FF_EXP);

    // Down (512 -> 2048)
    rc = q4_linear_f16(ctx, tmp_gate_addr, exp_base_addr + el->down_off, el->down_type, Q4_BUF_TILED,
                       tmp_down_addr, M, Q4_N_FF_EXP, Q4_N_EMBD, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    // Scatter-accumulate weighted outputs into acc_f32_addr
    q4_moe_accum_rows(ctx, acc_f32_addr, tmp_down_addr, NULL, ctx->vtcm_base, tok_indices, tok_weights, M);
    return HTP_STATUS_OK;
}

typedef struct {
    uint64_t      acc_f32_addr;
    uint64_t      tmp_down_addr;
    const float * sh_gates;
    uint8_t *     vtcm_work;
    uint32_t      T;
} q4_moe_sh_init_ctx;

#define Q4_MOE_SH_INIT_BATCH 8u

static void q4_moe_sh_init_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_sh_init_ctx * st      = (const q4_moe_sh_init_ctx *) data;
    dma_queue *                dq      = th->dma_q;
    const uint32_t             t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t             t_start = ith * t_per_w;
    const uint32_t             t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    const size_t f32_row    = Q4_N_EMBD * sizeof(float);
    const size_t f16_row    = Q4_N_EMBD * sizeof(__fp16);
    const size_t f32_slot_b = (size_t) Q4_MOE_SH_INIT_BATCH * f32_row;
    const size_t f16_slot_b = (size_t) Q4_MOE_SH_INIT_BATCH * f16_row;
    const size_t w_stride   = 2u * (f32_slot_b + f16_slot_b);

    uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
    float *   acc_buf[2] = { (float *) base, (float *) (base + f32_slot_b) };
    __fp16 *  out_buf[2] = { (__fp16 *) (base + 2u * f32_slot_b), (__fp16 *) (base + 2u * f32_slot_b + f16_slot_b) };

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_MOE_SH_INIT_BATCH, t_end - pref);
        const size_t   nb  = (size_t) cnt * f16_row;
        dma_queue_push(dq, dma_make_data(st->acc_f32_addr, acc_buf[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(out_buf[i], st->tmp_down_addr + (uint64_t) pref * f16_row), nb, nb, nb, 1u);
        pref += cnt;
    }

    uint32_t cur  = t_start;
    uint32_t slot = 0u;
    while (cur < t_end) {
        const uint32_t cnt = hex_smin(Q4_MOE_SH_INIT_BATCH, t_end - cur);
        const size_t   wb  = (size_t) cnt * f32_row;

        dma_queue_pop(dq);
        dma_queue_pop(dq);

        for (uint32_t k = 0u; k < cnt; ++k) {
            const HVX_Vector   v_sg = hvx_vec_splat_f32(st->sh_gates[cur + k]);
            HVX_Vector *       va   = (HVX_Vector *) (acc_buf[slot] + (size_t) k * Q4_N_EMBD);
            const HVX_Vector * vo   = (const HVX_Vector *) (out_buf[slot] + (size_t) k * Q4_N_EMBD);
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_VectorPair op = hvx_vec_f16_to_f32(vo[v]);
                va[2u * v + 0u] = hvx_vec_mul_f32_f32(Q6_V_lo_W(op), v_sg);
                va[2u * v + 1u] = hvx_vec_mul_f32_f32(Q6_V_hi_W(op), v_sg);
            }
        }

        dma_queue_push(dq, dma_make_data(st->acc_f32_addr + (uint64_t) cur * f32_row, acc_buf[slot]), wb, wb, wb, 1u);
        if (pref < t_end) {
            const uint32_t ncnt = hex_smin(Q4_MOE_SH_INIT_BATCH, t_end - pref);
            const size_t   nnb  = (size_t) ncnt * f16_row;
            dma_queue_push(dq, dma_make_data(out_buf[slot], st->tmp_down_addr + (uint64_t) pref * f16_row), nnb, nnb, nnb, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

// Run shared expert for all T tokens and initialize acc_f32[T, 2048]
static int q4_moe_run_shared_expert(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        uint64_t                 x_in_addr,
        uint64_t                 acc_f32_addr,
        uint64_t                 tmp_gate_addr,
        uint64_t                 tmp_up_addr,
        uint64_t                 tmp_down_addr,
        const float *            sh_gates,
        uint32_t                 T,
        bool                     use_fp16_hmx) {
    // Fused VTCM-resident W8A8 HMX path for small/medium T (avoids tmp_gate/up/down DDR traffic)
    if (T > 4u && T <= 128u && ctx->hmx_enabled && !use_fp16_hmx &&
        ((lw->ffn_gate_shexp.flags & Q4_BUF_TILED) != 0u) &&
        ((lw->ffn_up_shexp.flags   & Q4_BUF_TILED) != 0u) &&
        ((lw->ffn_down_shexp.flags & Q4_BUF_TILED) != 0u) &&
        q4_moe_type_supported_hmx_w8a8(lw->ffn_gate_shexp.type) &&
        q4_moe_type_supported_hmx_w8a8(lw->ffn_up_shexp.type) &&
        q4_moe_type_supported_hmx_w8a8(lw->ffn_down_shexp.type)) {
        const int rc = q4_moe_expert_vtcm_hmx_w8a8(
            ctx,
            weights_addrs[lw->ffn_gate_shexp.slab_idx] + lw->ffn_gate_shexp.off,
            weights_addrs[lw->ffn_up_shexp.slab_idx]   + lw->ffn_up_shexp.off,
            weights_addrs[lw->ffn_down_shexp.slab_idx] + lw->ffn_down_shexp.off,
            lw->ffn_gate_shexp.type, lw->ffn_up_shexp.type, lw->ffn_down_shexp.type,
            x_in_addr, 0u, NULL, acc_f32_addr, NULL, sh_gates, T);
        if (rc == HTP_STATUS_OK) {
            return HTP_STATUS_OK;
        }
    }

    int rc = q4_linear_desc(ctx, weights_addrs, &lw->ffn_gate_shexp, x_in_addr, tmp_gate_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    rc = q4_linear_desc(ctx, weights_addrs, &lw->ffn_up_shexp, x_in_addr, tmp_up_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    q4_moe_swiglu_f16(ctx, tmp_gate_addr, tmp_up_addr, tmp_gate_addr, T, Q4_N_FF_SHEXP);

    rc = q4_linear_desc(ctx, weights_addrs, &lw->ffn_down_shexp, tmp_gate_addr, tmp_down_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    q4_moe_sh_init_ctx st = {
        .acc_f32_addr  = acc_f32_addr,
        .tmp_down_addr = tmp_down_addr,
        .sh_gates      = sh_gates,
        .vtcm_work     = ctx->vtcm_base,
        .T             = T,
    };
    q4_spmd_dispatch(ctx->spmd, q4_moe_sh_init_worker, &st, hex_smin(Q4_N_WORKERS, T));
    return HTP_STATUS_OK;
}

typedef struct {
    uint64_t  acc_f32_addr;
    uint64_t  x_in_addr;
    uint8_t * vtcm_work;
    uint32_t  T;
} q4_moe_f32_to_f16_ctx;

static void q4_moe_f32_to_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_f32_to_f16_ctx * st      = (const q4_moe_f32_to_f16_ctx *) data;
    dma_queue *                   dq      = th->dma_q;
    const size_t                  f32_row = Q4_N_EMBD * sizeof(float);
    const size_t                  f16_row = Q4_N_EMBD * sizeof(__fp16);
    const size_t                  stride  = f32_row + f16_row;
    float *                       acc_buf = (float *) (st->vtcm_work + (size_t) ith * stride);
    __fp16 *                      out_buf = (__fp16 *) (st->vtcm_work + (size_t) ith * stride + f32_row);

    for (uint32_t t = ith; t < st->T; t += nth) {
        dma_sync_read(dq, acc_buf, st->acc_f32_addr + (uint64_t) t * f32_row, f32_row);
        const HVX_Vector * va = (const HVX_Vector *) acc_buf;
        HVX_Vector *       vo = (HVX_Vector *) out_buf;
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            vo[v] = hvx_vec_f32_to_f16(
                q4_clamp_f16_vec(va[2u * v + 0u]),
                q4_clamp_f16_vec(va[2u * v + 1u]));
        }
        dma_sync_write(dq, st->x_in_addr + (uint64_t) t * f16_row, out_buf, f16_row);
    }
}

// ---------------------------------------------------------------------------
// Router: HVX softmax + top-8 + expert_weights_scale (SPMD-parallel for T > 4)
// ---------------------------------------------------------------------------

#define Q4_ROUTER_CHUNK 32u

static inline void q4_moe_route_one_token(
        const float * logits,
        float *       probs,
        uint16_t *    ids_t,
        float *       wts_t,
        uint16_t *    exp_cnt,
        float         expert_weights_scale) {
    const HVX_Vector * vl = (const HVX_Vector *) logits;
    HVX_Vector *       vp = (HVX_Vector *) probs;

    HVX_Vector vmax = Q6_Vsf_vmax_VsfVsf(
        Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(vl[0], vl[1]), Q6_Vsf_vmax_VsfVsf(vl[2], vl[3])),
        Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(vl[4], vl[5]), Q6_Vsf_vmax_VsfVsf(vl[6], vl[7])));
    const HVX_Vector v_gmax = hvx_vec_reduce_max_f32(vmax);

    // Flush diff < -40 to 0 so exp never produces subnormals
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-40.0f);
    const HVX_Vector v_zero    = Q6_V_vzero();
    HVX_Vector vsum = v_zero;
    for (uint32_t v = 0u; v < Q4_N_EXPERT / 32u; ++v) {
        const HVX_Vector     diff = hvx_vec_sub_f32_f32(vl[v], v_gmax);
        const HVX_VectorPred p_ok = Q6_Q_vcmp_gt_VsfVsf(diff, v_min_exp);
        const HVX_Vector     e    = Q6_V_vmux_QVV(p_ok, hvx_vec_exp_f32(diff), v_zero);
        vp[v] = e;
        vsum  = hvx_vec_add_f32_f32(vsum, e);
    }

    const HVX_Vector v_inv = hvx_vec_inverse_f32(hvx_vec_reduce_sum_f32(vsum));
    for (uint32_t v = 0u; v < Q4_N_EXPERT / 32u; ++v) {
        vp[v] = hvx_vec_mul_f32_f32(vp[v], v_inv);
    }

    float wsum = 0.0f;
    for (uint32_t k = 0u; k < Q4_N_EXPERT_USED; ++k) {
        float   best_v = -1.0f;
        int32_t best_e = 0;
        hvx_argmax_f32(probs, Q4_N_EXPERT, 0u, &best_v, &best_e);
        ids_t[k]      = (uint16_t) best_e;
        wts_t[k]      = best_v;
        probs[best_e] = -2.0f;
        wsum         += best_v;
        exp_cnt[best_e]++;
    }

    const float denom   = (wsum > 6.103515625e-5f) ? wsum : 6.103515625e-5f;
    const float inv_sum = hvx_vec_get_f32(
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(expert_weights_scale), hvx_vec_inverse_f32(hvx_vec_splat_f32(denom))));
    for (uint32_t k = 0u; k < Q4_N_EXPERT_USED; ++k) {
        wts_t[k] *= inv_sum;
    }
}

typedef struct {
    uint64_t   router_addr;
    uint16_t * exp_ids;
    float *    exp_wts;
    uint16_t * local_cnts; // [nth][Q4_N_EXPERT]
    uint8_t *  vtcm_work;
    uint32_t   T;
    float      expert_weights_scale;
} q4_moe_router_ctx;

static void q4_moe_router_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_router_ctx * st = (const q4_moe_router_ctx *) data;
    dma_queue *               dq = th->dma_q;

    uint16_t * my_cnt = st->local_cnts + (size_t) ith * Q4_N_EXPERT;
    memset(my_cnt, 0, Q4_N_EXPERT * sizeof(uint16_t));

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    if (t_start >= st->T) {
        return;
    }
    const uint32_t t_end = hex_smin(t_start + t_per_w, st->T);

    const size_t row_bytes  = Q4_N_EXPERT * sizeof(float); // 1024 B
    const size_t logits_b   = Q4_ROUTER_CHUNK * row_bytes; // 32 KB
    float *      logits_buf = (float *) (st->vtcm_work + (size_t) ith * logits_b);
    float        probs_buf[Q4_N_EXPERT] __attribute__((aligned(128)));

    for (uint32_t t0 = t_start; t0 < t_end; t0 += Q4_ROUTER_CHUNK) {
        const uint32_t nt = hex_smin(Q4_ROUTER_CHUNK, t_end - t0);
        dma_sync_read(dq, logits_buf, st->router_addr + (uint64_t) t0 * row_bytes, (size_t) nt * row_bytes);

        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t t = t0 + i;
            q4_moe_route_one_token(
                logits_buf + (size_t) i * Q4_N_EXPERT,
                probs_buf,
                st->exp_ids + (size_t) t * Q4_N_EXPERT_USED,
                st->exp_wts + (size_t) t * Q4_N_EXPERT_USED,
                my_cnt,
                st->expert_weights_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// Public MoE layer
// ---------------------------------------------------------------------------

static inline uint64_t q4_exp_slot_addr(
        const uint64_t * slab_addrs, uint32_t units_per_slab, uint32_t slot_stride, uint32_t unit_idx) {
    const uint32_t slab    = unit_idx / units_per_slab;
    const uint32_t in_slab = unit_idx % units_per_slab;
    return slab_addrs[slab] + (uint64_t) in_slab * slot_stride;
}

int q4_moe_layer(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_exp_layout *    exp_layout,
        const q4_exp_plan *      exp_plan,
        q4_exp_doorbell *        doorbell,
        q4_moe_doorbell_state *  db_state,
        const uint64_t *         exp_slab_addrs,
        uint32_t                 exp_units_per_slab,
        const uint64_t           exp_ring_addrs[2],
        uint64_t                 pinned_exps_addr,
        uint32_t                 exp_mode,
        uint32_t                 exp_slot_stride,
        uint32_t                 exp_layer_unit_base,
        uint32_t                 exp_layer_unit_step,
        uint32_t *               prefill_hist,
        float                    expert_weights_scale,
        uint64_t                 x_in_addr,
        uint64_t                 inj_addr,
        uint64_t                 res_hc_addr,
        uint64_t                 buf_a_addr,
        uint64_t                 buf_b_addr,
        uint64_t                 buf_c_addr,
        uint64_t                 buf_moe_addr,
        uint32_t                 layer_idx,
        uint32_t                 T,
        bool                     use_fp16_hmx,
        uint64_t                 comm_addr,
        uint64_t                 comm_slot_bytes,
        uint32_t                 n_npu,
        uint32_t                 rank,
        uint32_t *               comm_seq,
        void *                   prof_env_ptr) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }
    q4_step_env * prof_env = (q4_step_env *) prof_env_ptr;
    q4_stage_snap moe_snap;
    q4_stage_begin(prof_env, &moe_snap);

    // Scratch partition inside buf_a / buf_b / buf_c / buf_moe:
    //   acc_f32_addr : buf_a_addr (T * 2048 * 4 <= 8 MB; buf_a is T_max * 12288 * 2 = 24 MB)
    //   tmp_x_addr   : buf_b_addr (T * 2048 * 2 <= 4 MB)
    //   tmp_down_addr: buf_c_addr (T * 2048 * 2 <= 4 MB)
    //   tmp_gate_addr: buf_moe_addr (T * 512 * 2 <= 1 MB)
    //   tmp_up_addr  : buf_moe_addr + T * 512 * 2 (T * 512 * 2 <= 1 MB)
    //   router_out   : buf_c_addr (temp before experts: T * 256 * 4 <= 1 MB)
    //   sh_gate_out  : buf_c_addr + T * 256 * 4 (T * 1 * 4 <= 4 KB)
    const uint64_t acc_f32_addr  = buf_a_addr;
    const uint64_t tmp_x_addr    = buf_b_addr;
    const uint64_t tmp_down_addr = buf_c_addr;
    const uint64_t tmp_gate_addr = buf_moe_addr;
    const uint64_t tmp_up_addr   = buf_moe_addr + (uint64_t) T * Q4_N_FF_EXP * sizeof(__fp16);
    const uint64_t router_addr   = buf_c_addr;
    const uint64_t sh_gate_addr  = buf_c_addr + (uint64_t) T * Q4_N_EXPERT * sizeof(float);

    // 1. Router logits [T, 256] F32 + shared expert gate [T, 1] F32
    int rc = q4_linear_desc(ctx, weights_addrs, &lw->ffn_gate_inp, x_in_addr, router_addr, T, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    rc = q4_linear_desc(ctx, weights_addrs, &lw->ffn_gate_inp_shexp, x_in_addr, sh_gate_addr, T, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    // 2. Softmax + Top-8 + expert_weights_scale + O(T * 8) CSR expert-to-token index
    // Keep routing tables in ddr_spad_base (L1D/L2-cached DDR, faster than uncached scalar VTCM)
    uint16_t * exp_ids     = (uint16_t *) ctx->ddr_spad_base;                         // [T][8]
    float *    exp_wts     = (float *) (exp_ids + (size_t) T * Q4_N_EXPERT_USED);     // [T][8]
    float *    sh_gates    = exp_wts + (size_t) T * Q4_N_EXPERT_USED;                 // [T]
    uint32_t * csr_toks    = (uint32_t *) (sh_gates + T);                             // [T * 8]
    float *    csr_wts     = (float *) (csr_toks + (size_t) T * Q4_N_EXPERT_USED);    // [T * 8]
    uint32_t * csr_off     = (uint32_t *) (csr_wts + (size_t) T * Q4_N_EXPERT_USED);  // [257]
    uint16_t * unique_exps = (uint16_t *) (csr_off + (Q4_N_EXPERT + 1u));             // [256]
    uint16_t   exp_cnt[Q4_N_EXPERT];
    uint32_t   csr_cur_l1[Q4_N_EXPERT];
    memset(exp_cnt, 0, sizeof(exp_cnt));

    dma_queue * dq      = ctx->dma[0];
    float *     sh_vtcm = (float *) ctx->vtcm_base;

    dma_sync_read(dq, sh_vtcm, sh_gate_addr, (size_t) T * sizeof(float));
    {
        const uint32_t     sh_nvec = (T + 31u) / 32u;
        const HVX_Vector * vsh     = (const HVX_Vector *) sh_vtcm;
        for (uint32_t v = 0u; v < sh_nvec; ++v) {
            const uint32_t rem = hex_smin(32u, T - v * 32u);
            hvx_vec_store_u(sh_gates + (size_t) v * 32u, (size_t) rem * sizeof(float), hvx_vec_sigmoid_f32(vsh[v]));
        }
    }

    if (T > 4u) {
        const uint32_t nth        = hex_smin(Q4_N_WORKERS, T);
        uint16_t *     local_cnts = (uint16_t *) hex_align_up((uintptr_t) (unique_exps + Q4_N_EXPERT), 128u);
        uint8_t *      vtcm_work  = ctx->vtcm_base;

        q4_moe_router_ctx rst = {
            .router_addr          = router_addr,
            .exp_ids              = exp_ids,
            .exp_wts              = exp_wts,
            .local_cnts           = local_cnts,
            .vtcm_work            = vtcm_work,
            .T                    = T,
            .expert_weights_scale = expert_weights_scale,
        };
        q4_spmd_dispatch(ctx->spmd, q4_moe_router_worker, &rst, nth);

        for (uint32_t w = 0u; w < nth; ++w) {
            const uint16_t * wc = local_cnts + (size_t) w * Q4_N_EXPERT;
            for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
                exp_cnt[e] += wc[e];
            }
        }
    } else {
        float * logits_vtcm = (float *) ctx->vtcm_base;
        float   probs_l1[Q4_N_EXPERT] __attribute__((aligned(128)));
        dma_sync_read(dq, logits_vtcm, router_addr, (size_t) T * Q4_N_EXPERT * sizeof(float));
        for (uint32_t t = 0u; t < T; ++t) {
            q4_moe_route_one_token(
                logits_vtcm + (size_t) t * Q4_N_EXPERT,
                probs_l1,
                exp_ids + (size_t) t * Q4_N_EXPERT_USED,
                exp_wts + (size_t) t * Q4_N_EXPERT_USED,
                exp_cnt,
                expert_weights_scale);
        }
    }

    // Deduplicate active experts and build CSR offsets
    uint32_t n_unique = 0u;
    csr_off[0] = 0u;
    for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
        csr_cur_l1[e]   = csr_off[e];
        csr_off[e + 1u] = csr_off[e] + (uint32_t) exp_cnt[e];
        if (exp_cnt[e] > 0u) {
            unique_exps[n_unique++] = (uint16_t) e;
        }
    }

    // Ring expert cache doorbell for chunk 0 immediately (overlaps UFS I/O with CSR scatter + Q8_0 act quant)
    const bool early_db = (pinned_exps_addr == 0u) && (exp_mode == Q4_EXP_MODE_CACHE) && (doorbell != NULL) && (n_unique > 0u);
    uint32_t   early_seq = 0u;
    if (early_db) {
        const uint32_t nu0 = hex_smin(Q4_MAX_UNIQUE_EXPS, n_unique);
        early_seq              = ++db_state->req_seq;
        doorbell->req_layer    = (uint16_t) layer_idx;
        doorbell->req_n_unique = (uint16_t) nu0;
        for (uint32_t i = 0u; i < nu0; ++i) {
            doorbell->req_exp_ids[i] = unique_exps[i];
        }
        q4_db_flush_line((void *) doorbell, 256u);
        __atomic_store_n(&doorbell->req_seq, early_seq, __ATOMIC_RELEASE);
        q4_db_flush_line((void *) doorbell, 128u);
    }

    // Single O(T * 8) scatter into CSR arrays
    for (uint32_t t = 0u; t < T; ++t) {
        const uint16_t * ids_t = exp_ids + (size_t) t * Q4_N_EXPERT_USED;
        const float *    wts_t = exp_wts + (size_t) t * Q4_N_EXPERT_USED;
        for (uint32_t k = 0u; k < Q4_N_EXPERT_USED; ++k) {
            const uint16_t e   = ids_t[k];
            const uint32_t pos = csr_cur_l1[e]++;
            csr_toks[pos] = t;
            csr_wts[pos]  = wts_t[k];
        }
    }

    // Check if VTCM-resident decode fast-path can be used (T <= 4, all experts tiled Q4/Q8/Q6_K/IQ4_NL)
    q4_exp_plan sh_plan;
    bool vtcm_decode = false;
    if (T <= 4u && exp_plan && exp_plan->hvx_q8_supported &&
        ((lw->ffn_gate_shexp.flags & Q4_BUF_TILED) != 0u) &&
        ((lw->ffn_up_shexp.flags   & Q4_BUF_TILED) != 0u) &&
        ((lw->ffn_down_shexp.flags & Q4_BUF_TILED) != 0u)) {
        const q4_exp_layout sh_el = {
            .gate_type = lw->ffn_gate_shexp.type,
            .up_type   = lw->ffn_up_shexp.type,
            .down_type = lw->ffn_down_shexp.type,
        };
        q4_resolve_exp_plan(&sh_el, &sh_plan);
        vtcm_decode = sh_plan.hvx_q8_supported;
    }

    uint8_t * vtcm_x_q8         = NULL;
    float *   vtcm_acc_f32      = NULL;
    uint8_t * vtcm_scratch      = NULL;
    size_t    vtcm_scratch_size = 0u;
    uint32_t  x_tok_stride      = 0u;
    uint32_t  sh_tok_idx[4]     = { 0u, 1u, 2u, 3u };

    if (vtcm_decode) {
        const size_t emb_row = Q4_N_EMBD * sizeof(__fp16);
        x_tok_stride      = (uint32_t) hex_align_up((size_t) (Q4_N_EMBD >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0, 128u);
        vtcm_x_q8         = ctx->vtcm_base;
        vtcm_acc_f32      = (float *) (vtcm_x_q8 + (size_t) T * x_tok_stride);
        vtcm_scratch      = (uint8_t *) vtcm_acc_f32 + hex_align_up((size_t) T * Q4_N_EMBD * sizeof(float), 128u);
        vtcm_scratch_size = ctx->vtcm_size - (size_t) (vtcm_scratch - ctx->vtcm_base);

        // Load x_in[0..T-1] and quantize to tiled Q8_0 ONCE in VTCM for shared + all routed experts
        __fp16 * x_tmp = (__fp16 *) vtcm_scratch;
        dma_sync_read(dq, x_tmp, x_in_addr, (size_t) T * emb_row);
        for (uint32_t t = 0u; t < T; ++t) {
            q4_quant_act_q8_0_tiled(x_tmp + (size_t) t * Q4_N_EMBD,
                                    vtcm_x_q8 + (size_t) t * x_tok_stride,
                                    Q4_N_EMBD);
        }
    }

    // Pre-quantize x_in once per layer for W8A8 HMX routed experts (v81+); reuses tmp_x_addr (buf_b) and ddr_spad after unique_exps
    uint64_t x_u8_addr = 0u;
    float *  x_da      = NULL;
#if __HVX_ARCH__ >= 81
    const bool use_prequant_x = (!vtcm_decode && T > 4u && ctx->hmx_enabled && !use_fp16_hmx &&
                                 q4_moe_type_supported_hmx_w8a8(exp_layout->gate_type) &&
                                 q4_moe_type_supported_hmx_w8a8(exp_layout->up_type) &&
                                 q4_moe_type_supported_hmx_w8a8(exp_layout->down_type));
#else
    const bool use_prequant_x = false;
#endif
    if (use_prequant_x) {
        x_u8_addr = tmp_x_addr;
        x_da      = (float *) hex_align_up((uintptr_t) (unique_exps + Q4_N_EXPERT), 128u);
    }

    // 3. Execute experts according to mode (Pinned / Resident / Cache / Ring)
    q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_ROUTER, (int16_t) layer_idx, T, n_unique);
    if (pinned_exps_addr != 0u || exp_mode == Q4_EXP_MODE_RESIDENT) {
        const bool sharded_moe = (pinned_exps_addr == 0u && exp_mode == Q4_EXP_MODE_RESIDENT &&
                                  n_npu > 1u && comm_addr != 0u);

        // Direct-addressed experts (MTP pinned in hot trunk or all layers resident in exp_slab arenas)
        q4_stage_begin(prof_env, &moe_snap);
        if (!sharded_moe || rank == 0u) {
            if (vtcm_decode) {
                rc = q4_moe_expert_vtcm_hvx(
                    ctx,
                    weights_addrs[lw->ffn_gate_shexp.slab_idx] + lw->ffn_gate_shexp.off,
                    weights_addrs[lw->ffn_up_shexp.slab_idx]   + lw->ffn_up_shexp.off,
                    weights_addrs[lw->ffn_down_shexp.slab_idx] + lw->ffn_down_shexp.off,
                    &sh_plan,
                    vtcm_x_q8, x_tok_stride, sh_tok_idx, sh_tok_idx, sh_gates,
                    T, vtcm_acc_f32, true, NULL, vtcm_scratch, vtcm_scratch_size);
            } else {
                rc = q4_moe_run_shared_expert(ctx, weights_addrs, lw, x_in_addr, acc_f32_addr,
                                              tmp_gate_addr, tmp_up_addr, tmp_down_addr, sh_gates, T, use_fp16_hmx);
            }
            if (rc != HTP_STATUS_OK) return rc;
        } else if (vtcm_decode) {
            const HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector *     va     = (HVX_Vector *) vtcm_acc_f32;
            const size_t     nvec   = ((size_t) T * Q4_N_EMBD * sizeof(float)) >> 7;
            for (size_t v = 0u; v < nvec; ++v) {
                va[v] = v_zero;
            }
        } else {
            const uint64_t   acc_bytes = (uint64_t) T * Q4_N_EMBD * sizeof(float);
            const size_t     chunk_max = hex_align_down(hex_smin(ctx->vtcm_size, 512u * 1024u), 128u);
            const HVX_Vector v_zero    = Q6_V_vzero();
            HVX_Vector *     vz        = (HVX_Vector *) ctx->vtcm_base;
            for (size_t v = 0u; v < (chunk_max >> 7); ++v) {
                vz[v] = v_zero;
            }
            for (uint64_t off = 0u; off < acc_bytes; off += chunk_max) {
                const size_t chunk = (size_t) ((acc_bytes - off < chunk_max) ? (acc_bytes - off) : chunk_max);
                dma_sync_write(dq, acc_f32_addr + off, ctx->vtcm_base, chunk);
            }
        }
        if (use_prequant_x) {
            q4_moe_prequant_x_w8a8(ctx, x_in_addr, x_u8_addr, x_da, T);
        }
        q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_SHARED, (int16_t) layer_idx, T, 0u);

        q4_stage_begin(prof_env, &moe_snap);
        for (uint32_t u = 0u; u < n_unique; ++u) {
            if (sharded_moe && (u % n_npu) != rank) {
                continue;
            }
            const uint16_t   e        = unique_exps[u];
            const uint32_t   off      = csr_off[e];
            const uint32_t   M        = csr_off[e + 1u] - off;
            if (M > T) {
                FARF(ERROR, "qwen4-hexagon: moe resident bad M=%u > T=%u il=%u e=%u", M, T, layer_idx, (unsigned) e);
                return HTP_STATUS_INTERNAL_ERR;
            }
            const uint32_t * exp_toks = csr_toks + off;
            const float *    exp_w    = csr_wts + off;
            const uint64_t   e_addr   = (pinned_exps_addr != 0u)
                ? (pinned_exps_addr + (uint64_t) e * exp_layout->expert_stride)
                : q4_exp_slot_addr(exp_slab_addrs, exp_units_per_slab, exp_slot_stride,
                                   exp_layer_unit_base + (uint32_t) e * exp_layer_unit_step);
            if (vtcm_decode) {
                rc = q4_moe_expert_vtcm_hvx(
                    ctx,
                    e_addr + exp_layout->gate_off,
                    e_addr + exp_layout->up_off,
                    e_addr + exp_layout->down_off,
                    exp_plan,
                    vtcm_x_q8, x_tok_stride, exp_toks, exp_toks, exp_w,
                    M, vtcm_acc_f32, false, NULL, vtcm_scratch, vtcm_scratch_size);
            } else {
                rc = q4_moe_run_one_expert(ctx, exp_layout, exp_plan, e_addr, x_in_addr, &x_u8_addr, x_da, acc_f32_addr,
                                           tmp_x_addr, tmp_gate_addr, tmp_up_addr, tmp_down_addr,
                                           exp_toks, exp_w, M, use_fp16_hmx);
            }
            if (rc != HTP_STATUS_OK) return rc;
        }
        q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_EXPERTS, (int16_t) layer_idx, T, n_unique);

        if (sharded_moe) {
            rc = q4_comm_allreduce_f32(
                ctx, comm_addr, comm_slot_bytes, n_npu, rank, comm_seq,
                vtcm_decode ? 0u : acc_f32_addr,
                vtcm_decode ? vtcm_acc_f32 : NULL,
                T, Q4_N_EMBD);
            if (rc != HTP_STATUS_OK) return rc;
        }
    } else if (exp_mode == Q4_EXP_MODE_CACHE) {
        if (doorbell == NULL) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        // Cache mode: chunk unique experts by Q4_MAX_UNIQUE_EXPS (64)
        bool shared_done = false;

        for (uint32_t u0 = 0u; u0 < n_unique; u0 += Q4_MAX_UNIQUE_EXPS) {
            const uint32_t nu = hex_smin(Q4_MAX_UNIQUE_EXPS, n_unique - u0);

            // Send expert cache request to Host via doorbell (chunk 0 already sent early above)
            uint32_t next_seq;
            if (u0 == 0u && early_db) {
                next_seq = early_seq;
            } else {
                next_seq = ++db_state->req_seq;
                doorbell->req_layer    = (uint16_t) layer_idx;
                doorbell->req_n_unique = (uint16_t) nu;
                for (uint32_t i = 0u; i < nu; ++i) {
                    doorbell->req_exp_ids[i] = unique_exps[u0 + i];
                }
                q4_db_flush_line((void *) doorbell, 256u);
                __atomic_store_n(&doorbell->req_seq, next_seq, __ATOMIC_RELEASE);
                q4_db_flush_line((void *) doorbell, 128u);
            }

            // Run shared expert before spinning on hit_seq so Host lookup and UFS dispatch overlap with compute
            if (!shared_done) {
                q4_stage_begin(prof_env, &moe_snap);
                if (vtcm_decode) {
                    rc = q4_moe_expert_vtcm_hvx(
                        ctx,
                        weights_addrs[lw->ffn_gate_shexp.slab_idx] + lw->ffn_gate_shexp.off,
                        weights_addrs[lw->ffn_up_shexp.slab_idx]   + lw->ffn_up_shexp.off,
                        weights_addrs[lw->ffn_down_shexp.slab_idx] + lw->ffn_down_shexp.off,
                        &sh_plan,
                        vtcm_x_q8, x_tok_stride, sh_tok_idx, sh_tok_idx, sh_gates,
                        T, vtcm_acc_f32, true, NULL, vtcm_scratch, vtcm_scratch_size);
                } else {
                    rc = q4_moe_run_shared_expert(ctx, weights_addrs, lw, x_in_addr, acc_f32_addr,
                                                  tmp_gate_addr, tmp_up_addr, tmp_down_addr, sh_gates, T, use_fp16_hmx);
                }
                if (rc != HTP_STATUS_OK) return rc;
                if (use_prequant_x) {
                    q4_moe_prequant_x_w8a8(ctx, x_in_addr, x_u8_addr, x_da, T);
                }
                q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_SHARED, (int16_t) layer_idx, T, 0u);
                shared_done = true;
            }

            // Spin for Host hit_seq response (all hit + miss slot_idx are published before hit_seq)
            for (;;) {
                q4_db_inval_line((void *) &doorbell->hit_seq, 384u);
                if (__atomic_load_n(&doorbell->hit_seq, __ATOMIC_ACQUIRE) >= next_seq) {
                    break;
                }
                hex_pause();
            }
            if (__atomic_load_n(&doorbell->io_error, __ATOMIC_ACQUIRE) != 0u) {
                FARF(ERROR, "qwen4-hexagon: expert cache io_error on layer %u", layer_idx);
                return HTP_STATUS_INTERNAL_ERR;
            }

            const uint64_t hit_mask = ((uint64_t) doorbell->hit_mask_hi << 32) | (uint64_t) doorbell->hit_mask_lo;
            const uint64_t all_mask = (nu >= 64u) ? ~0ull : ((1ull << nu) - 1ull);
            uint32_t       slots[Q4_MAX_UNIQUE_EXPS];
            memcpy(slots, (const void *) doorbell->slot_idx, (size_t) nu * sizeof(uint32_t));

            // Run cache-hit routed experts immediately
            uint64_t done_mask = 0ull;
            uint64_t todo_hits = hit_mask & all_mask;
            if (todo_hits != 0ull) {
                q4_stage_snap hit_snap;
                q4_stage_begin(prof_env, &hit_snap);
                uint32_t n_hits_run = 0u;
                while (todo_hits != 0ull) {
                    const uint32_t   i        = (uint32_t) __builtin_ctzll(todo_hits);
                    todo_hits &= todo_hits - 1ull;
                    done_mask |= (1ull << i);
                    const uint16_t   e        = unique_exps[u0 + i];
                    const uint32_t   off      = csr_off[e];
                    const uint32_t   M        = csr_off[e + 1u] - off;
                    const uint32_t * exp_toks = csr_toks + off;
                    const float *    exp_w    = csr_wts + off;
                    const uint64_t   e_addr   = q4_exp_slot_addr(exp_slab_addrs, exp_units_per_slab, exp_slot_stride, slots[i]);
                    if (vtcm_decode) {
                        rc = q4_moe_expert_vtcm_hvx(
                            ctx,
                            e_addr + exp_layout->gate_off,
                            e_addr + exp_layout->up_off,
                            e_addr + exp_layout->down_off,
                            exp_plan,
                            vtcm_x_q8, x_tok_stride, exp_toks, exp_toks, exp_w,
                            M, vtcm_acc_f32, false, NULL, vtcm_scratch, vtcm_scratch_size);
                    } else {
                        rc = q4_moe_run_one_expert(ctx, exp_layout, exp_plan, e_addr, x_in_addr, &x_u8_addr, x_da, acc_f32_addr,
                                                   tmp_x_addr, tmp_gate_addr, tmp_up_addr, tmp_down_addr,
                                                   exp_toks, exp_w, M, use_fp16_hmx);
                    }
                    if (rc != HTP_STATUS_OK) return rc;
                    ++n_hits_run;
                }
                q4_stage_end(prof_env, &hit_snap, Q4_STAGE_MOE_EXPERTS, (int16_t) layer_idx, T, n_hits_run);
            }

            // Stream missed experts as each IO thread completes its UFS read
            while (done_mask != all_mask) {
                q4_stage_snap wait_snap;
                q4_stage_begin(prof_env, &wait_snap);
                uint64_t avail = 0ull;
                for (;;) {
                    q4_db_inval_line((void *) &doorbell->hit_seq, 128u);
                    if (__atomic_load_n(&doorbell->io_error, __ATOMIC_ACQUIRE) != 0u) {
                        FARF(ERROR, "qwen4-hexagon: expert cache miss io_error on layer %u", layer_idx);
                        return HTP_STATUS_INTERNAL_ERR;
                    }
                    const uint64_t miss_mask =
                        ((uint64_t) __atomic_load_n(&doorbell->miss_ready_hi, __ATOMIC_ACQUIRE) << 32) |
                        (uint64_t)  __atomic_load_n(&doorbell->miss_ready_lo, __ATOMIC_ACQUIRE);
                    avail = (hit_mask | miss_mask) & ~done_mask & all_mask;
                    if (avail != 0ull) {
                        break;
                    }
                    if (__atomic_load_n(&doorbell->miss_ready_seq, __ATOMIC_ACQUIRE) >= next_seq) {
                        if (__atomic_load_n(&doorbell->io_error, __ATOMIC_ACQUIRE) != 0u) {
                            FARF(ERROR, "qwen4-hexagon: expert cache miss io_error on layer %u", layer_idx);
                            return HTP_STATUS_INTERNAL_ERR;
                        }
                        avail = ~done_mask & all_mask;
                        break;
                    }
                    hex_pause();
                }
                q4_stage_end(prof_env, &wait_snap, Q4_STAGE_MOE_WAIT, (int16_t) layer_idx, T, 0u);
                q4_stage_snap exp_snap;
                q4_stage_begin(prof_env, &exp_snap);
                while (avail != 0ull) {
                    const uint32_t   i        = (uint32_t) __builtin_ctzll(avail);
                    avail &= avail - 1ull;
                    done_mask |= (1ull << i);
                    const uint16_t   e        = unique_exps[u0 + i];
                    const uint32_t   off      = csr_off[e];
                    const uint32_t   M        = csr_off[e + 1u] - off;
                    const uint32_t * exp_toks = csr_toks + off;
                    const float *    exp_w    = csr_wts + off;
                    const uint64_t   e_addr   = q4_exp_slot_addr(exp_slab_addrs, exp_units_per_slab, exp_slot_stride, slots[i]);
                    if (vtcm_decode) {
                        rc = q4_moe_expert_vtcm_hvx(
                            ctx,
                            e_addr + exp_layout->gate_off,
                            e_addr + exp_layout->up_off,
                            e_addr + exp_layout->down_off,
                            exp_plan,
                            vtcm_x_q8, x_tok_stride, exp_toks, exp_toks, exp_w,
                            M, vtcm_acc_f32, false, NULL, vtcm_scratch, vtcm_scratch_size);
                    } else {
                        rc = q4_moe_run_one_expert(ctx, exp_layout, exp_plan, e_addr, x_in_addr, &x_u8_addr, x_da, acc_f32_addr,
                                                   tmp_x_addr, tmp_gate_addr, tmp_up_addr, tmp_down_addr,
                                                   exp_toks, exp_w, M, use_fp16_hmx);
                    }
                    if (rc != HTP_STATUS_OK) return rc;
                }
                q4_stage_end(prof_env, &exp_snap, Q4_STAGE_MOE_EXPERTS, (int16_t) layer_idx, T, 0u);
            }
        }
    } else {
        if (doorbell == NULL) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        // Export per-layer routing histogram to io_arena for host ring-to-cache harvest
        if (prefill_hist != NULL && layer_idx < Q4_MAX_LAYER) {
            uint32_t * dst_h = prefill_hist + (size_t) layer_idx * Q4_N_EXPERT;
            for (uint32_t e = 0u; e < Q4_N_EXPERT; ++e) {
                dst_h[e] = (uint32_t) exp_cnt[e];
            }
            q4_db_flush_line((void *) dst_h, Q4_N_EXPERT * sizeof(uint32_t));
            asm volatile("syncht" : : : "memory");
        }

        // Prefill Ring mode (Q4_EXP_MODE_RING): 2-layer double-buffer ring with full-layer slab cache bypass
        q4_db_inval_line((void *) &doorbell->ring_ready_seq[0], 384u);
        const bool is_cached_layer = (layer_idx < Q4_MAX_LAYER) &&
                                     ((doorbell->ring_cached_mask & (1ull << layer_idx)) != 0ull);

        // Run shared expert and pre-quantize x_in while ring buffer finishes DMA/pread
        q4_stage_begin(prof_env, &moe_snap);
        if (vtcm_decode) {
            rc = q4_moe_expert_vtcm_hvx(
                ctx,
                weights_addrs[lw->ffn_gate_shexp.slab_idx] + lw->ffn_gate_shexp.off,
                weights_addrs[lw->ffn_up_shexp.slab_idx]   + lw->ffn_up_shexp.off,
                weights_addrs[lw->ffn_down_shexp.slab_idx] + lw->ffn_down_shexp.off,
                &sh_plan,
                vtcm_x_q8, x_tok_stride, sh_tok_idx, sh_tok_idx, sh_gates,
                T, vtcm_acc_f32, true, NULL, vtcm_scratch, vtcm_scratch_size);
        } else {
            rc = q4_moe_run_shared_expert(ctx, weights_addrs, lw, x_in_addr, acc_f32_addr,
                                          tmp_gate_addr, tmp_up_addr, tmp_down_addr, sh_gates, T, use_fp16_hmx);
        }
        if (rc != HTP_STATUS_OK) return rc;
        if (use_prequant_x) {
            q4_moe_prequant_x_w8a8(ctx, x_in_addr, x_u8_addr, x_da, T);
        }
        q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_SHARED, (int16_t) layer_idx, T, 0u);

        uint32_t buf_idx       = 0u;
        uint32_t next_ring_seq = 0u;
        uint32_t slab_ubase    = 0xFFFFFFFFu;
        uint32_t slab_ustep    = 0u;

        if (is_cached_layer) {
            slab_ubase = doorbell->ring_cached_unit_base[layer_idx];
            slab_ustep = (uint32_t) doorbell->ring_cached_unit_step[layer_idx];
        } else {
            buf_idx       = (db_state->ring_uncached_idx++) & 1u;
            next_ring_seq = ++db_state->ring_seq[buf_idx];

            // Wait for Host ring_ready_seq[buf_idx]
            q4_stage_begin(prof_env, &moe_snap);
            for (;;) {
                q4_db_inval_line((void *) &doorbell->ring_ready_seq[0], 128u);
                if (__atomic_load_n(&doorbell->ring_ready_seq[buf_idx], __ATOMIC_ACQUIRE) >= next_ring_seq) {
                    break;
                }
                hex_pause();
            }
            q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_WAIT, (int16_t) layer_idx, T, buf_idx);

            q4_db_inval_line((void *) &doorbell->hit_seq, 128u);
            if (__atomic_load_n(&doorbell->io_error, __ATOMIC_ACQUIRE) != 0u) {
                FARF(ERROR, "qwen4-hexagon: expert ring io_error on layer %u", layer_idx);
                return HTP_STATUS_INTERNAL_ERR;
            }

            slab_ubase = doorbell->ring_unit_base[buf_idx];
            slab_ustep = doorbell->ring_unit_step[buf_idx];
        }

        q4_stage_begin(prof_env, &moe_snap);
        const uint64_t ring_base = exp_ring_addrs[buf_idx];
        for (uint32_t u = 0u; u < n_unique; ++u) {
            const uint16_t   e        = unique_exps[u];
            const uint32_t   off      = csr_off[e];
            const uint32_t   M        = csr_off[e + 1u] - off;
            if (M > T) {
                FARF(ERROR, "qwen4-hexagon: moe ring bad M=%u > T=%u il=%u e=%u", M, T, layer_idx, (unsigned) e);
                return HTP_STATUS_INTERNAL_ERR;
            }
            const uint32_t * exp_toks = csr_toks + off;
            const float *    exp_w    = csr_wts + off;
            const uint64_t   e_addr   = (slab_ubase == 0xFFFFFFFFu)
                ? (ring_base + (uint64_t) e * exp_layout->expert_stride)
                : q4_exp_slot_addr(exp_slab_addrs, exp_units_per_slab, exp_slot_stride,
                                   slab_ubase + (uint32_t) e * slab_ustep);
            if (vtcm_decode) {
                rc = q4_moe_expert_vtcm_hvx(
                    ctx,
                    e_addr + exp_layout->gate_off,
                    e_addr + exp_layout->up_off,
                    e_addr + exp_layout->down_off,
                    exp_plan,
                    vtcm_x_q8, x_tok_stride, exp_toks, exp_toks, exp_w,
                    M, vtcm_acc_f32, false, NULL, vtcm_scratch, vtcm_scratch_size);
            } else {
                rc = q4_moe_run_one_expert(ctx, exp_layout, exp_plan, e_addr, x_in_addr, &x_u8_addr, x_da, acc_f32_addr,
                                           tmp_x_addr, tmp_gate_addr, tmp_up_addr, tmp_down_addr,
                                           exp_toks, exp_w, M, use_fp16_hmx);
            }
            if (rc != HTP_STATUS_OK) return rc;
        }
        q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_EXPERTS, (int16_t) layer_idx, T, n_unique);

        if (!is_cached_layer) {
            __atomic_store_n(&doorbell->ring_done_seq[buf_idx], next_ring_seq, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&doorbell->ring_layer_done, layer_idx + 1u, __ATOMIC_RELEASE);
        q4_db_flush_line((void *) &doorbell->ring_done_seq[0], 128u);
    }

    // 4. Convert acc_f32[T, 2048] -> x_in_addr FP16 and hc_combine into res_hc
    q4_stage_begin(prof_env, &moe_snap);
    if (vtcm_decode) {
        const size_t f16_row = Q4_N_EMBD * sizeof(__fp16);
        __fp16 *     out_buf = (__fp16 *) vtcm_scratch;
        for (uint32_t t = 0u; t < T; ++t) {
            const HVX_Vector * va = (const HVX_Vector *) (vtcm_acc_f32 + (size_t) t * Q4_N_EMBD);
            HVX_Vector *       vo = (HVX_Vector *) (out_buf + (size_t) t * Q4_N_EMBD);
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                vo[v] = hvx_vec_f32_to_f16(
                    q4_clamp_f16_vec(va[2u * v + 0u]),
                    q4_clamp_f16_vec(va[2u * v + 1u]));
            }
        }
        dma_sync_write(dq, x_in_addr, out_buf, (size_t) T * f16_row);
    } else {
        q4_moe_f32_to_f16_ctx fst = {
            .acc_f32_addr = acc_f32_addr,
            .x_in_addr    = x_in_addr,
            .vtcm_work    = ctx->vtcm_base,
            .T            = T,
        };
        q4_spmd_dispatch(ctx->spmd, q4_moe_f32_to_f16_worker, &fst, hex_smin(Q4_N_WORKERS, T));
    }

    rc = q4_hc_combine(ctx, x_in_addr, inj_addr, res_hc_addr, T);
    q4_stage_end(prof_env, &moe_snap, Q4_STAGE_MOE_COMBINE, (int16_t) layer_idx, T, 0u);
    return rc;
}

#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#include "qwen4-npu.h"
#include "htp-base.h"
#include "hvx-ops.h"

#include <string.h>

// ---------------------------------------------------------------------------
// q4_hc_init: broadcast tok_embd[T, 2048] -> res_hc[T, 4, 2048]
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t  tok_embd_addr;
    uint64_t  res_hc_addr;
    uint8_t * vtcm_base;
    uint32_t  T;
} q4_hc_init_ctx;

static void q4_hc_init_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_init_ctx * st = (const q4_hc_init_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const size_t emb_bytes = Q4_N_EMBD * sizeof(__fp16);
    const size_t hc_bytes  = Q4_HC_DIM * sizeof(__fp16);
    uint8_t *    buf       = st->vtcm_base + (size_t) ith * hc_bytes;

    for (uint32_t t = ith; t < st->T; t += nth) {
        dma_sync_read(dq, buf, st->tok_embd_addr + (uint64_t) t * emb_bytes, emb_bytes);
        const HVX_Vector * src = (const HVX_Vector *) buf;
        for (uint32_t s = 1u; s < Q4_HC_MULT; ++s) {
            HVX_Vector * dst = (HVX_Vector *) (buf + (size_t) s * emb_bytes);
            for (uint32_t v = 0u; v < emb_bytes / 128u; ++v) {
                dst[v] = src[v];
            }
        }
        dma_sync_write(dq, st->res_hc_addr + (uint64_t) t * hc_bytes, buf, hc_bytes);
    }
}

int q4_hc_init(
        struct htp_context * ctx,
        uint64_t             tok_embd_addr,
        uint64_t             res_hc_addr,
        uint32_t             T) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }
    q4_hc_init_ctx st = {
        .tok_embd_addr = tok_embd_addr,
        .res_hc_addr   = res_hc_addr,
        .vtcm_base     = ctx->vtcm_base,
        .T             = T,
    };
    q4_spmd_dispatch(ctx->spmd, q4_hc_init_worker, &st, hex_smin(Q4_N_WORKERS, T));
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Grouped RMSNorm (4 x 2048) on res_hc -> scratch_xn
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t      res_hc_addr;
    uint64_t      xn_addr;
    const float * vtcm_norm_w;
    uint8_t *     vtcm_work;
    uint32_t      T;
} q4_hc_norm_ctx;

#define Q4_HC_NORM_BATCH 8u

static void q4_hc_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_norm_ctx * st = (const q4_hc_norm_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const size_t   stream_bytes = Q4_N_EMBD * sizeof(__fp16);
    const uint32_t total_tasks  = st->T * Q4_HC_MULT;
    const uint32_t tasks_per_w  = (total_tasks + nth - 1u) / nth;
    const uint32_t task_start   = ith * tasks_per_w;
    const uint32_t task_end     = hex_smin(task_start + tasks_per_w, total_tasks);
    if (task_start >= task_end) {
        return;
    }

    // 2-slot ping-pong: in[2] + out[2] = 4 * 32 KB = 128 KB/worker (1 MB for 8 workers)
    const size_t slot_bytes = (size_t) Q4_HC_NORM_BATCH * stream_bytes;
    uint8_t *    base       = st->vtcm_work + (size_t) ith * (4u * slot_bytes);
    __fp16 *     in_buf[2]  = { (__fp16 *) (base + 0u * slot_bytes), (__fp16 *) (base + 1u * slot_bytes) };
    __fp16 *     out_buf[2] = { (__fp16 *) (base + 2u * slot_bytes), (__fp16 *) (base + 3u * slot_bytes) };

    const HVX_Vector v_inv_n = hvx_vec_splat_f32(1.0f / (float) Q4_N_EMBD);
    const HVX_Vector v_eps   = hvx_vec_splat_f32(Q4_RMS_EPS);

    uint32_t pref = task_start;
    for (uint32_t i = 0u; i < 2u && pref < task_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_HC_NORM_BATCH, task_end - pref);
        const size_t   nb  = (size_t) cnt * stream_bytes;
        // dummy write keeps FIFO pop order (prev write, curr read) uniform
        dma_queue_push(dq, dma_make_data(st->xn_addr, out_buf[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(in_buf[i], st->res_hc_addr + (uint64_t) pref * stream_bytes), nb, nb, nb, 1u);
        pref += cnt;
    }

    uint32_t cur  = task_start;
    uint32_t slot = 0u;
    while (cur < task_end) {
        const uint32_t cnt = hex_smin(Q4_HC_NORM_BATCH, task_end - cur);
        const size_t   nb  = (size_t) cnt * stream_bytes;

        dma_queue_pop(dq);
        dma_queue_pop(dq);

        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t     s    = (cur + k) & (Q4_HC_MULT - 1u);
            const HVX_Vector * vx   = (const HVX_Vector *) (in_buf[slot]  + (size_t) k * Q4_N_EMBD);
            HVX_Vector *       vdst = (HVX_Vector *)       (out_buf[slot] + (size_t) k * Q4_N_EMBD);

#if __HVX_ARCH__ >= 79
            HVX_VectorPair wp = Q6_Wsf_vmpy_VhfVhf(vx[0], vx[0]);
            for (uint32_t v = 1u; v < Q4_N_EMBD / 64u; ++v) {
                wp = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vx[v], vx[v]);
            }
            const HVX_Vector v_sum2 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wp), Q6_V_hi_W(wp));
#else
            HVX_Vector v_sum2 = Q6_V_vzero();
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx[v]);
                const HVX_Vector f0 = Q6_V_lo_W(fp);
                const HVX_Vector f1 = Q6_V_hi_W(fp);
                v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f0, f0));
                v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f1, f1));
            }
#endif
            const HVX_Vector v_mean = hvx_vec_add_f32_f32(
                hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(v_sum2), v_inv_n), v_eps);
            const HVX_Vector v_inv = hvx_vec_rsqrt_f32(v_mean);

#if __HVX_ARCH__ >= 81
            const HVX_Vector   v_inv_hf = hvx_vec_f32_to_f16(v_inv, v_inv);
            const HVX_Vector   v_max_hf = Q6_Vh_vsplat_R(0x7BFF);
            const HVX_Vector   v_min_hf = Q6_Vh_vsplat_R(0xFBFF);
            const HVX_Vector * vwh      = (const HVX_Vector *) ((const __fp16 *) st->vtcm_norm_w + (size_t) s * Q4_N_EMBD);
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_Vector y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(vx[v], v_inv_hf), vwh[v]));
                vdst[v] = Q6_Vhf_vmin_VhfVhf(v_max_hf, Q6_Vhf_vmax_VhfVhf(v_min_hf, y));
            }
#else
            const HVX_Vector * vw = (const HVX_Vector *) (st->vtcm_norm_w + (size_t) s * Q4_N_EMBD);
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx[v]);
                const HVX_Vector y0 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(fp), v_inv), vw[2u * v + 0u]));
                const HVX_Vector y1 = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(fp), v_inv), vw[2u * v + 1u]));
                vdst[v] = hvx_vec_f32_to_f16(y0, y1);
            }
#endif
        }

        dma_queue_push(dq, dma_make_data(st->xn_addr + (uint64_t) cur * stream_bytes, out_buf[slot]), nb, nb, nb, 1u);
        if (pref < task_end) {
            const uint32_t ncnt = hex_smin(Q4_HC_NORM_BATCH, task_end - pref);
            const size_t   nnb  = (size_t) ncnt * stream_bytes;
            dma_queue_push(dq, dma_make_data(in_buf[slot], st->res_hc_addr + (uint64_t) pref * stream_bytes), nnb, nnb, nnb, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

// ---------------------------------------------------------------------------
// Scale * 0.25 + SiLU(lo[0..255]) + split inject[0..3]
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t  lo_inj_f32_addr;
    __fp16 *  vtcm_lo_f16;
    uint64_t  inj_f32_addr;
    uint8_t * vtcm_work;
    uint32_t  T;
    uint32_t  in_dim;
    bool      has_inject;
} q4_hc_silu_ctx;

#define Q4_HC_SILU_BATCH 32u

static void q4_hc_silu_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_silu_ctx * st = (const q4_hc_silu_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    const size_t in_bytes   = (size_t) st->in_dim * sizeof(float);
    const size_t inj_bytes  = Q4_HC_MULT * sizeof(float);
    const size_t in_slot_b  = hex_align_up((size_t) Q4_HC_SILU_BATCH * in_bytes, 128u);
    const size_t inj_slot_b = hex_align_up((size_t) Q4_HC_SILU_BATCH * inj_bytes, 128u);
    const size_t w_stride   = 2u * (in_slot_b + inj_slot_b);

    uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
    float *   in_buf[2]  = { (float *) base, (float *) (base + in_slot_b) };
    float *   inj_buf[2] = { (float *) (base + 2u * in_slot_b), (float *) (base + 2u * in_slot_b + inj_slot_b) };

    const HVX_Vector v_qtr = hvx_vec_splat_f32(0.25f);
#if __HVX_ARCH__ < 81
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
#endif

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_HC_SILU_BATCH, t_end - pref);
        const size_t   nb  = (size_t) cnt * in_bytes;
        if (st->has_inject) {
            dma_queue_push(dq, dma_make_data(st->inj_f32_addr, inj_buf[i]), 0u, 0u, 0u, 0u);
        }
        dma_queue_push(dq, dma_make_data(in_buf[i], st->lo_inj_f32_addr + (uint64_t) pref * in_bytes), nb, nb, nb, 1u);
        pref += cnt;
    }

    uint32_t cur  = t_start;
    uint32_t slot = 0u;
    while (cur < t_end) {
        const uint32_t cnt = hex_smin(Q4_HC_SILU_BATCH, t_end - cur);

        if (st->has_inject) {
            dma_queue_pop(dq);
        }
        dma_queue_pop(dq);

        for (uint32_t k = 0u; k < cnt; ++k) {
            const float * row_in = in_buf[slot] + (size_t) k * st->in_dim;
            HVX_Vector *  vout   = (HVX_Vector *) (st->vtcm_lo_f16 + (size_t) (cur + k) * Q4_HC_LR);
            #pragma clang loop unroll(disable)
            for (uint32_t v = 0u; v < Q4_HC_LR / 64u; ++v) {
                const HVX_Vector x0 = hvx_vec_mul_f32_f32(hvx_vmemu(row_in + (size_t) (2u * v + 0u) * 32u), v_qtr);
                const HVX_Vector x1 = hvx_vec_mul_f32_f32(hvx_vmemu(row_in + (size_t) (2u * v + 1u) * 32u), v_qtr);
#if __HVX_ARCH__ >= 81
                vout[v] = hvx_vec_fast_silu_f16(hvx_vec_f32_to_f16(q4_clamp_f16_vec(x0), q4_clamp_f16_vec(x1)));
#else
                const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(x0, x1, v_one, v_max_exp, v_min_exp);
                const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(x0, Q6_V_lo_W(sig01)));
                const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(x1, Q6_V_hi_W(sig01)));
                vout[v] = hvx_vec_f32_to_f16(y0, y1);
#endif
            }
            if (st->has_inject) {
                float * dst_inj = inj_buf[slot] + (size_t) k * Q4_HC_MULT;
                hvx_vec_store_u(dst_inj, Q4_HC_MULT * sizeof(float),
                                hvx_vec_mul_f32_f32(hvx_vmemu(row_in + Q4_HC_LR), v_qtr));
            }
        }

        if (st->has_inject) {
            const size_t ib = (size_t) cnt * inj_bytes;
            dma_queue_push(dq, dma_make_data(st->inj_f32_addr + (uint64_t) cur * inj_bytes, inj_buf[slot]), ib, ib, ib, 1u);
        }
        if (pref < t_end) {
            const uint32_t ncnt = hex_smin(Q4_HC_SILU_BATCH, t_end - pref);
            const size_t   nnb  = (size_t) ncnt * in_bytes;
            dma_queue_push(dq, dma_make_data(in_buf[slot], st->lo_inj_f32_addr + (uint64_t) pref * in_bytes), nnb, nnb, nnb, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

// ---------------------------------------------------------------------------
// Mix 4 streams: x_out[t, d] = 0.25 * sum_s (xn[t, s, d] * sigmoid(g[t, s, d]))
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t  xn_addr;
    uint64_t  g_addr;
    uint64_t  x_out_addr;
    uint8_t * vtcm_work;
    uint32_t  T;
} q4_hc_mix4_ctx;

static __attribute__((noinline)) void q4_hc_mix4_compute_vecs(
        const __fp16 * xn_s0,
        const __fp16 * xn_s1,
        const __fp16 * xn_s2,
        const __fp16 * xn_s3,
        const __fp16 * g_s0,
        const __fp16 * g_s1,
        const __fp16 * g_s2,
        const __fp16 * g_s3,
        __fp16 *       out,
        uint32_t       n_vecs,
        HVX_Vector     v_qtr) {
    const HVX_Vector * vx0  = (const HVX_Vector *) xn_s0;
    const HVX_Vector * vx1  = (const HVX_Vector *) xn_s1;
    const HVX_Vector * vx2  = (const HVX_Vector *) xn_s2;
    const HVX_Vector * vx3  = (const HVX_Vector *) xn_s3;
    const HVX_Vector * vg0  = (const HVX_Vector *) g_s0;
    const HVX_Vector * vg1  = (const HVX_Vector *) g_s1;
    const HVX_Vector * vg2  = (const HVX_Vector *) g_s2;
    const HVX_Vector * vg3  = (const HVX_Vector *) g_s3;
    HVX_Vector *       vout = (HVX_Vector *) out;

    #pragma clang loop unroll(disable)
    for (uint32_t v = 0u; v < n_vecs; ++v) {
#if __HVX_ARCH__ >= 79
        // Accumulate in shuffled even/odd FP32 lanes, then pack directly without vshuff/vdeal
        const HVX_VectorPair sg01 = hvx_vec_fast_sigmoid_f16_pair(vg0[v], vg1[v]);
        HVX_VectorPair       acc  = Q6_Wsf_vmpy_VhfVhf(vx0[v], Q6_V_lo_W(sg01));
        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, vx1[v], Q6_V_hi_W(sg01));

        const HVX_VectorPair sg23 = hvx_vec_fast_sigmoid_f16_pair(vg2[v], vg3[v]);
        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, vx2[v], Q6_V_lo_W(sg23));
        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, vx3[v], Q6_V_hi_W(sg23));

        vout[v] = hvx_vec_f32_to_f16_shuff(
            q4_clamp_f16_vec(hvx_vec_mul_f32_f32(Q6_V_lo_W(acc), v_qtr)),
            q4_clamp_f16_vec(hvx_vec_mul_f32_f32(Q6_V_hi_W(acc), v_qtr)));
#else
        const HVX_VectorPair sg01 = hvx_vec_fast_sigmoid_f16_pair(vg0[v], vg1[v]);
        const HVX_VectorPair xp0  = hvx_vec_f16_to_f32_shuff(vx0[v]);
        const HVX_VectorPair gp0  = hvx_vec_f16_to_f32_shuff(Q6_V_lo_W(sg01));
        HVX_Vector           acc0 = hvx_vec_mul_f32_f32(Q6_V_lo_W(xp0), Q6_V_lo_W(gp0));
        HVX_Vector           acc1 = hvx_vec_mul_f32_f32(Q6_V_hi_W(xp0), Q6_V_hi_W(gp0));

        const HVX_VectorPair xp1 = hvx_vec_f16_to_f32_shuff(vx1[v]);
        const HVX_VectorPair gp1 = hvx_vec_f16_to_f32_shuff(Q6_V_hi_W(sg01));
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(Q6_V_lo_W(xp1), Q6_V_lo_W(gp1)));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(Q6_V_hi_W(xp1), Q6_V_hi_W(gp1)));

        const HVX_VectorPair sg23 = hvx_vec_fast_sigmoid_f16_pair(vg2[v], vg3[v]);
        const HVX_VectorPair xp2  = hvx_vec_f16_to_f32_shuff(vx2[v]);
        const HVX_VectorPair gp2  = hvx_vec_f16_to_f32_shuff(Q6_V_lo_W(sg23));
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(Q6_V_lo_W(xp2), Q6_V_lo_W(gp2)));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(Q6_V_hi_W(xp2), Q6_V_hi_W(gp2)));

        const HVX_VectorPair xp3 = hvx_vec_f16_to_f32_shuff(vx3[v]);
        const HVX_VectorPair gp3 = hvx_vec_f16_to_f32_shuff(Q6_V_hi_W(sg23));
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(Q6_V_lo_W(xp3), Q6_V_lo_W(gp3)));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(Q6_V_hi_W(xp3), Q6_V_hi_W(gp3)));

        vout[v] = hvx_vec_f32_to_f16_shuff(
            q4_clamp_f16_vec(hvx_vec_mul_f32_f32(acc0, v_qtr)),
            q4_clamp_f16_vec(hvx_vec_mul_f32_f32(acc1, v_qtr)));
#endif
    }
}

static void q4_hc_mix4_decode_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_mix4_ctx * st = (const q4_hc_mix4_ctx *) data;
    dma_queue *            dq = th->dma_q;

    // 8 chunks of 256 dims per token so T=1 saturates all 8 HVX workers
    const uint32_t n_chunks   = 8u;
    const uint32_t chunk_dims = Q4_N_EMBD / n_chunks;
    const size_t   chunk_b    = (size_t) chunk_dims * sizeof(__fp16);
    const size_t   hc_bytes   = Q4_HC_DIM * sizeof(__fp16);
    const size_t   out_bytes  = Q4_N_EMBD * sizeof(__fp16);
    const size_t   stream_b   = Q4_N_EMBD * sizeof(__fp16);
    const size_t   w_stride   = (2u * Q4_HC_MULT + 1u) * chunk_b;

    uint8_t * base = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  xn   = (__fp16 *) base;
    __fp16 *  g    = xn + Q4_HC_MULT * chunk_dims;
    __fp16 *  out  = g  + Q4_HC_MULT * chunk_dims;

    const HVX_Vector v_qtr       = hvx_vec_splat_f32(0.25f);
    const uint32_t   total_tasks = st->T * n_chunks;

    for (uint32_t task = ith; task < total_tasks; task += nth) {
        const uint32_t t  = task / n_chunks;
        const uint32_t c  = task % n_chunks;
        const uint32_t d0 = c * chunk_dims;
        const uint64_t off = (uint64_t) t * hc_bytes + (uint64_t) d0 * sizeof(__fp16);

        dma_queue_push(dq, dma_make_data(xn, st->xn_addr + off), chunk_b, stream_b, chunk_b, Q4_HC_MULT);
        dma_queue_push(dq, dma_make_data(g,  st->g_addr  + off), chunk_b, stream_b, chunk_b, Q4_HC_MULT);
        dma_queue_flush(dq);

        q4_hc_mix4_compute_vecs(
            xn + 0u * chunk_dims, xn + 1u * chunk_dims, xn + 2u * chunk_dims, xn + 3u * chunk_dims,
            g  + 0u * chunk_dims, g  + 1u * chunk_dims, g  + 2u * chunk_dims, g  + 3u * chunk_dims,
            out, chunk_dims / 64u, v_qtr);

        dma_sync_write(dq, st->x_out_addr + (uint64_t) t * out_bytes + (uint64_t) d0 * sizeof(__fp16), out, chunk_b);
    }
}

#define Q4_HC_MIX4_BATCH 4u

static void q4_hc_mix4_prefill_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_mix4_ctx * st = (const q4_hc_mix4_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    // 2-slot ping-pong: (64 KB xn + 64 KB g + 16 KB out) * 2 = 288 KB/worker (2.3 MB for 8 workers)
    const size_t hc_bytes   = Q4_HC_DIM * sizeof(__fp16);
    const size_t out_bytes  = Q4_N_EMBD * sizeof(__fp16);
    const size_t hc_slot_b  = (size_t) Q4_HC_MIX4_BATCH * hc_bytes;
    const size_t out_slot_b = (size_t) Q4_HC_MIX4_BATCH * out_bytes;
    const size_t w_stride   = 2u * (2u * hc_slot_b + out_slot_b);

    uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  xn_buf[2]  = { (__fp16 *) (base + 0u * hc_slot_b), (__fp16 *) (base + 1u * hc_slot_b) };
    __fp16 *  g_buf[2]   = { (__fp16 *) (base + 2u * hc_slot_b), (__fp16 *) (base + 3u * hc_slot_b) };
    __fp16 *  out_buf[2] = { (__fp16 *) (base + 4u * hc_slot_b), (__fp16 *) (base + 4u * hc_slot_b + out_slot_b) };

    const HVX_Vector v_qtr = hvx_vec_splat_f32(0.25f);

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_HC_MIX4_BATCH, t_end - pref);
        const size_t   hb  = (size_t) cnt * hc_bytes;
        dma_queue_push(dq, dma_make_data(st->x_out_addr, out_buf[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(xn_buf[i], st->xn_addr + (uint64_t) pref * hc_bytes), hb, hb, hb, 1u);
        dma_queue_push(dq, dma_make_data(g_buf[i],  st->g_addr  + (uint64_t) pref * hc_bytes), hb, hb, hb, 1u);
        pref += cnt;
    }

    uint32_t cur  = t_start;
    uint32_t slot = 0u;
    while (cur < t_end) {
        const uint32_t cnt = hex_smin(Q4_HC_MIX4_BATCH, t_end - cur);
        const size_t   ob  = (size_t) cnt * out_bytes;

        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        for (uint32_t k = 0u; k < cnt; ++k) {
            const __fp16 * xt = xn_buf[slot]  + (size_t) k * Q4_HC_DIM;
            const __fp16 * gt = g_buf[slot]   + (size_t) k * Q4_HC_DIM;
            __fp16 *       ot = out_buf[slot] + (size_t) k * Q4_N_EMBD;
            q4_hc_mix4_compute_vecs(
                xt + 0u * Q4_N_EMBD, xt + 1u * Q4_N_EMBD, xt + 2u * Q4_N_EMBD, xt + 3u * Q4_N_EMBD,
                gt + 0u * Q4_N_EMBD, gt + 1u * Q4_N_EMBD, gt + 2u * Q4_N_EMBD, gt + 3u * Q4_N_EMBD,
                ot, Q4_N_EMBD / 64u, v_qtr);
        }

        dma_queue_push(dq, dma_make_data(st->x_out_addr + (uint64_t) cur * out_bytes, out_buf[slot]), ob, ob, ob, 1u);
        if (pref < t_end) {
            const uint32_t ncnt = hex_smin(Q4_HC_MIX4_BATCH, t_end - pref);
            const size_t   nhb  = (size_t) ncnt * hc_bytes;
            dma_queue_push(dq, dma_make_data(xn_buf[slot], st->xn_addr + (uint64_t) pref * hc_bytes), nhb, nhb, nhb, 1u);
            dma_queue_push(dq, dma_make_data(g_buf[slot],  st->g_addr  + (uint64_t) pref * hc_bytes), nhb, nhb, nhb, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

int q4_hc_mix(
        struct htp_context * ctx,
        const uint64_t *     weights_addrs,
        const q4_wt_desc *   w_norm,
        const q4_wt_desc *   w_down_inj,
        const q4_wt_desc *   w_up,
        uint64_t             res_hc_addr,
        uint64_t             x_out_addr,
        uint64_t             inj_out_addr,
        uint64_t             scratch_xn_addr,
        uint64_t             scratch_lo_addr,
        uint64_t             scratch_g_addr,
        uint32_t             T,
        bool                 has_inject,
        bool                 use_fp16_hmx) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }

    // 1. Grouped RMSNorm -> scratch_xn
    float * vtcm_nw = (float *) ctx->vtcm_base;
    const size_t nw_bytes = Q4_HC_DIM * sizeof(float);
    dma_sync_read(ctx->dma[0], vtcm_nw, weights_addrs[w_norm->slab_idx] + w_norm->off, nw_bytes);
#if __HVX_ARCH__ >= 81
    {
        const HVX_Vector * src_w = (const HVX_Vector *) vtcm_nw;
        HVX_Vector *       dst_w = (HVX_Vector *) vtcm_nw;
        for (uint32_t v = 0u; v < Q4_HC_DIM / 64u; ++v) {
            dst_w[v] = hvx_vec_f32_to_f16(src_w[2u * v + 0u], src_w[2u * v + 1u]);
        }
    }
#endif

    q4_hc_norm_ctx nst = {
        .res_hc_addr = res_hc_addr,
        .xn_addr     = scratch_xn_addr,
        .vtcm_norm_w = vtcm_nw,
        .vtcm_work   = ctx->vtcm_base + hex_align_up(nw_bytes, 128u),
        .T           = T,
    };
    q4_spmd_dispatch(ctx->spmd, q4_hc_norm_worker, &nst, hex_smin(Q4_N_WORKERS, T * Q4_HC_MULT));

    // 2. down_inj (8192 -> 260 or 256) F32 -> scratch_lo
    const uint32_t out_dim = has_inject ? Q4_HC_DOWN_INJ_DIM : Q4_HC_LR;
    int rc = q4_linear_f16(
        ctx,
        scratch_xn_addr,
        weights_addrs[w_down_inj->slab_idx] + w_down_inj->off,
        w_down_inj->type,
        w_down_inj->flags,
        scratch_lo_addr,
        T,
        Q4_HC_DIM,
        out_dim,
        true,
        use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    // 3. Scale * 0.25 + SiLU(lo[0..255]) -> scratch_lo (FP16 lo[T, 256]) + split inj[0..3] via VTCM
    const size_t lo_total = (size_t) T * Q4_HC_LR * sizeof(__fp16);
    if (T <= 4u) {
        dma_queue *  dq        = ctx->dma[0];
        const size_t in_bytes  = (size_t) out_dim * sizeof(float);
        const size_t in_total  = (size_t) T * in_bytes;
        const size_t inj_total = (size_t) T * Q4_HC_MULT * sizeof(float);
        float *      in_f      = (float *) ctx->vtcm_base;
        __fp16 *     lo_h      = (__fp16 *) (ctx->vtcm_base + hex_align_up(in_total, 128u));
        float *      inj_f     = (float *) ((uint8_t *) lo_h + hex_align_up(lo_total, 128u));

        dma_sync_read(dq, in_f, scratch_lo_addr, in_total);

        const HVX_Vector v_qtr = hvx_vec_splat_f32(0.25f);
#if __HVX_ARCH__ < 81
        const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
        const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
        const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
#endif
        for (uint32_t t = 0u; t < T; ++t) {
            const float *      row_in = in_f + (size_t) t * out_dim;
            HVX_Vector *       vout   = (HVX_Vector *) (lo_h + (size_t) t * Q4_HC_LR);
            #pragma clang loop unroll(disable)
            for (uint32_t v = 0u; v < Q4_HC_LR / 64u; ++v) {
                const HVX_Vector x0 = hvx_vec_mul_f32_f32(hvx_vmemu(row_in + (size_t) (2u * v + 0u) * 32u), v_qtr);
                const HVX_Vector x1 = hvx_vec_mul_f32_f32(hvx_vmemu(row_in + (size_t) (2u * v + 1u) * 32u), v_qtr);
#if __HVX_ARCH__ >= 81
                vout[v] = hvx_vec_fast_silu_f16(hvx_vec_f32_to_f16(q4_clamp_f16_vec(x0), q4_clamp_f16_vec(x1)));
#else
                const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(x0, x1, v_one, v_max_exp, v_min_exp);
                const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(x0, Q6_V_lo_W(sig01)));
                const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(x1, Q6_V_hi_W(sig01)));
                vout[v] = hvx_vec_f32_to_f16(y0, y1);
#endif
            }
            if (has_inject) {
                hvx_vec_store_u(inj_f + (size_t) t * Q4_HC_MULT, Q4_HC_MULT * sizeof(float),
                                hvx_vec_mul_f32_f32(hvx_vmemu(row_in + Q4_HC_LR), v_qtr));
            }
        }

        dma_queue_push(dq, dma_make_data(scratch_lo_addr, lo_h), lo_total, lo_total, lo_total, 1u);
        if (has_inject) {
            dma_queue_push(dq, dma_make_data(inj_out_addr, inj_f), inj_total, inj_total, inj_total, 1u);
        }
        dma_queue_flush(dq);
    } else {
        __fp16 *  vtcm_lo_f16 = (__fp16 *) ctx->vtcm_base;
        uint8_t * vtcm_work   = ctx->vtcm_base + hex_align_up(lo_total, 128u);
        q4_hc_silu_ctx sst = {
            .lo_inj_f32_addr = scratch_lo_addr,
            .vtcm_lo_f16     = vtcm_lo_f16,
            .inj_f32_addr    = inj_out_addr,
            .vtcm_work       = vtcm_work,
            .T               = T,
            .in_dim          = out_dim,
            .has_inject      = has_inject,
        };
        q4_spmd_dispatch(ctx->spmd, q4_hc_silu_worker, &sst, hex_smin(Q4_N_WORKERS, T));
        dma_sync_write(ctx->dma[0], scratch_lo_addr, vtcm_lo_f16, lo_total);
    }

    // 4. up (256 -> 8192) FP16 -> scratch_g
    rc = q4_linear_desc(ctx, weights_addrs, w_up, scratch_lo_addr, scratch_g_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    // 5. Mix 4 streams -> x_out[T, 2048] FP16
    q4_hc_mix4_ctx mst = {
        .xn_addr    = scratch_xn_addr,
        .g_addr     = scratch_g_addr,
        .x_out_addr = x_out_addr,
        .vtcm_work  = ctx->vtcm_base,
        .T          = T,
    };
    q4_spmd_dispatch(ctx->spmd,
                     T >= Q4_N_WORKERS ? q4_hc_mix4_prefill_worker : q4_hc_mix4_decode_worker,
                     &mst, Q4_N_WORKERS);
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// q4_hc_combine: res_hc[t, s, d] += block_out[t, d] * (2 * sigmoid(inj[t, s]))
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t  block_out_addr;
    uint64_t  inj_addr;
    uint64_t  res_hc_addr;
    uint8_t * vtcm_work;
    uint32_t  T;
} q4_hc_combine_ctx;

static void q4_hc_combine_decode_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_combine_ctx * st = (const q4_hc_combine_ctx *) data;
    dma_queue *               dq = th->dma_q;

    // 2 half-streams of 1024 dims per stream -> 8 tasks/token so T=1 saturates all 8 workers
    const uint32_t half_dims   = Q4_N_EMBD / 2u;
    const size_t   half_bytes  = (size_t) half_dims * sizeof(__fp16);
    const size_t   bo_bytes    = Q4_N_EMBD * sizeof(__fp16);
    const size_t   inj_bytes   = Q4_HC_MULT * sizeof(float);
    const size_t   w_stride    = 2u * half_bytes + 128u;
    const uint32_t total_tasks = st->T * (Q4_HC_MULT * 2u);

    uint8_t * base = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  res  = (__fp16 *) base;
    __fp16 *  bo   = (__fp16 *) (base + half_bytes);
    float *   inj  = (float *) (base + 2u * half_bytes);

    for (uint32_t task = ith; task < total_tasks; task += nth) {
        const uint32_t t      = task >> 3;
        const uint32_t s      = (task >> 1) & (Q4_HC_MULT - 1u);
        const uint32_t half   = task & 1u;
        const uint64_t res_of = ((uint64_t) (t * Q4_HC_MULT + s) * Q4_N_EMBD + (uint64_t) half * half_dims) * sizeof(__fp16);
        const uint64_t bo_of  = (uint64_t) t * bo_bytes + (uint64_t) half * half_bytes;

        dma_queue_push(dq, dma_make_data(res, st->res_hc_addr    + res_of),                  half_bytes, half_bytes, half_bytes, 1u);
        dma_queue_push(dq, dma_make_data(bo,  st->block_out_addr + bo_of),                   half_bytes, half_bytes, half_bytes, 1u);
        dma_queue_push(dq, dma_make_data(inj, st->inj_addr       + (uint64_t) t * inj_bytes), inj_bytes,  inj_bytes,  inj_bytes,  1u);
        dma_queue_flush(dq);

        const HVX_Vector v_inj = hvx_vec_repl4(Q6_V_vror_VR(hvx_vmem(inj), s * (uint32_t) sizeof(float)));
        const HVX_Vector v_sc  = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(2.0f), hvx_vec_sigmoid_f32(v_inj));
        HVX_Vector *       vr = (HVX_Vector *) res;
        const HVX_Vector * vb = (const HVX_Vector *) bo;
        for (uint32_t v = 0u; v < half_dims / 64u; ++v) {
            const HVX_VectorPair rp = hvx_vec_f16_to_f32_shuff(vr[v]);
            const HVX_VectorPair bp = hvx_vec_f16_to_f32_shuff(vb[v]);
            const HVX_Vector y0 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(Q6_V_lo_W(rp), hvx_vec_mul_f32_f32(Q6_V_lo_W(bp), v_sc)));
            const HVX_Vector y1 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(Q6_V_hi_W(rp), hvx_vec_mul_f32_f32(Q6_V_hi_W(bp), v_sc)));
            vr[v] = hvx_vec_f32_to_f16_shuff(y0, y1);
        }

        dma_sync_write(dq, st->res_hc_addr + res_of, res, half_bytes);
    }
}

#define Q4_HC_COMB_BATCH 4u

static void q4_hc_combine_prefill_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hc_combine_ctx * st = (const q4_hc_combine_ctx *) data;
    dma_queue *               dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    // 2-slot ping-pong: (64 KB res_in + 64 KB res_out + 16 KB bo + 128 B inj) * 2 = 288.25 KB/worker (2.31 MB total)
    const size_t hc_bytes   = Q4_HC_DIM * sizeof(__fp16);
    const size_t bo_bytes   = Q4_N_EMBD * sizeof(__fp16);
    const size_t inj_bytes  = Q4_HC_MULT * sizeof(float);
    const size_t hc_slot_b  = (size_t) Q4_HC_COMB_BATCH * hc_bytes;
    const size_t bo_slot_b  = (size_t) Q4_HC_COMB_BATCH * bo_bytes;
    const size_t inj_slot_b = hex_align_up((size_t) Q4_HC_COMB_BATCH * inj_bytes, 128u);
    const size_t w_stride   = 2u * (2u * hc_slot_b + bo_slot_b + inj_slot_b);

    uint8_t * base       = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  res_in[2]  = { (__fp16 *) (base + 0u * hc_slot_b), (__fp16 *) (base + 1u * hc_slot_b) };
    __fp16 *  res_out[2] = { (__fp16 *) (base + 2u * hc_slot_b), (__fp16 *) (base + 3u * hc_slot_b) };
    __fp16 *  bo_buf[2]  = { (__fp16 *) (base + 4u * hc_slot_b), (__fp16 *) (base + 4u * hc_slot_b + bo_slot_b) };
    float *   inj_buf[2] = {
        (float *) (base + 4u * hc_slot_b + 2u * bo_slot_b),
        (float *) (base + 4u * hc_slot_b + 2u * bo_slot_b + inj_slot_b),
    };

    const HVX_Vector v_two = hvx_vec_splat_f32(2.0f);

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_HC_COMB_BATCH, t_end - pref);
        const size_t   hb  = (size_t) cnt * hc_bytes;
        const size_t   bb  = (size_t) cnt * bo_bytes;
        const size_t   ib  = (size_t) cnt * inj_bytes;
        dma_queue_push(dq, dma_make_data(st->res_hc_addr, res_out[i]), 0u, 0u, 0u, 0u);
        dma_queue_push(dq, dma_make_data(res_in[i],  st->res_hc_addr    + (uint64_t) pref * hc_bytes),  hb, hb, hb, 1u);
        dma_queue_push(dq, dma_make_data(bo_buf[i],  st->block_out_addr + (uint64_t) pref * bo_bytes),  bb, bb, bb, 1u);
        dma_queue_push(dq, dma_make_data(inj_buf[i], st->inj_addr       + (uint64_t) pref * inj_bytes), ib, ib, ib, 1u);
        pref += cnt;
    }

    uint32_t cur  = t_start;
    uint32_t slot = 0u;
    while (cur < t_end) {
        const uint32_t cnt = hex_smin(Q4_HC_COMB_BATCH, t_end - cur);
        const size_t   hb  = (size_t) cnt * hc_bytes;

        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        // Compute 2*sigmoid(inj) for all cnt*4 <= 16 entries in one HVX vector
        float sc_arr[32] __attribute__((aligned(128)));
        *(HVX_Vector *) sc_arr = hvx_vec_mul_f32_f32(v_two, hvx_vec_sigmoid_f32(*(const HVX_Vector *) inj_buf[slot]));

        for (uint32_t k = 0u; k < cnt; ++k) {
            const HVX_Vector * vb = (const HVX_Vector *) (bo_buf[slot] + (size_t) k * Q4_N_EMBD);
            for (uint32_t s = 0u; s < Q4_HC_MULT; ++s) {
                const HVX_Vector   v_sc = hvx_vec_splat_f32(sc_arr[k * Q4_HC_MULT + s]);
                const HVX_Vector * vri  = (const HVX_Vector *) (res_in[slot]  + (size_t) (k * Q4_HC_MULT + s) * Q4_N_EMBD);
                HVX_Vector *       vro  = (HVX_Vector *)       (res_out[slot] + (size_t) (k * Q4_HC_MULT + s) * Q4_N_EMBD);
                for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                    const HVX_VectorPair rp = hvx_vec_f16_to_f32_shuff(vri[v]);
                    const HVX_VectorPair bp = hvx_vec_f16_to_f32_shuff(vb[v]);
                    const HVX_Vector y0 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(Q6_V_lo_W(rp), hvx_vec_mul_f32_f32(Q6_V_lo_W(bp), v_sc)));
                    const HVX_Vector y1 = q4_clamp_f16_vec(hvx_vec_add_f32_f32(Q6_V_hi_W(rp), hvx_vec_mul_f32_f32(Q6_V_hi_W(bp), v_sc)));
                    vro[v] = hvx_vec_f32_to_f16_shuff(y0, y1);
                }
            }
        }

        dma_queue_push(dq, dma_make_data(st->res_hc_addr + (uint64_t) cur * hc_bytes, res_out[slot]), hb, hb, hb, 1u);
        if (pref < t_end) {
            const uint32_t ncnt = hex_smin(Q4_HC_COMB_BATCH, t_end - pref);
            const size_t   nhb  = (size_t) ncnt * hc_bytes;
            const size_t   nbb  = (size_t) ncnt * bo_bytes;
            const size_t   nib  = (size_t) ncnt * inj_bytes;
            dma_queue_push(dq, dma_make_data(res_in[slot],  st->res_hc_addr    + (uint64_t) pref * hc_bytes),  nhb, nhb, nhb, 1u);
            dma_queue_push(dq, dma_make_data(bo_buf[slot],  st->block_out_addr + (uint64_t) pref * bo_bytes),  nbb, nbb, nbb, 1u);
            dma_queue_push(dq, dma_make_data(inj_buf[slot], st->inj_addr       + (uint64_t) pref * inj_bytes), nib, nib, nib, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }

    dma_queue_flush(dq);
}

int q4_hc_combine(
        struct htp_context * ctx,
        uint64_t             block_out_addr,
        uint64_t             inj_addr,
        uint64_t             res_hc_addr,
        uint32_t             T) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }
    q4_hc_combine_ctx st = {
        .block_out_addr = block_out_addr,
        .inj_addr       = inj_addr,
        .res_hc_addr    = res_hc_addr,
        .vtcm_work      = ctx->vtcm_base,
        .T              = T,
    };
    q4_spmd_dispatch(ctx->spmd,
                     T >= Q4_N_WORKERS ? q4_hc_combine_prefill_worker : q4_hc_combine_decode_worker,
                     &st, Q4_N_WORKERS);
    return HTP_STATUS_OK;
}

int q4_hc_head(
        struct htp_context * ctx,
        const uint64_t *     weights_addrs,
        const q4_wt_desc *   w_norm,
        const q4_wt_desc *   w_down,
        const q4_wt_desc *   w_up,
        uint64_t             res_hc_addr,
        uint64_t             x_out_addr,
        uint64_t             scratch_xn_addr,
        uint64_t             scratch_lo_addr,
        uint64_t             scratch_g_addr,
        uint32_t             T,
        bool                 use_fp16_hmx) {
    return q4_hc_mix(
        ctx, weights_addrs, w_norm, w_down, w_up,
        res_hc_addr, x_out_addr, 0u,
        scratch_xn_addr, scratch_lo_addr, scratch_g_addr,
        T, false, use_fp16_hmx);
}

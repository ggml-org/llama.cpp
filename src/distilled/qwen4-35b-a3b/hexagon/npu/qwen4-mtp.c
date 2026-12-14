#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"

#include "qwen4-npu.h"
#include "htp-base.h"
#include "hvx-ops.h"

#include <HAP_farf.h>
#include <string.h>

static inline float q4_philox_u01(uint64_t seed, uint32_t step) {
    uint32_t x = (uint32_t) seed ^ (step * 0x9E3779B9u);
    uint32_t y = (uint32_t) (seed >> 32) ^ 0x85EBCA6Bu;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint64_t p = (uint64_t) x * 0xD2511F53ull;
        x = (uint32_t) (p >> 32) ^ y ^ r;
        y = (uint32_t) p;
    }
    return (float) (x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Parallel EH-prep: RMSNorm(tok_embd[t]) || RMSNorm(h_in[t][s]) -> dst_eh[T, 4, 4096] FP16
// ---------------------------------------------------------------------------

typedef struct {
    const float * vtcm_ew;
    const float * vtcm_hw;
    uint8_t *     vtcm_work;
    uint64_t      tok_embd_addr;
    uint64_t      h_in_addr;
    uint64_t      dst_eh_addr;
    uint32_t      T;
} q4_mtp_eh_ctx;

static void q4_mtp_prep_eh_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_mtp_eh_ctx * st = (const q4_mtp_eh_ctx *) data;
    dma_queue *           dq = th->dma_q;

    const size_t emb_f16_b = Q4_N_EMBD * sizeof(__fp16);
    const size_t hc_f16_b  = Q4_HC_DIM * sizeof(__fp16);
    const size_t eh_f16_b  = (size_t) Q4_HC_MULT * 2u * Q4_N_EMBD * sizeof(__fp16);
    const size_t w_stride  = emb_f16_b + hc_f16_b + eh_f16_b;

    uint8_t * base = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  e_h  = (__fp16 *) base;
    __fp16 *  h_h  = (__fp16 *) (base + emb_f16_b);
    __fp16 *  eh_h = (__fp16 *) (base + emb_f16_b + hc_f16_b);

    const HVX_Vector   v_inv_e = hvx_vec_splat_f32(1.0f / (float) Q4_N_EMBD);
    const HVX_Vector   v_eps   = hvx_vec_splat_f32(Q4_RMS_EPS);
    const HVX_Vector * vew     = (const HVX_Vector *) st->vtcm_ew;

    for (uint32_t t = ith; t < st->T; t += nth) {
        dma_queue_push(dq, dma_make_data(e_h, st->tok_embd_addr + (uint64_t) t * emb_f16_b), emb_f16_b, emb_f16_b, emb_f16_b, 1u);
        dma_queue_push(dq, dma_make_data(h_h, st->h_in_addr     + (uint64_t) t * hc_f16_b),  hc_f16_b,  hc_f16_b,  hc_f16_b,  1u);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        const HVX_Vector * ve = (const HVX_Vector *) e_h;
        HVX_Vector ve2 = Q6_V_vzero();
        for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
            const HVX_VectorPair ep = hvx_vec_f16_to_f32(ve[v]);
            ve2 = hvx_vec_add_f32_f32(ve2, hvx_vec_mul_f32_f32(Q6_V_lo_W(ep), Q6_V_lo_W(ep)));
            ve2 = hvx_vec_add_f32_f32(ve2, hvx_vec_mul_f32_f32(Q6_V_hi_W(ep), Q6_V_hi_W(ep)));
        }
        const HVX_Vector v_ie = hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(ve2), v_inv_e), v_eps));

        for (uint32_t s = 0u; s < Q4_HC_MULT; ++s) {
            const HVX_Vector * vh  = (const HVX_Vector *) (h_h + (size_t) s * Q4_N_EMBD);
            const HVX_Vector * vhw = (const HVX_Vector *) (st->vtcm_hw + (size_t) s * Q4_N_EMBD);
            HVX_Vector vh2 = Q6_V_vzero();
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_VectorPair hp = hvx_vec_f16_to_f32(vh[v]);
                vh2 = hvx_vec_add_f32_f32(vh2, hvx_vec_mul_f32_f32(Q6_V_lo_W(hp), Q6_V_lo_W(hp)));
                vh2 = hvx_vec_add_f32_f32(vh2, hvx_vec_mul_f32_f32(Q6_V_hi_W(hp), Q6_V_hi_W(hp)));
            }
            const HVX_Vector v_ih = hvx_vec_rsqrt_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vh2), v_inv_e), v_eps));

            HVX_Vector * vdst_e = (HVX_Vector *) (eh_h + (size_t) s * (2u * Q4_N_EMBD));
            HVX_Vector * vdst_h = vdst_e + Q4_N_EMBD / 64u;
            for (uint32_t v = 0u; v < Q4_N_EMBD / 64u; ++v) {
                const HVX_VectorPair ep = hvx_vec_f16_to_f32(ve[v]);
                const HVX_VectorPair hp = hvx_vec_f16_to_f32(vh[v]);
                vdst_e[v] = hvx_vec_f32_to_f16(
                    q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(ep), v_ie), vew[2u * v + 0u])),
                    q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(ep), v_ie), vew[2u * v + 1u])));
                vdst_h[v] = hvx_vec_f32_to_f16(
                    q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(hp), v_ih), vhw[2u * v + 0u])),
                    q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(hp), v_ih), vhw[2u * v + 1u])));
            }
        }

        dma_sync_write(dq, st->dst_eh_addr + (uint64_t) t * eh_f16_b, eh_h, eh_f16_b);
    }
}

static void q4_mtp_prep_eh_batch(
        struct htp_context *   ctx,
        const uint64_t *       weights_addrs,
        const q4_mtp_weights * mtp,
        uint64_t               tok_embd_addr,
        uint64_t               h_in_addr,
        uint64_t               dst_eh_addr,
        uint32_t               T) {
    dma_queue *  dq        = ctx->dma[0];
    const size_t emb_f32_b = Q4_N_EMBD * sizeof(float);
    const size_t hc_f32_b  = Q4_HC_DIM * sizeof(float);

    float * ew = (float *) ctx->vtcm_base;
    float * hw = (float *) (ctx->vtcm_base + emb_f32_b);
    dma_sync_read(dq, ew, weights_addrs[mtp->enorm.slab_idx] + mtp->enorm.off, emb_f32_b);
    dma_sync_read(dq, hw, weights_addrs[mtp->hnorm.slab_idx] + mtp->hnorm.off, hc_f32_b);

    q4_mtp_eh_ctx st = {
        .vtcm_ew       = ew,
        .vtcm_hw       = hw,
        .vtcm_work     = ctx->vtcm_base + emb_f32_b + hc_f32_b,
        .tok_embd_addr = tok_embd_addr,
        .h_in_addr     = h_in_addr,
        .dst_eh_addr   = dst_eh_addr,
        .T             = T,
    };
    q4_spmd_dispatch(ctx->spmd, q4_mtp_prep_eh_worker, &st, hex_smin(Q4_N_WORKERS, T));
}

// ---------------------------------------------------------------------------
// blk.40 KV-only catch-up (chunks to fit eh in buf_a_addr and eh_proj in buf_hc_tmp_addr)
// ---------------------------------------------------------------------------

static int q4_mtp_catchup_kv(
        struct htp_context *    ctx,
        const uint64_t *        weights_addrs,
        const q4_mtp_weights *  mtp,
        const q4_state_layout * sl,
        const q4_attn_ops *     attn_ops,
        uint64_t                state_addr,
        uint64_t                tok_embd_addr,
        uint64_t                h_in_addr,
        uint64_t                x_in_addr,
        uint64_t                buf_a_addr,
        uint64_t                buf_b_addr,
        uint64_t                buf_c_addr,
        uint64_t                buf_hc_tmp_addr,
        const int32_t *         pos_arr,
        uint32_t                T,
        uint32_t                seq_id,
        uint32_t                kv_slot_base,
        bool                    use_fp16_hmx) {
    const uint32_t mtp_attn_idx = sl->n_attn_layers - 1u;
    const size_t   emb_row_b    = Q4_N_EMBD * sizeof(__fp16);
    const size_t   hc_row_b     = Q4_HC_DIM * sizeof(__fp16);
    const size_t   eh_row_b     = (size_t) Q4_HC_MULT * 2u * Q4_N_EMBD * sizeof(__fp16);
    // eh [nt, 4, 4096] FP16 lives in buf_a; derive chunk_max from actual buf_a capacity (buf_b_off - buf_a_off)
    uint32_t       chunk_max    = (buf_b_addr > buf_a_addr)
        ? (uint32_t) ((buf_b_addr - buf_a_addr) / eh_row_b)
        : 0u;
    if (chunk_max == 0u) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    if (chunk_max > 256u) {
        chunk_max = 256u;
    }

    for (uint32_t t0 = 0u; t0 < T; t0 += chunk_max) {
        const uint32_t nt = hex_smin(chunk_max, T - t0);

        q4_mtp_prep_eh_batch(ctx, weights_addrs, mtp,
                             tok_embd_addr + (uint64_t) t0 * emb_row_b,
                             h_in_addr     + (uint64_t) t0 * hc_row_b,
                             buf_a_addr, nt);

        int rc = q4_linear_desc(ctx, weights_addrs, &mtp->eh_proj, buf_a_addr, buf_hc_tmp_addr,
                                nt * Q4_HC_MULT, false, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_hc_mix(ctx, weights_addrs,
                       &mtp->blk.hc_attn_norm, &mtp->blk.hc_attn_down_inj, &mtp->blk.hc_attn_up,
                       buf_hc_tmp_addr, x_in_addr, 0u,
                       buf_a_addr, buf_b_addr, buf_c_addr,
                       nt, false, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_attn_kv_only(ctx, weights_addrs, &mtp->blk, sl, attn_ops,
                             state_addr, x_in_addr, buf_b_addr, buf_c_addr,
                             pos_arr + t0, mtp_attn_idx, nt, seq_id, kv_slot_base + t0, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }
    }
    return HTP_STATUS_OK;
}

int q4_mtp_prefill_catchup(q4_step_env * env, int32_t prev_h_slot) {
    struct htp_context *    ctx = env->ctx;
    const q4_weight_dir *   dir = env->dir;
    const q4_step_req *     req = env->req;
    const q4_state_layout * sl  = env->state_layout;
    const q4_io_layout *    io  = env->io;

    if (!dir->has_mtp || !dir->mtp.present || req->n_tokens == 0u) {
        return HTP_STATUS_OK;
    }

    const q4_mtp_weights * mtp          = &dir->mtp;
    const bool             use_fp16_hmx = env->use_fp16_hmx;
    const uint32_t         T            = req->n_tokens;
    const uint32_t         seq_id       = req->seq_id;
    const int32_t *        pos_arr      = (const int32_t *) (env->io_base + io->pos_off);

    const uint64_t tok_embd_addr = (uint64_t) (uintptr_t) (env->io_base + io->tok_embd_in_off);
    const uint64_t res_hc_addr   = env->scratch_addr + io->buf_res_hc_off;
    const uint64_t x_in_addr     = env->scratch_addr + io->buf_x_in_off;
    const uint64_t buf_a_addr    = env->scratch_addr + io->buf_a_off;
    const uint64_t buf_b_addr    = env->scratch_addr + io->buf_b_off;
    const uint64_t buf_c_addr    = env->scratch_addr + io->buf_c_off;
    const uint64_t buf_moe_addr  = env->scratch_addr + io->buf_moe_off;

    // 1. Optional boundary pair: (h_nextn[prev_h_slot], tok_embd[0]) at kv_slot_base - 1
    if (prev_h_slot >= 0 && req->kv_slot_base > 0u) {
        const uint32_t h_slot    = ((uint32_t) prev_h_slot) % Q4_GDN_SNAP_SLOTS;
        const uint64_t h_st_addr = env->state_addr + sl->h_nextn_base_off
                                 + (uint64_t) seq_id * sl->h_nextn_seq_bytes
                                 + (uint64_t) h_slot * Q4_HC_DIM * sizeof(__fp16);
        const int32_t b_pos = pos_arr[0] - 1;
        int rc = q4_mtp_catchup_kv(ctx, env->weights_addrs, mtp, sl, env->attn_ops, env->state_addr,
                                   tok_embd_addr, h_st_addr,
                                   x_in_addr, buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                                   &b_pos, 1u, seq_id, req->kv_slot_base - 1u, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }
    }

    // 2. Intra-chunk pairs: (res_hc[t], tok_embd[t + 1]) for t = 0 .. T - 2
    if (T > 1u) {
        const size_t emb_row_b = Q4_N_EMBD * sizeof(__fp16);
        int rc = q4_mtp_catchup_kv(ctx, env->weights_addrs, mtp, sl, env->attn_ops, env->state_addr,
                                   tok_embd_addr + emb_row_b, res_hc_addr,
                                   x_in_addr, buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                                   pos_arr, T - 1u, seq_id, req->kv_slot_base, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// 8-worker HVX on-device greedy / top-k sampler over logits[Q4_N_VOCAB]
// ---------------------------------------------------------------------------

typedef struct __attribute__((aligned(128))) {
    uint32_t top_id[16];
    float    top_val[16];
    float    gmax;
    float    gsum;
    uint32_t _pad[2];
} q4_mtp_samp_partial;

typedef struct {
    q4_mtp_samp_partial * partials;
    uint8_t *             vtcm_work;
    uint64_t              logits_addr;
    uint32_t              K;
    float                 gmax;
} q4_mtp_samp_ctx;

#define Q4_MTP_SAMP_CHUNK 1024u

static void q4_mtp_samp_pass1_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_mtp_samp_ctx * st = (const q4_mtp_samp_ctx *) data;
    dma_queue *             dq = th->dma_q;
    q4_mtp_samp_partial *   op = &st->partials[ith];

    const uint32_t K = st->K;
    for (uint32_t k = 0u; k < 16u; ++k) {
        op->top_id[k]  = 0u;
        op->top_val[k] = -1e30f;
    }

    const uint32_t v_per   = ((Q4_N_VOCAB / nth) + 31u) & ~31u;
    const uint32_t v_start = ith * v_per;
    const uint32_t v_end   = hex_smin(v_start + v_per, Q4_N_VOCAB);
    if (v_start >= v_end) {
        op->gmax = -1e30f;
        return;
    }

    float * chunk = (float *) (st->vtcm_work + (size_t) ith * Q4_MTP_SAMP_CHUNK * sizeof(float));
    float   lmax  = -1e30f;

    float vec_l1_buf[32] __attribute__((aligned(128)));
    float * vec_l1 = vec_l1_buf;
    asm("" : "+r"(vec_l1));

    for (uint32_t v0 = v_start; v0 < v_end; v0 += Q4_MTP_SAMP_CHUNK) {
        const uint32_t nv = hex_smin(Q4_MTP_SAMP_CHUNK, v_end - v0);
        dma_sync_read(dq, chunk, st->logits_addr + (uint64_t) v0 * sizeof(float), (size_t) nv * sizeof(float));

        const uint32_t     nvec = nv / 32u;
        const HVX_Vector * vc   = (const HVX_Vector *) chunk;
        HVX_Vector         vmax = hvx_vec_splat_f32(-1e30f);
        for (uint32_t v = 0u; v < nvec; ++v) {
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, vc[v]);
        }
        const float cmax = hvx_vec_get_f32(hvx_vec_reduce_max_f32(vmax));
        if (cmax > lmax) {
            lmax = cmax;
        }
        if (cmax <= op->top_val[K - 1u]) {
            continue;
        }

        for (uint32_t v = 0u; v < nvec; ++v) {
            const float vmax_v = hvx_vec_get_f32(hvx_vec_reduce_max_f32(vc[v]));
            if (vmax_v <= op->top_val[K - 1u]) {
                continue;
            }
            hvx_vmem(vec_l1) = vc[v];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const float x = vec_l1[lane];
                if (x > op->top_val[K - 1u]) {
                    uint32_t pos = K - 1u;
                    while (pos > 0u && x > op->top_val[pos - 1u]) {
                        op->top_val[pos] = op->top_val[pos - 1u];
                        op->top_id[pos]  = op->top_id[pos - 1u];
                        --pos;
                    }
                    op->top_val[pos] = x;
                    op->top_id[pos]  = v0 + (v << 5) + lane;
                }
            }
        }
    }

    op->gmax = lmax;
}

static void q4_mtp_samp_pass2_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_mtp_samp_ctx * st = (const q4_mtp_samp_ctx *) data;
    dma_queue *             dq = th->dma_q;
    q4_mtp_samp_partial *   op = &st->partials[ith];

    const uint32_t v_per   = ((Q4_N_VOCAB / nth) + 31u) & ~31u;
    const uint32_t v_start = ith * v_per;
    const uint32_t v_end   = hex_smin(v_start + v_per, Q4_N_VOCAB);
    if (v_start >= v_end) {
        op->gsum = 0.0f;
        return;
    }

    float *          chunk     = (float *) (st->vtcm_work + (size_t) ith * Q4_MTP_SAMP_CHUNK * sizeof(float));
    const HVX_Vector v_gmax    = hvx_vec_splat_f32(st->gmax);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-40.0f);
    const HVX_Vector v_zero    = Q6_V_vzero();
    HVX_Vector       v_gsum    = v_zero;

    for (uint32_t v0 = v_start; v0 < v_end; v0 += Q4_MTP_SAMP_CHUNK) {
        const uint32_t nv = hex_smin(Q4_MTP_SAMP_CHUNK, v_end - v0);
        dma_sync_read(dq, chunk, st->logits_addr + (uint64_t) v0 * sizeof(float), (size_t) nv * sizeof(float));

        const uint32_t     nvec = nv / 32u;
        const HVX_Vector * vc   = (const HVX_Vector *) chunk;
        for (uint32_t v = 0u; v < nvec; ++v) {
            const HVX_Vector     diff = hvx_vec_sub_f32_f32(vc[v], v_gmax);
            const HVX_VectorPred p_ok = Q6_Q_vcmp_gt_VsfVsf(diff, v_min_exp);
            const HVX_Vector     e    = Q6_V_vmux_QVV(p_ok, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(diff, v_min_exp)), v_zero);
            v_gsum = hvx_vec_add_f32_f32(v_gsum, e);
        }
    }

    op->gsum = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(v_gsum));
}

static void q4_mtp_sample_logits(
        struct htp_context * ctx,
        uint64_t             logits_addr,
        uint32_t             top_k,
        uint32_t             sample_mode,
        uint64_t             rng_seed,
        uint32_t             step,
        int32_t *            out_tok,
        float *              out_prob,
        int32_t *            out_topk_ids,
        float *              out_topk_probs) {
    const uint32_t K = (top_k < 1u) ? 1u : ((top_k > 16u) ? 16u : top_k);

    q4_mtp_samp_partial * partials  = (q4_mtp_samp_partial *) ctx->ddr_spad_base;
    uint8_t *             vtcm_work = ctx->vtcm_base;

    q4_mtp_samp_ctx st = {
        .partials    = partials,
        .vtcm_work   = vtcm_work,
        .logits_addr = logits_addr,
        .K           = K,
        .gmax        = -1e30f,
    };
    q4_spmd_dispatch(ctx->spmd, q4_mtp_samp_pass1_worker, &st, Q4_N_WORKERS);

    uint32_t top_id[16];
    float    top_val[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        top_id[k]  = 0u;
        top_val[k] = -1e30f;
    }

    float gmax = -1e30f;
    for (uint32_t w = 0u; w < Q4_N_WORKERS; ++w) {
        if (partials[w].gmax > gmax) {
            gmax = partials[w].gmax;
        }
        for (uint32_t k = 0u; k < K; ++k) {
            const float x = partials[w].top_val[k];
            if (x > top_val[K - 1u]) {
                uint32_t pos = K - 1u;
                while (pos > 0u && x > top_val[pos - 1u]) {
                    top_val[pos] = top_val[pos - 1u];
                    top_id[pos]  = top_id[pos - 1u];
                    --pos;
                }
                top_val[pos] = x;
                top_id[pos]  = partials[w].top_id[k];
            }
        }
    }

    st.gmax = gmax;
    q4_spmd_dispatch(ctx->spmd, q4_mtp_samp_pass2_worker, &st, Q4_N_WORKERS);

    float gsum = 0.0f;
    for (uint32_t w = 0u; w < Q4_N_WORKERS; ++w) {
        gsum += partials[w].gsum;
    }

    const HVX_Vector v_gmax    = hvx_vec_splat_f32(gmax);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-40.0f);
    const HVX_Vector v_inv_z   = hvx_vec_inverse_f32(hvx_vec_splat_f32(gsum));
    float top_p_buf[32] __attribute__((aligned(128)));
    for (uint32_t k = 0u; k < 32u; ++k) {
        top_p_buf[k] = (k < K) ? top_val[k] : (gmax - 80.0f);
    }
    const HVX_Vector v_tdiff = Q6_Vsf_vmax_VsfVsf(hvx_vec_sub_f32_f32(*(const HVX_Vector *) top_p_buf, v_gmax), v_min_exp);
    *(HVX_Vector *) top_p_buf = hvx_vec_mul_f32_f32(hvx_vec_exp_f32(v_tdiff), v_inv_z);

    float top_p[16];
    float top_psum = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        top_p[k]  = top_p_buf[k];
        top_psum += top_p[k];
    }

    uint32_t chosen = 0u;
    if (sample_mode == 1u && K > 1u && top_psum > 0.0f) {
        const float u   = q4_philox_u01(rng_seed, step) * top_psum;
        float       cdf = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            cdf += top_p[k];
            if (u <= cdf || k + 1u == K) {
                chosen = k;
                break;
            }
        }
    }

    *out_tok  = (int32_t) top_id[chosen];
    *out_prob = top_p[chosen];
    for (uint32_t k = 0u; k < 16u; ++k) {
        out_topk_ids[k]   = (k < K) ? (int32_t) top_id[k] : -1;
        out_topk_probs[k] = (k < K) ? top_p[k] : 0.0f;
    }
}

static int32_t q4_mtp_argmax_logits(struct htp_context * ctx, uint64_t logits_addr) {
    q4_mtp_samp_partial * partials  = (q4_mtp_samp_partial *) ctx->ddr_spad_base;
    uint8_t *             vtcm_work = ctx->vtcm_base;

    q4_mtp_samp_ctx st = {
        .partials    = partials,
        .vtcm_work   = vtcm_work,
        .logits_addr = logits_addr,
        .K           = 1u,
        .gmax        = -1e30f,
    };
    q4_spmd_dispatch(ctx->spmd, q4_mtp_samp_pass1_worker, &st, Q4_N_WORKERS);

    float    best_v  = -1e30f;
    uint32_t best_id = 0u;
    for (uint32_t w = 0u; w < Q4_N_WORKERS; ++w) {
        if (partials[w].top_val[0] > best_v) {
            best_v  = partials[w].top_val[0];
            best_id = partials[w].top_id[0];
        }
    }
    return (int32_t) best_id;
}

static int q4_mtp_db_fetch_tok_embd(q4_exp_doorbell * doorbell, q4_moe_doorbell_state * db_state, int32_t tok_id) {
    const uint32_t next_seq = ++db_state->req_seq;
    const uint32_t utok     = (uint32_t) tok_id;
    doorbell->req_layer      = (uint16_t) Q4_DB_LAYER_TOK_EMBD;
    doorbell->req_n_unique   = 2u;
    doorbell->req_exp_ids[0] = (uint16_t) (utok & 0xFFFFu);
    doorbell->req_exp_ids[1] = (uint16_t) (utok >> 16);
    q4_db_flush_line((void *) doorbell, 256u);
    __atomic_store_n(&doorbell->req_seq, next_seq, __ATOMIC_RELEASE);
    q4_db_flush_line((void *) doorbell, 128u);

    for (;;) {
        q4_db_inval_line((void *) &doorbell->hit_seq, 128u);
        if (__atomic_load_n(&doorbell->miss_ready_seq, __ATOMIC_ACQUIRE) >= next_seq) {
            break;
        }
        hex_pause();
    }
    if (__atomic_load_n(&doorbell->io_error, __ATOMIC_ACQUIRE) != 0u) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

int q4_mtp_fused_predraft(q4_step_env * env) {
    struct htp_context *    ctx      = env->ctx;
    const q4_weight_dir *   dir      = env->dir;
    const q4_step_req *     req      = env->req;
    const q4_state_layout * sl       = env->state_layout;
    const q4_io_layout *    io       = env->io;
    q4_mtp_draft_out *      mout     = (q4_mtp_draft_out *) (env->io_base + io->mtp_out_off);
    q4_exp_doorbell *       doorbell = (q4_exp_doorbell *) (env->io_base + io->doorbell_off);

    mout->valid = 0;

    const uint32_t T       = req->n_tokens;
    const uint32_t n_draft = hex_smin(req->mtp_n_draft_max, Q4_MAX_MTP_DRAFT);
    if (!dir->has_mtp || !dir->mtp.present || n_draft == 0u ||
        T == 0u || T > Q4_GDN_SNAP_SLOTS || doorbell == NULL || env->db_state == NULL) {
        return HTP_STATUS_OK;
    }

    const int32_t * tokens_arr   = (const int32_t *) (env->io_base + io->tokens_off);
    const int32_t * pos_arr      = (const int32_t *) (env->io_base + io->pos_off);
    const int32_t * out_rows_arr = (const int32_t *) (env->io_base + io->out_rows_off);
    int32_t *       kv_pos_arr   = (int32_t *)       (env->io_base + io->kv_pos_off);

    if (req->mtp_pos0 != pos_arr[0] || req->kv_slot_base + T + n_draft > sl->seq_kv_cap) {
        return HTP_STATUS_OK;
    }
    for (uint32_t i = 0u; i < T; ++i) {
        if (out_rows_arr[i] != (int32_t) i) {
            return HTP_STATUS_OK;
        }
    }

    const uint64_t logits_addr   = (uint64_t) (uintptr_t) (env->io_base + io->logits_off);
    const uint64_t tok_embd_addr = (uint64_t) (uintptr_t) (env->io_base + io->tok_embd_in_off);
    const uint64_t res_hc_addr   = env->scratch_addr + io->buf_res_hc_off;
    const uint64_t x_in_addr     = env->scratch_addr + io->buf_x_in_off;
    const uint64_t buf_a_addr    = env->scratch_addr + io->buf_a_off;
    const uint64_t buf_b_addr    = env->scratch_addr + io->buf_b_off;
    const uint64_t buf_c_addr    = env->scratch_addr + io->buf_c_off;
    const uint64_t buf_moe_addr  = env->scratch_addr + io->buf_moe_off;
    const uint64_t inj_addr      = env->scratch_addr + io->buf_s0_off;

    // 1. Greedy acceptance check on target logits[0..T-1]
    uint32_t acc      = 0u;
    int32_t  next_tok = -1;
    while (acc + 1u < T) {
        const int32_t g = q4_mtp_argmax_logits(ctx, logits_addr + (uint64_t) acc * Q4_N_VOCAB * sizeof(float));
        if (g == tokens_arr[acc + 1u]) {
            ++acc;
        } else {
            next_tok = g;
            break;
        }
    }
    if (next_tok < 0) {
        next_tok = q4_mtp_argmax_logits(ctx, logits_addr + (uint64_t) acc * Q4_N_VOCAB * sizeof(float));
    }

    // 2. Save res_hc[acc] to h_cur_addr before catch-up / draft
    const uint64_t h_cur_addr = buf_moe_addr + 1024u * 1024u;
    const size_t   hc_row_b   = Q4_HC_DIM * sizeof(__fp16);
    dma_sync_read(ctx->dma[0],  ctx->vtcm_base, res_hc_addr + (uint64_t) acc * hc_row_b, hc_row_b);
    dma_sync_write(ctx->dma[0], h_cur_addr, ctx->vtcm_base, hc_row_b);

    const q4_mtp_weights * mtp          = &dir->mtp;
    const bool             use_fp16_hmx = env->use_fp16_hmx;
    const uint32_t         seq_id       = req->seq_id;
    const uint32_t         mtp_attn_idx = sl->n_attn_layers - 1u;
    const bool             mtp_pinned   = (mtp->exps_pinned.size != 0u);
    const uint64_t         pinned_exps  = mtp_pinned ? (env->weights_addrs[mtp->exps_pinned.slab_idx] + mtp->exps_pinned.off) : 0u;

    // 3. Catch up blk.40 KV for accepted positions 0..acc-1 using io_tok_embd[1..acc] (zero UFS reads)
    if (acc > 0u) {
        const int rc = q4_mtp_catchup_kv(
            ctx, env->weights_addrs, mtp, sl, env->attn_ops, env->state_addr,
            tok_embd_addr + (uint64_t) Q4_N_EMBD * sizeof(__fp16), res_hc_addr,
            x_in_addr, buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
            pos_arr, acc, seq_id, req->kv_slot_base, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }
    }

    // 4. Autoregressive MTP draft steps using doorbell 4KB tok_embd fetch and private scratch logits
    const uint64_t mtp_tok_addr    = tok_embd_addr + (uint64_t) Q4_GDN_SNAP_SLOTS * Q4_N_EMBD * sizeof(__fp16);
    const uint64_t mtp_logits_addr = buf_moe_addr + 2u * 1024u * 1024u;
    const uint64_t zero_ring[2]    = { 0u, 0u };
    const int32_t  p_acc           = pos_arr[acc];
    int32_t        cur_tok         = next_tok;
    uint32_t       drafted         = 0u;

    for (uint32_t step = 0u; step < n_draft; ++step) {
        int rc = q4_mtp_db_fetch_tok_embd(doorbell, env->db_state, cur_tok);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        const int32_t  pos_step    = p_acc + (int32_t) step;
        const uint32_t kv_slot     = req->kv_slot_base + acc + step;
        const uint32_t n_kv_padded = hex_smin(sl->seq_kv_cap, hex_align_up(kv_slot + 1u, Q4_KQ_MASK_PAD));
        kv_pos_arr[kv_slot]        = pos_step;

        q4_mtp_prep_eh_batch(ctx, env->weights_addrs, mtp, mtp_tok_addr, h_cur_addr, buf_a_addr, 1u);

        rc = q4_linear_desc(ctx, env->weights_addrs, &mtp->eh_proj, buf_a_addr, res_hc_addr, Q4_HC_MULT, false, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_hc_mix(ctx, env->weights_addrs,
                       &mtp->blk.hc_attn_norm, &mtp->blk.hc_attn_down_inj, &mtp->blk.hc_attn_up,
                       res_hc_addr, x_in_addr, inj_addr,
                       buf_a_addr, buf_b_addr, buf_c_addr,
                       1u, true, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_attn_layer(ctx, env->weights_addrs, &mtp->blk, sl, env->attn_ops,
                           env->state_addr, x_in_addr, inj_addr, res_hc_addr,
                           buf_a_addr, buf_b_addr, buf_c_addr, 0u,
                           &pos_step, kv_pos_arr,
                           mtp_attn_idx, 1u, seq_id, kv_slot, n_kv_padded, use_fp16_hmx,
                           0u, 0u, 1u, 0u, NULL);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_hc_mix(ctx, env->weights_addrs,
                       &mtp->blk.hc_ffn_norm, &mtp->blk.hc_ffn_down_inj, &mtp->blk.hc_ffn_up,
                       res_hc_addr, x_in_addr, inj_addr,
                       buf_a_addr, buf_b_addr, buf_c_addr,
                       1u, true, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        const uint32_t mtp_exp_mode = env->exp_resident ? Q4_EXP_MODE_RESIDENT : Q4_EXP_MODE_CACHE;
        rc = q4_moe_layer(ctx, env->weights_addrs, &mtp->blk, &mtp->exp, env->mtp_exp_plan,
                          (mtp_pinned || env->exp_resident) ? NULL : doorbell, env->db_state,
                          mtp_pinned ? NULL : env->exp_slab_addrs,
                          mtp_pinned ? 0u : env->exp_units_per_slab,
                          zero_ring, pinned_exps,
                          mtp_exp_mode, mtp_pinned ? 0u : env->exp_slot_stride,
                          mtp_pinned ? 0u : env->exp_layer_unit_base[dir->n_layer],
                          mtp_pinned ? 0u : env->exp_layer_unit_step[dir->n_layer],
                          NULL, dir->expert_weights_scale,
                          x_in_addr, inj_addr, res_hc_addr,
                          buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                          dir->n_layer, 1u, use_fp16_hmx,
                          0u, 0u, 1u, 0u, NULL, NULL);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        dma_sync_read(ctx->dma[0],  ctx->vtcm_base, res_hc_addr, hc_row_b);
        dma_sync_write(ctx->dma[0], h_cur_addr, ctx->vtcm_base,  hc_row_b);

        rc = q4_hc_head(ctx, env->weights_addrs,
                        &mtp->hc_head_norm, &mtp->hc_head_down, &mtp->hc_head_up,
                        res_hc_addr, x_in_addr,
                        buf_a_addr, buf_b_addr, buf_c_addr,
                        1u, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        rc = q4_linear_desc(ctx, env->weights_addrs, &dir->lm_head, x_in_addr, mtp_logits_addr, 1u, true, use_fp16_hmx);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        int32_t dtok = 0;
        float   dprb = 0.0f;
        int32_t tk_ids[16];
        float   tk_prb[16];
        q4_mtp_sample_logits(ctx, mtp_logits_addr, req->mtp_top_k, req->mtp_sample_mode,
                             req->mtp_rng_seed, step, &dtok, &dprb, tk_ids, tk_prb);

        if (step > 0u && req->mtp_p_min > 0.0f && dprb < req->mtp_p_min) {
            break;
        }

        mout->tokens[drafted] = dtok;
        mout->probs[drafted]  = dprb;
        for (uint32_t k = 0u; k < 16u; ++k) {
            mout->topk_tokens[drafted * 16u + k] = tk_ids[k];
            mout->topk_probs [drafted * 16u + k] = tk_prb[k];
        }
        ++drafted;
        cur_tok = dtok;
    }

    mout->expected_pos0       = p_acc + 1;
    mout->expected_last_token = next_tok;
    mout->n_drafted           = drafted;
    mout->n_catchup           = acc;
    mout->valid               = (drafted > 0u) ? 1 : 0;
    return HTP_STATUS_OK;
}

uint32_t q4_execute_mtp_draft(q4_step_env * env) {
    struct htp_context *    ctx = env->ctx;
    const q4_weight_dir *   dir = env->dir;
    const q4_step_req *     req = env->req;
    const q4_state_layout * sl  = env->state_layout;
    const q4_io_layout *    io  = env->io;

    env->n_drafted = 0u;
    if (!dir->has_mtp || !dir->mtp.present) {
        return Q4_STATUS_OK;
    }

    const q4_mtp_weights * mtp          = &dir->mtp;
    const bool             use_fp16_hmx = env->use_fp16_hmx;
    const uint32_t         seq_id       = req->seq_id;
    const uint32_t         mtp_attn_idx = sl->n_attn_layers - 1u;
    const bool             mtp_pinned   = (mtp->exps_pinned.size != 0u);
    const uint64_t         pinned_exps  = mtp_pinned ? (env->weights_addrs[mtp->exps_pinned.slab_idx] + mtp->exps_pinned.off) : 0u;
    q4_exp_doorbell *      doorbell     = (q4_exp_doorbell *) (env->io_base + io->doorbell_off);

    const uint64_t res_hc_addr  = env->scratch_addr + io->buf_res_hc_off;
    const uint64_t x_in_addr    = env->scratch_addr + io->buf_x_in_off;
    const uint64_t buf_a_addr   = env->scratch_addr + io->buf_a_off;
    const uint64_t buf_b_addr   = env->scratch_addr + io->buf_b_off;
    const uint64_t buf_c_addr   = env->scratch_addr + io->buf_c_off;
    const uint64_t buf_moe_addr = env->scratch_addr + io->buf_moe_off;
    const uint64_t inj_addr     = env->scratch_addr + io->buf_s0_off;
    const uint64_t logits_addr  = (uint64_t) (uintptr_t) (env->io_base + io->logits_off);
    const uint64_t tok_e_addr   = (uint64_t) (uintptr_t) (env->io_base + io->tok_embd_in_off);
    const int32_t * kv_pos_arr  = (const int32_t *) (env->io_base + io->kv_pos_off);

    // Mode A: KV-only catch-up on accepted positions (mtp_n_draft_max == 0, n_tokens > 0)
    if (req->mtp_n_draft_max == 0u) {
        const uint32_t n_cu = req->n_tokens;
        if (n_cu == 0u || n_cu > Q4_GDN_SNAP_SLOTS) {
            return Q4_STATUS_OK;
        }
        const int32_t * pos_arr    = (const int32_t *) (env->io_base + io->pos_off);
        const int32_t * h_slot_arr = (const int32_t *) (env->io_base + io->out_rows_off);
        const uint64_t  h_seq_base = env->state_addr + sl->h_nextn_base_off + (uint64_t) seq_id * sl->h_nextn_seq_bytes;
        const size_t    hc_row_b   = Q4_HC_DIM * sizeof(__fp16);

        // Gather h_nextn[h_slot_arr[i]] into compact res_hc_addr[0..n_cu-1]
        for (uint32_t i = 0u; i < n_cu; ++i) {
            const uint32_t h_slot = ((uint32_t) h_slot_arr[i]) % Q4_GDN_SNAP_SLOTS;
            dma_sync_read(ctx->dma[0],  ctx->vtcm_base, h_seq_base + (uint64_t) h_slot * hc_row_b, hc_row_b);
            dma_sync_write(ctx->dma[0], res_hc_addr + (uint64_t) i * hc_row_b, ctx->vtcm_base, hc_row_b);
        }

        q4_spmd_begin_step(ctx->spmd);
        int rc = q4_mtp_catchup_kv(ctx, env->weights_addrs, mtp, sl, env->attn_ops, env->state_addr,
                                   tok_e_addr, res_hc_addr,
                                   x_in_addr, buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                                   pos_arr, n_cu, seq_id, req->kv_slot_base, use_fp16_hmx);
        q4_spmd_end_step(ctx->spmd);
        return (rc == HTP_STATUS_OK) ? Q4_STATUS_OK : Q4_STATUS_COMPUTE_ERR;
    }

    // Mode B: Single autoregressive draft step (n_tokens == 0 loads h_nextn[snap_ring_idx], >0 reuses h_cur_addr)
    const uint32_t step = req->n_tokens;

    // Persistent working buffer in upper buf_moe_addr (disjoint from T=1 MoE scratch)
    const uint64_t h_cur_addr = buf_moe_addr + 1024u * 1024u;
    if (step == 0u) {
        const uint32_t h_slot    = req->snap_ring_idx % Q4_GDN_SNAP_SLOTS;
        const uint64_t h_st_addr = env->state_addr + sl->h_nextn_base_off
                                 + (uint64_t) seq_id * sl->h_nextn_seq_bytes
                                 + (uint64_t) h_slot * Q4_HC_DIM * sizeof(__fp16);
        dma_sync_read(ctx->dma[0],  ctx->vtcm_base, h_st_addr,  Q4_HC_DIM * sizeof(__fp16));
        dma_sync_write(ctx->dma[0], h_cur_addr, ctx->vtcm_base, Q4_HC_DIM * sizeof(__fp16));
    }

    uint32_t status = Q4_STATUS_OK;
    q4_spmd_begin_step(ctx->spmd);

    const int32_t  pos_val = req->mtp_pos0;
    const uint32_t kv_slot = req->kv_slot_base;

    // 1. EH-prep: [1, 4, 4096] FP16 -> buf_a_addr
    q4_mtp_prep_eh_batch(ctx, env->weights_addrs, mtp, tok_e_addr, h_cur_addr, buf_a_addr, 1u);

    // 2. eh_proj (4096 -> 2048) on 4 HC streams -> res_hc [1, 4, 2048]
    int rc = q4_linear_desc(ctx, env->weights_addrs, &mtp->eh_proj, buf_a_addr, res_hc_addr, Q4_HC_MULT, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    // 3. blk.40 HC attn mix -> Full-Attention (MTP KV layer) -> HC combine
    rc = q4_hc_mix(ctx, env->weights_addrs,
                   &mtp->blk.hc_attn_norm, &mtp->blk.hc_attn_down_inj, &mtp->blk.hc_attn_up,
                   res_hc_addr, x_in_addr, inj_addr,
                   buf_a_addr, buf_b_addr, buf_c_addr,
                   1u, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    rc = q4_attn_layer(ctx, env->weights_addrs, &mtp->blk, sl, env->attn_ops,
                       env->state_addr, x_in_addr, inj_addr, res_hc_addr,
                       buf_a_addr, buf_b_addr, buf_c_addr, 0u,
                       &pos_val, kv_pos_arr,
                       mtp_attn_idx, 1u, seq_id, kv_slot, req->n_kv_padded, use_fp16_hmx,
                       0u, 0u, 1u, 0u, NULL);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    // 4. blk.40 HC ffn mix -> MoE (pinned or cached via doorbell) -> HC combine
    if (!mtp_pinned && env->db_state != NULL) {
        memset(env->db_state, 0, sizeof(*env->db_state));
    }
    rc = q4_hc_mix(ctx, env->weights_addrs,
                   &mtp->blk.hc_ffn_norm, &mtp->blk.hc_ffn_down_inj, &mtp->blk.hc_ffn_up,
                   res_hc_addr, x_in_addr, inj_addr,
                   buf_a_addr, buf_b_addr, buf_c_addr,
                   1u, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    const uint64_t zero_ring[2] = { 0u, 0u };
    const uint32_t mtp_exp_mode = env->exp_resident ? Q4_EXP_MODE_RESIDENT : Q4_EXP_MODE_CACHE;
    rc = q4_moe_layer(ctx, env->weights_addrs, &mtp->blk, &mtp->exp, env->mtp_exp_plan,
                      (mtp_pinned || env->exp_resident) ? NULL : doorbell, env->db_state,
                      mtp_pinned ? NULL : env->exp_slab_addrs,
                      mtp_pinned ? 0u : env->exp_units_per_slab,
                      zero_ring, pinned_exps,
                      mtp_exp_mode, mtp_pinned ? 0u : env->exp_slot_stride,
                      mtp_pinned ? 0u : env->exp_layer_unit_base[dir->n_layer],
                      mtp_pinned ? 0u : env->exp_layer_unit_step[dir->n_layer],
                      NULL, dir->expert_weights_scale,
                      x_in_addr, inj_addr, res_hc_addr,
                      buf_a_addr, buf_b_addr, buf_c_addr, buf_moe_addr,
                      dir->n_layer, 1u, use_fp16_hmx,
                      0u, 0u, 1u, 0u, NULL, NULL);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    // Save res_hc as h_cur for next autoregressive draft step
    dma_sync_read(ctx->dma[0],  ctx->vtcm_base, res_hc_addr, Q4_HC_DIM * sizeof(__fp16));
    dma_sync_write(ctx->dma[0], h_cur_addr, ctx->vtcm_base,  Q4_HC_DIM * sizeof(__fp16));

    // 5. MTP hc_head -> lm_head -> 8-worker HVX on-device greedy/top-k sampling
    rc = q4_hc_head(ctx, env->weights_addrs,
                    &mtp->hc_head_norm, &mtp->hc_head_down, &mtp->hc_head_up,
                    res_hc_addr, x_in_addr,
                    buf_a_addr, buf_b_addr, buf_c_addr,
                    1u, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    rc = q4_linear_desc(ctx, env->weights_addrs, &dir->lm_head, x_in_addr, logits_addr, 1u, true, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        status = Q4_STATUS_COMPUTE_ERR;
        goto done;
    }

    q4_mtp_draft_out * mout = (q4_mtp_draft_out *) (env->io_base + io->mtp_out_off);
    q4_mtp_sample_logits(ctx, logits_addr, req->mtp_top_k, req->mtp_sample_mode,
                         req->mtp_rng_seed, step,
                         &mout->tokens[0], &mout->probs[0],
                         &mout->topk_tokens[0], &mout->topk_probs[0]);

    env->n_drafted = 1u;

done:
    q4_spmd_end_step(ctx->spmd);

    if (!mtp_pinned && doorbell != NULL) {
        const uint32_t done_seq = __atomic_load_n(&doorbell->step_done_seq, __ATOMIC_RELAXED) + 1u;
        __atomic_store_n(&doorbell->step_done_seq, done_seq, __ATOMIC_RELEASE);
        q4_db_flush_line((void *) &doorbell->ring_done_seq[0], 128u);
    }

    return status;
}

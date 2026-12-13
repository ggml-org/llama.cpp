#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "qwen35-npu.h"

// Activation tiled format IDs
enum q35_act_fmt {
    Q35_ACT_Q8_0 = 0,
    Q35_ACT_Q8_1 = 1,
    Q35_ACT_F16  = 2,
};

typedef void (*q35_vec_dot_32x1_fn_t)(
    const uint32_t n,
    void * restrict s,
    const void * restrict vx,
    const void * restrict vy,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row);

typedef void (*q35_tok_dequant_fn_t)(
    void * dst_spad,
    const uint8_t * src_spad,
    uint32_t n_k_tiles,
    uint32_t tile_stride,
    uint32_t row);

// Asymmetric master-worker barrier in L2-cached DDR (separate cache lines, zero syncht)
typedef struct __attribute__((aligned(128))) {
    atomic_uint done_count;
    uint8_t     pad0[124];
    atomic_uint go_seq;
    uint8_t     pad1[124];
} q35_decode_barrier_t;

static inline void q35_decode_barrier_init(q35_decode_barrier_t * b) {
    atomic_init(&b->done_count, 0u);
    atomic_init(&b->go_seq, 0u);
}

static inline void q35_decode_barrier_wait(q35_decode_barrier_t * b, uint32_t * seq, uint32_t ith) {
    const uint32_t next = *seq + 1u;
    *seq = next;
    if (ith == 0u) {
        while (atomic_load_explicit(&b->done_count, memory_order_acquire) != (Q35_N_HVX - 1u)) {
            hex_pause();
        }
        atomic_store_explicit(&b->done_count, 0u, memory_order_relaxed);
        atomic_store_explicit(&b->go_seq, next, memory_order_release);
    } else {
        atomic_fetch_add_explicit(&b->done_count, 1u, memory_order_release);
        while (atomic_load_explicit(&b->go_seq, memory_order_acquire) != next) {
            hex_pause();
        }
    }
}

typedef q35_stage_snap q35_dec_prof_snap;

static inline void q35_dec_stage_begin(const q35_step_env * env, uint32_t ith, q35_dec_prof_snap * s) {
    if (ith == 0u) {
        q35_stage_begin(env, s);
    }
}

static inline void q35_dec_stage_end(
        q35_step_env *           env,
        uint32_t                  ith,
        const q35_dec_prof_snap * s,
        uint16_t                  stage_id,
        int16_t                   layer,
        uint32_t                  aux0,
        uint32_t                  aux1) {
    if (ith == 0u) {
        q35_stage_end(env, s, stage_id, layer, aux0, aux1);
    }
}

// Persistent decode context shared across all 8 workers
typedef struct __attribute__((aligned(128))) {
    q35_decode_barrier_t barrier;

    q35_step_env *          env;
    struct htp_context *    ctx;
    const q35_weight_dir *  dir;
    const uint64_t *        weights_addrs;
    const q35_decode_plan * plan;

    uint32_t n_npu;
    uint32_t rank;
    uint32_t npu_shift;
    uint64_t comm_addr;
    uint32_t * comm_seq;
    uint32_t   status;

    uint32_t tok_id;
    uint32_t pos_id;
    uint32_t seq_id;
    uint32_t kv_slot_base;
    uint32_t n_kv_padded;
    bool     emit_logits;

    uint64_t state_addr;
    uint64_t kq_mask_addr;
    uint64_t logits_addr;

    q35_tok_dequant_fn_t tok_dequant;
    uint32_t             tok_n_k_tiles;
    uint32_t             tok_tile_k;
    uint32_t             tok_tile_size;
    uint32_t             tok_tile_stride;

    // VTCM regions
    HVX_Vector * vtcm_rope_cs;     // 256 B (vcos, vsin)
    __fp16 *     vtcm_cur_h;       // 8 KB (2560 F16 = 5120 B)
    __fp16 *     vtcm_norm_h;      // 8 KB (2560 F16 = 5120 B)
    uint8_t *    vtcm_f32_wt[2];   // 2 x 160 KB (double-buffered per-layer 1D F32 weights)
    uint8_t *    vtcm_act_main;    // 576 KB (tiled activation for K <= 9216)
    uint8_t *    vtcm_act_aux;     // 160 KB (secondary tiled activation for K = 2560)
    uint8_t *    vtcm_gemv_out;    // 64 KB (raw GEMV outputs + GDN Q/K/V/beta/gate + FA out)
    uint8_t *    vtcm_scratch;     // Remaining ~7.0 MB (divided into 8 per-worker slices)
    size_t       worker_scratch_bytes;

    // RoPE inv_freq powers for n_rot = 64 (32 floats)
    float theta_powers[32] __attribute__((aligned(128)));
} q35_decode_ctx_t;

static inline q35_vec_dot_32x1_fn_t q35_dec_resolve_vec_dot(uint32_t type) {
    switch (type) {
        case HTP_TYPE_Q4_0: return tiled_vec_dot_q4_0_32x1;
        case HTP_TYPE_Q4_1: return tiled_vec_dot_q4_1_wb_32x1;
        case HTP_TYPE_Q8_0: return tiled_vec_dot_q8_0_32x1;
        case HTP_TYPE_Q6_K: return tiled_vec_dot_q6_k_32x1;
        case HTP_TYPE_F16:  return tiled_vec_dot_f16_32x1;
        default:            return NULL;
    }
}

static inline q35_tok_dequant_fn_t q35_dec_resolve_tok_dequant(uint32_t type) {
    switch (type) {
        case HTP_TYPE_F16:  return hvx_dequantize_row_tiled_f16_f32;
        case HTP_TYPE_Q8_0: return hvx_dequantize_row_tiled_q8_0_f32;
        case HTP_TYPE_Q4_0: return hvx_dequantize_row_tiled_q4_0_f32;
        case HTP_TYPE_Q4_1: return hvx_dequantize_row_tiled_q4_1_f32;
        case HTP_TYPE_Q6_K: return hvx_dequantize_row_tiled_q6_k_f32;
        default:            return NULL;
    }
}

static inline uint8_t q35_dec_act_fmt_for_wtype(uint32_t wtype) {
    if (wtype == HTP_TYPE_F16) {
        return Q35_ACT_F16;
    }
    return htp_mm_weight_has_offset((int) wtype) ? Q35_ACT_Q8_1 : Q35_ACT_Q8_0;
}

static inline bool q35_dec_wt_supported(const q35_wt_desc * d, size_t max_tile_row) {
    if ((d->flags & Q35_BUF_TILED) == 0u || q35_dec_resolve_vec_dot(d->type) == NULL) {
        return false;
    }
    const size_t n_k_tiles        = (size_t) (d->ne0 >> q35_type_get_tile_k_shift((int) d->type));
    const size_t tile_row_aligned = n_k_tiles * (size_t) q35_type_get_tile_padded_size((int) d->type);
    return tile_row_aligned > 0u && tile_row_aligned <= max_tile_row;
}

static inline bool q35_dec_act_fmts_fit_two(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint8_t f0 = q35_dec_act_fmt_for_wtype(t0);
    const uint8_t f[3] = {
        q35_dec_act_fmt_for_wtype(t1),
        q35_dec_act_fmt_for_wtype(t2),
        q35_dec_act_fmt_for_wtype(t3),
    };
    uint8_t aux = f0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (f[i] != f0) {
            if (aux == f0) {
                aux = f[i];
            } else if (f[i] != aux) {
                return false;
            }
        }
    }
    return true;
}

static inline bool q35_dec_f32_span_ok(const q35_wt_desc * first, const q35_wt_desc * last) {
    if (first->slab_idx != last->slab_idx || last->off < first->off) {
        return false;
    }
    const uint64_t span = (last->off - first->off) + (uint64_t) last->size;
    return span <= 163840ull;
}

static void q35_dec_quant_128_q8_0(const __fp16 * restrict x_blk, uint8_t * restrict dst_base, uint32_t blk_idx) {
    quantize_block_f16_q8_0_tiled(x_blk, dst_base + (size_t) blk_idx * 4u * 1152u);
}

static void q35_dec_quant_128_q8_1(const __fp16 * restrict x_blk, uint8_t * restrict dst_base, uint32_t blk_idx) {
    quantize_block_f16_q8_1_tiled(x_blk, dst_base + (size_t) blk_idx * 4u * 1280u);
}

static void q35_dec_quant_128_f16(const __fp16 * restrict x_blk, uint8_t * restrict dst_base, uint32_t blk_idx) {
    quantize_block_f16_f16_tiled(x_blk, dst_base + (size_t) blk_idx * 4u * 2048u);
}

static inline q35_dec_quant_128_fn_t q35_dec_resolve_quant_128(uint8_t act_fmt) {
    if (act_fmt == Q35_ACT_Q8_0) {
        return q35_dec_quant_128_q8_0;
    }
    if (act_fmt == Q35_ACT_Q8_1) {
        return q35_dec_quant_128_q8_1;
    }
    return q35_dec_quant_128_f16;
}

static inline uint32_t q35_dec_choose_npf(size_t slot_bytes, size_t w_avail) {
    uint32_t np = (slot_bytes <= 96u * 1024u) ? 8u : 4u;
    while (np > 1u && (size_t) np * slot_bytes > w_avail) {
        np >>= 1;
    }
    return np;
}

static inline void q35_dec_init_mat(
        q35_dec_mat_t *     m,
        const uint64_t *    weights_addrs,
        const q35_wt_desc * d,
        size_t              avail_scratch) {
    m->w_addr            = (uint64_t) (weights_addrs[d->slab_idx] + d->off);
    m->vec_dot           = (void *) q35_dec_resolve_vec_dot(d->type);
    m->k                 = d->ne0;
    m->n                 = d->ne1;
    m->n_k_tiles         = d->ne0 >> q35_type_get_tile_k_shift((int) d->type);
    m->tile_size         = q35_type_get_tile_size((int) d->type);
    m->aligned_tile_size = q35_type_get_tile_padded_size((int) d->type);
    if ((m->n_k_tiles & 1u) == 0u) {
        if (d->type == HTP_TYPE_Q4_0) {
            m->vec_dot           = (void *) tiled_vec_dot_q4_0_32x1_packed;
            m->aligned_tile_size = m->tile_size;
        } else if (d->type == HTP_TYPE_Q8_0) {
            m->vec_dot           = (void *) tiled_vec_dot_q8_0_32x1_packed;
            m->aligned_tile_size = m->tile_size;
        } else if (d->type == HTP_TYPE_Q6_K) {
            m->vec_dot           = (void *) tiled_vec_dot_q6_k_32x1_packed;
            m->aligned_tile_size = m->tile_size;
        }
    }
    m->tile_row_stride   = m->n_k_tiles * m->tile_size;
    m->tile_row_aligned  = m->n_k_tiles * m->aligned_tile_size;
    m->act_fmt           = q35_dec_act_fmt_for_wtype(d->type);
    m->quant_128         = q35_dec_resolve_quant_128(m->act_fmt);
    m->n_prefetch        = q35_dec_choose_npf(m->tile_row_aligned, avail_scratch);
}

static void q35_decode_t1_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
static void q35_decode_t1_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
static void q35_layer31_crop_tail_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);
static void q35_layer31_crop_tail_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data);

void q35_decode_plan_init(
        q35_decode_plan *        plan,
        struct htp_context *     ctx,
        const q35_weight_dir *   dir,
        const uint64_t *         weights_addrs,
        const q35_state_layout * sl) {
    memset(plan, 0, sizeof(*plan));
    plan->kv_is_q8         = (sl->kv_type == HTP_TYPE_Q8_0);
    plan->decode_t1_worker = plan->kv_is_q8 ? q35_decode_t1_q8_worker : q35_decode_t1_f16_worker;
    plan->crop_tail_worker = plan->kv_is_q8 ? q35_layer31_crop_tail_q8_worker : q35_layer31_crop_tail_f16_worker;

    if (ctx->n_hvx != Q35_N_HVX || ctx->vtcm_size < 4u * 1024u * 1024u) {
        return;
    }
    const size_t fixed_bytes          = 128u + 128u + 128u + 256u + 8192u + 8192u + 163840u + 163840u + 589824u + 163840u + 65536u;
    const size_t remain_bytes         = (ctx->vtcm_size > fixed_bytes) ? (ctx->vtcm_size - fixed_bytes) : 0u;
    const size_t worker_scratch_bytes = hex_align_down(remain_bytes >> 3, 128u);
    if (worker_scratch_bytes < 256u * 1024u) {
        return;
    }
    plan->worker_scratch_bytes = worker_scratch_bytes;

    plan->tok_dequant = q35_dec_resolve_tok_dequant(dir->tok_embd.type);
    if (plan->tok_dequant == NULL) {
        return;
    }
    plan->tok_tile_k      = q35_type_get_tile_k((int) dir->tok_embd.type);
    plan->tok_n_k_tiles   = Q35_N_EMBD >> q35_type_get_tile_k_shift((int) dir->tok_embd.type);
    plan->tok_tile_size   = q35_type_get_tile_size((int) dir->tok_embd.type);
    plan->tok_tile_stride = q35_type_get_tile_padded_size((int) dir->tok_embd.type);

    const q35_wt_desc * lm = dir->has_lm_head ? &dir->lm_head : &dir->tok_embd;
    if (!q35_dec_wt_supported(lm, worker_scratch_bytes)) {
        return;
    }
    const size_t logits_w_sz = (size_t) (Q35_N_VOCAB >> 3) * sizeof(float);
    const size_t w_lm_avail  = (worker_scratch_bytes > logits_w_sz) ? (worker_scratch_bytes - logits_w_sz) : 0u;
    q35_dec_init_mat(&plan->m_lm, weights_addrs, lm, w_lm_avail);

    for (uint32_t il = 0u; il < Q35_N_LAYER; ++il) {
        const q35_layer_weights * lw = &dir->layers[il];
        q35_dec_layer_plan *      lp = &plan->layers[il];
        lp->is_gdn = lw->is_gdn;

        if (!q35_dec_wt_supported(&lw->ffn_gate, worker_scratch_bytes) ||
            !q35_dec_wt_supported(&lw->ffn_up,   worker_scratch_bytes) ||
            !q35_dec_wt_supported(&lw->ffn_down, worker_scratch_bytes)) {
            return;
        }
        q35_dec_init_mat(&lp->m_gate, weights_addrs, &lw->ffn_gate, worker_scratch_bytes);
        q35_dec_init_mat(&lp->m_up,   weights_addrs, &lw->ffn_up,   worker_scratch_bytes);
        q35_dec_init_mat(&lp->m_down, weights_addrs, &lw->ffn_down, worker_scratch_bytes);

        if (lw->is_gdn) {
            if (!q35_dec_f32_span_ok(&lw->attn_norm, &lw->ssm_conv1d) ||
                lw->post_attn_norm.slab_idx != lw->attn_norm.slab_idx ||
                lw->ssm_dt_bias.slab_idx    != lw->attn_norm.slab_idx ||
                lw->ssm_a.slab_idx          != lw->attn_norm.slab_idx ||
                lw->ssm_norm.slab_idx       != lw->attn_norm.slab_idx ||
                !q35_dec_act_fmts_fit_two(lw->gdn_wqkv.type, lw->gdn_wz.type, lw->gdn_wbeta.type, lw->gdn_walpha.type) ||
                !q35_dec_wt_supported(&lw->gdn_wqkv,   worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->gdn_wz,     worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->gdn_wbeta,  worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->gdn_walpha, worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->ssm_out,    worker_scratch_bytes)) {
                return;
            }
            q35_dec_init_mat(&lp->m0,    weights_addrs, &lw->gdn_wqkv,   worker_scratch_bytes);
            q35_dec_init_mat(&lp->m1,    weights_addrs, &lw->gdn_wz,     worker_scratch_bytes);
            q35_dec_init_mat(&lp->m2,    weights_addrs, &lw->gdn_wbeta,  worker_scratch_bytes);
            q35_dec_init_mat(&lp->m3,    weights_addrs, &lw->gdn_walpha, worker_scratch_bytes);
            q35_dec_init_mat(&lp->m_out, weights_addrs, &lw->ssm_out,    worker_scratch_bytes);
        } else {
            if (!q35_dec_f32_span_ok(&lw->attn_norm, &lw->attn_k_norm) ||
                lw->post_attn_norm.slab_idx != lw->attn_norm.slab_idx ||
                lw->attn_q_norm.slab_idx    != lw->attn_norm.slab_idx ||
                !q35_dec_act_fmts_fit_two(lw->attn_wq.type, lw->attn_wg.type, lw->attn_wk.type, lw->attn_wv.type) ||
                !q35_dec_wt_supported(&lw->attn_wq, worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->attn_wg, worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->attn_wk, worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->attn_wv, worker_scratch_bytes) ||
                !q35_dec_wt_supported(&lw->attn_wo, worker_scratch_bytes)) {
                return;
            }
            q35_dec_init_mat(&lp->m0,    weights_addrs, &lw->attn_wq, worker_scratch_bytes);
            q35_dec_init_mat(&lp->m1,    weights_addrs, &lw->attn_wg, worker_scratch_bytes);
            q35_dec_init_mat(&lp->m2,    weights_addrs, &lw->attn_wk, worker_scratch_bytes);
            q35_dec_init_mat(&lp->m3,    weights_addrs, &lw->attn_wv, worker_scratch_bytes);
            q35_dec_init_mat(&lp->m_out, weights_addrs, &lw->attn_wo, worker_scratch_bytes);
        }
    }
    plan->can_run = true;
}

bool q35_decode_t1_can_run(const q35_step_env * env) {
    const q35_step_req * req = env->req;
    return env->dec_plan != NULL &&
           env->dec_plan->can_run &&
           req->n_tokens >= 1u &&
           req->n_tokens <= 4u &&
           req->n_outputs <= req->n_tokens;
}

// ============================================================================
// Pure-HVX Helper Micro-Kernels (0 scalar VTCM access, 0 in-loop spills)
// ============================================================================

static inline HVX_Vector q35_dec_splat_u32_local(uint32_t v) {
    __asm__ volatile("" : "+r"(v));
    return Q6_V_vsplat_R(v);
}

static inline HVX_Vector q35_dec_splat_f32_local(float f) {
    union {
        float    f;
        uint32_t u;
    } u = { f };
    return q35_dec_splat_u32_local(u.u);
}

// Compute RMSNorm scale for 2560-elem FP16 vector (40 HVX vectors, ~45 cycles)
static __attribute__((noinline)) HVX_Vector q35_dec_rms_scale_2560(const HVX_Vector * restrict vr) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p = Q6_W_vzero();
    #pragma unroll(4)
    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_Vector v = vr[i];
        sum_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v, v);
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
    const HVX_Vector v_one_sum = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum_qf    = Q6_V_vzero();
    #pragma unroll(4)
    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_VectorPair p  = Q6_Wsf_vmpy_VhfVhf(vr[i], v_one_sum);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif
    const HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) Q35_N_EMBD);
    const HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    const HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS));
    return hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
}

// Normalize 2560-elem vector and quantize into main (and optionally aux) tiled buffer
static inline void q35_dec_rms_norm_2560_and_quant_worker_impl(
        const __fp16 * restrict cur_h,
        const float * restrict  w_norm,
        __fp16 * restrict       norm_h,
        uint8_t * restrict      act_main,
        q35_dec_quant_128_fn_t  q_main,
        uint8_t * restrict      act_aux,
        q35_dec_quant_128_fn_t  q_aux,
        uint32_t                ith,
        const bool              do_aux) {
    const HVX_Vector * restrict vh_in  = (const HVX_Vector *) cur_h;
    const HVX_Vector * restrict vw     = (const HVX_Vector *) w_norm;
    HVX_Vector * restrict       vh_out = (HVX_Vector *) norm_h;

    const HVX_Vector scale_v = q35_dec_rms_scale_2560(vh_in);

    // 2560 / 128 = 20 blocks of 128 elements (2 FP16 vectors each, max 3 blocks/worker)
    for (uint32_t blk = ith; blk < 20u; blk += Q35_N_HVX) {
        const uint32_t v0 = blk << 1;
        #pragma unroll(2)
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t       vi = v0 + k;
            const HVX_VectorPair p  = hvx_vec_f16_to_f32(vh_in[vi]);
            const HVX_Vector     s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v));
            const HVX_Vector     s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v));
            const HVX_Vector     r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, vw[2u * vi + 0u]));
            const HVX_Vector     r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, vw[2u * vi + 1u]));
            vh_out[vi]              = q35_pack_f32_to_f16_clamped(r0, r1);
        }
        const __fp16 * x_blk = norm_h + (size_t) blk * 128u;
        q_main(x_blk, act_main, blk);
        if (do_aux) {
            q_aux(x_blk, act_aux, blk);
        }
    }
}

static __attribute__((noinline)) void q35_dec_rms_norm_2560_and_quant_single(
        const __fp16 * restrict cur_h,
        const float * restrict  w_norm,
        __fp16 * restrict       norm_h,
        uint8_t * restrict      act_main,
        q35_dec_quant_128_fn_t  q_main,
        uint32_t                ith) {
    q35_dec_rms_norm_2560_and_quant_worker_impl(cur_h, w_norm, norm_h, act_main, q_main, NULL, NULL, ith, false);
}

static __attribute__((noinline)) void q35_dec_rms_norm_2560_and_quant_dual(
        const __fp16 * restrict cur_h,
        const float * restrict  w_norm,
        __fp16 * restrict       norm_h,
        uint8_t * restrict      act_main,
        q35_dec_quant_128_fn_t  q_main,
        uint8_t * restrict      act_aux,
        q35_dec_quant_128_fn_t  q_aux,
        uint32_t                ith) {
    q35_dec_rms_norm_2560_and_quant_worker_impl(cur_h, w_norm, norm_h, act_main, q_main, act_aux, q_aux, ith, true);
}

static inline void q35_dec_rms_norm_2560_and_quant_worker(
        const __fp16 * restrict cur_h,
        const float * restrict  w_norm,
        __fp16 * restrict       norm_h,
        uint8_t * restrict      act_main,
        uint8_t                 fmt_main,
        uint8_t * restrict      act_aux,
        uint8_t                 fmt_aux,
        bool                    do_aux,
        uint32_t                ith) {
    if (do_aux) {
        q35_dec_rms_norm_2560_and_quant_dual(
            cur_h, w_norm, norm_h,
            act_main, q35_dec_resolve_quant_128(fmt_main),
            act_aux,  q35_dec_resolve_quant_128(fmt_aux), ith);
    } else {
        q35_dec_rms_norm_2560_and_quant_single(
            cur_h, w_norm, norm_h,
            act_main, q35_dec_resolve_quant_128(fmt_main), ith);
    }
}

typedef struct {
    const q35_dec_mat_t *    m;
    const uint8_t *          act_vtcm;
    uint8_t *                dst_vtcm;
    const uint8_t *          bias_vtcm;
    uint32_t                 dst_elem_bytes;
    hvx_tiled_store_row_fn_t store_row;
    uint32_t                 ct_start;
    uint32_t                 ct_end;
} q35_dec_gemv_job_t;

typedef struct {
    const q35_dec_mat_t * m;
    uint8_t *             pf_buf;
    uint32_t              ct_start;
    uint32_t              n_tiles;
    uint32_t              slot_bytes;
} q35_dec_next_pf_t;

static inline void q35_dec_make_job_mdev(
        q35_dec_gemv_job_t *     job,
        const q35_dec_mat_t *    m,
        const uint8_t *          act_vtcm,
        uint8_t *                dst_vtcm,
        const uint8_t *          bias_vtcm,
        uint32_t                 dst_elem_bytes,
        hvx_tiled_store_row_fn_t store_row,
        uint32_t                 ith,
        uint32_t                 rank,
        uint32_t                 npu_shift) {
    const uint32_t total_ct = (m->n + 31u) >> 5;
    const uint32_t rank_ct  = total_ct >> npu_shift;
    const uint32_t r_ct0    = rank * rank_ct;
    const uint32_t r_ct1    = r_ct0 + rank_ct;
    uint32_t       ct_start;
    uint32_t       ct_end;
    if (dst_elem_bytes == sizeof(__fp16) && (rank_ct & 1u) == 0u) {
        // Pair 64B FP16 tiles into 128B HVX lines so no two workers share a VTCM line
        const uint32_t n_pairs    = rank_ct >> 1;
        const uint32_t base_pairs = n_pairs >> 3;
        const uint32_t rem_pairs  = n_pairs & (Q35_N_HVX - 1u);
        const uint32_t p_start    = (ith < rem_pairs)
            ? (ith * (base_pairs + 1u))
            : (ith * base_pairs + rem_pairs);
        const uint32_t p_cnt      = base_pairs + ((ith < rem_pairs) ? 1u : 0u);
        ct_start = r_ct0 + (p_start << 1);
        ct_end   = ct_start + (p_cnt << 1);
    } else {
        const uint32_t ct_per_w = (rank_ct + Q35_N_HVX - 1u) >> 3;
        ct_start = r_ct0 + ith * ct_per_w;
        ct_end   = (ct_start + ct_per_w < r_ct1) ? (ct_start + ct_per_w) : r_ct1;
    }
    job->m              = m;
    job->act_vtcm       = act_vtcm;
    job->dst_vtcm       = dst_vtcm;
    job->bias_vtcm      = bias_vtcm;
    job->dst_elem_bytes = dst_elem_bytes;
    job->store_row      = store_row;
    job->ct_start       = (ct_start < r_ct1) ? ct_start : r_ct1;
    job->ct_end         = (ct_start < r_ct1) ? ct_end   : r_ct1;
}

static inline void q35_dec_make_job(
        q35_dec_gemv_job_t *     job,
        const q35_dec_mat_t *    m,
        const uint8_t *          act_vtcm,
        uint8_t *                dst_vtcm,
        const uint8_t *          bias_vtcm,
        uint32_t                 dst_elem_bytes,
        hvx_tiled_store_row_fn_t store_row,
        uint32_t                 ith) {
    q35_dec_make_job_mdev(job, m, act_vtcm, dst_vtcm, bias_vtcm, dst_elem_bytes, store_row, ith, 0u, 0u);
}

static inline void q35_dec_make_single_tile_job(
        q35_dec_gemv_job_t *     job,
        const q35_dec_mat_t *    m,
        const uint8_t *          act_vtcm,
        uint8_t *                dst_vtcm,
        uint32_t                 dst_elem_bytes,
        hvx_tiled_store_row_fn_t store_row) {
    job->m              = m;
    job->act_vtcm       = act_vtcm;
    job->dst_vtcm       = dst_vtcm;
    job->bias_vtcm      = NULL;
    job->dst_elem_bytes = dst_elem_bytes;
    job->store_row      = store_row;
    job->ct_start       = 0u;
    job->ct_end         = 1u;
}

static inline uint32_t q35_dec_prepare_next_pf_lim(
        q35_dec_next_pf_t *   pf,
        const q35_dec_mat_t * next_m,
        uint32_t              next_slot_bytes,
        uint8_t *             w_scratch,
        size_t                cur_used,
        size_t                next_avail,
        bool                  pf_high,
        uint32_t              ith,
        uint32_t              max_pre) {
    const uint32_t total_ct = (next_m->n + 31u) >> 5;
    const uint32_t ct_per_w = (total_ct + Q35_N_HVX - 1u) >> 3;
    const uint32_t ct_start = ith * ct_per_w;
    const uint32_t ct_end   = (ct_start + ct_per_w < total_ct) ? (ct_start + ct_per_w) : total_ct;
    const uint32_t ct_cnt   = (ct_start < ct_end) ? (ct_end - ct_start) : 0u;

    uint32_t n_pf_next = q35_dec_choose_npf(next_slot_bytes, next_avail);
    if (n_pf_next > max_pre) {
        n_pf_next = max_pre;
    }

    uint32_t n_pre = 0u;
    if (ct_cnt > 0u && next_slot_bytes > 0u && next_avail > cur_used) {
        const size_t   rem = next_avail - cur_used;
        const uint32_t lim = (n_pf_next < ct_cnt) ? n_pf_next : ct_cnt;
        while (n_pre < lim && (size_t) (n_pre + 1u) * next_slot_bytes <= rem) {
            ++n_pre;
        }
    }

    pf->m          = next_m;
    pf->pf_buf     = pf_high ? (w_scratch + next_avail - (size_t) n_pre * next_slot_bytes) : w_scratch;
    pf->ct_start   = ct_start;
    pf->n_tiles    = n_pre;
    pf->slot_bytes = next_slot_bytes;
    return n_pre;
}

static inline uint32_t q35_dec_prepare_next_pf(
        q35_dec_next_pf_t *   pf,
        const q35_dec_mat_t * next_m,
        uint32_t              next_slot_bytes,
        uint8_t *             w_scratch,
        size_t                cur_used,
        size_t                next_avail,
        bool                  pf_high,
        uint32_t              ith) {
    return q35_dec_prepare_next_pf_lim(pf, next_m, next_slot_bytes, w_scratch, cur_used, next_avail, pf_high, ith, 8u);
}

static inline void q35_dec_push_next_pf(dma_queue * dma_q, const q35_dec_next_pf_t * pf) {
    if (!pf || pf->n_tiles == 0u) {
        return;
    }
    const q35_dec_mat_t * const nm = pf->m;
    for (uint32_t t = 0u; t < pf->n_tiles; ++t) {
        dma_queue_push(dma_q,
                       dma_make_data(pf->pf_buf + (size_t) t * pf->slot_bytes,
                                     nm->w_addr + (uint64_t) (pf->ct_start + t) * nm->tile_row_stride),
                       nm->aligned_tile_size, nm->tile_size, nm->tile_size, nm->n_k_tiles);
    }
}

// Zero-bubble chained GEMV worker loop across 1..N matrices in one continuous DMA FIFO.
// use_high selects whether this stage's ring buffer sits at the high end or low end of w_spad,
// so incoming n_pre_in tiles and outgoing next_pf tiles sit at opposite ends (zero overlap).
static __attribute__((noinline)) void q35_dec_gemv_tiles_chain(
        dma_queue *                 dma_q,
        const q35_dec_gemv_job_t *  jobs,
        uint32_t                    n_jobs,
        uint8_t * restrict          w_spad,
        size_t                      w_avail,
        uint32_t                    ith,
        uint32_t                    n_pre_in,
        bool                        use_high,
        uint8_t *                   pf_dst,
        dma_addr_t                  pf_src,
        uint32_t                    pf_bytes,
        const q35_dec_next_pf_t *   next_pf) {
    uint32_t slot_bytes = 0u;
    for (uint32_t j = 0u; j < n_jobs; ++j) {
        if (jobs[j].m->tile_row_aligned > slot_bytes) {
            slot_bytes = jobs[j].m->tile_row_aligned;
        }
    }

    uint32_t n_pf = q35_dec_choose_npf(slot_bytes, w_avail);
    if (n_pf < n_pre_in) {
        n_pf = n_pre_in;
    }

    const bool do_pf_f32     = (pf_bytes > 0u && ith == 0u);
    bool       pf_f32_pushed = false;
    bool       next_pushed   = false;

    uint32_t push_j  = 0u;
    uint32_t push_ct = (n_jobs > 0u) ? (jobs[0].ct_start + n_pre_in) : 0u;
    while (push_j < n_jobs && push_ct >= jobs[push_j].ct_end) {
        ++push_j;
        if (push_j < n_jobs) {
            push_ct = jobs[push_j].ct_start;
        }
    }

    for (uint32_t d = 0u; d < n_pf - n_pre_in && push_j < n_jobs; ++d) {
        const q35_dec_mat_t * const pm       = jobs[push_j].m;
        uint8_t * const             slot_ptr = use_high
            ? (w_spad + w_avail - (size_t) (n_pre_in + 1u + d) * slot_bytes)
            : (w_spad + (size_t) (n_pre_in + d) * slot_bytes);
        dma_queue_push(dma_q,
                       dma_make_data(slot_ptr,
                                     pm->w_addr + (uint64_t) push_ct * pm->tile_row_stride),
                       pm->aligned_tile_size, pm->tile_size, pm->tile_size, pm->n_k_tiles);
        ++push_ct;
        while (push_j < n_jobs && push_ct >= jobs[push_j].ct_end) {
            ++push_j;
            if (push_j < n_jobs) {
                push_ct = jobs[push_j].ct_start;
            }
        }
    }

    if (push_j == n_jobs) {
        if (do_pf_f32 && !pf_f32_pushed) {
            dma_queue_push(dma_q, dma_make_data(pf_dst, pf_src), pf_bytes, pf_bytes, pf_bytes, 1u);
            pf_f32_pushed = true;
        }
        if (next_pf && !next_pushed && next_pf->n_tiles > 0u) {
            q35_dec_push_next_pf(dma_q, next_pf);
            next_pushed = true;
        }
    }

    for (uint32_t j = 0u; j < n_jobs; ++j) {
        const q35_dec_mat_t * const    jm         = jobs[j].m;
        const q35_vec_dot_32x1_fn_t    vec_dot    = (q35_vec_dot_32x1_fn_t) jm->vec_dot;
        const uint32_t                 k          = jm->k;
        const uint32_t                 n          = jm->n;
        const uint8_t * const          act_vtcm   = jobs[j].act_vtcm;
        uint8_t * const                dst_vtcm   = jobs[j].dst_vtcm;
        const uint8_t * const          bias_vtcm  = jobs[j].bias_vtcm;
        const uint32_t                 elem_bytes = jobs[j].dst_elem_bytes;
        const hvx_tiled_store_row_fn_t store_row  = jobs[j].store_row;
        const uint32_t                 ct_end     = jobs[j].ct_end;

        if (bias_vtcm != NULL) {
            for (uint32_t ct = jobs[j].ct_start; ct < ct_end; ++ct) {
                const uint8_t * w_tile     = (const uint8_t *) dma_queue_pop(dma_q).dst;
                const uint32_t  row0       = ct << 5;
                const uint32_t  valid_rows = (n - row0 < 32u) ? (n - row0) : 32u;
                const size_t    dst_off    = (size_t) row0 * elem_bytes;

                htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ct);
                vec_dot(k, dst_vtcm + dst_off, w_tile, act_vtcm, valid_rows, bias_vtcm + dst_off, store_row);
                htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ct);

                if (push_j < n_jobs) {
                    const q35_dec_mat_t * const pm = jobs[push_j].m;
                    dma_queue_push(dma_q,
                                   dma_make_data(w_tile, pm->w_addr + (uint64_t) push_ct * pm->tile_row_stride),
                                   pm->aligned_tile_size, pm->tile_size, pm->tile_size, pm->n_k_tiles);
                    ++push_ct;
                    while (push_j < n_jobs && push_ct >= jobs[push_j].ct_end) {
                        ++push_j;
                        if (push_j < n_jobs) {
                            push_ct = jobs[push_j].ct_start;
                        }
                    }
                    if (push_j == n_jobs) {
                        if (do_pf_f32 && !pf_f32_pushed) {
                            dma_queue_push(dma_q, dma_make_data(pf_dst, pf_src), pf_bytes, pf_bytes, pf_bytes, 1u);
                            pf_f32_pushed = true;
                        }
                        if (next_pf && !next_pushed && next_pf->n_tiles > 0u) {
                            q35_dec_push_next_pf(dma_q, next_pf);
                            next_pushed = true;
                        }
                    }
                }
            }
        } else {
            for (uint32_t ct = jobs[j].ct_start; ct < ct_end; ++ct) {
                const uint8_t * w_tile     = (const uint8_t *) dma_queue_pop(dma_q).dst;
                const uint32_t  row0       = ct << 5;
                const uint32_t  valid_rows = (n - row0 < 32u) ? (n - row0) : 32u;
                const size_t    dst_off    = (size_t) row0 * elem_bytes;

                htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ct);
                vec_dot(k, dst_vtcm + dst_off, w_tile, act_vtcm, valid_rows, NULL, store_row);
                htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ct);

                if (push_j < n_jobs) {
                    const q35_dec_mat_t * const pm = jobs[push_j].m;
                    dma_queue_push(dma_q,
                                   dma_make_data(w_tile, pm->w_addr + (uint64_t) push_ct * pm->tile_row_stride),
                                   pm->aligned_tile_size, pm->tile_size, pm->tile_size, pm->n_k_tiles);
                    ++push_ct;
                    while (push_j < n_jobs && push_ct >= jobs[push_j].ct_end) {
                        ++push_j;
                        if (push_j < n_jobs) {
                            push_ct = jobs[push_j].ct_start;
                        }
                    }
                    if (push_j == n_jobs) {
                        if (do_pf_f32 && !pf_f32_pushed) {
                            dma_queue_push(dma_q, dma_make_data(pf_dst, pf_src), pf_bytes, pf_bytes, pf_bytes, 1u);
                            pf_f32_pushed = true;
                        }
                        if (next_pf && !next_pushed && next_pf->n_tiles > 0u) {
                            q35_dec_push_next_pf(dma_q, next_pf);
                            next_pushed = true;
                        }
                    }
                }
            }
        }
    }

    if (pf_f32_pushed) {
        dma_queue_pop(dma_q);
    }
}

// ============================================================================
// GDN Decode Helpers (Conv1D + SiLU + L2Norm + Gates + Recurrent + Norm/SwiGLU)
// ============================================================================

static __attribute__((noinline)) void q35_dec_gdn_scalar_gates_1tok(
        const HVX_Vector * restrict v_beta_raw_f32,
        const HVX_Vector * restrict v_alpha_raw_f32,
        const HVX_Vector * restrict v_dt_bias,
        const HVX_Vector * restrict v_ssm_a,
        HVX_Vector * restrict       v_beta_out,
        HVX_Vector * restrict       v_gate_out) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    const HVX_Vector twenty  = hvx_vec_splat_f32(20.0f);

    v_beta_out[0] = hvx_vec_fast_sigmoid_f32_guard(v_beta_raw_f32[0], one, max_exp, min_exp);

    const HVX_Vector     x         = hvx_vec_add_f32_f32(v_alpha_raw_f32[0], v_dt_bias[0]);
    const HVX_VectorPred pred_gt20 = Q6_Q_vcmp_gt_VsfVsf(x, twenty);
    const HVX_Vector     expx      = hvx_vec_exp_f32(x);
    const HVX_Vector     logv      = hvx_vec_log_f32(hvx_vec_add_f32_f32(one, expx));
    const HVX_Vector     sp        = Q6_V_vmux_QVV(pred_gt20, x, logv);
    v_gate_out[0]                  = hvx_vec_mul_f32_f32(sp, v_ssm_a[0]);
}

static __attribute__((noinline)) void q35_dec_gdn_conv1d_silu_l2norm128_head_f16(
        const HVX_Vector * restrict x0_f16,
        const HVX_Vector * restrict x1_f16,
        const HVX_Vector * restrict x2_f16,
        const HVX_Vector * restrict x3_f16,
        const HVX_Vector * restrict w0_f32,
        const HVX_Vector * restrict w1_f32,
        const HVX_Vector * restrict w2_f32,
        const HVX_Vector * restrict w3_f32,
        HVX_Vector * restrict       y_out_f16) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    HVX_Vector s0, s1;
    {
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(x0_f16[0]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(x1_f16[0]);
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(x2_f16[0]);
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(x3_f16[0]);

        const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), w0_f32[0]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), w1_f32[0]));
        const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), w2_f32[0]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), w3_f32[0]));
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0));

        const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), w0_f32[1]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), w1_f32[1]));
        const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), w2_f32[1]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), w3_f32[1]));
        const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1));

        const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(y0, y1, one, max_exp, min_exp);
        s0 = hvx_vec_mul_f32_f32(y0, Q6_V_lo_W(sig01));
        s1 = hvx_vec_mul_f32_f32(y1, Q6_V_hi_W(sig01));
    }
    __asm__ volatile("" : "+v"(s0), "+v"(s1));

    HVX_Vector s2, s3;
    {
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(x0_f16[1]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(x1_f16[1]);
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(x2_f16[1]);
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(x3_f16[1]);

        const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), w0_f32[2]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), w1_f32[2]));
        const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), w2_f32[2]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), w3_f32[2]));
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0));

        const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), w0_f32[3]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), w1_f32[3]));
        const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), w2_f32[3]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), w3_f32[3]));
        const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1));

        const HVX_VectorPair sig23 = hvx_vec_fast_sigmoid_f32_guard_pair(y0, y1, one, max_exp, min_exp);
        s2 = hvx_vec_mul_f32_f32(y0, Q6_V_lo_W(sig23));
        s3 = hvx_vec_mul_f32_f32(y1, Q6_V_hi_W(sig23));
    }
    __asm__ volatile("" : "+v"(s2), "+v"(s3));

    HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(s0, s0),
        Q6_Vqf32_vmpy_VsfVsf(s1, s1));
    sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(
        sum_v,
        Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(s2, s2),
            Q6_Vqf32_vmpy_VsfVsf(s3, s3)));

    const HVX_Vector eps_sq  = q35_dec_splat_f32_local(Q35_RMS_EPS * Q35_RMS_EPS);
    const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
    const HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps_sq));

    const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, scale_v));
    const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, scale_v));
    const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, scale_v));
    const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, scale_v));

    y_out_f16[0] = hvx_vec_f32_to_f16(o0, o1);
    y_out_f16[1] = hvx_vec_f32_to_f16(o2, o3);
}

static __attribute__((noinline)) void q35_dec_gdn_conv1d_silu_f16(
        const HVX_Vector * restrict x0_f16,
        const HVX_Vector * restrict x1_f16,
        const HVX_Vector * restrict x2_f16,
        const HVX_Vector * restrict x3_f16,
        const HVX_Vector * restrict w0_f32,
        const HVX_Vector * restrict w1_f32,
        const HVX_Vector * restrict w2_f32,
        const HVX_Vector * restrict w3_f32,
        HVX_Vector * restrict       y_out_f16,
        uint32_t                    nvec_f16) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    for (uint32_t v = 0u; v < nvec_f16; ++v) {
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(x0_f16[v]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(x1_f16[v]);
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(x2_f16[v]);
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(x3_f16[v]);

        const HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), w0_f32[2u * v + 0u]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), w1_f32[2u * v + 0u]));
        const HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), w2_f32[2u * v + 0u]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), w3_f32[2u * v + 0u]));
        const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0));

        const HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), w0_f32[2u * v + 1u]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), w1_f32[2u * v + 1u]));
        const HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), w2_f32[2u * v + 1u]),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), w3_f32[2u * v + 1u]));
        const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1));

        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f32_guard_pair(y0, y1, one, max_exp, min_exp);
        const HVX_Vector     o0  = hvx_vec_mul_f32_f32(y0, Q6_V_lo_W(sig));
        const HVX_Vector     o1  = hvx_vec_mul_f32_f32(y1, Q6_V_hi_W(sig));

        y_out_f16[v] = hvx_vec_f32_to_f16(o0, o1);
    }
}

static __attribute__((noinline)) void q35_dec_gdn_step_head_f16(
        __fp16 * restrict       s_work,
        __fp16 * restrict       attn_out,
        const __fp16 * restrict q_t,
        const __fp16 * restrict k_t,
        const __fp16 * restrict v_t,
        uint32_t                g_bits,
        uint32_t                beta_bits) {
    const HVX_Vector vgate  = hvx_vec_exp_f32(Q6_V_vsplat_R((int32_t) g_bits));
    const HVX_Vector vbeta  = Q6_V_vsplat_R((int32_t) beta_bits);
    const HVX_Vector vscale = hvx_vec_splat_f32(Q35_GDN_SCALE);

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

    const HVX_VectorPair pk0 = hvx_vec_f16_to_f32_shuff(k0);
    const HVX_VectorPair pk1 = hvx_vec_f16_to_f32_shuff(k1);
    const HVX_Vector kf0     = Q6_V_lo_W(pk0);
    const HVX_Vector kf1     = Q6_V_hi_W(pk0);
    const HVX_Vector kf2     = Q6_V_lo_W(pk1);
    const HVX_Vector kf3     = Q6_V_hi_W(pk1);

    const HVX_Vector     max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector     min_f16 = hvx_vec_splat_f32(-65504.0f);
    const HVX_VectorPred q16     = Q6_Q_vsetq_R(16);
    const HVX_VectorPred q32     = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64     = Q6_Q_vsetq_R(64);

    HVX_Vector * rows = (HVX_Vector *) s_work;

    #pragma clang loop unroll(disable)
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const HVX_VectorPair pv = hvx_vec_f16_to_f32(vv_in[blk >> 1]);
        HVX_Vector vv_cur       = (blk & 1u) ? Q6_V_hi_W(pv) : Q6_V_lo_W(pv);

        #pragma clang loop unroll(disable)
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            const uint32_t j = (blk << 5) + (sub << 2);

            HVX_VectorPair pk_0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[0], k0), rows[1], k1);
            HVX_VectorPair pk_1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[2], k0), rows[3], k1);
            HVX_VectorPair pk_2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[4], k0), rows[5], k1);
            HVX_VectorPair pk_3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[6], k0), rows[7], k1);

            HVX_Vector_x4 acck = { .v = {
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pk_0), Q6_V_hi_W(pk_0)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pk_1), Q6_V_hi_W(pk_1)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pk_2), Q6_V_hi_W(pk_2)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pk_3), Q6_V_hi_W(pk_3)),
            } };
            const HVX_Vector vsk = hvx_vec_reduce_sum_f32x4(acck);

            HVX_VectorPair pq_0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[0], q0), rows[1], q1);
            HVX_VectorPair pq_1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[2], q0), rows[3], q1);
            HVX_VectorPair pq_2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[4], q0), rows[5], q1);
            HVX_VectorPair pq_3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(rows[6], q0), rows[7], q1);

            HVX_Vector_x4 accq = { .v = {
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pq_0), Q6_V_hi_W(pq_0)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pq_1), Q6_V_hi_W(pq_1)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pq_2), Q6_V_hi_W(pq_2)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pq_3), Q6_V_hi_W(pq_3)),
            } };
            const HVX_Vector vsq = hvx_vec_reduce_sum_f32x4(accq);

            const HVX_Vector vdelta = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vv_cur, Q6_Vsf_vmpy_VsfVsf(vgate, vsk)), vbeta);
            const HVX_Vector vattn  = Q6_Vsf_vmpy_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vgate, vsq), Q6_Vsf_vmpy_VsfVsf(vdelta, vkq)), vscale);
            hvx_vec_store_u(attn_out + j, 4u * sizeof(__fp16), hvx_vec_f32_to_f16(vattn, vattn));
            vv_cur = Q6_V_vror_VR(vv_cur, 16);

            const HVX_Vector     d8     = Q6_V_vmux_QVV(q16, vdelta, Q6_V_vror_VR(vdelta, 112));
            const HVX_Vector     d16    = Q6_V_vmux_QVV(q32, d8,     Q6_V_vror_VR(d8,     96));
            const HVX_Vector     d32    = Q6_V_vmux_QVV(q64, d16,    Q6_V_vror_VR(d16,    64));
            const HVX_VectorPair d02_13 = Q6_W_vdeal_VVR(d32, d32, -4);
            const HVX_VectorPair p02    = Q6_W_vdeal_VVR(Q6_V_lo_W(d02_13), Q6_V_lo_W(d02_13), -4);
            const HVX_VectorPair p13    = Q6_W_vdeal_VVR(Q6_V_hi_W(d02_13), Q6_V_hi_W(d02_13), -4);
            const HVX_Vector     sc0    = Q6_V_lo_W(p02);
            const HVX_Vector     sc1    = Q6_V_lo_W(p13);
            const HVX_Vector     sc2    = Q6_V_hi_W(p02);
            const HVX_Vector     sc3    = Q6_V_hi_W(p13);

            #define Q35_GDN_UPD_ROW(idx, sc)                                                                                    \
                do {                                                                                                            \
                    const HVX_VectorPair pa = hvx_vec_f16_to_f32_shuff(rows[(idx) * 2u + 0u]);                                  \
                    HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pa), vgate), Q6_Vsf_vmpy_VsfVsf(kf0, sc));  \
                    HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pa), vgate), Q6_Vsf_vmpy_VsfVsf(kf1, sc));  \
                    o0 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o0));                                          \
                    o1 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o1));                                          \
                    rows[(idx) * 2u + 0u] = hvx_vec_f32_to_f16_shuff(o0, o1);                                                   \
                    const HVX_VectorPair pb = hvx_vec_f16_to_f32_shuff(rows[(idx) * 2u + 1u]);                                  \
                    HVX_Vector o2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pb), vgate), Q6_Vsf_vmpy_VsfVsf(kf2, sc));  \
                    HVX_Vector o3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pb), vgate), Q6_Vsf_vmpy_VsfVsf(kf3, sc));  \
                    o2 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o2));                                          \
                    o3 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, o3));                                          \
                    rows[(idx) * 2u + 1u] = hvx_vec_f32_to_f16_shuff(o2, o3);                                                   \
                } while (0)

            Q35_GDN_UPD_ROW(0u, sc0);
            Q35_GDN_UPD_ROW(1u, sc1);
            Q35_GDN_UPD_ROW(2u, sc2);
            Q35_GDN_UPD_ROW(3u, sc3);

            #undef Q35_GDN_UPD_ROW
            rows += 8u;
        }
    }
}

// RMSNorm_128(gdn_out, ssm_norm) * SiLU(z) -> 128 FP16s (2 HVX vectors)
static __attribute__((noinline)) void q35_dec_gdn_norm128_swiglu_head(
        const HVX_Vector * restrict gdn_out_f16,
        const HVX_Vector * restrict z_f16,
        const HVX_Vector * restrict w_snorm_f32,
        HVX_Vector * restrict       dst_f16) {
    const HVX_Vector v0 = gdn_out_f16[0];
    const HVX_Vector v1 = gdn_out_f16[1];

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p = Q6_Wsf_vmpy_VhfVhf(v0, v0);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v1, v1);
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
    const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);
    const HVX_VectorPair p0s = Q6_Wsf_vmpy_VhfVhf(v0, v_one);
    const HVX_VectorPair p1s = Q6_Wsf_vmpy_VhfVhf(v1, v_one);
    HVX_Vector sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0s), Q6_V_lo_W(p0s)),
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0s), Q6_V_hi_W(p0s)));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
        sum_qf,
        Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1s), Q6_V_lo_W(p1s)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1s), Q6_V_hi_W(p1s))));
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif

    const HVX_Vector mean_v  = Q6_Vqf32_vmpy_VsfVsf(sum_v, hvx_vec_splat_f32(1.0f / 128.0f));
    const HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS))));

    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    // First 64 elements
    {
        const HVX_VectorPair px  = hvx_vec_f16_to_f32(v0);
        const HVX_VectorPair pz  = hvx_vec_f16_to_f32(z_f16[0]);
        const HVX_Vector     n0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(px), scale_v)), w_snorm_f32[0]));
        const HVX_Vector     n1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(px), scale_v)), w_snorm_f32[1]));
        const HVX_Vector     z0  = Q6_V_lo_W(pz);
        const HVX_Vector     z1  = Q6_V_hi_W(pz);
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f32_guard_pair(z0, z1, one, max_exp, min_exp);
        const HVX_Vector     o0  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(z0, Q6_V_lo_W(sig)), n0);
        const HVX_Vector     o1  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(z1, Q6_V_hi_W(sig)), n1);
        dst_f16[0]               = q35_pack_f32_to_f16_clamped(o0, o1);
    }

    // Second 64 elements
    {
        const HVX_VectorPair px  = hvx_vec_f16_to_f32(v1);
        const HVX_VectorPair pz  = hvx_vec_f16_to_f32(z_f16[1]);
        const HVX_Vector     n2  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(px), scale_v)), w_snorm_f32[2]));
        const HVX_Vector     n3  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(px), scale_v)), w_snorm_f32[3]));
        const HVX_Vector     z2  = Q6_V_lo_W(pz);
        const HVX_Vector     z3  = Q6_V_hi_W(pz);
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f32_guard_pair(z2, z3, one, max_exp, min_exp);
        const HVX_Vector     o2  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(z2, Q6_V_lo_W(sig)), n2);
        const HVX_Vector     o3  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(z3, Q6_V_hi_W(sig)), n3);
        dst_f16[1]               = q35_pack_f32_to_f16_clamped(o2, o3);
    }
}

// ============================================================================
// Full-Attention Decode Helpers (Norm256 + RoPE64, FA T_q=1, SigGLU)
// ============================================================================

static __attribute__((noinline)) void q35_dec_rope_sincos_compute(
        HVX_Vector * restrict cs_dst,
        uint32_t              pos_id,
        const float *         theta_powers) {
    const HVX_Vector v_pos          = hvx_vec_splat_f32((float) pos_id);
    const HVX_Vector v_theta_powers = hvx_vmemu(theta_powers);
    const HVX_Vector v_theta        = hvx_vec_mul_f32_f32(v_pos, v_theta_powers);
    HVX_Vector       vcos;
    HVX_Vector       vsin;
    hvx_vec_sincos_f32(v_theta, &vcos, &vsin);
    cs_dst[0] = vcos;
    cs_dst[1] = vsin;
}

static __attribute__((noinline)) void q35_dec_norm256_rope64_inplace(
        HVX_Vector * restrict       row_f16,
        const HVX_Vector * restrict vw,
        const HVX_Vector * restrict v_cs) {
    const HVX_Vector v0 = row_f16[0];
    const HVX_Vector v1 = row_f16[1];
    const HVX_Vector v2 = row_f16[2];
    const HVX_Vector v3 = row_f16[3];

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p = Q6_Wsf_vmpy_VhfVhf(v0, v0);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v1, v1);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v2, v2);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v3, v3);
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum_qf    = Q6_V_vzero();
    for (uint32_t i = 0u; i < 4u; ++i) {
        const HVX_VectorPair p  = Q6_Wsf_vmpy_VhfVhf(row_f16[i], v_one_f16);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif

    const HVX_Vector mean_v  = Q6_Vqf32_vmpy_VsfVsf(sum_v, hvx_vec_splat_f32(1.0f / (float) Q35_ATTN_D_HEAD));
    const HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS))));

    // Elements 0..63: RMSNorm + NeoX RoPE (n_rot = 64)
    {
        const HVX_VectorPair p0    = hvx_vec_f16_to_f32(v0);
        const HVX_Vector     n0    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), scale_v)), vw[0]));
        const HVX_Vector     n1    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), scale_v)), vw[1]));
        const HVX_Vector     vcos  = v_cs[0];
        const HVX_Vector     vsin  = v_cs[1];
        const HVX_Vector     vx0_c = Q6_Vqf32_vmpy_VsfVsf(n0, vcos);
        const HVX_Vector     vx0_s = Q6_Vqf32_vmpy_VsfVsf(n0, vsin);
        const HVX_Vector     vx1_c = Q6_Vqf32_vmpy_VsfVsf(n1, vcos);
        const HVX_Vector     vx1_s = Q6_Vqf32_vmpy_VsfVsf(n1, vsin);
        const HVX_Vector     o0    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s));
        const HVX_Vector     o1    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c));
        row_f16[0]                 = q35_pack_f32_to_f16_clamped(o0, o1);
    }

    // Elements 64..255: RMSNorm only
    {
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(v1);
        const HVX_Vector     n2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), scale_v)), vw[2]));
        const HVX_Vector     n3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), scale_v)), vw[3]));
        row_f16[1]              = q35_pack_f32_to_f16_clamped(n2, n3);
    }
    {
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(v2);
        const HVX_Vector     n4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), scale_v)), vw[4]));
        const HVX_Vector     n5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), scale_v)), vw[5]));
        row_f16[2]              = q35_pack_f32_to_f16_clamped(n4, n5);
    }
    {
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(v3);
        const HVX_Vector     n6 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), scale_v)), vw[6]));
        const HVX_Vector     n7 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), scale_v)), vw[7]));
        row_f16[3]              = q35_pack_f32_to_f16_clamped(n6, n7);
    }
}

// Quantize 1 Q head (256 FP16) -> 2 int8 vectors + 1 F32 scale vector (8 scales * Q35_ATTN_SCALE repeated 4x)
static __attribute__((noinline)) void q35_dec_quant_q_to_q8_256(
        const HVX_Vector * restrict q_f16,
        HVX_Vector * restrict       q_qs_out,
        HVX_Vector * restrict       q_d_4x_out) {
    const HVX_Vector     inv127_hf = Q6_Vh_vsplat_R(0x2008);
    const HVX_VectorPred q2        = Q6_Q_vsetq_R(2);
    const HVX_VectorPred q4        = Q6_Q_vsetq_R(4);
    const HVX_VectorPred q8        = Q6_Q_vsetq_R(8);

    HVX_Vector s03, s47;
    {
        const HVX_Vector vx01    = q_f16[0];
        const HVX_Vector vx23    = q_f16[1];
        const HVX_Vector vmax01  = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx01));
        const HVX_Vector vmax23  = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx23));
        const HVX_Vector vd01    = hvx_vec_mul_f16_f16(vmax01, inv127_hf);
        const HVX_Vector vd23    = hvx_vec_mul_f16_f16(vmax23, inv127_hf);
        const HVX_Vector q01_i16 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, hvx_vec_inverse_f16(vd01)));
        const HVX_Vector q23_i16 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, hvx_vec_inverse_f16(vd23)));
        q_qs_out[0]              = Q6_Vb_vpack_VhVh_sat(q23_i16, q01_i16);
        const HVX_Vector s01     = Q6_V_vmux_QVV(q2, vd01, Q6_V_vror_VR(vd01, 62));
        const HVX_Vector s23     = Q6_V_vmux_QVV(q2, vd23, Q6_V_vror_VR(vd23, 62));
        s03                      = Q6_V_vmux_QVV(q4, s01, Q6_V_vror_VR(s23, 124));
    }
    {
        const HVX_Vector vx45    = q_f16[2];
        const HVX_Vector vx67    = q_f16[3];
        const HVX_Vector vmax45  = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx45));
        const HVX_Vector vmax67  = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx67));
        const HVX_Vector vd45    = hvx_vec_mul_f16_f16(vmax45, inv127_hf);
        const HVX_Vector vd67    = hvx_vec_mul_f16_f16(vmax67, inv127_hf);
        const HVX_Vector q45_i16 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx45, hvx_vec_inverse_f16(vd45)));
        const HVX_Vector q67_i16 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx67, hvx_vec_inverse_f16(vd67)));
        q_qs_out[1]              = Q6_Vb_vpack_VhVh_sat(q67_i16, q45_i16);
        const HVX_Vector s45     = Q6_V_vmux_QVV(q2, vd45, Q6_V_vror_VR(vd45, 62));
        const HVX_Vector s67     = Q6_V_vmux_QVV(q2, vd67, Q6_V_vror_VR(vd67, 62));
        s47                      = Q6_V_vmux_QVV(q4, s45, Q6_V_vror_VR(s67, 124));
    }
    const HVX_Vector s07    = Q6_V_vmux_QVV(q8, s03, Q6_V_vror_VR(s47, 120));
    const HVX_Vector d8_f32 = HVX_OP_MUL_F32(Q6_V_lo_W(hvx_vec_f16_to_f32(s07)), hvx_vec_splat_f32(Q35_ATTN_SCALE));
    const HVX_Vector d16    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), d8_f32, Q6_V_vror_VR(d8_f32, 96));
    *q_d_4x_out             = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), d16,    Q6_V_vror_VR(d16,    64));
}

// Native INT8 block-32 dot product for 4 KV tokens x 256 dims -> 32 int32s [tok0.b0..b7 .. tok3.b0..b7]
static inline HVX_Vector q35_dec_fa_q8_dot4_i32(
        const HVX_Vector * restrict k_qs,
        HVX_Vector                  q0,
        HVX_Vector                  q1) {
    const HVX_VectorPair p0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[1], q1), Q6_Vw_vrmpy_VbVb(k_qs[0], q0), -4);
    const HVX_Vector     t0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0));

    const HVX_VectorPair p1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[3], q1), Q6_Vw_vrmpy_VbVb(k_qs[2], q0), -4);
    const HVX_Vector     t1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1));

    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(t1, t0, -4);
    const HVX_Vector     t01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01));

    const HVX_VectorPair p2 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[5], q1), Q6_Vw_vrmpy_VbVb(k_qs[4], q0), -4);
    const HVX_Vector     t2 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2));

    const HVX_VectorPair p3 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[7], q1), Q6_Vw_vrmpy_VbVb(k_qs[6], q0), -4);
    const HVX_Vector     t3 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3));

    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(t3, t2, -4);
    const HVX_Vector     t23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23));

    const HVX_VectorPair p03 = Q6_W_vdeal_VVR(t23, t01, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p03), Q6_V_hi_W(p03));
}

static inline HVX_Vector q35_dec_fa_q8_dot8_f32(
        const HVX_Vector * restrict k_qs,
        HVX_Vector                  kd_lo,
        HVX_Vector                  kd_hi,
        HVX_Vector                  q0,
        HVX_Vector                  q1,
        HVX_Vector                  qd_4x) {
    const HVX_Vector     d03  = q35_dec_fa_q8_dot4_i32(k_qs + 0u, q0, q1);
    const HVX_Vector     sc03 = HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(d03), HVX_OP_MUL_F32(qd_4x, kd_lo));
    const HVX_Vector     d47  = q35_dec_fa_q8_dot4_i32(k_qs + 8u, q0, q1);
    const HVX_Vector     sc47 = HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(d47), HVX_OP_MUL_F32(qd_4x, kd_hi));
    const HVX_VectorPair dp   = Q6_W_vdeal_VVR(sc47, sc03, -4);
    return HVX_OP_ADD_F32(Q6_V_lo_W(dp), Q6_V_hi_W(dp));
}

static __attribute__((noinline)) void q35_dec_fa_pv_accum_256_4h_dealt(
        float * restrict        vkq_buf,
        const __fp16 * restrict v_base,
        const HVX_Vector *      P_in,
        const HVX_Vector *      ms_in,
        uint32_t                cur_bs);

static __attribute__((noinline)) void q35_dec_fa_undeal_vkq_4h(float * restrict vkq_buf);

// Compute 32 QK dot scores (F32) directly from planar Q8_0 K (zero dequant, zero spills)
static __attribute__((noinline)) HVX_Vector q35_dec_fa_q8_dot32_f32(
        const HVX_Vector * restrict k_qs,
        const HVX_Vector * restrict k_d_f32,
        HVX_Vector                  q0,
        HVX_Vector                  q1,
        HVX_Vector                  qd_4x) {
    const HVX_Vector     p0  = q35_dec_fa_q8_dot8_f32(k_qs + 0u,  k_d_f32[0], k_d_f32[1], q0, q1, qd_4x);
    const HVX_Vector     p1  = q35_dec_fa_q8_dot8_f32(k_qs + 16u, k_d_f32[2], k_d_f32[3], q0, q1, qd_4x);
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(p1, p0, -4);
    const HVX_Vector     s01 = HVX_OP_ADD_F32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));

    const HVX_Vector     p2  = q35_dec_fa_q8_dot8_f32(k_qs + 32u, k_d_f32[4], k_d_f32[5], q0, q1, qd_4x);
    const HVX_Vector     p3  = q35_dec_fa_q8_dot8_f32(k_qs + 48u, k_d_f32[6], k_d_f32[7], q0, q1, qd_4x);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(p3, p2, -4);
    const HVX_Vector     s23 = HVX_OP_ADD_F32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));

    const HVX_VectorPair p03 = Q6_W_vdeal_VVR(s23, s01, -4);
    return HVX_OP_ADD_F32(Q6_V_lo_W(p03), Q6_V_hi_W(p03));
}

static __attribute__((noinline)) void q35_dec_fa_softmax_block_scores(
        HVX_Vector              scores0,
        HVX_Vector              scores1,
        const __fp16 * restrict m_base,
        uint32_t                cur_bs,
        HVX_Vector * restrict   M_vec_io,
        HVX_Vector * restrict   S_vec_io,
        HVX_Vector * restrict   P_out,
        HVX_Vector * restrict   ms_out);

// QK dot + online softmax for 1 Q head on 1 planar Q8_0 KV block (up to 64 KV slots)
static __attribute__((noinline)) void q35_dec_fa_q8_qk_softmax_block(
        HVX_Vector                  q0,
        HVX_Vector                  q1,
        HVX_Vector                  qd_4x,
        const uint8_t * restrict    k_qs_base,
        const HVX_Vector * restrict k_d_f32,
        const __fp16 * restrict     m_base,
        uint32_t                    cur_bs,
        HVX_Vector * restrict       M_vec_io,
        HVX_Vector * restrict       S_vec_io,
        HVX_Vector * restrict       P_out,
        HVX_Vector * restrict       ms_out) {
    const HVX_Vector * restrict k_qs_v = (const HVX_Vector *) k_qs_base;

    HVX_Vector scores0 = q35_dec_fa_q8_dot32_f32(k_qs_v, k_d_f32, q0, q1, qd_4x);
    HVX_Vector scores1 = (cur_bs > 32u)
        ? q35_dec_fa_q8_dot32_f32(k_qs_v + 64u, k_d_f32 + 8u, q0, q1, qd_4x)
        : Q6_V_vzero();
    q35_dec_fa_softmax_block_scores(scores0, scores1, m_base, cur_bs, M_vec_io, S_vec_io, P_out, ms_out);
}

// Dequantize 1 planar Q8_0 V block (up to 64 tokens) -> FP16 once for all 4 GQA Q heads
static __attribute__((noinline)) void q35_dec_fa_q8_dequant_v_block(
        __fp16 * restrict        dst_f16,
        const uint8_t * restrict v_qs_base,
        const __fp16 * restrict  v_d_base,
        uint32_t                 cur_bs) {
    const HVX_Vector * restrict v_qs_v = (const HVX_Vector *) v_qs_base;
    const HVX_Vector * restrict v_d_v  = (const HVX_Vector *) v_d_base;
    HVX_Vector * restrict       vo     = (HVX_Vector *) dst_f16;

    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t j0 = g << 3;
        if (j0 >= cur_bs) {
            break;
        }
        HVX_Vector vd_cur = v_d_v[g];
        const uint32_t k_lim = (cur_bs - j0 < 8u) ? (cur_bs - j0) : 8u;
        #pragma nounroll
        for (uint32_t k = 0u; k < k_lim; ++k) {
            const HVX_Vector     s01 = hvx_vec_repl_2x_f16(vd_cur);
            const HVX_Vector     s23 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 4));
            const HVX_Vector     s45 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 8));
            const HVX_Vector     s67 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 12));
            const HVX_VectorPair qh0 = Q6_Wh_vunpack_Vb(v_qs_v[0]);
            const HVX_VectorPair qh1 = Q6_Wh_vunpack_Vb(v_qs_v[1]);

            vo[0] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh0)), s01);
            vo[1] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh0)), s23);
            vo[2] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh1)), s45);
            vo[3] = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh1)), s67);

            v_qs_v += 2u;
            vo     += 4u;
            vd_cur  = Q6_V_vror_VR(vd_cur, 16);
        }
    }
}

// Split-KV FlashAttention worker loop for planar Q8_0 KV (writes vkq_buf + ms_buf in w_scratch)
static __attribute__((noinline)) void q35_dec_fa_split_kv_q8(
        dma_queue *                 dma_q,
        const uint8_t * restrict    vtcm_q,
        dma_addr_t                  k_head_ddr,
        dma_addr_t                  v_head_ddr,
        dma_addr_t                  kd_head_ddr,
        dma_addr_t                  vd_head_ddr,
        dma_addr_t                  m_head_ddr,
        uint32_t                    q_base,
        uint32_t                    n_kv,
        uint32_t                    b_start,
        uint32_t                    b_end,
        uint8_t * restrict          w_scratch,
        float * restrict            vkq_buf,
        HVX_Vector * restrict       ms_buf,
        const q35_dec_next_pf_t *   wo_pf) {
    const size_t q8_blk_sz = 64u * 256u; // 16 KB
    const size_t d_blk_sz  = 64u * 16u;  // 1 KB
    const uint32_t n_buf   = 4u;

    uint8_t * const k_qs_buf[4] = {
        w_scratch + 0u * q8_blk_sz, w_scratch + 1u * q8_blk_sz,
        w_scratch + 2u * q8_blk_sz, w_scratch + 3u * q8_blk_sz,
    };
    __fp16 * const k_d_buf[4] = {
        (__fp16 *) (w_scratch + 4u * q8_blk_sz + 0u * d_blk_sz),
        (__fp16 *) (w_scratch + 4u * q8_blk_sz + 1u * d_blk_sz),
        (__fp16 *) (w_scratch + 4u * q8_blk_sz + 2u * d_blk_sz),
        (__fp16 *) (w_scratch + 4u * q8_blk_sz + 3u * d_blk_sz),
    };
    uint8_t * const v_qs_buf[4] = {
        w_scratch + 4u * q8_blk_sz + 4u * d_blk_sz + 0u * q8_blk_sz,
        w_scratch + 4u * q8_blk_sz + 4u * d_blk_sz + 1u * q8_blk_sz,
        w_scratch + 4u * q8_blk_sz + 4u * d_blk_sz + 2u * q8_blk_sz,
        w_scratch + 4u * q8_blk_sz + 4u * d_blk_sz + 3u * q8_blk_sz,
    };
    __fp16 * const v_d_buf[4] = {
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 4u * d_blk_sz + 0u * d_blk_sz),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 4u * d_blk_sz + 1u * d_blk_sz),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 4u * d_blk_sz + 2u * d_blk_sz),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 4u * d_blk_sz + 3u * d_blk_sz),
    };
    __fp16 * const m_buf[4] = {
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 0u * 128u),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 1u * 128u),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 2u * 128u),
        (__fp16 *) (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 3u * 128u),
    };
    // 32 KB V FP16 scratch + 2 KB pre-converted k_d F32 (total 174,592 B <= vkq_off = 176,128 B)
    __fp16 * const     v_f16_tmp = (__fp16 *)     (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 512u);
    HVX_Vector * const kd_f32    = (HVX_Vector *) (w_scratch + 8u * q8_blk_sz + 8u * d_blk_sz + 512u + 32768u);

    HVX_Vector q_qs[4][2];
    HVX_Vector q_d_4x[4];
    for (uint32_t h = 0u; h < 4u; ++h) {
        q35_dec_quant_q_to_q8_256((const HVX_Vector *) (vtcm_q + (size_t) (q_base + h) * 512u), q_qs[h], &q_d_4x[h]);
    }

    hvx_splat_f32_a((uint8_t *) vkq_buf, 0.0f, 4u * Q35_ATTN_D_HEAD);

    HVX_Vector M[4], S[4];
    for (uint32_t h = 0u; h < 4u; ++h) {
        M[h] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        S[h] = Q6_V_vzero();
    }

    for (uint32_t p = 0u; p < n_buf && b_start + p < b_end; ++p) {
        const uint32_t b      = b_start + p;
        const uint32_t ic0    = b << 6;
        const uint32_t cur_bs = (n_kv - ic0 < 64u) ? (n_kv - ic0) : 64u;
        const size_t   qs_sz  = (size_t) cur_bs * 256u;
        const size_t   d_sz   = (size_t) cur_bs * 16u;
        const size_t   m_sz   = (size_t) cur_bs * sizeof(__fp16);
        dma_queue_push(dma_q, dma_make_data(k_qs_buf[p], k_head_ddr  + (uint64_t) ic0 * 256u), qs_sz, qs_sz, qs_sz, 1u);
        dma_queue_push(dma_q, dma_make_data(k_d_buf[p],  kd_head_ddr + (uint64_t) ic0 * 16u),  d_sz,  d_sz,  d_sz,  1u);
        dma_queue_push(dma_q, dma_make_data(m_buf[p],    m_head_ddr  + (uint64_t) ic0 * 2u),   m_sz,  m_sz,  m_sz,  1u);
        dma_queue_push(dma_q, dma_make_data(v_qs_buf[p], v_head_ddr  + (uint64_t) ic0 * 256u), qs_sz, qs_sz, qs_sz, 1u);
        dma_queue_push(dma_q, dma_make_data(v_d_buf[p],  vd_head_ddr + (uint64_t) ic0 * 16u),  d_sz,  d_sz,  d_sz,  1u);
    }

    bool wo_pushed = false;
    for (uint32_t b = b_start; b < b_end; ++b) {
        const uint32_t ic0    = b << 6;
        const uint32_t cur_bs = (n_kv - ic0 < 64u) ? (n_kv - ic0) : 64u;

        // Pop K + mask first so QK starts before waiting for V
        uint8_t * const k_qs_cur = (uint8_t *) dma_queue_pop(dma_q).dst;
        __fp16 * const  k_d_cur  = (__fp16 *)  dma_queue_pop(dma_q).dst;
        __fp16 * const  m_cur    = (__fp16 *)  dma_queue_pop(dma_q).dst;

        htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_QK, (uint16_t) b);
        const HVX_Vector * const kd_v = (const HVX_Vector *) k_d_cur;
        const uint32_t n_kd = (cur_bs > 32u) ? 8u : 4u;
        for (uint32_t i = 0u; i < n_kd; ++i) {
            const HVX_VectorPair p = hvx_vec_f16_to_f32(kd_v[i]);
            kd_f32[2u * i + 0u] = Q6_V_lo_W(p);
            kd_f32[2u * i + 1u] = Q6_V_hi_W(p);
        }
        HVX_Vector P[4], ms[4];
        for (uint32_t h = 0u; h < 4u; ++h) {
            q35_dec_fa_q8_qk_softmax_block(q_qs[h][0], q_qs[h][1], q_d_4x[h],
                                           k_qs_cur, kd_f32, m_cur, cur_bs, &M[h], &S[h], &P[h], &ms[h]);
        }
        htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_QK, (uint16_t) b);

        if (b + n_buf < b_end) {
            const uint32_t n_ic0  = (b + n_buf) << 6;
            const uint32_t n_bs   = (n_kv - n_ic0 < 64u) ? (n_kv - n_ic0) : 64u;
            const size_t   nqs_sz = (size_t) n_bs * 256u;
            const size_t   nd_sz  = (size_t) n_bs * 16u;
            const size_t   nm_sz  = (size_t) n_bs * sizeof(__fp16);
            dma_queue_push(dma_q, dma_make_data(k_qs_cur, k_head_ddr  + (uint64_t) n_ic0 * 256u), nqs_sz, nqs_sz, nqs_sz, 1u);
            dma_queue_push(dma_q, dma_make_data(k_d_cur,  kd_head_ddr + (uint64_t) n_ic0 * 16u),  nd_sz,  nd_sz,  nd_sz,  1u);
            dma_queue_push(dma_q, dma_make_data(m_cur,    m_head_ddr  + (uint64_t) n_ic0 * 2u),   nm_sz,  nm_sz,  nm_sz,  1u);
        } else if (!wo_pushed && wo_pf) {
            q35_dec_push_next_pf(dma_q, wo_pf);
            wo_pushed = true;
        }

        uint8_t * const v_qs_cur = (uint8_t *) dma_queue_pop(dma_q).dst;
        __fp16 * const  v_d_cur  = (__fp16 *)  dma_queue_pop(dma_q).dst;

        // Dequantize V once for all 4 GQA heads, then immediately prefetch next V while PV runs
        htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) b);
        q35_dec_fa_q8_dequant_v_block(v_f16_tmp, v_qs_cur, v_d_cur, cur_bs);
        htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) b);

        if (b + n_buf < b_end) {
            const uint32_t n_ic0  = (b + n_buf) << 6;
            const uint32_t n_bs   = (n_kv - n_ic0 < 64u) ? (n_kv - n_ic0) : 64u;
            const size_t   nqs_sz = (size_t) n_bs * 256u;
            const size_t   nd_sz  = (size_t) n_bs * 16u;
            dma_queue_push(dma_q, dma_make_data(v_qs_cur, v_head_ddr  + (uint64_t) n_ic0 * 256u), nqs_sz, nqs_sz, nqs_sz, 1u);
            dma_queue_push(dma_q, dma_make_data(v_d_cur,  vd_head_ddr + (uint64_t) n_ic0 * 16u),  nd_sz,  nd_sz,  nd_sz,  1u);
        }

        htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) b);
        q35_dec_fa_pv_accum_256_4h_dealt(vkq_buf, v_f16_tmp, P, ms, cur_bs);
        htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) b);
    }
    if (!wo_pushed && wo_pf) {
        q35_dec_push_next_pf(dma_q, wo_pf);
    }

    q35_dec_fa_undeal_vkq_4h(vkq_buf);

    for (uint32_t h = 0u; h < 4u; ++h) {
        ms_buf[h]      = M[h];
        ms_buf[4u + h] = S[h];
    }
}

// Compute 32 QK dot scores (F32) for 2 Q heads sharing 32 K rows (D=256 FP16)
static __attribute__((noinline)) void q35_dec_fa_qk_dot32_2h_f16(
        const uint8_t * restrict q0_ptr,
        const uint8_t * restrict q1_ptr,
        const uint8_t * restrict k_base,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    const HVX_Vector * restrict vq0 = (const HVX_Vector *) q0_ptr;
    const HVX_Vector * restrict vq1 = (const HVX_Vector *) q1_ptr;

    HVX_Vector sums0 = Q6_V_vzero();
    HVX_Vector sums1 = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t j = 0u; j < 32u; j += 4u) {
        // Process 2 K rows at a time and prevent hoisting vq0/vq1[0..3] across j (0 spills)
        const HVX_Vector * restrict q0_p = vq0;
        const HVX_Vector * restrict q1_p = vq1;
        __asm__ volatile("" : "+r"(q0_p), "+r"(q1_p));

        const HVX_Vector * restrict vk0 = (const HVX_Vector *) (k_base + (size_t) (j + 0u) * 512u);
        const HVX_Vector * restrict vk1 = (const HVX_Vector *) (k_base + (size_t) (j + 1u) * 512u);
        const HVX_Vector * restrict vk2 = (const HVX_Vector *) (k_base + (size_t) (j + 2u) * 512u);
        const HVX_Vector * restrict vk3 = (const HVX_Vector *) (k_base + (size_t) (j + 3u) * 512u);

        HVX_VectorPair a0 = Q6_W_vzero();
        HVX_VectorPair a1 = Q6_W_vzero();
        HVX_VectorPair b0 = Q6_W_vzero();
        HVX_VectorPair b1 = Q6_W_vzero();

        #pragma unroll(4)
        for (uint32_t i = 0u; i < 4u; ++i) {
            const HVX_Vector q0_v = q0_p[i];
            const HVX_Vector q1_v = q1_p[i];
            const HVX_Vector k0_v = vk0[i];
            const HVX_Vector k1_v = vk1[i];

            a0 = hvx_vec_mpyacc_f32_f16(a0, k0_v, q0_v);
            b0 = hvx_vec_mpyacc_f32_f16(b0, k0_v, q1_v);
            a1 = hvx_vec_mpyacc_f32_f16(a1, k1_v, q0_v);
            b1 = hvx_vec_mpyacc_f32_f16(b1, k1_v, q1_v);
        }

        HVX_Vector ra0 = HVX_OP_ADD_F32(Q6_V_lo_W(a0), Q6_V_hi_W(a0));
        HVX_Vector ra1 = HVX_OP_ADD_F32(Q6_V_lo_W(a1), Q6_V_hi_W(a1));
        HVX_Vector rb0 = HVX_OP_ADD_F32(Q6_V_lo_W(b0), Q6_V_hi_W(b0));
        HVX_Vector rb1 = HVX_OP_ADD_F32(Q6_V_lo_W(b1), Q6_V_hi_W(b1));
        __asm__ volatile("" : "+v"(ra0), "+v"(ra1), "+v"(rb0), "+v"(rb1));

        HVX_VectorPair a2 = Q6_W_vzero();
        HVX_VectorPair a3 = Q6_W_vzero();
        HVX_VectorPair b2 = Q6_W_vzero();
        HVX_VectorPair b3 = Q6_W_vzero();

        #pragma unroll(4)
        for (uint32_t i = 0u; i < 4u; ++i) {
            const HVX_Vector q0_v = q0_p[i];
            const HVX_Vector q1_v = q1_p[i];
            const HVX_Vector k2_v = vk2[i];
            const HVX_Vector k3_v = vk3[i];

            a2 = hvx_vec_mpyacc_f32_f16(a2, k2_v, q0_v);
            b2 = hvx_vec_mpyacc_f32_f16(b2, k2_v, q1_v);
            a3 = hvx_vec_mpyacc_f32_f16(a3, k3_v, q0_v);
            b3 = hvx_vec_mpyacc_f32_f16(b3, k3_v, q1_v);
        }

        const HVX_Vector_x4 ra = { .v = {
            ra0,
            ra1,
            HVX_OP_ADD_F32(Q6_V_lo_W(a2), Q6_V_hi_W(a2)),
            HVX_OP_ADD_F32(Q6_V_lo_W(a3), Q6_V_hi_W(a3)),
        } };
        const HVX_Vector_x4 rb = { .v = {
            rb0,
            rb1,
            HVX_OP_ADD_F32(Q6_V_lo_W(b2), Q6_V_hi_W(b2)),
            HVX_OP_ADD_F32(Q6_V_lo_W(b3), Q6_V_hi_W(b3)),
        } };
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * sizeof(float));
        sums0 = Q6_V_vmux_QVV(pred, sums0, hvx_vec_reduce_sum_f32x4(ra));
        sums1 = Q6_V_vmux_QVV(pred, sums1, hvx_vec_reduce_sum_f32x4(rb));
    }

    const HVX_Vector v_scale = hvx_vec_splat_f32(Q35_ATTN_SCALE);
    *scores0_out = HVX_OP_MUL_F32(v_scale, sums0);
    *scores1_out = HVX_OP_MUL_F32(v_scale, sums1);
}

static __attribute__((noinline)) void q35_dec_fa_softmax_block_scores(
        HVX_Vector              scores0,
        HVX_Vector              scores1,
        const __fp16 * restrict m_base,
        uint32_t                cur_bs,
        HVX_Vector * restrict   M_vec_io,
        HVX_Vector * restrict   S_vec_io,
        HVX_Vector * restrict   P_out,
        HVX_Vector * restrict   ms_out) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);

    HVX_Vector scores_f16 = hvx_vec_f32_to_f16(scores0, scores1);

    const HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(cur_bs * sizeof(__fp16));
    const HVX_Vector     m_vals_f16  = hvx_vmem(m_base);
    const HVX_VectorPred is_inf      = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
    const HVX_VectorPred q_keep      = Q6_Q_and_QQn(q_tail_keep, is_inf);
    scores_f16                       = Q6_V_vmux_QVV(q_keep, hvx_vec_add_f16_f16(scores_f16, m_vals_f16), v_neg_inf);

    const HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    const HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));

    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-20.0f);
    const HVX_Vector M_old     = *M_vec_io;
    const HVX_Vector M_new     = Q6_Vsf_vmax_VsfVsf(v_max, M_old);
    const HVX_Vector diff_vec  = HVX_OP_SUB_F32(M_old, M_new);
    const HVX_Vector diff_f16  = Q6_Vhf_vmax_VhfVhf(v_clamp_min, hvx_vec_f32_to_f16(diff_vec, diff_vec));
    const HVX_Vector ms_f16    = hvx_vec_exp2_neg_f16(hvx_vec_mul_f16_f16(diff_f16, v_log2e));
    const HVX_Vector ms_vec    = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

    *M_vec_io = M_new;

    const HVX_Vector v_m_f16     = hvx_vec_f32_to_f16(M_new, M_new);
    const HVX_Vector v_s_minus_m = Q6_Vhf_vmax_VhfVhf(v_clamp_min, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_f16)));
    HVX_Vector       P           = hvx_vec_exp2_neg_f16(hvx_vec_mul_f16_f16(v_s_minus_m, v_log2e));
    P                            = Q6_V_vmux_QVV(q_keep, P, Q6_V_vzero());

    const HVX_VectorPair P_pair    = hvx_vec_f16_to_f32(P);
    const HVX_Vector     p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pair), Q6_V_hi_W(P_pair)));
    *S_vec_io                      = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec_io, ms_vec), p_sum_vec);

    *P_out  = P;
    *ms_out = ms_vec;
}

// 4-Q-head fused 2-pass PV accumulation for DV=256 in dealt layout (4x fewer V loads, 0 in-loop vdeal/vshuff)
static __attribute__((noinline)) void q35_dec_fa_pv_accum_256_4h_dealt(
        float * restrict        vkq_buf,
        const __fp16 * restrict v_base,
        const HVX_Vector *      P_in,
        const HVX_Vector *      ms_in,
        uint32_t                cur_bs) {
    HVX_VectorPair * const vp0 = (HVX_VectorPair *) (vkq_buf + 0u * Q35_ATTN_D_HEAD);
    HVX_VectorPair * const vp1 = (HVX_VectorPair *) (vkq_buf + 1u * Q35_ATTN_D_HEAD);
    HVX_VectorPair * const vp2 = (HVX_VectorPair *) (vkq_buf + 2u * Q35_ATTN_D_HEAD);
    HVX_VectorPair * const vp3 = (HVX_VectorPair *) (vkq_buf + 3u * Q35_ATTN_D_HEAD);

    uint16_t p_s[4][64] __attribute__((aligned(128)));
    ((HVX_Vector *) p_s[0])[0] = P_in[0];
    ((HVX_Vector *) p_s[1])[0] = P_in[1];
    ((HVX_Vector *) p_s[2])[0] = P_in[2];
    ((HVX_Vector *) p_s[3])[0] = P_in[3];

    #pragma clang loop unroll(disable)
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t   off = half << 1;
        const HVX_Vector ms0 = ms_in[0];
        const HVX_Vector ms1 = ms_in[1];
        const HVX_Vector ms2 = ms_in[2];
        const HVX_Vector ms3 = ms_in[3];

        HVX_VectorPair a0 = vp0[off + 0u];
        HVX_VectorPair a1 = vp0[off + 1u];
        HVX_VectorPair b0 = vp1[off + 0u];
        HVX_VectorPair b1 = vp1[off + 1u];
        HVX_VectorPair c0 = vp2[off + 0u];
        HVX_VectorPair c1 = vp2[off + 1u];
        HVX_VectorPair d0 = vp3[off + 0u];
        HVX_VectorPair d1 = vp3[off + 1u];

        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms0));
        a1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a1), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a1), ms0));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms1));
        b1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b1), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b1), ms1));
        c0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(c0), ms2), HVX_OP_MUL_F32(Q6_V_lo_W(c0), ms2));
        c1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(c1), ms2), HVX_OP_MUL_F32(Q6_V_lo_W(c1), ms2));
        d0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(d0), ms3), HVX_OP_MUL_F32(Q6_V_lo_W(d0), ms3));
        d1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(d1), ms3), HVX_OP_MUL_F32(Q6_V_lo_W(d1), ms3));

        const HVX_Vector * v_ptr = ((const HVX_Vector *) v_base) + off;
        #pragma nounroll
        for (uint32_t j = 0u; j < cur_bs; ++j) {
            const HVX_Vector v0 = v_ptr[0];
            const HVX_Vector v1 = v_ptr[1];
            v_ptr += 4u;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0][j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1][j]);
            const HVX_Vector s2 = Q6_Vh_vsplat_R((int32_t) p_s[2][j]);
            const HVX_Vector s3 = Q6_Vh_vsplat_R((int32_t) p_s[3][j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            a1 = hvx_vec_mpyacc_f32_f16(a1, v1, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
            b1 = hvx_vec_mpyacc_f32_f16(b1, v1, s1);
            c0 = hvx_vec_mpyacc_f32_f16(c0, v0, s2);
            c1 = hvx_vec_mpyacc_f32_f16(c1, v1, s2);
            d0 = hvx_vec_mpyacc_f32_f16(d0, v0, s3);
            d1 = hvx_vec_mpyacc_f32_f16(d1, v1, s3);
        }

        vp0[off + 0u] = a0; vp0[off + 1u] = a1;
        vp1[off + 0u] = b0; vp1[off + 1u] = b1;
        vp2[off + 0u] = c0; vp2[off + 1u] = c1;
        vp3[off + 0u] = d0; vp3[off + 1u] = d1;
    }
}

static __attribute__((noinline)) void q35_dec_fa_undeal_vkq_4h(float * restrict vkq_buf) {
    HVX_VectorPair * const vp = (HVX_VectorPair *) vkq_buf;
    #pragma unroll(4)
    for (uint32_t i = 0u; i < 16u; ++i) {
        const HVX_VectorPair v = vp[i];
        vp[i] = Q6_W_vshuff_VVR(Q6_V_hi_W(v), Q6_V_lo_W(v), -4);
    }
}

// Merge two split-KV halves (vkq_a, M_a, S_a) + (vkq_b, M_b, S_b),
// then finalize (vkq / S_tot) * sigmoid(g_f16) -> 256 FP16s (4 HVX vectors)
static __attribute__((noinline)) void q35_dec_fa_merge_finalize_sigglu_head(
        const HVX_Vector * restrict vkq_a,
        HVX_Vector                  M_a,
        HVX_Vector                  S_a,
        const HVX_Vector * restrict vkq_b,
        HVX_Vector                  M_b,
        HVX_Vector                  S_b,
        const HVX_Vector * restrict g_f16,
        HVX_Vector * restrict       dst_f16) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector M_max  = Q6_Vsf_vmax_VsfVsf(M_a, M_b);
    const HVX_Vector min_df = q35_dec_splat_f32_local(-87.0f);
    const HVX_Vector da     = Q6_Vsf_vmax_VsfVsf(min_df, hvx_vec_sub_f32_f32(M_a, M_max));
    const HVX_Vector db     = Q6_Vsf_vmax_VsfVsf(min_df, hvx_vec_sub_f32_f32(M_b, M_max));
    const HVX_Vector ea     = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(S_a, zero), zero, hvx_vec_exp_f32(da));
    const HVX_Vector eb     = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(S_b, zero), zero, hvx_vec_exp_f32(db));
    const HVX_Vector S_tot  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(S_a, ea), hvx_vec_mul_f32_f32(S_b, eb));

    const HVX_VectorPred is_zero = Q6_Q_vcmp_eq_VwVw(S_tot, zero);
    const HVX_Vector     S_inv   = Q6_V_vmux_QVV(is_zero, zero, hvx_vec_inverse_f32(S_tot));
    const HVX_Vector     wa      = hvx_vec_mul_f32_f32(ea, S_inv);
    const HVX_Vector     wb      = hvx_vec_mul_f32_f32(eb, S_inv);
    const uint32_t       wa_bits = (uint32_t) Q6_R_vextract_VR(wa, 0);
    const uint32_t       wb_bits = (uint32_t) Q6_R_vextract_VR(wb, 0);

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 4u; ++i) {
        const HVX_Vector     one     = q35_dec_splat_f32_local(1.0f);
        const HVX_Vector     max_exp = q35_dec_splat_f32_local(87.0f);
        const HVX_Vector     min_exp = q35_dec_splat_f32_local(-87.0f);
        const HVX_VectorPair pg      = hvx_vec_f16_to_f32(g_f16[i]);
        const HVX_VectorPair sig     = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(pg), Q6_V_hi_W(pg), one, max_exp, min_exp);
        const HVX_Vector     v_wa    = Q6_V_vsplat_R((int32_t) wa_bits);
        const HVX_Vector     v_wb    = Q6_V_vsplat_R((int32_t) wb_bits);
        const HVX_Vector     a0      = hvx_vec_add_f32_f32(HVX_OP_MUL_F32(vkq_a[2u * i + 0u], v_wa),
                                                           HVX_OP_MUL_F32(vkq_b[2u * i + 0u], v_wb));
        const HVX_Vector     a1      = hvx_vec_add_f32_f32(HVX_OP_MUL_F32(vkq_a[2u * i + 1u], v_wa),
                                                           HVX_OP_MUL_F32(vkq_b[2u * i + 1u], v_wb));
        const HVX_Vector     o0      = hvx_vec_mul_f32_f32(a0, Q6_V_lo_W(sig));
        const HVX_Vector     o1      = hvx_vec_mul_f32_f32(a1, Q6_V_hi_W(sig));
        dst_f16[i]                   = q35_pack_f32_to_f16_clamped(o0, o1);
    }
}

// Merge N split-KV partials (N = 4 or 8 on multi-NPU), then finalize (vkq / S_tot) * sigmoid(g_f16)
static __attribute__((noinline)) void q35_dec_fa_merge_n_finalize_sigglu_head(
        const uint8_t * restrict    vtcm_scratch,
        size_t                      worker_scratch_bytes,
        size_t                      vkq_off,
        size_t                      ms_off,
        uint32_t                    base_w,
        uint32_t                    n_splits,
        uint32_t                    loc_h,
        const HVX_Vector * restrict g_f16,
        HVX_Vector * restrict       dst_f16) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector min_df = q35_dec_splat_f32_local(-87.0f);
    HVX_Vector       M_max  = q35_dec_splat_f32_local(HTP_FA_M_INITIAL_VAL);

    #pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const HVX_Vector * ms    = (const HVX_Vector *) (vtcm_scratch + (size_t) (base_w + s) * worker_scratch_bytes + ms_off);
        const HVX_Vector   Ms    = ms[loc_h];
        const HVX_Vector   Ss    = ms[4u + loc_h];
        const HVX_VectorPred emp = Q6_Q_vcmp_eq_VwVw(Ss, zero);
        M_max                    = Q6_V_vmux_QVV(emp, M_max, Q6_Vsf_vmax_VsfVsf(M_max, Ms));
    }

    uint32_t   w_bits[8];
    HVX_Vector S_tot = zero;
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const HVX_Vector * ms = (const HVX_Vector *) (vtcm_scratch + (size_t) (base_w + s) * worker_scratch_bytes + ms_off);
        const HVX_Vector   Ms = ms[loc_h];
        const HVX_Vector   Ss = ms[4u + loc_h];
        const HVX_Vector   ds = Q6_Vsf_vmax_VsfVsf(min_df, hvx_vec_sub_f32_f32(Ms, M_max));
        const HVX_Vector   es = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Ss, zero), zero, hvx_vec_exp_f32(ds));
        S_tot                 = hvx_vec_add_f32_f32(S_tot, hvx_vec_mul_f32_f32(Ss, es));
        w_bits[s]             = (uint32_t) Q6_R_vextract_VR(es, 0);
    }

    const HVX_VectorPred is_zero = Q6_Q_vcmp_eq_VwVw(S_tot, zero);
    const HVX_Vector     S_inv   = Q6_V_vmux_QVV(is_zero, zero, hvx_vec_inverse_f32(S_tot));
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const HVX_Vector es = Q6_V_vsplat_R((int32_t) w_bits[s]);
        const HVX_Vector ws = hvx_vec_mul_f32_f32(es, S_inv);
        w_bits[s]           = (uint32_t) Q6_R_vextract_VR(ws, 0);
    }

    const size_t head_vkq_off = vkq_off + (size_t) loc_h * Q35_ATTN_D_HEAD * sizeof(float);

    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 4u; ++i) {
        HVX_Vector a0 = zero;
        HVX_Vector a1 = zero;
        #pragma clang loop unroll(disable)
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const HVX_Vector * vkq_s = (const HVX_Vector *) (vtcm_scratch + (size_t) (base_w + s) * worker_scratch_bytes + head_vkq_off);
            const HVX_Vector   v_ws  = Q6_V_vsplat_R((int32_t) w_bits[s]);
            a0                       = hvx_vec_add_f32_f32(a0, HVX_OP_MUL_F32(vkq_s[2u * i + 0u], v_ws));
            a1                       = hvx_vec_add_f32_f32(a1, HVX_OP_MUL_F32(vkq_s[2u * i + 1u], v_ws));
        }
        const HVX_Vector     one     = q35_dec_splat_f32_local(1.0f);
        const HVX_Vector     max_exp = q35_dec_splat_f32_local(87.0f);
        const HVX_Vector     min_exp = q35_dec_splat_f32_local(-87.0f);
        const HVX_VectorPair pg      = hvx_vec_f16_to_f32(g_f16[i]);
        const HVX_VectorPair sig     = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(pg), Q6_V_hi_W(pg), one, max_exp, min_exp);
        const HVX_Vector     o0      = hvx_vec_mul_f32_f32(a0, Q6_V_lo_W(sig));
        const HVX_Vector     o1      = hvx_vec_mul_f32_f32(a1, Q6_V_hi_W(sig));
        dst_f16[i]                   = q35_pack_f32_to_f16_clamped(o0, o1);
    }
}

// ============================================================================
// FFN SwiGLU + Quantize Helper
// ============================================================================

static __attribute__((noinline)) void q35_dec_swiglu_vec_range_f16(
        const HVX_Vector * restrict gate_f16,
        const HVX_Vector * restrict up_f16,
        HVX_Vector * restrict       dst_f16,
        uint32_t                    n_vecs_f16) {
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    #pragma nounroll
    for (uint32_t i = 0u; i < n_vecs_f16; ++i) {
        const HVX_VectorPair pg  = hvx_vec_f16_to_f32(gate_f16[i]);
        const HVX_VectorPair pu  = hvx_vec_f16_to_f32(up_f16[i]);
        const HVX_Vector     g0  = Q6_V_lo_W(pg);
        const HVX_Vector     g1  = Q6_V_hi_W(pg);
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f32_guard_pair(g0, g1, one, max_exp, min_exp);
        const HVX_Vector     o0  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, Q6_V_lo_W(sig)), Q6_V_lo_W(pu));
        const HVX_Vector     o1  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, Q6_V_hi_W(sig)), Q6_V_hi_W(pu));
        dst_f16[i]               = q35_pack_f32_to_f16_clamped(o0, o1);
    }
}

// KV-only last layer when a token in T=1..4 does not request logits
static __attribute__((noinline)) void q35_dec_fa_split_kv_f16(
        dma_queue *               dma_q,
        const uint8_t *           vtcm_q,
        dma_addr_t                k_head_ddr,
        dma_addr_t                v_head_ddr,
        dma_addr_t                m_head_ddr,
        uint32_t                  q_base,
        uint32_t                  n_kv,
        uint32_t                  b_start,
        uint32_t                  b_end,
        uint8_t *                 w_scratch,
        float *                   vkq_buf,
        HVX_Vector *              ms_buf,
        const q35_dec_next_pf_t * wo_pf) {
    const size_t kv_blk_sz = 64u * 512u;
    uint8_t * const k_buf[2] = { w_scratch + 0u,             w_scratch + kv_blk_sz };
    uint8_t * const v_buf[2] = { w_scratch + 2u * kv_blk_sz, w_scratch + 3u * kv_blk_sz };
    __fp16 * const  m_buf[2] = { (__fp16 *) (w_scratch + 4u * kv_blk_sz),
                                 (__fp16 *) (w_scratch + 4u * kv_blk_sz + 128u) };

    hvx_splat_f32_a((uint8_t *) vkq_buf, 0.0f, 4u * Q35_ATTN_D_HEAD);

    HVX_Vector M[4], S[4];
    for (uint32_t h = 0u; h < 4u; ++h) {
        M[h] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        S[h] = Q6_V_vzero();
    }

    for (uint32_t p = 0u; p < 2u && b_start + p < b_end; ++p) {
        const uint32_t b      = b_start + p;
        const uint32_t ic0    = b << 6;
        const uint32_t cur_bs = (n_kv - ic0 < 64u) ? (n_kv - ic0) : 64u;
        const size_t   kv_sz  = (size_t) cur_bs * 512u;
        const size_t   m_sz   = (size_t) cur_bs * sizeof(__fp16);
        dma_queue_push(dma_q, dma_make_data(k_buf[p], k_head_ddr + (uint64_t) ic0 * 512u), kv_sz, kv_sz, kv_sz, 1u);
        dma_queue_push(dma_q, dma_make_data(v_buf[p], v_head_ddr + (uint64_t) ic0 * 512u), kv_sz, kv_sz, kv_sz, 1u);
        dma_queue_push(dma_q, dma_make_data(m_buf[p], m_head_ddr + (uint64_t) ic0 * 2u),   m_sz,  m_sz,  m_sz,  1u);
    }

    const uint8_t * const q_ptr0 = vtcm_q + (size_t) (q_base + 0u) * 512u;
    const uint8_t * const q_ptr1 = vtcm_q + (size_t) (q_base + 1u) * 512u;
    const uint8_t * const q_ptr2 = vtcm_q + (size_t) (q_base + 2u) * 512u;
    const uint8_t * const q_ptr3 = vtcm_q + (size_t) (q_base + 3u) * 512u;

    bool wo_pushed = false;
    for (uint32_t b = b_start; b < b_end; ++b) {
        const uint32_t ic0    = b << 6;
        const uint32_t cur_bs = (n_kv - ic0 < 64u) ? (n_kv - ic0) : 64u;

        uint8_t * const k_cur = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * const v_cur = (uint8_t *) dma_queue_pop(dma_q).dst;
        __fp16 * const  m_cur = (__fp16 *)  dma_queue_pop(dma_q).dst;

        HVX_Vector P[4], ms[4];
        HVX_Vector s0a, s1a, s0b = Q6_V_vzero(), s1b = Q6_V_vzero();
        q35_dec_fa_qk_dot32_2h_f16(q_ptr0, q_ptr1, k_cur, &s0a, &s1a);
        if (cur_bs > 32u) {
            q35_dec_fa_qk_dot32_2h_f16(q_ptr0, q_ptr1, k_cur + 32u * 512u, &s0b, &s1b);
        }
        q35_dec_fa_softmax_block_scores(s0a, s0b, m_cur, cur_bs, &M[0], &S[0], &P[0], &ms[0]);
        q35_dec_fa_softmax_block_scores(s1a, s1b, m_cur, cur_bs, &M[1], &S[1], &P[1], &ms[1]);

        HVX_Vector s2a, s3a, s2b = Q6_V_vzero(), s3b = Q6_V_vzero();
        q35_dec_fa_qk_dot32_2h_f16(q_ptr2, q_ptr3, k_cur, &s2a, &s3a);
        if (cur_bs > 32u) {
            q35_dec_fa_qk_dot32_2h_f16(q_ptr2, q_ptr3, k_cur + 32u * 512u, &s2b, &s3b);
        }
        q35_dec_fa_softmax_block_scores(s2a, s2b, m_cur, cur_bs, &M[2], &S[2], &P[2], &ms[2]);
        q35_dec_fa_softmax_block_scores(s3a, s3b, m_cur, cur_bs, &M[3], &S[3], &P[3], &ms[3]);

        if (b + 2u < b_end) {
            const uint32_t n_ic0 = (b + 2u) << 6;
            const uint32_t n_bs  = (n_kv - n_ic0 < 64u) ? (n_kv - n_ic0) : 64u;
            const size_t   n_sz  = (size_t) n_bs * 512u;
            dma_queue_push(dma_q, dma_make_data(k_cur, k_head_ddr + (uint64_t) n_ic0 * 512u), n_sz, n_sz, n_sz, 1u);
        } else if (!wo_pushed && wo_pf) {
            q35_dec_push_next_pf(dma_q, wo_pf);
            wo_pushed = true;
        }

        q35_dec_fa_pv_accum_256_4h_dealt(vkq_buf, (const __fp16 *) v_cur, P, ms, cur_bs);

        if (b + 2u < b_end) {
            const uint32_t n_ic0 = (b + 2u) << 6;
            const uint32_t n_bs  = (n_kv - n_ic0 < 64u) ? (n_kv - n_ic0) : 64u;
            const size_t   n_sz  = (size_t) n_bs * 512u;
            const size_t   nm_sz = (size_t) n_bs * sizeof(__fp16);
            dma_queue_push(dma_q, dma_make_data(v_cur, v_head_ddr + (uint64_t) n_ic0 * 512u), n_sz,  n_sz,  n_sz,  1u);
            dma_queue_push(dma_q, dma_make_data(m_cur, m_head_ddr + (uint64_t) n_ic0 * 2u),   nm_sz, nm_sz, nm_sz, 1u);
        }
    }
    if (!wo_pushed && wo_pf) {
        q35_dec_push_next_pf(dma_q, wo_pf);
    }

    q35_dec_fa_undeal_vkq_4h(vkq_buf);

    for (uint32_t h = 0u; h < 4u; ++h) {
        ms_buf[h]      = M[h];
        ms_buf[4u + h] = S[h];
    }
}

static inline void q35_dec_attn_kv_only_last_layer_impl(
        q35_decode_ctx_t *         dctx,
        const q35_dec_layer_plan * lp,
        const float *              w_anorm,
        const float *              w_knorm,
        dma_addr_t                 k_cache_addr,
        dma_addr_t                 v_cache_addr,
        dma_addr_t                 kd_cache_addr,
        dma_addr_t                 vd_cache_addr,
        dma_queue *                dma_q,
        uint8_t *                  w_scratch,
        size_t                     w_avail,
        uint32_t                   ith,
        uint32_t *                 sense_io,
        const bool                 kv_is_q8) {
    const q35_state_layout * sl  = dctx->env->state_layout;
    const q35_dec_mat_t *    m_k = &lp->m2;
    const q35_dec_mat_t *    m_v = &lp->m3;

    const bool need_aux = (m_v->act_fmt != m_k->act_fmt);
    if (need_aux) {
        q35_dec_rms_norm_2560_and_quant_dual(
            dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
            dctx->vtcm_act_main, m_k->quant_128,
            dctx->vtcm_act_aux,  m_v->quant_128, ith);
    } else {
        q35_dec_rms_norm_2560_and_quant_single(
            dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
            dctx->vtcm_act_main, m_k->quant_128, ith);
    }
    q35_decode_barrier_wait(&dctx->barrier, sense_io, ith);

    uint8_t * const       vtcm_k = dctx->vtcm_gemv_out + 16384u;
    uint8_t * const       vtcm_v = dctx->vtcm_gemv_out + 18432u;
    const uint8_t * const act_v  = need_aux ? dctx->vtcm_act_aux : dctx->vtcm_act_main;

    q35_dec_gemv_job_t kv_jobs[2];
    q35_dec_make_job_mdev(&kv_jobs[0], m_k, dctx->vtcm_act_main, vtcm_k, NULL,
                          sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, dctx->rank, dctx->npu_shift);
    q35_dec_make_job_mdev(&kv_jobs[1], m_v, act_v,               vtcm_v, NULL,
                          sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, dctx->rank, dctx->npu_shift);
    q35_dec_gemv_tiles_chain(dma_q, kv_jobs, 2u, w_scratch, w_avail, ith, 0u, false, NULL, 0u, 0u, NULL);
    q35_decode_barrier_wait(&dctx->barrier, sense_io, ith);

    const uint32_t kv_count = Q35_ATTN_N_HEAD_KV >> dctx->npu_shift;
    const uint32_t kv_start = dctx->rank * kv_count;
    if (ith < kv_count) {
        const uint32_t  hk     = kv_start + ith;
        uint8_t * const k_head = vtcm_k + (size_t) hk * 512u;
        q35_dec_norm256_rope64_inplace((HVX_Vector *) k_head,
                                       (const HVX_Vector *) w_knorm, dctx->vtcm_rope_cs);
        if (kv_is_q8) {
            uint8_t * const  k_qs_tmp = w_scratch;
            __fp16 * const   k_d_tmp  = (__fp16 *) (w_scratch + 256u);
            const dma_addr_t k_dst    = k_cache_addr  + (uint64_t) hk * sl->kv_head_bytes  + (uint64_t) dctx->kv_slot_base * 256u;
            const dma_addr_t kd_dst   = kd_cache_addr + (uint64_t) hk * sl->kvd_head_bytes + (uint64_t) dctx->kv_slot_base * 16u;
            q35_quant_f16_to_planar_q8_256((const HVX_Vector *) k_head, (HVX_Vector *) k_qs_tmp, k_d_tmp);
            dma_queue_push(dma_q, dma_make_data(k_dst,  k_qs_tmp), 256u, 256u, 256u, 1u);
            dma_queue_push(dma_q, dma_make_data(kd_dst, k_d_tmp),  16u,  16u,  16u,  1u);
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        } else {
            const dma_addr_t k_dst = k_cache_addr + (uint64_t) hk * sl->kv_head_bytes +
                                     (uint64_t) dctx->kv_slot_base * 512u;
            dma_queue_push(dma_q, dma_make_data(k_dst, k_head), 512u, 512u, 512u, 1u);
            dma_queue_pop(dma_q);
        }
    } else if (ith >= 4u && (ith - 4u) < kv_count) {
        const uint32_t  hv     = kv_start + (ith - 4u);
        uint8_t * const v_head = vtcm_v + (size_t) hv * 512u;
        if (kv_is_q8) {
            uint8_t * const  v_qs_tmp = w_scratch;
            __fp16 * const   v_d_tmp  = (__fp16 *) (w_scratch + 256u);
            const dma_addr_t v_dst    = v_cache_addr  + (uint64_t) hv * sl->kv_head_bytes  + (uint64_t) dctx->kv_slot_base * 256u;
            const dma_addr_t vd_dst   = vd_cache_addr + (uint64_t) hv * sl->kvd_head_bytes + (uint64_t) dctx->kv_slot_base * 16u;
            q35_quant_f16_to_planar_q8_256((const HVX_Vector *) v_head, (HVX_Vector *) v_qs_tmp, v_d_tmp);
            dma_queue_push(dma_q, dma_make_data(v_dst,  v_qs_tmp), 256u, 256u, 256u, 1u);
            dma_queue_push(dma_q, dma_make_data(vd_dst, v_d_tmp),  16u,  16u,  16u,  1u);
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        } else {
            const dma_addr_t v_dst = v_cache_addr + (uint64_t) hv * sl->kv_head_bytes +
                                     (uint64_t) dctx->kv_slot_base * 512u;
            dma_queue_push(dma_q, dma_make_data(v_dst, v_head), 512u, 512u, 512u, 1u);
            dma_queue_pop(dma_q);
        }
    }
    q35_decode_barrier_wait(&dctx->barrier, sense_io, ith);
    if (dctx->n_npu > 1u) {
        if (ith == 0u) {
            const uint32_t st = q35_npu_barrier(dctx->comm_addr, dctx->n_npu, dctx->rank, dctx->comm_seq);
            if (st != Q35_STATUS_OK) {
                dctx->status = st;
            }
        }
        q35_decode_barrier_wait(&dctx->barrier, sense_io, ith);
        if (dctx->status != Q35_STATUS_OK) {
            return;
        }
    }
}

// ============================================================================
// Main Persistent 8-Worker 32-Layer + LM_HEAD Decode Worker (T = 1..4)
// ============================================================================

static inline __attribute__((always_inline)) void q35_decode_t1_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        const bool           kv_is_q8) {
    (void) nth;
    q35_decode_ctx_t *       dctx  = (q35_decode_ctx_t *) data;
    q35_step_env *           env   = dctx->env;
    const q35_weight_dir *   dir   = dctx->dir;
    const uint64_t *         wadd  = dctx->weights_addrs;
    const q35_decode_plan *  plan  = dctx->plan;
    const q35_state_layout * sl    = env->state_layout;
    dma_queue *              dma_q = th->dma_q;

    uint8_t * const w_scratch = dctx->vtcm_scratch + (size_t) ith * dctx->worker_scratch_bytes;
    const size_t    w_avail   = dctx->worker_scratch_bytes;
    const uint32_t  n_npu     = dctx->n_npu;
    const uint32_t  rank      = dctx->rank;
    const uint32_t  npu_shift = dctx->npu_shift;
    uint32_t        sense     = 0u;
    q35_dec_prof_snap snap;

    // ------------------------------------------------------------------------
    // Stage 0: Token Embedding -> vtcm_cur_h [2560] FP16 + RoPE cos/sin
    // ------------------------------------------------------------------------
    q35_dec_stage_begin(env, ith, &snap);
    {
        const uint32_t tiles_per_w = (dctx->tok_n_k_tiles + Q35_N_HVX - 1u) >> 3;
        const uint32_t kt0         = ith * tiles_per_w;
        if (kt0 < dctx->tok_n_k_tiles) {
            const uint32_t kt1      = (kt0 + tiles_per_w < dctx->tok_n_k_tiles) ? (kt0 + tiles_per_w) : dctx->tok_n_k_tiles;
            const uint32_t kt_cnt   = kt1 - kt0;
            const uint32_t out_cnt  = kt_cnt * dctx->tok_tile_k;
            const uint32_t col_tile = dctx->tok_id >> 5;
            const uint32_t row      = dctx->tok_id & 31u;
            const dma_addr_t w_tok  = (dma_addr_t) (wadd[dir->tok_embd.slab_idx] + dir->tok_embd.off) +
                                      (uint64_t) (col_tile * dctx->tok_n_k_tiles + kt0) * dctx->tok_tile_size;

            uint8_t * src_spad = w_scratch;
            float *   dst_f32  = (float *) (w_scratch + hex_round_up((size_t) kt_cnt * dctx->tok_tile_stride, 128u));

            dma_queue_push(dma_q, dma_make_data(src_spad, w_tok),
                           dctx->tok_tile_stride, dctx->tok_tile_size, dctx->tok_tile_size, kt_cnt);
            dma_queue_pop(dma_q);

            dctx->tok_dequant(dst_f32, src_spad, kt_cnt, dctx->tok_tile_stride, row);
            hvx_copy_f16_f32_aa((uint8_t *) (dctx->vtcm_cur_h + (size_t) kt0 * dctx->tok_tile_k),
                                (const uint8_t *) dst_f32, out_cnt);
        }
        if (ith == 0u) {
            q35_dec_rope_sincos_compute(dctx->vtcm_rope_cs, dctx->pos_id, dctx->theta_powers);
        }
    }
    q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
    q35_dec_stage_end(env, ith, &snap, Q35_STAGE_TOK_EMBD, -1, 1u, 0u);

    // ------------------------------------------------------------------------
    // 32 Transformer Layers (vtcm_cur_h permanently resident in VTCM)
    // ------------------------------------------------------------------------
    uint32_t pre_in_tiles = 0u;

    for (uint32_t il = 0u; il < Q35_N_LAYER; ++il) {
        const q35_layer_weights *  lw      = &dir->layers[il];
        const q35_dec_layer_plan * lp      = &plan->layers[il];
        const uint8_t * const      f32_cur = dctx->vtcm_f32_wt[il & 1u];

        const float * const w_anorm = (const float *) (f32_cur + 0u);
        const float * const w_pnorm = (const float *) (f32_cur + (size_t) (lw->post_attn_norm.off - lw->attn_norm.off));

        uint32_t ffn_pre_tiles = 0u;

        if (lw->is_gdn) {
            const uint32_t gdn_idx = il - (il >> 2);

            const float * const w_dt_bias = (const float *) (f32_cur + (size_t) (lw->ssm_dt_bias.off - lw->attn_norm.off));
            const float * const w_ssm_a   = (const float *) (f32_cur + (size_t) (lw->ssm_a.off       - lw->attn_norm.off));
            const float * const w_snorm   = (const float *) (f32_cur + (size_t) (lw->ssm_norm.off    - lw->attn_norm.off));
            const float * const w_conv1d  = (const float *) (f32_cur + (size_t) (lw->ssm_conv1d.off  - lw->attn_norm.off));

            // ----------------------------------------------------------------
            // GDN Stage 2a: attn_norm + (wqkv, wz, wbeta, walpha) -> VTCM
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);

            const q35_dec_mat_t * const m_qkv   = &lp->m0;
            const q35_dec_mat_t * const m_z     = &lp->m1;
            const q35_dec_mat_t * const m_beta  = &lp->m2;
            const q35_dec_mat_t * const m_alpha = &lp->m3;

            q35_dec_quant_128_fn_t aux_qfn  = m_qkv->quant_128;
            bool                   need_aux = false;
            if (m_z->act_fmt != m_qkv->act_fmt)          { aux_qfn = m_z->quant_128;     need_aux = true; }
            else if (m_beta->act_fmt != m_qkv->act_fmt)  { aux_qfn = m_beta->quant_128;  need_aux = true; }
            else if (m_alpha->act_fmt != m_qkv->act_fmt) { aux_qfn = m_alpha->quant_128; need_aux = true; }
            if (need_aux) {
                q35_dec_rms_norm_2560_and_quant_dual(
                    dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
                    dctx->vtcm_act_main, m_qkv->quant_128,
                    dctx->vtcm_act_aux,  aux_qfn, ith);
            } else {
                q35_dec_rms_norm_2560_and_quant_single(
                    dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
                    dctx->vtcm_act_main, m_qkv->quant_128, ith);
            }
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            uint8_t * const vtcm_qkv       = dctx->vtcm_gemv_out + 0u;
            uint8_t * const vtcm_z         = dctx->vtcm_gemv_out + 16384u;
            uint8_t * const vtcm_beta_raw  = dctx->vtcm_gemv_out + 24576u;
            uint8_t * const vtcm_alpha_raw = dctx->vtcm_gemv_out + 24704u;

            const uint8_t * const act_z     = (m_z->act_fmt     == m_qkv->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;
            const uint8_t * const act_beta  = (m_beta->act_fmt  == m_qkv->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;
            const uint8_t * const act_alpha = (m_alpha->act_fmt == m_qkv->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;

            q35_dec_gemv_job_t gdn_jobs[3];
            uint32_t           n_gdn_jobs = 2u;
            q35_dec_make_job_mdev(&gdn_jobs[0], m_qkv, dctx->vtcm_act_main, vtcm_qkv, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_make_job_mdev(&gdn_jobs[1], m_z,   act_z,               vtcm_z,   NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            if (n_npu == 1u && m_z->n == 4096u) {
                // Rebalance m_z tiles across workers on even (128B-aligned) boundaries so T0/T1 offset Q8_0 beta/alpha
                static const uint8_t z_bounds[9] = { 0u, 14u, 28u, 46u, 64u, 80u, 96u, 112u, 128u };
                gdn_jobs[1].ct_start = z_bounds[ith];
                gdn_jobs[1].ct_end   = z_bounds[ith + 1u];
            }
            if (ith == 0u) {
                q35_dec_make_single_tile_job(&gdn_jobs[2], m_beta,  act_beta, vtcm_beta_raw,
                                             sizeof(float), hvx_tiled_store_row_f32_none);
                n_gdn_jobs = 3u;
            } else if (ith == 1u) {
                q35_dec_make_single_tile_job(&gdn_jobs[2], m_alpha, act_alpha, vtcm_alpha_raw,
                                             sizeof(float), hvx_tiled_store_row_f32_none);
                n_gdn_jobs = 3u;
            }
            q35_dec_gemv_tiles_chain(dma_q, gdn_jobs, n_gdn_jobs, w_scratch, w_avail, ith,
                                     pre_in_tiles, false, NULL, 0u, 0u, NULL);
            pre_in_tiles = 0u;

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_GDN_PROJ, (int16_t) il, 1u, 0u);

            // ----------------------------------------------------------------
            // GDN Stage 2b: Conv1D + SiLU + L2Norm + Gates + Recurrent + RMSNorm_128 + SwiGLU + Quant
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);

            __fp16 * const vtcm_q_norm = (__fp16 *) (dctx->vtcm_gemv_out + 24832u);
            __fp16 * const vtcm_k_norm = (__fp16 *) (dctx->vtcm_gemv_out + 28928u);
            __fp16 * const vtcm_v_out  = (__fp16 *) (dctx->vtcm_gemv_out + 33024u);
            float * const  vtcm_beta   = (float *)  (dctx->vtcm_gemv_out + 41216u);
            float * const  vtcm_gate   = (float *)  (dctx->vtcm_gemv_out + 41344u);
            __fp16 * const vtcm_gdn_mid = (__fp16 *) (dctx->vtcm_gemv_out + 41472u);

            const dma_addr_t ssm_st_base = (dma_addr_t) (dctx->state_addr + sl->ssm_base_off +
                                           (uint64_t) gdn_idx * sl->ssm_layer_bytes +
                                           (uint64_t) dctx->seq_id * sl->ssm_seq_bytes);
            const size_t head_state_bytes = (size_t) Q35_GDN_D_HEAD * Q35_GDN_D_HEAD * sizeof(__fp16); // 32768 B
            const size_t s_work_off       = 8192u; // disjoint from st_buf [0..6144) + x3_buf [6144..8192)
            __fp16 * const s_work[3] = {
                (__fp16 *) (w_scratch + s_work_off),
                (__fp16 *) (w_scratch + s_work_off + head_state_bytes),
                (__fp16 *) (w_scratch + s_work_off + 2u * head_state_bytes),
            };
            const uint32_t w_count = Q35_N_HVX >> npu_shift;
            const uint32_t w_start = rank * w_count;
            const uint32_t h_count = Q35_GDN_N_HEAD_V >> npu_shift;
            const uint32_t h_start = rank * h_count;
            const uint32_t h_per_w = h_count >> 3;
            const uint32_t h_base  = h_start + ith * h_per_w;

            // Part 1: Conv1D + SiLU + L2Norm (each rank processes its w_count conv groups)
            if (ith < w_count) {
                const uint32_t   w           = w_start + ith;
                const dma_addr_t conv_st_ddr = (dma_addr_t) (dctx->state_addr + sl->conv_base_off +
                                               (uint64_t) gdn_idx * sl->conv_layer_bytes +
                                               (uint64_t) dctx->seq_id * sl->conv_seq_bytes +
                                               (uint64_t) w * sl->conv_worker_bytes);

                HVX_Vector * const st_buf = (HVX_Vector *) (w_scratch + 0u);
                HVX_Vector * const x3_buf = (HVX_Vector *) (w_scratch + 6144u);

                dma_queue_push(dma_q, dma_make_data(st_buf, conv_st_ddr), 6144u, 6144u, 6144u, 1u);

                const HVX_Vector * const qkv_w = (const HVX_Vector *) (vtcm_qkv + (size_t) w * 2048u);
                for (uint32_t v = 0u; v < 16u; ++v) {
                    x3_buf[v] = qkv_w[v];
                }

                if (ith == 0u) {
                    q35_dec_gdn_scalar_gates_1tok(
                        (const HVX_Vector *) vtcm_beta_raw,
                        (const HVX_Vector *) vtcm_alpha_raw,
                        (const HVX_Vector *) w_dt_bias,
                        (const HVX_Vector *) w_ssm_a,
                        (HVX_Vector *) vtcm_beta,
                        (HVX_Vector *) vtcm_gate);
                }

                dma_queue_pop(dma_q); // st_buf ready

                dma_queue_push(dma_q, dma_make_data(conv_st_ddr, st_buf + 16u), 6144u, 6144u, 6144u, 1u);

                if (n_npu == 1u) {
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint32_t   iv  = h_base + h;
                        const dma_addr_t adr = ssm_st_base + (uint64_t) iv * head_state_bytes;
                        dma_queue_push(dma_q, dma_make_data(s_work[h], adr),
                                       head_state_bytes, head_state_bytes, head_state_bytes, 1u);
                    }
                }

                const HVX_Vector * const s0 = st_buf + 0u;
                const HVX_Vector * const s1 = st_buf + 16u;
                const HVX_Vector * const s2 = st_buf + 32u;
                const HVX_Vector * const w0 = (const HVX_Vector *) (w_conv1d + (size_t) w * 4096u + 0u);
                const HVX_Vector * const w1 = w0 + 32u;
                const HVX_Vector * const w2 = w0 + 64u;
                const HVX_Vector * const w3 = w0 + 96u;

                HVX_Vector * const q_dst = (HVX_Vector *) (vtcm_q_norm + (size_t) w * 256u);
                HVX_Vector * const k_dst = (HVX_Vector *) (vtcm_k_norm + (size_t) w * 256u);
                HVX_Vector * const v_dst = (HVX_Vector *) (vtcm_v_out  + (size_t) w * 512u);

                q35_dec_gdn_conv1d_silu_l2norm128_head_f16(s0 + 0u, s1 + 0u, s2 + 0u, x3_buf + 0u, w0 + 0u,  w1 + 0u,  w2 + 0u,  w3 + 0u,  q_dst + 0u);
                q35_dec_gdn_conv1d_silu_l2norm128_head_f16(s0 + 2u, s1 + 2u, s2 + 2u, x3_buf + 2u, w0 + 4u,  w1 + 4u,  w2 + 4u,  w3 + 4u,  q_dst + 2u);
                q35_dec_gdn_conv1d_silu_l2norm128_head_f16(s0 + 4u, s1 + 4u, s2 + 4u, x3_buf + 4u, w0 + 8u,  w1 + 8u,  w2 + 8u,  w3 + 8u,  k_dst + 0u);
                q35_dec_gdn_conv1d_silu_l2norm128_head_f16(s0 + 6u, s1 + 6u, s2 + 6u, x3_buf + 6u, w0 + 12u, w1 + 12u, w2 + 12u, w3 + 12u, k_dst + 2u);
                q35_dec_gdn_conv1d_silu_f16               (s0 + 8u, s1 + 8u, s2 + 8u, x3_buf + 8u, w0 + 16u, w1 + 16u, w2 + 16u, w3 + 16u, v_dst,      8u);

                dma_queue_pop(dma_q); // conv_state writeback done
            }

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            // Multi-NPU: AllGather q_norm [4096 B] + k_norm [4096 B] in 1 ping-pong barrier (v_out and z are rank-local)
            if (n_npu > 1u) {
                if (ith == 0u) {
                    const uint32_t qk_slot  = (*(dctx->comm_seq) + 1u) & 1u;
                    const uint64_t slot_ddr = q35_comm_slot_addr(dctx->comm_addr, qk_slot);
                    const size_t   qk_off   = (size_t) w_start * 512u;
                    const size_t   qk_sz    = (size_t) w_count * 512u;
                    dma_queue_push(dma_q, dma_make_data((dma_addr_t) (slot_ddr + qk_off),         (const uint8_t *) vtcm_q_norm + qk_off), qk_sz, qk_sz, qk_sz, 1u);
                    dma_queue_push(dma_q, dma_make_data((dma_addr_t) (slot_ddr + 4096u + qk_off), (const uint8_t *) vtcm_k_norm + qk_off), qk_sz, qk_sz, qk_sz, 1u);
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                    asm volatile ("syncht" : : : "memory");
                    const uint32_t st = q35_npu_barrier(dctx->comm_addr, n_npu, rank, dctx->comm_seq);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, qk_slot, vtcm_q_norm, 8192u);
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }
            }

            // Part 2: Recurrent GDN (h_per_w V heads per worker, 2x-buffered ssm_state DMA)
            //         + Fused RMSNorm_128 + SwiGLU(z) [+ Q8 quantize for ssm_out when n_npu == 1]
            const q35_dec_mat_t * const m_out = &lp->m_out;
            uint32_t out_pre_tiles = 0u;
            {
                __fp16 * const attn_tmp   = (__fp16 *) (w_scratch + s_work_off + 3u * head_state_bytes + 4096u); // 256 B

                q35_dec_next_pf_t out_pf;
                memset(&out_pf, 0, sizeof(out_pf));
                if (n_npu == 1u) {
                    out_pre_tiles = q35_dec_prepare_next_pf_lim(&out_pf, m_out, m_out->tile_row_aligned,
                                                                w_scratch, s_work_off + 3u * head_state_bytes + 4608u, w_avail, true, ith, 4u);
                } else {
                    const uint32_t n_init_pf = (h_per_w < 2u) ? h_per_w : 2u;
                    for (uint32_t h = 0u; h < n_init_pf; ++h) {
                        const uint32_t   iv  = h_base + h;
                        const dma_addr_t adr = ssm_st_base + (uint64_t) iv * head_state_bytes;
                        dma_queue_push(dma_q, dma_make_data(s_work[h], adr),
                                       head_state_bytes, head_state_bytes, head_state_bytes, 1u);
                    }
                }

                const uint32_t * const gate_u32 = (const uint32_t *) vtcm_gate;
                const uint32_t * const beta_u32 = (const uint32_t *) vtcm_beta;

                for (uint32_t h = 0u; h < h_per_w; ++h) {
                    const uint32_t   iv   = h_base + h;
                    const uint32_t   iqk  = iv & 15u;
                    const uint32_t   slot = h % 3u;
                    const dma_addr_t adr  = ssm_st_base + (uint64_t) iv * head_state_bytes;

                    dma_queue_pop(dma_q); // fetch h

                    const uint32_t g_bits    = gate_u32[iv];
                    const uint32_t beta_bits = beta_u32[iv];

                    htp_trace_event_start(dma_q->active->trace, HTP_TRACE_EVT_HVX_GDN_STATE, (uint16_t) iv);
                    q35_dec_gdn_step_head_f16(
                        s_work[slot],
                        attn_tmp,
                        vtcm_q_norm + (size_t) iqk * Q35_GDN_D_HEAD,
                        vtcm_k_norm + (size_t) iqk * Q35_GDN_D_HEAD,
                        vtcm_v_out  + (size_t) iv  * Q35_GDN_D_HEAD,
                        g_bits,
                        beta_bits);
                    htp_trace_event_stop(dma_q->active->trace, HTP_TRACE_EVT_HVX_GDN_STATE, (uint16_t) iv);

                    dma_queue_push(dma_q, dma_make_data(adr, s_work[slot]),
                                   head_state_bytes, head_state_bytes, head_state_bytes, 1u);

                    if (h >= 1u) {
                        dma_queue_pop(dma_q); // writeback h - 1 done before reusing its slot
                    }

                    if (h + 2u < h_per_w) {
                        const uint32_t   iv_n      = h_base + h + 2u;
                        const uint32_t   next_slot = (h + 2u) % 3u;
                        const dma_addr_t adr_n     = ssm_st_base + (uint64_t) iv_n * head_state_bytes;
                        dma_queue_push(dma_q, dma_make_data(s_work[next_slot], adr_n),
                                       head_state_bytes, head_state_bytes, head_state_bytes, 1u);
                    } else if (n_npu == 1u && h + 1u == h_per_w) {
                        q35_dec_push_next_pf(dma_q, &out_pf);
                    }

                    __fp16 * const mid_head = vtcm_gdn_mid + (size_t) iv * Q35_GDN_D_HEAD;
                    q35_dec_gdn_norm128_swiglu_head(
                        (const HVX_Vector *) attn_tmp,
                        (const HVX_Vector *) (vtcm_z + (size_t) iv * Q35_GDN_D_HEAD * sizeof(__fp16)),
                        (const HVX_Vector *) w_snorm,
                        (HVX_Vector *) mid_head);

                    if (n_npu == 1u) {
                        m_out->quant_128(mid_head, dctx->vtcm_act_main, iv);
                    }
                }
                if (h_per_w > 0u) {
                    dma_queue_pop(dma_q); // final writeback h_per_w - 1
                }
            }

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            if (n_npu > 1u) {
                if (ith == 0u) {
                    const size_t   mid_off = (size_t) h_start * 256u;
                    const size_t   mid_sz  = (size_t) h_count * 256u;
                    uint32_t       slot    = 0u;
                    const uint32_t st      = q35_comm_t1_allgather_slice(
                        dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                        (const uint8_t *) vtcm_gdn_mid + mid_off, mid_off, mid_sz, &slot);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, vtcm_gdn_mid, 8192u);
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }

                const uint32_t b0 = ith << 2;
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const __fp16 * x_blk = vtcm_gdn_mid + (size_t) (b0 + b) * 128u;
                    m_out->quant_128(x_blk, dctx->vtcm_act_main, b0 + b);
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            }
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_GDN_CONV_REC, (int16_t) il, 1u, 0u);

            // ----------------------------------------------------------------
            // GDN Stage 2c: ssm_out GEMV + in-place residual ADD -> vtcm_cur_h
            //               Overlapped with prefetch of ffn_gate first tiles (n_npu == 1)
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);
            {
                q35_dec_next_pf_t ffn_pf;
                memset(&ffn_pf, 0, sizeof(ffn_pf));
                if (n_npu == 1u) {
                    const q35_dec_mat_t * const m_gate_pf = &lp->m_gate;
                    const uint32_t up_slot  = lp->m_up.tile_row_aligned;
                    const uint32_t ffn_slot = (m_gate_pf->tile_row_aligned > up_slot) ? m_gate_pf->tile_row_aligned : up_slot;
                    const size_t   out_used = (size_t) m_out->n_prefetch * m_out->tile_row_aligned;
                    ffn_pre_tiles = q35_dec_prepare_next_pf(&ffn_pf, m_gate_pf, ffn_slot, w_scratch, out_used, w_avail, false, ith);
                }

                q35_dec_gemv_job_t out_job;
                q35_dec_make_job_mdev(&out_job, m_out, dctx->vtcm_act_main,
                                      (uint8_t *) dctx->vtcm_cur_h, (const uint8_t *) dctx->vtcm_cur_h,
                                      sizeof(__fp16), hvx_tiled_store_row_f16_f16, ith, rank, npu_shift);
                q35_dec_gemv_tiles_chain(dma_q, &out_job, 1u, w_scratch, w_avail, ith, out_pre_tiles, (n_npu == 1u),
                                         NULL, 0u, 0u, (n_npu == 1u) ? &ffn_pf : NULL);
            }
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            if (n_npu > 1u) {
                if (ith == 0u) {
                    const size_t   h_sz   = (Q35_N_EMBD * sizeof(__fp16)) >> npu_shift;
                    const size_t   h_off  = (size_t) rank * h_sz;
                    uint32_t       slot   = 0u;
                    const uint32_t st     = q35_comm_t1_allgather_slice(
                        dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                        (const uint8_t *) dctx->vtcm_cur_h + h_off, h_off, h_sz, &slot);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, dctx->vtcm_cur_h, Q35_N_EMBD * sizeof(__fp16));
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }
            }
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_GDN_OUT, (int16_t) il, 1u, 1u);
        } else {
            const uint32_t attn_idx = il >> 2;

            const float * const w_qnorm = (const float *) (f32_cur + (size_t) (lw->attn_q_norm.off - lw->attn_norm.off));
            const float * const w_knorm = (const float *) (f32_cur + (size_t) (lw->attn_k_norm.off - lw->attn_norm.off));

            const dma_addr_t k_cache_addr  = (dma_addr_t) (dctx->state_addr + sl->k_base_off +
                                             (uint64_t) attn_idx * sl->kv_layer_bytes +
                                             (uint64_t) dctx->seq_id * sl->kv_seq_bytes);
            const dma_addr_t v_cache_addr  = (dma_addr_t) (dctx->state_addr + sl->v_base_off +
                                             (uint64_t) attn_idx * sl->kv_layer_bytes +
                                             (uint64_t) dctx->seq_id * sl->kv_seq_bytes);
            const dma_addr_t kd_cache_addr = kv_is_q8 ? (dma_addr_t) (dctx->state_addr + sl->kd_base_off +
                                             (uint64_t) attn_idx * sl->kvd_layer_bytes +
                                             (uint64_t) dctx->seq_id * sl->kvd_seq_bytes) : 0u;
            const dma_addr_t vd_cache_addr = kv_is_q8 ? (dma_addr_t) (dctx->state_addr + sl->vd_base_off +
                                             (uint64_t) attn_idx * sl->kvd_layer_bytes +
                                             (uint64_t) dctx->seq_id * sl->kvd_seq_bytes) : 0u;

            // ----------------------------------------------------------------
            // Full-Attention Stage 2a: attn_norm + Q/G/K/V GEMV + QK norm/RoPE + KV write
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);

            if (!dctx->emit_logits && il == Q35_N_LAYER - 1u) {
                q35_dec_attn_kv_only_last_layer_impl(
                    dctx, lp, w_anorm, w_knorm, k_cache_addr, v_cache_addr, kd_cache_addr, vd_cache_addr,
                    dma_q, w_scratch, w_avail, ith, &sense, kv_is_q8);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }
                q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_PROJ_ROPE, (int16_t) il, 0u, 0u);
                break;
            }

            const q35_dec_mat_t * const m_q = &lp->m0;
            const q35_dec_mat_t * const m_g = &lp->m1;
            const q35_dec_mat_t * const m_k = &lp->m2;
            const q35_dec_mat_t * const m_v = &lp->m3;

            q35_dec_quant_128_fn_t aux_qfn  = m_q->quant_128;
            bool                   need_aux = false;
            if (m_g->act_fmt != m_q->act_fmt)      { aux_qfn = m_g->quant_128; need_aux = true; }
            else if (m_k->act_fmt != m_q->act_fmt) { aux_qfn = m_k->quant_128; need_aux = true; }
            else if (m_v->act_fmt != m_q->act_fmt) { aux_qfn = m_v->quant_128; need_aux = true; }

            if (need_aux) {
                q35_dec_rms_norm_2560_and_quant_dual(
                    dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
                    dctx->vtcm_act_main, m_q->quant_128,
                    dctx->vtcm_act_aux,  aux_qfn, ith);
            } else {
                q35_dec_rms_norm_2560_and_quant_single(
                    dctx->vtcm_cur_h, w_anorm, dctx->vtcm_norm_h,
                    dctx->vtcm_act_main, m_q->quant_128, ith);
            }
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            uint8_t * const vtcm_q        = dctx->vtcm_gemv_out + 0u;
            uint8_t * const vtcm_g        = dctx->vtcm_gemv_out + 8192u;
            uint8_t * const vtcm_k        = dctx->vtcm_gemv_out + 16384u;
            uint8_t * const vtcm_v        = dctx->vtcm_gemv_out + 18432u;
            __fp16 * const  vtcm_fa_gated = (__fp16 *) (dctx->vtcm_gemv_out + 20480u);

            const uint8_t * const act_g = (m_g->act_fmt == m_q->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;
            const uint8_t * const act_k = (m_k->act_fmt == m_q->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;
            const uint8_t * const act_v = (m_v->act_fmt == m_q->act_fmt) ? dctx->vtcm_act_main : dctx->vtcm_act_aux;

            q35_dec_gemv_job_t attn_jobs[4];
            q35_dec_make_job_mdev(&attn_jobs[0], m_q, dctx->vtcm_act_main, vtcm_q, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_make_job_mdev(&attn_jobs[1], m_g, act_g,               vtcm_g, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_make_job_mdev(&attn_jobs[2], m_k, act_k,               vtcm_k, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_make_job_mdev(&attn_jobs[3], m_v, act_v,               vtcm_v, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_gemv_tiles_chain(dma_q, attn_jobs, 4u, w_scratch, w_avail, ith,
                                     pre_in_tiles, false, NULL, 0u, 0u, NULL);
            pre_in_tiles = 0u;

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            const uint32_t q_count  = Q35_ATTN_N_HEAD    >> npu_shift;
            const uint32_t q_start  = rank * q_count;
            const uint32_t kv_count = Q35_ATTN_N_HEAD_KV >> npu_shift;
            const uint32_t kv_start = rank * kv_count;

            // Q_norm + RoPE, K_norm + RoPE + K_cache DMA, V_cache DMA (rank-local disjoint heads!)
            {
                if (n_npu == 1u) {
                    const uint32_t hq0 = ith << 1;
                    q35_dec_norm256_rope64_inplace((HVX_Vector *) (vtcm_q + (size_t) (hq0 + 0u) * 512u),
                                                   (const HVX_Vector *) w_qnorm, dctx->vtcm_rope_cs);
                    q35_dec_norm256_rope64_inplace((HVX_Vector *) (vtcm_q + (size_t) (hq0 + 1u) * 512u),
                                                   (const HVX_Vector *) w_qnorm, dctx->vtcm_rope_cs);
                } else if (ith < q_count) {
                    q35_dec_norm256_rope64_inplace((HVX_Vector *) (vtcm_q + (size_t) (q_start + ith) * 512u),
                                                   (const HVX_Vector *) w_qnorm, dctx->vtcm_rope_cs);
                }

                if (ith < kv_count) {
                    const uint32_t  hk     = kv_start + ith;
                    uint8_t * const k_head = vtcm_k + (size_t) hk * 512u;
                    q35_dec_norm256_rope64_inplace((HVX_Vector *) k_head,
                                                   (const HVX_Vector *) w_knorm, dctx->vtcm_rope_cs);
                    if (kv_is_q8) {
                        uint8_t * const  k_qs_tmp = w_scratch;
                        __fp16 * const   k_d_tmp  = (__fp16 *) (w_scratch + 256u);
                        const dma_addr_t k_dst    = k_cache_addr  + (uint64_t) hk * sl->kv_head_bytes  + (uint64_t) dctx->kv_slot_base * 256u;
                        const dma_addr_t kd_dst   = kd_cache_addr + (uint64_t) hk * sl->kvd_head_bytes + (uint64_t) dctx->kv_slot_base * 16u;
                        q35_quant_f16_to_planar_q8_256((const HVX_Vector *) k_head, (HVX_Vector *) k_qs_tmp, k_d_tmp);
                        dma_queue_push(dma_q, dma_make_data(k_dst,  k_qs_tmp), 256u, 256u, 256u, 1u);
                        dma_queue_push(dma_q, dma_make_data(kd_dst, k_d_tmp),  16u,  16u,  16u,  1u);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                    } else {
                        const dma_addr_t k_dst = k_cache_addr + (uint64_t) hk * sl->kv_head_bytes +
                                                 (uint64_t) dctx->kv_slot_base * 512u;
                        dma_queue_push(dma_q, dma_make_data(k_dst, k_head), 512u, 512u, 512u, 1u);
                        dma_queue_pop(dma_q);
                    }
                } else if (ith >= 4u && (ith - 4u) < kv_count) {
                    const uint32_t  hv     = kv_start + (ith - 4u);
                    uint8_t * const v_head = vtcm_v + (size_t) hv * 512u;
                    if (kv_is_q8) {
                        uint8_t * const  v_qs_tmp = w_scratch;
                        __fp16 * const   v_d_tmp  = (__fp16 *) (w_scratch + 256u);
                        const dma_addr_t v_dst    = v_cache_addr  + (uint64_t) hv * sl->kv_head_bytes  + (uint64_t) dctx->kv_slot_base * 256u;
                        const dma_addr_t vd_dst   = vd_cache_addr + (uint64_t) hv * sl->kvd_head_bytes + (uint64_t) dctx->kv_slot_base * 16u;
                        q35_quant_f16_to_planar_q8_256((const HVX_Vector *) v_head, (HVX_Vector *) v_qs_tmp, v_d_tmp);
                        dma_queue_push(dma_q, dma_make_data(v_dst,  v_qs_tmp), 256u, 256u, 256u, 1u);
                        dma_queue_push(dma_q, dma_make_data(vd_dst, v_d_tmp),  16u,  16u,  16u,  1u);
                        dma_queue_pop(dma_q);
                        dma_queue_pop(dma_q);
                    } else {
                        const dma_addr_t v_dst = v_cache_addr + (uint64_t) hv * sl->kv_head_bytes +
                                                 (uint64_t) dctx->kv_slot_base * 512u;
                        dma_queue_push(dma_q, dma_make_data(v_dst, v_head), 512u, 512u, 512u, 1u);
                        dma_queue_pop(dma_q);
                    }
                }
            }

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_PROJ_ROPE, (int16_t) il, 1u, 0u);

            // ----------------------------------------------------------------
            // Full-Attention Stage 2b: Split-KV FlashAttention (2 workers/KV head, 1x KV DDR) + SigGLU + Quant
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);

            const q35_dec_mat_t * const m_wo = &lp->m_out;
            uint32_t wo_pre_tiles = 0u;
            {
                const uint32_t splits_shift  = 1u + npu_shift;
                const uint32_t splits_per_kv = 1u << splits_shift;
                const uint32_t fa_workers    = kv_count << splits_shift;
                const size_t   vkq_off       = 176128u; // >= 174,592 B for Q8_0 4-deep KV ring + 32 KB V_f16 + 2 KB kd_f32
                const size_t   ms_off        = vkq_off + 4u * 1024u;

                float * const      vkq_buf = (float *)      (w_scratch + vkq_off);
                HVX_Vector * const ms_buf  = (HVX_Vector *) (w_scratch + ms_off);

                q35_dec_next_pf_t wo_pf;
                memset(&wo_pf, 0, sizeof(wo_pf));
                if (n_npu == 1u) {
                    wo_pre_tiles = q35_dec_prepare_next_pf_lim(&wo_pf, m_wo, m_wo->tile_row_aligned,
                                                               w_scratch, ms_off + 8u * 128u, w_avail, true, ith, 8u);
                }

                if (ith < fa_workers) {
                    const uint32_t kv_h     = kv_start + (ith >> splits_shift);
                    const uint32_t split    = ith & (splits_per_kv - 1u);
                    const uint32_t q_base   = kv_h << 2; // 4 Q heads share this KV head
                    const uint32_t n_kv     = dctx->n_kv_padded;
                    const uint32_t n_blocks = (n_kv + 63u) >> 6;
                    const uint32_t q_blk    = n_blocks >> splits_shift;
                    const uint32_t r_blk    = n_blocks & (splits_per_kv - 1u);
                    const uint32_t b_start  = split * q_blk + ((split < r_blk) ? split : r_blk);
                    const uint32_t b_end    = b_start + q_blk + ((split < r_blk) ? 1u : 0u);

                    const dma_addr_t k_head_ddr = k_cache_addr + (uint64_t) kv_h * sl->kv_head_bytes;
                    const dma_addr_t v_head_ddr = v_cache_addr + (uint64_t) kv_h * sl->kv_head_bytes;
                    const dma_addr_t m_head_ddr = (dma_addr_t) dctx->kq_mask_addr;
                    const q35_dec_next_pf_t * const wo_pf_arg = (n_npu == 1u) ? &wo_pf : NULL;

                    if (kv_is_q8) {
                        const dma_addr_t kd_head_ddr = kd_cache_addr + (uint64_t) kv_h * sl->kvd_head_bytes;
                        const dma_addr_t vd_head_ddr = vd_cache_addr + (uint64_t) kv_h * sl->kvd_head_bytes;
                        q35_dec_fa_split_kv_q8(dma_q, vtcm_q, k_head_ddr, v_head_ddr, kd_head_ddr, vd_head_ddr,
                                               m_head_ddr, q_base, n_kv, b_start, b_end, w_scratch, vkq_buf, ms_buf, wo_pf_arg);
                    } else {
                        q35_dec_fa_split_kv_f16(dma_q, vtcm_q, k_head_ddr, v_head_ddr, m_head_ddr,
                                                q_base, n_kv, b_start, b_end, w_scratch, vkq_buf, ms_buf, wo_pf_arg);
                    }
                } else if (n_npu == 1u) {
                    q35_dec_push_next_pf(dma_q, &wo_pf);
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

                if (n_npu == 1u) {
                    if (ith < fa_workers) {
                        const uint32_t kv_h   = kv_start + (ith >> 1);
                        const uint32_t half   = ith & 1u;
                        const uint32_t q_base = kv_h << 2;

                        const uint8_t * const    peer_scratch = dctx->vtcm_scratch + (size_t) (ith ^ 1u) * dctx->worker_scratch_bytes;
                        const float * const      peer_vkq     = (const float *)      (peer_scratch + vkq_off);
                        const HVX_Vector * const peer_ms      = (const HVX_Vector *) (peer_scratch + ms_off);

                        const uint32_t loc_h0 = half << 1;
                        const uint32_t loc_h1 = loc_h0 + 1u;
                        const uint32_t q_h0   = q_base + loc_h0;
                        const uint32_t q_h1   = q_base + loc_h1;

                        __fp16 * const dst_h0 = vtcm_fa_gated + (size_t) q_h0 * Q35_ATTN_D_HEAD;
                        __fp16 * const dst_h1 = vtcm_fa_gated + (size_t) q_h1 * Q35_ATTN_D_HEAD;

                        q35_dec_fa_merge_finalize_sigglu_head(
                            (const HVX_Vector *) (vkq_buf  + (size_t) loc_h0 * Q35_ATTN_D_HEAD), ms_buf[loc_h0],  ms_buf[4u + loc_h0],
                            (const HVX_Vector *) (peer_vkq + (size_t) loc_h0 * Q35_ATTN_D_HEAD), peer_ms[loc_h0], peer_ms[4u + loc_h0],
                            (const HVX_Vector *) (vtcm_g   + (size_t) q_h0   * 512u),
                            (HVX_Vector *) dst_h0);
                        q35_dec_fa_merge_finalize_sigglu_head(
                            (const HVX_Vector *) (vkq_buf  + (size_t) loc_h1 * Q35_ATTN_D_HEAD), ms_buf[loc_h1],  ms_buf[4u + loc_h1],
                            (const HVX_Vector *) (peer_vkq + (size_t) loc_h1 * Q35_ATTN_D_HEAD), peer_ms[loc_h1], peer_ms[4u + loc_h1],
                            (const HVX_Vector *) (vtcm_g   + (size_t) q_h1   * 512u),
                            (HVX_Vector *) dst_h1);

                        const uint32_t b_base = ith << 2;
                        m_wo->quant_128(dst_h0 + 0u,   dctx->vtcm_act_main, b_base + 0u);
                        m_wo->quant_128(dst_h0 + 128u, dctx->vtcm_act_main, b_base + 1u);
                        m_wo->quant_128(dst_h1 + 0u,   dctx->vtcm_act_main, b_base + 2u);
                        m_wo->quant_128(dst_h1 + 128u, dctx->vtcm_act_main, b_base + 3u);
                    }
                } else if (ith < q_count) {
                    const uint32_t kv_local = ith >> 2;
                    const uint32_t loc_h    = ith & 3u;
                    const uint32_t q_h      = q_start + ith;
                    const uint32_t base_w   = kv_local << splits_shift;
                    __fp16 * const dst_h    = vtcm_fa_gated + (size_t) q_h * Q35_ATTN_D_HEAD;

                    q35_dec_fa_merge_n_finalize_sigglu_head(
                        dctx->vtcm_scratch, dctx->worker_scratch_bytes, vkq_off, ms_off,
                        base_w, splits_per_kv, loc_h,
                        (const HVX_Vector *) (vtcm_g + (size_t) q_h * 512u),
                        (HVX_Vector *) dst_h);
                }
            }

            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            if (n_npu > 1u) {
                if (ith == 0u) {
                    const size_t   fa_off = (size_t) q_start * 512u;
                    const size_t   fa_sz  = (size_t) q_count * 512u;
                    uint32_t       slot   = 0u;
                    const uint32_t st     = q35_comm_t1_allgather_slice(
                        dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                        (const uint8_t *) vtcm_fa_gated + fa_off, fa_off, fa_sz, &slot);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, vtcm_fa_gated, 8192u);
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }

                const uint32_t b_base = ith << 2;
                const __fp16 * dst_h0 = vtcm_fa_gated + (size_t) (ith << 1) * Q35_ATTN_D_HEAD;
                const __fp16 * dst_h1 = dst_h0 + Q35_ATTN_D_HEAD;
                m_wo->quant_128(dst_h0 + 0u,   dctx->vtcm_act_main, b_base + 0u);
                m_wo->quant_128(dst_h0 + 128u, dctx->vtcm_act_main, b_base + 1u);
                m_wo->quant_128(dst_h1 + 0u,   dctx->vtcm_act_main, b_base + 2u);
                m_wo->quant_128(dst_h1 + 128u, dctx->vtcm_act_main, b_base + 3u);
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            }
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_FA_GATE, (int16_t) il, dctx->n_kv_padded, 0u);

            // ----------------------------------------------------------------
            // Full-Attention Stage 2c: attn_wo GEMV + in-place residual ADD -> vtcm_cur_h
            //                          Overlapped with prefetch of ffn_gate first tiles (n_npu == 1)
            // ----------------------------------------------------------------
            q35_dec_stage_begin(env, ith, &snap);
            {
                q35_dec_next_pf_t ffn_pf;
                memset(&ffn_pf, 0, sizeof(ffn_pf));
                if (n_npu == 1u) {
                    const q35_dec_mat_t * const m_gate_pf = &lp->m_gate;
                    const uint32_t up_slot  = lp->m_up.tile_row_aligned;
                    const uint32_t ffn_slot = (m_gate_pf->tile_row_aligned > up_slot) ? m_gate_pf->tile_row_aligned : up_slot;
                    const size_t   wo_used  = (size_t) m_wo->n_prefetch * m_wo->tile_row_aligned;
                    ffn_pre_tiles = q35_dec_prepare_next_pf(&ffn_pf, m_gate_pf, ffn_slot, w_scratch, wo_used, w_avail, false, ith);
                }

                q35_dec_gemv_job_t wo_job;
                q35_dec_make_job_mdev(&wo_job, m_wo, dctx->vtcm_act_main,
                                      (uint8_t *) dctx->vtcm_cur_h, (const uint8_t *) dctx->vtcm_cur_h,
                                      sizeof(__fp16), hvx_tiled_store_row_f16_f16, ith, rank, npu_shift);
                q35_dec_gemv_tiles_chain(dma_q, &wo_job, 1u, w_scratch, w_avail, ith, wo_pre_tiles, (n_npu == 1u),
                                         NULL, 0u, 0u, (n_npu == 1u) ? &ffn_pf : NULL);
            }
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            if (n_npu > 1u) {
                if (ith == 0u) {
                    const size_t   h_sz   = (Q35_N_EMBD * sizeof(__fp16)) >> npu_shift;
                    const size_t   h_off  = (size_t) rank * h_sz;
                    uint32_t       slot   = 0u;
                    const uint32_t st     = q35_comm_t1_allgather_slice(
                        dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                        (const uint8_t *) dctx->vtcm_cur_h + h_off, h_off, h_sz, &slot);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, dctx->vtcm_cur_h, Q35_N_EMBD * sizeof(__fp16));
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }
            }
            q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_OUT, (int16_t) il, 1u, 1u);
        }

        // --------------------------------------------------------------------
        // Stage 2d: post_attn_norm + FFN (gate, up) + SwiGLU + quantize
        // --------------------------------------------------------------------
        q35_dec_stage_begin(env, ith, &snap);

        const q35_dec_mat_t * const m_gate = &lp->m_gate;
        const q35_dec_mat_t * const m_up   = &lp->m_up;
        const q35_dec_mat_t * const m_down = &lp->m_down;

        const bool ffn_need_aux = (m_up->act_fmt != m_gate->act_fmt);
        const bool ffn_use_aux_in = (n_npu == 1u && !ffn_need_aux);
        uint8_t * const ffn_act_in = ffn_use_aux_in ? dctx->vtcm_act_aux : dctx->vtcm_act_main;
        if (ffn_need_aux) {
            q35_dec_rms_norm_2560_and_quant_dual(
                dctx->vtcm_cur_h, w_pnorm, dctx->vtcm_norm_h,
                dctx->vtcm_act_main, m_gate->quant_128,
                dctx->vtcm_act_aux,  m_up->quant_128, ith);
        } else {
            q35_dec_rms_norm_2560_and_quant_single(
                dctx->vtcm_cur_h, w_pnorm, dctx->vtcm_norm_h,
                ffn_act_in, m_gate->quant_128, ith);
        }
        q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

        // vtcm_gemv_out layout for FFN:
        //   [0 .. 18432):     gate [9216] F16 (overwritten in-place by SwiGLU!)
        //   [18432 .. 36864): up   [9216] F16
        uint8_t * const       vtcm_gate = dctx->vtcm_gemv_out + 0u;
        uint8_t * const       vtcm_up   = dctx->vtcm_gemv_out + 18432u;
        const uint8_t * const act_up    = ffn_need_aux ? dctx->vtcm_act_aux : ffn_act_in;

        uint32_t down_pre_tiles = 0u;
        {
            q35_dec_next_pf_t down_pf;
            memset(&down_pf, 0, sizeof(down_pf));
            if (n_npu == 1u) {
                const uint32_t ffn_slot = (m_gate->tile_row_aligned > m_up->tile_row_aligned)
                    ? m_gate->tile_row_aligned : m_up->tile_row_aligned;
                const uint32_t ffn_npf  = q35_dec_choose_npf(ffn_slot, w_avail);
                const size_t   ffn_used = (size_t) ffn_npf * ffn_slot;
                down_pre_tiles = q35_dec_prepare_next_pf(&down_pf, m_down, m_down->tile_row_aligned,
                                                         w_scratch, ffn_used, w_avail, true, ith);
            }

            q35_dec_gemv_job_t ffn_jobs[2];
            q35_dec_make_job_mdev(&ffn_jobs[0], m_gate, ffn_act_in, vtcm_gate, NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_make_job_mdev(&ffn_jobs[1], m_up,   act_up,     vtcm_up,   NULL,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_none, ith, rank, npu_shift);
            q35_dec_gemv_tiles_chain(dma_q, ffn_jobs, 2u, w_scratch, w_avail, ith,
                                     ffn_pre_tiles, false, NULL, 0u, 0u, (n_npu == 1u) ? &down_pf : NULL);
        }

        if (n_npu > 1u) {
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
        }

        {
            const uint32_t ffn_vecs = 144u >> npu_shift;
            const uint32_t ffn_v0   = rank * ffn_vecs;
            const uint32_t v_per_w  = (ffn_vecs + 7u) >> 3;
            const uint32_t my_v0    = ffn_v0 + ith * v_per_w;
            const uint32_t my_v1    = (my_v0 + v_per_w < ffn_v0 + ffn_vecs) ? (my_v0 + v_per_w) : (ffn_v0 + ffn_vecs);
            if (my_v0 < my_v1) {
                q35_dec_swiglu_vec_range_f16(
                    ((const HVX_Vector *) vtcm_gate) + my_v0,
                    ((const HVX_Vector *) vtcm_up)   + my_v0,
                    ((HVX_Vector *)       vtcm_gate) + my_v0,
                    my_v1 - my_v0);
            }

            if (!ffn_use_aux_in) {
                // Wait for all workers to finish reading vtcm_act_main in m_gate/m_up before overwriting it
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            }

            if (n_npu > 1u) {
                if (ith == 0u) {
                    const size_t   g_off = (size_t) ffn_v0 * 128u;
                    const size_t   g_sz  = (size_t) ffn_vecs * 128u;
                    uint32_t       slot  = 0u;
                    const uint32_t st    = q35_comm_t1_allgather_slice(
                        dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                        vtcm_gate + g_off, g_off, g_sz, &slot);
                    if (st != Q35_STATUS_OK) {
                        dctx->status = st;
                    } else {
                        q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, vtcm_gate, 18432u);
                    }
                }
                q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
                if (dctx->status != Q35_STATUS_OK) {
                    return;
                }
            }

            const uint32_t elem0 = ith * 1152u;
            const uint32_t b0    = ith * 9u;
            for (uint32_t b = 0u; b < 9u; ++b) {
                const __fp16 * x_blk = ((const __fp16 *) vtcm_gate) + elem0 + b * 128u;
                m_down->quant_128(x_blk, dctx->vtcm_act_main, b0 + b);
            }
        }
        q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
        q35_dec_stage_end(env, ith, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) il, 1u, 0u);

        // --------------------------------------------------------------------
        // Stage 2e: ffn_down GEMV + in-place residual ADD -> vtcm_cur_h
        //           Overlapped with layer il+1 F32 weight blob + first weight tiles (n_npu == 1)
        // --------------------------------------------------------------------
        q35_dec_stage_begin(env, ith, &snap);

        uint8_t *  pf_dst   = dctx->vtcm_f32_wt[(il + 1u) & 1u];
        dma_addr_t pf_src   = 0u;
        uint32_t   pf_bytes = 0u;
        q35_dec_next_pf_t next_pf;
        memset(&next_pf, 0, sizeof(next_pf));
        const size_t down_used = (size_t) m_down->n_prefetch * m_down->tile_row_aligned;

        if (il + 1u < Q35_N_LAYER) {
            const q35_layer_weights *  nl  = &dir->layers[il + 1u];
            const q35_dec_layer_plan * nlp = &plan->layers[il + 1u];
            pf_src = (dma_addr_t) (wadd[nl->attn_norm.slab_idx] + nl->attn_norm.off);
            if (nl->is_gdn) {
                pf_bytes = (uint32_t) ((nl->ssm_conv1d.off - nl->attn_norm.off) + nl->ssm_conv1d.size);
                if (n_npu == 1u) {
                    const q35_dec_mat_t * const next_m = &nlp->m0;
                    uint32_t nslot = next_m->tile_row_aligned;
                    const uint32_t z_slot = nlp->m1.tile_row_aligned;
                    if (z_slot > nslot) { nslot = z_slot; }
                    if (ith == 0u) {
                        const uint32_t b_slot = nlp->m2.tile_row_aligned;
                        if (b_slot > nslot) { nslot = b_slot; }
                    } else if (ith == 1u) {
                        const uint32_t a_slot = nlp->m3.tile_row_aligned;
                        if (a_slot > nslot) { nslot = a_slot; }
                    }
                    pre_in_tiles = q35_dec_prepare_next_pf(&next_pf, next_m, nslot, w_scratch, down_used, w_avail, false, ith);
                } else {
                    pre_in_tiles = 0u;
                }
            } else {
                pf_bytes = (uint32_t) ((nl->attn_k_norm.off - nl->attn_norm.off) + nl->attn_k_norm.size);
                if (n_npu == 1u && (dctx->emit_logits || il + 1u < Q35_N_LAYER - 1u)) {
                    const q35_dec_mat_t * const next_m = &nlp->m0;
                    uint32_t nslot = next_m->tile_row_aligned;
                    const uint32_t g_slot = nlp->m1.tile_row_aligned;
                    const uint32_t k_slot = nlp->m2.tile_row_aligned;
                    const uint32_t v_slot = nlp->m3.tile_row_aligned;
                    if (g_slot > nslot) { nslot = g_slot; }
                    if (k_slot > nslot) { nslot = k_slot; }
                    if (v_slot > nslot) { nslot = v_slot; }
                    pre_in_tiles = q35_dec_prepare_next_pf(&next_pf, next_m, nslot, w_scratch, down_used, w_avail, false, ith);
                } else {
                    pre_in_tiles = 0u;
                }
            }
        } else {
            pf_src   = (dma_addr_t) (wadd[dir->output_norm.slab_idx] + dir->output_norm.off);
            pf_bytes = dir->output_norm.size;
            if (n_npu == 1u && dctx->emit_logits) {
                const size_t logits_w_sz = (size_t) (Q35_N_VOCAB >> 3) * sizeof(float);
                const size_t w_lm_avail  = w_avail - logits_w_sz;
                pre_in_tiles = q35_dec_prepare_next_pf(&next_pf, &plan->m_lm, plan->m_lm.tile_row_aligned,
                                                       w_scratch, down_used, w_lm_avail, false, ith);
            } else {
                pre_in_tiles = 0u;
            }
        }

        {
            q35_dec_gemv_job_t down_job;
            q35_dec_make_job_mdev(&down_job, m_down, dctx->vtcm_act_main,
                                  (uint8_t *) dctx->vtcm_cur_h, (const uint8_t *) dctx->vtcm_cur_h,
                                  sizeof(__fp16), hvx_tiled_store_row_f16_f16, ith, rank, npu_shift);
            q35_dec_gemv_tiles_chain(dma_q, &down_job, 1u, w_scratch, w_avail, ith, down_pre_tiles, (n_npu == 1u),
                                     pf_dst, pf_src, pf_bytes, (n_npu == 1u) ? &next_pf : NULL);
        }

        q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
        if (n_npu > 1u) {
            if (ith == 0u) {
                const size_t   h_sz   = (Q35_N_EMBD * sizeof(__fp16)) >> npu_shift;
                const size_t   h_off  = (size_t) rank * h_sz;
                uint32_t       slot   = 0u;
                const uint32_t st     = q35_comm_t1_allgather_slice(
                    dma_q, dctx->comm_addr, n_npu, rank, dctx->comm_seq,
                    (const uint8_t *) dctx->vtcm_cur_h + h_off, h_off, h_sz, &slot);
                if (st != Q35_STATUS_OK) {
                    dctx->status = st;
                } else {
                    q35_comm_t1_read_full(dma_q, dctx->comm_addr, slot, dctx->vtcm_cur_h, Q35_N_EMBD * sizeof(__fp16));
                }
            }
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
            if (dctx->status != Q35_STATUS_OK) {
                return;
            }
        }
        q35_dec_stage_end(env, ith, &snap, Q35_STAGE_FFN_DOWN, (int16_t) il, 1u, 1u);
    }

    // ------------------------------------------------------------------------
    // Stage 3: Final output_norm + LM_HEAD -> logits [248320] F32 (bypass DMA to io_arena)
    // ------------------------------------------------------------------------
    if (dctx->emit_logits) {
        q35_dec_stage_begin(env, ith, &snap);
        {
            const float * const       w_onorm = (const float *) dctx->vtcm_f32_wt[Q35_N_LAYER & 1u];

            const uint32_t total_ct     = Q35_N_VOCAB >> 5;  // 7760
            const uint32_t rank_ct      = total_ct >> npu_shift;
            const uint32_t r_ct0        = rank * rank_ct;
            const uint32_t r_ct1        = r_ct0 + rank_ct;
            const uint32_t ct_per_w     = (rank_ct + Q35_N_HVX - 1u) >> 3;
            const uint32_t ct_start     = r_ct0 + ith * ct_per_w;
            const uint32_t ct_end       = (ct_start + ct_per_w < r_ct1) ? (ct_start + ct_per_w) : r_ct1;
            const size_t   max_w_sz     = (size_t) (ct_per_w << 5) * sizeof(float);
            const size_t   w_lm_avail   = w_avail - max_w_sz;
            uint8_t * const vtcm_logits = w_scratch + w_lm_avail;

            const q35_dec_mat_t * const m_lm = &plan->m_lm;

            q35_dec_rms_norm_2560_and_quant_single(
                dctx->vtcm_cur_h, w_onorm, dctx->vtcm_norm_h,
                dctx->vtcm_act_main, m_lm->quant_128, ith);
            q35_decode_barrier_wait(&dctx->barrier, &sense, ith);

            if (ct_start < ct_end) {
                const uint32_t n_pf    = (m_lm->n_prefetch > pre_in_tiles) ? m_lm->n_prefetch : pre_in_tiles;
                uint32_t       push_ct = ct_start + pre_in_tiles;

                for (uint32_t d = 0u; d < n_pf - pre_in_tiles && push_ct < ct_end; ++d, ++push_ct) {
                    dma_queue_push(dma_q,
                                   dma_make_data(w_scratch + (size_t) (pre_in_tiles + d) * m_lm->tile_row_aligned,
                                                 m_lm->w_addr + (uint64_t) push_ct * m_lm->tile_row_stride),
                                   m_lm->aligned_tile_size, m_lm->tile_size, m_lm->tile_size, m_lm->n_k_tiles);
                }

                const q35_vec_dot_32x1_fn_t vec_dot = (q35_vec_dot_32x1_fn_t) m_lm->vec_dot;
                for (uint32_t ct = ct_start; ct < ct_end; ++ct) {
                    const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
                    const size_t    off    = (size_t) (ct - ct_start) * 32u * sizeof(float);
                    vec_dot(Q35_N_EMBD, vtcm_logits + off, w_tile, dctx->vtcm_act_main, 32u, NULL, hvx_tiled_store_row_f32_none);

                    if (push_ct < ct_end) {
                        dma_queue_push(dma_q,
                                       dma_make_data(w_tile, m_lm->w_addr + (uint64_t) push_ct * m_lm->tile_row_stride),
                                       m_lm->aligned_tile_size, m_lm->tile_size, m_lm->tile_size, m_lm->n_k_tiles);
                        ++push_ct;
                    }
                }

                const size_t     my_bytes = (size_t) ((ct_end - ct_start) << 5) * sizeof(float);
                const dma_addr_t dst_ddr  = (dma_addr_t) (dctx->logits_addr + (uint64_t) ct_start * 32u * sizeof(float));
                dma_queue_push(dma_q, dma_make_data(dst_ddr, vtcm_logits), my_bytes, my_bytes, my_bytes, 1u);
                dma_queue_pop(dma_q);
            }
        }
        q35_decode_barrier_wait(&dctx->barrier, &sense, ith);
        q35_dec_stage_end(env, ith, &snap, Q35_STAGE_LM_HEAD, -1, 1u, 0u);
    }
}

static void q35_decode_t1_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_decode_t1_worker_impl(th, nth, ith, data, true);
}

static void q35_decode_t1_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_decode_t1_worker_impl(th, nth, ith, data, false);
}

uint32_t q35_decode_t1_all_layers(q35_step_env * env) {
    struct htp_context *    ctx  = env->ctx;
    const q35_weight_dir *  dir  = env->dir;
    const q35_step_req *    req  = env->req;
    const q35_io_layout *   io   = env->io;
    const q35_decode_plan * plan = env->dec_plan;
    const uint64_t *        wadd = env->weights_addrs;

    const uint32_t T         = req->n_tokens;
    const uint32_t n_outputs = req->n_outputs;
    if (T == 0u || T > 4u || n_outputs > T) {
        return Q35_STATUS_BAD_PARAM;
    }

    const uint64_t io_addr       = (uint64_t) (uintptr_t) env->io_base;
    const uint64_t tokens_addr   = io_addr + io->tokens_off;
    const uint64_t pos_addr      = io_addr + io->pos_off;
    const uint64_t out_rows_addr = io_addr + io->out_rows_off;

    // Partition 8 MB VTCM (all 128B aligned)
    uint8_t * const vtcm = (uint8_t *) ctx->vtcm_base;
    size_t          off  = 0u;

    uint8_t * const    vtcm_tok_tmp  = vtcm + off; off += 128u;
    uint8_t * const    vtcm_pos_tmp  = vtcm + off; off += 128u;
    uint8_t * const    vtcm_out_tmp  = vtcm + off; off += 128u;
    HVX_Vector * const vtcm_rope_cs  = (HVX_Vector *) (vtcm + off); off += 256u;
    __fp16 * const     vtcm_cur_h    = (__fp16 *)     (vtcm + off); off += 8192u;
    __fp16 * const     vtcm_norm_h   = (__fp16 *)     (vtcm + off); off += 8192u;
    uint8_t * const    vtcm_f32_wt0  = vtcm + off; off += 163840u; // 160 KB
    uint8_t * const    vtcm_f32_wt1  = vtcm + off; off += 163840u; // 160 KB
    uint8_t * const    vtcm_act_main = vtcm + off; off += 589824u; // 576 KB
    uint8_t * const    vtcm_act_aux  = vtcm + off; off += 163840u; // 160 KB
    uint8_t * const    vtcm_gemv_out = vtcm + off; off += 65536u;  // 64 KB
    uint8_t * const    vtcm_scratch  = vtcm + off;

    const size_t remain_bytes         = (ctx->vtcm_size > off) ? (ctx->vtcm_size - off) : 0u;
    const size_t worker_scratch_bytes = hex_align_down(remain_bytes >> 3, 128u);
    if (worker_scratch_bytes < 256u * 1024u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    // Batch initial small DMAs: tokens, pos, out_rows, layer 0 F32 weights
    const q35_layer_weights * const l0 = &dir->layers[0];
    const dma_addr_t l0_f32_src = (dma_addr_t) (wadd[l0->attn_norm.slab_idx] + l0->attn_norm.off);
    const uint32_t   l0_f32_len = l0->is_gdn
        ? (uint32_t) ((l0->ssm_conv1d.off - l0->attn_norm.off) + l0->ssm_conv1d.size)
        : (uint32_t) ((l0->attn_k_norm.off - l0->attn_norm.off) + l0->attn_k_norm.size);

    const size_t tok_bytes = (size_t) T * sizeof(int32_t);
    const size_t out_bytes = (size_t) n_outputs * sizeof(int32_t);

    dma_queue * const dma0 = ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_tok_tmp, (dma_addr_t) tokens_addr), tok_bytes, tok_bytes, tok_bytes, 1u);
    dma_queue_push(dma0, dma_make_data(vtcm_pos_tmp, (dma_addr_t) pos_addr),    tok_bytes, tok_bytes, tok_bytes, 1u);
    if (n_outputs > 0u) {
        dma_queue_push(dma0, dma_make_data(vtcm_out_tmp, (dma_addr_t) out_rows_addr), out_bytes, out_bytes, out_bytes, 1u);
    }
    dma_queue_push(dma0, dma_make_data(vtcm_f32_wt0, l0_f32_src), l0_f32_len, l0_f32_len, l0_f32_len, 1u);
    dma_queue_pop(dma0);
    dma_queue_pop(dma0);
    if (n_outputs > 0u) {
        dma_queue_pop(dma0);
    }
    dma_queue_pop(dma0);

    uint32_t tok_ids[4];
    uint32_t pos_ids[4];
    uint32_t out_rows[4];
    for (uint32_t t = 0u; t < T; ++t) {
        tok_ids[t] = q35_read_vtcm_i32(vtcm_tok_tmp, t);
        pos_ids[t] = q35_read_vtcm_i32(vtcm_pos_tmp, t);
    }
    for (uint32_t o = 0u; o < n_outputs; ++o) {
        out_rows[o] = q35_read_vtcm_i32(vtcm_out_tmp, o);
    }

    q35_decode_ctx_t dctx;
    dctx.env                  = env;
    dctx.ctx                  = ctx;
    dctx.dir                  = dir;
    dctx.weights_addrs        = wadd;
    dctx.plan                 = plan;
    dctx.n_npu                = env->n_npu;
    dctx.rank                 = env->rank;
    dctx.npu_shift            = (env->n_npu == 4u) ? 2u : (env->n_npu == 2u ? 1u : 0u);
    dctx.comm_addr            = env->comm_addr;
    dctx.comm_seq             = env->comm_seq;
    dctx.seq_id               = req->seq_id;
    dctx.n_kv_padded          = req->n_kv_padded;
    dctx.state_addr           = env->state_addr;
    dctx.tok_dequant          = plan->tok_dequant;
    dctx.tok_tile_k           = plan->tok_tile_k;
    dctx.tok_n_k_tiles        = plan->tok_n_k_tiles;
    dctx.tok_tile_size        = plan->tok_tile_size;
    dctx.tok_tile_stride      = plan->tok_tile_stride;
    dctx.vtcm_rope_cs         = vtcm_rope_cs;
    dctx.vtcm_cur_h           = vtcm_cur_h;
    dctx.vtcm_norm_h          = vtcm_norm_h;
    dctx.vtcm_f32_wt[0]       = vtcm_f32_wt0;
    dctx.vtcm_f32_wt[1]       = vtcm_f32_wt1;
    dctx.vtcm_act_main        = vtcm_act_main;
    dctx.vtcm_act_aux         = vtcm_act_aux;
    dctx.vtcm_gemv_out        = vtcm_gemv_out;
    dctx.vtcm_scratch         = vtcm_scratch;
    dctx.worker_scratch_bytes = worker_scratch_bytes;

    memcpy(dctx.theta_powers, env->step_ops->theta_powers, sizeof(dctx.theta_powers));

    uint32_t out_idx = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        if (t > 0u) {
            dma_queue_push(dma0, dma_make_data(vtcm_f32_wt0, l0_f32_src), l0_f32_len, l0_f32_len, l0_f32_len, 1u);
            dma_queue_pop(dma0);
        }
        const bool emit = (out_idx < n_outputs && out_rows[out_idx] == t);
        q35_decode_barrier_init(&dctx.barrier);
        dctx.tok_id       = tok_ids[t];
        dctx.pos_id       = pos_ids[t];
        dctx.kv_slot_base = req->kv_slot_base + t;
        dctx.kq_mask_addr = env->scratch_addr + io->kq_mask_off + (uint64_t) t * req->n_kv_padded * sizeof(__fp16);
        dctx.emit_logits  = emit;
        dctx.logits_addr  = io_addr + io->logits_off + (uint64_t) out_idx * Q35_N_VOCAB * sizeof(float);

        dctx.status       = Q35_STATUS_OK;
        q35_spmd_run(ctx, plan->decode_t1_worker, &dctx, Q35_N_HVX);
        if (dctx.status != Q35_STATUS_OK) {
            return dctx.status;
        }
        if (emit) {
            ++out_idx;
        }
    }
    return Q35_STATUS_OK;
}

// ============================================================================
// Prefill Tail Entry 1: Layer 31 crop_last (cur_h[out_row] -> Q/G/FA/Wo/FFN)
// ============================================================================

typedef struct __attribute__((aligned(128))) {
    q35_decode_barrier_t      barrier;
    q35_step_env *           env;
    const q35_layer_weights * lw;
    const uint64_t *          weights_addrs;

    uint32_t   pos_id;
    uint32_t   n_kv_padded;
    dma_addr_t src_h_row;
    dma_addr_t dst_h_row;
    dma_addr_t k_cache_addr;
    dma_addr_t v_cache_addr;
    dma_addr_t kd_cache_addr;
    dma_addr_t vd_cache_addr;
    dma_addr_t kq_mask_row;

    HVX_Vector * vtcm_rope_cs;
    __fp16 *     vtcm_cur_h;
    __fp16 *     vtcm_norm_h;
    uint8_t *    vtcm_f32_wt;
    uint8_t *    vtcm_act_main;
    uint8_t *    vtcm_act_aux;
    uint8_t *    vtcm_gemv_out;
    uint8_t *    vtcm_scratch;
    size_t       worker_scratch_bytes;

    float theta_powers[32] __attribute__((aligned(128)));
} q35_layer31_tail_ctx_t;

static inline __attribute__((always_inline)) void q35_layer31_crop_tail_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        const bool           kv_is_q8) {
    (void) nth;
    q35_layer31_tail_ctx_t *   tctx  = (q35_layer31_tail_ctx_t *) data;
    q35_step_env *             env   = tctx->env;
    const q35_layer_weights *  lw    = tctx->lw;
    const q35_dec_layer_plan * lp    = &env->dec_plan->layers[Q35_N_LAYER - 1u];
    const q35_state_layout *   sl    = env->state_layout;
    dma_queue *                dma_q = th->dma_q;

    uint8_t * const w_scratch = tctx->vtcm_scratch + (size_t) ith * tctx->worker_scratch_bytes;
    const size_t    w_avail   = tctx->worker_scratch_bytes;
    uint32_t        sense     = 0u;
    q35_dec_prof_snap snap;

    const uint8_t * const f32_cur = tctx->vtcm_f32_wt;
    const float * const   w_anorm = (const float *) (f32_cur + 0u);
    const float * const   w_pnorm = (const float *) (f32_cur + (size_t) (lw->post_attn_norm.off - lw->attn_norm.off));
    const float * const   w_qnorm = (const float *) (f32_cur + (size_t) (lw->attn_q_norm.off    - lw->attn_norm.off));
    const uint32_t        row_b   = Q35_N_EMBD * (uint32_t) sizeof(__fp16);

    // Fetch cur_h[out_row] into vtcm_cur_h and compute RoPE cos/sin
    if (ith == 0u) {
        dma_queue_push(dma_q, dma_make_data(tctx->vtcm_cur_h, tctx->src_h_row), row_b, row_b, row_b, 1u);
        q35_dec_rope_sincos_compute(tctx->vtcm_rope_cs, tctx->pos_id, tctx->theta_powers);
        dma_queue_pop(dma_q);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

    // 1. attn_norm + wq/wg + Q_norm+RoPE + Split-KV FA + SigGLU + quant
    q35_dec_stage_begin(env, ith, &snap);

    const q35_dec_mat_t * const m_q  = &lp->m0;
    const q35_dec_mat_t * const m_g  = &lp->m1;
    const q35_dec_mat_t * const m_wo = &lp->m_out;

    const bool qg_need_aux = (m_g->act_fmt != m_q->act_fmt);
    if (qg_need_aux) {
        q35_dec_rms_norm_2560_and_quant_dual(
            tctx->vtcm_cur_h, w_anorm, tctx->vtcm_norm_h,
            tctx->vtcm_act_main, m_q->quant_128,
            tctx->vtcm_act_aux,  m_g->quant_128, ith);
    } else {
        q35_dec_rms_norm_2560_and_quant_single(
            tctx->vtcm_cur_h, w_anorm, tctx->vtcm_norm_h,
            tctx->vtcm_act_main, m_q->quant_128, ith);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

    uint8_t * const       vtcm_q        = tctx->vtcm_gemv_out + 0u;
    uint8_t * const       vtcm_g        = tctx->vtcm_gemv_out + 8192u;
    __fp16 * const        vtcm_fa_gated = (__fp16 *) (tctx->vtcm_gemv_out + 20480u);
    const uint8_t * const act_g         = qg_need_aux ? tctx->vtcm_act_aux : tctx->vtcm_act_main;

    {
        q35_dec_gemv_job_t qg_jobs[2];
        q35_dec_make_job(&qg_jobs[0], m_q, tctx->vtcm_act_main, vtcm_q, NULL,
                         sizeof(__fp16), hvx_tiled_store_row_f16_none, ith);
        q35_dec_make_job(&qg_jobs[1], m_g, act_g,               vtcm_g, NULL,
                         sizeof(__fp16), hvx_tiled_store_row_f16_none, ith);
        q35_dec_gemv_tiles_chain(dma_q, qg_jobs, 2u, w_scratch, w_avail, ith, 0u, false, NULL, 0u, 0u, NULL);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

    {
        const uint32_t hq0 = ith << 1;
        q35_dec_norm256_rope64_inplace((HVX_Vector *) (vtcm_q + (size_t) (hq0 + 0u) * 512u),
                                       (const HVX_Vector *) w_qnorm, tctx->vtcm_rope_cs);
        q35_dec_norm256_rope64_inplace((HVX_Vector *) (vtcm_q + (size_t) (hq0 + 1u) * 512u),
                                       (const HVX_Vector *) w_qnorm, tctx->vtcm_rope_cs);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

    // Split-KV FlashAttention + merge + SigGLU + quantize for attn_wo
    {
        const uint32_t kv_h      = ith >> 1;
        const uint32_t half      = ith & 1u;
        const uint32_t q_base    = kv_h << 2;
        const uint32_t n_kv      = tctx->n_kv_padded;
        const uint32_t n_blocks  = (n_kv + 63u) >> 6;
        const uint32_t b_mid     = (n_blocks + 1u) >> 1;
        const uint32_t b_start   = (half == 0u) ? 0u : b_mid;
        const uint32_t b_end     = (half == 0u) ? b_mid : n_blocks;
        const size_t vkq_off = 176128u;
        const size_t ms_off  = vkq_off + 4u * 1024u;

        float * const      vkq_buf  = (float *)      (w_scratch + vkq_off);
        HVX_Vector * const ms_buf   = (HVX_Vector *) (w_scratch + ms_off);

        const dma_addr_t k_head_ddr = tctx->k_cache_addr + (uint64_t) kv_h * sl->kv_head_bytes;
        const dma_addr_t v_head_ddr = tctx->v_cache_addr + (uint64_t) kv_h * sl->kv_head_bytes;
        const dma_addr_t m_head_ddr = tctx->kq_mask_row;

        if (kv_is_q8) {
            const dma_addr_t kd_head_ddr = tctx->kd_cache_addr + (uint64_t) kv_h * sl->kvd_head_bytes;
            const dma_addr_t vd_head_ddr = tctx->vd_cache_addr + (uint64_t) kv_h * sl->kvd_head_bytes;
            q35_dec_fa_split_kv_q8(dma_q, vtcm_q, k_head_ddr, v_head_ddr, kd_head_ddr, vd_head_ddr,
                                   m_head_ddr, q_base, n_kv, b_start, b_end, w_scratch, vkq_buf, ms_buf, NULL);
        } else {
            q35_dec_fa_split_kv_f16(dma_q, vtcm_q, k_head_ddr, v_head_ddr, m_head_ddr,
                                    q_base, n_kv, b_start, b_end, w_scratch, vkq_buf, ms_buf, NULL);
        }
        q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

        const uint8_t * const    peer_scratch = tctx->vtcm_scratch + (size_t) (ith ^ 1u) * tctx->worker_scratch_bytes;
        const float * const      peer_vkq     = (const float *)      (peer_scratch + vkq_off);
        const HVX_Vector * const peer_ms      = (const HVX_Vector *) (peer_scratch + ms_off);

        const uint32_t loc_h0 = half << 1;
        const uint32_t loc_h1 = loc_h0 + 1u;
        const uint32_t q_h0   = q_base + loc_h0;
        const uint32_t q_h1   = q_base + loc_h1;

        __fp16 * const dst_h0 = vtcm_fa_gated + (size_t) q_h0 * Q35_ATTN_D_HEAD;
        __fp16 * const dst_h1 = vtcm_fa_gated + (size_t) q_h1 * Q35_ATTN_D_HEAD;

        q35_dec_fa_merge_finalize_sigglu_head(
            (const HVX_Vector *) (vkq_buf  + (size_t) loc_h0 * Q35_ATTN_D_HEAD), ms_buf[loc_h0],  ms_buf[4u + loc_h0],
            (const HVX_Vector *) (peer_vkq + (size_t) loc_h0 * Q35_ATTN_D_HEAD), peer_ms[loc_h0], peer_ms[4u + loc_h0],
            (const HVX_Vector *) (vtcm_g   + (size_t) q_h0   * 512u),
            (HVX_Vector *) dst_h0);
        q35_dec_fa_merge_finalize_sigglu_head(
            (const HVX_Vector *) (vkq_buf  + (size_t) loc_h1 * Q35_ATTN_D_HEAD), ms_buf[loc_h1],  ms_buf[4u + loc_h1],
            (const HVX_Vector *) (peer_vkq + (size_t) loc_h1 * Q35_ATTN_D_HEAD), peer_ms[loc_h1], peer_ms[4u + loc_h1],
            (const HVX_Vector *) (vtcm_g   + (size_t) q_h1   * 512u),
            (HVX_Vector *) dst_h1);

        const uint32_t b_base = ith << 2;
        m_wo->quant_128(dst_h0 + 0u,   tctx->vtcm_act_main, b_base + 0u);
        m_wo->quant_128(dst_h0 + 128u, tctx->vtcm_act_main, b_base + 1u);
        m_wo->quant_128(dst_h1 + 0u,   tctx->vtcm_act_main, b_base + 2u);
        m_wo->quant_128(dst_h1 + 128u, tctx->vtcm_act_main, b_base + 3u);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);
    q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_FA_GATE, (int16_t) (Q35_N_LAYER - 1u), tctx->n_kv_padded, 0u);

    // 2. attn_wo + residual -> vtcm_cur_h
    q35_dec_stage_begin(env, ith, &snap);
    {
        q35_dec_gemv_job_t wo_job;
        q35_dec_make_job(&wo_job, m_wo, tctx->vtcm_act_main,
                         (uint8_t *) tctx->vtcm_cur_h, (const uint8_t *) tctx->vtcm_cur_h,
                         sizeof(__fp16), hvx_tiled_store_row_f16_f16, ith);
        q35_dec_gemv_tiles_chain(dma_q, &wo_job, 1u, w_scratch, w_avail, ith, 0u, false, NULL, 0u, 0u, NULL);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);
    q35_dec_stage_end(env, ith, &snap, Q35_STAGE_ATTN_OUT, (int16_t) (Q35_N_LAYER - 1u), 1u, 1u);

    // 3. post_attn_norm + FFN gate/up + SwiGLU + quant
    q35_dec_stage_begin(env, ith, &snap);

    const q35_dec_mat_t * const m_gate = &lp->m_gate;
    const q35_dec_mat_t * const m_up   = &lp->m_up;
    const q35_dec_mat_t * const m_down = &lp->m_down;

    const bool ffn_need_aux = (m_up->act_fmt != m_gate->act_fmt);
    if (ffn_need_aux) {
        q35_dec_rms_norm_2560_and_quant_dual(
            tctx->vtcm_cur_h, w_pnorm, tctx->vtcm_norm_h,
            tctx->vtcm_act_main, m_gate->quant_128,
            tctx->vtcm_act_aux,  m_up->quant_128, ith);
    } else {
        q35_dec_rms_norm_2560_and_quant_single(
            tctx->vtcm_cur_h, w_pnorm, tctx->vtcm_norm_h,
            tctx->vtcm_act_main, m_gate->quant_128, ith);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

    uint8_t * const       vtcm_gate = tctx->vtcm_gemv_out + 0u;
    uint8_t * const       vtcm_up   = tctx->vtcm_gemv_out + 18432u;
    const uint8_t * const act_up    = ffn_need_aux ? tctx->vtcm_act_aux : tctx->vtcm_act_main;

    {
        q35_dec_gemv_job_t ffn_jobs[2];
        q35_dec_make_job(&ffn_jobs[0], m_gate, tctx->vtcm_act_main, vtcm_gate, NULL,
                         sizeof(__fp16), hvx_tiled_store_row_f16_none, ith);
        q35_dec_make_job(&ffn_jobs[1], m_up,   act_up,              vtcm_up,   NULL,
                         sizeof(__fp16), hvx_tiled_store_row_f16_none, ith);
        q35_dec_gemv_tiles_chain(dma_q, ffn_jobs, 2u, w_scratch, w_avail, ith, 0u, false, NULL, 0u, 0u, NULL);
    }

    {
        const uint32_t elem0 = ith * 1152u;
        const uint32_t vec0  = ith * 18u;
        q35_dec_swiglu_vec_range_f16(
            ((const HVX_Vector *) vtcm_gate) + vec0,
            ((const HVX_Vector *) vtcm_up)   + vec0,
            ((HVX_Vector *)       vtcm_gate) + vec0,
            18u);

        q35_decode_barrier_wait(&tctx->barrier, &sense, ith);

        const uint32_t b0 = ith * 9u;
        for (uint32_t b = 0u; b < 9u; ++b) {
            const __fp16 * x_blk = ((const __fp16 *) vtcm_gate) + elem0 + b * 128u;
            m_down->quant_128(x_blk, tctx->vtcm_act_main, b0 + b);
        }
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);
    q35_dec_stage_end(env, ith, &snap, Q35_STAGE_FFN_GATE_UP, (int16_t) (Q35_N_LAYER - 1u), 1u, 0u);

    // 4. ffn_down + residual -> vtcm_cur_h -> DDR dst_h_row
    q35_dec_stage_begin(env, ith, &snap);
    {
        q35_dec_gemv_job_t down_job;
        q35_dec_make_job(&down_job, m_down, tctx->vtcm_act_main,
                         (uint8_t *) tctx->vtcm_cur_h, (const uint8_t *) tctx->vtcm_cur_h,
                         sizeof(__fp16), hvx_tiled_store_row_f16_f16, ith);
        q35_dec_gemv_tiles_chain(dma_q, &down_job, 1u, w_scratch, w_avail, ith, 0u, false, NULL, 0u, 0u, NULL);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);
    if (ith == 0u) {
        dma_queue_push(dma_q, dma_make_data(tctx->dst_h_row, tctx->vtcm_cur_h), row_b, row_b, row_b, 1u);
        dma_queue_pop(dma_q);
    }
    q35_decode_barrier_wait(&tctx->barrier, &sense, ith);
    q35_dec_stage_end(env, ith, &snap, Q35_STAGE_FFN_DOWN, (int16_t) (Q35_N_LAYER - 1u), 1u, 1u);
}

static void q35_layer31_crop_tail_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_layer31_crop_tail_worker_impl(th, nth, ith, data, true);
}

static void q35_layer31_crop_tail_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_layer31_crop_tail_worker_impl(th, nth, ith, data, false);
}

uint32_t q35_stage_layer31_crop_tail(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint64_t                  k_cache_addr,
        uint64_t                  v_cache_addr,
        uint64_t                  kd_cache_addr,
        uint64_t                  vd_cache_addr,
        uint64_t                  out_rows_addr,
        uint64_t                  pos_out_addr,
        uint64_t                  kq_mask_out_addr,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io) {
    if (!env || !env->dec_plan || !env->dec_plan->can_run || !env->dec_plan->crop_tail_worker) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    struct htp_context * ctx       = env->ctx;
    const q35_step_req * req       = env->req;
    const uint64_t *     wadd      = env->weights_addrs;
    const uint32_t       n_outputs = req->n_outputs;

    if (n_outputs == 0u) {
        return Q35_STATUS_OK;
    }
    if (ctx->n_hvx != Q35_N_HVX || ctx->vtcm_size < 4u * 1024u * 1024u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const size_t idx_buf_bytes = hex_round_up((size_t) n_outputs * sizeof(int32_t), 128u);

    uint8_t * const vtcm = (uint8_t *) ctx->vtcm_base;
    size_t          off  = 0u;

    uint8_t * const    vtcm_out_rows = vtcm + off; off += idx_buf_bytes;
    uint8_t * const    vtcm_pos_out  = vtcm + off; off += idx_buf_bytes;
    HVX_Vector * const vtcm_rope_cs  = (HVX_Vector *) (vtcm + off); off += 256u;
    __fp16 * const     vtcm_cur_h    = (__fp16 *)     (vtcm + off); off += 8192u;
    __fp16 * const     vtcm_norm_h   = (__fp16 *)     (vtcm + off); off += 8192u;
    uint8_t * const    vtcm_f32_wt   = vtcm + off; off += 163840u;
    uint8_t * const    vtcm_act_main = vtcm + off; off += 589824u;
    uint8_t * const    vtcm_act_aux  = vtcm + off; off += 163840u;
    uint8_t * const    vtcm_gemv_out = vtcm + off; off += 65536u;
    uint8_t * const    vtcm_scratch  = vtcm + off;

    const size_t remain_bytes         = (ctx->vtcm_size > off) ? (ctx->vtcm_size - off) : 0u;
    const size_t worker_scratch_bytes = hex_align_down(remain_bytes >> 3, 128u);
    if (worker_scratch_bytes < 256u * 1024u ||
        !q35_dec_f32_span_ok(&lw->attn_norm, &lw->attn_k_norm) ||
        !q35_dec_wt_supported(&lw->attn_wq, worker_scratch_bytes) ||
        !q35_dec_wt_supported(&lw->attn_wg, worker_scratch_bytes) ||
        !q35_dec_wt_supported(&lw->attn_wo, worker_scratch_bytes) ||
        !q35_dec_wt_supported(&lw->ffn_gate, worker_scratch_bytes) ||
        !q35_dec_wt_supported(&lw->ffn_up, worker_scratch_bytes) ||
        !q35_dec_wt_supported(&lw->ffn_down, worker_scratch_bytes)) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const dma_addr_t f32_src   = (dma_addr_t) (wadd[lw->attn_norm.slab_idx] + lw->attn_norm.off);
    const uint32_t   f32_len   = (uint32_t) ((lw->attn_k_norm.off - lw->attn_norm.off) + lw->attn_k_norm.size);
    const size_t     idx_bytes = (size_t) n_outputs * sizeof(int32_t);

    dma_queue * const dma0 = ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_out_rows, (dma_addr_t) out_rows_addr), idx_bytes, idx_bytes, idx_bytes, 1u);
    dma_queue_push(dma0, dma_make_data(vtcm_pos_out,  (dma_addr_t) pos_out_addr),  idx_bytes, idx_bytes, idx_bytes, 1u);
    dma_queue_push(dma0, dma_make_data(vtcm_f32_wt,   f32_src),                    f32_len,   f32_len,   f32_len,   1u);
    dma_queue_pop(dma0);
    dma_queue_pop(dma0);
    dma_queue_pop(dma0);

    q35_layer31_tail_ctx_t tctx;
    tctx.env                  = env;
    tctx.lw                   = lw;
    tctx.weights_addrs        = wadd;
    tctx.n_kv_padded          = req->n_kv_padded;
    tctx.k_cache_addr         = (dma_addr_t) k_cache_addr;
    tctx.v_cache_addr         = (dma_addr_t) v_cache_addr;
    tctx.kd_cache_addr        = (dma_addr_t) kd_cache_addr;
    tctx.vd_cache_addr        = (dma_addr_t) vd_cache_addr;
    tctx.vtcm_rope_cs         = vtcm_rope_cs;
    tctx.vtcm_cur_h           = vtcm_cur_h;
    tctx.vtcm_norm_h          = vtcm_norm_h;
    tctx.vtcm_f32_wt          = vtcm_f32_wt;
    tctx.vtcm_act_main        = vtcm_act_main;
    tctx.vtcm_act_aux         = vtcm_act_aux;
    tctx.vtcm_gemv_out        = vtcm_gemv_out;
    tctx.vtcm_scratch         = vtcm_scratch;
    tctx.worker_scratch_bytes = worker_scratch_bytes;

    memcpy(tctx.theta_powers, env->step_ops->theta_powers, sizeof(tctx.theta_powers));

    const uint64_t cur_h_addr = *cur_h_addr_io;
    const uint64_t alt_h_addr = *alt_h_addr_io;
    const uint64_t row_bytes  = (uint64_t) Q35_N_EMBD * sizeof(__fp16);

    for (uint32_t o = 0u; o < n_outputs; ++o) {
        const uint32_t row_idx = q35_read_vtcm_i32(vtcm_out_rows, o);
        const uint32_t pos_id  = q35_read_vtcm_i32(vtcm_pos_out,  o);
        q35_decode_barrier_init(&tctx.barrier);
        tctx.pos_id      = pos_id;
        tctx.src_h_row   = (dma_addr_t) (cur_h_addr + (uint64_t) row_idx * row_bytes);
        tctx.dst_h_row   = (dma_addr_t) (alt_h_addr + (uint64_t) o * row_bytes);
        tctx.kq_mask_row = (dma_addr_t) (kq_mask_out_addr + (uint64_t) row_idx * req->n_kv_padded * sizeof(__fp16));
        q35_spmd_run(ctx, env->dec_plan->crop_tail_worker, &tctx, Q35_N_HVX);
    }

    *cur_h_addr_io = alt_h_addr;
    *alt_h_addr_io = cur_h_addr;
    return Q35_STATUS_OK;
}

// ============================================================================
// Prefill Tail Entry 2: output_norm + LM_HEAD (n_outputs >= 1, bypass DMA)
// ============================================================================

typedef struct __attribute__((aligned(128))) {
    q35_decode_barrier_t barrier;
    q35_dec_mat_t        m_lm;
    uint64_t             cur_h_addr;
    uint64_t             logits_addr;
    uint32_t             n_outputs;
    uint32_t             rank;
    uint32_t             npu_shift;
    __fp16 *             vtcm_cur_h;
    __fp16 *             vtcm_norm_h;
    const float *        vtcm_w_onorm;
    uint8_t *            vtcm_act_main;
    uint8_t *            vtcm_scratch;
    size_t               worker_scratch_bytes;
} q35_lm_head_ctx_t;

static void q35_lm_head_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    q35_lm_head_ctx_t * lctx  = (q35_lm_head_ctx_t *) data;
    dma_queue *         dma_q = th->dma_q;

    uint8_t * const w_scratch = lctx->vtcm_scratch + (size_t) ith * lctx->worker_scratch_bytes;
    const size_t    w_avail   = lctx->worker_scratch_bytes;
    uint32_t        sense     = 0u;

    const uint32_t total_ct     = Q35_N_VOCAB >> 5;
    const uint32_t rank_ct      = total_ct >> lctx->npu_shift;
    const uint32_t r_ct0        = lctx->rank * rank_ct;
    const uint32_t r_ct1        = r_ct0 + rank_ct;
    const uint32_t ct_per_w     = (rank_ct + Q35_N_HVX - 1u) >> 3;
    const uint32_t ct_start     = r_ct0 + ith * ct_per_w;
    const uint32_t ct_end       = (ct_start + ct_per_w < r_ct1) ? (ct_start + ct_per_w) : r_ct1;
    const size_t   max_w_sz     = (size_t) (ct_per_w << 5) * sizeof(float);
    const size_t   w_lm_avail   = w_avail - max_w_sz;
    uint8_t * const vtcm_logits = w_scratch + w_lm_avail;

    const uint32_t n_pf     = lctx->m_lm.n_prefetch;
    const uint32_t row_b    = Q35_N_EMBD * (uint32_t) sizeof(__fp16);
    const uint64_t log_row  = (uint64_t) Q35_N_VOCAB * sizeof(float);
    const q35_vec_dot_32x1_fn_t vec_dot = (q35_vec_dot_32x1_fn_t) lctx->m_lm.vec_dot;

    for (uint32_t o = 0u; o < lctx->n_outputs; ++o) {
        if (ith == 0u) {
            const dma_addr_t src_row = (dma_addr_t) (lctx->cur_h_addr + (uint64_t) o * row_b);
            dma_queue_push(dma_q, dma_make_data(lctx->vtcm_cur_h, src_row), row_b, row_b, row_b, 1u);
            dma_queue_pop(dma_q);
        }
        q35_decode_barrier_wait(&lctx->barrier, &sense, ith);

        q35_dec_rms_norm_2560_and_quant_worker(
            lctx->vtcm_cur_h, lctx->vtcm_w_onorm, lctx->vtcm_norm_h,
            lctx->vtcm_act_main, lctx->m_lm.act_fmt,
            NULL, lctx->m_lm.act_fmt, false, ith);
        q35_decode_barrier_wait(&lctx->barrier, &sense, ith);

        if (ct_start < ct_end) {
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0u; d < n_pf && push_ct < ct_end; ++d, ++push_ct) {
                dma_queue_push(dma_q,
                               dma_make_data(w_scratch + (size_t) d * lctx->m_lm.tile_row_aligned,
                                             lctx->m_lm.w_addr + (uint64_t) push_ct * lctx->m_lm.tile_row_stride),
                               lctx->m_lm.aligned_tile_size, lctx->m_lm.tile_size,
                               lctx->m_lm.tile_size, lctx->m_lm.n_k_tiles);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ++ct) {
                const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
                const size_t    off    = (size_t) (ct - ct_start) * 32u * sizeof(float);
                vec_dot(Q35_N_EMBD, vtcm_logits + off, w_tile, lctx->vtcm_act_main, 32u, NULL, hvx_tiled_store_row_f32_none);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q,
                                   dma_make_data(w_tile, lctx->m_lm.w_addr + (uint64_t) push_ct * lctx->m_lm.tile_row_stride),
                                   lctx->m_lm.aligned_tile_size, lctx->m_lm.tile_size,
                                   lctx->m_lm.tile_size, lctx->m_lm.n_k_tiles);
                    ++push_ct;
                }
            }

            const size_t     my_bytes = (size_t) ((ct_end - ct_start) << 5) * sizeof(float);
            const dma_addr_t dst_ddr  = (dma_addr_t) (lctx->logits_addr + (uint64_t) o * log_row + (uint64_t) ct_start * 32u * sizeof(float));
            dma_queue_push(dma_q, dma_make_data(dst_ddr, vtcm_logits), my_bytes, my_bytes, my_bytes, 1u);
            dma_queue_pop(dma_q);
        }
        q35_decode_barrier_wait(&lctx->barrier, &sense, ith);
    }
}

uint32_t q35_stage_output_norm_lm_head(
        q35_step_env * env,
        uint64_t        cur_h_addr,
        uint64_t        logits_addr,
        uint32_t        n_outputs) {
    struct htp_context *   ctx     = env->ctx;
    const q35_weight_dir * dir     = env->dir;
    const uint64_t *       wadd    = env->weights_addrs;
    const q35_wt_desc *    lm_desc = dir->has_lm_head ? &dir->lm_head : &dir->tok_embd;

    if (n_outputs == 0u) {
        return Q35_STATUS_OK;
    }
    if (ctx->n_hvx != Q35_N_HVX || ctx->vtcm_size < 4u * 1024u * 1024u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    uint8_t * const vtcm = (uint8_t *) ctx->vtcm_base;
    size_t          off  = 0u;

    __fp16 * const  vtcm_cur_h    = (__fp16 *) (vtcm + off); off += 8192u;
    __fp16 * const  vtcm_norm_h   = (__fp16 *) (vtcm + off); off += 8192u;
    uint8_t * const vtcm_w_onorm  = vtcm + off;              off += 16384u;
    uint8_t * const vtcm_act_main = vtcm + off;              off += 163840u;
    uint8_t * const vtcm_scratch  = vtcm + off;

    const uint32_t npu_shift            = (env->n_npu == 4u) ? 2u : (env->n_npu == 2u ? 1u : 0u);
    const uint32_t rank_ct              = (Q35_N_VOCAB >> 5) >> npu_shift;
    const uint32_t ct_per_w             = (rank_ct + Q35_N_HVX - 1u) >> 3;
    const size_t   remain_bytes         = (ctx->vtcm_size > off) ? (ctx->vtcm_size - off) : 0u;
    const size_t   worker_scratch_bytes = hex_align_down(remain_bytes >> 3, 128u);
    const size_t   logits_w_sz          = (size_t) (ct_per_w << 5) * sizeof(float);
    if (worker_scratch_bytes < logits_w_sz + 128u * 1024u ||
        !q35_dec_wt_supported(lm_desc, worker_scratch_bytes - logits_w_sz)) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const dma_addr_t onorm_src = (dma_addr_t) (wadd[dir->output_norm.slab_idx] + dir->output_norm.off);
    const uint32_t   onorm_len = dir->output_norm.size;
    dma_queue * const dma0 = ctx->dma[0];
    dma_queue_push(dma0, dma_make_data(vtcm_w_onorm, onorm_src), onorm_len, onorm_len, onorm_len, 1u);
    dma_queue_pop(dma0);

    q35_lm_head_ctx_t lctx;
    q35_decode_barrier_init(&lctx.barrier);
    q35_dec_init_mat(&lctx.m_lm, wadd, lm_desc, worker_scratch_bytes - logits_w_sz);
    lctx.cur_h_addr           = cur_h_addr;
    lctx.logits_addr          = logits_addr;
    lctx.n_outputs            = n_outputs;
    lctx.rank                 = env->rank;
    lctx.npu_shift            = npu_shift;
    lctx.vtcm_cur_h           = vtcm_cur_h;
    lctx.vtcm_norm_h          = vtcm_norm_h;
    lctx.vtcm_w_onorm         = (const float *) vtcm_w_onorm;
    lctx.vtcm_act_main        = vtcm_act_main;
    lctx.vtcm_scratch         = vtcm_scratch;
    lctx.worker_scratch_bytes = worker_scratch_bytes;

    q35_spmd_run(ctx, q35_lm_head_worker, &lctx, Q35_N_HVX);
    return Q35_STATUS_OK;
}

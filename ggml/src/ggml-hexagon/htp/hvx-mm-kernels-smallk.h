#ifndef HVX_MM_KERNELS_SMALLK_H
#define HVX_MM_KERNELS_SMALLK_H

// Tiny-K batched MUL_MAT on HVX: dst[q, n] = sum_{k < K} S[k, q] * L[k, n] (K <= 8, Q <= 4, N >= 32, F32/F16).
// S is the short operand (Q columns of K), L is the long operand (N columns of K).
// Two operand orders (HTP_MM_FLAG_SWAP):
//   swap = 0: S = src0, L = src1, dst [Q, N] is interleaved (n * Q + q)
//   swap = 1: S = src1, L = src0, dst [N, Q] has one row of N values per q
// Each work unit is (batch, CB columns of L) run through a double-buffered DMA pipeline:
//   1. gather-transpose L to SoA rows (widen F16 to F32) and broadcast S
//   2. acc[q] = sum_k bcast(S[k, q]) * L_k in F32
//   3. convert to F16 and/or gather-interleave (swap = 0, Q > 1), then DMA out

#include "dma-pipeline.h"

struct smallk_tables {
    HVX_Vector off_base;                  // lane l = l * (l_f16 ? 2 : 4) * K
    HVX_Vector tab[HTP_MM_SMALLK_MAX_Q];  // gather offsets for interleaved output
} __attribute__((aligned(128)));

struct htp_mm_smallk_context {
    struct htp_ops_context *            octx;
    const struct htp_mm_kernel_params * kparams;
    struct htp_mm_smallk_vtcm_layout    L;
    const struct smallk_tables *        tables;

    uint8_t * vtcm_base;

    uint32_t K;
    uint32_t Q;
    uint32_t N;
    uint32_t CB;
    uint32_t ncb;
    uint32_t swap;

    uint32_t unit_start;
    uint32_t units;
    uint32_t units_per_hvx;
};

struct smallk_state {
    const struct htp_mm_kernel_params * kparams;
    const struct htp_tensor *           src0;
    const struct htp_tensor *           src1;
    const struct htp_tensor *           dst;

    uint8_t * xh;
    uint8_t * soa;
    uint8_t * bc;
    uint8_t * acc;
    uint8_t * h16;

    uint32_t K;
    uint32_t Q;
    uint32_t N;
    uint32_t CB;
    uint32_t ncb;
    uint32_t swap;
    uint32_t dst_f16;
    uint32_t dst_es;
    uint32_t l_f16;                    // L operand is F16
    uint32_t s_f16;                    // S operand is F16
    uint32_t l_es;                     // bytes per L element
    uint32_t s_es;                     // bytes per S element

    // task cursor
    uint32_t unit;
    uint32_t unit_end;
    uint32_t b;
    uint32_t cb;

    const struct smallk_tables * tables;
};

// Byte offsets into SoA rows for output vectors 0..Q-1 of interleaved [n * Q + q] layout (group g adds g * 128).
static inline void smallk_build_interleave_tables(HVX_Vector * tab, uint32_t Q, uint32_t CB, bool dst_f16) {
    // Element e = 32 * k + l (words) or 64 * k + l (halfwords) is value (q = e % Q, n = e / Q).
    // Step q and n instead of dividing.
    uint32_t q = 0;
    uint32_t n = 0;
    if (dst_f16) {
        int16_t * th = (int16_t *) tab;
        for (uint32_t k = 0; k < Q; k++) {
            for (uint32_t l = 0; l < 64; l++) {
                th[k * 64 + l] = (int16_t) ((q * CB + n) * 2);
                if (++q == Q) {
                    q = 0;
                    n++;
                }
            }
        }
    } else {
        int32_t * tw = (int32_t *) tab;
        for (uint32_t k = 0; k < Q; k++) {
            for (uint32_t l = 0; l < 32; l++) {
                tw[k * 32 + l] = (int32_t) ((q * CB + n) * sizeof(float));
                if (++q == Q) {
                    q = 0;
                    n++;
                }
            }
        }
    }
}

static inline void smallk_batch_bases(
    const struct smallk_state * s,
    uint32_t b,
    dma_addr_t * sbase,
    dma_addr_t * lbase,
    dma_addr_t * dbase
) {
    const struct htp_mm_kernel_params * kp = s->kparams;

    const uint32_t b3  = fastdiv(b, &kp->div_ne12);
    const uint32_t b2  = b - b3 * s->src1->ne[2];
    const uint32_t i02 = fastdiv(b2, &kp->div_r2);
    const uint32_t i03 = fastdiv(b3, &kp->div_r3);

    const dma_addr_t a0 = s->src0->data + i02 * s->src0->nb[2] + i03 * s->src0->nb[3];
    const dma_addr_t a1 = s->src1->data + b2  * s->src1->nb[2] + b3  * s->src1->nb[3];

    *sbase = s->swap ? a1 : a0;
    *lbase = s->swap ? a0 : a1;
    *dbase = s->dst->data + b2 * s->dst->nb[2] + b3 * s->dst->nb[3];
}

static bool smallk_next_task(void * ctx, struct dma_pipe_task * task) {
    struct smallk_state * s = (struct smallk_state *) ctx;
    if (s->unit >= s->unit_end) {
        return false;
    }

    const uint32_t c0 = s->cb * s->CB;

    task->row = s->unit;
    task->off = c0;
    task->len = MIN(s->CB, s->N - c0);
    task->aux = s->b;

    s->unit++;
    if (++s->cb == s->ncb) {
        s->cb = 0;
        s->b++;
    }
    return true;
}

static void smallk_push_in(
    dma_queue * dma_q,
    void * ctx,
    const struct dma_pipe_task * task,
    void * in0_spad,
    void * in1_spad
) {
    struct smallk_state * s = (struct smallk_state *) ctx;

    dma_addr_t sbase, lbase, dbase;
    smallk_batch_bases(s, task->aux, &sbase, &lbase, &dbase);

    const size_t x_bytes = (size_t) task->len * s->K * s->l_es;
    dma_queue_push(dma_q, dma_make_data(in0_spad, lbase + task->off * s->K * s->l_es),
                   x_bytes, x_bytes, x_bytes, 1);

    const size_t s_bytes = (size_t) s->Q * s->K * s->s_es;
    dma_queue_push(dma_q, dma_make_data(in1_spad, sbase), s_bytes, s_bytes, s_bytes, 1);
}

static void smallk_push_out(
    dma_queue * dma_q,
    void * ctx,
    const struct dma_pipe_task * task,
    void * out_spad
) {
    struct smallk_state * s = (struct smallk_state *) ctx;

    dma_addr_t sbase, lbase, dbase;
    smallk_batch_bases(s, task->aux, &sbase, &lbase, &dbase);

    if (!s->swap) {
        // [Q, N] is dense: one contiguous block of len * Q values
        const size_t bytes = (size_t) task->len * s->Q * s->dst_es;
        const dma_addr_t dst_addr = dbase + task->off * s->dst->nb[1];
        dma_queue_push(dma_q, dma_make_data(dst_addr, out_spad), bytes, bytes, bytes, 1);
    } else {
        // one row of len values per q
        const size_t row_bytes = (size_t) task->len * s->dst_es;
        const dma_addr_t dst_addr = dbase + task->off * s->dst_es;
        dma_queue_push(dma_q, dma_make_data(dst_addr, out_spad), s->dst->nb[1], (size_t) s->CB * s->dst_es,
                       row_bytes, s->Q);
    }
}

// acc[q][v] = sum_k bc[q][k] * soa[k][v]. Called with a literal K so the k loops are fully unrolled and nothing spills.
static inline __attribute__((always_inline)) void smallk_axpy(
    const uint32_t K,
    const uint32_t Q,
    const uint32_t nv,
    const uint32_t CBv,
    const HVX_Vector * soa,
    const HVX_Vector * bc,
    HVX_Vector * acc
) {
    for (uint32_t v = 0; v < nv; v++) {
        HVX_Vector x[HTP_MM_SMALLK_MAX_K];
        for (uint32_t k = 0; k < K; k++) {
            x[k] = soa[k * CBv + v];
        }
        for (uint32_t q = 0; q < Q; q++) {
#if __HVX_ARCH__ < 79
            HVX_Vector a = Q6_Vqf32_vmpy_VsfVsf(x[0], bc[q * K]);
            for (uint32_t k = 1; k < K; k++) {
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(x[k], bc[q * K + k]));
            }
            acc[q * CBv + v] = Q6_Vsf_equals_Vqf32(a);
#else
            HVX_Vector a = Q6_Vsf_vmpy_VsfVsf(x[0], bc[q * K]);
            for (uint32_t k = 1; k < K; k++) {
                a = Q6_Vsf_vadd_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(x[k], bc[q * K + k]));
            }
            acc[q * CBv + v] = a;
#endif
        }
    }
}

static void __attribute__((noinline)) smallk_axpy_dispatch(
    uint32_t K,
    uint32_t Q,
    uint32_t nv,
    uint32_t CBv,
    const HVX_Vector * soa,
    const HVX_Vector * bc,
    HVX_Vector * acc
) {
    switch (K) {
        case 1: smallk_axpy(1, Q, nv, CBv, soa, bc, acc); break;
        case 2: smallk_axpy(2, Q, nv, CBv, soa, bc, acc); break;
        case 3: smallk_axpy(3, Q, nv, CBv, soa, bc, acc); break;
        case 4: smallk_axpy(4, Q, nv, CBv, soa, bc, acc); break;
        case 5: smallk_axpy(5, Q, nv, CBv, soa, bc, acc); break;
        case 6: smallk_axpy(6, Q, nv, CBv, soa, bc, acc); break;
        case 7: smallk_axpy(7, Q, nv, CBv, soa, bc, acc); break;
        default: smallk_axpy(8, Q, nv, CBv, soa, bc, acc); break;
    }
}

static inline __attribute__((always_inline)) void smallk_compute_impl(
    void * ctx,
    const struct dma_pipe_task * task,
    void * out_spad,
    void * in0_spad,
    void * in1_spad,
    const bool l_f16,
    const bool s_f16,
    const bool dst_f16
) {
    struct smallk_state * s = (struct smallk_state *) ctx;

    const uint32_t K   = s->K;
    const uint32_t Q   = s->Q;
    const uint32_t CB  = s->CB;
    const uint32_t CBv = CB / 32;
    const uint32_t len = task->len;
    const uint32_t nv  = ((len + 63) / 64) * 2;   // 32-column vectors covering len, always even (F16 packs pairs)

    const uint8_t * x_tile = (const uint8_t *) in0_spad;
    const uint8_t * s_tile = (const uint8_t *) in1_spad;

    HVX_Vector * soa = (HVX_Vector *) s->soa;
    HVX_Vector * bc  = (HVX_Vector *) s->bc;

    // 1. K-contiguous L columns -> one vector per (k, 32 columns); S values -> full vectors.
    // A 32-column F32 tile and a 64-column F16 tile both span K * 128 bytes, so the tile is walked in K * 128 steps.
    const uint32_t x_mu = K * 128 - 1;
    HVX_Vector *   xh   = (HVX_Vector *) s->xh;
    const uint32_t CBh  = CBv / 2;

    const HVX_Vector off_base = s->tables->off_base;
    if (l_f16) {
        for (uint32_t p = 0; p < nv / 2; p++) {
            const uint8_t * xp = x_tile + (size_t) p * K * 128;
            for (uint32_t k = 0; k < K; k++) {
                const HVX_Vector off = Q6_Vh_vadd_VhVh(off_base, Q6_Vh_vsplat_R((int) (2 * k)));
                Q6_vgather_ARMVh(&xh[k * CBh + p], (size_t) xp, x_mu, off);
            }
        }
    } else {
        for (uint32_t v = 0; v < nv; v++) {
            const uint8_t * xv = x_tile + (size_t) v * K * 128;
            for (uint32_t k = 0; k < K; k++) {
                const HVX_Vector off = Q6_Vw_vadd_VwVw(off_base, Q6_V_vsplat_R(4 * k));
                Q6_vgather_ARMVw(&soa[k * CBv + v], (size_t) xv, x_mu, off);
            }
        }
    }

    if (s_f16) {
        for (uint32_t i = 0; i < Q * K; i++) {
            Q6_vgather_ARMVh(&bc[i], (size_t) s_tile, 127, Q6_Vh_vsplat_R((int) (2 * i)));
        }
    } else {
        for (uint32_t i = 0; i < Q * K; i++) {
            Q6_vgather_ARMVw(&bc[i], (size_t) s_tile, 127, Q6_V_vsplat_R(4 * i));
        }
    }
    hvx_gather_sync(bc);

    // Widen F16 operands to F32 (lo = first 32 lanes, hi = last 32 lanes).
    if (l_f16) {
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t p = 0; p < nv / 2; p++) {
                const HVX_VectorPair w = hvx_vec_f16_to_f32(xh[k * CBh + p]);
                soa[k * CBv + 2 * p + 0] = Q6_V_lo_W(w);
                soa[k * CBv + 2 * p + 1] = Q6_V_hi_W(w);
            }
        }
    }
    if (s_f16) {
        for (uint32_t i = 0; i < Q * K; i++) {
            bc[i] = Q6_V_lo_W(hvx_vec_f16_to_f32(bc[i]));  // every lane holds the same value
        }
    }

    // 2. results go straight into the output tile when its rows are the result rows (Q == 1, or one dst row per q)
    const bool direct = (Q == 1) || s->swap;

    HVX_Vector * out_v = (HVX_Vector *) out_spad;
    HVX_Vector * acc_v = (HVX_Vector *) ((dst_f16 || !direct) ? s->acc : (uint8_t *) out_spad);

    smallk_axpy_dispatch(K, Q, nv, CBv, soa, bc, acc_v);

    // 3. F16 conversion; two 32-column F32 vectors become one 64-column F16 vector
    HVX_Vector * res_v = acc_v;
    if (dst_f16) {
        HVX_Vector * h_v = (HVX_Vector *) (direct ? (uint8_t *) out_spad : s->h16);
        for (uint32_t q = 0; q < Q; q++) {
            for (uint32_t p = 0; p < nv / 2; p++) {
                h_v[q * CBh + p] = hvx_vec_f32_to_f16(acc_v[q * CBv + 2 * p], acc_v[q * CBv + 2 * p + 1]);
            }
        }
        res_v = h_v;
    }

    if (direct) {
        return;
    }

    // 4. interleave [q][n] rows into [n * Q + q] via gathers (barrier keeps stores above before gathers).
    __asm__ volatile("" ::: "memory");

    const HVX_Vector * tab = s->tables->tab;
    if (dst_f16) {
        const uint32_t nw = (len * Q + 63) / 64;
        const uint32_t mu = Q * CB * 2 - 1;
        for (uint32_t w = 0, g = 0; w < nw; g++) {
            const HVX_Vector add = Q6_Vh_vsplat_R((int) (g * 128));
            for (uint32_t k = 0; k < Q && w < nw; k++, w++) {
                Q6_vgather_ARMVh(&out_v[w], (size_t) res_v, mu, Q6_Vh_vadd_VhVh(tab[k], add));
            }
        }
    } else {
        const uint32_t nw = (len * Q + 31) / 32;
        const uint32_t mu = Q * CB * sizeof(float) - 1;
        for (uint32_t w = 0, g = 0; w < nw; g++) {
            const HVX_Vector add = Q6_V_vsplat_R((int) (g * 128));
            for (uint32_t k = 0; k < Q && w < nw; k++, w++) {
                Q6_vgather_ARMVw(&out_v[w], (size_t) res_v, mu, Q6_Vw_vadd_VwVw(tab[k], add));
            }
        }
    }
    hvx_gather_sync(out_spad);
}

#define SMALLK_DEFINE_COMPUTE(NAME, L_F16, S_F16, D_F16)                                       \
    static void __attribute__((noinline)) NAME(                                                \
        void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0, void * in1 \
    ) {                                                                                        \
        smallk_compute_impl(ctx, task, out_spad, in0, in1, L_F16, S_F16, D_F16);               \
    }

SMALLK_DEFINE_COMPUTE(smallk_compute_f32_f32_f32, false, false, false)
SMALLK_DEFINE_COMPUTE(smallk_compute_f32_f32_f16, false, false, true)
SMALLK_DEFINE_COMPUTE(smallk_compute_f32_f16_f32, false, true,  false)
SMALLK_DEFINE_COMPUTE(smallk_compute_f32_f16_f16, false, true,  true)
SMALLK_DEFINE_COMPUTE(smallk_compute_f16_f32_f32, true,  false, false)
SMALLK_DEFINE_COMPUTE(smallk_compute_f16_f32_f16, true,  false, true)
SMALLK_DEFINE_COMPUTE(smallk_compute_f16_f16_f32, true,  true,  false)
SMALLK_DEFINE_COMPUTE(smallk_compute_f16_f16_f16, true,  true,  true)

#undef SMALLK_DEFINE_COMPUTE

static const dma_pipe_compute_io2_fn smallk_compute_fns[8] = {
    smallk_compute_f32_f32_f32,
    smallk_compute_f32_f32_f16,
    smallk_compute_f32_f16_f32,
    smallk_compute_f32_f16_f16,
    smallk_compute_f16_f32_f32,
    smallk_compute_f16_f32_f16,
    smallk_compute_f16_f16_f32,
    smallk_compute_f16_f16_f16,
};

static void hvx_mm_smallk_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_mm_smallk_context * c = (const struct htp_mm_smallk_context *) data;

    const uint32_t u0 = c->unit_start + c->units_per_hvx * ith;
    const uint32_t u1 = MIN(u0 + c->units_per_hvx, c->unit_start + c->units);
    if (u0 >= u1) {
        return;
    }

    const struct htp_mm_smallk_vtcm_layout * L = &c->L;
    uint8_t * base = c->vtcm_base;

    void * in0[2] = { base + L->off_x + (size_t) (2 * ith + 0) * L->x_bytes,
                      base + L->off_x + (size_t) (2 * ith + 1) * L->x_bytes };
    void * in1[2] = { base + L->off_s + (size_t) (2 * ith + 0) * L->s_bytes,
                      base + L->off_s + (size_t) (2 * ith + 1) * L->s_bytes };
    void * out[2] = { base + L->off_out + (size_t) (2 * ith + 0) * L->out_bytes,
                      base + L->off_out + (size_t) (2 * ith + 1) * L->out_bytes };

    struct htp_ops_context * octx = c->octx;

    struct smallk_state s;
    s.kparams  = c->kparams;
    s.src0     = octx->src[0];
    s.src1     = octx->src[1];
    s.dst      = octx->dst;
    s.xh       = base + L->off_xh  + (size_t) ith * L->xh_bytes;
    s.soa      = base + L->off_soa + (size_t) ith * L->soa_bytes;
    s.bc       = base + L->off_bc  + (size_t) ith * L->bc_bytes;
    s.acc      = base + L->off_acc + (size_t) ith * L->acc_bytes;
    s.h16      = base + L->off_h16 + (size_t) ith * L->h16_bytes;
    s.K        = c->K;
    s.Q        = c->Q;
    s.N        = c->N;
    s.CB       = c->CB;
    s.ncb      = c->ncb;
    s.swap     = c->swap;
    s.dst_f16  = (s.dst->type == HTP_TYPE_F16);
    s.dst_es   = s.dst_f16 ? sizeof(__fp16) : sizeof(float);
    {
        const struct htp_tensor * st = c->swap ? s.src1 : s.src0;
        const struct htp_tensor * lt = c->swap ? s.src0 : s.src1;
        s.s_f16 = (st->type == HTP_TYPE_F16);
        s.l_f16 = (lt->type == HTP_TYPE_F16);
        s.s_es  = s.s_f16 ? sizeof(__fp16) : sizeof(float);
        s.l_es  = s.l_f16 ? sizeof(__fp16) : sizeof(float);
    }
    s.unit     = u0;
    s.unit_end = u1;
    s.b        = u0 / c->ncb;
    s.cb       = u0 - s.b * c->ncb;
    s.tables   = c->tables;

    const dma_pipe_compute_io2_fn compute_fn =
        smallk_compute_fns[((uint32_t) s.l_f16 << 2) | ((uint32_t) s.s_f16 << 1) | (uint32_t) s.dst_f16];

    dma_pipe_io2_run(th->dma_q, th->trace, &s, in0, in1, out,
                     smallk_next_task, smallk_push_in, compute_fn, smallk_push_out);

    FARF(HIGH, "smallk %d/%d: K %u Q %u N %u CB %u units %u:%u\n", ith, nth, s.K, s.Q, s.N, s.CB, u0, u1);
}

int hvx_mm_smallk_matmul(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t swap = (kparams->flags & HTP_MM_FLAG_SWAP) ? 1 : 0;

    uint32_t unit_start = 0;
    uint32_t units      = ne12 * ne13 * kparams->n_chunk;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            units, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        unit_start = range.start;
        units      = range.count;
    }

    if (units == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN((uint32_t) kparams->n_hvx, units))) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t n_hvx = octx->n_hvx;

    struct htp_mm_smallk_context c;
    c.octx       = octx;
    c.kparams    = kparams;
    c.vtcm_base  = (uint8_t *) octx->ctx->vtcm_base;
    c.K          = ne00;
    c.Q          = swap ? ne11 : ne01;
    c.N          = swap ? ne01 : ne11;
    c.CB         = (uint32_t) kparams->m_chunk;
    c.ncb        = kparams->n_chunk;
    c.swap       = swap;
    c.unit_start = unit_start;
    c.units      = units;
    c.units_per_hvx = fastdiv(units + n_hvx - 1, &octx->n_hvx_div);

    htp_mm_smallk_vtcm_layout_build(&c.L, c.K, c.Q, c.CB, n_hvx);

    if (octx->ctx->vtcm_size < c.L.total) {
        FARF(ERROR, "matmul-smallk : current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, c.L.total);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (!octx->ctx->ddr_spad_base || octx->ctx->ddr_spad_size < sizeof(struct smallk_tables)) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    struct smallk_tables * tables = (struct smallk_tables *) octx->ctx->ddr_spad_base;
    const bool l_f16   = ((swap ? src0 : src1)->type == HTP_TYPE_F16);
    const bool dst_f16 = (dst->type == HTP_TYPE_F16);
    tables->off_base = l_f16 ? hvx_vec_gather_offsets_h(2 * c.K) : hvx_vec_gather_offsets_w(4 * c.K);
    if (!swap && c.Q > 1) {
        smallk_build_interleave_tables(tables->tab, c.Q, c.CB, dst_f16);
    }
    c.tables = tables;

    FARF(HIGH, "matmul-smallk : K %u Q %u N %u CB %u swap %u batches %u units %u (0x%p, 0x%p, 0x%p)\n",
         c.K, c.Q, c.N, c.CB, swap, ne12 * ne13, units, src0->data, src1->data, dst->data);

    work_queue_run(octx->ctx->hvx_queue, hvx_mm_smallk_worker, &c, n_hvx);

    return HTP_STATUS_OK;
}

#undef SMALLK_MUL_F32
#undef SMALLK_ADD_F32

#endif // HVX_MM_KERNELS_SMALLK_H

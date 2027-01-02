#include <HAP_farf.h>
#include <HAP_perf.h>

#include <string.h>

#include "dma-queue.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "conv-transpose-1d-ops.h"

struct htp_conv_transpose_1d_context {
    struct htp_ops_context *                           octx;
    const struct htp_conv_transpose_1d_kernel_params * kparams;
    struct htp_conv_transpose_1d_vtcm_layout           layout;

    uint8_t * vtcm_x;
    uint8_t * vtcm_w;
    uint8_t * vtcm_acc;
    uint8_t * vtcm_out;
    uint8_t * vtcm_tail;

    uint32_t K;
    uint32_t Cout;
    uint32_t Cin;
    uint32_t L_in;
    uint32_t s0;
    uint32_t oc_start;
    uint32_t oc_count;
    uint32_t oc_per_hvx;
    bool     is_f16;
};

static inline void ct1d_push_ic_block(
    dma_queue * dma_q,
    const struct htp_tensor * src0,
    const struct htp_tensor * src1,
    uint8_t * x_dst,
    uint8_t * w_dst,
    size_t x_row_bytes,
    size_t w_row_bytes,
    uint32_t oc0,
    uint32_t oc_n,
    uint32_t t0,
    uint32_t t_len,
    uint32_t ic0,
    uint32_t ic_n,
    uint32_t K,
    uint32_t w_elem_size
) {
    const dma_addr_t x_src = src1->data + (size_t) ic0 * src1->nb[1] + (size_t) t0 * sizeof(float);
    const dma_addr_t w_src = src0->data + (size_t) ic0 * src0->nb[2] + (size_t) oc0 * src0->nb[1];
    dma_queue_push(dma_q, dma_make_data(x_dst, x_src), x_row_bytes, src1->nb[1], (size_t) t_len * sizeof(float), ic_n);
    dma_queue_push(dma_q, dma_make_data(w_dst, w_src), w_row_bytes, src0->nb[2], (size_t) oc_n * K * w_elem_size, ic_n);
}

static void __attribute__((noinline)) ct1d_accum_block(
    HVX_Vector * restrict acc_v,
    uint8_t * restrict x_buf,
    const uint8_t * restrict w_buf,
    size_t x_row_bytes,
    size_t w_row_bytes,
    uint32_t ic_n,
    uint32_t oc_n,
    uint32_t K,
    uint32_t nvec_t,
    bool is_f16
) {
    const uint32_t ok_total = oc_n * K;

    if (is_f16 && nvec_t == 4) {
        // Pack 4 F32 vectors into 2 shuffled F16 vectors in-place for widening 64-lane FMA
        for (uint32_t ic_i = 0; ic_i < ic_n; ic_i++) {
            HVX_Vector * vx = (HVX_Vector *) (x_buf + (size_t) ic_i * x_row_bytes);
            const HVX_Vector h0 = hvx_vec_f32_to_f16_shuff(vx[0], vx[1]);
            const HVX_Vector h1 = hvx_vec_f32_to_f16_shuff(vx[2], vx[3]);
            vx[0] = h0;
            vx[1] = h1;
        }
        for (uint32_t ok = 0; ok < ok_total; ok++) {
            HVX_Vector * restrict ak = acc_v + (size_t) ok * 4;
            HVX_Vector a0 = ak[0];
            HVX_Vector a1 = ak[1];
            HVX_Vector a2 = ak[2];
            HVX_Vector a3 = ak[3];
            const uint8_t * restrict wp = w_buf + (size_t) ok * sizeof(uint16_t);
            const uint8_t * restrict xp = x_buf;
            for (uint32_t ic_i = 0; ic_i < ic_n; ic_i++) {
                const HVX_Vector vw = Q6_Vh_vsplat_R(*(const uint16_t *) wp);
                const HVX_Vector * vx = (const HVX_Vector *) xp;
                const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(vx[0], vw);
                const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(vx[1], vw);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_lo_W(p0));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_hi_W(p0));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_lo_W(p1));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_hi_W(p1));
                wp += w_row_bytes;
                xp += x_row_bytes;
            }
            ak[0] = a0;
            ak[1] = a1;
            ak[2] = a2;
            ak[3] = a3;
        }
        return;
    }

    if (nvec_t == 4) {
        for (uint32_t ok = 0; ok < ok_total; ok++) {
            HVX_Vector * restrict ak = acc_v + (size_t) ok * 4;
            HVX_Vector a0 = ak[0];
            HVX_Vector a1 = ak[1];
            HVX_Vector a2 = ak[2];
            HVX_Vector a3 = ak[3];
            const uint8_t * restrict wp = w_buf + (size_t) ok * sizeof(float);
            const uint8_t * restrict xp = x_buf;
            for (uint32_t ic_i = 0; ic_i < ic_n; ic_i++) {
                const HVX_Vector vw = hvx_vec_splat_f32(*(const float *) wp);
                const HVX_Vector * vx = (const HVX_Vector *) xp;
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx[0], vw));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx[1], vw));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx[2], vw));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx[3], vw));
                wp += w_row_bytes;
                xp += x_row_bytes;
            }
            ak[0] = a0;
            ak[1] = a1;
            ak[2] = a2;
            ak[3] = a3;
        }
        return;
    }

    for (uint32_t ok = 0; ok < ok_total; ok++) {
        HVX_Vector * restrict ak = acc_v + (size_t) ok * nvec_t;
        const size_t w_off = (size_t) ok * (is_f16 ? sizeof(__fp16) : sizeof(float));
        for (uint32_t ic_i = 0; ic_i < ic_n; ic_i++) {
            const uint8_t * wp = w_buf + (size_t) ic_i * w_row_bytes + w_off;
            const float wval = is_f16 ? (float) (*(const __fp16 *) wp) : (*(const float *) wp);
            const HVX_Vector vw = hvx_vec_splat_f32(wval);
            const HVX_Vector * vx = (const HVX_Vector *) (x_buf + (size_t) ic_i * x_row_bytes);
            for (uint32_t v = 0; v < nvec_t; v++) {
                ak[v] = Q6_Vqf32_vadd_Vqf32Vqf32(ak[v], Q6_Vqf32_vmpy_VsfVsf(vx[v], vw));
            }
        }
    }
}

static void conv_transpose_1d_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_conv_transpose_1d_context * cctx = (const struct htp_conv_transpose_1d_context *) data;
    const struct htp_ops_context * octx = cctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    const struct htp_conv_transpose_1d_kernel_params * kp = cctx->kparams;
    const struct htp_conv_transpose_1d_vtcm_layout * L = &cctx->layout;

    const uint32_t oc_start = cctx->oc_start + cctx->oc_per_hvx * ith;
    const uint32_t oc_end   = MIN(oc_start + cctx->oc_per_hvx, cctx->oc_start + cctx->oc_count);
    if (oc_start >= oc_end) {
        return;
    }

    uint8_t * x_base    = cctx->vtcm_x    + ith * L->x_per_hvx;
    uint8_t * w_base    = cctx->vtcm_w    + ith * L->w_per_hvx;
    uint8_t * x_buf[2]  = { x_base, x_base + L->x_buf_bytes };
    uint8_t * w_buf[2]  = { w_base, w_base + L->w_buf_bytes };

    HVX_Vector * acc_v     = (HVX_Vector *) (cctx->vtcm_acc  + ith * L->acc_per_hvx);
    float *      out_f     = (float *)      (cctx->vtcm_out  + ith * L->out_per_hvx);
    uint8_t *    tail_base = cctx->vtcm_tail + ith * L->tail_per_hvx;

    const uint32_t K       = cctx->K;
    const uint32_t Cin     = cctx->Cin;
    const uint32_t L_in    = cctx->L_in;
    const uint32_t s0      = cctx->s0;
    const uint32_t t_tile  = kp->t_tile;
    const uint32_t ic_blk  = kp->ic_blk;
    const uint32_t oc_blk  = kp->oc_blk;
    const uint32_t overlap = (K > s0) ? (K - s0) : 0;

    dma_queue * dma_q = th->dma_q;

    for (uint32_t oc0 = oc_start; oc0 < oc_end; oc0 += oc_blk) {
        const uint32_t oc_n = MIN(oc_blk, oc_end - oc0);

        for (uint32_t t0 = 0; t0 < L_in; t0 += t_tile) {
            const uint32_t t_len   = MIN(t_tile, L_in - t0);
            const uint32_t nvec_t  = (t_len + 31) / 32;
            const bool     is_last = (t0 + t_len == L_in);

            const HVX_Vector vzero = Q6_V_vzero();
            const uint32_t acc_nvecs = oc_n * K * nvec_t;
            for (uint32_t i = 0; i < acc_nvecs; i++) {
                acc_v[i] = vzero;
            }

            // Double-buffered DMA over input channels, sharing x across oc_n output channels
            uint32_t ic0  = 0;
            uint32_t ic_n = MIN(ic_blk, Cin);
            uint32_t cur  = 0;
            ct1d_push_ic_block(dma_q, src0, src1, x_buf[cur], w_buf[cur],
                               L->x_row_bytes, L->w_row_bytes,
                               oc0, oc_n, t0, t_len, ic0, ic_n, K, kp->w_elem_size);

            while (ic0 < Cin) {
                const uint32_t next_ic0 = ic0 + ic_n;
                const uint32_t next_buf = cur ^ 1;
                if (next_ic0 < Cin) {
                    const uint32_t next_ic_n = MIN(ic_blk, Cin - next_ic0);
                    ct1d_push_ic_block(dma_q, src0, src1, x_buf[next_buf], w_buf[next_buf],
                                       L->x_row_bytes, L->w_row_bytes,
                                       oc0, oc_n, t0, t_len, next_ic0, next_ic_n, K, kp->w_elem_size);
                }

                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);

                ct1d_accum_block(acc_v, x_buf[cur], w_buf[cur],
                                 L->x_row_bytes, L->w_row_bytes,
                                 ic_n, oc_n, K, nvec_t, cctx->is_f16);

                ic0  = next_ic0;
                ic_n = MIN(ic_blk, Cin - ic0);
                cur  = next_buf;
            }

            for (uint32_t i = 0; i < acc_nvecs; i++) {
                acc_v[i] = Q6_Vsf_equals_Vqf32(acc_v[i]);
            }

            const uint32_t total_tile_out = (t_len - 1) * s0 + K;
            const uint32_t write_len      = is_last ? total_tile_out : (t_len * s0);
            const uint32_t acc_stride     = nvec_t * 32;
            const float *  acc_f          = (const float *) acc_v;

            for (uint32_t o = 0; o < oc_n; o++) {
                float * tail_f = (float *) (tail_base + (size_t) o * L->tail_oc_bytes);
                memset(out_f, 0, (size_t) total_tile_out * sizeof(float));
                if (t0 > 0 && overlap > 0) {
                    memcpy(out_f, tail_f, (size_t) overlap * sizeof(float));
                }

                const float * acc_oc = acc_f + (size_t) o * K * acc_stride;
                for (uint32_t k = 0; k < K; k++) {
                    const float * restrict ak = acc_oc + (size_t) k * acc_stride;
                    for (uint32_t t = 0; t < t_len; t++) {
                        out_f[t * s0 + k] += ak[t];
                    }
                }

                if (!is_last && overlap > 0) {
                    memcpy(tail_f, out_f + write_len, (size_t) overlap * sizeof(float));
                }

                const dma_addr_t dst_addr = dst->data + (size_t) (oc0 + o) * dst->nb[1] + (size_t) t0 * s0 * sizeof(float);
                dma_sync_write(dma_q, dst_addr, out_f, (size_t) write_len * sizeof(float));
            }
        }
    }
}

int op_conv_transpose_1d(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    const struct htp_conv_transpose_1d_kernel_params * kp =
        (const struct htp_conv_transpose_1d_kernel_params *) octx->kernel_params;

    if ((src0->type != HTP_TYPE_F16 && src0->type != HTP_TYPE_F32) ||
        src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t K    = src0->ne[0];
    const uint32_t Cout = src0->ne[1];
    const uint32_t Cin  = src0->ne[2];
    const uint32_t L_in = src1->ne[0];
    const uint32_t s0   = (uint32_t) octx->op_params[0];

    uint32_t oc_start = 0;
    uint32_t oc_count = Cout;
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            Cout, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        oc_start = range.start;
        oc_count = range.count;
    }
    if (oc_count == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kp->n_hvx, oc_count))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct htp_conv_transpose_1d_vtcm_layout layout = { 0 };
    if (!htp_conv_transpose_1d_vtcm_layout_build(&layout, K, s0, kp->t_tile, kp->ic_blk, kp->oc_blk, kp->w_elem_size, n_hvx, octx->ctx->vtcm_size)) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    struct htp_conv_transpose_1d_context cctx = {
        .octx       = octx,
        .kparams    = kp,
        .layout     = layout,
        .vtcm_x     = VTCM_LAYOUT_PTR(uint8_t, base, layout.off_x),
        .vtcm_w     = VTCM_LAYOUT_PTR(uint8_t, base, layout.off_w),
        .vtcm_acc   = VTCM_LAYOUT_PTR(uint8_t, base, layout.off_acc),
        .vtcm_out   = VTCM_LAYOUT_PTR(uint8_t, base, layout.off_out),
        .vtcm_tail  = VTCM_LAYOUT_PTR(uint8_t, base, layout.off_tail),
        .K          = K,
        .Cout       = Cout,
        .Cin        = Cin,
        .L_in       = L_in,
        .s0         = s0,
        .oc_start   = oc_start,
        .oc_count   = oc_count,
        .oc_per_hvx = fastdiv(oc_count + n_hvx - 1, &octx->n_hvx_div),
        .is_f16     = (src0->type == HTP_TYPE_F16),
    };

    work_queue_run(octx->ctx->hvx_queue, conv_transpose_1d_thread, &cctx, n_hvx);
    return HTP_STATUS_OK;
}

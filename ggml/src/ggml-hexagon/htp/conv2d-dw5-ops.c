// HVX + DMA kernel for 5x5 stride-1 pad-2 dilation-1 depthwise conv (f16/f32 weights, inputs, and outputs).

#include "conv2d-ops.h"
#include "dma-pipeline.h"
#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-base.h"
#include "hvx-copy.h"

#include <HAP_farf.h>

typedef void (*conv_2d_dw5_prep_weights_fn)(const void * restrict, HVX_Vector * restrict);
typedef void (*conv_2d_dw5_plane_fn)(const uint8_t * restrict, const HVX_Vector * restrict, void * restrict, uint32_t, uint32_t, uint32_t);

struct conv_2d_dw5_hvx_context {
    struct htp_ops_context *          octx;
    struct htp_conv2d_dw5_vtcm_layout layout;
    conv_2d_dw5_prep_weights_fn       prep_weights_fn;
    conv_2d_dw5_plane_fn              plane_fn;
    uint32_t                          weight_bytes;
    uint32_t                          halo_offset;
    uint32_t                          plane_start;
    uint32_t                          plane_count;
    uint32_t                          planes_per_thread;
};

// Zero both source slots once per thread; DMA only writes the interior, so the 2-pixel halo stays zero.
static __attribute__((noinline)) void conv_2d_dw5_clear(uint8_t * restrict data, uint32_t bytes) {
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t offset = 0; offset < bytes; offset += VLEN) {
        *(HVX_Vector *) (data + offset) = zero;
    }
}

static inline __attribute__((always_inline)) void conv_2d_dw5_splat_weights(HVX_Vector w, HVX_Vector * restrict wsplat) {
    for (uint32_t t = 0; t < 25; ++t) {
        wsplat[t] = hvx_vec_repl4(Q6_V_vror_VR(w, t * sizeof(float)));
    }
}

static __attribute__((noinline)) void conv_2d_dw5_prep_weights_f16(const void * restrict wsrc, HVX_Vector * restrict wsplat) {
    conv_2d_dw5_splat_weights(Q6_V_lo_W(hvx_vec_f16_to_f32(*(const HVX_Vector *) wsrc)), wsplat);
}

static __attribute__((noinline)) void conv_2d_dw5_prep_weights_f32(const void * restrict wsrc, HVX_Vector * restrict wsplat) {
    conv_2d_dw5_splat_weights(*(const HVX_Vector *) wsrc, wsplat);
}

// One output plane. src rows are 128B aligned with the 2-pixel left halo at the row start, so the five kx taps
// of a 32-wide output vector are valigns of two aligned loads.
static inline __attribute__((always_inline)) void conv_2d_dw5_plane_impl(const uint8_t * restrict    src,
                                                                         const HVX_Vector * restrict wsplat,
                                                                         void * restrict             dst,
                                                                         uint32_t                    src_row_stride,
                                                                         uint32_t                    ow,
                                                                         uint32_t                    oh,
                                                                         const bool                  src_f16,
                                                                         const bool                  dst_f16) {
    for (uint32_t oy = 0; oy < oh; ++oy) {
        for (uint32_t ox = 0; ox < ow; ox += 2 * VLEN_FP32) {
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();

            for (uint32_t ky = 0; ky < 5; ++ky) {
                const HVX_Vector * w = wsplat + ky * 5;
                HVX_Vector         v0, v1, v2;
                if (src_f16) {
                    const HVX_Vector *   row = (const HVX_Vector *) (src + (oy + ky) * src_row_stride + ox * sizeof(__fp16));
                    const HVX_VectorPair p0  = hvx_vec_f16_to_f32(row[0]);
                    v0                       = Q6_V_lo_W(p0);
                    v1                       = Q6_V_hi_W(p0);
                    v2                       = Q6_V_lo_W(hvx_vec_f16_to_f32(row[1]));
                } else {
                    const HVX_Vector * row = (const HVX_Vector *) (src + (oy + ky) * src_row_stride + ox * sizeof(float));
                    v0                     = row[0];
                    v1                     = row[1];
                    v2                     = row[2];
                }

                const HVX_Vector a01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, w[0]),
                                                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v1, v0, 4), w[1]));
                const HVX_Vector a23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v1, v0, 8), w[2]),
                                                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v1, v0, 12), w[3]));
                const HVX_Vector a4  = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v1, v0, 16), w[4]));
                acc0                 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a01, a23), a4);

                const HVX_Vector b01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, w[0]),
                                                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v2, v1, 4), w[1]));
                const HVX_Vector b23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v2, v1, 8), w[2]),
                                                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v2, v1, 12), w[3]));
                const HVX_Vector b4  = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_valign_VVR(v2, v1, 16), w[4]));
                acc1                 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b01, b23), b4);
            }

            const uint32_t rem = ow - ox;
            if (dst_f16) {
                __fp16 *         out     = (__fp16 *) dst + oy * ow + ox;
                const HVX_Vector out_f16 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(acc1, acc0)));
                hvx_vec_store_u(out, MIN(rem, VLEN_FP16) * sizeof(__fp16), out_f16);
            } else {
                float * out = (float *) dst + oy * ow + ox;
                hvx_vec_store_u(out, MIN(rem, VLEN_FP32) * sizeof(float), Q6_Vsf_equals_Vqf32(acc0));
                if (rem > VLEN_FP32) {
                    hvx_vec_store_u(out + VLEN_FP32, MIN(rem - VLEN_FP32, VLEN_FP32) * sizeof(float),
                                    Q6_Vsf_equals_Vqf32(acc1));
                }
            }
        }
    }
}

static __attribute__((noinline)) void conv_2d_dw5_plane_f32_f32(const uint8_t * restrict src, const HVX_Vector * restrict wsplat, void * restrict dst, uint32_t src_row_stride, uint32_t ow, uint32_t oh) {
    conv_2d_dw5_plane_impl(src, wsplat, dst, src_row_stride, ow, oh, false, false);
}

static __attribute__((noinline)) void conv_2d_dw5_plane_f32_f16(const uint8_t * restrict src, const HVX_Vector * restrict wsplat, void * restrict dst, uint32_t src_row_stride, uint32_t ow, uint32_t oh) {
    conv_2d_dw5_plane_impl(src, wsplat, dst, src_row_stride, ow, oh, false, true);
}

static __attribute__((noinline)) void conv_2d_dw5_plane_f16_f32(const uint8_t * restrict src, const HVX_Vector * restrict wsplat, void * restrict dst, uint32_t src_row_stride, uint32_t ow, uint32_t oh) {
    conv_2d_dw5_plane_impl(src, wsplat, dst, src_row_stride, ow, oh, true, false);
}

static __attribute__((noinline)) void conv_2d_dw5_plane_f16_f16(const uint8_t * restrict src, const HVX_Vector * restrict wsplat, void * restrict dst, uint32_t src_row_stride, uint32_t ow, uint32_t oh) {
    conv_2d_dw5_plane_impl(src, wsplat, dst, src_row_stride, ow, oh, true, true);
}

struct conv_2d_dw5_pipe_state {
    dma_addr_t                  w_data;
    dma_addr_t                  in_data;
    dma_addr_t                  out_data;
    HVX_Vector *                wsplat;
    conv_2d_dw5_prep_weights_fn prep_weights_fn;
    conv_2d_dw5_plane_fn        plane_fn;
    uint32_t                    plane;
    uint32_t                    last;
    uint32_t                    c_next;
    uint32_t                    channels;
    uint32_t                    ih;
    uint32_t                    ow;
    uint32_t                    oh;
    uint32_t                    stride;
    uint32_t                    in_row;
    uint32_t                    in_plane;
    uint32_t                    out_row;
    uint32_t                    out_plane;
    uint32_t                    w_plane;
    uint32_t                    weight_bytes;
    uint32_t                    halo_offset;
};

static bool conv_2d_dw5_next_task(void * ctx, struct dma_pipe_task * task) {
    struct conv_2d_dw5_pipe_state * s = (struct conv_2d_dw5_pipe_state *) ctx;
    if (s->plane >= s->last) {
        return false;
    }
    task->row = s->plane;
    task->aux = s->c_next;
    s->plane++;
    s->c_next = (s->c_next + 1 == s->channels) ? 0 : s->c_next + 1;
    return true;
}

static void conv_2d_dw5_push_in(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in0_spad, void * in1_spad) {
    const struct conv_2d_dw5_pipe_state * s = (const struct conv_2d_dw5_pipe_state *) ctx;
    dma_queue_push(dma_q, dma_make_data(in0_spad, s->w_data + (dma_addr_t) task->aux * s->w_plane),
                   VLEN, s->w_plane, s->weight_bytes, 1);
    dma_queue_push(dma_q, dma_make_data(in1_spad, s->in_data + (dma_addr_t) task->row * s->in_plane),
                   s->stride, s->in_row, s->in_row, s->ih);
}

static void conv_2d_dw5_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0_spad, void * in1_spad) {
    (void) task;
    const struct conv_2d_dw5_pipe_state * s = (const struct conv_2d_dw5_pipe_state *) ctx;
    s->prep_weights_fn(in0_spad, s->wsplat);
    s->plane_fn((const uint8_t *) in1_spad - s->halo_offset, s->wsplat, out_spad, s->stride, s->ow, s->oh);
}

static void conv_2d_dw5_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct conv_2d_dw5_pipe_state * s = (const struct conv_2d_dw5_pipe_state *) ctx;
    dma_queue_push(dma_q, dma_make_data(s->out_data + (dma_addr_t) task->row * s->out_plane, out_spad),
                   s->out_row, s->out_row, s->out_row, s->oh);
}

// Planes are processed in memory order (plane = n * C + c). Each plane is three DMAs: weights in, src in, dst out.
// Two buffers per stream: plane i+1 is in flight while plane i is computed.
static void conv_2d_dw5_hvx_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct conv_2d_dw5_hvx_context *    ctx    = (const struct conv_2d_dw5_hvx_context *) data;
    const struct htp_ops_context *            octx   = ctx->octx;
    const struct htp_conv2d_dw5_vtcm_layout * L      = &ctx->layout;
    const struct htp_tensor *                 weight = octx->src[0];
    const struct htp_tensor *                 input  = octx->src[1];
    const struct htp_tensor *                 output = octx->dst;

    const uint32_t first = ctx->plane_start + ith * ctx->planes_per_thread;
    const uint32_t last  = MIN(first + ctx->planes_per_thread, ctx->plane_start + ctx->plane_count);
    if (first >= last) {
        return;
    }

    uint8_t *      vtcm        = octx->ctx->vtcm_base;
    uint8_t *      src_base    = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_src) + ith * 2 * L->src_slot_bytes;
    uint8_t *      weight_base = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_weight) + ith * HTP_CONV2D_DW5_W_BYTES;
    uint8_t *      dst_base    = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_dst) + ith * 2 * L->dst_slot_bytes;
    const uint32_t halo_offset = ctx->halo_offset;

    void * in0_buf[2] = { weight_base, weight_base + VLEN };
    void * in1_buf[2] = { src_base + halo_offset, src_base + L->src_slot_bytes + halo_offset };
    void * out_buf[2] = { dst_base, dst_base + L->dst_slot_bytes };

    conv_2d_dw5_clear(src_base, 2 * L->src_slot_bytes);

    struct conv_2d_dw5_pipe_state s = {
        .w_data          = weight->data,
        .in_data         = input->data,
        .out_data        = output->data,
        .wsplat          = (HVX_Vector *) (weight_base + 2 * VLEN),
        .prep_weights_fn = ctx->prep_weights_fn,
        .plane_fn        = ctx->plane_fn,
        .plane           = first,
        .last            = last,
        .c_next          = first % input->ne[2],
        .channels        = input->ne[2],
        .ih              = input->ne[1],
        .ow              = output->ne[0],
        .oh              = output->ne[1],
        .stride          = L->src_row_stride,
        .in_row          = input->nb[1],
        .in_plane        = input->nb[2],
        .out_row         = output->nb[1],
        .out_plane       = output->nb[2],
        .w_plane         = weight->nb[3],
        .weight_bytes    = ctx->weight_bytes,
        .halo_offset     = halo_offset,
    };

    dma_pipe_io2_run(th->dma_q, th->trace, &s, in0_buf, in1_buf, out_buf,
                     conv_2d_dw5_next_task, conv_2d_dw5_push_in, conv_2d_dw5_compute, conv_2d_dw5_push_out);

    FARF(HIGH, "conv2d-dw-hvx-dma-5x5 %d/%d: %ux%ux%ux%u -> %ux%ux%ux%u (%u:%u)\n", ith, nth, input->ne[0],
         input->ne[1], input->ne[2], input->ne[3], output->ne[0], output->ne[1], output->ne[2], output->ne[3], first,
         last);
}

int op_conv_2d_dw5(struct htp_ops_context * octx) {
    // Tensor shapes, types and VTCM sizing were validated by the host (htp_kparams_solve_conv2d_dw).
    const struct htp_conv2d_dw_kernel_params * kp = (const struct htp_conv2d_dw_kernel_params *) octx->kernel_params;

    uint32_t plane_start = 0;
    uint32_t plane_count = kp->total_tasks;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            plane_count, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        plane_start = range.start;
        plane_count = range.count;
    }
    if (plane_count == 0) {
        return HTP_STATUS_OK;
    }

    static const conv_2d_dw5_plane_fn plane_fns[2][2] = {
        { conv_2d_dw5_plane_f32_f32, conv_2d_dw5_plane_f32_f16 },
        { conv_2d_dw5_plane_f16_f32, conv_2d_dw5_plane_f16_f16 },
    };

    const bool     w_f16        = (kp->flags & HTP_CONV2D_DW_FLAG_F16) != 0;
    const bool     src_f16      = (octx->src[1]->type == HTP_TYPE_F16);
    const bool     dst_f16      = (octx->dst->type == HTP_TYPE_F16);
    const size_t   src_es       = src_f16 ? sizeof(__fp16) : sizeof(float);
    const size_t   dst_es       = dst_f16 ? sizeof(__fp16) : sizeof(float);
    const uint32_t weight_bytes = 25 * (w_f16 ? sizeof(__fp16) : sizeof(float));

    struct htp_conv2d_dw5_vtcm_layout layout;
    htp_conv2d_dw5_vtcm_layout_build(&layout, kp->w, kp->h, src_es, dst_es, kp->n_hvx);

    const uint32_t                 n_threads         = MIN(kp->n_hvx, plane_count);
    const uint32_t                 planes_per_thread = (plane_count + n_threads - 1) / n_threads;
    struct conv_2d_dw5_hvx_context ctx               = {
        .octx              = octx,
        .layout            = layout,
        .prep_weights_fn   = w_f16 ? conv_2d_dw5_prep_weights_f16 : conv_2d_dw5_prep_weights_f32,
        .plane_fn          = plane_fns[src_f16][dst_f16],
        .weight_bytes      = weight_bytes,
        .halo_offset       = 2 * layout.src_row_stride + 2 * src_es,
        .plane_start       = plane_start,
        .plane_count       = plane_count,
        .planes_per_thread = planes_per_thread,
    };

    work_queue_run(octx->ctx->hvx_queue, conv_2d_dw5_hvx_thread, &ctx, n_threads);
    return HTP_STATUS_OK;
}

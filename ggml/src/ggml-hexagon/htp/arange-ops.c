#include <HAP_farf.h>

#include "dma-pipeline.h"
#include "dma-queue.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "hvx-base.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "arange-ops.h"

struct htp_arange_context {
    dma_pipe_compute_1_fn compute;
    dma_addr_t            data_dst;
    uint8_t *             vtcm_out;
    size_t                chunk_bytes;
    uint32_t              chunk_elems;
    uint32_t              elem_size;
    uint32_t              elem_start;
    uint32_t              nelems;
    uint32_t              elems_per_hvx;
    float                 start;
    float                 step;
};

struct arange_pipe_state {
    dma_addr_t data_dst;
    uint32_t   elem_size;
    uint32_t   chunk_elems;
    uint32_t   idx;
    uint32_t   idx_end;
    float      start;
    float      step;
};

static const int32_t __attribute__((aligned(128))) arange_ramp_i32[32] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};

static void __attribute__((noinline)) arange_compute_f32(void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct arange_pipe_state * s = (const struct arange_pipe_state *) ctx;

    HVX_Vector * restrict vdst = (HVX_Vector *) out_spad;
    const uint32_t n_vecs      = (task->len + 31u) >> 5;

    const HVX_Vector v_start = hvx_vec_splat_f32(s->start);
    const HVX_Vector v_step  = hvx_vec_splat_f32(s->step);
    const HVX_Vector v_32    = Q6_V_vsplat_R(32);
    const HVX_Vector v_64    = Q6_V_vsplat_R(64);
    const HVX_Vector v_ramp  = *(const HVX_Vector *) arange_ramp_i32;

    HVX_Vector v_idx0 = Q6_Vw_vadd_VwVw(v_ramp, Q6_V_vsplat_R((int32_t) task->off));
    HVX_Vector v_idx1 = Q6_Vw_vadd_VwVw(v_idx0, v_32);

    uint32_t i = 0;
    for (; i + 1 < n_vecs; i += 2) {
        const HVX_Vector v_i0 = Q6_Vsf_equals_Vw(v_idx0);
        const HVX_Vector v_i1 = Q6_Vsf_equals_Vw(v_idx1);
        v_idx0 = Q6_Vw_vadd_VwVw(v_idx0, v_64);
        v_idx1 = Q6_Vw_vadd_VwVw(v_idx1, v_64);
#if __HVX_ARCH__ >= 79
        vdst[i + 0] = Q6_Vsf_vadd_VsfVsf(v_start, Q6_Vsf_vmpy_VsfVsf(v_i0, v_step));
        vdst[i + 1] = Q6_Vsf_vadd_VsfVsf(v_start, Q6_Vsf_vmpy_VsfVsf(v_i1, v_step));
#else
        const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_i0, v_step), v_start);
        const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_i1, v_step), v_start);
        vdst[i + 0] = Q6_Vsf_equals_Vqf32(q0);
        vdst[i + 1] = Q6_Vsf_equals_Vqf32(q1);
#endif
    }
    if (i < n_vecs) {
        const HVX_Vector v_i0 = Q6_Vsf_equals_Vw(v_idx0);
#if __HVX_ARCH__ >= 79
        vdst[i] = Q6_Vsf_vadd_VsfVsf(v_start, Q6_Vsf_vmpy_VsfVsf(v_i0, v_step));
#else
        const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_i0, v_step), v_start);
        vdst[i] = Q6_Vsf_equals_Vqf32(q0);
#endif
    }
}

static void __attribute__((noinline)) arange_compute_f16(void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct arange_pipe_state * s = (const struct arange_pipe_state *) ctx;

    HVX_Vector * restrict vdst = (HVX_Vector *) out_spad;
    const uint32_t n_vecs      = (task->len + 63u) >> 6;

    const HVX_Vector v_start = hvx_vec_splat_f32(s->start);
    const HVX_Vector v_step  = hvx_vec_splat_f32(s->step);
    const HVX_Vector v_32    = Q6_V_vsplat_R(32);
    const HVX_Vector v_64    = Q6_V_vsplat_R(64);
    const HVX_Vector v_ramp  = *(const HVX_Vector *) arange_ramp_i32;

    HVX_Vector v_idx0 = Q6_Vw_vadd_VwVw(v_ramp, Q6_V_vsplat_R((int32_t) task->off));
    HVX_Vector v_idx1 = Q6_Vw_vadd_VwVw(v_idx0, v_32);

    for (uint32_t i = 0; i < n_vecs; ++i) {
        const HVX_Vector v_i0 = Q6_Vsf_equals_Vw(v_idx0);
        const HVX_Vector v_i1 = Q6_Vsf_equals_Vw(v_idx1);
        v_idx0 = Q6_Vw_vadd_VwVw(v_idx0, v_64);
        v_idx1 = Q6_Vw_vadd_VwVw(v_idx1, v_64);

        const HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_i0, v_step), v_start);
        const HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_i1, v_step), v_start);
        vdst[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
    }
}

static bool arange_next_task(void * ctx, struct dma_pipe_task * task) {
    struct arange_pipe_state * s = (struct arange_pipe_state *) ctx;
    if (s->idx >= s->idx_end) {
        return false;
    }

    const uint32_t len = MIN(s->chunk_elems, s->idx_end - s->idx);
    task->row = (s->idx * s->elem_size) >> 7;
    task->off = s->idx;
    task->len = len;
    task->aux = 0;
    s->idx += len;
    return true;
}

static void arange_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct arange_pipe_state * s = (const struct arange_pipe_state *) ctx;
    const size_t     bytes = (size_t) task->len * s->elem_size;
    const dma_addr_t addr  = s->data_dst + (size_t) task->off * s->elem_size;
    dma_queue_push(dma_q, dma_make_data(addr, out_spad), bytes, bytes, bytes, 1);
}

static void arange_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_arange_context * actx = (const struct htp_arange_context *) data;

    const uint32_t idx_start = actx->elem_start + actx->elems_per_hvx * ith;
    const uint32_t idx_end   = MIN(idx_start + actx->elems_per_hvx, actx->elem_start + actx->nelems);
    if (idx_start >= idx_end) {
        return;
    }

    uint8_t *    vtcm_base   = actx->vtcm_out + (size_t) ith * 2 * actx->chunk_bytes;
    void * const out_bufs[2] = { vtcm_base, vtcm_base + actx->chunk_bytes };

    struct arange_pipe_state s = {
        .data_dst    = actx->data_dst,
        .elem_size   = actx->elem_size,
        .chunk_elems = actx->chunk_elems,
        .idx         = idx_start,
        .idx_end     = idx_end,
        .start       = actx->start,
        .step        = actx->step,
    };

    dma_pipe_out_run(th->dma_q, th->trace, &s, out_bufs, 2, arange_next_task, actx->compute, arange_push_out);

    FARF(HIGH, "arange %u/%u: elems %u:%u\n", ith, nth, idx_start, idx_end);
}

int op_arange(struct htp_ops_context * octx) {
    const struct htp_tensor * dst = octx->dst;
    const struct htp_arange_kernel_params * kparams =
        (const struct htp_arange_kernel_params *) octx->kernel_params;

    const uint32_t total_elems   = dst->ne[0];
    const uint32_t elem_size     = kparams->elem_size;
    const uint32_t vec_shift     = (elem_size == 2) ? 6u : 5u;
    const uint32_t elems_per_vec = 1u << vec_shift;

    uint32_t elem_start = 0;
    uint32_t nelems     = total_elems;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_elems, elems_per_vec,
            octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        elem_start = range.start;
        nelems     = range.count;
    }

    if (nelems == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t total_vecs = (nelems + elems_per_vec - 1) >> vec_shift;
    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, total_vecs))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct htp_arange_vtcm_layout layout;
    htp_arange_vtcm_layout_build(&layout, kparams->chunk_bytes, n_hvx);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "arange: VTCM size %zu is too small, needed %zu\n", octx->ctx->vtcm_size, layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    dma_pipe_compute_1_fn compute = NULL;
    switch (dst->type) {
    case HTP_TYPE_F32:
        compute = arange_compute_f32;
        break;
    case HTP_TYPE_F16:
        compute = arange_compute_f16;
        break;
    default:
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t vecs_per_hvx  = fastdiv(total_vecs + n_hvx - 1, &octx->n_hvx_div);
    const uint32_t elems_per_hvx = vecs_per_hvx << vec_shift;

    FARF(HIGH, "arange: (%u) type=%u start=%f step=%f nhvx=%u chunk=%u\n",
         total_elems, dst->type, kparams->start, kparams->step, n_hvx, kparams->chunk_elems);

    struct htp_arange_context actx = {
        .compute       = compute,
        .data_dst      = (dma_addr_t) dst->data,
        .vtcm_out      = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, layout.off_out),
        .chunk_bytes   = layout.chunk_bytes,
        .chunk_elems   = kparams->chunk_elems,
        .elem_size     = elem_size,
        .elem_start    = elem_start,
        .nelems        = nelems,
        .elems_per_hvx = elems_per_hvx,
        .start         = kparams->start,
        .step          = kparams->step,
    };

    work_queue_run(octx->ctx->hvx_queue, arange_thread, &actx, n_hvx);

    return HTP_STATUS_OK;
}

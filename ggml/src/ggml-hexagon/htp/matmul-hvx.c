#include "matmul-hvx.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hvx-mm-kernels-tiled.h"
#include "hvx-mm-kernels-float.h"
#include "hvx-mm-kernels-smallk.h"

#define htp_matmul_preamble                                                          \
    struct htp_mm_context * mmctx                      = data;                       \
    struct htp_ops_context * octx                      = mmctx->octx;                \
    dma_queue * __attribute__((unused)) dma_q          = th->dma_q;                  \
    uint32_t __attribute__((unused)) src0_nrows_per_hvx = mmctx->src0_nrows_per_hvx; \
    htp_matmul_tensors_preamble;


struct htp_mm_context {
    const char * type;
    struct htp_ops_context * octx;
    const struct htp_tensor * act;
    const int32_t * ids_data;

    void (*vec_dot_1x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0,
         const void * restrict vy0, hvx_flat_store_1x1_fn_t store_1x1);

    void (*vec_dot_2x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_2x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, const void * restrict vy1, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_32x1)(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x1_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    hvx_tiled_store_row_fn_t store_row;
    hvx_flat_store_1x1_fn_t  flat_store_1x1;
    hvx_flat_store_2x1_fn_t  flat_store_2x1;

    // Precomputed values
    uint32_t src0_nrows_per_hvx;
    uint32_t src0_row_start;
    uint32_t src0_row_end;
    uint32_t src0_row_size_padded;
    uint32_t act_nrows;
    uint32_t cur_m_start;
    uint32_t cur_m_rows;

    struct fastdiv_values mm_div_ne12_ne1;
    struct fastdiv_values mm_div_ne1;
    struct fastdiv_values mm_div_r2;
    struct fastdiv_values mm_div_r3;
    struct fastdiv_values mm_div_ne11;

    // Precomputed block-parallel quantization values
    uint32_t          quant_ib_first[HTP_MAX_NHVX];
    uint32_t          quant_ib_last[HTP_MAX_NHVX];
    uint32_t          quant_r[HTP_MAX_NHVX];
    uint32_t          quant_c[HTP_MAX_NHVX];
    uint32_t          n_quant_tasks;
    uint32_t          n_quant_rows_per_hvx;

    // Fields for scattered mapping & HMX support in MUL_MAT_ID
    const uint32_t * matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;

    // Dynamic VTCM pointers allocated sequentially
    uint8_t * vtcm_src0;
    uint8_t * vtcm_act;
    uint8_t * vtcm_bias;
    float   * vtcm_scale;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_act_raw;
    uint8_t * vtcm_gate_raw;

    htp_mm_act_preop_t preop;
    uint8_t * norm_act_buf;
    size_t    norm_act_stride;
    size_t    vtcm_gate_raw_stride;
    uint32_t  n_norm_rows;
    uint32_t  n_norm_rows_per_hvx;

    uint32_t scale_ct_stride;
    uint32_t scale_exp_stride;
    float  * vtcm_scales[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_ct_stride[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_exp_stride[HTP_OP_MAX_OUTPUTS];
    uint8_t  scales_scalar_exp[HTP_OP_MAX_OUTPUTS];

    // Cached strides
    uint32_t vtcm_src0_stride;
    uint32_t vtcm_act_stride;
    uint32_t vtcm_act_raw_stride;

    // Cached per-HVX VTCM sizes
    uint32_t vtcm_src0_size_per_hvx;
    uint32_t vtcm_act_size_per_hvx;
    uint32_t vtcm_dst_size_per_hvx;
};

static void hvx_mm_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size  = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row) {
        return;
    }

    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));
        const size_t ct_dst_off  = (size_t) ct * 32 * dst_elem_size;
        const size_t row_bytes   = (size_t) valid_rows * dst_elem_size;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint32_t r = 0;
            for (; r + 1 < m_cnt; r += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
            }
            for (; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ct_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (ct + 1 < ct_end) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }
    }
}

static void hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;

    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    uint32_t push_ct = ct_start;
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_row + push_ct * tile_row_stride), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const hvx_tiled_store_row_fn_t vec_store = mmctx->vtcm_scale ? hvx_tiled_store_row_f32_scale : hvx_tiled_store_row_f32_none;

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        float * dst_ptr = &tmp[ct * 32 - src0_start_row];
        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, vec_store);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_ct < ct_end) {
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            push_ct++;
        }
    }

    const uint32_t end_row = (uint32_t) MIN(src0_end_row, ne0);
    if (end_row > src0_start_row) {
        const uint32_t copy_cnt = end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act = octx->src[n_weights]; /* x */
    const uint32_t ne10 = act->ne[0];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_weight_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr    = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data        = mmctx->vtcm_act;

    struct htp_thread_trace * tr = th->trace;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    for (uint32_t widx = 0; widx < n_weights; widx++) {
        const struct htp_tensor * restrict src_w = octx->src[widx];
        const struct htp_tensor * restrict dst   = octx->dsts[widx];
        if (!src_w || !dst) continue;
        dma_queue * dma_q = th->dma_q;

        const uint32_t tile_size = htp_tensor_get_tile_size(src_w->type);
        const uint32_t ne00 = src_w->ne[0];
        const uint32_t ne01 = src_w->ne[1];
        const uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(src_w->type, ne00);
        const size_t dst_row_size = dst->nb[1];
        const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        const float * w_scale_base = mmctx->vtcm_scales[widx];
        const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[widx];
        const hvx_tiled_store_row_fn_t store_row = w_scale_base
            ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false)
            : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
        const dma_addr_t src_w_row = src_w->data;

        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src_w->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        uint32_t src0_start_row = 0;
        uint32_t src0_end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32,
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_start_row = range.start;
            src0_end_row   = range.start + range.count;
        }

        const uint32_t nrows = src0_end_row - src0_start_row;
        uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
        src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

        const uint32_t start_row = src0_start_row + src0_nrows_per_hvx * ith;
        const uint32_t end_row   = MIN(start_row + src0_nrows_per_hvx, src0_end_row);
        if (start_row >= end_row) continue;

        uint32_t ct_start = start_row / 32;
        uint32_t ct_end   = (end_row + 31) / 32;

        if (act_nrows == 1) {
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + d * tile_row_transfer_size_aligned,
                                src_w_row + (dma_addr_t) push_ct * tile_row_stride), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                void * dst_ptr = vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size;
                mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_data, valid_rows, w_scale_ptr, store_row);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src_w_row + (dma_addr_t) push_ct * tile_row_stride),
                                    aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                    push_ct++;
                }
            }
            const size_t copy_bytes = (size_t) (MIN(end_row, dst->ne[0]) - start_row) * dst_elem_size;
            dma_sync_write(dma_q, dst->data + (size_t) start_row * dst_elem_size, vtcm_dst_ptr, copy_bytes);
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) ct_start * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, act_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2_nx[widx](ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) m0 * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (ct + 1 < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }
            }
        }
    }
}

static void hvx_mm_transfer_act(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * act,
    uint8_t * dst_base,
    size_t dst_row_size,
    uint32_t m_start,
    uint32_t m_rows
) {
    if (m_rows == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    const uint32_t ne0 = act->ne[0];
    const size_t elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t row_bytes = ne0 * elem_size;
    const size_t act_nb1 = act->nb[1];
    const dma_addr_t act_base = act->data;

    const bool is_contiguous = (act->nb[2] == act->ne[1] * act_nb1) &&
                               (act->nb[3] == act->ne[2] * act->nb[2]);

    if (is_contiguous) {
        const dma_addr_t src_addr = act_base + m_start * act_nb1;
        dma_queue_push(dma_q, dma_make_data(dst_base, src_addr),
                       dst_row_size, act_nb1, row_bytes, m_rows);
        dma_queue_pop(dma_q);
    } else {
        const uint32_t ne12_ne1 = act->ne[2] * act->ne[1];
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            const uint32_t ir1 = m_start + ir;
            const uint32_t i13 = fastdiv(ir1, &kparams->div_ne12_ne1);
            const uint32_t rem = ir1 - i13 * ne12_ne1;
            const uint32_t i12 = fastdiv(rem, &kparams->div_ne1);
            const uint32_t i11 = rem - i12 * act->ne[1];
            const dma_addr_t row_src = act_base + (i11 * act->nb[1] +
                                                   i12 * act->nb[2] +
                                                   i13 * act->nb[3]);
            uint8_t * row_dst = dst_base + ir * dst_row_size;
            dma_queue_push(dma_q, dma_make_data(row_dst, row_src),
                           dst_row_size, act_nb1, row_bytes, 1);
            dma_queue_pop(dma_q);
        }
    }

    if (dst_row_size > row_bytes) {
        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
        const uint32_t pad_elems = (dst_row_size - row_bytes) / elem_size;
        if (elem_size == sizeof(float)) {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f32_u(dst_base + ir * dst_row_size + row_bytes, 0.0f, pad_elems);
            }
        } else {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f16_u(dst_base + ir * dst_row_size + row_bytes, (_Float16) 0.0f, pad_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
    }
}

static void hvx_mm_norm_rows(
    struct htp_mm_context * mmctx,
    uint8_t * act_buf,
    size_t act_row_bytes,
    uint8_t * gate_buf,
    size_t gate_row_bytes,
    uint32_t valid_rows,
    struct htp_thread_trace * tr,
    uint16_t trace_info
) {
    uint8_t *    bufs[2]    = { act_buf, gate_buf };
    const size_t strides[2] = { act_row_bytes, gate_row_bytes };
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, trace_info);
    mmctx->preop.pre_fn(&mmctx->preop, bufs, strides, valid_rows, mmctx->act->ne[0]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, trace_info);
}

static void hvx_mm_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    const uint32_t nrows = mmctx->n_norm_rows;
    const uint32_t nrows_per_hvx = mmctx->n_norm_rows_per_hvx;
    const uint32_t ir_first = nrows_per_hvx * ith;
    if (ir_first >= nrows) {
        return;
    }
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);
    uint8_t * act_buf  = mmctx->norm_act_buf + (size_t) ir_first * mmctx->norm_act_stride;
    uint8_t * gate_buf = mmctx->vtcm_gate_raw
        ? (mmctx->vtcm_gate_raw + (size_t) ir_first * mmctx->vtcm_gate_raw_stride) : NULL;
    hvx_mm_norm_rows(mmctx, act_buf, mmctx->norm_act_stride, gate_buf, mmctx->vtcm_gate_raw_stride,
                     ir_last - ir_first, th->trace, (uint16_t) ir_first);
}

static void hvx_mm_prep_norm(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    struct htp_mm_context * mmctx,
    uint8_t * act_buf,
    size_t act_row_bytes,
    uint32_t m_start,
    uint32_t cur_m_rows
) {
    if (!mmctx->preop.pre_fn || cur_m_rows == 0) {
        return;
    }
    if (mmctx->preop.norm_gate) {
        hvx_mm_transfer_act(octx, kparams, mmctx->preop.norm_gate, mmctx->vtcm_gate_raw,
                            mmctx->vtcm_gate_raw_stride, m_start, cur_m_rows);
    }
    if (cur_m_rows == 1) {
        hvx_mm_norm_rows(mmctx, act_buf, act_row_bytes, mmctx->vtcm_gate_raw,
                         mmctx->vtcm_gate_raw_stride, 1u, &octx->ctx->trace[0], (uint16_t) m_start);
        return;
    }
    const uint32_t n_tasks = MIN(cur_m_rows, octx->n_hvx);
    mmctx->norm_act_buf        = act_buf;
    mmctx->norm_act_stride     = act_row_bytes;
    mmctx->n_norm_rows         = cur_m_rows;
    mmctx->n_norm_rows_per_hvx = (cur_m_rows <= octx->n_hvx)
        ? 1u : fastdiv(cur_m_rows + octx->n_hvx - 1u, &octx->n_hvx_div);
    work_queue_run(octx->ctx->hvx_queue, hvx_mm_norm_worker, mmctx, n_tasks);
}

#define QUANTIZE_IMPL(name, log_name, kernel_fn, dst_row_size_expr)                                        \
static void name(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {               \
    (void) nth;                                                                                            \
    struct htp_mm_context * mmctx = data;                                                                  \
    const struct htp_tensor * src = mmctx->act;                                                            \
    const uint32_t ne0 = src->ne[0];                                                                       \
    const uint32_t nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;                       \
    const uint32_t nrows_per_hvx = mmctx->n_quant_rows_per_hvx;                                            \
                                                                                                           \
    const uint32_t ir_first = nrows_per_hvx * ith;                                                         \
    if (ir_first >= nrows) {                                                                               \
        return;                                                                                            \
    }                                                                                                      \
                                                                                                           \
    struct htp_thread_trace * tr = th->trace;                                                              \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                        \
                                                                                                           \
    uint8_t * restrict dst = mmctx->vtcm_act;                                                              \
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);                                         \
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;                                                \
    const size_t dst_row_size = (dst_row_size_expr);                                                       \
                                                                                                           \
    const uint8_t * restrict src_data = (const uint8_t *) mmctx->vtcm_act_raw + (raw_row_size * ir_first); \
    uint8_t * restrict dst_data = (uint8_t *) dst + (dst_row_size * ir_first);                             \
    kernel_fn(src_data, dst_data, NULL, ne0, ir_last - ir_first, raw_row_size, dst_row_size);              \
                                                                                                           \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                         \
}

QUANTIZE_IMPL(quantize_f32_q8_0_tiled,     "quantize-f32-q8_0_tiled",     quantize_f32_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_tiled,     "quantize-f32-q8_1_tiled",     quantize_f32_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_s16_tiled, "quantize-f32-q8_1_s16_tiled", quantize_f32_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_0_tiled,     "quantize-f16-q8_0_tiled",     quantize_f16_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_tiled,     "quantize-f16-q8_1_tiled",     quantize_f16_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_s16_tiled, "quantize-f16-q8_1_s16_tiled", quantize_f16_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f16_tiled,      "quantize-f32-f16_tiled",      quantize_f32_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f16_tiled,      "quantize-f16-f16_tiled",      quantize_f16_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f32,            "quantize-f16-f32",            quantize_f16_f32_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f32_f16,            "quantize-f32-f16",            quantize_f32_f16_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f16_f16,            "quantize-f16-f16",            quantize_f16_f16_kernel,            mmctx->vtcm_act_stride)

static void quantize_f32_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_0_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_s16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_f16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_f16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_0_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_s16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static inline work_queue_func_t htp_mm_act_quant_row_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled      : quantize_f32_f16_tiled;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled : quantize_f32_q8_1_s16_tiled;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled     : quantize_f32_q8_1_tiled;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled     : quantize_f32_q8_0_tiled;
    }
    return act_f16 ? quantize_f16_q8_0_tiled : quantize_f32_q8_0_tiled;
}

static inline work_queue_func_t htp_mm_act_quant_block_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled_block      : quantize_f32_f16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled_block : quantize_f32_q8_1_s16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled_block     : quantize_f32_q8_1_tiled_block;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled_block     : quantize_f32_q8_0_tiled_block;
    }
    return act_f16 ? quantize_f16_q8_0_tiled_block : quantize_f32_q8_0_tiled_block;
}

static void hvx_mm_4d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const uint32_t src0_slice_stride = ((ne01 + 31) / 32) * tile_row_stride;

    const uint32_t ct_start = src0_start_row / 32;
    const uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const uint32_t slice_idx = i03 * ne02 + i02;
        const dma_addr_t src0_slice = src0->data + (dma_addr_t) slice_idx * src0_slice_stride;

        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) ct_start * tile_row_stride),
                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (ct + 1 < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) (ct + 1) * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
        }
        b_grp_start = b_grp_end;
    }
}

static void hvx_mm_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;


    if (src0_start_row >= src0_end_row) {
        return;
    }

    if (src0_start_row < src0_end_row_x2) {
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 2);
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint32_t r = 0;
            for (; r + 1 < m_cnt; r += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 16;
                void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 16;
                mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
            }
            for (; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        if (ir0 + 2 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            for (uint32_t r = 0; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, dst_elem_size, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }
}

static void hvx_mv_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data      = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;
    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    // Prefill vtcm with 2x src0 rows
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)src0_end_row - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }


    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_2x1(ne00, &tmp[ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col, hvx_flat_store_2x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const uint32_t pr0 = (ir0 + n_prefetch);
        const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const uint32_t is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_1x1(ne00, &tmp[ir0 - src0_start_row], ss0, act_col, hvx_flat_store_1x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }

    if (src0_end_row > src0_start_row) {
        const uint32_t copy_cnt = src0_end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_4d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;


    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const dma_addr_t src0_row = src0->data + ((dma_addr_t) i02 * nb02 + (dma_addr_t) i03 * nb03);
        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        if (src0_start_row < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 16;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 16;
                        mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            if (ir0 + 2 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            const uint32_t ir0 = src0_end_row_x2;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    for (uint32_t r = 0; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }

        b_grp_start = b_grp_end;
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * mmctx->mapping_stride + (i1)]

// pop the next weight tile, skip the dst writes queued between the tile reads
static inline const uint8_t * hvx_mm_id_pop_tile(dma_queue * q, const uint8_t * lo, const uint8_t * hi) {
    for (;;) {
        const uint8_t * p = (const uint8_t *) (uintptr_t) dma_queue_pop(q).dst;
        if (p >= lo && p < hi) {
            return p;
        }
    }
}

#define HTP_MM_ID_FLAT_MAX_SEGS 128

// one weight of MUL_MAT_ID or MUL_MAT_ID_NX for hvx_mm_id_flat
struct hvx_mm_id_flat_w {
    dma_addr_t               w_data;
    size_t                   w_nb2;
    const struct htp_tensor * dst;
    const float *            scales;
    uint32_t                 scale_exp_stride;
    uint32_t                 scale_ct_stride;
    hvx_tiled_store_row_fn_t store_row;
    uint32_t                 ct_start;
    uint32_t                 n_ct;
    uint32_t                 dst_elem_size;
};

// MUL_MAT_ID with at most 32 rows per expert: walk all (expert, weight, column tile) as one sequence, keep weight reads in flight across experts, write dst without wait. Returns false if it does not apply.
static bool hvx_mm_id_flat(struct htp_mm_context * mmctx, const htp_thread_t * th, unsigned int ith,
                           const struct hvx_mm_id_flat_w * ws, uint32_t n_w, uint32_t ne10, uint32_t ne11,
                           uint32_t n_as) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) mmctx->octx->kernel_params;
    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    // segments: (expert, weight) pairs that have rows and column tiles for this thread
    uint16_t seg_e[HTP_MM_ID_FLAT_MAX_SEGS];
    uint8_t  seg_w[HTP_MM_ID_FLAT_MAX_SEGS];
    uint32_t n_seg    = 0;
    uint32_t max_rows = 0;
    for (uint32_t a = 0; a < n_as; ++a) {
        const uint32_t c = matrix_row_counts[a];
        if (c == 0) {
            continue;
        }
        if (c > 32) {
            return false;
        }
        for (uint32_t p = 0; p < n_w; ++p) {
            if (ws[p].n_ct == 0) {
                continue;
            }
            if (n_seg == HTP_MM_ID_FLAT_MAX_SEGS) {
                return false;
            }
            seg_e[n_seg] = (uint16_t) a;
            seg_w[n_seg] = (uint8_t) p;
            n_seg++;
        }
        max_rows = MAX(max_rows, c);
    }
    if (n_seg == 0) {
        return true;
    }

    // a dst slot is free again only n_prefetch + 1 tiles later, so the dst slots limit the reads in flight
    const size_t   slot_size  = (size_t) max_rows * 128;
    const uint32_t n_slots    = (uint32_t) (mmctx->vtcm_dst_size_per_hvx / slot_size);
    if (n_slots < 3) {
        return false;
    }
    const uint32_t n_prefetch = MIN(kparams->n_prefetch, n_slots - 1);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    const uint8_t * restrict act_data = mmctx->vtcm_act;
    const size_t act_stride = mmctx->vtcm_act_stride;

    const uint32_t tile_size         = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;
    const uint32_t n_k_tiles_w       = mmctx->octx->src[0]->ne[0] / htp_tensor_get_tile_k(mmctx->octx->src[0]->type);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t tile_buf_stride   = n_k_tiles_w * aligned_tile_size;

    // push cursor: segment and column tile of the next read
    uint32_t push_s = 0;
    uint32_t push_k = 0;
    uint32_t n_push = 0;
    for (; n_push < n_prefetch && push_s < n_seg; n_push++) {
        const struct hvx_mm_id_flat_w * w = &ws[seg_w[push_s]];
        const dma_addr_t src = w->w_data + (dma_addr_t) seg_e[push_s] * w->w_nb2 + (dma_addr_t) (w->ct_start + push_k) * tile_row_stride;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + n_push * tile_buf_stride, src), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        if (++push_k == w->n_ct) {
            push_k = 0;
            push_s++;
        }
    }

    uint32_t i = 0;
    for (uint32_t s = 0; s < n_seg; s++) {
        const uint32_t cur_a = seg_e[s];
        const struct hvx_mm_id_flat_w * w = &ws[seg_w[s]];
        const struct htp_tensor * dst = w->dst;
        const uint32_t cne1 = matrix_row_counts[cur_a];
        const float * exp_scale = w->scales ? (w->scales + (size_t) cur_a * w->scale_exp_stride) : NULL;

        for (uint32_t k = 0; k < w->n_ct; k++, i++) {
            const uint32_t ct = w->ct_start + k;
            uint8_t * restrict slot = vtcm_dst_ptr + (size_t) (i % n_slots) * slot_size;

            const uint8_t * w_tile = hvx_mm_id_pop_tile(dma_q, vtcm_src0_ptr, vtcm_src0_ptr + mmctx->vtcm_src0_size_per_hvx);
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w->scale_ct_stride) : NULL;

            int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * w->dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * w->dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t r = 0; r < cne1; ++r) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, r);
                const uint32_t ir1 = fastmodulo(row_mapping.i1, ne11, &mmctx->mm_div_ne11);
                const uint8_t * restrict act_col = act_data + (ir1 + row_mapping.i2 * ne11) * act_stride;
                mmctx->vec_dot_32x1(ne10, slot + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, w->store_row);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_s < n_seg) {
                const struct hvx_mm_id_flat_w * pw = &ws[seg_w[push_s]];
                const dma_addr_t src = pw->w_data + (dma_addr_t) seg_e[push_s] * pw->w_nb2 + (dma_addr_t) (pw->ct_start + push_k) * tile_row_stride;
                dma_queue_push(dma_q, dma_make_data((uint8_t *) w_tile, src), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                if (++push_k == pw->n_ct) {
                    push_k = 0;
                    push_s++;
                }
            }

            for (uint32_t r = 0; r < cne1; ++r) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, r);
                const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * dst->nb[1] + (dma_addr_t) row_mapping.i2 * dst->nb[2] + ct_dst_off;
                dma_queue_push(dma_q, dma_make_data(dst_addr, slot + (size_t) r * 128), row_bytes, row_bytes, row_bytes, 1);
            }
        }
    }
    dma_queue_flush(dma_q);
    return true;
}

static void hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t n_as  = ne02;        // n_expert

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    {
        const struct hvx_mm_id_flat_w w = {
            .w_data           = src0->data,
            .w_nb2            = nb02,
            .dst              = dst,
            .scales           = mmctx->vtcm_scale,
            .scale_exp_stride = mmctx->scale_exp_stride,
            .scale_ct_stride  = mmctx->scale_ct_stride,
            .store_row        = mmctx->store_row,
            .ct_start         = src0_start_row / 32,
            .n_ct             = (src0_end_row + 31) / 32 - src0_start_row / 32,
            .dst_elem_size    = dst_elem_size,
        };
        if (hvx_mm_id_flat(mmctx, th, ith, &w, 1, ne10, ne11, n_as)) {
            return;
        }
    }

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) {
            continue;
        }

        const dma_addr_t src0_row = src0->data + (dma_addr_t) cur_a * nb02;
        const float * exp_scale = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) cur_a * mmctx->scale_exp_stride) : NULL;

        const uint32_t tile_size = kparams->tile_size;
        const uint32_t aligned_tile_size = kparams->aligned_tile_size;
        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                for (uint32_t r = 0; r < cnt; ++r) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                    const int               rm1         = row_mapping.i1;
                    const int               rm2         = row_mapping.i2;
                    const uint32_t          ir1         = fastmodulo(rm1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col    = (const uint8_t *) (act_data + (ir1 + rm2 * ne11) * act_stride);
                    mmctx->vec_dot_32x1(ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                }
                for (uint32_t r = 0; r < cnt; ++r) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * nb1 + (dma_addr_t) row_mapping.i2 * nb2 + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) r * 128), row_bytes, row_bytes, row_bytes, 1);
                }
                dma_queue_flush(dma_q);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (ct + 1 < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
        }
    }
}

static void hvx_mv_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_tensor * restrict ids = octx->src[2];

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    assert(ne13 % ne03 == 0);

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const uint32_t n_aids = ids->ne[0];   // num activated experts
    const uint32_t n_ids  = ne02;         // num experts
    (void) n_ids;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t copy_cnt = MIN(src0_end_row, ne0) - src0_start_row;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {  // for each expert
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid < 0) {
            continue;
        }
        assert(eid >= 0 && eid < (int32_t) n_ids);

        const dma_addr_t src0_row = src0->data + (dma_addr_t) eid * nb02;
        const float * exp_scale = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) eid * mmctx->scale_exp_stride) : NULL;
        const uint8_t * restrict act_col = (const uint8_t *) act_data;
        const dma_addr_t dst_row = dst->data + (dma_addr_t) ie1 * nb1;

        const uint32_t tile_size = kparams->tile_size;
        const uint32_t aligned_tile_size = kparams->aligned_tile_size;
        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            mmctx->vec_dot_32x1(ne10, vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                push_ct++;
            }
        }
        dma_sync_write(dma_q, dst_row + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];


    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = src0->ne[2];
    (void) n_ids;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid < 0) continue;
        assert(eid < (int32_t) n_ids);

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = th->dma_q;

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float * exp_scale = mmctx->vtcm_scales[p] ? (mmctx->vtcm_scales[p] + (size_t) eid * mmctx->scales_exp_stride[p]) : NULL;
            const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[p];
            const hvx_tiled_store_row_fn_t store_row = exp_scale
                ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
            src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_hvx * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + (dma_addr_t) eid * src_w->nb[2];
            const uint8_t * restrict act_col = (const uint8_t *) act_data;
            const dma_addr_t dst_row = dst->data + (dma_addr_t) ie1 * dst->nb[1];

            const uint32_t tile_size = kparams->tile_size;
            const uint32_t aligned_tile_size = kparams->aligned_tile_size;
            const uint32_t n_k_tiles_w = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
            const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                mmctx->vec_dot_32x1(act->ne[0], vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                                    aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                    push_ct++;
                }
            }
            const size_t copy_bytes = (size_t) (MIN(src0_end_row, dst->ne[0]) - src0_start_row) * dst_elem_size;
            dma_sync_write(dma_q, dst_row + (size_t) src0_start_row * dst_elem_size, vtcm_dst_ptr, copy_bytes);
        }
    }
}

static void hvx_mm_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];


    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t n_as = src0->ne[2];

    const uint32_t * matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    {
        struct hvx_mm_id_flat_w ws[HTP_OP_MAX_OUTPUTS];
        uint32_t n_w     = 0;
        bool     same_kw = n_weights <= HTP_OP_MAX_OUTPUTS;
        for (uint32_t p = 0; p < n_weights && p < HTP_OP_MAX_OUTPUTS; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            if (src_w->ne[0] != src0->ne[0] || src_w->type != src0->type) {
                same_kw = false;
                break;
            }

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float *  scales        = mmctx->vtcm_scales[p];
            uint32_t start_row = 0;
            uint32_t end_row   = src_w->ne[1];
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src_w->ne[1], 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }
            uint32_t nrows_per_hvx = fastdiv(end_row - start_row + nth - 1, &octx->n_hvx_div);
            nrows_per_hvx = hex_round_up(nrows_per_hvx, 32);
            const uint32_t r0 = start_row + nrows_per_hvx * ith;
            const uint32_t r1 = MIN(r0 + nrows_per_hvx, end_row);

            ws[n_w].w_data           = src_w->data;
            ws[n_w].w_nb2            = src_w->nb[2];
            ws[n_w].dst              = dst;
            ws[n_w].scales           = scales;
            ws[n_w].scale_exp_stride = mmctx->scales_exp_stride[p];
            ws[n_w].scale_ct_stride  = mmctx->scales_ct_stride[p];
            ws[n_w].store_row        = scales ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                                              : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            ws[n_w].ct_start         = r0 / 32;
            ws[n_w].n_ct             = (r0 < r1) ? (r1 + 31) / 32 - r0 / 32 : 0;
            ws[n_w].dst_elem_size    = dst_elem_size;
            n_w++;
        }
        if (same_kw && hvx_mm_id_flat(mmctx, th, ith, ws, n_w, act->ne[0], act->ne[1], n_as)) {
            return;
        }
    }

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = th->dma_q;

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float * exp_scale = mmctx->vtcm_scales[p] ? (mmctx->vtcm_scales[p] + (size_t) cur_a * mmctx->scales_exp_stride[p]) : NULL;
            const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[p];
            const hvx_tiled_store_row_fn_t store_row = exp_scale
                ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
            src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_hvx * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + (dma_addr_t) cur_a * src_w->nb[2];

            const uint32_t tile_size = kparams->tile_size;
            const uint32_t aligned_tile_size = kparams->aligned_tile_size;
            const uint32_t n_k_tiles_w = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                    const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                    for (uint32_t r = 0; r < cnt; ++r) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                        const int rm1 = row_mapping.i1;
                        const int rm2 = row_mapping.i2;
                        const uint32_t ir1 = fastmodulo(rm1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * act->ne[1]) * act_stride);
                        mmctx->vec_dot_32x1(act->ne[0], vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    for (uint32_t r = 0; r < cnt; ++r) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * dst->nb[1] + (dma_addr_t) row_mapping.i2 * dst->nb[2] + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) r * 128), row_bytes, row_bytes, row_bytes, 1);
                    }
                    dma_queue_flush(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (ct + 1 < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }
            }
        }
    }
}

static int hvx_mm_init_tiled_vec_dot(struct htp_mm_context * mmctx, enum htp_data_type type, uint32_t ne00) {
    const bool packed = htp_mm_hvx_use_packed_tiles(type, ne00);
    switch (type) {
        case HTP_TYPE_Q4_0:
            mmctx->type         = "q4_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q4_0_32x1_packed : tiled_vec_dot_q4_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q4_0_32x2_packed : tiled_vec_dot_q4_0_32x2;
            return 0;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:
            mmctx->type         = "q4_1_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_1_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q4_1_32x2;
            return 0;
        case HTP_TYPE_Q8_0:
            mmctx->type         = "q8_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q8_0_32x1_packed : tiled_vec_dot_q8_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q8_0_32x2_packed : tiled_vec_dot_q8_0_32x2;
            return 0;
        case HTP_TYPE_Q5_0:
            mmctx->type         = "q5_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_0_32x2;
            return 0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:
            mmctx->type         = "q5_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_k_32x2;
            return 0;
        case HTP_TYPE_Q6_K:
            mmctx->type         = "q6_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q6_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q6_k_32x2;
            return 0;
        case HTP_TYPE_Q3_K:
            mmctx->type         = "q3_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q3_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q3_k_32x2;
            return 0;
        case HTP_TYPE_Q2_K:
            mmctx->type         = "q2_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q2_k_32x2;
            return 0;
        case HTP_TYPE_Q2_0:
            mmctx->type         = "q2_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q2_0_32x2;
            return 0;
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ4_XS:
            mmctx->type         = "iq4nl_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_iq4nl_32x1_packed : tiled_vec_dot_iq4nl_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_iq4nl_32x2_packed : tiled_vec_dot_iq4nl_32x2;
            return 0;
        case HTP_TYPE_IQ2_XXS:
            mmctx->type         = "iq2xxs_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2xxs_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2xxs_32x2;
            return 0;
        case HTP_TYPE_MXFP4:
            mmctx->type         = "mxfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_mxfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_mxfp4_32x2;
            return 0;
        case HTP_TYPE_NVFP4:
            mmctx->type         = "nvfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_nvfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_nvfp4_32x2;
            return 0;
        case HTP_TYPE_F8_E4M3:
            mmctx->type         = "f8_e4m3_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f8_e4m3_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f8_e4m3_32x2;
            return 0;
        case HTP_TYPE_Q1_0:
            mmctx->type         = "q1_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q1_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q1_0_32x2;
            return 0;
        case HTP_TYPE_F16:
            mmctx->type         = "f16_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f16_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f16_32x2;
            return 0;
        default:
            return -1;
    }
}

int hvx_mm_matmul(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;
    mmctx->act_nrows = act_nrows;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;

    const size_t act_elem_size  = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start = src0_row_start;
    mmctx->src0_row_end   = src0_row_end;

    const bool is_tiled = htp_tensor_is_tiled(src0);

    // Compute src0_nrows_per_hvx
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    if (is_tiled) {
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);
    } else {
        mmctx->src0_nrows_per_hvx += (mmctx->src0_nrows_per_hvx & 1); // round up to even
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = (size_t) ne0 * sizeof(float);
    const size_t act_row_size  = kparams->act_row_size;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    work_queue_func_t quant_task_func;
    work_queue_func_t matmul_task_func;
    uint32_t n_quant_tasks = 1;
    const bool is_batched = (ne12 > 1 || ne13 > 1 || ne02 > 1 || ne03 > 1);
    if (is_batched) {
        matmul_task_func = is_tiled ? hvx_mm_4d_tiled : hvx_mm_4d_flat;
    } else if (act_nrows > 1) {
        matmul_task_func = is_tiled ? hvx_mm_2d_tiled : hvx_mm_2d_flat;
    } else {
        matmul_task_func = is_tiled ? hvx_mv_2d_tiled : hvx_mv_2d_flat;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0)
        ? ((octx->op == HTP_OP_MUL_MAT_ADD) ? octx->src[3] : octx->src[2])
        : NULL;
    const bool use_mv = !is_batched && act_nrows == 1;
    if (scale && !use_mv) {
        mmctx->store_row = resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false);
    } else {
        mmctx->store_row = resolve_hvx_tiled_store_row_fn(dst_elem_size, bias != NULL && !is_batched, bias_elem_size);
    }
    mmctx->flat_store_1x1 = resolve_hvx_flat_store_1x1_fn(dst_elem_size);
    mmctx->flat_store_2x1 = resolve_hvx_flat_store_2x1_fn(dst_elem_size);

    bool need_quant = true;

    switch (kparams->kernel_type) {
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F32) ? quantize_f32_f16 : quantize_f16_f16;
            need_quant             = (act->type == HTP_TYPE_F32);
            mmctx->type            = (act->type == HTP_TYPE_F32) ? "f32-f16" : "f16-f16";
            mmctx->vec_dot_1x1     = flat_vec_dot_f16_f16_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f16_f16_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f16_f16_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "f32-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_f32_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f32_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f32_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_BF16_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "bf16-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_bf16_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_bf16_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_bf16_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        default: {
            if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, ne00) != 0) {
                return HTP_STATUS_NO_SUPPORT;
            }

            const uint32_t qk = HTP_MM_ACT_BLOCK_K;
            const uint32_t nb = (ne10 + qk - 1) / qk;
            const uint32_t total_nb = act_nrows * nb;

            if (act_nrows < octx->n_hvx && !is_batched) {
                n_quant_tasks = MIN(total_nb, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
                for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
                    uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
                    uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
                    mmctx->quant_ib_first[ith] = ib_first;
                    mmctx->quant_ib_last[ith]  = ib_last;
                    mmctx->quant_r[ith]        = ib_first / nb;
                    mmctx->quant_c[ith]        = ib_first % nb;
                }
            } else {
                n_quant_tasks = MIN(act_nrows, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
            }
            break;
        }
    }

    htp_mm_act_preop_init(&mmctx->preop, octx, kparams, (uint32_t) act_elem_size, ne10, ne10, 0u);

    const uint32_t m_chunk = (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows)
                           ? (uint32_t) kparams->m_chunk : act_nrows;
    const uint32_t m_layout_rows = m_chunk;

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, m_layout_rows, octx->n_hvx,
                                    dst_row_size, src0_row_size, act_elem_size, bias ? bias->nb[1] : 0,
                                    (size_t) kparams->vtcm_scale_size, mmctx->preop.vtcm_norm_bytes,
                                    mmctx->preop.aux_elem_size, kparams->n_prefetch, false, false);

    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-%s : src0-vtcm-size %zu act-vtcm-size %zu dst-vtcm-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-%s : %ux%ux%ux%u * %ux%ux%ux%u-> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type, src0->ne[0],
         src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3], dst->ne[0],
         dst->ne[1], dst->ne[2], dst->ne[3], src0->data, act->data, dst->data);

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type,
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_bias);
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    mmctx->vtcm_gate_raw = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_gate_raw, mmctx->preop.norm_gate != NULL);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        const bool per_ch = htp_mm_scale_is_per_channel(smode);
        const size_t scale_bytes = per_ch ? ((size_t) ne01 * sizeof(float)) : sizeof(float);
        mmctx->scale_ct_stride = per_ch ? 32u : 0u;
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, !per_ch);
    }
    htp_mm_act_preop_load(&mmctx->preop, octx->ctx->dma[0],
                          VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, mmctx->preop.norm_w != NULL),
                          mmctx->vtcm_src0);
    if (mmctx->preop.aux_elem_size != 0u) {
        mmctx->vtcm_gate_raw_stride = hex_round_up((size_t) ne10 * mmctx->preop.aux_elem_size, 128);
    }

    mmctx->vtcm_src0_stride = src0_row_size_padded;
    mmctx->vtcm_act_stride  = act_row_size;
    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) {
        mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM ||
               ((kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
                 kparams->kernel_type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM) &&
                act_elem_size == sizeof(__fp16))) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * act_elem_size, 128);
    } else {
        mmctx->vtcm_act_raw_stride = 0;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        for (uint32_t m_start = 0; m_start < act_nrows; m_start += m_chunk) {
            const uint32_t cur_m_rows = MIN(act_nrows - m_start, m_chunk);
            mmctx->cur_m_start = m_start;
            mmctx->cur_m_rows  = cur_m_rows;

            if (need_quant) {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);
                hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);

                const uint32_t qk = HTP_MM_ACT_BLOCK_K;
                const uint32_t nb = (ne10 + qk - 1) / qk;
                const uint32_t total_nb = cur_m_rows * nb;
                uint32_t quant_tasks;
                work_queue_func_t q_func;
                if (cur_m_rows < octx->n_hvx && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW)) {
                    quant_tasks = MIN(total_nb, octx->n_hvx);
                    q_func = htp_mm_act_quant_block_func(src0->type, act->type);
                    for (uint32_t ith = 0; ith < quant_tasks; ++ith) {
                        uint32_t ib_first = (total_nb * ith) / quant_tasks;
                        uint32_t ib_last  = (total_nb * (ith + 1)) / quant_tasks;
                        mmctx->quant_ib_first[ith] = ib_first;
                        mmctx->quant_ib_last[ith]  = ib_last;
                        mmctx->quant_r[ith]        = ib_first / nb;
                        mmctx->quant_c[ith]        = ib_first % nb;
                    }
                } else {
                    quant_tasks = MIN(cur_m_rows, octx->n_hvx);
                    q_func = quant_task_func;
                    mmctx->n_quant_rows_per_hvx = (cur_m_rows + quant_tasks - 1) / quant_tasks;
                }
                mmctx->n_quant_tasks = quant_tasks;
                work_queue_run(octx->ctx->hvx_queue, q_func, mmctx, quant_tasks);
            } else {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
                hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
            }

            work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, octx->n_hvx);
        }
    } else {
        mmctx->cur_m_start = 0;
        mmctx->cur_m_rows  = act_nrows;

        if (need_quant) {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
        } else {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
            hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        }

        work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, octx->n_hvx);
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    htp_matmul_tensors_preamble;
    const struct htp_tensor * restrict __attribute__((unused)) ids = octx->src[2];
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const size_t src0_row_size = nb01;

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne10 + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t dst_row_size = (size_t) ne0 * sizeof(float);
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, act_nrows, octx->n_hvx,
                                    dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, 0, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-id-%s : src0-spad-size %zu act-spad-size %zu bias-spad-size 0 dst-spad-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-id-%s : %ux%ux%ux%u * %ux%ux%ux%u (%ux%ux%ux%u) -> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3],
         ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], src0->data,
         act->data, dst->data);

    // Make sure the reserved vtcm size is sufficient
    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type, octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0) ? octx->src[3] : NULL;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = NULL;
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        size_t scale_bytes = sizeof(float);
        bool splat_scalar = false;
        if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
            scale_bytes            = sizeof(float);
            splat_scalar           = true;
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
            scale_bytes            = (size_t) ne01 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
            scale_bytes            = (size_t) ne02 * sizeof(float);
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 1;
        } else {
            scale_bytes            = (size_t) ne01 * ne02 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = ne01;
        }
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, splat_scalar);
    }

    mmctx->vtcm_src0_stride    = src0_row_size_padded;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(nb01, 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start     = src0_row_start;
    mmctx->src0_row_end       = src0_row_end;
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);

    const bool has_scale  = (kparams->scale_mask & 1) != 0 && octx->src[3] != NULL;
    const bool scalar_exp = has_scale && (htp_mm_scale_mode_get(kparams->scale_mode, 0) == HTP_MM_FUSED_SCALE_PER_EXPERT);
    mmctx->store_row = has_scale
        ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, scalar_exp)
        : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, ne00) == 0) {
        return hvx_mm_matmul_id_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_tiled : hvx_mv_id_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

static int hvx_mm_matmul_id_nx_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const size_t src0_row_size = src0->nb[1];

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, 0, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 2 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            size_t scale_bytes = sizeof(float);
            bool splat_scalar = false;
            if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
                scale_bytes                = sizeof(float);
                splat_scalar               = true;
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
                scale_bytes                = (size_t) sw->ne[1] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                scale_bytes                = (size_t) sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 1;
                mmctx->scales_scalar_exp[p] = 1;
            } else {
                scale_bytes                = (size_t) sw->ne[1] * sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = sw->ne[1];
                mmctx->scales_scalar_exp[p] = 0;
            }
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, splat_scalar);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    FARF(HIGH, "matmul-id-nx: src0 %d:%d:%d type %s nrows %u, act %d:%d:%d nrows %u, vtcm %zu/%zu, nhvx %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], mmctx->type, src0->ne[1],
         act->ne[0], act->ne[1], act->ne[2], act_nrows,
         L.total_bytes, octx->ctx->vtcm_size, octx->n_hvx);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx    = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks           = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id_nx(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(src0->nb[1], 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, src0->ne[0]) == 0) {
        return hvx_mm_matmul_id_nx_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_nx_tiled : hvx_mv_id_nx_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

int hvx_mm_matmul_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict src0 = octx->src[0]; // first weight
    const struct htp_tensor * restrict act  = octx->src[n_weights]; // activation x

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act  = act;

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    mmctx->act_nrows   = act_nrows;
    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    const size_t src0_row_size = src0->nb[1];
    for (uint32_t p = 0; p < n_weights; ++p) {
        const struct htp_tensor * sw = octx->src[p];
        if (!sw) continue;
        if (hvx_mm_init_tiled_vec_dot(mmctx, sw->type, sw->ne[0]) != 0) {
            return HTP_STATUS_NO_SUPPORT;
        }
        mmctx->vec_dot_32x1_nx[p] = mmctx->vec_dot_32x1;
        mmctx->vec_dot_32x2_nx[p] = mmctx->vec_dot_32x2;
    }

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }

    const size_t act_row_size  = kparams->act_row_size;
    const size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    htp_mm_act_preop_init(&mmctx->preop, octx, kparams, (uint32_t) act_elem_size, act->ne[0], act->ne[0], 0u);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, (int) kparams->vtcm_wtype, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, mmctx->preop.vtcm_norm_bytes,
                                    mmctx->preop.aux_elem_size, kparams->n_prefetch, false, true);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_act_raw, quant_task_func != NULL);
    mmctx->vtcm_gate_raw = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_gate_raw, mmctx->preop.norm_gate != NULL);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 1 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            const bool per_ch = htp_mm_scale_is_per_channel(smode);
            const size_t scale_bytes = per_ch ? ((size_t) sw->ne[1] * sizeof(float)) : sizeof(float);
            mmctx->scales_ct_stride[p] = per_ch ? 32u : 0u;
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, !per_ch);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }
    htp_mm_act_preop_load(&mmctx->preop, octx->ctx->dma[0],
                          VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, mmctx->preop.norm_w != NULL),
                          mmctx->vtcm_src0);
    if (mmctx->preop.aux_elem_size != 0u) {
        mmctx->vtcm_gate_raw_stride = hex_round_up((size_t) act->ne[0] * mmctx->preop.aux_elem_size, 128);
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (quant_task_func) {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
        mmctx->n_quant_tasks = n_quant_tasks;
        work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
    } else {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
    }

    work_queue_run(octx->ctx->hvx_queue, hvx_mm_nx_2d_tiled, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>

#include <assert.h>
#include <string.h>

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen35-npu.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

static void dequantize_tiled_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    tiled_dequantize_state_t * state = (tiled_dequantize_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < (unsigned int) state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        state->task_fn(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

typedef struct {
    tiled_dequant_task_fn_t     dequant_fn;
    int_rescale_superblock_fn_t rescale_2k_fn;
    int_rescale_superblock_fn_t rescale_tail_fn;
    uint32_t                    tile_k_shift;
} q35_hmx_type_entry;

static q35_hmx_type_entry g_hmx_type_table[16];
static bool               g_hmx_type_table_ready = false;

void q35_hmx_init_type_tables(void) {
    if (g_hmx_type_table_ready) {
        return;
    }
    memset(g_hmx_type_table, 0, sizeof(g_hmx_type_table));
    static const int types[] = { HTP_TYPE_F16, HTP_TYPE_Q4_0, HTP_TYPE_Q4_1, HTP_TYPE_Q8_0, HTP_TYPE_Q6_K };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        const int t = types[i];
        q35_hmx_type_entry * e = &g_hmx_type_table[t];
        switch (t) {
            case HTP_TYPE_Q4_0: e->dequant_fn = dequantize_tiled_weight_to_fp16_task_q4_0;    break;
            case HTP_TYPE_Q4_1: e->dequant_fn = dequantize_tiled_weight_to_fp16_task_q4_1_wb; break;
            case HTP_TYPE_Q8_0: e->dequant_fn = dequantize_tiled_weight_to_fp16_task_q8_0;    break;
            case HTP_TYPE_Q6_K: e->dequant_fn = dequantize_tiled_weight_to_fp16_task_q6_k;    break;
            default:            e->dequant_fn = NULL; break;
        }
        resolve_int_weight_rescale_fns(t, &e->rescale_2k_fn, &e->rescale_tail_fn);
        e->tile_k_shift = q35_type_get_tile_k_shift(t);
    }
    g_hmx_type_table_ready = true;
}

static inline const q35_hmx_type_entry * hmx_get_type_entry(int weight_type) {
    return ((unsigned) weight_type < 16u) ? &g_hmx_type_table[weight_type] : &g_hmx_type_table[0];
}

static void rescale_int_weight_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    int_weight_rescale_state_t * state = (int_weight_rescale_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < state->n_tasks; task_id += n) {
        uint32_t start = task_id * state->n_units_per_task;
        if (start >= state->n_tot_units) {
            break;
        }
        uint32_t end = hex_smin(start + state->n_units_per_task, state->n_tot_units);
        rescale_int_weight_to_int8_task(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void rescale_int_weight_split_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    int_weight_rescale_state_t * state = (int_weight_rescale_state_t *) data;
    struct htp_thread_trace *    tr    = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);

    const uint32_t n_col_tiles       = state->n_col_tiles;
    const uint32_t n_k_tiles         = state->n_k_tiles;
    const uint32_t n_groups          = state->n_groups;
    const uint32_t tail_tiles        = state->tail_tiles;
    const uint32_t aligned_tile_size = state->aligned_tile_size;
    const uint32_t raw_shift         = state->raw_shift;
    const uint32_t gran_shift        = (raw_shift > 1u) ? raw_shift : 1u;
    const uint32_t total_chunks      = (n_col_tiles * n_k_tiles) >> gran_shift;
    const uint32_t t_start           = ((total_chunks * i) >> 3) << gran_shift;
    const uint32_t t_end             = ((total_chunks * (i + 1u)) >> 3) << gran_shift;

    uint32_t p_cnt = 0u;
    if (t_start < t_end) {
        const uint32_t paired_col_tiles =
#if __HVX_ARCH__ >= 79
            n_col_tiles & ~1u;
#else
            0u;
#endif
        const int_rescale_superblock_fn_t rescale_2k_fn = state->rescale_2k_fn;
        const int_rescale_superblock_fn_t tail_fn       = (tail_tiles == HTP_MM_HMX_W8A8_KGROUP_TILES)
                                                        ? rescale_2k_fn
                                                        : state->rescale_tail_fn;
        const int_rescale_subblock_fn_t   range_fn      = state->rescale_range_fn;

        uint32_t u = 0u;
        for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
            const uint32_t ct_base = ct * n_k_tiles;
            if (ct_base + n_k_tiles <= t_start) {
                u += n_groups;
                continue;
            }
            if (ct_base >= t_end) {
                break;
            }
            for (uint32_t g = 0u; g < n_groups; ++g, ++u) {
                const bool     is_full_group  = (g + 1u < n_groups);
                const uint32_t tiles_in_group = is_full_group ? HTP_MM_HMX_W8A8_KGROUP_TILES : tail_tiles;
                const uint32_t kt_group_base  = g << 6;
                const uint32_t u_lo           = ct_base + kt_group_base;
                const uint32_t u_hi           = u_lo + tiles_in_group;
                if (u_hi <= t_start) {
                    continue;
                }
                if (u_lo >= t_end) {
                    break;
                }

                const uint32_t  kt_lo    = (t_start > u_lo) ? (t_start - u_lo) : 0u;
                const uint32_t  kt_hi    = (t_end < u_hi) ? (t_end - u_lo) : tiles_in_group;
                const uint8_t * src_base = state->src_raw + ((size_t) u_lo >> raw_shift) * aligned_tile_size;
                uint8_t *       dst_wt;
                size_t          dst_tile_stride;
                if (ct < paired_col_tiles) {
                    const uint32_t jp   = ct >> 1;
                    const uint32_t half = ct & 1u;
                    dst_tile_stride = 2u * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
                    dst_wt          = state->dst_wt_base + ((size_t) jp * n_k_tiles + kt_group_base) * dst_tile_stride
                                    + (size_t) half * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
                } else {
                    dst_tile_stride = HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
                    dst_wt          = state->dst_wt_base + (size_t) u_lo * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
                }
                float *      dst_scales = state->dst_scales_base + (size_t) u * 32u;
                HVX_Vector * bias_out   = (HVX_Vector *) (state->dst_bias_base + (size_t) u * (2u * HTP_MM_HMX_BIAS_BANK_SIZE));

                if (kt_lo == 0u && kt_hi == tiles_in_group) {
                    const int_rescale_superblock_fn_t fn = is_full_group ? rescale_2k_fn : tail_fn;
                    fn(src_base, dst_wt, dst_tile_stride, dst_scales, bias_out, tiles_in_group);
                } else {
                    // Contiguous range [t_start, t_end) splits at most 2 units (start and end boundaries)
                    int_weight_rescale_partial_t * p = &state->partials[i * 2u + p_cnt++];
                    range_fn(src_base, dst_wt, dst_tile_stride, tiles_in_group, kt_lo, kt_hi,
                             &p->max_sf, &p->sum_w, &p->l1_w);
                    p->dst_scales = dst_scales;
                    p->bias_out   = bias_out;
                    p->unit_idx   = u;
                }
            }
        }
    }
    state->part_count[i] = p_cnt;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void hmx_matmul_fp16_worker_fn(const htp_thread_t * th, void * data) {
    (void) th;
    q35_hmx_job_t * job = (q35_hmx_job_t *) data;
    FARF(HIGH, "hmx-mm-fp16-job: n_row_tiles %u n_col_tiles %u n_dot_tiles %u",
         job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                        job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
}

static void hmx_matmul_w8a8_worker_fn(const htp_thread_t * th, void * data) {
    (void) th;
    q35_hmx_job_t * job = (q35_hmx_job_t *) data;
    FARF(HIGH, "hmx-mm-w8a8-job: n_row_tiles %u n_col_tiles %u n_dot_tiles %u n_groups %u",
         job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles, job->n_groups);
    core_dot_chunk_w8a8_sm((uint8_t *) job->output, (const uint8_t *) job->activation,
                           (const uint8_t *) job->weight, job->weight_bias,
                           job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles, job->n_groups);
}

void q35_hmx_submit_matmul(
        struct htp_context * ctx,
        q35_hmx_job_t *      job,
        __fp16 *             output,
        const __fp16 *       activation,
        const __fp16 *       weight,
        const __fp16 *       scales,
        uint32_t             n_row_tiles,
        uint32_t             n_col_tiles,
        uint32_t             n_dot_tiles) {
    job->output      = output;
    job->activation  = activation;
    job->weight      = weight;
    job->scales      = scales;
    job->weight_bias = NULL;
    job->n_row_tiles = n_row_tiles;
    job->n_col_tiles = n_col_tiles;
    job->n_dot_tiles = n_dot_tiles;
    job->n_groups    = 1u;
    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_fp16_worker_fn, job));
}

void q35_hmx_init_unit_scales(__fp16 * vtcm_scales) {
    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
}

bool q35_hmx_weight_needs_dequant(int weight_type, bool is_tiled) {
    (void) is_tiled;
    return hmx_get_type_entry(weight_type)->dequant_fn != NULL;
}

void q35_hmx_dequant_tiled_weight_chunk(
        struct htp_context *  ctx,
        __fp16 *              vtcm_dst,
        const void *          weight_src_vtcm,
        uint32_t              n_cols,
        uint32_t              k_block,
        int                   weight_type,
        struct fastdiv_values n_k_tiles_div) {
    (void) n_k_tiles_div;
    const q35_hmx_type_entry * te = hmx_get_type_entry(weight_type);
    if (!te->dequant_fn) {
        return;
    }

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0);

    const size_t   n_col_tiles    = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
    const uint32_t n_weight_tiles = k_block >> te->tile_k_shift;
    const size_t   n_tot_tiles    = n_col_tiles * n_weight_tiles;

    const int n_hvx = Q35_N_HVX;
    const size_t n_tiles_per_task = (n_hvx == 1) ? n_tot_tiles : fastdiv(n_tot_tiles + n_hvx - 1, &ctx->n_hvx_divs[n_hvx]);
    int n_tasks = 1;
    while (n_tasks < n_hvx && (size_t) n_tasks * n_tiles_per_task < n_tot_tiles) {
        n_tasks++;
    }

    tiled_dequantize_state_t state;
    state.n_tasks          = n_tasks;
    state.n_tot_tiles      = n_tot_tiles;
    state.n_tiles_per_task = n_tiles_per_task;
    state.dst              = vtcm_dst;
    state.src              = (const uint8_t *) weight_src_vtcm;
    state.task_fn          = te->dequant_fn;

    q35_spmd_run(ctx, dequantize_tiled_worker_loop, &state, n_tasks);
}

void q35_hmx_submit_matmul_w8a8(
        struct htp_context * ctx,
        q35_hmx_job_t *      job,
        void *               output,
        const void *         activation,
        const void *         weight_buf,
        size_t               weight_bias_offset,
        uint32_t             n_row_tiles_64,
        uint32_t             n_col_tiles,
        uint32_t             n_dot_tiles,
        uint32_t             n_groups) {
    job->output      = (__fp16 *) output;
    job->activation  = (const __fp16 *) activation;
    job->weight      = (const __fp16 *) weight_buf;
    job->scales      = NULL;
    job->weight_bias = (const uint8_t *) weight_buf + weight_bias_offset;
    job->n_row_tiles = n_row_tiles_64;
    job->n_col_tiles = n_col_tiles;
    job->n_dot_tiles = n_dot_tiles;
    job->n_groups    = n_groups;
    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_w8a8_worker_fn, job));
}

void q35_hmx_rescale_int_weight_chunk(
        struct htp_context *          ctx,
        void *                        vtcm_weight_buf,
        size_t                        weight_bias_offset,
        size_t                        weight_scales_offset,
        const void *                  weight_src_raw,
        uint32_t                      n_cols,
        uint32_t                      k_block,
        uint32_t                      n_groups,
        const struct fastdiv_values * n_groups_div,
        uint32_t                      aligned_tile_size,
        int                           weight_type) {
    const uint32_t n_col_tiles = (uint32_t) hmx_ceil_div(n_cols, 32);
    const uint32_t n_k_tiles   = k_block >> 5;
    const uint32_t tail_tiles  = n_k_tiles - ((n_groups - 1u) << 6);
    const uint32_t n_tot_units = n_col_tiles * n_groups;
    if (n_tot_units == 0) {
        return;
    }

    const int      n_hvx            = Q35_N_HVX;
    const uint32_t n_units_per_task = (n_hvx <= 1) ? n_tot_units
                                    : fastdiv(n_tot_units + (uint32_t) n_hvx - 1, &ctx->n_hvx_divs[n_hvx]);

    const q35_hmx_type_entry * te = hmx_get_type_entry(weight_type);
    int_weight_rescale_state_t state;
    state.rescale_2k_fn     = te->rescale_2k_fn;
    state.rescale_tail_fn   = te->rescale_tail_fn;
    state.rescale_range_fn  = (weight_type == HTP_TYPE_Q4_0) ? rescale_q4_0_weight_subblock_range
                            : (weight_type == HTP_TYPE_Q8_0) ? rescale_q8_0_weight_subblock_range
                                                             : NULL;
    state.scale_mul         = (weight_type == HTP_TYPE_Q4_0) ? (8.0f / 127.0f) : (128.0f / 127.0f);
    state.dst_wt_base       = (uint8_t *) vtcm_weight_buf;
    state.dst_bias_base     = (uint8_t *) vtcm_weight_buf + weight_bias_offset;
    state.dst_scales_base   = (float *) ((uint8_t *) vtcm_weight_buf + weight_scales_offset);
    state.src_raw           = (const uint8_t *) weight_src_raw;
    state.n_col_tiles       = n_col_tiles;
    state.n_k_tiles         = n_k_tiles;
    state.n_groups          = n_groups;
    state.tail_tiles        = tail_tiles;
    state.aligned_tile_size = aligned_tile_size;
    state.raw_shift         = te->tile_k_shift - 5u;
    state.n_tot_units       = n_tot_units;
    state.n_units_per_task  = n_units_per_task;
    state.n_tasks           = hex_smin(n_tot_units, (uint32_t) n_hvx);
    state.n_groups_div      = *n_groups_div;

    // Split when units leave workers idle or short tail groups skew tile counts across workers (Q4_0/Q8_0)
    const uint32_t gran_shift = (state.raw_shift > 1u) ? state.raw_shift : 1u;
    const bool     imbalanced = (n_tot_units < (uint32_t) n_hvx) ||
                                ((n_tot_units & ((uint32_t) n_hvx - 1u)) != 0u) ||
                                ((tail_tiles != HTP_MM_HMX_W8A8_KGROUP_TILES) &&
                                 ((n_col_tiles & ((uint32_t) n_hvx - 1u)) != 0u));
    if (state.rescale_range_fn != NULL && n_hvx == 8 && imbalanced &&
        (n_k_tiles & ((1u << gran_shift) - 1u)) == 0u && ctx->ddr_spad_base != NULL &&
        ctx->ddr_spad_size >= 2u * (size_t) n_hvx * sizeof(int_weight_rescale_partial_t)) {
        uint32_t                       part_count[8] = { 0u };
        int_weight_rescale_partial_t * partials      = (int_weight_rescale_partial_t *) ctx->ddr_spad_base;
        state.partials   = partials;
        state.part_count = part_count;
        q35_spmd_run(ctx, rescale_int_weight_split_worker_loop, &state, n_hvx);

        // Merge boundary partials (adjacent by unit_idx because worker tile ranges are contiguous)
        uint32_t     cur_u      = UINT32_MAX;
        HVX_Vector   acc_max    = { 0 };
        HVX_Vector   acc_sum    = { 0 };
        HVX_Vector   acc_l1     = { 0 };
        float *      cur_scales = NULL;
        HVX_Vector * cur_bias   = NULL;
        for (uint32_t wi = 0u; wi < (uint32_t) n_hvx; ++wi) {
            const uint32_t cnt = part_count[wi];
            for (uint32_t s = 0u; s < cnt; ++s) {
                const int_weight_rescale_partial_t * p = &partials[wi * 2u + s];
                if (p->unit_idx != cur_u) {
                    if (cur_u != UINT32_MAX) {
                        emit_int_hmx_scales_and_bias(acc_max, state.scale_mul, acc_sum, acc_l1, cur_scales, cur_bias);
                    }
                    cur_u      = p->unit_idx;
                    acc_max    = p->max_sf;
                    acc_sum    = p->sum_w;
                    acc_l1     = p->l1_w;
                    cur_scales = p->dst_scales;
                    cur_bias   = p->bias_out;
                } else {
                    acc_sum = Q6_Vw_vadd_VwVw(acc_sum, p->sum_w);
                    acc_l1  = Q6_Vw_vadd_VwVw(acc_l1,  p->l1_w);
                }
            }
        }
        if (cur_u != UINT32_MAX) {
            emit_int_hmx_scales_and_bias(acc_max, state.scale_mul, acc_sum, acc_l1, cur_scales, cur_bias);
        }
        return;
    }

    q35_spmd_run(ctx, rescale_int_weight_worker_loop, &state, (int) state.n_tasks);
}

#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <HAP_farf.h>

#include <assert.h>
#include <math.h>
#include <string.h>

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#define Q4_IQ4NL_WITH_HVX_TILED
#define Q4_IQ4NL_WITH_HMX_FP
#define Q4_IQ4NL_WITH_HMX_INT
#include "qwen4-npu.h"

// ---------------------------------------------------------------------------
// Low-level HMX helpers (FP16 & W8A8 INT)
// ---------------------------------------------------------------------------

static void dequantize_tiled_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    tiled_dequantize_state_t * state = (tiled_dequantize_state_t *) data;
    struct htp_thread_trace *  tr    = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < (unsigned int) state->n_tasks; task_id += n) {
        uint32_t start = task_id * state->n_tiles_per_task;
        uint32_t end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        state->task_fn(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

typedef void (*q4_vec_dot_32x1_fn_t)(
    const uint32_t           n,
    void * restrict          s,
    const void * restrict    vx,
    const void * restrict    vy,
    uint32_t                 valid_rows,
    const void * restrict    sz,
    hvx_tiled_store_row_fn_t store_row);

typedef float (*q4_dense_dot_fn_t)(const uint8_t * w_row, const float * x, uint32_t K);

typedef struct {
    tiled_dequant_task_fn_t     dequant_fn;
    int_rescale_superblock_fn_t rescale_2k_fn;
    int_rescale_superblock_fn_t rescale_tail_fn;
    int_rescale_subblock_fn_t   rescale_range_fn;
    q4_vec_dot_32x1_fn_t        vec_dot_fn;
    q4_vec_dot_32x1_fn_t        vec_dot_packed_fn;
    q4_dense_dot_fn_t           dense_dot_fn;
} q4_hmx_type_entry;

#define Q4_HMX_TYPE_TABLE_SIZE 32u
static q4_hmx_type_entry g_q4_hmx_type_table[Q4_HMX_TYPE_TABLE_SIZE];
static bool              g_q4_hmx_type_table_ready = false;

static inline const q4_hmx_type_entry * q4_hmx_get_type_entry(int weight_type) {
    if (weight_type < 0 || (uint32_t) weight_type >= Q4_HMX_TYPE_TABLE_SIZE) {
        return NULL;
    }
    return &g_q4_hmx_type_table[weight_type];
}

static inline tiled_dequant_task_fn_t q4_hmx_get_dequant_worker_fn(int weight_type, bool is_tiled) {
    (void) is_tiled;
    const q4_hmx_type_entry * e = q4_hmx_get_type_entry(weight_type);
    return e ? e->dequant_fn : NULL;
}

static void rescale_int_weight_worker_loop(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    int_weight_rescale_state_t * state = (int_weight_rescale_state_t *) data;
    struct htp_thread_trace *    tr    = th->trace;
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

static inline void q4_resolve_int_weight_rescale_fns(
        int32_t                                weight_type,
        int_rescale_superblock_fn_t * restrict fn_2k,
        int_rescale_superblock_fn_t * restrict fn_tail) {
    const q4_hmx_type_entry * e = q4_hmx_get_type_entry(weight_type);
    if (e) {
        *fn_2k   = e->rescale_2k_fn;
        *fn_tail = e->rescale_tail_fn;
    } else {
        *fn_2k   = NULL;
        *fn_tail = NULL;
    }
}

static void hmx_matmul_fp16_worker_fn(const htp_thread_t * th, void * data) {
    (void) th;
    q4_hmx_job_t * job = (q4_hmx_job_t *) data;
    core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                        job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
}

static void hmx_matmul_w8a8_worker_fn(const htp_thread_t * th, void * data) {
    (void) th;
    q4_hmx_job_t * job = (q4_hmx_job_t *) data;
    core_dot_chunk_w8a8_sm((uint8_t *) job->output, (const uint8_t *) job->activation,
                           (const uint8_t *) job->weight, job->weight_bias,
                           job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles, job->n_groups);
}

void q4_hmx_submit_matmul(
        struct htp_context * ctx,
        q4_hmx_job_t *       job,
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

void q4_hmx_init_unit_scales(__fp16 * vtcm_scales) {
    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
}

bool q4_hmx_weight_needs_dequant(int weight_type, bool is_tiled) {
    return q4_hmx_get_dequant_worker_fn(weight_type, is_tiled) != NULL;
}

void q4_hmx_dequant_tiled_weight_chunk(
        struct htp_context *  ctx,
        __fp16 *              vtcm_dst,
        const void *          weight_src_vtcm,
        uint32_t              n_cols,
        uint32_t              k_block,
        int                   weight_type,
        struct fastdiv_values n_k_tiles_div) {
    tiled_dequant_task_fn_t dequant_fn = q4_hmx_get_dequant_worker_fn(weight_type, true);
    if (!dequant_fn) {
        return;
    }

    const size_t   n_col_tiles    = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
    const uint32_t n_weight_tiles = k_block >> q4_type_get_tile_k_shift(weight_type);
    const size_t   n_tot_tiles    = n_col_tiles * n_weight_tiles;
    const uint32_t n_hvx          = Q4_N_HVX;

    size_t n_tiles_per_task = (n_hvx == 1u) ? n_tot_tiles : fastdiv(n_tot_tiles + n_hvx - 1u, &ctx->n_hvx_divs[n_hvx]);
    uint32_t n_tasks = 1u;
    while (n_tasks < n_hvx && (size_t) n_tasks * n_tiles_per_task < n_tot_tiles) {
        n_tasks++;
    }

    tiled_dequantize_state_t state;
    state.n_tasks           = n_tasks;
    state.n_tot_tiles       = (uint32_t) n_tot_tiles;
    state.n_tiles_per_task  = (uint32_t) n_tiles_per_task;
    state.dst               = vtcm_dst;
    state.src               = (const uint8_t *) weight_src_vtcm;
    state.task_fn           = dequant_fn;
    state.n_cols            = n_cols;
    state.k_block           = k_block;
    state.row_stride        = q35_type_get_row_size(weight_type, k_block);
    state.weight_type       = (uint32_t) weight_type;
    state.n_k_tiles         = k_block >> 5;
    state.n_weight_tiles    = n_weight_tiles;
    state.n_k_tiles_div     = n_k_tiles_div;
    state.tile_size         = q4_type_get_tile_size(weight_type);
    state.aligned_tile_size = q4_type_get_tile_padded_size(weight_type);

    q4_spmd_dispatch(ctx->spmd, dequantize_tiled_worker_loop, &state, n_tasks);
}

void q4_hmx_submit_matmul_w8a8(
        struct htp_context * ctx,
        q4_hmx_job_t *       job,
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

void q4_hmx_rescale_int_weight_chunk(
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
    const uint32_t n_col_tiles = (uint32_t) hmx_ceil_div(n_cols, 32u);
    const uint32_t n_k_tiles   = k_block >> 5;
    const uint32_t tail_tiles  = n_k_tiles - ((n_groups - 1u) << 6);
    const uint32_t n_tot_units = n_col_tiles * n_groups;
    if (n_tot_units == 0u) {
        return;
    }

    const uint32_t n_hvx            = Q4_N_HVX;
    const uint32_t n_units_per_task = (n_hvx <= 1u) ? n_tot_units
                                    : fastdiv(n_tot_units + n_hvx - 1u, &ctx->n_hvx_divs[n_hvx]);

    const q4_hmx_type_entry * te = q4_hmx_get_type_entry(weight_type);
    int_weight_rescale_state_t state;
    q4_resolve_int_weight_rescale_fns(weight_type, &state.rescale_2k_fn, &state.rescale_tail_fn);
    state.rescale_range_fn  = te ? te->rescale_range_fn : NULL;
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
    state.raw_shift         = 0u;
    state.n_tot_units       = n_tot_units;
    state.n_units_per_task  = n_units_per_task;
    state.n_tasks           = hex_smin(n_tot_units, n_hvx);
    state.n_groups_div      = *n_groups_div;

    // Split when units leave workers idle or short tail groups skew tile counts across workers
    const uint32_t gran_shift = (state.raw_shift > 1u) ? state.raw_shift : 1u;
    const bool     imbalanced = (n_tot_units < n_hvx) ||
                                ((n_tot_units & (n_hvx - 1u)) != 0u) ||
                                ((tail_tiles != HTP_MM_HMX_W8A8_KGROUP_TILES) &&
                                 ((n_col_tiles & (n_hvx - 1u)) != 0u));
    const size_t   part_bytes = hex_align_up(2u * (size_t) n_hvx * sizeof(int_weight_rescale_partial_t), 128u);
    if (state.rescale_range_fn != NULL && n_hvx == 8u && imbalanced &&
        (n_k_tiles & ((1u << gran_shift) - 1u)) == 0u && ctx->ddr_spad_base != NULL &&
        ctx->ddr_spad_size >= part_bytes + 1024u * 1024u) {
        // Place partials at the tail of ddr_spad so MoE routing tables at the head stay intact
        uint32_t                       part_count[8] = { 0u };
        int_weight_rescale_partial_t * partials      = (int_weight_rescale_partial_t *) (ctx->ddr_spad_base + ctx->ddr_spad_size - part_bytes);
        state.partials   = partials;
        state.part_count = part_count;
        q4_spmd_dispatch(ctx->spmd, rescale_int_weight_split_worker_loop, &state, n_hvx);

        uint32_t     cur_u      = UINT32_MAX;
        HVX_Vector   acc_max    = { 0 };
        HVX_Vector   acc_sum    = { 0 };
        HVX_Vector   acc_l1     = { 0 };
        float *      cur_scales = NULL;
        HVX_Vector * cur_bias   = NULL;
        for (uint32_t wi = 0u; wi < n_hvx; ++wi) {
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

    q4_spmd_dispatch(ctx->spmd, rescale_int_weight_worker_loop, &state, state.n_tasks);
}

// ---------------------------------------------------------------------------
// Path 1: Non-tiled dense linear (F32 / F16 / BF16 / Q8_0 / Q4_0 / IQ4_NL / Q6_K)
// ---------------------------------------------------------------------------

static inline float q4_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t) b) << 16;
    return v.f;
}

static inline float q4_clamp_f32_to_f16(float x) {
    if (x > 65504.0f)  x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return x;
}

// Copy VTCM bytes into an L1D stack buffer via HVX so scalar reads never hit VTCM
static inline void q4_vtcm_stage_to_l1(void * dst_l1, const void * src_vtcm, size_t nbytes) {
    uint8_t *       d = (uint8_t *) dst_l1;
    const uint8_t * s = (const uint8_t *) src_vtcm;
    asm("" : "+r"(d));
    size_t off = 0u;
    for (; off + 128u <= nbytes; off += 128u) {
        hvx_vmemu(d + off) = hvx_vmemu(s + off);
    }
    if (off < nbytes) {
        hvx_vec_store_u(d + off, nbytes - off, hvx_vmemu(s + off));
    }
}

static float q4_dot_row_dense_f32(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const float * wf = (const float *) w_row;
    uint32_t k = 0u;
    if (K >= 32u) {
        HVX_Vector v_sum = Q6_V_vzero();
        for (; k + 32u <= K; k += 32u) {
            v_sum = hvx_vec_add_f32_f32(v_sum, hvx_vec_mul_f32_f32(hvx_vmemu(wf + k), hvx_vmemu(x + k)));
        }
        acc = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(v_sum));
    }
    if (k < K) {
        float w_l1[32] __attribute__((aligned(128)));
        float x_l1[32] __attribute__((aligned(128)));
        const uint32_t rem = K - k;
        q4_vtcm_stage_to_l1(w_l1, wf + k, (size_t) rem * sizeof(float));
        q4_vtcm_stage_to_l1(x_l1, x + k,  (size_t) rem * sizeof(float));
        for (uint32_t j = 0u; j < rem; ++j) {
            acc += w_l1[j] * x_l1[j];
        }
    }
    return acc;
}

static float q4_dot_row_dense_f16(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const __fp16 * wh = (const __fp16 *) w_row;
    uint32_t k = 0u;
    if (K >= 64u) {
        HVX_Vector v_sum = Q6_V_vzero();
        for (; k + 64u <= K; k += 64u) {
            const HVX_VectorPair wp = hvx_vec_f16_to_f32(hvx_vmemu(wh + k));
            v_sum = hvx_vec_add_f32_f32(v_sum, hvx_vec_mul_f32_f32(Q6_V_lo_W(wp), hvx_vmemu(x + k)));
            v_sum = hvx_vec_add_f32_f32(v_sum, hvx_vec_mul_f32_f32(Q6_V_hi_W(wp), hvx_vmemu(x + k + 32u)));
        }
        acc = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(v_sum));
    }
    if (k < K) {
        __fp16 w_l1[64] __attribute__((aligned(128)));
        float  x_l1[64] __attribute__((aligned(128)));
        const uint32_t rem = K - k;
        q4_vtcm_stage_to_l1(w_l1, wh + k, (size_t) rem * sizeof(__fp16));
        q4_vtcm_stage_to_l1(x_l1, x + k,  (size_t) rem * sizeof(float));
        for (uint32_t j = 0u; j < rem; ++j) {
            acc += (float) w_l1[j] * x_l1[j];
        }
    }
    return acc;
}

static float q4_dot_row_dense_bf16(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const uint16_t * wb = (const uint16_t *) w_row;
    uint16_t w_l1[64] __attribute__((aligned(128)));
    float    x_l1[64] __attribute__((aligned(128)));
    for (uint32_t k = 0u; k < K; k += 64u) {
        const uint32_t cnt = hex_smin(64u, K - k);
        q4_vtcm_stage_to_l1(w_l1, wb + k, (size_t) cnt * sizeof(uint16_t));
        q4_vtcm_stage_to_l1(x_l1, x + k,  (size_t) cnt * sizeof(float));
        for (uint32_t j = 0u; j < cnt; ++j) {
            acc += q4_bf16_to_f32(w_l1[j]) * x_l1[j];
        }
    }
    return acc;
}

static float q4_dot_row_dense_q8_0(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const uint32_t nb = K >> 5;
    uint8_t b_l1[128] __attribute__((aligned(128)));
    float   x_l1[32]  __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < nb; ++b) {
        q4_vtcm_stage_to_l1(b_l1, w_row + (size_t) b * 34u, 34u);
        q4_vtcm_stage_to_l1(x_l1, x + (size_t) b * 32u, 32u * sizeof(float));
        __fp16 d_h;
        memcpy(&d_h, b_l1, 2u);
        const float    d  = (float) d_h;
        const int8_t * qs = (const int8_t *) (b_l1 + 2u);
        float sum = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            sum += (float) qs[j] * x_l1[j];
        }
        acc += d * sum;
    }
    return acc;
}

static float q4_dot_row_dense_q4_0(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const uint32_t nb = K >> 5;
    uint8_t b_l1[128] __attribute__((aligned(128)));
    float   x_l1[32]  __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < nb; ++b) {
        q4_vtcm_stage_to_l1(b_l1, w_row + (size_t) b * 18u, 18u);
        q4_vtcm_stage_to_l1(x_l1, x + (size_t) b * 32u, 32u * sizeof(float));
        __fp16 d_h;
        memcpy(&d_h, b_l1, 2u);
        const float     d  = (float) d_h;
        const uint8_t * qs = b_l1 + 2u;
        float sum = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const int v0 = (int) (qs[j] & 0x0Fu) - 8;
            const int v1 = (int) (qs[j] >> 4)    - 8;
            sum += (float) v0 * x_l1[j] + (float) v1 * x_l1[j + 16u];
        }
        acc += d * sum;
    }
    return acc;
}

static float q4_dot_row_dense_iq4_nl(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const uint32_t nb = K >> 5;
    uint8_t b_l1[128] __attribute__((aligned(128)));
    float   x_l1[32]  __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < nb; ++b) {
        q4_vtcm_stage_to_l1(b_l1, w_row + (size_t) b * 18u, 18u);
        q4_vtcm_stage_to_l1(x_l1, x + (size_t) b * 32u, 32u * sizeof(float));
        __fp16 d_h;
        memcpy(&d_h, b_l1, 2u);
        const float     d  = (float) d_h;
        const uint8_t * qs = b_l1 + 2u;
        float sum = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const int v0 = (int) kvalues_iq4nl[qs[j] & 0x0Fu];
            const int v1 = (int) kvalues_iq4nl[qs[j] >> 4];
            sum += (float) v0 * x_l1[j] + (float) v1 * x_l1[j + 16u];
        }
        acc += d * sum;
    }
    return acc;
}

static float q4_dot_row_dense_q6_k(const uint8_t * w_row, const float * x, uint32_t K) {
    float acc = 0.0f;
    const uint32_t nb = K >> 8;
    block_q6_K blk_l1 __attribute__((aligned(128)));
    float      x_l1[256] __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < nb; ++b) {
        q4_vtcm_stage_to_l1(&blk_l1, w_row + (size_t) b * sizeof(block_q6_K), sizeof(block_q6_K));
        q4_vtcm_stage_to_l1(x_l1,    x + (size_t) b * 256u, 256u * sizeof(float));
        __fp16 d_h;
        memcpy(&d_h, &blk_l1.d, 2u);
        const float d0 = (float) d_h;
        for (uint32_t n = 0u; n < 2u; ++n) {
            const uint8_t * ql = blk_l1.ql + n * 64u;
            const uint8_t * qh = blk_l1.qh + n * 32u;
            const int8_t *  sc = blk_l1.scales + n * 8u;
            const float *   xn = x_l1 + n * 128u;
            for (uint32_t l = 0u; l < 32u; ++l) {
                const int is = (int) (l >> 4);
                const int q1 = (int) ((ql[l +  0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int) ((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int) ((ql[l +  0u] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int) ((ql[l + 32u] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                acc += d0 * (
                    (float) sc[is + 0] * (float) q1 * xn[l +  0u] +
                    (float) sc[is + 2] * (float) q2 * xn[l + 32u] +
                    (float) sc[is + 4] * (float) q3 * xn[l + 64u] +
                    (float) sc[is + 6] * (float) q4 * xn[l + 96u]);
            }
        }
    }
    return acc;
}

void q4_hmx_init_type_tables(void) {
    if (g_q4_hmx_type_table_ready) {
        return;
    }
    memset(g_q4_hmx_type_table, 0, sizeof(g_q4_hmx_type_table));
    static const int types[] = {
        HTP_TYPE_F32, HTP_TYPE_F16, HTP_TYPE_BF16,
        HTP_TYPE_Q4_0, HTP_TYPE_IQ4_NL, HTP_TYPE_Q8_0, HTP_TYPE_Q6_K,
    };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        const int t = types[i];
        q4_hmx_type_entry * e = &g_q4_hmx_type_table[t];
        switch (t) {
            case HTP_TYPE_F32:
                e->dense_dot_fn = q4_dot_row_dense_f32;
                break;
            case HTP_TYPE_F16:
                e->vec_dot_fn   = tiled_vec_dot_f16_32x1;
                e->dense_dot_fn = q4_dot_row_dense_f16;
                break;
            case HTP_TYPE_BF16:
                e->dense_dot_fn = q4_dot_row_dense_bf16;
                break;
            case HTP_TYPE_Q4_0:
                e->dequant_fn        = dequantize_tiled_weight_to_fp16_task_q4_0;
                e->rescale_range_fn  = rescale_q4_0_weight_subblock_range;
                e->vec_dot_fn        = tiled_vec_dot_q4_0_32x1;
                e->vec_dot_packed_fn = tiled_vec_dot_q4_0_32x1_packed;
                e->dense_dot_fn      = q4_dot_row_dense_q4_0;
                resolve_int_weight_rescale_fns(t, &e->rescale_2k_fn, &e->rescale_tail_fn);
                break;
            case HTP_TYPE_IQ4_NL:
                e->dequant_fn        = dequantize_tiled_weight_to_fp16_task_iq4_nl;
                e->rescale_2k_fn     = rescale_iq4_nl_weight_superblock_2k;
                e->rescale_tail_fn   = rescale_iq4_nl_weight_superblock_tail;
                e->rescale_range_fn  = rescale_iq4_nl_weight_subblock_range;
                e->vec_dot_fn        = tiled_vec_dot_iq4_nl_32x1;
                e->vec_dot_packed_fn = tiled_vec_dot_iq4_nl_32x1_packed;
                e->dense_dot_fn      = q4_dot_row_dense_iq4_nl;
                break;
            case HTP_TYPE_Q8_0:
                e->dequant_fn        = dequantize_tiled_weight_to_fp16_task_q8_0;
                e->rescale_range_fn  = rescale_q8_0_weight_subblock_range;
                e->vec_dot_fn        = tiled_vec_dot_q8_0_32x1;
                e->vec_dot_packed_fn = tiled_vec_dot_q8_0_32x1_packed;
                e->dense_dot_fn      = q4_dot_row_dense_q8_0;
                resolve_int_weight_rescale_fns(t, &e->rescale_2k_fn, &e->rescale_tail_fn);
                break;
            case HTP_TYPE_Q6_K:
                e->dequant_fn   = dequantize_tiled_weight_to_fp16_task_q6_k;
                e->vec_dot_fn   = tiled_vec_dot_q6_k_32x1;
                e->dense_dot_fn = q4_dot_row_dense_q6_k;
                resolve_int_weight_rescale_fns(t, &e->rescale_2k_fn, &e->rescale_tail_fn);
                break;
            default:
                break;
        }
    }
    g_q4_hmx_type_table_ready = true;
}

typedef struct {
    const float *     vtcm_x_f32;
    uint8_t *         vtcm_w_base;
    uint8_t *         vtcm_out_base;
    uint64_t          w_addr;
    q4_dense_dot_fn_t dot_fn;
    uint32_t          row_bytes;
    uint32_t          row_aligned;
    uint32_t          T_chunk;
    uint32_t          K;
    uint32_t          N;
} q4_dense_mm_ctx;

static inline void q4_dense_mm_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 dst_is_f32) {
    const q4_dense_mm_ctx * st = (const q4_dense_mm_ctx *) data;
    dma_queue *             dq = th->dma_q;

    const uint32_t rows_per_w = (st->N + nth - 1u) / nth;
    const uint32_t r0         = ith * rows_per_w;
    if (r0 >= st->N) {
        return;
    }
    const uint32_t r1 = hex_smin(r0 + rows_per_w, st->N);

    uint8_t * w_buf = st->vtcm_w_base + (size_t) ith * st->row_aligned;
    for (uint32_t r = r0; r < r1; ++r) {
        dma_sync_read(dq, w_buf, st->w_addr + (uint64_t) r * st->row_bytes, st->row_bytes);
        for (uint32_t t = 0u; t < st->T_chunk; ++t) {
            const float * x_t = st->vtcm_x_f32 + (size_t) t * st->K;
            const float   val = st->dot_fn(w_buf, x_t, st->K);
            if (dst_is_f32) {
                hvx_vec_store_u((float *) st->vtcm_out_base + (size_t) t * st->N + r,
                                sizeof(float), hvx_vec_splat_f32(val));
            } else {
                hvx_vec_store_u((__fp16 *) st->vtcm_out_base + (size_t) t * st->N + r,
                                sizeof(__fp16), hvx_vec_splat_f16(q4_clamp_f32_to_f16(val)));
            }
        }
    }
}

static void q4_dense_mm_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_dense_mm_worker_impl(th, nth, ith, data, false);
}

static void q4_dense_mm_f32_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_dense_mm_worker_impl(th, nth, ith, data, true);
}

typedef struct {
    const float * vtcm_w;
    uint64_t      x_ddr_f16;
    float *       vtcm_out;
    uint8_t *     vtcm_x_work;
    uint32_t      T;
    uint32_t      K;
} q4_dense_1row_f32_ctx;

#define Q4_DENSE_1ROW_BATCH 4u

static void q4_dense_1row_f32_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_dense_1row_f32_ctx * st = (const q4_dense_1row_f32_ctx *) data;
    dma_queue *                   dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    const size_t row_b  = (size_t) st->K * sizeof(__fp16);
    const size_t slot_b = hex_align_up((size_t) Q4_DENSE_1ROW_BATCH * row_b, 128u);
    __fp16 *     xb[2]  = {
        (__fp16 *) (st->vtcm_x_work + (size_t) (2u * ith + 0u) * slot_b),
        (__fp16 *) (st->vtcm_x_work + (size_t) (2u * ith + 1u) * slot_b),
    };
    const HVX_Vector * vw    = (const HVX_Vector *) st->vtcm_w;
    const uint32_t     n_v64 = st->K >> 6;

    uint32_t pref = t_start;
    for (uint32_t i = 0u; i < 2u && pref < t_end; ++i) {
        const uint32_t cnt = hex_smin(Q4_DENSE_1ROW_BATCH, t_end - pref);
        const size_t   nb  = (size_t) cnt * row_b;
        dma_queue_push(dq, dma_make_data(xb[i], st->x_ddr_f16 + (uint64_t) pref * row_b), nb, nb, nb, 1u);
        pref += cnt;
    }

    uint32_t cur  = t_start;
    uint32_t slot = 0u;
    while (cur < t_end) {
        const uint32_t cnt = hex_smin(Q4_DENSE_1ROW_BATCH, t_end - cur);
        dma_queue_pop(dq);

        float out_l1[Q4_DENSE_1ROW_BATCH] __attribute__((aligned(128)));
        for (uint32_t k = 0u; k < cnt; ++k) {
            const HVX_Vector * vx    = (const HVX_Vector *) (xb[slot] + (size_t) k * st->K);
            HVX_Vector         v_acc = Q6_V_vzero();
            for (uint32_t v = 0u; v < n_v64; ++v) {
                const HVX_VectorPair xp = hvx_vec_f16_to_f32(vx[v]);
                v_acc = hvx_vec_add_f32_f32(v_acc, hvx_vec_mul_f32_f32(Q6_V_lo_W(xp), vw[2u * v + 0u]));
                v_acc = hvx_vec_add_f32_f32(v_acc, hvx_vec_mul_f32_f32(Q6_V_hi_W(xp), vw[2u * v + 1u]));
            }
            out_l1[k] = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(v_acc));
        }
        hvx_vec_store_u(st->vtcm_out + cur, (size_t) cnt * sizeof(float), hvx_vmem(out_l1));

        if (pref < t_end) {
            const uint32_t ncnt = hex_smin(Q4_DENSE_1ROW_BATCH, t_end - pref);
            const size_t   nnb  = (size_t) ncnt * row_b;
            dma_queue_push(dq, dma_make_data(xb[slot], st->x_ddr_f16 + (uint64_t) pref * row_b), nnb, nnb, nnb, 1u);
            pref += ncnt;
        }

        cur  += cnt;
        slot ^= 1u;
    }
    dma_queue_flush(dq);
}

static int q4_linear_dense(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             N,
        bool                 dst_is_f32) {
    // Fast 8-HVX-worker path for N == 1 F32 weight (e.g. ffn_gate_inp_shexp)
    if (N == 1u && w_type == HTP_TYPE_F32 && dst_is_f32 && T > 4u && (K & 63u) == 0u) {
        const size_t w_bytes   = (size_t) K * sizeof(float);
        const size_t w_aligned = hex_align_up(w_bytes, 128u);
        const size_t out_bytes = hex_align_up((size_t) T * sizeof(float), 128u);
        const size_t slot_b    = hex_align_up((size_t) Q4_DENSE_1ROW_BATCH * K * sizeof(__fp16), 128u);
        const size_t req_vtcm  = w_aligned + out_bytes + (size_t) Q4_N_WORKERS * 2u * slot_b;
        if (req_vtcm <= ctx->vtcm_size) {
            dma_queue * dq        = ctx->dma[0];
            float *     vtcm_w    = (float *) ctx->vtcm_base;
            float *     vtcm_out  = (float *) (ctx->vtcm_base + w_aligned);
            uint8_t *   vtcm_work = ctx->vtcm_base + w_aligned + out_bytes;
            dma_sync_read(dq, vtcm_w, w_addr, w_bytes);
            q4_dense_1row_f32_ctx st = {
                .vtcm_w      = vtcm_w,
                .x_ddr_f16   = x_ddr_f16,
                .vtcm_out    = vtcm_out,
                .vtcm_x_work = vtcm_work,
                .T           = T,
                .K           = K,
            };
            q4_spmd_dispatch(ctx->spmd, q4_dense_1row_f32_worker, &st, hex_smin(Q4_N_WORKERS, T));
            dma_sync_write(dq, dst_ddr, vtcm_out, (size_t) T * sizeof(float));
            return HTP_STATUS_OK;
        }
    }

    const q4_hmx_type_entry * te          = q4_hmx_get_type_entry((int) w_type);
    const q4_dense_dot_fn_t   dot_fn      = te ? te->dense_dot_fn : NULL;
    const uint32_t            row_bytes   = q35_type_get_row_size((int) w_type, K);
    const uint32_t            row_aligned = (uint32_t) hex_align_up(row_bytes, 128u);
    if (!dot_fn || row_bytes == 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const size_t x_f16_row = (size_t) K * sizeof(__fp16);
    const size_t x_f32_row = (size_t) K * sizeof(float);
    const size_t y_row     = (size_t) N * (dst_is_f32 ? sizeof(float) : sizeof(__fp16));
    const size_t w_area    = (size_t) Q4_N_WORKERS * row_aligned;

    const size_t avail     = (ctx->vtcm_size > w_area + 4096u) ? (ctx->vtcm_size - w_area - 4096u) : 0u;
    const size_t per_tok   = x_f16_row + x_f32_row + y_row + 256u;
    uint32_t     t_chunk   = (uint32_t) (avail / per_tok);
    if (t_chunk == 0u) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (t_chunk > T) {
        t_chunk = T;
    }

    uint8_t * vtcm_w      = ctx->vtcm_base;
    uint8_t * vtcm_x_f16  = vtcm_w + w_area;
    uint8_t * vtcm_x_f32  = (uint8_t *) hex_align_up((uintptr_t) (vtcm_x_f16 + (size_t) t_chunk * x_f16_row), 128u);
    uint8_t * vtcm_out    = (uint8_t *) hex_align_up((uintptr_t) (vtcm_x_f32 + (size_t) t_chunk * x_f32_row), 128u);

    dma_queue * dq = ctx->dma[0];
    for (uint32_t t0 = 0u; t0 < T; t0 += t_chunk) {
        const uint32_t nt = hex_smin(t_chunk, T - t0);
        dma_sync_read(dq, vtcm_x_f16, x_ddr_f16 + (uint64_t) t0 * x_f16_row, (size_t) nt * x_f16_row);
        for (uint32_t t = 0u; t < nt; ++t) {
            const __fp16 * src = (const __fp16 *) (vtcm_x_f16 + (size_t) t * x_f16_row);
            float *        dst = (float *) (vtcm_x_f32 + (size_t) t * x_f32_row);
            uint32_t k = 0u;
            for (; k + 64u <= K; k += 64u) {
                const HVX_VectorPair fp = hvx_vec_f16_to_f32(hvx_vmemu(src + k));
                hvx_vec_store_u(dst + k,       128u, Q6_V_lo_W(fp));
                hvx_vec_store_u(dst + k + 32u, 128u, Q6_V_hi_W(fp));
            }
            if (k < K) {
                const uint32_t       rem = K - k;
                const HVX_VectorPair fp  = hvx_vec_f16_to_f32(hvx_vmemu(src + k));
                const uint32_t       n0  = hex_smin(32u, rem);
                hvx_vec_store_u(dst + k, (size_t) n0 * sizeof(float), Q6_V_lo_W(fp));
                if (rem > 32u) {
                    hvx_vec_store_u(dst + k + 32u, (size_t) (rem - 32u) * sizeof(float), Q6_V_hi_W(fp));
                }
            }
        }

        q4_dense_mm_ctx st = {
            .vtcm_x_f32    = (const float *) vtcm_x_f32,
            .vtcm_w_base   = vtcm_w,
            .vtcm_out_base = vtcm_out,
            .w_addr        = w_addr,
            .dot_fn        = dot_fn,
            .row_bytes     = row_bytes,
            .row_aligned   = row_aligned,
            .T_chunk       = nt,
            .K             = K,
            .N             = N,
        };
        const uint32_t nth = hex_smin(Q4_N_WORKERS, N);
        q4_spmd_dispatch(ctx->spmd, dst_is_f32 ? q4_dense_mm_f32_worker : q4_dense_mm_f16_worker, &st, nth);

        dma_sync_write(dq, dst_ddr + (uint64_t) t0 * y_row, vtcm_out, (size_t) nt * y_row);
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Path 2: HVX tiled GEMV (decode / small batch T <= 4)
// ---------------------------------------------------------------------------

static inline q4_vec_dot_32x1_fn_t q4_get_vec_dot_fn(uint32_t w_type) {
    const q4_hmx_type_entry * e = q4_hmx_get_type_entry((int) w_type);
    return e ? e->vec_dot_fn : NULL;
}

static inline q4_vec_dot_32x1_fn_t q4_get_vec_dot_packed_fn(uint32_t w_type) {
    const q4_hmx_type_entry * e = q4_hmx_get_type_entry((int) w_type);
    return e ? e->vec_dot_packed_fn : NULL;
}

typedef struct {
    const uint8_t *          vtcm_act_base;
    uint8_t *                vtcm_w_base;
    uint8_t *                vtcm_out_base;
    uint64_t                 w_addr;
    uint64_t                 dst_ddr;
    q4_vec_dot_32x1_fn_t     vec_dot;
    hvx_tiled_store_row_fn_t store_row;
    uint32_t                 T;
    uint32_t                 K;
    uint32_t                 N;
    uint32_t                 n_k_tiles;
    uint32_t                 n_col_tiles;
    uint32_t                 tile_size;
    uint32_t                 aligned_tile_size;
    uint32_t                 act_tok_stride;
    uint32_t                 wt_slot_bytes;
    uint32_t                 out_elem_bytes;
    uint32_t                 n_prefetch;
} q4_hvx_gemv_ctx;

#define Q4_GEMV_OUT_CHUNK_CT 64u
#define Q4_GEMV_MAX_PREFETCH 4u

static void q4_hvx_gemv_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_hvx_gemv_ctx * st = (const q4_hvx_gemv_ctx *) data;
    dma_queue *             dq = th->dma_q;

    const uint32_t ct_per_w = (st->n_col_tiles + nth - 1u) / nth;
    const uint32_t ct0      = ith * ct_per_w;
    if (ct0 >= st->n_col_tiles) {
        return;
    }
    const uint32_t ct1        = hex_smin(ct0 + ct_per_w, st->n_col_tiles);
    const uint32_t n_prefetch = st->n_prefetch;

    uint8_t * w_slot[Q4_GEMV_MAX_PREFETCH];
    for (uint32_t p = 0u; p < n_prefetch; ++p) {
        w_slot[p] = st->vtcm_w_base + ((size_t) ith * n_prefetch + p) * st->wt_slot_bytes;
    }
    const size_t chunk_tok_bytes = (size_t) Q4_GEMV_OUT_CHUNK_CT * 32u * st->out_elem_bytes;
    uint8_t *    out_buf         = st->vtcm_out_base + (size_t) ith * st->T * chunk_tok_bytes;

    const uint64_t row_tile_ddr_bytes = (uint64_t) st->n_k_tiles * st->tile_size;
    const uint64_t y_row_bytes        = (uint64_t) st->N * st->out_elem_bytes;

    for (uint32_t c_start = ct0; c_start < ct1; c_start += Q4_GEMV_OUT_CHUNK_CT) {
        const uint32_t c_end = hex_smin(c_start + Q4_GEMV_OUT_CHUNK_CT, ct1);
        const uint32_t count = c_end - c_start;

        for (uint32_t p = 0u; p < count && p < n_prefetch; ++p) {
            const uint32_t ct = c_start + p;
            dma_queue_push(dq,
                           dma_make_data(w_slot[p], st->w_addr + (uint64_t) ct * row_tile_ddr_bytes),
                           st->aligned_tile_size, st->tile_size, st->tile_size, st->n_k_tiles);
        }

        for (uint32_t s = 0u; s < count; ++s) {
            const uint32_t ct         = c_start + s;
            const uint32_t row_base   = ct << 5;
            const uint32_t valid_rows = hex_smin(32u, st->N - row_base);
            uint8_t *      wt         = (uint8_t *) dma_queue_pop(dq).dst;

            for (uint32_t t = 0u; t < st->T; ++t) {
                const uint8_t * act = st->vtcm_act_base + (size_t) t * st->act_tok_stride;
                uint8_t *       dst = out_buf + (size_t) t * chunk_tok_bytes + (size_t) (s << 5) * st->out_elem_bytes;
                st->vec_dot(st->K, dst, wt, act, valid_rows, NULL, st->store_row);
            }

            if (s + n_prefetch < count) {
                const uint32_t nct = c_start + s + n_prefetch;
                dma_queue_push(dq,
                               dma_make_data(wt, st->w_addr + (uint64_t) nct * row_tile_ddr_bytes),
                               st->aligned_tile_size, st->tile_size, st->tile_size, st->n_k_tiles);
            }
        }

        const uint32_t chunk_row0  = c_start << 5;
        const uint32_t chunk_nrows = hex_smin(count << 5, st->N - chunk_row0);
        const size_t   write_bytes = (size_t) chunk_nrows * st->out_elem_bytes;
        for (uint32_t t = 0u; t < st->T; ++t) {
            dma_sync_write(dq,
                           st->dst_ddr + (uint64_t) t * y_row_bytes + (uint64_t) chunk_row0 * st->out_elem_bytes,
                           out_buf + (size_t) t * chunk_tok_bytes,
                           write_bytes);
        }
    }
}

typedef struct {
    const __fp16 * vtcm_x;
    uint8_t *      vtcm_act;
    uint32_t       nt;
    uint32_t       K;
    uint32_t       act_tok_stride;
} q4_quant_act_ctx;

static void q4_quant_act_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_quant_act_ctx * st         = (const q4_quant_act_ctx *) data;
    const uint32_t           blks_per_t = st->K >> 7;
    const uint32_t           total_blks = st->nt * blks_per_t;

    for (uint32_t b = ith; b < total_blks; b += nth) {
        const uint32_t t       = b / blks_per_t;
        const uint32_t kb      = b % blks_per_t;
        const uint32_t k       = kb << 7;
        const __fp16 * x_ptr   = st->vtcm_x + (size_t) t * st->K + k;
        uint8_t *      dst_act = st->vtcm_act + (size_t) t * st->act_tok_stride;
        quantize_block_f16_f16_tiled(x_ptr, dst_act + (size_t) (k >> 5) * 2048u);
    }
}

static void q4_quant_act_q8_0_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_quant_act_ctx * st         = (const q4_quant_act_ctx *) data;
    const uint32_t           blks_per_t = st->K >> 7;
    const uint32_t           total_blks = st->nt * blks_per_t;

    for (uint32_t b = ith; b < total_blks; b += nth) {
        const uint32_t t       = b / blks_per_t;
        const uint32_t kb      = b % blks_per_t;
        const uint32_t k       = kb << 7;
        const __fp16 * x_ptr   = st->vtcm_x + (size_t) t * st->K + k;
        uint8_t *      dst_act = st->vtcm_act + (size_t) t * st->act_tok_stride;
        quantize_block_f16_q8_0_tiled(x_ptr, dst_act + (size_t) (k >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0);
    }
}

static __attribute__((noinline)) void q4_quant_act_rows_serial(
        const uint8_t * vtcm_x,
        uint8_t *       vtcm_act,
        uint32_t        nt,
        uint32_t        K,
        uint32_t        x_row_bytes,
        uint32_t        act_tok_stride,
        bool            act_is_f16) {
    for (uint32_t t = 0u; t < nt; ++t) {
        const __fp16 * x_ptr   = (const __fp16 *) (vtcm_x + (size_t) t * x_row_bytes);
        uint8_t *      dst_act = vtcm_act + (size_t) t * act_tok_stride;
        if (act_is_f16) {
            for (uint32_t k = 0u; k < K; k += 128u) {
                quantize_block_f16_f16_tiled(x_ptr + k, dst_act + (size_t) (k >> 5) * 2048u);
            }
        } else {
            for (uint32_t k = 0u; k < K; k += 128u) {
                quantize_block_f16_q8_0_tiled(x_ptr + k, dst_act + (size_t) (k >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0);
            }
        }
    }
}

static int q4_linear_hvx_tiled(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             N,
        bool                 dst_is_f32) {
    q4_vec_dot_32x1_fn_t vec_dot = q4_get_vec_dot_fn(w_type);
    if (!vec_dot || (K & 31u) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const bool     act_is_f16        = (w_type == HTP_TYPE_F16);
    const uint32_t n_k_tiles         = K >> 5;
    const uint32_t n_col_tiles       = (N + 31u) >> 5;
    const uint32_t tile_size         = q4_type_get_tile_size((int) w_type);
    uint32_t       aligned_tile_size = q4_type_get_tile_padded_size((int) w_type);
    if ((n_k_tiles & 1u) == 0u) {
        q4_vec_dot_32x1_fn_t packed_dot = q4_get_vec_dot_packed_fn(w_type);
        if (packed_dot != NULL) {
            vec_dot           = packed_dot;
            aligned_tile_size = tile_size;
        }
    }
    const uint32_t act_tile_bytes    = act_is_f16 ? 2048u : HTP_MM_ACT_TILE_SIZE_Q8_0;
    const uint32_t act_tok_stride    = (uint32_t) hex_align_up((size_t) n_k_tiles * act_tile_bytes, 128u);
    const uint32_t wt_slot_bytes     = (uint32_t) hex_align_up((size_t) n_k_tiles * aligned_tile_size, 128u);
    const uint32_t x_row_bytes       = K * (uint32_t) sizeof(__fp16);
    const uint32_t y_elem_bytes      = dst_is_f32 ? (uint32_t) sizeof(float) : (uint32_t) sizeof(__fp16);
    const uint64_t y_row_bytes       = (uint64_t) N * y_elem_bytes;

    dma_queue * dq = ctx->dma[0];

    for (uint32_t t0 = 0u; t0 < T; t0 += 4u) {
        const uint32_t nt              = hex_smin(4u, T - t0);
        const size_t   chunk_tok_bytes = (size_t) Q4_GEMV_OUT_CHUNK_CT * 32u * y_elem_bytes;

        uint8_t * vtcm_act = ctx->vtcm_base;
        uint8_t * vtcm_x   = vtcm_act + (size_t) nt * act_tok_stride;
        uint8_t * vtcm_out = (uint8_t *) hex_align_up((uintptr_t) (vtcm_x + (size_t) nt * x_row_bytes), 128u);
        uint8_t * vtcm_w   = (uint8_t *) hex_align_up((uintptr_t) (vtcm_out + (size_t) Q4_N_WORKERS * nt * chunk_tok_bytes), 128u);

        const size_t w_used  = (size_t) (vtcm_w - ctx->vtcm_base);
        const size_t w_avail = (ctx->vtcm_size > w_used) ? (ctx->vtcm_size - w_used) : 0u;

        // Maximize worker count first (at least 2 prefetch slots when possible), then scale prefetch up to 4
        uint32_t nth = hex_smin(Q4_N_WORKERS, n_col_tiles);
        uint32_t n_prefetch = 1u;
        if (wt_slot_bytes > 0u) {
            const uint32_t total_slots = (uint32_t) (w_avail / (size_t) wt_slot_bytes);
            if (total_slots == 0u) {
                return HTP_STATUS_VTCM_TOO_SMALL;
            }
            if (total_slots < nth * 2u) {
                nth = hex_smin(nth, hex_smax(1u, total_slots >> 1));
            }
            n_prefetch = hex_smin(Q4_GEMV_MAX_PREFETCH, total_slots / nth);
            if (n_prefetch == 0u) {
                n_prefetch = 1u;
            }
        }

        // Load X[t0..t0+nt-1] in a single contiguous DMA read
        dma_sync_read(dq, vtcm_x, x_ddr_f16 + (uint64_t) t0 * x_row_bytes, (size_t) nt * x_row_bytes);

        const uint32_t total_q_blks = nt * (K >> 7);
        if ((K & 127u) == 0u && total_q_blks >= 32u) {
            q4_quant_act_ctx qst = {
                .vtcm_x         = (const __fp16 *) vtcm_x,
                .vtcm_act       = vtcm_act,
                .nt             = nt,
                .K              = K,
                .act_tok_stride = act_tok_stride,
            };
            q4_spmd_dispatch(ctx->spmd, act_is_f16 ? q4_quant_act_f16_worker : q4_quant_act_q8_0_worker,
                             &qst, hex_smin(Q4_N_WORKERS, total_q_blks));
        } else {
            q4_quant_act_rows_serial(vtcm_x, vtcm_act, nt, K, x_row_bytes, act_tok_stride, act_is_f16);
        }

        q4_hvx_gemv_ctx st = {
            .vtcm_act_base     = vtcm_act,
            .vtcm_w_base       = vtcm_w,
            .vtcm_out_base     = vtcm_out,
            .w_addr            = w_addr,
            .dst_ddr           = dst_ddr + (uint64_t) t0 * y_row_bytes,
            .vec_dot           = vec_dot,
            .store_row         = dst_is_f32 ? hvx_tiled_store_row_f32_none : hvx_tiled_store_row_f16_none,
            .T                 = nt,
            .K                 = K,
            .N                 = N,
            .n_k_tiles         = n_k_tiles,
            .n_col_tiles       = n_col_tiles,
            .tile_size         = tile_size,
            .aligned_tile_size = aligned_tile_size,
            .act_tok_stride    = act_tok_stride,
            .wt_slot_bytes     = wt_slot_bytes,
            .out_elem_bytes    = y_elem_bytes,
            .n_prefetch        = n_prefetch,
        };

        q4_spmd_dispatch(ctx->spmd, q4_hvx_gemv_worker, &st, nth);
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Path 2b: VTCM-resident fused MoE expert (Gate + Up + SwiGLU + Down, M <= 4)
// ---------------------------------------------------------------------------

void q4_quant_act_q8_0_tiled(const __fp16 * src_f16, uint8_t * dst_q8_tiled, uint32_t K) {
    for (uint32_t k = 0u; k < K; k += 128u) {
        quantize_block_f16_q8_0_tiled(src_f16 + k, dst_q8_tiled + (size_t) (k >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0);
    }
}

bool q4_moe_type_supported_hvx_q8(uint32_t w_type) {
    return w_type != HTP_TYPE_F16 && q4_get_vec_dot_fn(w_type) != NULL;
}

typedef struct {
    const uint8_t *      vtcm_x_q8;
    __fp16 *             vtcm_h_f16;
    uint8_t *            vtcm_w_base;
    uint64_t             gate_addr;
    uint64_t             up_addr;
    q4_vec_dot_32x1_fn_t gate_dot;
    q4_vec_dot_32x1_fn_t up_dot;
    const uint32_t *     act_indices;
    uint32_t             M;
    uint32_t             x_tok_stride;
    uint32_t             gate_ts;
    uint32_t             gate_ats;
    uint32_t             up_ts;
    uint32_t             up_ats;
    uint32_t             wt_slot_bytes;
    uint32_t             n_prefetch;
} q4_moe_gu_ctx;

static void q4_moe_gu_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q4_moe_gu_ctx * st = (const q4_moe_gu_ctx *) data;
    dma_queue *           dq = th->dma_q;

    // 16 col-tiles of Gate + 16 col-tiles of Up across 8 workers => 2 Gate + 2 Up col-tiles per worker
    const uint32_t n_kt   = Q4_N_EMBD >> 5; // 64
    const uint32_t ct0    = ith * 2u;
    const uint32_t ct1    = ct0 + 1u;
    const uint64_t g_rowb = (uint64_t) n_kt * st->gate_ts;
    const uint64_t u_rowb = (uint64_t) n_kt * st->up_ts;

    const uint64_t job_addr[4] = {
        st->gate_addr + (uint64_t) ct0 * g_rowb,
        st->up_addr   + (uint64_t) ct0 * u_rowb,
        st->gate_addr + (uint64_t) ct1 * g_rowb,
        st->up_addr   + (uint64_t) ct1 * u_rowb,
    };
    const uint32_t job_ts[4]  = { st->gate_ts,  st->up_ts,  st->gate_ts,  st->up_ts  };
    const uint32_t job_ats[4] = { st->gate_ats, st->up_ats, st->gate_ats, st->up_ats };

    const uint32_t n_pref = st->n_prefetch;
    uint8_t *      w_base = st->vtcm_w_base + (size_t) ith * n_pref * st->wt_slot_bytes;

    for (uint32_t p = 0u; p < n_pref; ++p) {
        dma_queue_push(dq, dma_make_data(w_base + (size_t) p * st->wt_slot_bytes, job_addr[p]),
                       job_ats[p], job_ts[p], job_ts[p], n_kt);
    }

    __fp16 __attribute__((aligned(128))) g_loc[4][64];
    __fp16 __attribute__((aligned(128))) u_loc[4][64];

    for (uint32_t j = 0u; j < 4u; ++j) {
        uint8_t *            wt     = (uint8_t *) dma_queue_pop(dq).dst;
        const bool           is_up  = (j & 1u) != 0u;
        const uint32_t       half   = (j >> 1) * 32u;
        q4_vec_dot_32x1_fn_t vdot   = is_up ? st->up_dot : st->gate_dot;

        for (uint32_t m = 0u; m < st->M; ++m) {
            const uint8_t * act = st->vtcm_x_q8 + (size_t) st->act_indices[m] * st->x_tok_stride;
            __fp16 *        dst = is_up ? &u_loc[m][half] : &g_loc[m][half];
            vdot(Q4_N_EMBD, dst, wt, act, 32u, NULL, hvx_tiled_store_row_f16_none);
        }

        if (j + n_pref < 4u) {
            const uint32_t nj = j + n_pref;
            dma_queue_push(dq, dma_make_data(wt, job_addr[nj]),
                           job_ats[nj], job_ts[nj], job_ts[nj], n_kt);
        }
    }

    // Fused SwiGLU for this worker's 64 channels into vtcm_h_f16[m, ith*64 .. ith*64+63]
#if __HVX_ARCH__ >= 81
    const HVX_Vector v_max_hf = Q6_Vh_vsplat_R(0x7BFF);
    const HVX_Vector v_min_hf = Q6_Vh_vsplat_R(0xFBFF);
    #pragma clang loop unroll(disable)
    for (uint32_t m = 0u; m < st->M; ++m) {
        const HVX_Vector g_cl   = Q6_Vhf_vmin_VhfVhf(v_max_hf, Q6_Vhf_vmax_VhfVhf(v_min_hf, *(const HVX_Vector *) g_loc[m]));
        const HVX_Vector silu_q = hvx_vec_fast_silu_qf16(g_cl);
        const HVX_Vector y      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(silu_q, *(const HVX_Vector *) u_loc[m]));
        ((HVX_Vector *) (st->vtcm_h_f16 + (size_t) m * Q4_N_FF_EXP))[ith] =
            Q6_Vhf_vmin_VhfVhf(v_max_hf, Q6_Vhf_vmax_VhfVhf(v_min_hf, y));
    }
#else
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t m = 0u; m < st->M; ++m) {
        const HVX_VectorPair gp    = hvx_vec_f16_to_f32_shuff(*(const HVX_Vector *) g_loc[m]);
        const HVX_Vector     g0    = Q6_V_lo_W(gp);
        const HVX_Vector     g1    = Q6_V_hi_W(gp);
        const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(g0, g1, v_one, v_max_exp, v_min_exp);
        const HVX_VectorPair up    = hvx_vec_f16_to_f32_shuff(*(const HVX_Vector *) u_loc[m]);
        const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, Q6_V_lo_W(sig01)), Q6_V_lo_W(up)));
        const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, Q6_V_hi_W(sig01)), Q6_V_hi_W(up)));
        ((HVX_Vector *) (st->vtcm_h_f16 + (size_t) m * Q4_N_FF_EXP))[ith] = hvx_vec_f32_to_f16_shuff(y0, y1);
    }
#endif
}

typedef struct {
    const uint8_t *      vtcm_h_q8;
    float *              vtcm_acc_f32;
    __fp16 *             vtcm_down_f16;
    uint8_t *            vtcm_w_base;
    uint64_t             down_addr;
    q4_vec_dot_32x1_fn_t down_dot;
    const uint32_t *     acc_indices;
    const float *        tok_weights;
    uint32_t             M;
    uint32_t             h_tok_stride;
    uint32_t             down_ts;
    uint32_t             down_ats;
    uint32_t             wt_slot_bytes;
    uint32_t             n_prefetch;
    bool                 overwrite_acc;
} q4_moe_dn_ctx;

static inline void q4_moe_dn_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 has_acc,
        bool                 overwrite_acc) {
    (void) nth;
    const q4_moe_dn_ctx * st = (const q4_moe_dn_ctx *) data;
    dma_queue *           dq = th->dma_q;

    // 64 col-tiles of Down (512 -> 2048) across 8 workers => 8 col-tiles per worker
    const uint32_t n_kt   = Q4_N_FF_EXP >> 5; // 16
    const uint32_t ct0    = ith * 8u;
    const uint32_t count  = 8u;
    const uint64_t d_rowb = (uint64_t) n_kt * st->down_ts;
    const uint32_t n_pref = st->n_prefetch;
    uint8_t *      w_base = st->vtcm_w_base + (size_t) ith * n_pref * st->wt_slot_bytes;

    for (uint32_t p = 0u; p < n_pref; ++p) {
        const uint32_t ct = ct0 + p;
        dma_queue_push(dq, dma_make_data(w_base + (size_t) p * st->wt_slot_bytes, st->down_addr + (uint64_t) ct * d_rowb),
                       st->down_ats, st->down_ts, st->down_ts, n_kt);
    }

    union {
        __fp16 f16[64];
        float  f32[32];
    } __attribute__((aligned(128))) d_loc;

    for (uint32_t s = 0u; s < count; ++s) {
        const uint32_t ct = ct0 + s;
        uint8_t *      wt = (uint8_t *) dma_queue_pop(dq).dst;

        for (uint32_t m = 0u; m < st->M; ++m) {
            const uint8_t * act = st->vtcm_h_q8 + (size_t) m * st->h_tok_stride;
            if (has_acc) {
                st->down_dot(Q4_N_FF_EXP, d_loc.f32, wt, act, 32u, NULL, hvx_tiled_store_row_f32_none);
                const HVX_Vector v_f32 = *(const HVX_Vector *) d_loc.f32;
                const HVX_Vector v_w   = hvx_vec_splat_f32(st->tok_weights[m]);
                const HVX_Vector v_mul = hvx_vec_mul_f32_f32(v_f32, v_w);
                HVX_Vector *     acc_p = (HVX_Vector *) (st->vtcm_acc_f32 + (size_t) st->acc_indices[m] * Q4_N_EMBD + (size_t) (ct << 5));
                if (overwrite_acc) {
                    *acc_p = v_mul;
                } else {
                    *acc_p = hvx_vec_add_f32_f32(*acc_p, v_mul);
                }
            } else {
                st->down_dot(Q4_N_FF_EXP, d_loc.f16, wt, act, 32u, NULL, hvx_tiled_store_row_f16_none);
                hvx_vec_store_u(st->vtcm_down_f16 + (size_t) m * Q4_N_EMBD + (size_t) (ct << 5),
                                32u * sizeof(__fp16), *(const HVX_Vector *) d_loc.f16);
            }
        }

        if (s + n_pref < count) {
            const uint32_t nct = ct0 + s + n_pref;
            dma_queue_push(dq, dma_make_data(wt, st->down_addr + (uint64_t) nct * d_rowb),
                           st->down_ats, st->down_ts, st->down_ts, n_kt);
        }
    }
}

static void q4_moe_dn_acc_add_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_moe_dn_worker_impl(th, nth, ith, data, true, false);
}

static void q4_moe_dn_acc_ow_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_moe_dn_worker_impl(th, nth, ith, data, true, true);
}

static void q4_moe_dn_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_moe_dn_worker_impl(th, nth, ith, data, false, false);
}

void q4_resolve_exp_plan(const q4_exp_layout * el, q4_exp_plan * out) {
    memset(out, 0, sizeof(*out));
    if (!el) {
        return;
    }
    // Q4_N_EMBD >> 5 = 64 and Q4_N_FF_EXP >> 5 = 16 are both even, so packed 1D GEMV DMA applies
    q4_vec_dot_32x1_fn_t gd  = q4_get_vec_dot_packed_fn(el->gate_type);
    q4_vec_dot_32x1_fn_t ud  = q4_get_vec_dot_packed_fn(el->up_type);
    q4_vec_dot_32x1_fn_t dd  = q4_get_vec_dot_packed_fn(el->down_type);
    const bool           gp  = (gd != NULL);
    const bool           up  = (ud != NULL);
    const bool           dp  = (dd != NULL);
    if (!gp) gd = q4_get_vec_dot_fn(el->gate_type);
    if (!up) ud = q4_get_vec_dot_fn(el->up_type);
    if (!dp) dd = q4_get_vec_dot_fn(el->down_type);
    out->gate_dot = (const void *) gd;
    out->up_dot   = (const void *) ud;
    out->down_dot = (const void *) dd;
    out->gate_ts  = q4_type_get_tile_size((int) el->gate_type);
    out->gate_ats = gp ? out->gate_ts : q4_type_get_tile_padded_size((int) el->gate_type);
    out->up_ts    = q4_type_get_tile_size((int) el->up_type);
    out->up_ats   = up ? out->up_ts : q4_type_get_tile_padded_size((int) el->up_type);
    out->down_ts  = q4_type_get_tile_size((int) el->down_type);
    out->down_ats = dp ? out->down_ts : q4_type_get_tile_padded_size((int) el->down_type);
    out->hvx_q8_supported = (gd != NULL && ud != NULL && dd != NULL &&
                             q4_moe_type_supported_hvx_q8(el->gate_type) &&
                             q4_moe_type_supported_hvx_q8(el->up_type) &&
                             q4_moe_type_supported_hvx_q8(el->down_type));
}

int q4_moe_expert_vtcm_hvx(
        struct htp_context * ctx,
        uint64_t             gate_addr,
        uint64_t             up_addr,
        uint64_t             down_addr,
        const q4_exp_plan *  ep,
        const uint8_t *      vtcm_x_q8,
        uint32_t             x_tok_stride,
        const uint32_t *     act_indices,
        const uint32_t *     acc_indices,
        const float *        tok_weights,
        uint32_t             M,
        float *              vtcm_acc_f32,
        bool                 overwrite_acc,
        __fp16 *             vtcm_down_f16,
        uint8_t *            vtcm_scratch,
        size_t               vtcm_scratch_size) {
    if (M == 0u || M > 4u) {
        FARF(ERROR, "qwen4-hexagon: moe_expert_vtcm bad M=%u", M);
        return HTP_STATUS_NO_SUPPORT;
    }
    if (!ep || !ep->hvx_q8_supported) {
        return HTP_STATUS_NO_SUPPORT;
    }

    q4_vec_dot_32x1_fn_t gate_dot = (q4_vec_dot_32x1_fn_t) ep->gate_dot;
    q4_vec_dot_32x1_fn_t up_dot   = (q4_vec_dot_32x1_fn_t) ep->up_dot;
    q4_vec_dot_32x1_fn_t down_dot = (q4_vec_dot_32x1_fn_t) ep->down_dot;

    const uint32_t gate_ts  = ep->gate_ts;
    const uint32_t gate_ats = ep->gate_ats;
    const uint32_t up_ts    = ep->up_ts;
    const uint32_t up_ats   = ep->up_ats;
    const uint32_t down_ts  = ep->down_ts;
    const uint32_t down_ats = ep->down_ats;

    const uint32_t h_tok_stride = (uint32_t) hex_align_up((size_t) (Q4_N_FF_EXP >> 5) * HTP_MM_ACT_TILE_SIZE_Q8_0, 128u);
    const size_t   h_f16_bytes  = hex_align_up((size_t) M * Q4_N_FF_EXP * sizeof(__fp16), 128u);
    const size_t   h_q8_bytes   = (size_t) M * h_tok_stride;

    __fp16 *  vtcm_h_f16 = (__fp16 *) vtcm_scratch;
    uint8_t * vtcm_h_q8  = vtcm_scratch + h_f16_bytes;
    uint8_t * vtcm_w     = vtcm_h_q8 + h_q8_bytes;

    const size_t w_used  = (size_t) (vtcm_w - vtcm_scratch);
    const size_t w_avail = (vtcm_scratch_size > w_used) ? (vtcm_scratch_size - w_used) : 0u;

    const uint32_t gu_slot_bytes = (uint32_t) hex_align_up((size_t) (Q4_N_EMBD >> 5) * hex_smax(gate_ats, up_ats), 128u);
    const uint32_t dn_slot_bytes = (uint32_t) hex_align_up((size_t) (Q4_N_FF_EXP >> 5) * down_ats, 128u);

    uint32_t gu_pref = (uint32_t) (w_avail / ((size_t) Q4_N_WORKERS * gu_slot_bytes));
    uint32_t dn_pref = (uint32_t) (w_avail / ((size_t) Q4_N_WORKERS * dn_slot_bytes));
    if (gu_pref == 0u || dn_pref == 0u) {
        FARF(ERROR, "qwen4-hexagon: moe_expert_vtcm vtcm too small w_avail=%zu gu=%u dn=%u", w_avail, gu_slot_bytes, dn_slot_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if (gu_pref > 4u) gu_pref = 4u;
    if (dn_pref > 4u) dn_pref = 4u;

    // 1. Fused Gate + Up + SwiGLU -> vtcm_h_f16[M, 512]
    q4_moe_gu_ctx gu = {
        .vtcm_x_q8     = vtcm_x_q8,
        .vtcm_h_f16    = vtcm_h_f16,
        .vtcm_w_base   = vtcm_w,
        .gate_addr     = gate_addr,
        .up_addr       = up_addr,
        .gate_dot      = gate_dot,
        .up_dot        = up_dot,
        .act_indices   = act_indices,
        .M             = M,
        .x_tok_stride  = x_tok_stride,
        .gate_ts       = gate_ts,
        .gate_ats      = gate_ats,
        .up_ts         = up_ts,
        .up_ats        = up_ats,
        .wt_slot_bytes = gu_slot_bytes,
        .n_prefetch    = gu_pref,
    };
    q4_spmd_dispatch(ctx->spmd, q4_moe_gu_worker, &gu, Q4_N_WORKERS);

    // 2. Quantize vtcm_h_f16[M, 512] -> vtcm_h_q8[M]
    for (uint32_t m = 0u; m < M; ++m) {
        q4_quant_act_q8_0_tiled(vtcm_h_f16 + (size_t) m * Q4_N_FF_EXP,
                                vtcm_h_q8 + (size_t) m * h_tok_stride,
                                Q4_N_FF_EXP);
    }

    // 3. Fused Down + Weighted Accumulate into vtcm_acc_f32 (or write vtcm_down_f16)
    q4_moe_dn_ctx dn = {
        .vtcm_h_q8     = vtcm_h_q8,
        .vtcm_acc_f32  = vtcm_acc_f32,
        .vtcm_down_f16 = vtcm_down_f16,
        .vtcm_w_base   = vtcm_w,
        .down_addr     = down_addr,
        .down_dot      = down_dot,
        .acc_indices   = acc_indices,
        .tok_weights   = tok_weights,
        .M             = M,
        .h_tok_stride  = h_tok_stride,
        .down_ts       = down_ts,
        .down_ats      = down_ats,
        .wt_slot_bytes = dn_slot_bytes,
        .n_prefetch    = dn_pref,
        .overwrite_acc = overwrite_acc,
    };
    q4_spmd_fn_t dn_fn = (vtcm_acc_f32 != NULL)
        ? (overwrite_acc ? q4_moe_dn_acc_ow_worker : q4_moe_dn_acc_add_worker)
        : q4_moe_dn_f16_worker;
    q4_spmd_dispatch(ctx->spmd, dn_fn, &dn, Q4_N_WORKERS);

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Path 3a: HMX FP16 tiled GEMM (F16 weights or Q4_FLAG_FP16_HMX)
// ---------------------------------------------------------------------------

typedef struct {
    __fp16 *       dst_tiles;
    const __fp16 * src_rows;
    uint32_t       m_valid;
    uint32_t       rt_base;
    uint32_t       cur_rt;
    uint32_t       K;
} q4_hmx_pack_fp16_ctx;

static void q4_hmx_pack_act_fp16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_hmx_pack_fp16_ctx * st      = (const q4_hmx_pack_fp16_ctx *) data;
    const uint32_t               n_kt    = st->K >> 5;
    const uint32_t               n_pairs = st->cur_rt * 16u;
    const HVX_Vector             vz      = Q6_V_vzero();

    for (uint32_t p = ith; p < n_pairs; p += nth) {
        const uint32_t     rt     = p >> 4;
        const uint32_t     r1_idx = p & 15u;
        const uint32_t     r0     = p << 1;
        const uint32_t     r1     = r0 + 1u;
        __fp16 *           rt_dst = st->dst_tiles + (size_t) (st->rt_base + rt) * n_kt * HTP_MM_HMX_TILE_N_ELMS;
        const HVX_Vector * vr0    = (r0 < st->m_valid) ? (const HVX_Vector *) (st->src_rows + (size_t) r0 * st->K) : NULL;
        const HVX_Vector * vr1    = (r1 < st->m_valid) ? (const HVX_Vector *) (st->src_rows + (size_t) r1 * st->K) : NULL;

        for (uint32_t kt = 0u; kt < n_kt; kt += 2u) {
            const HVX_Vector     v0 = vr0 ? vr0[kt >> 1] : vz;
            const HVX_Vector     v1 = vr1 ? vr1[kt >> 1] : vz;
            const HVX_VectorPair sh = Q6_W_vshuff_VVR(v1, v0, -2);
            ((HVX_Vector *) (rt_dst + (size_t) (kt + 0u) * HTP_MM_HMX_TILE_N_ELMS))[r1_idx] = Q6_V_lo_W(sh);
            ((HVX_Vector *) (rt_dst + (size_t) (kt + 1u) * HTP_MM_HMX_TILE_N_ELMS))[r1_idx] = Q6_V_hi_W(sh);
        }
    }
}

typedef struct {
    uint8_t *      dst_rows;
    const __fp16 * src_tiles;
    uint32_t       m_valid;
    uint32_t       n_ct;
    uint32_t       valid_cols;
} q4_hmx_unpack_fp16_ctx;

static inline void q4_hmx_unpack_out_fp16_worker_impl(
        unsigned int nth,
        unsigned int ith,
        void *       data,
        bool         dst_is_f32) {
    const q4_hmx_unpack_fp16_ctx * st      = (const q4_hmx_unpack_fp16_ctx *) data;
    const uint32_t                 n_pairs = (st->m_valid + 1u) >> 1;
    const uint32_t                 n_ct    = st->n_ct;
    const uint32_t                 m_valid = st->m_valid;
    const uint32_t                 vcols   = st->valid_cols;

    for (uint32_t p = ith; p < n_pairs; p += nth) {
        const uint32_t rt      = p >> 4;
        const uint32_t r1_idx  = p & 15u;
        const uint32_t r0      = p << 1;
        const uint32_t r1      = r0 + 1u;
        const __fp16 * rt_base = st->src_tiles + (size_t) rt * n_ct * HTP_MM_HMX_TILE_N_ELMS;

        for (uint32_t ct = 0u; ct < n_ct; ct += 2u) {
            const HVX_Vector * t0 = (const HVX_Vector *) (rt_base + (size_t) (ct + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            const HVX_Vector * t1 = (ct + 1u < n_ct)
                ? (const HVX_Vector *) (rt_base + (size_t) (ct + 1u) * HTP_MM_HMX_TILE_N_ELMS)
                : t0;
            const HVX_VectorPair d  = Q6_W_vdeal_VVR(t1[r1_idx], t0[r1_idx], -2);
            const HVX_Vector     v0 = Q6_V_lo_W(d);
            const HVX_Vector     v1 = Q6_V_hi_W(d);
            const uint32_t       c0 = ct << 5;
            const uint32_t       nc = hex_smin(64u, vcols - c0);

            if (dst_is_f32) {
                const HVX_VectorPair f0  = hvx_vec_f16_to_f32(v0);
                float *              o0  = (float *) st->dst_rows + (size_t) r0 * vcols + c0;
                const uint32_t       nc0 = hex_smin(32u, nc);
                hvx_vec_store_u(o0, nc0 * sizeof(float), Q6_V_lo_W(f0));
                if (nc > 32u) {
                    hvx_vec_store_u(o0 + 32u, (nc - 32u) * sizeof(float), Q6_V_hi_W(f0));
                }
                if (r1 < m_valid) {
                    const HVX_VectorPair f1 = hvx_vec_f16_to_f32(v1);
                    float *              o1 = (float *) st->dst_rows + (size_t) r1 * vcols + c0;
                    hvx_vec_store_u(o1, nc0 * sizeof(float), Q6_V_lo_W(f1));
                    if (nc > 32u) {
                        hvx_vec_store_u(o1 + 32u, (nc - 32u) * sizeof(float), Q6_V_hi_W(f1));
                    }
                }
            } else {
                __fp16 * o0 = (__fp16 *) st->dst_rows + (size_t) r0 * vcols + c0;
                hvx_vec_store_u(o0, nc * sizeof(__fp16), v0);
                if (r1 < m_valid) {
                    __fp16 * o1 = (__fp16 *) st->dst_rows + (size_t) r1 * vcols + c0;
                    hvx_vec_store_u(o1, nc * sizeof(__fp16), v1);
                }
            }
        }
    }
}

static void q4_hmx_unpack_out_fp16_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_hmx_unpack_out_fp16_worker_impl(nth, ith, data, false);
}

static void q4_hmx_unpack_out_fp16_f32_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_hmx_unpack_out_fp16_worker_impl(nth, ith, data, true);
}

static void q4_hmx_unpack_out_fp16(
        struct htp_context *    ctx,
        uint8_t * restrict      dst_rows,
        const __fp16 * restrict src_tiles,
        uint32_t                m_valid,
        uint32_t                n_ct,
        uint32_t                valid_cols,
        bool                    dst_is_f32) {
    const uint32_t n_pairs = (m_valid + 1u) >> 1;
    if (n_pairs == 0u) {
        return;
    }
    q4_hmx_unpack_fp16_ctx st = {
        .dst_rows   = dst_rows,
        .src_tiles  = src_tiles,
        .m_valid    = m_valid,
        .n_ct       = n_ct,
        .valid_cols = valid_cols,
    };
    q4_spmd_dispatch(ctx->spmd,
                     dst_is_f32 ? q4_hmx_unpack_out_fp16_f32_worker : q4_hmx_unpack_out_fp16_f16_worker,
                     &st, hex_smin(Q4_N_WORKERS, n_pairs));
}

static int q4_linear_hmx_fp16(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             N,
        bool                 dst_is_f32) {
    const uint32_t n_kt          = K >> 5;
    const uint32_t n_ct_total    = (N + 31u) >> 5;
    const bool     needs_dequant = q4_hmx_weight_needs_dequant((int) w_type, true);
    const uint32_t tile_size     = q4_type_get_tile_size((int) w_type);
    const uint32_t aligned_ts    = q4_type_get_tile_padded_size((int) w_type);
    const struct fastdiv_values div_kt = init_fastdiv_values(n_kt);

    const uint32_t y_elem   = dst_is_f32 ? (uint32_t) sizeof(float) : (uint32_t) sizeof(__fp16);
    const size_t   base_off = hex_align_up(256u, HTP_MM_HMX_TILE_SIZE);

    // Pick largest m_chunk (up to 1024) to minimize weight re-reads, then largest ct_step (up to 32)
    uint32_t m_chunk     = 0u;
    uint32_t n_rt        = 0u;
    uint32_t ct_step     = 0u;
    size_t   act_bytes   = 0u;
    size_t   wt_raw_sz   = 0u;
    size_t   wt_fp16_sz  = 0u;
    size_t   out_tile_sz = 0u;
    size_t   out_flat_sz = 0u;

    const uint32_t max_rt = hex_smin(32u, (T + 31u) >> 5);
    const uint32_t max_ct = hex_smin(32u, n_ct_total);
    uint32_t rt_cand = (max_rt > 1u && (max_rt & 1u) != 0u) ? (max_rt + 1u) : max_rt;
    if (rt_cand > 32u) {
        rt_cand = 32u;
    }

    for (; rt_cand >= 1u; rt_cand = (rt_cand > 2u) ? (rt_cand - 2u) : ((rt_cand == 2u) ? 1u : 0u)) {
        const uint32_t mc        = rt_cand << 5;
        const size_t   ab        = (size_t) rt_cand * n_kt * HTP_MM_HMX_TILE_SIZE;
        const size_t   x_raw_b   = (size_t) hex_smin(64u, mc) * K * sizeof(__fp16);
        const size_t   alias_end = base_off + ab + x_raw_b;
        if (alias_end > ctx->vtcm_size) {
            continue;
        }

        uint32_t ct_cand = max_ct;
        if (ct_cand > 1u && (ct_cand & 1u) != 0u) {
            ct_cand &= ~1u;
        }
        bool found = false;
        for (;;) {
            const size_t wrs = hex_align_up((size_t) ct_cand * n_kt * aligned_ts, HTP_MM_HMX_TILE_SIZE);
            const size_t wfs = (size_t) ct_cand * n_kt * HTP_MM_HMX_TILE_SIZE;
            const size_t ots = (size_t) rt_cand * ct_cand * HTP_MM_HMX_TILE_SIZE;
            const size_t ofs = hex_align_up((size_t) mc * (ct_cand << 5) * y_elem, 128u);

            size_t off = base_off + ab + 2u * wfs + 2u * ots + 2u * ofs;
            if (needs_dequant) {
                off += 2u * wrs;
            }
            if (off <= ctx->vtcm_size) {
                m_chunk     = mc;
                n_rt        = rt_cand;
                ct_step     = ct_cand;
                act_bytes   = ab;
                wt_raw_sz   = wrs;
                wt_fp16_sz  = wfs;
                out_tile_sz = ots;
                out_flat_sz = ofs;
                found       = true;
                break;
            }
            if (ct_cand > 2u) {
                ct_cand -= 2u;
            } else if (ct_cand == 2u) {
                ct_cand = 1u;
            } else {
                break;
            }
        }
        if (found) {
            break;
        }
    }

    if (m_chunk == 0u) {
        return q4_linear_hvx_tiled(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    size_t cur = 0u;
    __fp16 *  vtcm_scales   = (__fp16 *) (ctx->vtcm_base + cur); cur = base_off;
    __fp16 *  vtcm_act      = (__fp16 *) (ctx->vtcm_base + cur); cur += act_bytes;
    // Alias 64-row raw activation staging over weight/output region (disjoint lifetimes)
    __fp16 *  vtcm_x_raw    = (__fp16 *) (ctx->vtcm_base + cur);
    __fp16 *  vtcm_wt_fp[2] = {
        (__fp16 *) (ctx->vtcm_base + cur),
        (__fp16 *) (ctx->vtcm_base + cur + wt_fp16_sz),
    };
    cur += 2u * wt_fp16_sz;
    uint8_t * vtcm_wt_raw[2];
    if (needs_dequant) {
        vtcm_wt_raw[0] = ctx->vtcm_base + cur;
        vtcm_wt_raw[1] = ctx->vtcm_base + cur + wt_raw_sz;
        cur += 2u * wt_raw_sz;
    } else {
        vtcm_wt_raw[0] = (uint8_t *) vtcm_wt_fp[0];
        vtcm_wt_raw[1] = (uint8_t *) vtcm_wt_fp[1];
    }
    __fp16 *  vtcm_out_t[2] = {
        (__fp16 *) (ctx->vtcm_base + cur),
        (__fp16 *) (ctx->vtcm_base + cur + out_tile_sz),
    };
    cur += 2u * out_tile_sz;
    uint8_t * vtcm_out_f[2] = {
        ctx->vtcm_base + cur,
        ctx->vtcm_base + cur + out_flat_sz,
    };

    q4_hmx_init_unit_scales(vtcm_scales);
    dma_queue * dq = ctx->dma[0];

    const uint64_t y_row   = (uint64_t) N * y_elem;
    const uint32_t n_steps = (n_ct_total + ct_step - 1u) / ct_step;

    for (uint32_t m0 = 0u; m0 < T; m0 += m_chunk) {
        const uint32_t m_valid = hex_smin(m_chunk, T - m0);
        const uint32_t cur_rt  = (m_valid + 31u) >> 5;

        // Pack activations in 64-row strips across 8 HVX workers using aliased vtcm_x_raw
        for (uint32_t rm = 0u; rm < m_valid; rm += 64u) {
            const uint32_t sub_m  = hex_smin(64u, m_valid - rm);
            const uint32_t sub_rt = (sub_m + 31u) >> 5;
            dma_sync_read(dq, vtcm_x_raw, x_ddr_f16 + (uint64_t) (m0 + rm) * K * sizeof(__fp16),
                          (size_t) sub_m * K * sizeof(__fp16));
            q4_hmx_pack_fp16_ctx pst = {
                .dst_tiles = vtcm_act,
                .src_rows  = vtcm_x_raw,
                .m_valid   = sub_m,
                .rt_base   = rm >> 5,
                .cur_rt    = sub_rt,
                .K         = K,
            };
            q4_spmd_dispatch(ctx->spmd, q4_hmx_pack_act_fp16_worker, &pst, hex_smin(Q4_N_WORKERS, sub_rt * 16u));
        }

        // Prologue: prefetch step 0 weights
        {
            const uint32_t cur_ct0 = hex_smin(ct_step, n_ct_total);
            dma_queue_push(dq, dma_make_data(vtcm_wt_raw[0], w_addr), aligned_ts, tile_size, tile_size, cur_ct0 * n_kt);
        }

        q4_hmx_job_t jobs[2];
        bool         hmx_pending     = false;
        bool         out_dma_pending = false;
        uint32_t     prev_slot       = 0u;
        uint32_t     prev_ct0        = 0u;
        uint32_t     prev_cur_ct     = 0u;
        uint32_t     prev_valid_cols = 0u;

        for (uint32_t step = 0u; step < n_steps; ++step) {
            const uint32_t slot       = step & 1u;
            const uint32_t next_slot  = slot ^ 1u;
            const uint32_t ct0        = step * ct_step;
            const uint32_t cur_ct     = hex_smin(ct_step, n_ct_total - ct0);
            const uint32_t valid_cols = hex_smin(cur_ct << 5, N - (ct0 << 5));

            // Pop weight DMA for current step; previous output DMA stays in flight across dequant + HMX + unpack
            dma_queue_pop(dq);

            if (step + 1u < n_steps) {
                const uint32_t nct0   = (step + 1u) * ct_step;
                const uint32_t n_ct   = hex_smin(ct_step, n_ct_total - nct0);
                const uint64_t nw_src = w_addr + (uint64_t) nct0 * n_kt * tile_size;
                dma_queue_push(dq, dma_make_data(vtcm_wt_raw[next_slot], nw_src), aligned_ts, tile_size, tile_size, n_ct * n_kt);
            }

            if (needs_dequant) {
                q4_hmx_dequant_tiled_weight_chunk(ctx, vtcm_wt_fp[slot], vtcm_wt_raw[slot], cur_ct << 5, K, (int) w_type, div_kt);
            }

            if (hmx_pending) {
                hmx_queue_flush(ctx->hmx_queue);
            }

            q4_hmx_submit_matmul(ctx, &jobs[slot], vtcm_out_t[slot], vtcm_act, vtcm_wt_fp[slot], vtcm_scales, cur_rt, cur_ct, n_kt);

            if (hmx_pending) {
                q4_hmx_unpack_out_fp16(ctx, vtcm_out_f[prev_slot], vtcm_out_t[prev_slot], m_valid, prev_cur_ct, prev_valid_cols, dst_is_f32);
                if (out_dma_pending) {
                    dma_queue_pop(dq);
                    out_dma_pending = false;
                }
                const size_t chunk_row_bytes = (size_t) prev_valid_cols * y_elem;
                dma_queue_push(dq,
                               dma_make_data(dst_ddr + (uint64_t) m0 * y_row + (uint64_t) (prev_ct0 << 5) * y_elem,
                                             vtcm_out_f[prev_slot]),
                               y_row, chunk_row_bytes, chunk_row_bytes, m_valid);
                out_dma_pending = true;
            }

            hmx_pending     = true;
            prev_slot       = slot;
            prev_ct0        = ct0;
            prev_cur_ct     = cur_ct;
            prev_valid_cols = valid_cols;
        }

        if (hmx_pending) {
            hmx_queue_flush(ctx->hmx_queue);
            q4_hmx_unpack_out_fp16(ctx, vtcm_out_f[prev_slot], vtcm_out_t[prev_slot], m_valid, prev_cur_ct, prev_valid_cols, dst_is_f32);
            if (out_dma_pending) {
                dma_queue_pop(dq);
            }
            const size_t chunk_row_bytes = (size_t) prev_valid_cols * y_elem;
            dma_queue_push(dq,
                           dma_make_data(dst_ddr + (uint64_t) m0 * y_row + (uint64_t) (prev_ct0 << 5) * y_elem,
                                         vtcm_out_f[prev_slot]),
                           y_row, chunk_row_bytes, chunk_row_bytes, m_valid);
        }

        dma_queue_flush(dq);
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Path 3b: HMX W8A8 INT tiled GEMM (Q4_0 / IQ4_NL / Q8_0 / Q6_K)
// ---------------------------------------------------------------------------

static inline void q4_w8a8_quant_f16_quad_step(
        uint8_t * restrict tile_dst_base,
        uint32_t           kt,
        uint32_t           rg,
        HVX_Vector         vh0,
        HVX_Vector         vh1,
        HVX_Vector         vh2,
        HVX_Vector         vh3,
        HVX_Vector         v_inv0,
        HVX_Vector         v_inv1,
        HVX_Vector         v_inv2,
        HVX_Vector         v_inv3,
        HVX_Vector         v_one_f16,
        HVX_Vector         v_bias_u8,
        HVX_Vector         v_min_u8,
        HVX_Vector         v_max_u8) {
#if __HVX_ARCH__ >= 81
    (void) v_one_f16;
    (void) v_bias_u8;
    (void) v_min_u8;
    (void) v_max_u8;

    HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh0, v_inv0));
    HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh1, v_inv1));
    HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh2, v_inv2));
    HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh3, v_inv3));

    pack_hf_quad_to_u8_sm_pair(tile_dst_base, kt, rg, hf0, hf1, hf2, hf3);
#else
    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh0), v_one_f16);
    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh1), v_one_f16);
    HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh2), v_one_f16);
    HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh3), v_one_f16);

    {
        HVX_Vector y0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp0), v_inv0), v_bias_u8));
        HVX_Vector y1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp1), v_inv1), v_bias_u8));
        HVX_Vector y2   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp2), v_inv2), v_bias_u8));
        HVX_Vector y3   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp3), v_inv3), v_bias_u8));
        HVX_Vector vh02 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y2, y0), v_min_u8), v_max_u8);
        HVX_Vector vh13 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y3, y1), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_dst_base + (size_t) (kt + 0u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vshuffe_VbVb(vh13, vh02);
    }
    {
        HVX_Vector y0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp0), v_inv0), v_bias_u8));
        HVX_Vector y1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp1), v_inv1), v_bias_u8));
        HVX_Vector y2   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp2), v_inv2), v_bias_u8));
        HVX_Vector y3   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp3), v_inv3), v_bias_u8));
        HVX_Vector vh02 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y2, y0), v_min_u8), v_max_u8);
        HVX_Vector vh13 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y3, y1), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_dst_base + (size_t) (kt + 1u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vshuffe_VbVb(vh13, vh02);
    }
#endif
}

static __attribute__((noinline)) void q4_w8a8_quant_quad_f16_sb(
        uint8_t * restrict      tile_dst_base,
        float * restrict        d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t                rg,
        uint32_t                n_steps_64,
        uint32_t                valid_rows) {
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector       vmax_hf0  = Q6_V_vzero();
    HVX_Vector       vmax_hf1  = Q6_V_vzero();
    HVX_Vector       vmax_hf2  = Q6_V_vzero();
    HVX_Vector       vmax_hf3  = Q6_V_vzero();

    for (uint32_t step = 0u; step < n_steps_64; ++step) {
        const uint32_t off = step * 64u;
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(hvx_vmem(p0 + off), v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(hvx_vmem(p1 + off), v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(hvx_vmem(p2 + off), v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(hvx_vmem(p3 + off), v_abs_f16));
    }

    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    if (valid_rows <= 1u) { vmax_hf1 = Q6_V_vzero(); }
    if (valid_rows <= 2u) { vmax_hf2 = Q6_V_vzero(); }
    if (valid_rows <= 3u) { vmax_hf3 = Q6_V_vzero(); }

    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vmax_hf1, vmax_hf0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vmax_hf3, vmax_hf2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));

    const HVX_Vector vmax4_sf  = Q6_V_lo_W(hvx_vec_f16_to_f32(m4));
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    const HVX_Vector vd4 = hvx_vec_mul_f32_f32(vmax4_sf, v_inv_127);
    hvx_vec_store_u(d_a_out, 4u * sizeof(float), vd4);

    const HVX_Vector v_inv4_sf = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(vmax4_sf, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax4_sf), v_127),
        Q6_V_vzero());

#if __HVX_ARCH__ >= 81
    const HVX_Vector max_f16   = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector v_inv4_cl = Q6_Vsf_vmin_VsfVsf(v_inv4_sf, max_f16);
    const HVX_Vector v_inv4_hf = hvx_vec_f32_to_f16(v_inv4_cl, v_inv4_cl);
    const HVX_Vector v_inv0    = hvx_vec_repl_f16(v_inv4_hf);
    const HVX_Vector v_inv1    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 2));
    const HVX_Vector v_inv2    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 4));
    const HVX_Vector v_inv3    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 6));
#else
    const HVX_Vector v_inv0    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 0)));
    const HVX_Vector v_inv1    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 4)));
    const HVX_Vector v_inv2    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 8)));
    const HVX_Vector v_inv3    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 12)));
#endif

    const HVX_Vector v_bias_u8 = Q6_V_vsplat_R(0x4B400080);
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t step = 0u; step < n_steps_64; ++step) {
        const uint32_t   off = step * 64u;
        const HVX_Vector vh0 = hvx_vmem(p0 + off);
        const HVX_Vector vh1 = hvx_vmem(p1 + off);
        const HVX_Vector vh2 = hvx_vmem(p2 + off);
        const HVX_Vector vh3 = hvx_vmem(p3 + off);
        q4_w8a8_quant_f16_quad_step(tile_dst_base, step * 2u, rg, vh0, vh1, vh2, vh3,
                                    v_inv0, v_inv1, v_inv2, v_inv3,
                                    v_one_f16, v_bias_u8, v_min_u8, v_max_u8);
    }
}

typedef struct {
    uint8_t *      vtcm_act;
    float *        vtcm_da;
    const __fp16 * src_rows;
    uint32_t       m_valid;
    uint32_t       mc_pad;
    uint32_t       rt_idx;
    uint32_t       K;
    uint32_t       n_groups;
} q4_w8a8_quant_act_ctx;

static void q4_w8a8_quant_act_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_w8a8_quant_act_ctx * st       = (const q4_w8a8_quant_act_ctx *) data;
    const uint32_t                n_kt     = st->K >> 5;
    const HVX_Vector              v_z      = Q6_V_vzero();
    const HVX_Vector              v_zp     = Q6_Vb_vsplat_R(0x80);
    uint8_t *                     act_tile = st->vtcm_act + (size_t) st->rt_idx * n_kt * HTP_MM_HMX_TILE_SIZE;
    const uint32_t                r_base   = st->rt_idx << 6;

    for (uint32_t rg = ith; rg < 16u; rg += nth) {
        const uint32_t r0 = rg << 2;
        if (r0 >= st->m_valid) {
            for (uint32_t g = 0u; g < st->n_groups; ++g) {
                hvx_vec_store_u(st->vtcm_da + (size_t) g * st->mc_pad + r_base + r0, 4u * sizeof(float), v_z);
            }
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                ((HVX_Vector *) (act_tile + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
            }
            continue;
        }

        const uint32_t vr = hex_smin(4u, st->m_valid - r0);
        for (uint32_t g = 0u; g < st->n_groups; ++g) {
            const uint32_t k0         = g * HTP_MM_HMX_W8A8_KGROUP;
            const uint32_t klen       = hex_smin(HTP_MM_HMX_W8A8_KGROUP, st->K - k0);
            const uint32_t n_steps_64 = klen >> 6;
            const uint32_t kt0        = k0 >> 5;

            const __fp16 * p0 = st->src_rows + (size_t) r0 * st->K + k0;
            const __fp16 * p1 = (vr > 1u) ? (p0 + st->K) : p0;
            const __fp16 * p2 = (vr > 2u) ? (p0 + 2u * st->K) : p0;
            const __fp16 * p3 = (vr > 3u) ? (p0 + 3u * st->K) : p0;

            q4_w8a8_quant_quad_f16_sb(
                act_tile + (size_t) kt0 * HTP_MM_HMX_TILE_SIZE,
                st->vtcm_da + (size_t) g * st->mc_pad + r_base + r0,
                p0, p1, p2, p3, rg, n_steps_64, vr);
        }
    }
}

static void q4_hmx_quant_act_w8a8(
        struct htp_context *    ctx,
        uint8_t * restrict      vtcm_act,
        float * restrict        vtcm_da,
        const __fp16 * restrict src_rows,
        uint32_t                m_valid,
        uint32_t                mc_pad,
        uint32_t                rt_idx,
        uint32_t                K,
        uint32_t                n_groups) {
    q4_w8a8_quant_act_ctx st = {
        .vtcm_act = vtcm_act,
        .vtcm_da  = vtcm_da,
        .src_rows = src_rows,
        .m_valid  = m_valid,
        .mc_pad   = mc_pad,
        .rt_idx   = rt_idx,
        .K        = K,
        .n_groups = n_groups,
    };
    q4_spmd_dispatch(ctx->spmd, q4_w8a8_quant_act_worker, &st, Q4_N_HVX);
}

typedef struct {
    uint8_t *       dst_rows;
    const uint8_t * vtcm_out;
    const float *   vtcm_da;
    const float *   vtcm_dw;
    uint32_t        m_valid;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
    uint32_t        n_quads;
    uint32_t        n_ct;
    uint32_t        n_groups;
    uint32_t        valid_cols;
    uint32_t        dst_row_elems;
} q4_w8a8_unpack_ctx;

static inline void q4_w8a8_dequant_quad(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_tot,
        HVX_Vector                 rows[4]) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const uint32_t   rt      = rg_tot >> 4;
    const uint32_t   rg      = rg_tot & 15u;
    const uint32_t   r0      = rg_tot << 2;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    uint32_t   da_l1[32] __attribute__((aligned(128)));
    uint32_t * da_bits = da_l1;
    asm("" : "+r"(da_bits));

    for (uint32_t g = 0u; g < st->n_groups; ++g) {
        const size_t    out_idx = (((size_t) g * st->n_rt64 + rt) * st->n_ct + ct) * 2u;
        const uint8_t * p_hi    = st->vtcm_out + (out_idx + 0u) * HTP_MM_HMX_TILE_SIZE + (size_t) rg * 128u;
        const uint8_t * p_lo    = st->vtcm_out + (out_idx + 1u) * HTP_MM_HMX_TILE_SIZE + (size_t) rg * 128u;

        const HVX_VectorPair i16  = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) p_hi, sign_80),
                                                    *(const HVX_Vector *) p_lo, -1);
        const HVX_VectorPair p01  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16));
        const HVX_VectorPair p23  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16));

        const HVX_Vector v_dw     = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + ((size_t) ct * st->n_groups + g) * 32u));
        hvx_vmem(da_bits) = hvx_vmemu(st->vtcm_da + (size_t) g * st->mc_pad + r0);

        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), da_bits[0]), v_dw));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), da_bits[1]), v_dw));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), da_bits[2]), v_dw));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), da_bits[3]), v_dw));
    }

    rows[0] = Q6_Vsf_equals_Vqf32(acc0);
    rows[1] = Q6_Vsf_equals_Vqf32(acc1);
    rows[2] = Q6_Vsf_equals_Vqf32(acc2);
    rows[3] = Q6_Vsf_equals_Vqf32(acc3);
}

static inline void q4_w8a8_unpack_one_quad(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_tot,
        bool                       dst_is_f32) {
    const uint32_t r0 = rg_tot << 2;
    const uint32_t vr = hex_smin(4u, st->m_valid - r0);
    const uint32_t c0 = ct << 5;
    const uint32_t nc = hex_smin(32u, st->valid_cols - c0);

    HVX_Vector rows[4];
    q4_w8a8_dequant_quad(st, ct, rg_tot, rows);

    if (dst_is_f32) {
        for (uint32_t k = 0u; k < vr; ++k) {
            float * out = (float *) st->dst_rows + (size_t) (r0 + k) * st->dst_row_elems + c0;
            hvx_vec_store_u(out, nc * sizeof(float), rows[k]);
        }
    } else {
        const HVX_Vector v_z = Q6_V_vzero();
        for (uint32_t k = 0u; k < vr; ++k) {
            const HVX_Vector v_cl = q4_clamp_f16_vec(rows[k]);
            __fp16 *         out  = (__fp16 *) st->dst_rows + (size_t) (r0 + k) * st->dst_row_elems + c0;
            hvx_vec_store_u(out, nc * sizeof(__fp16), hvx_vec_f32_to_f16(v_cl, v_z));
        }
    }
}

static inline void q4_w8a8_unpack_pair_f16(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_tot) {
    const uint32_t r0 = rg_tot << 2;
    const uint32_t vr = hex_smin(4u, st->m_valid - r0);
    const uint32_t c0 = ct << 5;

    HVX_Vector lo[4], hi[4];
    q4_w8a8_dequant_quad(st, ct,      rg_tot, lo);
    q4_w8a8_dequant_quad(st, ct + 1u, rg_tot, hi);

    const bool aligned_row = ((st->dst_row_elems & 63u) == 0u) && (((uintptr_t) st->dst_rows & 127u) == 0u);
    for (uint32_t k = 0u; k < vr; ++k) {
        const HVX_Vector v_out = hvx_vec_f32_to_f16(q4_clamp_f16_vec(lo[k]), q4_clamp_f16_vec(hi[k]));
        __fp16 *         out   = (__fp16 *) st->dst_rows + (size_t) (r0 + k) * st->dst_row_elems + c0;
        if (aligned_row) {
            *(HVX_Vector *) out = v_out;
        } else {
            hvx_vec_store_u(out, 64u * sizeof(__fp16), v_out);
        }
    }
}

static __attribute__((noinline)) void q4_w8a8_unpack_pair_f16_1g_range(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_start,
        uint32_t                   rg_end) {
    const HVX_Vector sign_80     = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0       = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + (size_t) ct * 32u));
    const HVX_Vector v_dw1       = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + (size_t) (ct + 1u) * 32u));
    const uint32_t   c0          = ct << 5;
    const uint32_t   n_ct        = st->n_ct;
    const uint32_t   m_valid     = st->m_valid;
    const uint32_t   dst_elems   = st->dst_row_elems;
    const bool       aligned_row = ((dst_elems & 63u) == 0u) && (((uintptr_t) st->dst_rows & 127u) == 0u);
    const uint8_t *  vtcm_out    = st->vtcm_out;
    const float *    vtcm_da     = st->vtcm_da;
    __fp16 *         dst_base    = (__fp16 *) st->dst_rows + c0;

    uint32_t   da_l1_buf[32] __attribute__((aligned(128)));
    uint32_t * da_l1 = da_l1_buf;
    asm("" : "+r"(da_l1));
    uint32_t   da_cached_blk = UINT32_MAX;

    for (uint32_t rg_tot = rg_start; rg_tot < rg_end; ++rg_tot) {
        const uint32_t   rt      = rg_tot >> 4;
        const uint32_t   rg      = rg_tot & 15u;
        const uint32_t   r0      = rg_tot << 2;
        const uint32_t   da_blk  = rg_tot >> 3;
        if (da_blk != da_cached_blk) {
            hvx_vmem(da_l1) = hvx_vmem(vtcm_da + (size_t) (da_blk << 5));
            da_cached_blk   = da_blk;
        }
        const size_t     out_idx = ((size_t) rt * n_ct + ct) * 2u;
        const uint8_t *  tp0     = vtcm_out + out_idx * HTP_MM_HMX_TILE_SIZE + (size_t) rg * 128u;
        const uint8_t *  tp1     = tp0 + 2u * HTP_MM_HMX_TILE_SIZE;

        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp0, sign_80),
            *(const HVX_Vector *) (tp0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));

        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp1, sign_80),
            *(const HVX_Vector *) (tp1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const uint32_t * da = da_l1 + ((rg_tot & 7u) << 2);
        const uint32_t   vr = hex_smin(4u, m_valid - r0);

        const HVX_Vector lo0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da[0]), v_dw0));
        const HVX_Vector hi0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da[0]), v_dw1));
        const HVX_Vector o0  = hvx_vec_f32_to_f16(q4_clamp_f16_vec(lo0), q4_clamp_f16_vec(hi0));
        __fp16 *         d0  = dst_base + (size_t) r0 * dst_elems;
        if (aligned_row) { *(HVX_Vector *) d0 = o0; } else { hvx_vec_store_u(d0, 128u, o0); }

        if (vr > 1u) {
            const HVX_Vector lo1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da[1]), v_dw0));
            const HVX_Vector hi1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da[1]), v_dw1));
            const HVX_Vector o1  = hvx_vec_f32_to_f16(q4_clamp_f16_vec(lo1), q4_clamp_f16_vec(hi1));
            __fp16 *         d1  = d0 + dst_elems;
            if (aligned_row) { *(HVX_Vector *) d1 = o1; } else { hvx_vec_store_u(d1, 128u, o1); }
        }
        if (vr > 2u) {
            const HVX_Vector lo2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da[2]), v_dw0));
            const HVX_Vector hi2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da[2]), v_dw1));
            const HVX_Vector o2  = hvx_vec_f32_to_f16(q4_clamp_f16_vec(lo2), q4_clamp_f16_vec(hi2));
            __fp16 *         d2  = d0 + 2u * dst_elems;
            if (aligned_row) { *(HVX_Vector *) d2 = o2; } else { hvx_vec_store_u(d2, 128u, o2); }
        }
        if (vr > 3u) {
            const HVX_Vector lo3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da[3]), v_dw0));
            const HVX_Vector hi3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da[3]), v_dw1));
            const HVX_Vector o3  = hvx_vec_f32_to_f16(q4_clamp_f16_vec(lo3), q4_clamp_f16_vec(hi3));
            __fp16 *         d3  = d0 + 3u * dst_elems;
            if (aligned_row) { *(HVX_Vector *) d3 = o3; } else { hvx_vec_store_u(d3, 128u, o3); }
        }
    }
}

static __attribute__((noinline)) void q4_w8a8_unpack_pair_f16_2g_range(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_start,
        uint32_t                   rg_end) {
    const HVX_Vector sign_80     = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0_g0    = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + ((size_t) ct * 2u + 0u) * 32u));
    const HVX_Vector v_dw0_g1    = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + ((size_t) ct * 2u + 1u) * 32u));
    const HVX_Vector v_dw1_g0    = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + ((size_t) (ct + 1u) * 2u + 0u) * 32u));
    const HVX_Vector v_dw1_g1    = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + ((size_t) (ct + 1u) * 2u + 1u) * 32u));
    const uint32_t   c0          = ct << 5;
    const uint32_t   n_ct        = st->n_ct;
    const uint32_t   m_valid     = st->m_valid;
    const uint32_t   mc_pad      = st->mc_pad;
    const uint32_t   dst_elems   = st->dst_row_elems;
    const bool       aligned_row = ((dst_elems & 63u) == 0u) && (((uintptr_t) st->dst_rows & 127u) == 0u);
    const size_t     g1_off      = (size_t) st->n_rt64 * n_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const uint8_t *  vtcm_out    = st->vtcm_out;
    const float *    vtcm_da     = st->vtcm_da;
    __fp16 *         dst_base    = (__fp16 *) st->dst_rows + c0;

    uint32_t   da0_l1_buf[32] __attribute__((aligned(128)));
    uint32_t   da1_l1_buf[32] __attribute__((aligned(128)));
    uint32_t * da0_l1 = da0_l1_buf;
    uint32_t * da1_l1 = da1_l1_buf;
    asm("" : "+r"(da0_l1), "+r"(da1_l1));
    uint32_t   da_cached_blk = UINT32_MAX;

    for (uint32_t rg_tot = rg_start; rg_tot < rg_end; ++rg_tot) {
        const uint32_t   rt      = rg_tot >> 4;
        const uint32_t   rg      = rg_tot & 15u;
        const uint32_t   r0      = rg_tot << 2;
        const uint32_t   vr      = hex_smin(4u, m_valid - r0);
        const uint32_t   da_blk  = rg_tot >> 3;
        if (da_blk != da_cached_blk) {
            hvx_vmem(da0_l1) = hvx_vmem(vtcm_da + (size_t) (da_blk << 5));
            hvx_vmem(da1_l1) = hvx_vmem(vtcm_da + mc_pad + (size_t) (da_blk << 5));
            da_cached_blk    = da_blk;
        }
        const size_t     out_idx = ((size_t) rt * n_ct + ct) * 2u;
        const uint8_t *  tp0_g0  = vtcm_out + out_idx * HTP_MM_HMX_TILE_SIZE + (size_t) rg * 128u;
        const uint8_t *  tp0_g1  = tp0_g0 + g1_off;
        const uint32_t * da0     = da0_l1 + ((rg_tot & 7u) << 2);
        const uint32_t * da1     = da1_l1 + ((rg_tot & 7u) << 2);

        HVX_Vector lo0, lo1, lo2, lo3;
        {
            const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) tp0_g0, sign_80), *(const HVX_Vector *) (tp0_g0 + HTP_MM_HMX_TILE_SIZE), -1);
            const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
            const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
            const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) tp0_g1, sign_80), *(const HVX_Vector *) (tp0_g1 + HTP_MM_HMX_TILE_SIZE), -1);
            const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
            const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));
            lo0 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw0_g1))));
            lo1 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw0_g1))));
            lo2 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw0_g1))));
            lo3 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw0_g1))));
        }

        const uint8_t * tp1_g0 = tp0_g0 + 2u * HTP_MM_HMX_TILE_SIZE;
        const uint8_t * tp1_g1 = tp0_g1 + 2u * HTP_MM_HMX_TILE_SIZE;
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) tp1_g0, sign_80), *(const HVX_Vector *) (tp1_g0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(*(const HVX_Vector *) tp1_g1, sign_80), *(const HVX_Vector *) (tp1_g1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw1_g0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1_g1))));
        const HVX_Vector o0  = hvx_vec_f32_to_f16(lo0, hi0);
        __fp16 *         d0  = dst_base + (size_t) r0 * dst_elems;
        if (aligned_row) { *(HVX_Vector *) d0 = o0; } else { hvx_vec_store_u(d0, 128u, o0); }

        if (vr > 1u) {
            const HVX_Vector hi1 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw1_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1_g1))));
            const HVX_Vector o1  = hvx_vec_f32_to_f16(lo1, hi1);
            __fp16 *         d1  = d0 + dst_elems;
            if (aligned_row) { *(HVX_Vector *) d1 = o1; } else { hvx_vec_store_u(d1, 128u, o1); }
        }
        if (vr > 2u) {
            const HVX_Vector hi2 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw1_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1_g1))));
            const HVX_Vector o2  = hvx_vec_f32_to_f16(lo2, hi2);
            __fp16 *         d2  = d0 + 2u * dst_elems;
            if (aligned_row) { *(HVX_Vector *) d2 = o2; } else { hvx_vec_store_u(d2, 128u, o2); }
        }
        if (vr > 3u) {
            const HVX_Vector hi3 = q4_clamp_f16_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw1_g0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1_g1))));
            const HVX_Vector o3  = hvx_vec_f32_to_f16(lo3, hi3);
            __fp16 *         d3  = d0 + 3u * dst_elems;
            if (aligned_row) { *(HVX_Vector *) d3 = o3; } else { hvx_vec_store_u(d3, 128u, o3); }
        }
    }
}

static inline void q4_w8a8_unpack_worker_impl(
        unsigned int nth,
        unsigned int ith,
        void *       data,
        bool         split_by_quad,
        bool         dst_is_f32) {
    const q4_w8a8_unpack_ctx * st = (const q4_w8a8_unpack_ctx *) data;
    if (split_by_quad) {
        const uint32_t q_per_w  = (st->n_quads + nth - 1u) / nth;
        const uint32_t rg_start = ith * q_per_w;
        const uint32_t rg_end   = hex_smin(rg_start + q_per_w, st->n_quads);
        if (rg_start >= rg_end) {
            return;
        }
        if (!dst_is_f32) {
            uint32_t ct = 0u;
            if (st->n_groups == 1u) {
                for (; ct + 1u < st->n_ct && ((ct + 2u) << 5) <= st->valid_cols; ct += 2u) {
                    q4_w8a8_unpack_pair_f16_1g_range(st, ct, rg_start, rg_end);
                }
            } else if (st->n_groups == 2u) {
                for (; ct + 1u < st->n_ct && ((ct + 2u) << 5) <= st->valid_cols; ct += 2u) {
                    q4_w8a8_unpack_pair_f16_2g_range(st, ct, rg_start, rg_end);
                }
            } else {
                for (; ct + 1u < st->n_ct && ((ct + 2u) << 5) <= st->valid_cols; ct += 2u) {
                    for (uint32_t rg = rg_start; rg < rg_end; ++rg) {
                        q4_w8a8_unpack_pair_f16(st, ct, rg);
                    }
                }
            }
            for (; ct < st->n_ct; ++ct) {
                for (uint32_t rg = rg_start; rg < rg_end; ++rg) {
                    q4_w8a8_unpack_one_quad(st, ct, rg, false);
                }
            }
        } else {
            for (uint32_t ct = 0u; ct < st->n_ct; ++ct) {
                for (uint32_t rg = rg_start; rg < rg_end; ++rg) {
                    q4_w8a8_unpack_one_quad(st, ct, rg, true);
                }
            }
        }
    } else {
        for (uint32_t ct = ith; ct < st->n_ct; ct += nth) {
            for (uint32_t rg = 0u; rg < st->n_quads; ++rg) {
                q4_w8a8_unpack_one_quad(st, ct, rg, dst_is_f32);
            }
        }
    }
}

static void q4_w8a8_unpack_quad_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_w8a8_unpack_worker_impl(nth, ith, data, true, false);
}

static void q4_w8a8_unpack_quad_f32_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_w8a8_unpack_worker_impl(nth, ith, data, true, true);
}

static void q4_w8a8_unpack_ct_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_w8a8_unpack_worker_impl(nth, ith, data, false, false);
}

static __attribute__((noinline)) void q4_w8a8_unpack_pair_f16_1g_aligned_range(
        const q4_w8a8_unpack_ctx * st,
        uint32_t                   ct,
        uint32_t                   rg_start,
        uint32_t                   rg_end) {
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector v_min_f16 = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector v_dw0     = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + (size_t) ct * 32u));
    const HVX_Vector v_dw1     = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (st->vtcm_dw + (size_t) (ct + 1u) * 32u));
    const uint32_t   n_ct      = st->n_ct;
    const uint32_t   m_valid   = st->m_valid;
    const uint32_t   dst_elems = st->dst_row_elems;
    const uint8_t *  vtcm_out  = st->vtcm_out;
    const float *    vtcm_da   = st->vtcm_da;
    __fp16 *         dst_base  = (__fp16 *) st->dst_rows + (ct << 5);

    uint32_t   da_l1_buf[32] __attribute__((aligned(128)));
    uint32_t * da_l1 = da_l1_buf;
    asm("" : "+r"(da_l1));
    uint32_t   da_cached_blk = UINT32_MAX;

    for (uint32_t rg_tot = rg_start; rg_tot < rg_end; ++rg_tot) {
        const uint32_t rt     = rg_tot >> 4;
        const uint32_t rg     = rg_tot & 15u;
        const uint32_t r0     = rg_tot << 2;
        const uint32_t da_blk = rg_tot >> 3;
        if (da_blk != da_cached_blk) {
            hvx_vmem(da_l1) = hvx_vmem(vtcm_da + (size_t) (da_blk << 5));
            da_cached_blk   = da_blk;
        }
        const size_t    out_idx = ((size_t) rt * n_ct + ct) * 2u;
        const uint8_t * tp0     = vtcm_out + out_idx * HTP_MM_HMX_TILE_SIZE + (size_t) rg * 128u;
        const uint8_t * tp1     = tp0 + 2u * HTP_MM_HMX_TILE_SIZE;

        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp0, sign_80),
            *(const HVX_Vector *) (tp0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));

        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) tp1, sign_80),
            *(const HVX_Vector *) (tp1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const uint32_t * da = da_l1 + ((rg_tot & 7u) << 2);
        const uint32_t   vr = hex_smin(4u, m_valid - r0);
        __fp16 *         d0 = dst_base + (size_t) r0 * dst_elems;

        {
            const HVX_Vector lo = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da[0]), v_dw0))));
            const HVX_Vector hi = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da[0]), v_dw1))));
            *(HVX_Vector *) d0 = hvx_vec_f32_to_f16(lo, hi);
        }
        if (vr > 1u) {
            const HVX_Vector lo = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da[1]), v_dw0))));
            const HVX_Vector hi = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da[1]), v_dw1))));
            *(HVX_Vector *) (d0 + dst_elems) = hvx_vec_f32_to_f16(lo, hi);
        }
        if (vr > 2u) {
            const HVX_Vector lo = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da[2]), v_dw0))));
            const HVX_Vector hi = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da[2]), v_dw1))));
            *(HVX_Vector *) (d0 + 2u * dst_elems) = hvx_vec_f32_to_f16(lo, hi);
        }
        if (vr > 3u) {
            const HVX_Vector lo = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da[3]), v_dw0))));
            const HVX_Vector hi = Q6_Vsf_vmax_VsfVsf(v_min_f16, Q6_Vsf_vmin_VsfVsf(v_max_f16,
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da[3]), v_dw1))));
            *(HVX_Vector *) (d0 + 3u * dst_elems) = hvx_vec_f32_to_f16(lo, hi);
        }
    }
}

static void q4_w8a8_unpack_pair_f16_1g_flat_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_w8a8_unpack_ctx * st          = (const q4_w8a8_unpack_ctx *) data;
    const uint32_t             n_pairs     = st->n_ct >> 1;
    const uint32_t             n_quads     = st->n_quads;
    const uint32_t             total_tasks = n_pairs * n_quads;
    const uint32_t             t_start     = (total_tasks * ith) / nth;
    const uint32_t             t_end       = (total_tasks * (ith + 1u)) / nth;
    if (t_start >= t_end) {
        return;
    }

    uint32_t t = t_start;
    while (t < t_end) {
        const uint32_t p        = t / n_quads;
        const uint32_t rg_lo    = t - p * n_quads;
        const uint32_t p_end    = (p + 1u) * n_quads;
        const uint32_t chunk_hi = (t_end < p_end) ? t_end : p_end;
        const uint32_t rg_hi    = chunk_hi - p * n_quads;
        q4_w8a8_unpack_pair_f16_1g_aligned_range(st, p << 1, rg_lo, rg_hi);
        t = chunk_hi;
    }
}

static void q4_w8a8_unpack_ct_f32_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    q4_w8a8_unpack_worker_impl(nth, ith, data, false, true);
}

static void q4_hmx_unpack_out_w8a8_strided(
        struct htp_context *     ctx,
        uint8_t * restrict       dst_rows,
        const uint8_t * restrict vtcm_out,
        const float * restrict   vtcm_da,
        const float * restrict   vtcm_dw,
        uint32_t                 m_valid,
        uint32_t                 n_rt64,
        uint32_t                 mc_pad,
        uint32_t                 n_ct,
        uint32_t                 n_groups,
        uint32_t                 valid_cols,
        uint32_t                 dst_row_elems,
        bool                     dst_is_f32) {
    const uint32_t n_quads       = (m_valid + 3u) >> 2;
    const bool     split_by_quad = (n_quads >= Q4_N_HVX || n_quads >= n_ct);
    const uint32_t n_units       = split_by_quad ? n_quads : n_ct;
    q4_w8a8_unpack_ctx st = {
        .dst_rows      = dst_rows,
        .vtcm_out      = vtcm_out,
        .vtcm_da       = vtcm_da,
        .vtcm_dw       = vtcm_dw,
        .m_valid       = m_valid,
        .n_rt64        = n_rt64,
        .mc_pad        = mc_pad,
        .n_quads       = n_quads,
        .n_ct          = n_ct,
        .n_groups      = n_groups,
        .valid_cols    = valid_cols,
        .dst_row_elems = dst_row_elems,
    };
    if (!dst_is_f32 && n_groups == 1u && (n_ct & 1u) == 0u &&
        valid_cols == (n_ct << 5) && (dst_row_elems & 63u) == 0u && (((uintptr_t) dst_rows & 127u) == 0u)) {
        const uint32_t total_tasks = (n_ct >> 1) * n_quads;
        if (total_tasks > 0u) {
            q4_spmd_dispatch(ctx->spmd, q4_w8a8_unpack_pair_f16_1g_flat_worker, &st, hex_smin(Q4_N_HVX, total_tasks));
        }
        return;
    }
    q4_spmd_fn_t fn = split_by_quad
        ? (dst_is_f32 ? q4_w8a8_unpack_quad_f32_worker : q4_w8a8_unpack_quad_f16_worker)
        : (dst_is_f32 ? q4_w8a8_unpack_ct_f32_worker   : q4_w8a8_unpack_ct_f16_worker);
    q4_spmd_dispatch(ctx->spmd, fn, &st, hex_smin(Q4_N_HVX, n_units));
}

static void q4_hmx_unpack_out_w8a8(
        struct htp_context *     ctx,
        uint8_t * restrict       dst_rows,
        const uint8_t * restrict vtcm_out,
        const float * restrict   vtcm_da,
        const float * restrict   vtcm_dw,
        uint32_t                 m_valid,
        uint32_t                 n_rt64,
        uint32_t                 mc_pad,
        uint32_t                 n_ct,
        uint32_t                 n_groups,
        uint32_t                 valid_cols,
        bool                     dst_is_f32) {
    q4_hmx_unpack_out_w8a8_strided(ctx, dst_rows, vtcm_out, vtcm_da, vtcm_dw,
                                   m_valid, n_rt64, mc_pad, n_ct, n_groups,
                                   valid_cols, valid_cols, dst_is_f32);
}

static int q4_linear_hmx_w8a8(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             N,
        bool                 dst_is_f32) {
    const uint32_t n_kt       = K >> 5;
    const uint32_t n_ct_total = (N + 31u) >> 5;
    const uint32_t n_groups   = (K + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
    const uint32_t tail_tiles = n_kt - ((n_groups - 1u) << 6);
    if (tail_tiles < 2u || (tail_tiles & 1u) != 0u) {
        return q4_linear_hmx_fp16(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    const uint32_t tile_size  = q4_type_get_tile_size((int) w_type);
    const uint32_t aligned_ts = q4_type_get_tile_padded_size((int) w_type);
    const struct fastdiv_values div_ng = init_fastdiv_values(n_groups);

    const uint32_t r64_total   = (T + 63u) >> 6;
    const uint32_t y_elem      = dst_is_f32 ? (uint32_t) sizeof(float) : (uint32_t) sizeof(__fp16);
    const size_t   x_raw_bytes = 64u * (size_t) K * sizeof(__fp16);

    // Pick (r64_chunk, ct_step) preferring full HVX occupancy in weight rescaling, then minimizing weight passes
    const uint32_t min_full_units = hex_smin(Q4_N_HVX, n_ct_total * n_groups);
    uint32_t       best_r64       = 0u;
    uint32_t       best_ct_step   = 0u;
    uint32_t       best_passes    = UINT32_MAX;
    bool           best_full_hvx  = false;

    uint32_t ct_cand = hex_smin(16u, n_ct_total);
    if (ct_cand > 1u && (ct_cand & 1u) != 0u) {
        ct_cand &= ~1u;
    }

    for (;;) {
        const size_t wt_raw_b   = hex_align_up((size_t) ct_cand * n_kt * aligned_ts, HTP_MM_HMX_TILE_SIZE);
        const size_t w_tiles_b  = hex_align_up((size_t) (ct_cand << 5) * K, 256u);
        const size_t w_bias_b   = hex_align_up((size_t) ct_cand * n_groups * 512u, 256u);
        const size_t w_scales_b = hex_align_up((size_t) (ct_cand << 5) * n_groups * sizeof(float), 256u);
        const size_t wt_resc_b  = hex_align_up(w_tiles_b + w_bias_b + w_scales_b, HTP_MM_HMX_TILE_SIZE);

        uint32_t r = r64_total;
        while (r > 0u) {
            const uint32_t mc_pad    = r << 6;
            const size_t   act_b     = (size_t) r * n_kt * HTP_MM_HMX_TILE_SIZE;
            const size_t   da_b      = hex_align_up((size_t) n_groups * mc_pad * sizeof(float), 256u);
            const size_t   out_t_b   = (size_t) n_groups * r * ct_cand * 2u * HTP_MM_HMX_TILE_SIZE;
            const size_t   out_f_b   = hex_align_up((size_t) mc_pad * (ct_cand << 5) * y_elem, 128u);
            const size_t   work_b    = 2u * wt_resc_b + 2u * wt_raw_b + 2u * out_t_b + 2u * out_f_b;
            const size_t   total_req = hex_align_up(act_b + da_b, HTP_MM_HMX_TILE_SIZE) + hex_smax(work_b, x_raw_bytes);
            if (total_req <= ctx->vtcm_size) {
                break;
            }
            --r;
        }
        if (r > 0u) {
            const uint32_t n_passes = (r64_total + r - 1u) / r;
            const uint32_t r_bal    = (r64_total + n_passes - 1u) / n_passes;
            const bool     full_hvx = (ct_cand * n_groups >= min_full_units);
            if ((full_hvx && !best_full_hvx) ||
                (full_hvx == best_full_hvx && (n_passes < best_passes || (n_passes == best_passes && ct_cand > best_ct_step)))) {
                best_full_hvx = full_hvx;
                best_passes   = n_passes;
                best_r64      = r_bal;
                best_ct_step  = ct_cand;
            }
        }
        if (ct_cand > 2u) {
            ct_cand -= 2u;
        } else if (ct_cand == 2u) {
            ct_cand = 1u;
        } else {
            break;
        }
    }

    if (best_r64 == 0u) {
        return q4_linear_hmx_fp16(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    const uint32_t ct_step        = best_ct_step;
    const uint32_t m_chunk        = best_r64 << 6;
    const size_t   act_bytes      = (size_t) best_r64 * n_kt * HTP_MM_HMX_TILE_SIZE;
    const size_t   da_bytes       = hex_align_up((size_t) n_groups * m_chunk * sizeof(float), 256u);
    const size_t   wt_raw_bytes   = hex_align_up((size_t) ct_step * n_kt * aligned_ts, HTP_MM_HMX_TILE_SIZE);
    const size_t   w_tiles_b      = hex_align_up((size_t) (ct_step << 5) * K, 256u);
    const size_t   w_bias_b       = hex_align_up((size_t) ct_step * n_groups * 512u, 256u);
    const size_t   w_scales_b     = hex_align_up((size_t) (ct_step << 5) * n_groups * sizeof(float), 256u);
    const size_t   wt_resc_bytes  = hex_align_up(w_tiles_b + w_bias_b + w_scales_b, HTP_MM_HMX_TILE_SIZE);
    const size_t   out_tile_bytes = (size_t) n_groups * best_r64 * ct_step * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   out_flat_bytes = hex_align_up((size_t) m_chunk * (ct_step << 5) * y_elem, 128u);

    size_t    cur            = 0u;
    uint8_t * vtcm_act       = ctx->vtcm_base + cur; cur += act_bytes;
    float *   vtcm_da        = (float *) (ctx->vtcm_base + cur); cur = hex_align_up(cur + da_bytes, HTP_MM_HMX_TILE_SIZE);
    __fp16 *  vtcm_x_raw     = (__fp16 *) (ctx->vtcm_base + cur); // aliases work area before weights are loaded
    uint8_t * vtcm_wt_res[2] = { ctx->vtcm_base + cur, ctx->vtcm_base + cur + wt_resc_bytes }; cur += 2u * wt_resc_bytes;
    uint8_t * vtcm_wt_raw[2] = { ctx->vtcm_base + cur, ctx->vtcm_base + cur + wt_raw_bytes };  cur += 2u * wt_raw_bytes;
    uint8_t * vtcm_out_t[2]  = { ctx->vtcm_base + cur, ctx->vtcm_base + cur + out_tile_bytes }; cur += 2u * out_tile_bytes;
    uint8_t * vtcm_out_f[2]  = { ctx->vtcm_base + cur, ctx->vtcm_base + cur + out_flat_bytes };

    dma_queue *    dq      = ctx->dma[0];
    const uint64_t y_row   = (uint64_t) N * y_elem;
    const uint32_t n_steps = (n_ct_total + ct_step - 1u) / ct_step;

    for (uint32_t m0 = 0u; m0 < T; m0 += m_chunk) {
        const uint32_t m_valid = hex_smin(m_chunk, T - m0);
        const uint32_t n_rt64  = (m_valid + 63u) >> 6;
        const uint32_t mc_pad  = n_rt64 << 6;

        for (uint32_t rt = 0u; rt < n_rt64; ++rt) {
            const uint32_t r_off = rt << 6;
            const uint32_t r_cnt = hex_smin(64u, m_valid - r_off);
            dma_sync_read(dq, vtcm_x_raw, x_ddr_f16 + (uint64_t) (m0 + r_off) * K * sizeof(__fp16), (size_t) r_cnt * K * sizeof(__fp16));
            q4_hmx_quant_act_w8a8(ctx, vtcm_act, vtcm_da, vtcm_x_raw, r_cnt, mc_pad, rt, K, n_groups);
        }

        // Prologue: prefetch step 0 weights
        {
            const uint32_t cur_ct0 = hex_smin(ct_step, n_ct_total);
            dma_queue_push(dq, dma_make_data(vtcm_wt_raw[0], w_addr), aligned_ts, tile_size, tile_size, cur_ct0 * n_kt);
        }

        q4_hmx_job_t jobs[2];
        bool         hmx_pending      = false;
        bool         out_dma_pending  = false;
        uint32_t     prev_slot        = 0u;
        uint32_t     prev_ct0         = 0u;
        uint32_t     prev_cur_ct      = 0u;
        uint32_t     prev_valid_cols  = 0u;
        size_t       prev_scales_off  = 0u;

        for (uint32_t step = 0u; step < n_steps; ++step) {
            const uint32_t slot       = step & 1u;
            const uint32_t next_slot  = slot ^ 1u;
            const uint32_t ct0        = step * ct_step;
            const uint32_t cur_ct     = hex_smin(ct_step, n_ct_total - ct0);
            const uint32_t valid_cols = hex_smin(cur_ct << 5, N - (ct0 << 5));

            // Pop weight DMA for current step; previous output DMA stays in flight across rescale + HMX + unpack
            dma_queue_pop(dq);

            if (step + 1u < n_steps) {
                const uint32_t nct0   = (step + 1u) * ct_step;
                const uint32_t n_ct   = hex_smin(ct_step, n_ct_total - nct0);
                const uint64_t nw_src = w_addr + (uint64_t) nct0 * n_kt * tile_size;
                dma_queue_push(dq, dma_make_data(vtcm_wt_raw[next_slot], nw_src), aligned_ts, tile_size, tile_size, n_ct * n_kt);
            }

            const size_t cur_wt_bytes   = hex_align_up((size_t) (cur_ct << 5) * K, 256u);
            const size_t cur_bias_bytes = hex_align_up((size_t) cur_ct * n_groups * 512u, 256u);
            const size_t bias_off       = cur_wt_bytes;
            const size_t scales_off     = cur_wt_bytes + cur_bias_bytes;

            q4_hmx_rescale_int_weight_chunk(
                ctx, vtcm_wt_res[slot], bias_off, scales_off, vtcm_wt_raw[slot],
                cur_ct << 5, K, n_groups, &div_ng, aligned_ts, (int) w_type);

            if (hmx_pending) {
                hmx_queue_flush(ctx->hmx_queue);
            }

            q4_hmx_submit_matmul_w8a8(ctx, &jobs[slot], vtcm_out_t[slot], vtcm_act, vtcm_wt_res[slot], bias_off, n_rt64, cur_ct, n_kt, n_groups);

            if (hmx_pending) {
                q4_hmx_unpack_out_w8a8(ctx, vtcm_out_f[prev_slot], vtcm_out_t[prev_slot], vtcm_da,
                                       (const float *) (vtcm_wt_res[prev_slot] + prev_scales_off),
                                       m_valid, n_rt64, mc_pad, prev_cur_ct, n_groups, prev_valid_cols, dst_is_f32);
                if (out_dma_pending) {
                    dma_queue_pop(dq);
                    out_dma_pending = false;
                }
                const size_t chunk_row_bytes = (size_t) prev_valid_cols * y_elem;
                dma_queue_push(dq,
                               dma_make_data(dst_ddr + (uint64_t) m0 * y_row + (uint64_t) (prev_ct0 << 5) * y_elem,
                                             vtcm_out_f[prev_slot]),
                               y_row, chunk_row_bytes, chunk_row_bytes, m_valid);
                out_dma_pending = true;
            }

            hmx_pending     = true;
            prev_slot       = slot;
            prev_ct0        = ct0;
            prev_cur_ct     = cur_ct;
            prev_valid_cols = valid_cols;
            prev_scales_off = scales_off;
        }

        if (hmx_pending) {
            hmx_queue_flush(ctx->hmx_queue);
            q4_hmx_unpack_out_w8a8(ctx, vtcm_out_f[prev_slot], vtcm_out_t[prev_slot], vtcm_da,
                                   (const float *) (vtcm_wt_res[prev_slot] + prev_scales_off),
                                   m_valid, n_rt64, mc_pad, prev_cur_ct, n_groups, prev_valid_cols, dst_is_f32);
            if (out_dma_pending) {
                dma_queue_pop(dq);
            }
            const size_t chunk_row_bytes = (size_t) prev_valid_cols * y_elem;
            dma_queue_push(dq,
                           dma_make_data(dst_ddr + (uint64_t) m0 * y_row + (uint64_t) (prev_ct0 << 5) * y_elem,
                                         vtcm_out_f[prev_slot]),
                           y_row, chunk_row_bytes, chunk_row_bytes, m_valid);
        }

        dma_queue_flush(dq);
    }

    return HTP_STATUS_OK;
}

bool q4_moe_type_supported_hmx_w8a8(uint32_t w_type) {
    return q4_is_int_hmx_weight_type((int) w_type);
}

#if __HVX_ARCH__ >= 81
typedef struct {
    uint64_t  x_f16_addr;
    uint64_t  x_u8_addr;
    float *   x_da_out;
    uint8_t * vtcm_work;
    uint32_t  T;
} q4_moe_prequant_ctx;

static __attribute__((noinline)) float q4_moe_prequant_one_row_v81(
        const __fp16 * restrict src_f16,
        uint8_t * restrict      dst_u8) {
    const HVX_Vector * vx        = (const HVX_Vector *) src_f16;
    HVX_Vector *       vu        = (HVX_Vector *) dst_u8;
    const HVX_Vector   v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector         vmax_hf   = Q6_V_vzero();

    for (uint32_t s = 0u; s < Q4_N_EMBD / 64u; ++s) {
        vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(vx[s], v_abs_f16));
    }
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 64));
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 32));
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 16));
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 8));
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 4));
    vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vror_VR(vmax_hf, 2));

    const HVX_Vector vmax_sf   = Q6_V_lo_W(hvx_vec_f16_to_f32(vmax_hf));
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);
    const HVX_Vector max_f16   = hvx_vec_splat_f32(65504.0f);
    const float      d_a       = hvx_vec_get_f32(hvx_vec_mul_f32_f32(vmax_sf, v_inv_127));

    const HVX_Vector v_inv_sf  = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(vmax_sf, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax_sf), v_127),
        Q6_V_vzero());
    const HVX_Vector v_inv_cl  = Q6_Vsf_vmin_VsfVsf(v_inv_sf, max_f16);
    const HVX_Vector v_inv     = hvx_vec_repl_f16(hvx_vec_f32_to_f16(v_inv_cl, v_inv_cl));
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    for (uint32_t s = 0u; s < Q4_N_EMBD / 128u; ++s) {
        const HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx[2u * s + 0u], v_inv));
        const HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx[2u * s + 1u], v_inv));
        const HVX_Vector vb  = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        vu[s] = Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(vb, v_zp_u8), v_min_u8b);
    }
    return d_a;
}

static void q4_moe_prequant_x_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_moe_prequant_ctx * st = (const q4_moe_prequant_ctx *) data;
    dma_queue *                 dq = th->dma_q;

    // Align per-worker slice to 32 tokens (128 B cache line on x_da_out) to avoid false sharing
    const uint32_t blk_per_w = (((st->T + 31u) >> 5) + nth - 1u) / nth;
    const uint32_t t_start   = (ith * blk_per_w) << 5;
    if (t_start >= st->T) {
        return;
    }
    const uint32_t t_end = hex_smin(t_start + (blk_per_w << 5), st->T);

    const size_t f16_row = Q4_N_EMBD * sizeof(__fp16); // 4096 B
    const size_t u8_row  = Q4_N_EMBD;                  // 2048 B
    const size_t w_str   = 2u * (f16_row + u8_row);
    uint8_t *    base    = st->vtcm_work + (size_t) ith * w_str;
    __fp16 *     xb[2]   = { (__fp16 *) base, (__fp16 *) (base + f16_row) };
    uint8_t *    ub[2]   = { base + 2u * f16_row, base + 2u * f16_row + u8_row };

    dma_queue_push(dq, dma_make_data(xb[0], st->x_f16_addr + (uint64_t) t_start * f16_row),
                   f16_row, f16_row, f16_row, 1u);
    dma_queue_push(dq, dma_make_data(0, ub[1]), 0u, 0u, 0u, 0u);

    for (uint32_t t = t_start, cur = 0u; t < t_end; ++t, cur ^= 1u) {
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        if (t + 1u < t_end) {
            const uint32_t nxt = cur ^ 1u;
            dma_queue_push(dq, dma_make_data(xb[nxt], st->x_f16_addr + (uint64_t) (t + 1u) * f16_row),
                           f16_row, f16_row, f16_row, 1u);
        }

        st->x_da_out[t] = q4_moe_prequant_one_row_v81(xb[cur], ub[cur]);

        dma_queue_push(dq, dma_make_data(st->x_u8_addr + (uint64_t) t * u8_row, ub[cur]),
                       u8_row, u8_row, u8_row, 1u);
    }
    dma_queue_pop(dq);
}

void q4_moe_prequant_x_w8a8(
        struct htp_context * ctx,
        uint64_t             x_f16_addr,
        uint64_t             x_u8_addr,
        float *              x_da_out,
        uint32_t             T) {
    if (T == 0u) {
        return;
    }
    q4_moe_prequant_ctx st = {
        .x_f16_addr = x_f16_addr,
        .x_u8_addr  = x_u8_addr,
        .x_da_out   = x_da_out,
        .vtcm_work  = ctx->vtcm_base,
        .T          = T,
    };
    const uint32_t n_blks = (T + 31u) >> 5;
    q4_spmd_dispatch(ctx->spmd, q4_moe_prequant_x_worker, &st, hex_smin(Q4_N_WORKERS, n_blks));
}

typedef struct {
    uint8_t *       vtcm_act;
    const uint8_t * src_u8;
    uint32_t        m_valid;
    uint32_t        rt_idx;
} q4_w8a8_pack_u8_ctx;

static void q4_w8a8_pack_u8_act_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_w8a8_pack_u8_ctx * st       = (const q4_w8a8_pack_u8_ctx *) data;
    const uint32_t              n_kt     = Q4_N_EMBD >> 5; // 64
    const HVX_Vector            v_zp     = Q6_Vb_vsplat_R(0x80);
    uint8_t *                   act_tile = st->vtcm_act + (size_t) st->rt_idx * n_kt * HTP_MM_HMX_TILE_SIZE;

    for (uint32_t rg = ith; rg < 16u; rg += nth) {
        const uint32_t r0 = rg << 2;
        if (r0 >= st->m_valid) {
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                ((HVX_Vector *) (act_tile + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
            }
            continue;
        }
        const uint32_t     vr = hex_smin(4u, st->m_valid - r0);
        const HVX_Vector * p0 = (const HVX_Vector *) (st->src_u8 + (size_t) (r0 + 0u) * Q4_N_EMBD);
        const HVX_Vector * p1 = (vr > 1u) ? (const HVX_Vector *) (st->src_u8 + (size_t) (r0 + 1u) * Q4_N_EMBD) : NULL;
        const HVX_Vector * p2 = (vr > 2u) ? (const HVX_Vector *) (st->src_u8 + (size_t) (r0 + 2u) * Q4_N_EMBD) : NULL;
        const HVX_Vector * p3 = (vr > 3u) ? (const HVX_Vector *) (st->src_u8 + (size_t) (r0 + 3u) * Q4_N_EMBD) : NULL;

        for (uint32_t s = 0u; s < Q4_N_EMBD / 128u; ++s) {
            const HVX_Vector     v0  = p0[s];
            const HVX_Vector     v1  = p1 ? p1[s] : v_zp;
            const HVX_Vector     v2  = p2 ? p2[s] : v_zp;
            const HVX_Vector     v3  = p3 ? p3[s] : v_zp;
            const HVX_VectorPair d01 = Q6_W_vdeal_VVR(v1, v0, -32);
            const HVX_VectorPair d23 = Q6_W_vdeal_VVR(v3, v2, -32);
            const HVX_VectorPair e02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -32);
            const HVX_VectorPair e13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -32);
            const uint32_t       kt  = s << 2;
            ((HVX_Vector *) (act_tile + (size_t) (kt + 0u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_V_lo_W(e02);
            ((HVX_Vector *) (act_tile + (size_t) (kt + 1u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_V_lo_W(e13);
            ((HVX_Vector *) (act_tile + (size_t) (kt + 2u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_V_hi_W(e02);
            ((HVX_Vector *) (act_tile + (size_t) (kt + 3u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_V_hi_W(e13);
        }
    }
}

typedef struct {
    __fp16 *       vtcm_gate;
    const __fp16 * vtcm_up;
    uint8_t *      vtcm_mid_w8;
    float *        vtcm_da_mid;
    uint32_t       m_valid;
    uint32_t       n_rt64;
} q4_moe_swiglu_quant_ctx;

static __attribute__((noinline)) HVX_Vector q4_moe_swiglu_row_inplace_v81(
        __fp16 * restrict       g_row,
        const __fp16 * restrict u_row) {
    HVX_Vector *       vg        = (HVX_Vector *) g_row;
    const HVX_Vector * vu        = (const HVX_Vector *) u_row;
    const HVX_Vector   v_max_hf  = Q6_Vh_vsplat_R(0x7BFF);
    const HVX_Vector   v_min_hf  = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector   v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector         vm        = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < 8u; ++s) {
        const HVX_Vector silu_q = hvx_vec_fast_silu_qf16(vg[s]);
        const HVX_Vector y      = Q6_Vhf_vmin_VhfVhf(v_max_hf, Q6_Vhf_vmax_VhfVhf(v_min_hf,
            Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(silu_q, vu[s]))));
        vg[s] = y;
        vm    = Q6_Vhf_vmax_VhfVhf(vm, Q6_V_vand_VV(y, v_abs_f16));
    }
    return vm;
}

static __attribute__((noinline)) void q4_moe_swiglu_quant_quad_v81(
        uint8_t * restrict      tile_dst_base,
        float * restrict        d_a_out,
        __fp16 * restrict       g_base,
        const __fp16 * restrict u_base,
        uint32_t                rg,
        uint32_t                vr) {
    const HVX_Vector vm0 = q4_moe_swiglu_row_inplace_v81(g_base, u_base);
    const HVX_Vector vm1 = (vr > 1u) ? q4_moe_swiglu_row_inplace_v81(g_base + Q4_N_FF_EXP,      u_base + Q4_N_FF_EXP)      : Q6_V_vzero();
    const HVX_Vector vm2 = (vr > 2u) ? q4_moe_swiglu_row_inplace_v81(g_base + 2u * Q4_N_FF_EXP, u_base + 2u * Q4_N_FF_EXP) : Q6_V_vzero();
    const HVX_Vector vm3 = (vr > 3u) ? q4_moe_swiglu_row_inplace_v81(g_base + 3u * Q4_N_FF_EXP, u_base + 3u * Q4_N_FF_EXP) : Q6_V_vzero();

    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vm1, vm0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vm3, vm2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));

    const HVX_Vector vmax4_sf  = Q6_V_lo_W(hvx_vec_f16_to_f32(m4));
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    const HVX_Vector vd4 = hvx_vec_mul_f32_f32(vmax4_sf, v_inv_127);
    hvx_vec_store_u(d_a_out, 4u * sizeof(float), vd4);

    const HVX_Vector v_inv4_sf = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(vmax4_sf, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax4_sf), v_127),
        Q6_V_vzero());
    const HVX_Vector max_f16   = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector v_inv4_cl = Q6_Vsf_vmin_VsfVsf(v_inv4_sf, max_f16);
    const HVX_Vector v_inv4_hf = hvx_vec_f32_to_f16(v_inv4_cl, v_inv4_cl);
    const HVX_Vector v_inv0    = hvx_vec_repl_f16(v_inv4_hf);
    const HVX_Vector v_inv1    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 2));
    const HVX_Vector v_inv2    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 4));
    const HVX_Vector v_inv3    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 6));

    const HVX_Vector * h0 = (const HVX_Vector *) g_base;
    const HVX_Vector * h1 = (vr > 1u) ? (const HVX_Vector *) (g_base + Q4_N_FF_EXP)      : h0;
    const HVX_Vector * h2 = (vr > 2u) ? (const HVX_Vector *) (g_base + 2u * Q4_N_FF_EXP) : h0;
    const HVX_Vector * h3 = (vr > 3u) ? (const HVX_Vector *) (g_base + 3u * Q4_N_FF_EXP) : h0;

    #pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < 8u; ++s) {
        const HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h0[s], v_inv0));
        const HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h1[s], v_inv1));
        const HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h2[s], v_inv2));
        const HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h3[s], v_inv3));
        pack_hf_quad_to_u8_sm_pair(tile_dst_base, s * 2u, rg, hf0, hf1, hf2, hf3);
    }
}

static void q4_moe_swiglu_quant_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_moe_swiglu_quant_ctx * st          = (const q4_moe_swiglu_quant_ctx *) data;
    const uint32_t                  total_quads = st->n_rt64 << 4;
    const uint32_t                  n_kt_dn     = Q4_N_FF_EXP >> 5; // 16
    const HVX_Vector                v_z         = Q6_V_vzero();
    const HVX_Vector                v_zp        = Q6_Vb_vsplat_R(0x80);

    for (uint32_t rg_tot = ith; rg_tot < total_quads; rg_tot += nth) {
        const uint32_t rt       = rg_tot >> 4;
        const uint32_t rg       = rg_tot & 15u;
        const uint32_t r0       = rg_tot << 2;
        uint8_t *      act_tile = st->vtcm_mid_w8 + (size_t) rt * n_kt_dn * HTP_MM_HMX_TILE_SIZE;

        if (r0 >= st->m_valid) {
            hvx_vec_store_u(st->vtcm_da_mid + r0, 4u * sizeof(float), v_z);
            for (uint32_t kt = 0u; kt < n_kt_dn; ++kt) {
                ((HVX_Vector *) (act_tile + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
            }
            continue;
        }
        const uint32_t vr = hex_smin(4u, st->m_valid - r0);
        q4_moe_swiglu_quant_quad_v81(
            act_tile,
            st->vtcm_da_mid + r0,
            st->vtcm_gate + (size_t) r0 * Q4_N_FF_EXP,
            st->vtcm_up   + (size_t) r0 * Q4_N_FF_EXP,
            rg, vr);
    }
}
#else
void q4_moe_prequant_x_w8a8(
        struct htp_context * ctx,
        uint64_t             x_f16_addr,
        uint64_t             x_u8_addr,
        float *              x_da_out,
        uint32_t             T) {
    (void) ctx; (void) x_f16_addr; (void) x_u8_addr; (void) x_da_out; (void) T;
}
#endif

int q4_moe_expert_vtcm_hmx_w8a8(
        struct htp_context * ctx,
        uint64_t             gate_addr,
        uint64_t             up_addr,
        uint64_t             down_addr,
        uint32_t             gate_type,
        uint32_t             up_type,
        uint32_t             down_type,
        uint64_t             x_in_addr,
        uint64_t             x_u8_addr,
        const float *        x_da,
        uint64_t             acc_f32_addr,
        const uint32_t *     tok_indices,
        const float *        tok_weights,
        uint32_t             M) {
    const uint32_t K_gu       = Q4_N_EMBD;   // 2048 -> 64 k-tiles, 1 group
    const uint32_t N_gu       = Q4_N_FF_EXP; // 512  -> 16 col-tiles
    const uint32_t K_dn       = Q4_N_FF_EXP; // 512  -> 16 k-tiles, 1 group
    const uint32_t N_dn       = Q4_N_EMBD;   // 2048 -> 64 col-tiles
    const uint32_t n_kt_gu    = K_gu >> 5;
    const uint32_t n_kt_dn    = K_dn >> 5;
    const uint32_t ct_step_gu = 8u;  // 2 steps per Gate/Up -> 4 continuous steps
    const uint32_t ct_step_dn = 16u; // 4 steps for Down

    const uint32_t gate_ts  = q4_type_get_tile_size((int) gate_type);
    const uint32_t gate_ats = q4_type_get_tile_padded_size((int) gate_type);
    const uint32_t up_ts    = q4_type_get_tile_size((int) up_type);
    const uint32_t up_ats   = q4_type_get_tile_padded_size((int) up_type);
    const uint32_t down_ts  = q4_type_get_tile_size((int) down_type);
    const uint32_t down_ats = q4_type_get_tile_padded_size((int) down_type);

    const size_t gu_wt_raw_b  = hex_align_up((size_t) ct_step_gu * n_kt_gu * hex_smax(gate_ats, up_ats), HTP_MM_HMX_TILE_SIZE);
    const size_t dn_wt_raw_b  = hex_align_up((size_t) ct_step_dn * n_kt_dn * down_ats, HTP_MM_HMX_TILE_SIZE);
    const size_t wt_raw_bytes = hex_smax(gu_wt_raw_b, dn_wt_raw_b);

    const size_t gu_w_tiles_b  = hex_align_up((size_t) (ct_step_gu << 5) * K_gu, 256u);
    const size_t gu_w_bias_b   = hex_align_up((size_t) ct_step_gu * 512u, 256u);
    const size_t gu_w_scales_b = hex_align_up((size_t) (ct_step_gu << 5) * sizeof(float), 256u);
    const size_t gu_wt_resc_b  = hex_align_up(gu_w_tiles_b + gu_w_bias_b + gu_w_scales_b, HTP_MM_HMX_TILE_SIZE);

    const size_t dn_w_tiles_b  = hex_align_up((size_t) (ct_step_dn << 5) * K_dn, 256u);
    const size_t dn_w_bias_b   = hex_align_up((size_t) ct_step_dn * 512u, 256u);
    const size_t dn_w_scales_b = hex_align_up((size_t) (ct_step_dn << 5) * sizeof(float), 256u);
    const size_t dn_wt_resc_b  = hex_align_up(dn_w_tiles_b + dn_w_bias_b + dn_w_scales_b, HTP_MM_HMX_TILE_SIZE);
    const size_t wt_res_bytes  = hex_smax(gu_wt_resc_b, dn_wt_resc_b);

    const size_t x_raw_bytes = 64u * (size_t) K_gu * sizeof(__fp16);
    const size_t acc_work_b  = (size_t) Q4_N_WORKERS * 2u * (Q4_N_EMBD * sizeof(float));

    uint32_t r64_chunk = hex_smin((M + 63u) >> 6, 16u);
    size_t   fixed_b   = 0u;
    size_t   out_t_b   = 0u;
    while (r64_chunk > 0u) {
        const uint32_t mc     = r64_chunk << 6;
        const size_t   x_w8_b = (size_t) r64_chunk * n_kt_gu * HTP_MM_HMX_TILE_SIZE;
        const size_t   da_x_b = hex_align_up((size_t) mc * sizeof(float), 256u);
        const size_t   g_b    = hex_align_up((size_t) mc * N_gu * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
        const size_t   u_b    = hex_align_up((size_t) mc * N_gu * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
        const size_t   m_w8_b = (size_t) r64_chunk * n_kt_dn * HTP_MM_HMX_TILE_SIZE;
        const size_t   da_m_b = hex_align_up((size_t) mc * sizeof(float), HTP_MM_HMX_TILE_SIZE);
        const size_t   d_b    = hex_align_up((size_t) mc * N_dn * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
        fixed_b = hex_align_up(x_w8_b + da_x_b, HTP_MM_HMX_TILE_SIZE) + g_b + u_b + m_w8_b + da_m_b + d_b;
        out_t_b = (size_t) r64_chunk * ct_step_dn * 2u * HTP_MM_HMX_TILE_SIZE;
        const size_t work_b = 2u * (wt_res_bytes + wt_raw_bytes + out_t_b);
        if (fixed_b + hex_smax(work_b, hex_smax(x_raw_bytes, acc_work_b)) <= ctx->vtcm_size) {
            break;
        }
        --r64_chunk;
    }
    if (r64_chunk == 0u) {
        return -1;
    }

    const uint32_t m_chunk = r64_chunk << 6;
    size_t         cur     = 0u;
    uint8_t *      vtcm_x_w8     = ctx->vtcm_base + cur; cur += (size_t) r64_chunk * n_kt_gu * HTP_MM_HMX_TILE_SIZE;
    float *        vtcm_da_x     = (float *) (ctx->vtcm_base + cur); cur = hex_align_up(cur + hex_align_up((size_t) m_chunk * sizeof(float), 256u), HTP_MM_HMX_TILE_SIZE);
    __fp16 *       vtcm_gate_f16 = (__fp16 *) (ctx->vtcm_base + cur); cur += hex_align_up((size_t) m_chunk * N_gu * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    __fp16 *       vtcm_up_f16   = (__fp16 *) (ctx->vtcm_base + cur); cur += hex_align_up((size_t) m_chunk * N_gu * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    uint8_t *      vtcm_mid_w8   = ctx->vtcm_base + cur; cur += (size_t) r64_chunk * n_kt_dn * HTP_MM_HMX_TILE_SIZE;
    float *        vtcm_da_mid   = (float *) (ctx->vtcm_base + cur); cur += hex_align_up((size_t) m_chunk * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    __fp16 *       vtcm_down_f16 = (__fp16 *) (ctx->vtcm_base + cur); cur += hex_align_up((size_t) m_chunk * N_dn * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    uint8_t * work_base      = ctx->vtcm_base + cur;
    __fp16 *  vtcm_x_raw     = (__fp16 *) work_base;
    uint8_t * vtcm_wt_res[2] = { work_base, work_base + wt_res_bytes };
    uint8_t * vtcm_wt_raw[2] = { work_base + 2u * wt_res_bytes, work_base + 2u * wt_res_bytes + wt_raw_bytes };
    uint8_t * vtcm_out_t[2]  = { work_base + 2u * (wt_res_bytes + wt_raw_bytes), work_base + 2u * (wt_res_bytes + wt_raw_bytes) + out_t_b };

    const struct fastdiv_values div_1      = init_fastdiv_values(1u);
    const size_t                emb_row    = K_gu * sizeof(__fp16);
    const size_t                gu_bias_o  = gu_w_tiles_b;
    const size_t                gu_scale_o = gu_w_tiles_b + gu_w_bias_b;
    const size_t                dn_bias_o  = dn_w_tiles_b;
    const size_t                dn_scale_o = dn_w_tiles_b + dn_w_bias_b;
    dma_queue *                 dq         = ctx->dma[0];

    const uint64_t gu_srcs[4] = {
        gate_addr,
        gate_addr + (uint64_t) ct_step_gu * n_kt_gu * gate_ts,
        up_addr,
        up_addr   + (uint64_t) ct_step_gu * n_kt_gu * up_ts,
    };
    const uint32_t gu_types[4] = { gate_type, gate_type, up_type, up_type };
    const uint32_t gu_ts[4]    = { gate_ts,   gate_ts,   up_ts,   up_ts   };
    const uint32_t gu_ats[4]   = { gate_ats,  gate_ats,  up_ats,  up_ats  };
    __fp16 *       gu_dsts[4]  = {
        vtcm_gate_f16,
        vtcm_gate_f16 + (ct_step_gu << 5),
        vtcm_up_f16,
        vtcm_up_f16   + (ct_step_gu << 5),
    };

    for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
        const uint32_t m_valid = hex_smin(m_chunk, M - m0);
        const uint32_t n_rt64  = (m_valid + 63u) >> 6;
        const uint32_t mc_pad  = n_rt64 << 6;

        // 1. Gather (or contiguous DMA when tok_indices == NULL) x_in rows into VTCM and pack/quantize;
        //    on the final rt strip, queue Gate[0..7] prefetch onto dq before popping gather so it overlaps HVX pack/quant.
#if __HVX_ARCH__ >= 81
        if (x_u8_addr != 0u && x_da != NULL && tok_indices != NULL) {
            uint8_t * vtcm_x_u8 = (uint8_t *) work_base;
            for (uint32_t rt = 0u; rt < n_rt64; ++rt) {
                const uint32_t r_off = rt << 6;
                const uint32_t r_cnt = hex_smin(64u, m_valid - r_off);
                float da_l1[64] __attribute__((aligned(128)));
                for (uint32_t r = 0u; r < r_cnt; ++r) {
                    const uint32_t tok = tok_indices[m0 + r_off + r];
                    da_l1[r] = x_da[tok];
                    dma_queue_push(dq,
                                   dma_make_data(vtcm_x_u8 + (size_t) r * K_gu,
                                                 x_u8_addr + (uint64_t) tok * K_gu),
                                   K_gu, K_gu, K_gu, 1u);
                }
                if (rt + 1u == n_rt64) {
                    dma_queue_push(dq, dma_make_data(vtcm_wt_raw[0], gu_srcs[0]),
                                   gu_ats[0], gu_ts[0], gu_ts[0], ct_step_gu * n_kt_gu);
                }
                for (uint32_t r = r_cnt; r < 64u; ++r) {
                    da_l1[r] = 0.0f;
                }
                hvx_vmem(vtcm_da_x + r_off)       = hvx_vmem(da_l1);
                hvx_vmem(vtcm_da_x + r_off + 32u) = hvx_vmem(da_l1 + 32u);
                for (uint32_t r = 0u; r < r_cnt; ++r) {
                    dma_queue_pop(dq);
                }

                q4_w8a8_pack_u8_ctx pst = {
                    .vtcm_act = vtcm_x_w8,
                    .src_u8   = vtcm_x_u8,
                    .m_valid  = r_cnt,
                    .rt_idx   = rt,
                };
                q4_spmd_dispatch(ctx->spmd, q4_w8a8_pack_u8_act_worker, &pst, Q4_N_HVX);
            }
        } else
#endif
        {
            for (uint32_t rt = 0u; rt < n_rt64; ++rt) {
                const uint32_t r_off = rt << 6;
                const uint32_t r_cnt = hex_smin(64u, m_valid - r_off);
                uint32_t n_pops = 0u;
                if (tok_indices == NULL) {
                    const size_t nb = (size_t) r_cnt * emb_row;
                    dma_queue_push(dq, dma_make_data(vtcm_x_raw, x_in_addr + (uint64_t) (m0 + r_off) * emb_row),
                                   nb, nb, nb, 1u);
                    n_pops = 1u;
                } else {
                    for (uint32_t r = 0u; r < r_cnt; ++r) {
                        dma_queue_push(dq,
                                       dma_make_data(vtcm_x_raw + (size_t) r * K_gu,
                                                     x_in_addr + (uint64_t) tok_indices[m0 + r_off + r] * emb_row),
                                       emb_row, emb_row, emb_row, 1u);
                    }
                    n_pops = r_cnt;
                }
                if (rt + 1u == n_rt64) {
                    dma_queue_push(dq, dma_make_data(vtcm_wt_raw[0], gu_srcs[0]),
                                   gu_ats[0], gu_ts[0], gu_ts[0], ct_step_gu * n_kt_gu);
                }
                for (uint32_t p = 0u; p < n_pops; ++p) {
                    dma_queue_pop(dq);
                }
                q4_hmx_quant_act_w8a8(ctx, vtcm_x_w8, vtcm_da_x, vtcm_x_raw, r_cnt, mc_pad, rt, K_gu, 1u);
            }
        }

        // 2. Continuous 4-step pipeline: Gate[0..7], Gate[8..15], Up[0..7], Up[8..15]
        q4_hmx_job_t jobs[2];
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t slot      = s & 1u;
            const uint32_t next_slot = slot ^ 1u;

            dma_queue_pop(dq);
            if (s + 1u < 4u) {
                dma_queue_push(dq, dma_make_data(vtcm_wt_raw[next_slot], gu_srcs[s + 1u]),
                               gu_ats[s + 1u], gu_ts[s + 1u], gu_ts[s + 1u], ct_step_gu * n_kt_gu);
            } else {
                // Prefetch Down[0..15] into vtcm_wt_raw[0] while HMX runs Up[8..15]
                dma_queue_push(dq, dma_make_data(vtcm_wt_raw[next_slot], down_addr),
                               down_ats, down_ts, down_ts, ct_step_dn * n_kt_dn);
            }

            q4_hmx_rescale_int_weight_chunk(
                ctx, vtcm_wt_res[slot], gu_bias_o, gu_scale_o, vtcm_wt_raw[slot],
                ct_step_gu << 5, K_gu, 1u, &div_1, gu_ats[s], (int) gu_types[s]);

            if (s > 0u) {
                hmx_queue_flush(ctx->hmx_queue);
            }

            q4_hmx_submit_matmul_w8a8(ctx, &jobs[slot], vtcm_out_t[slot], vtcm_x_w8, vtcm_wt_res[slot],
                                      gu_bias_o, n_rt64, ct_step_gu, n_kt_gu, 1u);

            if (s > 0u) {
                const uint32_t prev_slot = (s - 1u) & 1u;
                q4_hmx_unpack_out_w8a8_strided(
                    ctx, (uint8_t *) gu_dsts[s - 1u], vtcm_out_t[prev_slot], vtcm_da_x,
                    (const float *) (vtcm_wt_res[prev_slot] + gu_scale_o),
                    m_valid, n_rt64, mc_pad, ct_step_gu, 1u, ct_step_gu << 5, N_gu, false);
            }
        }

        // Overlap Down[0..15] rescale (into free vtcm_wt_res[0]) + Down[16..31] DMA with HMX(Up[8..15])
        dma_queue_pop(dq);
        dma_queue_push(dq, dma_make_data(vtcm_wt_raw[1], down_addr + (uint64_t) ct_step_dn * n_kt_dn * down_ts),
                       down_ats, down_ts, down_ts, ct_step_dn * n_kt_dn);
        q4_hmx_rescale_int_weight_chunk(
            ctx, vtcm_wt_res[0], dn_bias_o, dn_scale_o, vtcm_wt_raw[0],
            ct_step_dn << 5, K_dn, 1u, &div_1, down_ats, (int) down_type);

        hmx_queue_flush(ctx->hmx_queue);
        q4_hmx_unpack_out_w8a8_strided(
            ctx, (uint8_t *) gu_dsts[3], vtcm_out_t[1], vtcm_da_x,
            (const float *) (vtcm_wt_res[1] + gu_scale_o),
            m_valid, n_rt64, mc_pad, ct_step_gu, 1u, ct_step_gu << 5, N_gu, false);

        // 3. Fused in-VTCM SwiGLU + W8A8 activation quantize for Down
#if __HVX_ARCH__ >= 81
        {
            q4_moe_swiglu_quant_ctx sqst = {
                .vtcm_gate   = vtcm_gate_f16,
                .vtcm_up     = vtcm_up_f16,
                .vtcm_mid_w8 = vtcm_mid_w8,
                .vtcm_da_mid = vtcm_da_mid,
                .m_valid     = m_valid,
                .n_rt64      = n_rt64,
            };
            q4_spmd_dispatch(ctx->spmd, q4_moe_swiglu_quant_worker, &sqst, Q4_N_HVX);
        }
#else
        q4_moe_swiglu_vtcm(ctx, vtcm_gate_f16, vtcm_up_f16, m_valid, N_gu);
        for (uint32_t rt = 0u; rt < n_rt64; ++rt) {
            const uint32_t r_off = rt << 6;
            const uint32_t r_cnt = hex_smin(64u, m_valid - r_off);
            q4_hmx_quant_act_w8a8(ctx, vtcm_mid_w8, vtcm_da_mid,
                                  vtcm_gate_f16 + (size_t) r_off * K_dn, r_cnt, mc_pad, rt, K_dn, 1u);
        }
#endif

        // 4. Continuous 4-step pipeline for Down (step 0 already rescaled in vtcm_wt_res[0], step 1 prefetched in vtcm_wt_raw[1])
        q4_hmx_submit_matmul_w8a8(ctx, &jobs[0], vtcm_out_t[0], vtcm_mid_w8, vtcm_wt_res[0],
                                  dn_bias_o, n_rt64, ct_step_dn, n_kt_dn, 1u);

        for (uint32_t s = 1u; s < 4u; ++s) {
            const uint32_t slot      = s & 1u;
            const uint32_t next_slot = slot ^ 1u;
            const uint32_t prev_slot = (s - 1u) & 1u;

            dma_queue_pop(dq);
            if (s + 1u < 4u) {
                const uint64_t nw_src = down_addr + (uint64_t) ((s + 1u) * ct_step_dn) * n_kt_dn * down_ts;
                dma_queue_push(dq, dma_make_data(vtcm_wt_raw[next_slot], nw_src),
                               down_ats, down_ts, down_ts, ct_step_dn * n_kt_dn);
            }

            q4_hmx_rescale_int_weight_chunk(
                ctx, vtcm_wt_res[slot], dn_bias_o, dn_scale_o, vtcm_wt_raw[slot],
                ct_step_dn << 5, K_dn, 1u, &div_1, down_ats, (int) down_type);

            hmx_queue_flush(ctx->hmx_queue);

            q4_hmx_submit_matmul_w8a8(ctx, &jobs[slot], vtcm_out_t[slot], vtcm_mid_w8, vtcm_wt_res[slot],
                                      dn_bias_o, n_rt64, ct_step_dn, n_kt_dn, 1u);

            __fp16 * dst_ptr = vtcm_down_f16 + ((s - 1u) * ct_step_dn << 5);
            q4_hmx_unpack_out_w8a8_strided(
                ctx, (uint8_t *) dst_ptr, vtcm_out_t[prev_slot], vtcm_da_mid,
                (const float *) (vtcm_wt_res[prev_slot] + dn_scale_o),
                m_valid, n_rt64, mc_pad, ct_step_dn, 1u, ct_step_dn << 5, N_dn, false);
        }

        hmx_queue_flush(ctx->hmx_queue);
        q4_hmx_unpack_out_w8a8_strided(
            ctx, (uint8_t *) (vtcm_down_f16 + (3u * ct_step_dn << 5)), vtcm_out_t[1], vtcm_da_mid,
            (const float *) (vtcm_wt_res[1] + dn_scale_o),
            m_valid, n_rt64, mc_pad, ct_step_dn, 1u, ct_step_dn << 5, N_dn, false);

        // 5. Weighted scatter-accumulate (or contiguous init when tok_indices == NULL) directly from VTCM
        const uint64_t dst_acc = (tok_indices == NULL)
            ? (acc_f32_addr + (uint64_t) m0 * Q4_N_EMBD * sizeof(float))
            : acc_f32_addr;
        q4_moe_accum_rows_vtcm(ctx, dst_acc, vtcm_down_f16, work_base,
                               tok_indices ? (tok_indices + m0) : NULL, tok_weights + m0, m_valid);
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Public unified linear dispatch
// ---------------------------------------------------------------------------

int q4_linear_f16(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint32_t             w_flags,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             N,
        bool                 dst_is_f32,
        bool                 use_fp16_hmx) {
    if (T == 0u || K == 0u || N == 0u) {
        return HTP_STATUS_OK;
    }

    if ((w_flags & Q4_BUF_TILED) == 0u) {
        return q4_linear_dense(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    if (T <= 4u || !ctx->hmx_enabled || K < 64u || (K & 63u) != 0u) {
        return q4_linear_hvx_tiled(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    if (!use_fp16_hmx && q4_is_int_hmx_weight_type((int) w_type)) {
        return q4_linear_hmx_w8a8(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
    }

    return q4_linear_hmx_fp16(ctx, x_ddr_f16, w_addr, w_type, dst_ddr, T, K, N, dst_is_f32);
}

int q4_linear_f16_slice(
        struct htp_context * ctx,
        uint64_t             x_ddr_f16,
        uint64_t             w_addr,
        uint32_t             w_type,
        uint32_t             w_flags,
        uint64_t             dst_ddr,
        uint32_t             T,
        uint32_t             K,
        uint32_t             n_start,
        uint32_t             n_count,
        bool                 dst_is_f32,
        bool                 use_fp16_hmx) {
    if (T == 0u || K == 0u || n_count == 0u) {
        return HTP_STATUS_OK;
    }

    uint64_t w_slice = w_addr;
    if ((w_flags & Q4_BUF_TILED) != 0u) {
        if ((n_start & 31u) != 0u) {
            return HTP_STATUS_INVAL_PARAMS;
        }
        const uint64_t ct_bytes = (uint64_t) (K >> 5) * q4_type_get_tile_size((int) w_type);
        w_slice = w_addr + (uint64_t) (n_start >> 5) * ct_bytes;
    } else if (n_start > 0u) {
        const uint32_t row_bytes = q35_type_get_row_size((int) w_type, K);
        if (row_bytes == 0u) {
            return HTP_STATUS_NO_SUPPORT;
        }
        w_slice = w_addr + (uint64_t) n_start * row_bytes;
    }

    return q4_linear_f16(ctx, x_ddr_f16, w_slice, w_type, w_flags, dst_ddr, T, K, n_count, dst_is_f32, use_fp16_hmx);
}

int q4_linear_desc_sharded(
        struct htp_context * ctx,
        const uint64_t *     weights_addrs,
        const q4_wt_desc *   desc,
        uint64_t             x_addr,
        uint64_t             dst_addr,
        uint32_t             T,
        bool                 dst_is_f32,
        bool                 use_fp16_hmx,
        uint64_t             comm_addr,
        uint64_t             comm_slot_bytes,
        uint32_t             n_npu,
        uint32_t             rank,
        uint32_t *           comm_seq) {
    if (n_npu <= 1u || comm_addr == 0u || (desc->flags & Q4_BUF_TILED) == 0u || (desc->ne1 % (n_npu * 32u)) != 0u) {
        return q4_linear_desc(ctx, weights_addrs, desc, x_addr, dst_addr, T, dst_is_f32, use_fp16_hmx);
    }

    const uint32_t n_count = desc->ne1 / n_npu;
    const uint32_t n_start = rank * n_count;
    const int      rc      = q4_linear_f16_slice(
        ctx, x_addr, weights_addrs[desc->slab_idx] + desc->off,
        desc->type, desc->flags, dst_addr, T, desc->ne0, n_start, n_count,
        dst_is_f32, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    const uint32_t elem_b = dst_is_f32 ? (uint32_t) sizeof(float) : (uint32_t) sizeof(__fp16);
    return q4_comm_allgather_rows(
        ctx, comm_addr, comm_slot_bytes, n_npu, rank, comm_seq,
        dst_addr, T, desc->ne1 * elem_b, n_start * elem_b, n_count * elem_b);
}

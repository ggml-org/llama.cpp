#include "matmul-hmx-w8a8.h"
#include "hmx-mm-w8a8-kernels.h"

// --- W8A8 HMX Threaded Helpers ---

static void hmx_w8a8_rescale_weight_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    int_weight_rescale_state_t * state = (int_weight_rescale_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    const uint32_t n_tasks     = state->n_tasks;
    const uint32_t n_tot_units = state->n_tot_units;
    const uint32_t n_groups    = state->n_groups;
    const uint32_t n_col_tiles = state->n_col_tiles;
    if (n_groups > 1u && state->tail_tiles < HTP_MM_HMX_W8A8_KGROUP_TILES && n_tot_units > n_tasks) {
        // Assign shorter tail superblocks first in strided order so threads with an extra unit get a tail unit.
        const uint32_t n_groups_m1 = n_groups - 1u;
        for (uint32_t idx = i; idx < n_tot_units; idx += n) {
            uint32_t ct, g;
            if (idx < n_col_tiles) {
                ct = idx;
                g  = n_groups_m1;
            } else {
                const uint32_t j = idx - n_col_tiles;
                ct = fastdiv(j, &state->n_groups_m1_div);
                g  = j - ct * n_groups_m1;
            }
            rescale_int_weight_unit(state, ct, g, ct * n_groups + g);
        }
    } else {
        const uint32_t base = state->n_units_base;
        const uint32_t rem  = state->n_units_rem;
        for (unsigned int task_id = i; task_id < n_tasks; task_id += n) {
            const uint32_t start = task_id * base + (task_id < rem ? task_id : rem);
            const uint32_t count = base + (task_id < rem ? 1u : 0u);
            rescale_int_weight_to_int8_task(state, start, start + count);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

typedef struct {
    void *                        vtcm_weight_buf;
    size_t                        weight_bias_offset;
    float *                       dst_scales;
    const void *                  src_raw;
    uint32_t                      n_cols;
    uint32_t                      k_block;
    uint32_t                      n_groups;
    const struct fastdiv_values * n_groups_div;
    uint32_t                      aligned_tile_size;
    int32_t                       weight_type;
    const float *                 w_scale;
    uint32_t                      w_scale_ct_stride;
} hmx_w8a8_rescale_weight_params_t;

static void hmx_w8a8_rescale_weight_chunk(
        struct htp_ops_context * octx,
        const hmx_w8a8_rescale_weight_params_t * p) {
    const uint32_t n_hvx       = octx->n_hvx;
    const uint32_t n_col_tiles = (uint32_t) hmx_ceil_div(p->n_cols, 32);
    const uint32_t n_k_tiles   = p->k_block >> 5;
    const uint32_t tail_tiles  = n_k_tiles - (p->n_groups - 1u) * HTP_MM_HMX_W8A8_KGROUP_TILES;
    const uint32_t n_tot_units = n_col_tiles * p->n_groups;
    if (n_tot_units == 0) {
        return;
    }

    const uint32_t n_tasks      = hex_smin(n_tot_units, n_hvx);
    const uint32_t n_units_base = (n_tasks <= 1u) ? n_tot_units
                                : ((n_tasks == n_hvx) ? fastdiv(n_tot_units, &octx->n_hvx_div) : 1u);
    const uint32_t n_units_rem  = n_tot_units - n_units_base * n_tasks;

    const bool use_fwht = (((const struct htp_mm_kernel_params *) octx->kernel_params)->flags & HTP_MM_FLAG_FWHT) != 0;
    int_weight_rescale_state_t state;
    resolve_int_weight_rescale_fns(p->weight_type, use_fwht, &state.rescale_2k_fn, &state.rescale_tail_fn);
    state.dst_wt_base       = (uint8_t *) p->vtcm_weight_buf;
    state.dst_bias_base     = (uint8_t *) p->vtcm_weight_buf + p->weight_bias_offset;
    state.dst_scales_base   = p->dst_scales;
    state.w_scale           = p->w_scale;
    state.w_scale_ct_stride = p->w_scale_ct_stride;
    state.src_raw           = (const uint8_t *) p->src_raw;
    state.n_col_tiles       = n_col_tiles;
    state.n_k_tiles         = n_k_tiles;
    state.n_groups          = p->n_groups;
    state.tail_tiles        = tail_tiles;
    state.aligned_tile_size = p->aligned_tile_size;
    state.raw_shift         = (p->weight_type == HTP_TYPE_Q1_0) ? 2u
                            : ((p->weight_type == HTP_TYPE_Q2_0) ? 1u : 0u);
    state.n_tot_units       = n_tot_units;
    state.n_units_base      = n_units_base;
    state.n_units_rem       = n_units_rem;
    state.n_tasks           = n_tasks;
    state.n_groups_div      = *p->n_groups_div;
    state.n_groups_m1_div   = (p->n_groups > 1u) ? init_fastdiv_values(p->n_groups - 1u) : (struct fastdiv_values){0, 0};

    work_queue_run(octx->ctx->hvx_queue, hmx_w8a8_rescale_weight_worker, &state, (int) state.n_tasks);
}

typedef void (*hmx_w8a8_act_transfer_fn_t)(
        dma_queue * dma_q,
        uint8_t * restrict vtcm_act_dst,
        float * restrict vtcm_act_scales,
        dma_addr_t act_dma_addr,
        uint32_t row_start,
        uint32_t row_end,
        uint32_t n_rows,
        uint32_t mc_pad,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_valid,
        uint32_t n_groups,
        uint8_t * act_spad,
        size_t scratch_bytes_per_hvx,
        bool use_fwht,
        const float * vtcm_norm,
        float norm_eps,
        struct htp_thread_trace * tr);

typedef struct {
    hmx_w8a8_act_transfer_fn_t transfer_fn;
    uint8_t *                  vtcm_act_dst;
    float *                    vtcm_act_scales;
    dma_addr_t                 act_dma_addr;
    dma_addr_t                 gate_dma_addr;
    size_t                     gate_row_bytes;
    uint32_t                   gate_elem_size;
    uint32_t                   norm_group_size;
    uint8_t                    norm_glu_op;
    float *                    vtcm_f32_act;
    const float *              vtcm_norm;
    float                      norm_eps;
    uint32_t                   n_tasks;
    uint32_t                   n_rows;
    uint32_t                   mc_pad;
    uint32_t                   n_rows_per_task;
    uint32_t                   k_block;
    uint32_t                   k_stride;
    uint32_t                   k_valid;
    uint32_t                   n_groups;
    size_t                     vtcm_f32_act_bytes_per_hvx;
    bool                       use_fwht;
} hmx_w8a8_act_state_t;

#define DEFINE_HMX_W8A8_TRANSFER_ACT(SFX, ACT_T)                                                               \
static void hmx_w8a8_transfer_act_##SFX(                                                                       \
        dma_queue * dma_q,                                                                                     \
        uint8_t * restrict vtcm_act_dst,                                                                       \
        float * restrict vtcm_act_scales,                                                                      \
        dma_addr_t act_dma_addr,                                                                               \
        uint32_t row_start,                                                                                    \
        uint32_t row_end,                                                                                      \
        uint32_t n_rows,                                                                                       \
        uint32_t mc_pad,                                                                                       \
        uint32_t k_block,                                                                                      \
        uint32_t k_stride,                                                                                     \
        uint32_t k_valid,                                                                                      \
        uint32_t n_groups,                                                                                     \
        uint8_t * act_spad,                                                                                    \
        size_t scratch_bytes_per_hvx,                                                                          \
        bool use_fwht,                                                                                         \
        const float * vtcm_norm,                                                                               \
        float norm_eps,                                                                                        \
        struct htp_thread_trace * tr) {                                                                        \
    const uint32_t step_rows     = 4u;                                                                         \
    const size_t   row_bytes     = (size_t) k_block * sizeof(ACT_T);                                           \
    const size_t   src_row_bytes = (size_t) k_stride * sizeof(ACT_T);                                          \
    const size_t   width_bytes   = (size_t) k_valid * sizeof(ACT_T);                                           \
    const bool     double_buf    = (scratch_bytes_per_hvx >= 2 * step_rows * row_bytes);                       \
    const uint32_t n_k_tiles     = k_block >> 5;                                                               \
    if (double_buf) {                                                                                          \
        if (row_start < row_end && row_start < n_rows) {                                                       \
            uint32_t nrows_to_fetch = hex_smin(n_rows - row_start, step_rows);                                 \
            dma_queue_push(dma_q, dma_make_data(act_spad, act_dma_addr + (size_t) row_start * src_row_bytes),  \
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);                             \
        }                                                                                                      \
        if (row_start + step_rows < row_end && row_start + step_rows < n_rows) {                               \
            uint32_t next_r = row_start + step_rows;                                                           \
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, step_rows);                                    \
            uint8_t * next_buf = act_spad + step_rows * row_bytes;                                             \
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * src_row_bytes),     \
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);                             \
        }                                                                                                      \
    }                                                                                                          \
    for (uint32_t r = row_start; r < row_end; r += step_rows) {                                                \
        uint8_t * curr_buf = act_spad;                                                                         \
        if (r < n_rows) {                                                                                      \
            if (double_buf) {                                                                                  \
                curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;                                               \
            } else {                                                                                           \
                uint32_t nrows_to_fetch = hex_smin(n_rows - r, step_rows);                                     \
                dma_queue_push(dma_q, dma_make_data(act_spad, act_dma_addr + (size_t) r * src_row_bytes),      \
                               row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);                         \
                curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;                                               \
            }                                                                                                  \
        }                                                                                                      \
        const uint32_t valid_rows = (r < n_rows) ? hex_smin(n_rows - r, step_rows) : 0u;                       \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);                                               \
        if (vtcm_norm != NULL && valid_rows > 0) {                                                             \
            hvx_rms_norm_mul_rows_##SFX(curr_buf, row_bytes, valid_rows, k_valid, vtcm_norm, norm_eps);        \
        }                                                                                                      \
        quantize_act_step_rows_##SFX##_w8a8(                                                                   \
            vtcm_act_dst, vtcm_act_scales, curr_buf, row_bytes,                                                \
            r, valid_rows, mc_pad, n_k_tiles, n_groups, k_valid, use_fwht);                                    \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);                                                \
        if (double_buf) {                                                                                      \
            uint32_t next_r = r + 2 * step_rows;                                                               \
            if (next_r < row_end && next_r < n_rows) {                                                         \
                uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, step_rows);                                \
                dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes), \
                               row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);                         \
            }                                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
}

DEFINE_HMX_W8A8_TRANSFER_ACT(f16, __fp16)
DEFINE_HMX_W8A8_TRANSFER_ACT(f32, float)

#define DEFINE_HMX_W8A8_TRANSFER_ACT_NORM_GLU(SFX, ACT_T)                                                                \
static void hmx_w8a8_transfer_act_norm_glu_##SFX(                                                                        \
        dma_queue * dma_q,                                                                                               \
        const hmx_w8a8_act_state_t * st,                                                                                 \
        uint32_t row_start,                                                                                              \
        uint32_t row_end,                                                                                                \
        uint8_t * act_spad,                                                                                              \
        struct htp_thread_trace * tr) {                                                                                  \
    const uint32_t step_rows        = 4u;                                                                                \
    const uint32_t n_rows           = st->n_rows;                                                                        \
    const uint32_t mc_pad           = st->mc_pad;                                                                        \
    const uint32_t k_block          = st->k_block;                                                                       \
    const uint32_t k_stride         = st->k_stride;                                                                      \
    const uint32_t k_valid          = st->k_valid;                                                                       \
    const uint32_t n_groups         = st->n_groups;                                                                      \
    const uint32_t n_k_tiles        = k_block >> 5;                                                                      \
    const size_t   row_bytes        = (size_t) k_block * sizeof(ACT_T);                                                  \
    const size_t   src_row_bytes    = (size_t) k_stride * sizeof(ACT_T);                                                 \
    const size_t   width_bytes      = (size_t) k_valid * sizeof(ACT_T);                                                  \
    const size_t   gate_esize       = st->gate_elem_size;                                                                \
    const size_t   gate_row_vtcm    = (size_t) k_block * gate_esize;                                                     \
    const size_t   gate_src_stride  = st->gate_row_bytes;                                                                \
    const size_t   gate_width_bytes = (size_t) k_valid * gate_esize;                                                     \
    const size_t   slot_bytes       = (size_t) step_rows * (row_bytes + gate_row_vtcm);                                  \
    const bool     double_buf       = (st->vtcm_f32_act_bytes_per_hvx >= 2u * slot_bytes);                               \
    const bool     gate_is_f16      = (gate_esize == sizeof(__fp16));                                                    \
    uint8_t *      act_slot0        = act_spad;                                                                          \
    uint8_t *      gate_slot0       = act_spad + step_rows * row_bytes;                                                  \
    uint8_t *      act_slot1        = act_spad + slot_bytes;                                                             \
    uint8_t *      gate_slot1       = act_slot1 + step_rows * row_bytes;                                                 \
    if (double_buf) {                                                                                                    \
        if (row_start < row_end && row_start < n_rows) {                                                                 \
            uint32_t nf = hex_smin(n_rows - row_start, step_rows);                                                       \
            dma_queue_push(dma_q, dma_make_data(act_slot0, st->act_dma_addr + (size_t) row_start * src_row_bytes),       \
                           row_bytes, src_row_bytes, width_bytes, nf);                                                   \
            dma_queue_push(dma_q, dma_make_data(gate_slot0, st->gate_dma_addr + (size_t) row_start * gate_src_stride),   \
                           gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                        \
        }                                                                                                                \
        if (row_start + step_rows < row_end && row_start + step_rows < n_rows) {                                         \
            uint32_t next_r = row_start + step_rows;                                                                     \
            uint32_t nf     = hex_smin(n_rows - next_r, step_rows);                                                      \
            dma_queue_push(dma_q, dma_make_data(act_slot1, st->act_dma_addr + (size_t) next_r * src_row_bytes),          \
                           row_bytes, src_row_bytes, width_bytes, nf);                                                   \
            dma_queue_push(dma_q, dma_make_data(gate_slot1, st->gate_dma_addr + (size_t) next_r * gate_src_stride),      \
                           gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                        \
        }                                                                                                                \
    }                                                                                                                    \
    for (uint32_t r = row_start; r < row_end; r += step_rows) {                                                          \
        uint8_t * curr_buf  = act_slot0;                                                                                 \
        uint8_t * curr_gate = gate_slot0;                                                                                \
        if (r < n_rows) {                                                                                                \
            if (double_buf) {                                                                                            \
                curr_buf  = (uint8_t *) dma_queue_pop(dma_q).dst;                                                        \
                curr_gate = (uint8_t *) dma_queue_pop(dma_q).dst;                                                        \
            } else {                                                                                                     \
                uint32_t nf = hex_smin(n_rows - r, step_rows);                                                           \
                dma_queue_push(dma_q, dma_make_data(act_slot0, st->act_dma_addr + (size_t) r * src_row_bytes),           \
                               row_bytes, src_row_bytes, width_bytes, nf);                                               \
                dma_queue_push(dma_q, dma_make_data(gate_slot0, st->gate_dma_addr + (size_t) r * gate_src_stride),       \
                               gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                    \
                curr_buf  = (uint8_t *) dma_queue_pop(dma_q).dst;                                                        \
                curr_gate = (uint8_t *) dma_queue_pop(dma_q).dst;                                                        \
            }                                                                                                            \
        }                                                                                                                \
        const uint32_t valid_rows = (r < n_rows) ? hex_smin(n_rows - r, step_rows) : 0u;                                 \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);                                                         \
        if (valid_rows > 0u) {                                                                                           \
            hvx_rms_norm_mul_glu_rows_##SFX(                                                                             \
                curr_buf, row_bytes, curr_gate, gate_row_vtcm,                                                           \
                valid_rows, k_valid, st->norm_group_size,                                                                \
                st->vtcm_norm, st->norm_eps, st->norm_glu_op, gate_is_f16);                                              \
        }                                                                                                                \
        quantize_act_step_rows_##SFX##_w8a8(                                                                             \
            st->vtcm_act_dst, st->vtcm_act_scales, curr_buf, row_bytes,                                                  \
            r, valid_rows, mc_pad, n_k_tiles, n_groups, k_valid, st->use_fwht);                                          \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);                                                          \
        if (double_buf) {                                                                                                \
            uint32_t next_r = r + 2u * step_rows;                                                                        \
            if (next_r < row_end && next_r < n_rows) {                                                                   \
                uint32_t nf = hex_smin(n_rows - next_r, step_rows);                                                      \
                dma_queue_push(dma_q, dma_make_data(curr_buf, st->act_dma_addr + (size_t) next_r * src_row_bytes),       \
                               row_bytes, src_row_bytes, width_bytes, nf);                                               \
                dma_queue_push(dma_q, dma_make_data(curr_gate, st->gate_dma_addr + (size_t) next_r * gate_src_stride),   \
                               gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                    \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
}

DEFINE_HMX_W8A8_TRANSFER_ACT_NORM_GLU(f16, __fp16)
DEFINE_HMX_W8A8_TRANSFER_ACT_NORM_GLU(f32, float)

static void hmx_w8a8_transfer_act_norm_glu_f16_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_w8a8_act_state_t * st = (hmx_w8a8_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < st->n_tasks; task_id += n) {
        uint32_t row_start = task_id * st->n_rows_per_task;
        if (row_start >= st->mc_pad) {
            break;
        }
        uint32_t  row_end  = hex_smin(row_start + st->n_rows_per_task, st->mc_pad);
        uint8_t * act_spad = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        hmx_w8a8_transfer_act_norm_glu_f16(th->dma_q, st, row_start, row_end, act_spad, tr);
    }
}

static void hmx_w8a8_transfer_act_norm_glu_f32_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_w8a8_act_state_t * st = (hmx_w8a8_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < st->n_tasks; task_id += n) {
        uint32_t row_start = task_id * st->n_rows_per_task;
        if (row_start >= st->mc_pad) {
            break;
        }
        uint32_t  row_end  = hex_smin(row_start + st->n_rows_per_task, st->mc_pad);
        uint8_t * act_spad = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        hmx_w8a8_transfer_act_norm_glu_f32(th->dma_q, st, row_start, row_end, act_spad, tr);
    }
}

static inline hmx_w8a8_act_transfer_fn_t resolve_hmx_w8a8_act_transfer_fn(uint32_t act_elem_size) {
    return (act_elem_size == sizeof(__fp16)) ? hmx_w8a8_transfer_act_f16
                                             : hmx_w8a8_transfer_act_f32;
}

static void hmx_w8a8_transfer_act_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_w8a8_act_state_t * st = (hmx_w8a8_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < st->n_tasks; task_id += n) {
        uint32_t row_start = task_id * st->n_rows_per_task;
        if (row_start >= st->mc_pad) {
            break;
        }
        uint32_t row_end   = hex_smin(row_start + st->n_rows_per_task, st->mc_pad);
        uint8_t * act_spad = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        st->transfer_fn(
            th->dma_q, st->vtcm_act_dst, st->vtcm_act_scales, st->act_dma_addr,
            row_start, row_end, st->n_rows, st->mc_pad,
            st->k_block, st->k_stride, st->k_valid, st->n_groups,
            act_spad, st->vtcm_f32_act_bytes_per_hvx, st->use_fwht,
            st->vtcm_norm, st->norm_eps, tr);
    }
}

typedef struct {
    struct htp_context *          ctx;
    uint8_t *                     vtcm_act_dst;
    float *                       vtcm_act_scales;
    dma_addr_t                    act_dma_addr;
    dma_addr_t                    gate_dma_addr;
    size_t                        gate_row_bytes;
    uint32_t                      gate_elem_size;
    uint32_t                      norm_group_size;
    uint8_t                       norm_glu_op;
    int                           n_rows;
    int                           k_block;
    int                           k_stride;
    int                           k_valid;
    int                           n_groups;
    int                           n_hvx;
    const struct fastdiv_values * act_hvx_div;
    float *                       vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes;
    uint32_t                      act_elem_size;
    bool                          use_fwht;
    const float *                 vtcm_norm;
    float                         norm_eps;
} hmx_w8a8_act_params_t;

static void hmx_w8a8_transfer_act(const hmx_w8a8_act_params_t * p) {
    if (p->n_rows <= 0) {
        return;
    }

    const uint32_t mc_pad         = hex_align_up((uint32_t) p->n_rows, 64u);
    const uint32_t resolved_esize = p->act_elem_size ? p->act_elem_size : (uint32_t) sizeof(float);
    uint32_t       rows_per_task  = (p->n_hvx <= 1) ? mc_pad : fastdiv(mc_pad + (uint32_t) p->n_hvx - 1, p->act_hvx_div);
    rows_per_task                 = hex_align_up(rows_per_task, 4u);

    hmx_w8a8_act_state_t state;
    state.transfer_fn                = resolve_hmx_w8a8_act_transfer_fn(resolved_esize);
    state.vtcm_act_dst               = p->vtcm_act_dst;
    state.vtcm_act_scales            = p->vtcm_act_scales;
    state.act_dma_addr               = p->act_dma_addr;
    state.gate_dma_addr              = p->gate_dma_addr;
    state.gate_row_bytes             = p->gate_row_bytes;
    state.gate_elem_size             = p->gate_elem_size;
    state.norm_group_size            = p->norm_group_size;
    state.norm_glu_op                = p->norm_glu_op;
    state.vtcm_f32_act               = p->vtcm_f32_act;
    state.vtcm_norm                  = p->vtcm_norm;
    state.norm_eps                   = p->norm_eps;
    state.n_rows                     = (uint32_t) p->n_rows;
    state.mc_pad                     = mc_pad;
    state.n_rows_per_task            = rows_per_task;
    state.n_tasks                    = (uint32_t) hex_smin(p->n_hvx, (int) (mc_pad >> 2));
    state.k_block                    = (uint32_t) p->k_block;
    state.k_stride                   = (uint32_t) p->k_stride;
    state.k_valid                    = (uint32_t) p->k_valid;
    state.n_groups                   = (uint32_t) p->n_groups;
    state.vtcm_f32_act_bytes_per_hvx = hex_align_down(fastdiv(p->vtcm_f32_act_bytes, p->act_hvx_div), 128);
    state.use_fwht                   = p->use_fwht;

    work_queue_func_t worker = hmx_w8a8_transfer_act_worker;
    if (p->gate_dma_addr != 0) {
        worker = (resolved_esize == sizeof(__fp16)) ? hmx_w8a8_transfer_act_norm_glu_f16_worker
                                                    : hmx_w8a8_transfer_act_norm_glu_f32_worker;
    }
    work_queue_run(p->ctx->hvx_queue, worker, &state, (int) state.n_tasks);
}

typedef struct {
    w8a8_output_col_chunk_fn_t col_chunk_fn;
    void *                     dst;
    const void *               bias;
    const uint8_t *            vtcm_src;
    const float *              vtcm_act_scales;
    const float *              vtcm_weight_scales;
    uint32_t                   n_rows;
    uint32_t                   mc_pad;
    uint32_t                   n_cols;
    uint32_t                   n_groups;
    uint32_t                   dst_stride;
    uint32_t                   bias_stride;
    uint32_t                   dst_cols;
    uint32_t                   n_tasks;
    uint32_t                   n_chunks_per_task;
    size_t                     dst_elem_size;
    size_t                     bias_elem_size;
    struct fastdiv_values      n_hvx_div;
} hmx_w8a8_output_state_t;

static void hmx_w8a8_transfer_output_col_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    hmx_w8a8_output_state_t * st = (hmx_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    uint32_t b_first;
    uint32_t b_last;
    if (st->dst_elem_size == sizeof(__fp16)) {
        const uint32_t n_pairs = hmx_ceil_div(n_blocks, 2);
        b_first = fastdiv(n_pairs * i, &st->n_hvx_div) * 2;
        b_last  = MIN(n_blocks, fastdiv(n_pairs * (i + 1), &st->n_hvx_div) * 2);
    } else {
        b_first = fastdiv(n_blocks * i, &st->n_hvx_div);
        b_last  = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    }
    if (b_first >= b_last) {
        return;
    }
    const uint32_t c_first  = b_first * 32;
    const uint32_t c_last   = b_last * 32;
    const uint32_t c_len    = c_last - c_first;

    const int chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols <= 0) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
    const void * bias = st->bias ? ((const uint8_t *) st->bias + (size_t) c_first * st->bias_elem_size) : NULL;
    void *       dst  = (uint8_t *) st->dst + (size_t) c_first * st->dst_elem_size;

    st->col_chunk_fn(
        dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
        0, st->n_rows, st->mc_pad, c_first, c_len, st->n_cols, st->n_groups,
        st->dst_stride, st->bias_stride, (uint32_t) chunk_dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void hmx_w8a8_transfer_output_row_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_w8a8_output_state_t * st = (hmx_w8a8_output_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_quads   = (st->n_rows + 3u) >> 2;
    const uint32_t q_first   = (n_quads <= n) ? i : fastdiv(n_quads * i, &st->n_hvx_div);
    const uint32_t q_last    = (n_quads <= n) ? (i + 1u) : fastdiv(n_quads * (i + 1u), &st->n_hvx_div);
    const uint32_t row_start = q_first << 2;
    const uint32_t row_end   = hex_smin(st->n_rows, q_last << 2);
    if (row_start >= row_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
    const uint32_t chunk_size = row_end - row_start;
    void *         dst        = (uint8_t *) st->dst + (size_t) row_start * st->dst_stride * st->dst_elem_size;
    const void *   bias       = st->bias ? ((const uint8_t *) st->bias + (size_t) row_start * st->bias_stride * st->bias_elem_size) : NULL;

    st->col_chunk_fn(
        dst, bias, st->vtcm_src, st->vtcm_act_scales, st->vtcm_weight_scales,
        row_start, chunk_size, st->mc_pad, 0, st->n_cols, st->n_cols, st->n_groups,
        st->dst_stride, st->bias_stride, st->dst_cols, st->bias_elem_size);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
}

typedef struct {
    void *        dst;
    const void *  bias;
    const void *  vtcm_src;
    const float * vtcm_act_scales;
    const float * vtcm_weight_scales;
    int           n_rows;
    int           n_cols;
    int           n_groups;
    int           dst_stride;
    uint32_t      bias_stride;
    int           dst_cols;
    size_t        dst_elem_size;
    size_t        bias_elem_size;
} hmx_w8a8_output_params_t;

static void hmx_w8a8_transfer_output(
        struct htp_ops_context * octx,
        const hmx_w8a8_output_params_t * p) {
    if (p->n_rows <= 0 || p->dst_cols <= 0) {
        return;
    }

    const int      n_hvx          = (int) octx->n_hvx;
    const uint32_t mc_pad         = hex_align_up((uint32_t) p->n_rows, 64u);
    const bool     dst_aligned_nt = ((((uintptr_t) p->dst | ((size_t) p->dst_stride * p->dst_elem_size)) & 127u) == 0);

    hmx_w8a8_output_state_t state;
    state.col_chunk_fn       = resolve_w8a8_output_col_chunk_fn((uint32_t) p->n_groups, p->dst_elem_size, p->bias, p->bias_elem_size, dst_aligned_nt);
    state.dst                = p->dst;
    state.bias               = p->bias;
    state.vtcm_src           = (const uint8_t *) p->vtcm_src;
    state.vtcm_act_scales    = p->vtcm_act_scales;
    state.vtcm_weight_scales = p->vtcm_weight_scales;
    state.n_rows             = (uint32_t) p->n_rows;
    state.mc_pad             = mc_pad;
    state.n_cols             = (uint32_t) p->n_cols;
    state.n_groups           = (uint32_t) p->n_groups;
    state.dst_stride         = (uint32_t) p->dst_stride;
    state.bias_stride        = p->bias_stride;
    state.dst_cols           = (uint32_t) p->dst_cols;
    state.dst_elem_size      = p->dst_elem_size;
    state.bias_elem_size     = p->bias_elem_size;
    state.n_hvx_div          = octx->n_hvx_div;

    const uint32_t n_blocks         = hmx_ceil_div((uint32_t) p->n_cols, 32);
    const uint32_t n_units          = (p->dst_elem_size == sizeof(__fp16)) ? hmx_ceil_div(n_blocks, 2) : n_blocks;
    const bool     prefer_row_chunk = ((uint32_t) p->n_rows >= (uint32_t) n_hvx * 64u);
    if (n_hvx > 1 && !prefer_row_chunk && n_units >= (uint32_t) n_hvx) {
        work_queue_run(octx->ctx->hvx_queue, hmx_w8a8_transfer_output_col_worker, &state, n_hvx);
        return;
    }

    const int actual_hvx = hex_smin(n_hvx, (p->n_rows + 3) >> 2);
    work_queue_run(octx->ctx->hvx_queue, hmx_w8a8_transfer_output_row_worker, &state, actual_hvx);
}

typedef struct {
    const struct mmid_row_mapping * matrix_rows;
    uint8_t *                       vtcm_act_dst;
    float *                         vtcm_act_scales;
    dma_addr_t                      act_dma_addr;
    float *                         vtcm_f32_act;
    uint32_t                        act_elem_size;
    uint32_t                        n_tasks;
    uint32_t                        n_rows;
    uint32_t                        mc_pad;
    uint32_t                        k_block;
    uint32_t                        k_valid;
    uint32_t                        n_groups;
    size_t                          vtcm_f32_act_bytes_per_hvx;
    uint32_t                        start_row;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    uint32_t                        ne11;
    struct fastdiv_values           ne11_div;
    size_t                          nb11;
    size_t                          nb12;
    bool                            use_fwht;
} hmx_w8a8_act_gathered_state_t;

static void hmx_w8a8_transfer_act_gathered_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_w8a8_act_gathered_state_t * st = (hmx_w8a8_act_gathered_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    dma_queue * dma_q = th->dma_q;

    const uint32_t row_start  = i * 4u;
    const uint32_t row_stride = n * 4u;
    if (row_start >= st->mc_pad) {
        return;
    }

    const bool     act_is_f16  = (st->act_elem_size == sizeof(__fp16));
    const size_t   row_bytes   = hex_align_up((size_t) st->k_block * st->act_elem_size, 128);
    const size_t   valid_bytes = (size_t) st->k_valid * st->act_elem_size;
    const size_t   slot_bytes  = 4u * row_bytes;
    const bool     double_buf  = (st->vtcm_f32_act_bytes_per_hvx >= 2u * slot_bytes);
    const uint32_t n_k_tiles   = st->k_block >> 5;
    uint8_t *      act_spad    = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;

    if (double_buf) {
        if (row_start < st->n_rows) {
            const uint32_t nrows = hex_smin(st->n_rows - row_start, 4u);
            push_gathered_act_rows(dma_q, act_spad, st->act_dma_addr, nrows, st->start_row, row_start,
                                   row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                   st->ne11, &st->ne11_div, st->nb11, st->nb12);
        }
        const uint32_t r1 = row_start + row_stride;
        if (r1 < st->mc_pad && r1 < st->n_rows) {
            const uint32_t nrows = hex_smin(st->n_rows - r1, 4u);
            push_gathered_act_rows(dma_q, act_spad + slot_bytes, st->act_dma_addr, nrows, st->start_row, r1,
                                   row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                   st->ne11, &st->ne11_div, st->nb11, st->nb12);
        }
    }

    uint32_t step = 0;
    for (uint32_t r = row_start; r < st->mc_pad; r += row_stride, ++step) {
        uint8_t *      curr_buf   = act_spad + (double_buf ? (step & 1u) * slot_bytes : 0u);
        const uint32_t valid_rows = (r < st->n_rows) ? hex_smin(st->n_rows - r, 4u) : 0u;

        if (valid_rows > 0) {
            if (!double_buf) {
                push_gathered_act_rows(dma_q, curr_buf, st->act_dma_addr, valid_rows, st->start_row, r,
                                       row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                       st->ne11, &st->ne11_div, st->nb11, st->nb12);
            }
            for (uint32_t s = 0; s < valid_rows; ++s) {
                dma_queue_pop(dma_q);
            }
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);
        if (act_is_f16) {
            quantize_act_step_rows_f16_w8a8(
                st->vtcm_act_dst, st->vtcm_act_scales, curr_buf, row_bytes,
                r, valid_rows, st->mc_pad, n_k_tiles, st->n_groups, st->k_valid, st->use_fwht);
        } else {
            quantize_act_step_rows_f32_w8a8(
                st->vtcm_act_dst, st->vtcm_act_scales, curr_buf, row_bytes,
                r, valid_rows, st->mc_pad, n_k_tiles, st->n_groups, st->k_valid, st->use_fwht);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, r);

        if (double_buf) {
            const uint32_t next_r = r + 2u * row_stride;
            if (next_r < st->mc_pad && next_r < st->n_rows) {
                const uint32_t nrows = hex_smin(st->n_rows - next_r, 4u);
                push_gathered_act_rows(dma_q, curr_buf, st->act_dma_addr, nrows, st->start_row, next_r,
                                       row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                       st->ne11, &st->ne11_div, st->nb11, st->nb12);
            }
        }
    }
}

typedef struct {
    struct htp_context *            ctx;
    uint8_t *                       vtcm_act_dst;
    float *                         vtcm_act_scales;
    dma_addr_t                      act_dma_addr;
    uint32_t                        act_elem_size;
    int                             start_row;
    int                             n_rows;
    int                             k_block;
    int                             k_valid;
    int                             n_groups;
    const struct mmid_row_mapping * matrix_rows;
    int                             cur_a;
    int                             mapping_stride;
    int                             ne11;
    size_t                          nb11;
    size_t                          nb12;
    int                             n_hvx;
    const struct fastdiv_values *   act_hvx_div;
    const struct fastdiv_values *   ne11_div;
    float *                         vtcm_f32_act;
    size_t                          vtcm_f32_act_bytes;
    bool                            use_fwht;
} hmx_w8a8_act_gathered_params_t;

static void hmx_w8a8_transfer_act_gathered(const hmx_w8a8_act_gathered_params_t * p) {
    if (p->n_rows <= 0) {
        return;
    }

    const uint32_t mc_pad         = hex_align_up((uint32_t) p->n_rows, 64u);
    const uint32_t resolved_esize = p->act_elem_size ? p->act_elem_size : (uint32_t) sizeof(float);

    hmx_w8a8_act_gathered_state_t state = {
        .matrix_rows                = p->matrix_rows,
        .vtcm_act_dst               = p->vtcm_act_dst,
        .vtcm_act_scales            = p->vtcm_act_scales,
        .act_dma_addr               = p->act_dma_addr,
        .vtcm_f32_act               = p->vtcm_f32_act,
        .act_elem_size              = resolved_esize,
        .n_tasks                    = (uint32_t) hex_smin(p->n_hvx, (int) (mc_pad >> 2)),
        .n_rows                     = (uint32_t) p->n_rows,
        .mc_pad                     = mc_pad,
        .k_block                    = (uint32_t) p->k_block,
        .k_valid                    = (uint32_t) p->k_valid,
        .n_groups                   = (uint32_t) p->n_groups,
        .vtcm_f32_act_bytes_per_hvx = hex_align_down(fastdiv(p->vtcm_f32_act_bytes, p->act_hvx_div), 128),
        .start_row                  = (uint32_t) p->start_row,
        .cur_a                      = (uint32_t) p->cur_a,
        .mapping_stride             = (uint32_t) p->mapping_stride,
        .ne11                       = (uint32_t) p->ne11,
        .ne11_div                   = *p->ne11_div,
        .nb11                       = p->nb11,
        .nb12                       = p->nb12,
        .use_fwht                   = p->use_fwht,
    };

    work_queue_run(p->ctx->hvx_queue, hmx_w8a8_transfer_act_gathered_worker, &state, (int) state.n_tasks);
}

// --- Async W8A8 HMX Matmul Task ---

typedef struct {
    uint8_t *       output;
    const uint8_t * activation;
    const uint8_t * weight;
    const uint8_t * weight_bias;
    uint32_t        n_row_tiles;
    uint32_t        n_col_tiles;
    uint32_t        n_dot_tiles;
    uint32_t        n_groups;
} hmx_w8a8_matmul_task_t;

static void hmx_w8a8_matmul_worker(const htp_thread_t * th, void * data) {
    (void) th;
    hmx_w8a8_matmul_task_t * task = (hmx_w8a8_matmul_task_t *) data;
    FARF(HIGH, "hmx-mm-w8a8-task: n_row_tiles %u n_col_tiles %u n_dot_tiles %u n_groups %u",
         task->n_row_tiles, task->n_col_tiles, task->n_dot_tiles, task->n_groups);
    core_dot_chunk_w8a8_sm(task->output, task->activation, task->weight, task->weight_bias,
                           task->n_row_tiles, task->n_col_tiles, task->n_dot_tiles, task->n_groups);
}

static inline void hmx_w8a8_matmul_task_init(
        hmx_w8a8_matmul_task_t * task,
        void * output,
        const void * activation,
        const void * weight_buf,
        size_t weight_bias_offset,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles,
        uint32_t n_groups) {
    task->output      = (uint8_t *) output;
    task->activation  = (const uint8_t *) activation;
    task->weight      = (const uint8_t *) weight_buf;
    task->weight_bias = (const uint8_t *) weight_buf + weight_bias_offset;
    task->n_row_tiles = n_row_tiles;
    task->n_col_tiles = n_col_tiles;
    task->n_dot_tiles = n_dot_tiles;
    task->n_groups    = n_groups;
}

// --- W8A8 HMX Drivers ---

typedef struct {
    struct htp_ops_context *              octx;
    const hmx_mm_2d_params_t *            p;
    const struct htp_mm_hmx_vtcm_layout * L;
    hmx_w8a8_act_params_t                 act_p;
    hmx_w8a8_rescale_weight_params_t      rescale_p;
    hmx_w8a8_output_params_t              out_p;
    void *                                vtcm_weight_raw[2];
    uint8_t *                             vtcm_act;
    void *                                vtcm_output[2];
    void *                                vtcm_scratch[2];
    void *                                vtcm_res_in[2];
    void *                                vtcm_res_out[2];
    void *                                vtcm_bias;
    float *                               vtcm_scale;
    size_t                                m_chunk_n_rows;
    size_t                                n_chunk_n_cols;
    uint32_t                              n_chunk_cnt;
    int                                   n_k_tiles;
    int                                   n_weight_tiles;
    int                                   tile_size;
    int                                   aligned_tile_size;
    int                                   n_groups;
    bool                                  has_bias;
    bool                                  has_2d_bias;
    bool                                  has_scale;
} hmx_w8a8_mm_2d_rt_t;

static __attribute__((noinline)) void hmx_w8a8_mm_2d_pipe(hmx_w8a8_mm_2d_rt_t * rt) {
    struct htp_ops_context *              octx              = rt->octx;
    struct htp_context *                  ctx               = octx->ctx;
    const hmx_mm_2d_params_t *            p                 = rt->p;
    const struct htp_mm_hmx_vtcm_layout * L                 = rt->L;
    dma_queue * const                     weight_dma        = p->weight_dma;
    const dma_addr_t                      dst_dma_addr      = p->dst_dma_addr;
    const dma_addr_t                      bias_addr         = p->bias_addr;
    const bool                            scale_per_channel = p->scale_per_channel;
    const dma_addr_t                      act_dma_addr      = p->act_dma_addr;
    const dma_addr_t                      weight            = p->weight;
    const int                             m                 = p->m;
    const int                             n                 = p->n;
    const int                             act_stride        = p->act_stride;
    const uint32_t                        act_elem_size     = p->act_elem_size;
    const int                             weight_stride     = p->weight_stride;
    const int                             dst_stride        = p->dst_stride;
    const uint32_t                        bias_stride       = p->bias_stride;
    const int                             dst_cols          = p->dst_cols;
    const uint32_t                        dst_elem_size     = p->dst_elem_size;
    const uint32_t                        bias_elem_size    = p->bias_elem_size;
    const size_t                          m_chunk_n_rows    = rt->m_chunk_n_rows;
    const size_t                          n_chunk_n_cols    = rt->n_chunk_n_cols;
    const uint32_t                        n_chunk_cnt       = rt->n_chunk_cnt;
    const int                             n_k_tiles         = rt->n_k_tiles;
    const int                             n_weight_tiles    = rt->n_weight_tiles;
    const int                             tile_size         = rt->tile_size;
    const int                             aligned_tile_size = rt->aligned_tile_size;
    const int                             n_groups          = rt->n_groups;
    const bool                            has_bias          = rt->has_bias;
    const bool                            has_2d_bias       = rt->has_2d_bias;
    const bool                            has_scale         = rt->has_scale;

    if (n_chunk_cnt == 0) {
        return;
    }

    hmx_w8a8_matmul_task_t task_slots[2];

    const size_t   dst_row_bytes        = (size_t) dst_stride * dst_elem_size;
    const size_t   bias_row_bytes       = (size_t) bias_stride * bias_elem_size;
    const size_t   res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
    const size_t   res_in_stride_bytes  = has_2d_bias ? hex_align_up(n_chunk_n_cols * bias_elem_size, 128) : 0;
    const uint32_t res_in_stride_elems  = has_2d_bias ? (uint32_t) (res_in_stride_bytes / bias_elem_size) : 0;

    rt->out_p.dst_stride  = res_out_stride_elems;
    rt->out_p.bias_stride = has_2d_bias ? res_in_stride_elems : bias_stride;

    const bool preissue_w0 = L->can_preissue_weight && n > 0;

    for (size_t mr = 0; mr < (size_t) m; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin((size_t) m - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);

        // Preamble: transfer activations and prime chunk 0 + dummy output writeback
        const size_t   n_cols0   = hex_smin((size_t) n, n_chunk_n_cols);
        const uint32_t height_A0 = hmx_ceil_div(n_cols0, 32) * n_weight_tiles;
        if (preissue_w0) {
            dma_proxy_push(ctx->dma_proxy, dma_make_data(rt->vtcm_weight_raw[0], weight),
                           aligned_tile_size, tile_size, tile_size, height_A0);
        }

        rt->act_p.act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size;
        if (p->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = p->gate_dma_addr + (size_t) mr * p->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        if (!preissue_w0) {
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight),
                           aligned_tile_size, tile_size, tile_size, height_A0);
        }
        if (1 < n_chunk_cnt) {
            const size_t   n_cols_A1 = hex_smin((size_t) n - n_chunk_n_cols, n_chunk_n_cols);
            const uint32_t height_A1 = hmx_ceil_div(n_cols_A1, 32) * n_weight_tiles;
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[1], weight + n_chunk_n_cols * weight_stride),
                           aligned_tile_size, tile_size, tile_size, height_A1);
        }
        if (has_2d_bias) {
            const int    vcols0 = hex_smin((int) n_cols0, dst_cols);
            const size_t cbytes = (vcols0 > 0) ? (size_t) vcols0 * bias_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->vtcm_res_in[0], bias_addr + (mr * bias_stride) * bias_elem_size),
                           res_in_stride_bytes, bias_row_bytes, cbytes, cbytes ? n_rows : 0);
        }

        rt->out_p.n_rows = (int) n_rows;

        void * raw0 = preissue_w0 ? (void *) dma_proxy_pop(ctx->dma_proxy).dst
                                  : (void *) dma_queue_pop(weight_dma).dst;
        rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0];
        rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);
        rt->rescale_p.src_raw         = raw0;
        rt->rescale_p.n_cols          = (uint32_t) n_cols0;
        rt->rescale_p.w_scale         = has_scale ? rt->vtcm_scale : NULL;
        hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

        hmx_w8a8_matmul_task_init(&task_slots[0], rt->vtcm_output[0],
                                  rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                  n_row_tiles,
                                  hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS),
                                  (uint32_t) n_k_tiles, (uint32_t) n_groups);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_slots[0]));

        dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

        if (2 < n_chunk_cnt) {
            const size_t   nc2       = 2u * n_chunk_n_cols;
            const size_t   n_cols_p2 = hex_smin((size_t) n - nc2, n_chunk_n_cols);
            const uint32_t height_p2 = hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles;
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight + nc2 * weight_stride),
                           aligned_tile_size, tile_size, tile_size, height_p2);
        }
        if (has_2d_bias && 1 < n_chunk_cnt) {
            const size_t nc1    = n_chunk_n_cols;
            const int    vcols1 = hex_smin((int) hex_smin((size_t) n - nc1, n_chunk_n_cols), dst_cols - (int) nc1);
            const size_t cbytes = (vcols1 > 0) ? (size_t) vcols1 * bias_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->vtcm_res_in[1], bias_addr + (mr * bias_stride + nc1) * bias_elem_size),
                           res_in_stride_bytes, bias_row_bytes, cbytes, cbytes ? n_rows : 0);
        }

        // Main loop: weight_dma FIFO invariant is [W(i), B(i-1)?, O(i-2), W(i+1)?, B(i)?]
        for (uint32_t i = 1; i < n_chunk_cnt; ++i) {
            const int    cur      = i & 1;
            const int    prev     = (i - 1) & 1;
            const size_t nc       = (size_t) i * n_chunk_n_cols;
            const size_t n_cols   = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t nc_prev  = (size_t) (i - 1) * n_chunk_n_cols;
            const size_t n_cols_p = hex_smin((size_t) n - nc_prev, n_chunk_n_cols);

            void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

            rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[cur];
            rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[cur] + L->weight_scales_offset);
            rt->rescale_p.src_raw         = curr_raw;
            rt->rescale_p.n_cols          = (uint32_t) n_cols;
            rt->rescale_p.w_scale         = has_scale ? (rt->vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

            hmx_queue_pop(ctx->hmx_queue);
            hmx_w8a8_matmul_task_init(&task_slots[cur], rt->vtcm_output[cur],
                                      rt->vtcm_act, rt->vtcm_scratch[cur], L->weight_bias_offset,
                                      n_row_tiles,
                                      hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS),
                                      (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_slots[cur]));

            if (has_2d_bias) {
                dma_queue_pop(weight_dma);
            }

            const int chunk_dst_cols = dst_cols - (int) nc_prev;
            if (chunk_dst_cols > 0) {
                rt->out_p.dst                = rt->vtcm_res_out[prev];
                rt->out_p.bias               = has_2d_bias ? rt->vtcm_res_in[prev]
                                             : (has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc_prev) * bias_elem_size) : NULL);
                rt->out_p.vtcm_src           = rt->vtcm_output[prev];
                rt->out_p.vtcm_weight_scales = (const float *) ((const uint8_t *) rt->vtcm_scratch[prev] + L->weight_scales_offset);
                rt->out_p.n_cols             = (int) n_cols_p;
                rt->out_p.dst_cols           = chunk_dst_cols;
                hmx_w8a8_transfer_output(octx, &rt->out_p);
            }

            dma_queue_pop(weight_dma);
            {
                const int    vcols_o = hex_smin((int) n_cols_p, chunk_dst_cols);
                const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
                dma_queue_push(weight_dma,
                               dma_make_data(dst_dma_addr + (mr * dst_stride + nc_prev) * dst_elem_size, rt->vtcm_res_out[prev]),
                               dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
            }
            if (i + 2 < n_chunk_cnt) {
                const size_t   nc_p2     = (size_t) (i + 2) * n_chunk_n_cols;
                const size_t   n_cols_p2 = hex_smin((size_t) n - nc_p2, n_chunk_n_cols);
                const uint32_t height_p2 = hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[(i + 2) & 1], weight + nc_p2 * weight_stride),
                               aligned_tile_size, tile_size, tile_size, height_p2);
            }
            if (has_2d_bias && i + 1 < n_chunk_cnt) {
                const size_t nc_p1   = (size_t) (i + 1) * n_chunk_n_cols;
                const int    vcols_r = hex_smin((int) hex_smin((size_t) n - nc_p1, n_chunk_n_cols), dst_cols - (int) nc_p1);
                const size_t cbytes  = (vcols_r > 0) ? (size_t) vcols_r * bias_elem_size : 0;
                dma_queue_push(weight_dma,
                               dma_make_data(rt->vtcm_res_in[prev], bias_addr + (mr * bias_stride + nc_p1) * bias_elem_size),
                               res_in_stride_bytes, bias_row_bytes, cbytes, cbytes ? n_rows : 0);
            }
        }

        // Epilogue: drain last chunk
        {
            const int    last        = (n_chunk_cnt - 1) & 1;
            const size_t nc_last     = (size_t) (n_chunk_cnt - 1) * n_chunk_n_cols;
            const size_t n_cols_last = hex_smin((size_t) n - nc_last, n_chunk_n_cols);

            hmx_queue_pop(ctx->hmx_queue);
            if (has_2d_bias) {
                dma_queue_pop(weight_dma);
            }

            const int chunk_dst_cols = dst_cols - (int) nc_last;
            if (chunk_dst_cols > 0) {
                rt->out_p.dst                = rt->vtcm_res_out[last];
                rt->out_p.bias               = has_2d_bias ? rt->vtcm_res_in[last]
                                             : (has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc_last) * bias_elem_size) : NULL);
                rt->out_p.vtcm_src           = rt->vtcm_output[last];
                rt->out_p.vtcm_weight_scales = (const float *) ((const uint8_t *) rt->vtcm_scratch[last] + L->weight_scales_offset);
                rt->out_p.n_cols             = (int) n_cols_last;
                rt->out_p.dst_cols           = chunk_dst_cols;
                hmx_w8a8_transfer_output(octx, &rt->out_p);
            }

            dma_queue_pop(weight_dma);
            const int    vcols_o = hex_smin((int) n_cols_last, chunk_dst_cols);
            const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(dst_dma_addr + (mr * dst_stride + nc_last) * dst_elem_size, rt->vtcm_res_out[last]),
                           dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
            dma_queue_pop(weight_dma);
        }
    }
}

static __attribute__((noinline)) void hmx_w8a8_mm_2d_seq(hmx_w8a8_mm_2d_rt_t * rt) {
    struct htp_ops_context *              octx              = rt->octx;
    struct htp_context *                  ctx               = octx->ctx;
    const hmx_mm_2d_params_t *            p                 = rt->p;
    const struct htp_mm_hmx_vtcm_layout * L                 = rt->L;
    dma_queue * const                     weight_dma        = p->weight_dma;
    const dma_addr_t                      dst_dma_addr      = p->dst_dma_addr;
    const bool                            scale_per_channel = p->scale_per_channel;
    const dma_addr_t                      act_dma_addr      = p->act_dma_addr;
    const dma_addr_t                      weight            = p->weight;
    const int                             m                 = p->m;
    const int                             n                 = p->n;
    const int                             act_stride        = p->act_stride;
    const uint32_t                        act_elem_size     = p->act_elem_size;
    const int                             weight_stride     = p->weight_stride;
    const int                             dst_stride        = p->dst_stride;
    const uint32_t                        bias_stride       = p->bias_stride;
    const int                             dst_cols          = p->dst_cols;
    const uint32_t                        dst_elem_size     = p->dst_elem_size;
    const uint32_t                        bias_elem_size    = p->bias_elem_size;
    const size_t                          m_chunk_n_rows    = rt->m_chunk_n_rows;
    const size_t                          n_chunk_n_cols    = rt->n_chunk_n_cols;
    const uint32_t                        n_chunk_cnt       = rt->n_chunk_cnt;
    const int                             n_k_tiles         = rt->n_k_tiles;
    const int                             n_weight_tiles    = rt->n_weight_tiles;
    const int                             tile_size         = rt->tile_size;
    const int                             aligned_tile_size = rt->aligned_tile_size;
    const int                             n_groups          = rt->n_groups;
    const bool                            has_bias          = rt->has_bias;
    const bool                            has_scale         = rt->has_scale;

    hmx_w8a8_matmul_task_t task;

    const size_t dst_row_bytes        = (size_t) dst_stride * dst_elem_size;
    const size_t res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int    res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);

    rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0];
    rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);
    rt->out_p.dst                 = rt->vtcm_res_out[0];
    rt->out_p.vtcm_src            = rt->vtcm_output[0];
    rt->out_p.vtcm_weight_scales  = (const float *) ((const uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);
    rt->out_p.dst_stride          = res_out_stride_elems;
    rt->out_p.bias_stride         = bias_stride;

    const bool preissue_w0 = L->can_preissue_weight && n > 0;

    for (size_t mr = 0; mr < (size_t) m; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin((size_t) m - mr, m_chunk_n_rows);

        if (preissue_w0) {
            const size_t   n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height = hmx_ceil_div(n_cols, 32) * n_weight_tiles;
            dma_proxy_push(ctx->dma_proxy, dma_make_data(rt->vtcm_weight_raw[0], weight),
                           aligned_tile_size, tile_size, tile_size, height);
        }

        rt->act_p.act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size;
        if (p->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = p->gate_dma_addr + (size_t) mr * p->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        if (!preissue_w0 && n > 0) {
            const size_t   n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height = hmx_ceil_div(n_cols, 32) * n_weight_tiles;
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight),
                           aligned_tile_size, tile_size, tile_size, height);
        }

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
            const size_t nc          = (size_t) i * n_chunk_n_cols;
            const size_t n_cols      = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            void * curr_raw;
            if (i == 0 && preissue_w0) {
                curr_raw = (void *) dma_proxy_pop(ctx->dma_proxy).dst;
            } else {
                curr_raw = (void *) dma_queue_pop(weight_dma).dst;
            }
            if (i > 0) {
                dma_queue_pop(weight_dma);
            }

            rt->rescale_p.src_raw = curr_raw;
            rt->rescale_p.n_cols  = (uint32_t) n_cols;
            rt->rescale_p.w_scale = has_scale ? (rt->vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

            const size_t nc_next = nc + n_chunk_n_cols;
            if (nc_next < (size_t) n) {
                const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                const uint32_t height_next = hmx_ceil_div(n_cols_next, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight + nc_next * weight_stride),
                               aligned_tile_size, tile_size, tile_size, height_next);
            }

            hmx_w8a8_matmul_task_init(&task, rt->vtcm_output[0], rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                      n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            const int chunk_dst_cols = dst_cols - (int) nc;
            if (chunk_dst_cols > 0) {
                rt->out_p.bias     = has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc) * bias_elem_size) : NULL;
                rt->out_p.n_cols   = (int) n_cols;
                rt->out_p.dst_cols = chunk_dst_cols;
                hmx_w8a8_transfer_output(octx, &rt->out_p);
            }
            const int    vcols_o = hex_smin((int) n_cols, chunk_dst_cols);
            const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(dst_dma_addr + (mr * dst_stride + nc) * dst_elem_size, rt->vtcm_res_out[0]),
                           dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
        }
        if (n_chunk_cnt > 0) {
            dma_queue_pop(weight_dma);
        }
    }
}

int hmx_w8a8_mm_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_2d_params_t * p) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    dma_queue * const weight_dma        = p->weight_dma;
    const dma_addr_t  bias_addr         = p->bias_addr;
    const size_t      bias_bytes        = p->bias_bytes;
    const dma_addr_t  scale_addr        = p->scale_addr;
    const size_t      scale_bytes       = p->scale_bytes;
    const bool        scale_per_channel = p->scale_per_channel;
    const int         m                 = p->m;
    const int         k                 = p->k;
    const int         n                 = p->n;
    const int         act_stride        = p->act_stride;
    const uint32_t    act_elem_size     = p->act_elem_size;
    const int         weight_type       = p->weight_type;
    const int         k_valid           = p->k_valid;
    const uint32_t    dst_elem_size     = p->dst_elem_size;
    const uint32_t    bias_elem_size    = p->bias_elem_size;

    const int     m_chunk           = kparams->m_chunk;
    const int     n_chunk           = kparams->n_chunk;
    const int     pipeline          = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int     act_hvx           = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div = &kparams->div_n_act_hvx;
    const int     tile_size         = kparams->tile_size;
    const int     aligned_tile_size = kparams->aligned_tile_size;
    const int32_t kernel_type       = kparams->kernel_type;
    const int     n_groups          = kparams->hmx_n_groups;
    const struct fastdiv_values n_groups_div = kparams->div_hmx_n_groups;

    const int n_k_tiles      = k >> 5;
    const int n_weight_tiles = (weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / htp_tensor_get_tile_k(weight_type));
    const size_t vtcm_budget = ctx->vtcm_size;

    const size_t m_chunk_n_rows = m_chunk;
    const size_t n_chunk_n_cols = n_chunk;

    const struct htp_tensor * norm_w = (kparams->norm_w_idx != 0) ? octx->src[kparams->norm_w_idx] : NULL;
    const uint32_t norm_group_size   = norm_w ? (uint32_t) norm_w->ne[0] : (uint32_t) k_valid;
    const uint32_t norm_len_vtcm     = (norm_w && norm_w->ne[0] < (uint32_t) k_valid) ? (uint32_t) norm_w->ne[0] : (uint32_t) k;
    const size_t vtcm_norm_bytes     = norm_w ? htp_mm_fused_norm_vtcm_bytes(norm_len_vtcm) : 0;

    const bool   has_bias          = (bias_bytes > 0 && bias_addr != 0);
    const bool   has_2d_bias       = (pipeline && !has_bias && bias_addr != 0);
    const bool   has_scale         = (scale_bytes > 0 && scale_addr != 0);
    const size_t vtcm_scale_bytes  = has_scale ? hex_align_up(scale_bytes, 128) : 0;
    const size_t res_in_elem_size  = has_2d_bias ? bias_elem_size : 0;
    const size_t res_out_elem_size = dst_elem_size;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex_scaled(&L, kernel_type, weight_type, k,
                                           m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, aligned_tile_size, bias_bytes,
                                           vtcm_scale_bytes, res_in_elem_size, res_out_elem_size, vtcm_norm_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-w8a8-mm-2d: VTCM overflow: used %zu budget %zu, m %d k %d n %d mc %zu nc %zu",
             L.total_bytes, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return -1;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    void    * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_weight[1], pipeline)
    };
    uint8_t * vtcm_act        = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    float   * vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    float   * vtcm_act_scales = VTCM_LAYOUT_PTR(float, base, L.off_act_scales);
    void    * vtcm_output[2]  = {
        VTCM_LAYOUT_PTR(void, base, L.off_dst[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline)
    };
    void    * vtcm_scratch[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline)
    };
    void    * vtcm_res_in[2]  = {
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_in[0], has_2d_bias),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_in[1], has_2d_bias),
    };
    void    * vtcm_res_out[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline),
    };

    if (L.lut_bytes > 0) {
        iq2xxs_lut_copy(base + L.off_lut);
    }

    void * vtcm_bias = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(weight_dma, dma_make_data(vtcm_bias, bias_addr), hex_align_up(bias_bytes, 128), 0, bias_bytes, 1);
        dma_queue_pop(weight_dma);
    }

    float * vtcm_scale = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, has_scale);
    if (has_scale) {
        htp_mm_load_scale(weight_dma, vtcm_scale, scale_addr, scale_bytes, !scale_per_channel);
    }
    float * vtcm_norm = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, norm_w != NULL);
    if (norm_w) {
        const bool deinterleave_norm = (act_elem_size == sizeof(__fp16)) && !(kparams->norm_glu_op != 0 && norm_group_size == 128u);
        htp_mm_load_norm(weight_dma, vtcm_norm, vtcm_f32_act, norm_w, norm_group_size, deinterleave_norm);
    }
    const uint32_t scale_ct_stride = scale_per_channel ? 32u : 0u;

    FARF(HIGH, "hmx-w8a8-mm-2d: ktype %d m %d k %d n %d wtype %d mc %zu nc %zu vtcm %zu/%zu",
         (int) kernel_type, m, k, n, weight_type, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    const uint32_t n_chunk_cnt = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_w8a8_mm_2d_rt_t rt = {
        .octx = octx,
        .p    = p,
        .L    = &L,
        .act_p = {
            .ctx                = ctx,
            .vtcm_act_dst       = vtcm_act,
            .vtcm_act_scales    = vtcm_act_scales,
            .k_block            = k,
            .k_stride           = act_stride,
            .k_valid            = k_valid,
            .n_groups           = n_groups,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .use_fwht           = (kparams->flags & HTP_MM_FLAG_FWHT) != 0,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = p->gate_dma_addr,
            .gate_row_bytes     = p->gate_row_bytes,
            .gate_elem_size     = p->gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .rescale_p = {
            .weight_bias_offset = L.weight_bias_offset,
            .k_block            = (uint32_t) k,
            .n_groups           = (uint32_t) n_groups,
            .n_groups_div       = &n_groups_div,
            .aligned_tile_size  = (uint32_t) aligned_tile_size,
            .weight_type        = weight_type,
            .w_scale_ct_stride  = scale_ct_stride,
        },
        .out_p = {
            .vtcm_act_scales = vtcm_act_scales,
            .n_groups        = n_groups,
            .dst_elem_size   = dst_elem_size,
            .bias_elem_size  = bias_elem_size,
        },
        .vtcm_weight_raw   = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_act          = vtcm_act,
        .vtcm_output       = { vtcm_output[0], vtcm_output[1] },
        .vtcm_scratch      = { vtcm_scratch[0], vtcm_scratch[1] },
        .vtcm_res_in       = { vtcm_res_in[0], vtcm_res_in[1] },
        .vtcm_res_out      = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_bias         = vtcm_bias,
        .vtcm_scale        = vtcm_scale,
        .m_chunk_n_rows    = m_chunk_n_rows,
        .n_chunk_n_cols    = n_chunk_n_cols,
        .n_chunk_cnt       = n_chunk_cnt,
        .n_k_tiles         = n_k_tiles,
        .n_weight_tiles    = n_weight_tiles,
        .tile_size         = tile_size,
        .aligned_tile_size = aligned_tile_size,
        .n_groups          = n_groups,
        .has_bias          = has_bias,
        .has_2d_bias       = has_2d_bias,
        .has_scale         = has_scale,
    };

    if (pipeline) {
        hmx_w8a8_mm_2d_pipe(&rt);
    } else {
        hmx_w8a8_mm_2d_seq(&rt);
    }

    return 0;
}

int hmx_w8a8_mm_batched(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_batched_params_t * params) {
    hmx_mm_2d_params_t p2d = {
        .weight_dma        = params->weight_dma,
        .bias_bytes        = params->bias_bytes,
        .scale_addr        = params->scale_addr,
        .scale_bytes       = params->scale_bytes,
        .scale_per_channel = params->scale_per_channel != 0,
        .m                 = params->m,
        .k                 = params->k,
        .n                 = params->n,
        .act_stride        = params->act_stride,
        .act_elem_size     = params->act_elem_size,
        .weight_stride     = params->weight_stride,
        .weight_type       = params->weight_type,
        .k_valid           = params->k,
        .dst_stride        = params->dst_stride,
        .bias_stride       = params->bias_stride,
        .dst_cols          = params->dst_cols,
        .dst_elem_size     = params->dst_elem_size,
        .bias_elem_size    = params->bias_elem_size,
    };

    int ret = 0;
    for (int b3 = 0; b3 < params->ne13 && ret == 0; ++b3) {
        for (int b2 = 0; b2 < params->ne12 && ret == 0; ++b2) {
            p2d.dst_dma_addr = hmx_mm_dst_batch_addr(params, b2, b3);
            p2d.bias_addr    = params->bias_addr ? (params->bias_addr + b2 * params->bias_nb2 + b3 * params->bias_nb3) : 0;
            p2d.act_dma_addr = hmx_mm_act_batch_addr(params, b2, b3);
            p2d.weight       = hmx_mm_weight_batch_data(params, b2, b3);
            ret = hmx_w8a8_mm_2d(octx, kparams, &p2d);
        }
    }
    return ret;
}

typedef struct {
    struct htp_ops_context *              octx;
    const struct htp_mm_hmx_vtcm_layout * L;
    hmx_output_glu_state_t                glu_state;
    hmx_w8a8_act_params_t                 act_p;
    hmx_w8a8_rescale_weight_params_t      rescale_p;
    void *                                vtcm_weight_raw[2];
    uint8_t *                             vtcm_act;
    void *                                vtcm_gate[2];
    void *                                vtcm_up[2];
    void *                                vtcm_scratch[2];
    float *                               vtcm_wt_scales_gate[2];
    float *                               vtcm_wt_scales_up[2];
    void *                                vtcm_res_out[2];
    float *                               vtcm_scale_gate;
    float *                               vtcm_scale_up;
    dma_addr_t                            act_dma_addr;
    dma_addr_t                            gate_dma_addr;
    size_t                                gate_row_bytes;
    dma_addr_t                            w_gate;
    dma_addr_t                            w_up;
    dma_addr_t                            dst_dma_addr;
    size_t                                w_gate_stride;
    size_t                                w_up_stride;
    size_t                                dst_stride;
    size_t                                dst_row_bytes;
    size_t                                dst_elem_size;
    size_t                                res_out_stride_bytes;
    size_t                                n;
    size_t                                m_start;
    size_t                                mr_end;
    int                                   m_chunk_n_rows;
    int                                   n_chunk_n_cols;
    int                                   act_stride;
    int                                   dst_cols;
    int                                   n_k_tiles;
    int                                   n_weight_tiles;
    int                                   tile_size;
    int                                   aligned_tile_size;
    int                                   n_groups;
    uint32_t                              act_elem_size;
    uint32_t                              n_chunk_cnt;
    uint32_t                              gate_ct_stride;
    uint32_t                              up_ct_stride;
    bool                                  gate_per_ch;
    bool                                  up_per_ch;
} hmx_w8a8_mm_nx_glu_2d_rt_t;

static __attribute__((noinline)) void hmx_w8a8_mm_nx_glu_2d_pipe(hmx_w8a8_mm_nx_glu_2d_rt_t * rt) {
    struct htp_ops_context *              octx                 = rt->octx;
    struct htp_context *                  ctx                  = octx->ctx;
    const struct htp_mm_hmx_vtcm_layout * L                    = rt->L;
    dma_queue *                           weight_dma           = ctx->dma[0];
    const size_t                          n                    = rt->n;
    const size_t                          mr_end               = rt->mr_end;
    const int                             m_chunk_n_rows       = rt->m_chunk_n_rows;
    const int                             n_chunk_n_cols       = rt->n_chunk_n_cols;
    const uint32_t                        n_chunk_cnt          = rt->n_chunk_cnt;
    const int                             n_k_tiles            = rt->n_k_tiles;
    const int                             n_weight_tiles       = rt->n_weight_tiles;
    const int                             tile_size            = rt->tile_size;
    const int                             aligned_tile_size    = rt->aligned_tile_size;
    const int                             n_groups             = rt->n_groups;
    const size_t                          dst_elem_size        = rt->dst_elem_size;
    const size_t                          dst_stride           = rt->dst_stride;
    const size_t                          dst_row_bytes        = rt->dst_row_bytes;
    const size_t                          res_out_stride_bytes = rt->res_out_stride_bytes;
    const int                             dst_cols             = rt->dst_cols;

    if (n_chunk_cnt == 0) {
        return;
    }

    hmx_w8a8_matmul_task_t task_gate[2];
    hmx_w8a8_matmul_task_t task_up[2];
    const bool preissue_gate0 = L->can_preissue_weight && n > 0;

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);

        // Preamble: transfer activations and prime chunk 0 (gate + up) + dummy output writeback
        const size_t   n_cols0      = hex_smin(n, (size_t) n_chunk_n_cols);
        const size_t   n_col_tiles0 = hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS);
        const uint32_t height0      = hmx_ceil_div(n_cols0, 32) * n_weight_tiles;

        if (preissue_gate0) {
            dma_proxy_push(ctx->dma_proxy, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate),
                           aligned_tile_size, tile_size, tile_size, height0);
        }

        rt->act_p.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        if (!preissue_gate0) {
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate),
                           aligned_tile_size, tile_size, tile_size, height0);
        }
        dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[1], rt->w_up),
                       aligned_tile_size, tile_size, tile_size, height0);

        if (preissue_gate0) {
            dma_proxy_pop(ctx->dma_proxy);
        } else {
            dma_queue_pop(weight_dma);
        }
        rt->rescale_p.vtcm_weight_buf   = rt->vtcm_scratch[0];
        rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_gate[0];
        rt->rescale_p.src_raw           = rt->vtcm_weight_raw[0];
        rt->rescale_p.n_cols            = (uint32_t) n_cols0;
        rt->rescale_p.w_scale           = rt->vtcm_scale_gate ? rt->vtcm_scale_gate : NULL;
        rt->rescale_p.w_scale_ct_stride = rt->gate_ct_stride;
        hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

        hmx_w8a8_matmul_task_init(&task_gate[0], rt->vtcm_gate[0],
                                  rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                  n_row_tiles, n_col_tiles0, (uint32_t) n_k_tiles, (uint32_t) n_groups);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_gate[0]));

        if (1 < n_chunk_cnt) {
            const size_t   nc1     = (size_t) n_chunk_n_cols;
            const size_t   n_cols1 = hex_smin(n - nc1, (size_t) n_chunk_n_cols);
            const uint32_t height1 = hmx_ceil_div(n_cols1, 32) * n_weight_tiles;
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate + nc1 * rt->w_gate_stride),
                           aligned_tile_size, tile_size, tile_size, height1);
        }

        dma_queue_pop(weight_dma);
        rt->rescale_p.vtcm_weight_buf   = rt->vtcm_scratch[1];
        rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_up[0];
        rt->rescale_p.src_raw           = rt->vtcm_weight_raw[1];
        rt->rescale_p.w_scale           = rt->vtcm_scale_up ? rt->vtcm_scale_up : NULL;
        rt->rescale_p.w_scale_ct_stride = rt->up_ct_stride;
        hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

        hmx_w8a8_matmul_task_init(&task_up[0], rt->vtcm_up[0],
                                  rt->vtcm_act, rt->vtcm_scratch[1], L->weight_bias_offset,
                                  n_row_tiles, n_col_tiles0, (uint32_t) n_k_tiles, (uint32_t) n_groups);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_up[0]));

        if (1 < n_chunk_cnt) {
            const size_t   nc1     = (size_t) n_chunk_n_cols;
            const size_t   n_cols1 = hex_smin(n - nc1, (size_t) n_chunk_n_cols);
            const uint32_t height1 = hmx_ceil_div(n_cols1, 32) * n_weight_tiles;
            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[1], rt->w_up + nc1 * rt->w_up_stride),
                           aligned_tile_size, tile_size, tile_size, height1);
        }

        dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

        // Main loop: weight_dma FIFO invariant is [G(s), U(s), O(s-2)]
        for (uint32_t s = 1; s < n_chunk_cnt; ++s) {
            const int    cur         = s & 1;
            const int    prev        = (s - 1) & 1;
            const size_t nc          = (size_t) s * n_chunk_n_cols;
            const size_t n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            dma_queue_pop(weight_dma);
            hmx_queue_pop(ctx->hmx_queue);
            rt->rescale_p.vtcm_weight_buf   = rt->vtcm_scratch[0];
            rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_gate[cur];
            rt->rescale_p.src_raw           = rt->vtcm_weight_raw[0];
            rt->rescale_p.n_cols            = (uint32_t) n_cols;
            rt->rescale_p.w_scale           = rt->vtcm_scale_gate ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc : 0)) : NULL;
            rt->rescale_p.w_scale_ct_stride = rt->gate_ct_stride;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

            hmx_w8a8_matmul_task_init(&task_gate[cur], rt->vtcm_gate[cur],
                                      rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                      n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_gate[cur]));

            if (s + 1 < n_chunk_cnt) {
                const size_t   nc_n     = (size_t) (s + 1) * n_chunk_n_cols;
                const size_t   n_cols_n = hex_smin(n - nc_n, (size_t) n_chunk_n_cols);
                const uint32_t height_n = hmx_ceil_div(n_cols_n, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate + nc_n * rt->w_gate_stride),
                               aligned_tile_size, tile_size, tile_size, height_n);
            }

            dma_queue_pop(weight_dma);
            hmx_queue_pop(ctx->hmx_queue);
            rt->rescale_p.vtcm_weight_buf   = rt->vtcm_scratch[1];
            rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_up[cur];
            rt->rescale_p.src_raw           = rt->vtcm_weight_raw[1];
            rt->rescale_p.w_scale           = rt->vtcm_scale_up ? (rt->vtcm_scale_up + (rt->up_per_ch ? nc : 0)) : NULL;
            rt->rescale_p.w_scale_ct_stride = rt->up_ct_stride;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

            hmx_w8a8_matmul_task_init(&task_up[cur], rt->vtcm_up[cur],
                                      rt->vtcm_act, rt->vtcm_scratch[1], L->weight_bias_offset,
                                      n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_up[cur]));

            if (s + 1 < n_chunk_cnt) {
                const size_t   nc_n     = (size_t) (s + 1) * n_chunk_n_cols;
                const size_t   n_cols_n = hex_smin(n - nc_n, (size_t) n_chunk_n_cols);
                const uint32_t height_n = hmx_ceil_div(n_cols_n, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[1], rt->w_up + nc_n * rt->w_up_stride),
                               aligned_tile_size, tile_size, tile_size, height_n);
            }

            const size_t nc_prev        = (size_t) (s - 1) * n_chunk_n_cols;
            const size_t n_cols_p       = hex_smin(n - nc_prev, (size_t) n_chunk_n_cols);
            const int    chunk_dst_cols = dst_cols - (int) nc_prev;
            if (chunk_dst_cols > 0) {
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[prev], rt->vtcm_gate[prev], rt->vtcm_up[prev],
                    rt->vtcm_wt_scales_gate[prev], rt->vtcm_wt_scales_up[prev],
                    (int) n_rows, (int) n_cols_p, chunk_dst_cols);
            }
            dma_queue_pop(weight_dma);
            const int    vcols_o = hex_smin((int) n_cols_p, chunk_dst_cols);
            const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->dst_dma_addr + (mr * dst_stride + nc_prev) * dst_elem_size, rt->vtcm_res_out[prev]),
                           dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
        }

        // Epilogue: drain last chunk
        {
            const int    last           = (n_chunk_cnt - 1) & 1;
            const size_t nc_last        = (size_t) (n_chunk_cnt - 1) * n_chunk_n_cols;
            const size_t n_cols_last    = hex_smin(n - nc_last, (size_t) n_chunk_n_cols);
            const int    chunk_dst_cols = dst_cols - (int) nc_last;

            hmx_queue_pop(ctx->hmx_queue);
            hmx_queue_pop(ctx->hmx_queue);

            if (chunk_dst_cols > 0) {
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[last], rt->vtcm_gate[last], rt->vtcm_up[last],
                    rt->vtcm_wt_scales_gate[last], rt->vtcm_wt_scales_up[last],
                    (int) n_rows, (int) n_cols_last, chunk_dst_cols);
            }

            dma_queue_pop(weight_dma);
            const int    vcols_o = hex_smin((int) n_cols_last, chunk_dst_cols);
            const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->dst_dma_addr + (mr * dst_stride + nc_last) * dst_elem_size, rt->vtcm_res_out[last]),
                           dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
            dma_queue_pop(weight_dma);
        }
    }
}

static __attribute__((noinline)) void hmx_w8a8_mm_nx_glu_2d_seq(hmx_w8a8_mm_nx_glu_2d_rt_t * rt) {
    struct htp_ops_context *              octx                 = rt->octx;
    struct htp_context *                  ctx                  = octx->ctx;
    const struct htp_mm_hmx_vtcm_layout * L                    = rt->L;
    dma_queue *                           weight_dma           = ctx->dma[0];
    const size_t                          n                    = rt->n;
    const size_t                          mr_end               = rt->mr_end;
    const int                             m_chunk_n_rows       = rt->m_chunk_n_rows;
    const int                             n_chunk_n_cols       = rt->n_chunk_n_cols;
    const uint32_t                        n_chunk_cnt          = rt->n_chunk_cnt;
    const int                             n_k_tiles            = rt->n_k_tiles;
    const int                             n_weight_tiles       = rt->n_weight_tiles;
    const int                             tile_size            = rt->tile_size;
    const int                             aligned_tile_size    = rt->aligned_tile_size;
    const int                             n_groups             = rt->n_groups;
    const size_t                          dst_elem_size        = rt->dst_elem_size;
    const size_t                          dst_stride           = rt->dst_stride;
    const size_t                          dst_row_bytes        = rt->dst_row_bytes;
    const size_t                          res_out_stride_bytes = rt->res_out_stride_bytes;
    const int                             dst_cols             = rt->dst_cols;

    hmx_w8a8_matmul_task_t task;
    rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0];
    rt->rescale_p.src_raw         = rt->vtcm_weight_raw[0];

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);

        rt->act_p.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        for (uint32_t s = 0; s < n_chunk_cnt; ++s) {
            const size_t   nc          = (size_t) s * n_chunk_n_cols;
            const size_t   n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
            const size_t   n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
            const uint32_t height      = hmx_ceil_div(n_cols, 32) * n_weight_tiles;

            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate + nc * rt->w_gate_stride),
                           aligned_tile_size, tile_size, tile_size, height);
            dma_queue_pop(weight_dma);
            rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_gate[0];
            rt->rescale_p.n_cols            = (uint32_t) n_cols;
            rt->rescale_p.w_scale           = rt->vtcm_scale_gate ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc : 0)) : NULL;
            rt->rescale_p.w_scale_ct_stride = rt->gate_ct_stride;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);
            hmx_w8a8_matmul_task_init(&task, rt->vtcm_gate[0], rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                      n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_up + nc * rt->w_up_stride),
                           aligned_tile_size, tile_size, tile_size, height);
            dma_queue_pop(weight_dma);
            rt->rescale_p.dst_scales        = rt->vtcm_wt_scales_up[0];
            rt->rescale_p.w_scale           = rt->vtcm_scale_up ? (rt->vtcm_scale_up + (rt->up_per_ch ? nc : 0)) : NULL;
            rt->rescale_p.w_scale_ct_stride = rt->up_ct_stride;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);
            hmx_w8a8_matmul_task_init(&task, rt->vtcm_up[0], rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                      n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            const int chunk_dst_cols = dst_cols - (int) nc;
            if (chunk_dst_cols > 0) {
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[0], rt->vtcm_gate[0], rt->vtcm_up[0],
                    rt->vtcm_wt_scales_gate[0], rt->vtcm_wt_scales_up[0],
                    (int) n_rows, (int) n_cols, chunk_dst_cols);
            }
            const int    vcols_o = hex_smin((int) n_cols, chunk_dst_cols);
            const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->dst_dma_addr + (mr * dst_stride + nc) * dst_elem_size, rt->vtcm_res_out[0]),
                           dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
            dma_queue_pop(weight_dma);
        }
    }
}

int hmx_w8a8_mm_nx_glu_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_tensor * restrict src_gate = octx->src[0];
    const struct htp_tensor * restrict src_up   = octx->src[1];
    const struct htp_tensor * restrict act      = octx->src[2];
    const struct htp_tensor * restrict dst      = octx->dst;

    const int        weight_type   = (int) src_gate->type;
    const int        k             = (int) act->ne[0];
    const int        k_valid       = (int) act->ne[0];
    const size_t     n             = (size_t) src_gate->ne[1];
    const int        m             = (int) (act->ne[1] * act->ne[2] * act->ne[3]);
    const uint32_t   act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t     dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int        act_stride    = (int) (act->nb[1] / act_elem_size);
    const dma_addr_t act_dma_addr  = act->data;

    const int32_t kernel_type = kparams->kernel_type;
    const int     n_groups    = kparams->hmx_n_groups;
    const int     tile_k      = htp_tensor_get_tile_k(weight_type);

    if (n == 0) {
        return HTP_STATUS_OK;
    }

    hmx_output_glu_state_t glu_state;
    if (!resolve_w8a8_output_glu_fns((uint32_t) n_groups, kparams->glu_op, dst_elem_size,
                                     &glu_state.col_chunk_fn, &glu_state.store_quad_fn,
                                     &glu_state.store_tail_fn, &glu_state.store_strip_fn)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct fastdiv_values n_groups_div = kparams->div_hmx_n_groups;

    const int n_k_tiles         = k >> 5;
    const int n_weight_tiles    = (weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / tile_k);
    const int tile_size         = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;

    const size_t vtcm_budget                  = ctx->vtcm_size;
    const int    m_chunk_n_rows               = kparams->m_chunk;
    const int    n_chunk_n_cols               = kparams->n_chunk;
    const int    pipeline                     = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int    act_hvx                      = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div = &kparams->div_n_act_hvx;

    const struct htp_tensor * norm_w = (kparams->norm_w_idx != 0) ? octx->src[kparams->norm_w_idx] : NULL;
    const uint32_t norm_group_size   = norm_w ? (uint32_t) norm_w->ne[0] : (uint32_t) k_valid;
    const uint32_t norm_len_vtcm     = (norm_w && norm_w->ne[0] < (uint32_t) k_valid) ? (uint32_t) norm_w->ne[0] : (uint32_t) k;
    const size_t vtcm_norm_bytes     = norm_w ? htp_mm_fused_norm_vtcm_bytes(norm_len_vtcm) : 0;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_glu(&L, kernel_type, weight_type, k,
                                     m_chunk_n_rows, n_chunk_n_cols, pipeline, act_hvx, aligned_tile_size,
                                     dst_elem_size, (size_t) kparams->vtcm_scale_size, vtcm_norm_bytes);
    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-w8a8-mm-nx-glu: VTCM overflow: used %zu budget %zu, m %d k %d n %zu mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    void * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_weight[1], pipeline)
    };
    uint8_t * vtcm_act        = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    float   * vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    float   * vtcm_act_scales = VTCM_LAYOUT_PTR(float, base, L.off_act_scales);
    void    * vtcm_gate[2]    = {
        VTCM_LAYOUT_PTR(void, base, L.off_dst[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline)
    };
    void    * vtcm_up[2]      = {
        VTCM_LAYOUT_PTR(void, base, L.off_dst_up[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst_up[1], pipeline)
    };
    void    * vtcm_scratch[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline)
    };
    float   * vtcm_wt_scales_gate[2] = {
        VTCM_LAYOUT_PTR(float, base, L.off_wt_scales_gate[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_wt_scales_gate[1], pipeline)
    };
    float   * vtcm_wt_scales_up[2] = {
        VTCM_LAYOUT_PTR(float, base, L.off_wt_scales_up[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_wt_scales_up[1], pipeline)
    };
    void    * vtcm_res_out[2]   = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline)
    };

    const struct htp_tensor * s_gate = ((kparams->scale_mask & 1u) != 0) ? octx->src[3] : NULL;
    const struct htp_tensor * s_up   = ((kparams->scale_mask & 2u) != 0) ? octx->src[4] : NULL;
    const bool     gate_per_ch       = s_gate && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, 0));
    const bool     up_per_ch         = s_up   && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, 1));
    const uint32_t gate_ct_stride    = gate_per_ch ? 32u : 0u;
    const uint32_t up_ct_stride      = up_per_ch   ? 32u : 0u;
    const size_t   gate_scale_bytes  = s_gate ? (gate_per_ch ? (n * sizeof(float)) : sizeof(float)) : 0;
    const size_t   up_scale_bytes    = s_up   ? (up_per_ch   ? (n * sizeof(float)) : sizeof(float)) : 0;
    const size_t   gate_scale_off    = L.off_scale;
    const size_t   up_scale_off      = L.off_scale + (s_gate ? hex_round_up(gate_scale_bytes, 128) : 0);
    float *        vtcm_scale_gate   = VTCM_LAYOUT_PTR_OPTIONAL(float, base, gate_scale_off, s_gate != NULL);
    float *        vtcm_scale_up     = VTCM_LAYOUT_PTR_OPTIONAL(float, base, up_scale_off,   s_up != NULL);
    if (s_gate) {
        htp_mm_load_scale(octx->ctx->dma[0], vtcm_scale_gate, s_gate->data, gate_scale_bytes, !gate_per_ch);
    }
    if (s_up) {
        htp_mm_load_scale(octx->ctx->dma[0], vtcm_scale_up, s_up->data, up_scale_bytes, !up_per_ch);
    }
    const struct htp_tensor * norm_gate = (kparams->norm_glu_op != 0) ? octx->src[kparams->norm_w_idx + 1] : NULL;
    const dma_addr_t gate_dma_addr      = norm_gate ? norm_gate->data : 0;
    const size_t     gate_row_bytes     = norm_gate ? norm_gate->nb[1] : 0;
    const uint32_t   gate_elem_size     = norm_gate ? ((norm_gate->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float)) : 0;
    float * vtcm_norm = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, norm_w != NULL);
    if (norm_w) {
        const bool deinterleave_norm = (act_elem_size == sizeof(__fp16)) && !(norm_gate != NULL && norm_group_size == 128u);
        htp_mm_load_norm(octx->ctx->dma[0], vtcm_norm, vtcm_f32_act, norm_w, norm_group_size, deinterleave_norm);
    }

    if (L.lut_bytes > 0) {
        iq2xxs_lut_copy(base + L.off_lut);
    }

    int m_start = 0;
    int m_rows  = m;
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }
    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    FARF(HIGH, "hmx-w8a8-mm-nx-glu: glu %u ktype %d m %d (%d..%d) k %d n %zu wtype %d mc %d nc %d vtcm %zu/%zu",
         (unsigned) kparams->glu_op, (int) kernel_type, m, m_start, m_start + m_rows, k, n, weight_type,
         m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const size_t   res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
    const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);

    glu_state.vtcm_act_scales = vtcm_act_scales;
    glu_state.n_groups        = (uint32_t) n_groups;
    glu_state.dst_stride      = (uint32_t) res_out_stride_elems;
    glu_state.dst_elem_size   = dst_elem_size;

    hmx_w8a8_mm_nx_glu_2d_rt_t rt = {
        .octx      = octx,
        .L         = &L,
        .glu_state = glu_state,
        .act_p = {
            .ctx                = ctx,
            .vtcm_act_dst       = vtcm_act,
            .vtcm_act_scales    = vtcm_act_scales,
            .k_block            = k,
            .k_stride           = act_stride,
            .k_valid            = k_valid,
            .n_groups           = n_groups,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .use_fwht           = (kparams->flags & HTP_MM_FLAG_FWHT) != 0,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = gate_dma_addr,
            .gate_row_bytes     = gate_row_bytes,
            .gate_elem_size     = gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .rescale_p = {
            .weight_bias_offset = L.weight_bias_offset,
            .k_block            = (uint32_t) k,
            .n_groups           = (uint32_t) n_groups,
            .n_groups_div       = &n_groups_div,
            .aligned_tile_size  = (uint32_t) aligned_tile_size,
            .weight_type        = weight_type,
        },
        .vtcm_weight_raw      = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_act             = vtcm_act,
        .vtcm_gate            = { vtcm_gate[0], vtcm_gate[1] },
        .vtcm_up              = { vtcm_up[0], vtcm_up[1] },
        .vtcm_scratch         = { vtcm_scratch[0], vtcm_scratch[1] },
        .vtcm_wt_scales_gate  = { vtcm_wt_scales_gate[0], vtcm_wt_scales_gate[1] },
        .vtcm_wt_scales_up    = { vtcm_wt_scales_up[0], vtcm_wt_scales_up[1] },
        .vtcm_res_out         = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_scale_gate      = vtcm_scale_gate,
        .vtcm_scale_up        = vtcm_scale_up,
        .act_dma_addr         = act_dma_addr,
        .gate_dma_addr        = gate_dma_addr,
        .gate_row_bytes       = gate_row_bytes,
        .w_gate               = src_gate->data,
        .w_up                 = src_up->data,
        .dst_dma_addr         = dst->data,
        .w_gate_stride        = src_gate->nb[1],
        .w_up_stride          = src_up->nb[1],
        .dst_stride           = dst->nb[1] / dst_elem_size,
        .dst_row_bytes        = dst->nb[1],
        .dst_elem_size        = dst_elem_size,
        .res_out_stride_bytes = res_out_stride_bytes,
        .n                    = n,
        .m_start              = (size_t) m_start,
        .mr_end               = (size_t) (m_start + m_rows),
        .m_chunk_n_rows       = m_chunk_n_rows,
        .n_chunk_n_cols       = n_chunk_n_cols,
        .act_stride           = act_stride,
        .dst_cols             = (int) dst->ne[0],
        .n_k_tiles            = n_k_tiles,
        .n_weight_tiles       = n_weight_tiles,
        .tile_size            = tile_size,
        .aligned_tile_size    = aligned_tile_size,
        .n_groups             = n_groups,
        .act_elem_size        = act_elem_size,
        .n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols),
        .gate_ct_stride       = gate_ct_stride,
        .up_ct_stride         = up_ct_stride,
        .gate_per_ch          = gate_per_ch,
        .up_per_ch            = up_per_ch,
    };

    if (pipeline) {
        hmx_w8a8_mm_nx_glu_2d_pipe(&rt);
    } else {
        hmx_w8a8_mm_nx_glu_2d_seq(&rt);
    }

    return HTP_STATUS_OK;
}

typedef struct {
    struct htp_ops_context *              octx;
    const struct htp_mm_kernel_params *   kparams;
    const struct htp_mm_hmx_vtcm_layout * L;
    hmx_w8a8_act_params_t                 act_p;
    hmx_w8a8_rescale_weight_params_t      rescale_p;
    hmx_w8a8_output_params_t              out_p;
    void *                                vtcm_weight_raw[2];
    uint8_t *                             vtcm_act;
    void *                                vtcm_output[2];
    void *                                vtcm_scratch[2];
    void *                                vtcm_res_out[2];
    float *                               vtcm_scale;
    dma_addr_t                            act_dma_addr;
    dma_addr_t                            gate_dma_addr;
    size_t                                gate_row_bytes;
    size_t                                m_start;
    size_t                                mr_end;
    uint32_t                              n_weights;
    uint32_t                              act_elem_size;
    int                                   act_stride;
    int                                   m_chunk_n_rows;
    int                                   n_chunk_n_cols;
    int                                   n_k_tiles;
    int                                   n_groups;
} hmx_w8a8_mm_nx_2d_rt_t;

static __attribute__((noinline)) void hmx_w8a8_mm_nx_2d_pipe(hmx_w8a8_mm_nx_2d_rt_t * rt) {
    struct htp_ops_context *              octx              = rt->octx;
    struct htp_context *                  ctx               = octx->ctx;
    const struct htp_mm_kernel_params *   kparams           = rt->kparams;
    const struct htp_mm_hmx_vtcm_layout * L                 = rt->L;
    const uint32_t                        n_weights         = rt->n_weights;
    const size_t                          mr_end            = rt->mr_end;
    const int                             m_chunk_n_rows    = rt->m_chunk_n_rows;
    const int                             n_chunk_n_cols    = rt->n_chunk_n_cols;
    const int                             n_k_tiles         = rt->n_k_tiles;
    const int                             k                 = n_k_tiles << 5;
    const int                             n_groups          = rt->n_groups;

    hmx_w8a8_matmul_task_t task_slots[2];

    const bool preissue_p0 = L->can_preissue_weight && n_weights > 0
                             && octx->src[0] && octx->dsts[0] && octx->src[0]->ne[1] > 0;
    const int  p0_wtype             = preissue_p0 ? (int) octx->src[0]->type : 0;
    const int  p0_tile_size         = preissue_p0 ? (int) htp_tensor_get_tile_size(p0_wtype) : 0;
    const int  p0_aligned_tile_size = preissue_p0 ? (int) htp_tensor_get_tile_padded_size(p0_wtype) : 0;
    const int  p0_n_weight_tiles    = preissue_p0
        ? ((p0_wtype == HTP_TYPE_Q4_0) ? n_k_tiles : (k / (int) htp_tensor_get_tile_k(p0_wtype))) : 0;

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);

        if (preissue_p0) {
            const struct htp_tensor * src_w0    = octx->src[0];
            const size_t              n0        = src_w0->ne[1];
            const size_t              n_cols_A0 = hex_smin(n0, (size_t) n_chunk_n_cols);
            const uint32_t            height_A0 = hmx_ceil_div(n_cols_A0, 32) * p0_n_weight_tiles;
            dma_proxy_push(ctx->dma_proxy, dma_make_data(rt->vtcm_weight_raw[0], src_w0->data),
                           p0_aligned_tile_size, p0_tile_size, p0_tile_size, height_A0);
        }

        rt->act_p.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t p = 0; p < n_weights; p++) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            const int      p_wtype           = (int) src_w->type;
            const int      tile_size         = (int) htp_tensor_get_tile_size(p_wtype);
            const int      aligned_tile_size = (int) htp_tensor_get_tile_padded_size(p_wtype);
            const int      n_weight_tiles    = (p_wtype == HTP_TYPE_Q4_0) ? n_k_tiles : (k / (int) htp_tensor_get_tile_k(p_wtype));

            const dma_addr_t weight       = src_w->data;
            dma_queue *      weight_dma   = octx->ctx->dma[0];
            const dma_addr_t dst_dma_addr = dst->data;
            const size_t     n            = src_w->ne[1];
            if (n == 0) continue;
            const size_t   weight_stride        = src_w->nb[1];
            const size_t   dst_elem_size        = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const size_t   dst_stride           = dst->nb[1] / dst_elem_size;
            const size_t   dst_row_bytes        = dst->nb[1];
            const size_t   res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
            const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
            const int      dst_cols             = (int) dst->ne[0];
            const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);
            const bool     p_preissued          = (p == 0 && preissue_p0);

            const struct htp_tensor * p_scale = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 1 + p] : NULL;
            const bool     p_per_ch           = p_scale && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, p));
            const uint32_t p_ct_stride        = p_per_ch ? 32u : 0u;
            if (p_scale) {
                const size_t p_sbytes = p_per_ch ? (n * sizeof(float)) : sizeof(float);
                htp_mm_load_scale(weight_dma, rt->vtcm_scale, p_scale->data, p_sbytes, !p_per_ch);
            }

            rt->rescale_p.weight_type       = p_wtype;
            rt->rescale_p.aligned_tile_size = (uint32_t) aligned_tile_size;
            rt->rescale_p.w_scale_ct_stride = p_ct_stride;
            rt->out_p.dst_stride            = res_out_stride_elems;
            rt->out_p.dst_elem_size         = dst_elem_size;

            // Preamble: prime chunk 0 + dummy output writeback
            const size_t n_cols0 = hex_smin(n, (size_t) n_chunk_n_cols);
            if (!p_preissued) {
                const uint32_t height_A0 = hmx_ceil_div(n_cols0, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight),
                               aligned_tile_size, tile_size, tile_size, height_A0);
            }
            if (1 < n_chunk_cnt) {
                const size_t   n_cols_A1 = hex_smin(n - (size_t) n_chunk_n_cols, (size_t) n_chunk_n_cols);
                const uint32_t height_A1 = hmx_ceil_div(n_cols_A1, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[1], weight + (size_t) n_chunk_n_cols * weight_stride),
                               aligned_tile_size, tile_size, tile_size, height_A1);
            }

            void * raw0 = p_preissued ? (void *) dma_proxy_pop(ctx->dma_proxy).dst
                                      : (void *) dma_queue_pop(weight_dma).dst;
            rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0];
            rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);
            rt->rescale_p.src_raw         = raw0;
            rt->rescale_p.n_cols          = (uint32_t) n_cols0;
            rt->rescale_p.w_scale         = p_scale ? rt->vtcm_scale : NULL;
            hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

            hmx_w8a8_matmul_task_init(&task_slots[0], rt->vtcm_output[0],
                                      rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                      n_row_tiles,
                                      hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS),
                                      (uint32_t) n_k_tiles, (uint32_t) n_groups);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_slots[0]));

            dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

            if (2 < n_chunk_cnt) {
                const size_t   nc2       = 2u * (size_t) n_chunk_n_cols;
                const size_t   n_cols_p2 = hex_smin(n - nc2, (size_t) n_chunk_n_cols);
                const uint32_t height_p2 = hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight + nc2 * weight_stride),
                               aligned_tile_size, tile_size, tile_size, height_p2);
            }

            // Main loop: weight_dma FIFO invariant is [W(i), O(i-2), W(i+1)?]
            for (uint32_t i = 1; i < n_chunk_cnt; ++i) {
                const int    cur      = i & 1;
                const int    prev     = (i - 1) & 1;
                const size_t nc       = (size_t) i * n_chunk_n_cols;
                const size_t n_cols   = hex_smin(n - nc, (size_t) n_chunk_n_cols);
                const size_t nc_prev  = (size_t) (i - 1) * n_chunk_n_cols;
                const size_t n_cols_p = hex_smin(n - nc_prev, (size_t) n_chunk_n_cols);

                void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[cur];
                rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[cur] + L->weight_scales_offset);
                rt->rescale_p.src_raw         = curr_raw;
                rt->rescale_p.n_cols          = (uint32_t) n_cols;
                rt->rescale_p.w_scale         = p_scale ? (rt->vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

                hmx_queue_pop(ctx->hmx_queue);
                hmx_w8a8_matmul_task_init(&task_slots[cur], rt->vtcm_output[cur],
                                          rt->vtcm_act, rt->vtcm_scratch[cur], L->weight_bias_offset,
                                          n_row_tiles,
                                          hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS),
                                          (uint32_t) n_k_tiles, (uint32_t) n_groups);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task_slots[cur]));

                const int chunk_dst_cols = dst_cols - (int) nc_prev;
                if (chunk_dst_cols > 0) {
                    rt->out_p.dst                = rt->vtcm_res_out[prev];
                    rt->out_p.vtcm_src           = rt->vtcm_output[prev];
                    rt->out_p.vtcm_weight_scales = (const float *) ((const uint8_t *) rt->vtcm_scratch[prev] + L->weight_scales_offset);
                    rt->out_p.n_cols             = (int) n_cols_p;
                    rt->out_p.dst_cols           = chunk_dst_cols;
                    hmx_w8a8_transfer_output(octx, &rt->out_p);
                }

                dma_queue_pop(weight_dma);

                const int    vcols_o = hex_smin((int) n_cols_p, chunk_dst_cols);
                const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
                dma_queue_push(weight_dma,
                               dma_make_data(dst_dma_addr + (mr * dst_stride + nc_prev) * dst_elem_size, rt->vtcm_res_out[prev]),
                               dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);

                if (i + 2 < n_chunk_cnt) {
                    const size_t   nc_p2     = (size_t) (i + 2) * n_chunk_n_cols;
                    const size_t   n_cols_p2 = hex_smin(n - nc_p2, (size_t) n_chunk_n_cols);
                    const uint32_t height_p2 = hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles;
                    dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[(i + 2) & 1], weight + nc_p2 * weight_stride),
                                   aligned_tile_size, tile_size, tile_size, height_p2);
                }
            }

            // Epilogue: drain last chunk
            {
                const int    last        = (n_chunk_cnt - 1) & 1;
                const size_t nc_last     = (size_t) (n_chunk_cnt - 1) * n_chunk_n_cols;
                const size_t n_cols_last = hex_smin(n - nc_last, (size_t) n_chunk_n_cols);

                hmx_queue_pop(ctx->hmx_queue);

                const int chunk_dst_cols = dst_cols - (int) nc_last;
                if (chunk_dst_cols > 0) {
                    rt->out_p.dst                = rt->vtcm_res_out[last];
                    rt->out_p.vtcm_src           = rt->vtcm_output[last];
                    rt->out_p.vtcm_weight_scales = (const float *) ((const uint8_t *) rt->vtcm_scratch[last] + L->weight_scales_offset);
                    rt->out_p.n_cols             = (int) n_cols_last;
                    rt->out_p.dst_cols           = chunk_dst_cols;
                    hmx_w8a8_transfer_output(octx, &rt->out_p);
                }

                dma_queue_pop(weight_dma);
                const int    vcols_o = hex_smin((int) n_cols_last, chunk_dst_cols);
                const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
                dma_queue_push(weight_dma,
                               dma_make_data(dst_dma_addr + (mr * dst_stride + nc_last) * dst_elem_size, rt->vtcm_res_out[last]),
                               dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
                dma_queue_pop(weight_dma);
            }
        }
    }
}

static __attribute__((noinline)) void hmx_w8a8_mm_nx_2d_seq(hmx_w8a8_mm_nx_2d_rt_t * rt) {
    struct htp_ops_context *              octx              = rt->octx;
    struct htp_context *                  ctx               = octx->ctx;
    const struct htp_mm_kernel_params *   kparams           = rt->kparams;
    const struct htp_mm_hmx_vtcm_layout * L                 = rt->L;
    const uint32_t                        n_weights         = rt->n_weights;
    const size_t                          mr_end            = rt->mr_end;
    const int                             m_chunk_n_rows    = rt->m_chunk_n_rows;
    const int                             n_chunk_n_cols    = rt->n_chunk_n_cols;
    const int                             n_k_tiles         = rt->n_k_tiles;
    const int                             k                 = n_k_tiles << 5;
    const int                             n_groups          = rt->n_groups;

    hmx_w8a8_matmul_task_t task;
    rt->rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0];
    rt->rescale_p.dst_scales      = (float *) ((uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);
    rt->out_p.dst                 = rt->vtcm_res_out[0];
    rt->out_p.vtcm_src            = rt->vtcm_output[0];
    rt->out_p.vtcm_weight_scales  = (const float *) ((const uint8_t *) rt->vtcm_scratch[0] + L->weight_scales_offset);

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

        rt->act_p.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_p.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_p.n_rows       = (int) n_rows;
        hmx_w8a8_transfer_act(&rt->act_p);

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t p = 0; p < n_weights; p++) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            const int      p_wtype           = (int) src_w->type;
            const int      tile_size         = (int) htp_tensor_get_tile_size(p_wtype);
            const int      aligned_tile_size = (int) htp_tensor_get_tile_padded_size(p_wtype);
            const int      n_weight_tiles    = (p_wtype == HTP_TYPE_Q4_0) ? n_k_tiles : (k / (int) htp_tensor_get_tile_k(p_wtype));

            const dma_addr_t weight       = src_w->data;
            dma_queue *      weight_dma   = octx->ctx->dma[0];
            const dma_addr_t dst_dma_addr = dst->data;
            const size_t     n            = src_w->ne[1];
            if (n == 0) continue;
            const size_t   weight_stride        = src_w->nb[1];
            const size_t   dst_elem_size        = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const size_t   dst_stride           = dst->nb[1] / dst_elem_size;
            const size_t   dst_row_bytes        = dst->nb[1];
            const size_t   res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
            const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
            const int      dst_cols             = (int) dst->ne[0];
            const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);

            const struct htp_tensor * p_scale = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 1 + p] : NULL;
            const bool     p_per_ch           = p_scale && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, p));
            const uint32_t p_ct_stride        = p_per_ch ? 32u : 0u;
            if (p_scale) {
                const size_t p_sbytes = p_per_ch ? (n * sizeof(float)) : sizeof(float);
                htp_mm_load_scale(weight_dma, rt->vtcm_scale, p_scale->data, p_sbytes, !p_per_ch);
            }

            rt->rescale_p.weight_type       = p_wtype;
            rt->rescale_p.aligned_tile_size = (uint32_t) aligned_tile_size;
            rt->rescale_p.w_scale_ct_stride = p_ct_stride;
            rt->out_p.dst_stride            = res_out_stride_elems;
            rt->out_p.dst_elem_size         = dst_elem_size;

            if (n > 0) {
                const size_t   n_cols = hex_smin(n, (size_t) n_chunk_n_cols);
                const uint32_t height = hmx_ceil_div(n_cols, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight),
                               aligned_tile_size, tile_size, tile_size, height);
            }

            for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc          = (size_t) i * n_chunk_n_cols;
                const size_t n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
                const size_t n_row_tiles = hmx_ceil_div(n_rows, 64u);
                const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                if (i > 0) {
                    dma_queue_pop(weight_dma);
                }

                rt->rescale_p.src_raw = curr_raw;
                rt->rescale_p.n_cols  = (uint32_t) n_cols;
                rt->rescale_p.w_scale = p_scale ? (rt->vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                hmx_w8a8_rescale_weight_chunk(octx, &rt->rescale_p);

                const size_t nc_next = nc + (size_t) n_chunk_n_cols;
                if (nc_next < n) {
                    const size_t   n_cols_next = hex_smin(n - nc_next, (size_t) n_chunk_n_cols);
                    const uint32_t height_next = hmx_ceil_div(n_cols_next, 32) * n_weight_tiles;
                    dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], weight + nc_next * weight_stride),
                                   aligned_tile_size, tile_size, tile_size, height_next);
                }

                hmx_w8a8_matmul_task_init(&task, rt->vtcm_output[0], rt->vtcm_act, rt->vtcm_scratch[0], L->weight_bias_offset,
                                          n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles, (uint32_t) n_groups);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task));
                hmx_queue_pop(ctx->hmx_queue);

                int chunk_dst_cols = dst_cols - (int) nc;
                if (chunk_dst_cols > 0) {
                    rt->out_p.n_cols   = (int) n_cols;
                    rt->out_p.dst_cols = chunk_dst_cols;
                    hmx_w8a8_transfer_output(octx, &rt->out_p);
                }
                const int    vcols_o = hex_smin((int) n_cols, chunk_dst_cols);
                const size_t cbytes  = (vcols_o > 0) ? (size_t) vcols_o * dst_elem_size : 0;
                dma_queue_push(weight_dma,
                               dma_make_data(dst_dma_addr + (mr * dst_stride + nc) * dst_elem_size, rt->vtcm_res_out[0]),
                               dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
            }
            if (n_chunk_cnt > 0) {
                dma_queue_pop(weight_dma);
            }
        }
    }
}

int hmx_w8a8_mm_nx_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act  = octx->src[n_weights];

    const int        k             = (int) act->ne[0];
    const int        k_valid       = (int) act->ne[0];
    const int        m             = (int) (act->ne[1] * act->ne[2] * act->ne[3]);
    const uint32_t   act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int        act_stride    = (int) (act->nb[1] / act_elem_size);
    const dma_addr_t act_dma_addr  = act->data;

    const int32_t kernel_type = kparams->kernel_type;
    const int     n_groups    = kparams->hmx_n_groups;
    const struct fastdiv_values n_groups_div = kparams->div_hmx_n_groups;

    const int    n_k_tiles         = k >> 5;
    const int    vtcm_wtype        = (int) kparams->vtcm_wtype;
    const int    aligned_tile_size = (int) kparams->aligned_tile_size;
    const size_t vtcm_budget       = ctx->vtcm_size;

    const int m_chunk_n_rows                  = kparams->m_chunk;
    const int n_chunk_n_cols                  = kparams->n_chunk;
    const int pipeline                        = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int act_hvx                         = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div = &kparams->div_n_act_hvx;

    size_t max_dst_elem_size = sizeof(__fp16);
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t es = (octx->dsts[p]->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            if (es > max_dst_elem_size) max_dst_elem_size = es;
        }
    }

    const struct htp_tensor * norm_w = (kparams->norm_w_idx != 0) ? octx->src[kparams->norm_w_idx] : NULL;
    const uint32_t norm_group_size   = norm_w ? (uint32_t) norm_w->ne[0] : (uint32_t) k_valid;
    const uint32_t norm_len_vtcm     = (norm_w && norm_w->ne[0] < (uint32_t) k_valid) ? (uint32_t) norm_w->ne[0] : (uint32_t) k;
    const size_t vtcm_norm_bytes     = norm_w ? htp_mm_fused_norm_vtcm_bytes(norm_len_vtcm) : 0;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex_scaled(&L, kernel_type, vtcm_wtype, k,
                                           m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, aligned_tile_size, 0,
                                           (size_t) kparams->vtcm_scale_size, 0, max_dst_elem_size, vtcm_norm_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-w8a8-mm-nx-2d: VTCM overflow: used %zu budget %zu, m %d k %d mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    void    * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_weight[1], pipeline)
    };
    uint8_t * vtcm_act        = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    float   * vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    float   * vtcm_act_scales = VTCM_LAYOUT_PTR(float, base, L.off_act_scales);
    void    * vtcm_output[2]  = {
        VTCM_LAYOUT_PTR(void, base, L.off_dst[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline)
    };
    void    * vtcm_scratch[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline)
    };
    void    * vtcm_res_out[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline),
    };
    const struct htp_tensor * norm_gate = (kparams->norm_glu_op != 0) ? octx->src[kparams->norm_w_idx + 1] : NULL;
    const dma_addr_t gate_dma_addr      = norm_gate ? norm_gate->data : 0;
    const size_t     gate_row_bytes     = norm_gate ? norm_gate->nb[1] : 0;
    const uint32_t   gate_elem_size     = norm_gate ? ((norm_gate->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float)) : 0;
    float   * vtcm_scale      = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, kparams->scale_mask != 0);
    float   * vtcm_norm       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, norm_w != NULL);
    if (norm_w) {
        const bool deinterleave_norm = (act_elem_size == sizeof(__fp16)) && !(norm_gate != NULL && norm_group_size == 128u);
        htp_mm_load_norm(octx->ctx->dma[0], vtcm_norm, vtcm_f32_act, norm_w, norm_group_size, deinterleave_norm);
    }

    if (L.lut_bytes > 0) {
        iq2xxs_lut_copy(base + L.off_lut);
    }

    int m_start = 0;
    int m_rows  = m;
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    FARF(HIGH, "hmx-w8a8-mm-nx-2d: ktype %d n_weights %u m %d (%d..%d) k %d wtype %d mc %d nc %d vtcm %zu/%zu",
         (int) kernel_type, n_weights, m, m_start, m_start + m_rows, k, vtcm_wtype, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_w8a8_mm_nx_2d_rt_t rt = {
        .octx    = octx,
        .kparams = kparams,
        .L       = &L,
        .act_p = {
            .ctx                = ctx,
            .vtcm_act_dst       = vtcm_act,
            .vtcm_act_scales    = vtcm_act_scales,
            .k_block            = k,
            .k_stride           = act_stride,
            .k_valid            = k_valid,
            .n_groups           = n_groups,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .use_fwht           = (kparams->flags & HTP_MM_FLAG_FWHT) != 0,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = gate_dma_addr,
            .gate_row_bytes     = gate_row_bytes,
            .gate_elem_size     = gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .rescale_p = {
            .weight_bias_offset = L.weight_bias_offset,
            .k_block            = (uint32_t) k,
            .n_groups           = (uint32_t) n_groups,
            .n_groups_div       = &n_groups_div,
        },
        .out_p = {
            .vtcm_act_scales = vtcm_act_scales,
            .n_groups        = n_groups,
            .bias_elem_size  = sizeof(float),
        },
        .vtcm_weight_raw   = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_act          = vtcm_act,
        .vtcm_output       = { vtcm_output[0], vtcm_output[1] },
        .vtcm_scratch      = { vtcm_scratch[0], vtcm_scratch[1] },
        .vtcm_res_out      = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_scale        = vtcm_scale,
        .act_dma_addr      = act_dma_addr,
        .gate_dma_addr     = gate_dma_addr,
        .gate_row_bytes    = gate_row_bytes,
        .m_start           = (size_t) m_start,
        .mr_end            = (size_t) (m_start + m_rows),
        .n_weights         = n_weights,
        .act_elem_size     = act_elem_size,
        .act_stride        = act_stride,
        .m_chunk_n_rows    = m_chunk_n_rows,
        .n_chunk_n_cols    = n_chunk_n_cols,
        .n_k_tiles         = n_k_tiles,
        .n_groups          = n_groups,
    };

    if (pipeline) {
        hmx_w8a8_mm_nx_2d_pipe(&rt);
    } else {
        hmx_w8a8_mm_nx_2d_seq(&rt);
    }

    return HTP_STATUS_OK;
}

int hmx_w8a8_mm_id_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_id_2d_params_t * p) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    dma_queue * const               weight_dma       = p->weight_dma;
    const dma_addr_t * const        dsts             = p->dsts;
    const dma_addr_t                activation       = p->activation;
    const size_t                    act_elem_size    = p->act_elem_size;
    const size_t                    dst_elem_size    = p->dst_elem_size;
    const dma_addr_t * const        weights          = p->weights;
    const uint32_t                  n_weights        = p->n_weights;
    const int                       m                = p->m;
    const int                       k                = p->k;
    const int                       n                = p->n;
    const int                       k_valid          = p->k_valid;
    const int                       ne11             = p->ne11;
    const size_t                    act_nb1          = p->act_nb1;
    const size_t                    act_nb2          = p->act_nb2;
    const size_t                    dst_nb1          = p->dst_nb1;
    const size_t                    dst_nb2          = p->dst_nb2;
    const int                       weight_stride    = p->weight_stride;
    const int                       weight_type      = p->weight_type;
    const struct mmid_row_mapping * matrix_rows      = p->matrix_rows;
    const int                       cur_a            = p->cur_a;
    const int                       mapping_stride   = p->mapping_stride;
    const int                       m_start          = p->m_start;
    const int                       m_end            = p->m_end;
    const dma_addr_t * const        scale_addrs      = p->scale_addrs;
    const size_t * const            scale_bytes_arr  = p->scale_bytes_arr;
    const uint8_t * const           scale_per_ch_arr = p->scale_per_ch_arr;

    const int     tile_size         = kparams->tile_size;
    const int     aligned_tile_size = kparams->aligned_tile_size;
    const int32_t kernel_type       = kparams->kernel_type;

    const int mr_limit     = hex_smin(m, m_end);
    const int m_valid_core = mr_limit - m_start;
    if (m_valid_core <= 0 || n_weights == 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return 0;
    }

    const int m_core_padded = hex_align_up(m_valid_core, 64);

    const uint32_t n_groups       = kparams->hmx_n_groups;
    const uint32_t n_k_tiles      = (uint32_t) k / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t n_weight_tiles = (uint32_t) k / htp_tensor_get_tile_k(weight_type);
    const struct fastdiv_values n_groups_div = kparams->div_hmx_n_groups;

    size_t vtcm_scale_bytes = 0;
    if (scale_addrs && scale_bytes_arr) {
        for (uint32_t w = 0; w < n_weights; ++w) {
            if (scale_addrs[w] != 0 && scale_bytes_arr[w] > 0) {
                const size_t sb = hex_align_up(scale_bytes_arr[w], 128);
                if (sb > vtcm_scale_bytes) {
                    vtcm_scale_bytes = sb;
                }
            }
        }
    }
    const bool has_any_scale = (vtcm_scale_bytes > 0);

    const size_t vtcm_budget = ctx->vtcm_size;
    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0, vtcm_used = 0;
    int act_hvx = 0;
    if (!htp_mm_hmx_solve_2d_params_ex_scaled(
            kernel_type, weight_type, (uint32_t) k, (uint32_t) m_core_padded,
            (uint32_t) n, (uint32_t) m_core_padded, (uint32_t) m_core_padded,
            (int) octx->n_hvx, /*pipeline=*/false, /*is_matmul_id=*/true,
            (uint32_t) aligned_tile_size, /*bias_size=*/0, vtcm_scale_bytes, 0, 0, dst_elem_size, vtcm_budget,
            &m_chunk_n_rows, &n_chunk_n_cols, &act_hvx, &vtcm_used)) {
        FARF(ERROR, "hmx-w8a8-mm-id-2d: VTCM too small: m %d k %d n %d budget %zu", m_core_padded, k, n, vtcm_budget);
        return -1;
    }

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex_scaled(
        &L, kernel_type, weight_type, (uint32_t) k,
        m_chunk_n_rows, n_chunk_n_cols, 1, /*pipeline=*/false,
        (uint32_t) act_hvx, (uint32_t) aligned_tile_size, 0, vtcm_scale_bytes, 0, dst_elem_size, 0);

    uint8_t * const base      = (uint8_t *) ctx->vtcm_base;
    void    * vtcm_weight     = VTCM_LAYOUT_PTR(void, base, L.off_weight[0]);
    uint8_t * vtcm_act        = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    float   * vtcm_act_scales = VTCM_LAYOUT_PTR(float, base, L.off_act_scales);
    float   * vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    void    * vtcm_output     = VTCM_LAYOUT_PTR(void, base, L.off_dst[0]);
    void    * vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    uint8_t * vtcm_res_out    = VTCM_LAYOUT_PTR(uint8_t, base, L.off_res_out[0]);
    float   * vtcm_scale      = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, has_any_scale);
    if (L.lut_bytes > 0) {
        iq2xxs_lut_copy(base + L.off_lut);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const struct fastdiv_values act_hvx_div = init_fastdiv_values((uint32_t) act_hvx);
    const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);
    const size_t   res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
    hmx_w8a8_matmul_task_t task;

    hmx_w8a8_act_gathered_params_t act_p = {
        .ctx                = ctx,
        .vtcm_act_dst       = vtcm_act,
        .vtcm_act_scales    = vtcm_act_scales,
        .act_dma_addr       = activation,
        .act_elem_size      = (uint32_t) act_elem_size,
        .k_block            = k,
        .k_valid            = k_valid,
        .n_groups           = (int) n_groups,
        .matrix_rows        = matrix_rows,
        .cur_a              = cur_a,
        .mapping_stride     = mapping_stride,
        .ne11               = ne11,
        .nb11               = act_nb1,
        .nb12               = act_nb2,
        .n_hvx              = act_hvx,
        .act_hvx_div        = &act_hvx_div,
        .ne11_div           = &kparams->div_ne1,
        .vtcm_f32_act       = vtcm_f32_act,
        .vtcm_f32_act_bytes = L.act_f32_bytes,
        .use_fwht           = (kparams->flags & HTP_MM_FLAG_FWHT) != 0,
    };
    hmx_w8a8_rescale_weight_params_t rescale_p = {
        .vtcm_weight_buf    = vtcm_scratch0,
        .weight_bias_offset = L.weight_bias_offset,
        .dst_scales         = (float *) ((uint8_t *) vtcm_scratch0 + L.weight_scales_offset),
        .k_block            = (uint32_t) k,
        .n_groups           = n_groups,
        .n_groups_div       = &n_groups_div,
        .aligned_tile_size  = (uint32_t) aligned_tile_size,
        .weight_type        = weight_type,
    };
    hmx_w8a8_output_params_t out_p = {
        .dst                = vtcm_res_out,
        .vtcm_src           = vtcm_output,
        .vtcm_act_scales    = vtcm_act_scales,
        .vtcm_weight_scales = (const float *) ((const uint8_t *) vtcm_scratch0 + L.weight_scales_offset),
        .n_groups           = (int) n_groups,
        .dst_stride         = res_out_stride_elems,
        .dst_elem_size      = dst_elem_size,
        .bias_elem_size     = sizeof(float),
    };

    const bool preissue_p0 = L.can_preissue_weight && n > 0 && n_weights > 0;

    for (size_t mr = (size_t) m_start; mr < (size_t) mr_limit; mr += m_chunk_n_rows) {
        const size_t n_rows         = hex_smin((size_t) mr_limit - mr, m_chunk_n_rows);
        const size_t n_row_tiles    = hmx_ceil_div(n_rows, 64u);
        const bool   overlap_w_next = (n_rows <= 200u);

        if (preissue_p0) {
            const size_t   n_cols0 = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height0 = hmx_ceil_div(n_cols0, 32) * n_weight_tiles;
            dma_proxy_push(ctx->dma_proxy, dma_make_data(vtcm_weight, weights[0]),
                           aligned_tile_size, tile_size, tile_size, height0);
        }

        act_p.start_row = (int) mr;
        act_p.n_rows    = (int) n_rows;
        hmx_w8a8_transfer_act_gathered(&act_p);

        out_p.n_rows = (int) n_rows;

        for (uint32_t w = 0; w < n_weights; ++w) {
            const dma_addr_t weight_p    = weights[w];
            const dma_addr_t dst_p       = dsts[w];
            const bool       p_preissued = (w == 0 && preissue_p0);
            const bool       p_has_scale = (scale_addrs && scale_bytes_arr && scale_addrs[w] != 0 && scale_bytes_arr[w] > 0);
            const bool       p_per_ch    = p_has_scale && scale_per_ch_arr && (scale_per_ch_arr[w] != 0);
            const uint32_t   p_ct_stride = p_per_ch ? 32u : 0u;
            if (p_has_scale) {
                htp_mm_load_scale(weight_dma, vtcm_scale, scale_addrs[w], scale_bytes_arr[w], !p_per_ch);
            }

            rescale_p.w_scale_ct_stride = p_ct_stride;

            if (n > 0 && !p_preissued) {
                const size_t   n_cols = hex_smin((size_t) n, n_chunk_n_cols);
                const uint32_t height = hmx_ceil_div(n_cols, 32) * n_weight_tiles;
                dma_queue_push(weight_dma, dma_make_data(vtcm_weight, weight_p),
                               aligned_tile_size, tile_size, tile_size, height);
            }

            for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc          = (size_t) i * n_chunk_n_cols;
                const size_t n_cols      = hex_smin((size_t) n - nc, n_chunk_n_cols);
                const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                void * curr_raw;
                if (i == 0 && p_preissued) {
                    curr_raw = (void *) dma_proxy_pop(ctx->dma_proxy).dst;
                } else {
                    curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                }
                if (overlap_w_next && i > 0) {
                    for (size_t s = 0; s < n_rows; ++s) {
                        dma_queue_pop(weight_dma);
                    }
                }

                rescale_p.src_raw = curr_raw;
                rescale_p.n_cols  = (uint32_t) n_cols;
                rescale_p.w_scale = p_has_scale ? (vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                hmx_w8a8_rescale_weight_chunk(octx, &rescale_p);

                const size_t nc_next = nc + n_chunk_n_cols;
                if (overlap_w_next && nc_next < (size_t) n) {
                    const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                    const uint32_t height_next = hmx_ceil_div(n_cols_next, 32) * n_weight_tiles;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_weight, weight_p + nc_next * weight_stride),
                                   aligned_tile_size, tile_size, tile_size, height_next);
                }

                hmx_w8a8_matmul_task_init(&task, vtcm_output, vtcm_act, vtcm_scratch0, L.weight_bias_offset,
                                          n_row_tiles, n_col_tiles, n_k_tiles, n_groups);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_w8a8_matmul_worker, &task));
                hmx_queue_pop(ctx->hmx_queue);

                out_p.n_cols   = (int) n_cols;
                out_p.dst_cols = (int) n_cols;
                hmx_w8a8_transfer_output(octx, &out_p);

                if (overlap_w_next) {
                    push_scattered_dst_rows(
                        weight_dma, dst_p + nc * dst_elem_size, vtcm_res_out,
                        (uint32_t) mr, (uint32_t) n_rows, res_out_stride_bytes, n_cols * dst_elem_size,
                        matrix_rows, (uint32_t) cur_a, (uint32_t) mapping_stride, dst_nb1, dst_nb2);
                } else {
                    sync_scattered_dst_rows(
                        weight_dma, dst_p + nc * dst_elem_size, vtcm_res_out,
                        (uint32_t) mr, (uint32_t) n_rows, res_out_stride_bytes, n_cols * dst_elem_size,
                        matrix_rows, (uint32_t) cur_a, (uint32_t) mapping_stride, dst_nb1, dst_nb2);
                    if (nc_next < (size_t) n) {
                        const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                        const uint32_t height_next = hmx_ceil_div(n_cols_next, 32) * n_weight_tiles;
                        dma_queue_push(weight_dma, dma_make_data(vtcm_weight, weight_p + nc_next * weight_stride),
                                       aligned_tile_size, tile_size, tile_size, height_next);
                    }
                }
            }
            if (overlap_w_next && n_chunk_cnt > 0) {
                for (size_t s = 0; s < n_rows; ++s) {
                    dma_queue_pop(weight_dma);
                }
            }
        }
    }

    return 0;
}

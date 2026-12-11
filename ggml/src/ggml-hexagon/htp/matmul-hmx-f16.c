#include "matmul-hmx-f16.h"
#include "hmx-mm-f16-kernels.h"

// --- F16 HMX Threaded Helpers ---

static void hmx_f16_dequant_weight_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    tiled_dequantize_state_t * state = (tiled_dequantize_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < (unsigned int) state->n_tasks; task_id += n) {
        const uint32_t start = task_id * state->n_tiles_per_task;
        if (start >= state->n_tot_tiles) {
            break;
        }
        const uint32_t end = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        state->task_fn(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void hmx_f16_transfer_output_row_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    output_transfer_task_state_t * st = (output_transfer_task_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    int start_chunk_idx = i * st->n_chunks_per_task;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);

    for (unsigned int task_id = i; task_id < (unsigned int) st->n_tasks; task_id += n) {
        const uint32_t chunk_idx = task_id * st->n_chunks_per_task;
        if (chunk_idx >= st->n_tot_chunks) {
            continue;
        }
        const uint32_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        void *       dst  = (uint8_t *) st->dst + (size_t) chunk_idx * st->dst_stride * st->dst_elem_size;
        const void * bias = st->bias ? ((const uint8_t *) st->bias + (size_t) chunk_idx * st->bias_stride * st->bias_elem_size) : NULL;
        st->col_chunk_fn(dst, bias, st->vtcm_src, chunk_idx, chunk_size,
                         st->n_cols, st->n_cols, st->dst_stride, st->bias_stride, st->dst_cols, st->bias_elem_size,
                         st->w_scale, st->w_scale_c_mask);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);
}

typedef struct {
    __fp16 *      dst;
    dma_addr_t    act_dma_addr;
    dma_addr_t    gate_dma_addr;
    size_t        gate_row_bytes;
    uint32_t      gate_elem_size;
    uint32_t      norm_group_size;
    uint8_t       norm_glu_op;
    float *       vtcm_f32_act;
    uint32_t      n_tasks;
    uint32_t      n_tot_chunks;
    uint32_t      n_chunks_per_task;
    uint32_t      k_block;
    uint32_t      k_stride;
    uint32_t      k_valid;
    size_t        vtcm_f32_act_bytes_per_hvx;
    uint32_t      step_rows;
    uint32_t      step_rows_shift;
    uint32_t      act_elem_size;  // 4=F32 src1, 2=F16 src1
    const float * vtcm_norm;
    float         norm_eps;
} hmx_f16_act_state_t;

typedef struct {
    __fp16 *              dst;
    dma_addr_t            act_dma_addr;
    float *               vtcm_f32_act;
    uint32_t              n_rows;
    uint32_t              k_block;
    uint32_t              k_stride;
    uint32_t              k_valid;
    uint32_t              n_col_chunks;
    struct fastdiv_values n_hvx_div;
    size_t                vtcm_f32_act_bytes;
    uint32_t              step_rows;
    uint32_t              step_rows_shift;
    uint32_t              act_elem_size;
} hmx_f16_act_col_state_t;

static void hmx_f16_transfer_act_col_chunk(
        dma_queue * dma_q,
        __fp16 * restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_chunk_valid,
        uint32_t c_first,
        uint32_t c_len,
        uint8_t * act_spad,
        uint32_t act_elem_size,
        struct htp_thread_trace * tr,
        uint32_t step_rows,
        uint32_t step_rows_shift) {
    const uint32_t R             = step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);
    const uint32_t n_steps       = n_rows_padded >> step_rows_shift;

    const bool   act_is_f16     = (act_elem_size == sizeof(__fp16));
    const size_t row_bytes      = (size_t) c_len * act_elem_size;
    const size_t src_row_bytes  = (size_t) k_stride * act_elem_size;
    const size_t width_bytes    = (size_t) k_chunk_valid * act_elem_size;
    const size_t src_col_offset = (size_t) c_first * act_elem_size;

    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(act_spad, act_dma_addr + src_col_offset),
                       row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
    }
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t  nrows_to_fetch = hex_smin(n_rows - next_r, R);
            uint8_t * next_buf       = act_spad + 1 * R * row_bytes;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * src_row_bytes + src_col_offset),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t  r        = s << step_rows_shift;
        uint8_t * curr_buf = act_spad;

        if (r < n_rows) {
            curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        if (act_is_f16) {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t       row_idx  = r + (p << 1);
                const __fp16 * pair_buf = (const __fp16 *) (curr_buf + (p << 1) * row_bytes);
                bool           r0_valid = ((row_idx + 0) < n_rows);
                bool           r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_f16_to_f16_col_chunk(
                    vtcm_dst, pair_buf, pair_buf + c_len, row_idx, k_block, c_first, c_len, k_chunk_valid, r0_valid, r1_valid);
            }
        } else {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t      row_idx  = r + (p << 1);
                const float * pair_buf = (const float *) (curr_buf + (p << 1) * row_bytes);
                bool          r0_valid = ((row_idx + 0) < n_rows);
                bool          r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_fp32_to_fp16_col_chunk(
                    vtcm_dst, pair_buf, pair_buf + c_len, row_idx, k_block, c_first, c_len, k_chunk_valid, r0_valid, r1_valid);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes + src_col_offset),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
}

static void hmx_f16_transfer_act_col_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    hmx_f16_act_col_state_t * st = (hmx_f16_act_col_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    uint32_t n_blocks = st->k_block / 32;
    uint32_t b_first;
    uint32_t b_last;
    if (st->act_elem_size == sizeof(__fp16)) {
        uint32_t n_pairs = n_blocks / 2;
        b_first = fastdiv(n_pairs * i, &st->n_hvx_div) * 2;
        b_last  = fastdiv(n_pairs * (i + 1), &st->n_hvx_div) * 2;
    } else {
        b_first = fastdiv(n_blocks * i, &st->n_hvx_div);
        b_last  = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    }
    uint32_t c_first = b_first * 32;
    uint32_t c_last  = b_last * 32;
    uint32_t c_len   = c_last - c_first;

    if (c_len == 0) {
        return;
    }

    uint32_t k_chunk_valid = 0;
    if (st->k_valid > c_first) {
        k_chunk_valid = hex_smin(st->k_valid, c_last) - c_first;
    }

    size_t    scratch_bytes_per_hvx = hex_align_down(fastdiv(st->vtcm_f32_act_bytes, &st->n_hvx_div), 128);
    uint8_t * act_spad              = (uint8_t *) st->vtcm_f32_act + i * scratch_bytes_per_hvx;

    hmx_f16_transfer_act_col_chunk(
        th->dma_q, st->dst, st->act_dma_addr, st->n_rows, st->k_block, st->k_stride, k_chunk_valid,
        c_first, c_len, act_spad, st->act_elem_size, tr, st->step_rows, st->step_rows_shift);
}

static void hmx_f16_transfer_act_rows(
        dma_queue * dma_q,
        __fp16 * restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_valid,
        uint8_t * act_spad,
        uint32_t act_elem_size,
        const float * vtcm_norm,
        float norm_eps,
        struct htp_thread_trace * tr,
        uint32_t step_rows,
        uint32_t step_rows_shift) {
    const uint32_t R             = step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);
    const uint32_t n_steps       = n_rows_padded >> step_rows_shift;

    const bool   act_is_f16    = (act_elem_size == sizeof(__fp16));
    const size_t row_bytes     = (size_t) k_block * act_elem_size;
    const size_t src_row_bytes = (size_t) k_stride * act_elem_size;
    const size_t width_bytes   = (size_t) k_valid * act_elem_size;

    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(act_spad, act_dma_addr),
                       row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
    }
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t  nrows_to_fetch = hex_smin(n_rows - next_r, R);
            uint8_t * next_buf       = act_spad + 1 * R * row_bytes;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t  r        = s << step_rows_shift;
        uint8_t * curr_buf = act_spad;

        if (r < n_rows) {
            curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        if (act_is_f16) {
            if (vtcm_norm != NULL && r < n_rows) {
                hvx_rms_norm_mul_rows_f16(curr_buf, row_bytes, hex_smin(n_rows - r, R), k_valid, vtcm_norm, norm_eps);
            }
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t       row_idx  = r + (p << 1);
                const __fp16 * pair_buf = (const __fp16 *) (curr_buf + (p << 1) * row_bytes);
                bool           r0_valid = ((row_idx + 0) < n_rows);
                bool           r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_f16_to_f16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        } else {
            if (vtcm_norm != NULL && r < n_rows) {
                hvx_rms_norm_mul_rows_f32(curr_buf, row_bytes, hex_smin(n_rows - r, R), k_valid, vtcm_norm, norm_eps);
            }
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t      row_idx  = r + (p << 1);
                const float * pair_buf = (const float *) (curr_buf + (p << 1) * row_bytes);
                bool          r0_valid = ((row_idx + 0) < n_rows);
                bool          r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_fp32_to_fp16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
}

static void hmx_f16_transfer_act_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_f16_act_state_t * st = (hmx_f16_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < (unsigned int) st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        __fp16 *         dst          = st->dst + chunk_idx * st->k_block;
        const dma_addr_t act_dma_addr = st->act_dma_addr + (size_t) chunk_idx * st->k_stride * st->act_elem_size;

        uint8_t * act_spad = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        hmx_f16_transfer_act_rows(
            th->dma_q, dst, act_dma_addr, chunk_size, st->k_block, st->k_stride, st->k_valid, act_spad, st->act_elem_size,
            st->vtcm_norm, st->norm_eps, tr, st->step_rows, st->step_rows_shift);
    }
}

#define DEFINE_HMX_F16_TRANSFER_ACT_NORM_GLU(SFX, ACT_T, PAIR_FN)                                                   \
static void hmx_f16_transfer_act_norm_glu_##SFX(                                                                    \
        dma_queue * dma_q,                                                                                          \
        const hmx_f16_act_state_t * st,                                                                             \
        __fp16 * restrict vtcm_dst,                                                                                 \
        dma_addr_t act_dma_addr,                                                                                    \
        dma_addr_t gate_dma_addr,                                                                                   \
        uint32_t n_rows,                                                                                            \
        uint8_t * act_spad,                                                                                         \
        struct htp_thread_trace * tr) {                                                                             \
    const uint32_t R                = st->step_rows;                                                                \
    const uint32_t n_rows_padded    = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);                                 \
    const uint32_t n_steps          = n_rows_padded >> st->step_rows_shift;                                         \
    const uint32_t k_block          = st->k_block;                                                                  \
    const uint32_t k_valid          = st->k_valid;                                                                  \
    const size_t   row_bytes        = (size_t) k_block * sizeof(ACT_T);                                             \
    const size_t   src_row_bytes    = (size_t) st->k_stride * sizeof(ACT_T);                                        \
    const size_t   width_bytes      = (size_t) k_valid * sizeof(ACT_T);                                             \
    const size_t   gate_esize       = st->gate_elem_size;                                                           \
    const size_t   gate_row_vtcm    = (size_t) k_block * gate_esize;                                                \
    const size_t   gate_src_stride  = st->gate_row_bytes;                                                           \
    const size_t   gate_width_bytes = (size_t) k_valid * gate_esize;                                                \
    const size_t   slot_bytes       = (size_t) R * (row_bytes + gate_row_vtcm);                                     \
    const bool     double_buf       = (st->vtcm_f32_act_bytes_per_hvx >= 2u * slot_bytes);                          \
    const bool     gate_is_f16      = (gate_esize == sizeof(__fp16));                                               \
    uint8_t *      act_slot0        = act_spad;                                                                     \
    uint8_t *      gate_slot0       = act_spad + (size_t) R * row_bytes;                                            \
    uint8_t *      act_slot1        = act_spad + slot_bytes;                                                        \
    uint8_t *      gate_slot1       = act_slot1 + (size_t) R * row_bytes;                                           \
    if (double_buf) {                                                                                               \
        if (n_steps > 0u && n_rows > 0u) {                                                                          \
            uint32_t nf = hex_smin(n_rows, R);                                                                      \
            dma_queue_push(dma_q, dma_make_data(act_slot0, act_dma_addr),                                           \
                           row_bytes, src_row_bytes, width_bytes, nf);                                              \
            dma_queue_push(dma_q, dma_make_data(gate_slot0, gate_dma_addr),                                         \
                           gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                   \
        }                                                                                                           \
        if (n_steps > 1u && R < n_rows) {                                                                           \
            uint32_t nf = hex_smin(n_rows - R, R);                                                                  \
            dma_queue_push(dma_q, dma_make_data(act_slot1, act_dma_addr + (size_t) R * src_row_bytes),              \
                           row_bytes, src_row_bytes, width_bytes, nf);                                              \
            dma_queue_push(dma_q, dma_make_data(gate_slot1, gate_dma_addr + (size_t) R * gate_src_stride),          \
                           gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                                   \
        }                                                                                                           \
    }                                                                                                               \
    for (uint32_t s = 0u; s < n_steps; ++s) {                                                                       \
        const uint32_t r          = s << st->step_rows_shift;                                                       \
        uint8_t *      curr_buf   = act_slot0;                                                                      \
        uint8_t *      curr_gate  = gate_slot0;                                                                     \
        if (r < n_rows) {                                                                                           \
            if (double_buf) {                                                                                       \
                curr_buf  = (uint8_t *) dma_queue_pop(dma_q).dst;                                                   \
                curr_gate = (uint8_t *) dma_queue_pop(dma_q).dst;                                                   \
            } else {                                                                                                \
                uint32_t nf = hex_smin(n_rows - r, R);                                                              \
                dma_queue_push(dma_q, dma_make_data(act_slot0, act_dma_addr + (size_t) r * src_row_bytes),          \
                               row_bytes, src_row_bytes, width_bytes, nf);                                          \
                dma_queue_push(dma_q, dma_make_data(gate_slot0, gate_dma_addr + (size_t) r * gate_src_stride),      \
                               gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                               \
                curr_buf  = (uint8_t *) dma_queue_pop(dma_q).dst;                                                   \
                curr_gate = (uint8_t *) dma_queue_pop(dma_q).dst;                                                   \
            }                                                                                                       \
        }                                                                                                           \
        const uint32_t valid_rows = (r < n_rows) ? hex_smin(n_rows - r, R) : 0u;                                    \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);                                                     \
        if (valid_rows > 0u) {                                                                                      \
            hvx_rms_norm_mul_glu_rows_##SFX(                                                                        \
                curr_buf, row_bytes, curr_gate, gate_row_vtcm,                                                      \
                valid_rows, k_valid, st->norm_group_size,                                                           \
                st->vtcm_norm, st->norm_eps, st->norm_glu_op, gate_is_f16);                                         \
        }                                                                                                           \
        for (uint32_t p = 0u; p < (R >> 1); ++p) {                                                                  \
            uint32_t      row_idx  = r + (p << 1);                                                                  \
            const ACT_T * pair_buf = (const ACT_T *) (curr_buf + (p << 1) * row_bytes);                             \
            bool          r0_valid = ((row_idx + 0u) < n_rows);                                                     \
            bool          r1_valid = ((row_idx + 1u) < n_rows);                                                     \
            PAIR_FN(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);         \
        }                                                                                                           \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);                                                      \
        if (double_buf) {                                                                                           \
            uint32_t next_r = (s + 2u) << st->step_rows_shift;                                                      \
            if (next_r < n_rows) {                                                                                  \
                uint32_t nf = hex_smin(n_rows - next_r, R);                                                         \
                dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes),      \
                               row_bytes, src_row_bytes, width_bytes, nf);                                          \
                dma_queue_push(dma_q, dma_make_data(curr_gate, gate_dma_addr + (size_t) next_r * gate_src_stride),  \
                               gate_row_vtcm, gate_src_stride, gate_width_bytes, nf);                               \
            }                                                                                                       \
        }                                                                                                           \
    }                                                                                                               \
}

DEFINE_HMX_F16_TRANSFER_ACT_NORM_GLU(f16, __fp16, transfer_activation_row_pair_f16_to_f16)
DEFINE_HMX_F16_TRANSFER_ACT_NORM_GLU(f32, float,  transfer_activation_row_pair_fp32_to_fp16)

static void hmx_f16_transfer_act_norm_glu_f16_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_f16_act_state_t * st = (hmx_f16_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < (unsigned int) st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        __fp16 *         dst           = st->dst + chunk_idx * st->k_block;
        const dma_addr_t act_dma_addr  = st->act_dma_addr + (size_t) chunk_idx * st->k_stride * sizeof(__fp16);
        const dma_addr_t gate_dma_addr = st->gate_dma_addr + (size_t) chunk_idx * st->gate_row_bytes;
        uint8_t *        act_spad      = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        hmx_f16_transfer_act_norm_glu_f16(th->dma_q, st, dst, act_dma_addr, gate_dma_addr, (uint32_t) chunk_size, act_spad, tr);
    }
}

static void hmx_f16_transfer_act_norm_glu_f32_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_f16_act_state_t * st = (hmx_f16_act_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    for (unsigned int task_id = i; task_id < (unsigned int) st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        __fp16 *         dst           = st->dst + chunk_idx * st->k_block;
        const dma_addr_t act_dma_addr  = st->act_dma_addr + (size_t) chunk_idx * st->k_stride * sizeof(float);
        const dma_addr_t gate_dma_addr = st->gate_dma_addr + (size_t) chunk_idx * st->gate_row_bytes;
        uint8_t *        act_spad      = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;
        hmx_f16_transfer_act_norm_glu_f32(th->dma_q, st, dst, act_dma_addr, gate_dma_addr, (uint32_t) chunk_size, act_spad, tr);
    }
}

typedef struct {
    const struct mmid_row_mapping * matrix_rows;
    __fp16 *                        dst;
    dma_addr_t                      act_dma_addr;
    float *                         vtcm_f32_act;
    size_t                          vtcm_f32_act_bytes_per_hvx;
    size_t                          act_elem_size;
    uint32_t                        n_rows;
    uint32_t                        mc_pad;
    uint32_t                        n_chunks_per_task;
    uint32_t                        k_block;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    uint32_t                        ne11;
    struct fastdiv_values           ne11_div;
    size_t                          nb11;
    size_t                          nb12;
    uint32_t                        start_row;
    uint32_t                        k_valid;
} hmx_f16_act_gathered_state_t;

static void hmx_f16_transfer_act_gathered_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    hmx_f16_act_gathered_state_t * st = (hmx_f16_act_gathered_state_t *) data;
    struct htp_thread_trace * tr = th->trace;
    dma_queue * dma_q = th->dma_q;

    const uint32_t vtcm_start_row = i * st->n_chunks_per_task;
    if (vtcm_start_row >= st->mc_pad) {
        return;
    }
    const uint32_t vtcm_end_row = hex_smin(vtcm_start_row + st->n_chunks_per_task, st->mc_pad);
    const bool     act_is_f16   = (st->act_elem_size == sizeof(__fp16));
    const size_t   row_bytes    = (size_t) st->k_block * st->act_elem_size;
    const size_t   valid_bytes  = (size_t) st->k_valid * st->act_elem_size;
    const size_t   slot_bytes   = 2u * row_bytes;
    const bool     double_buf   = (st->vtcm_f32_act_bytes_per_hvx >= 2u * slot_bytes);
    uint8_t *      act_spad     = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_hvx;

    if (double_buf) {
        if (vtcm_start_row < st->n_rows) {
            const uint32_t nrows = hex_smin(st->n_rows - vtcm_start_row, 2u);
            push_gathered_act_rows(dma_q, act_spad, st->act_dma_addr, nrows, st->start_row, vtcm_start_row,
                                   row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                   st->ne11, &st->ne11_div, st->nb11, st->nb12);
        }
        const uint32_t r1 = vtcm_start_row + 2u;
        if (r1 < vtcm_end_row && r1 < st->n_rows) {
            const uint32_t nrows = hex_smin(st->n_rows - r1, 2u);
            push_gathered_act_rows(dma_q, act_spad + slot_bytes, st->act_dma_addr, nrows, st->start_row, r1,
                                   row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                   st->ne11, &st->ne11_div, st->nb11, st->nb12);
        }
    }

    uint32_t step = 0;
    for (uint32_t r = vtcm_start_row; r < vtcm_end_row; r += 2u, ++step) {
        uint8_t *      curr_buf   = act_spad + (double_buf ? (step & 1u) * slot_bytes : 0u);
        const uint32_t valid_rows = (r < st->n_rows) ? hex_smin(st->n_rows - r, 2u) : 0u;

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

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        if (act_is_f16) {
            const __fp16 * pair_buf = (const __fp16 *) curr_buf;
            transfer_activation_row_pair_f16_to_f16(
                st->dst, pair_buf, pair_buf + st->k_block, r, st->k_block, st->k_valid,
                valid_rows >= 1u, valid_rows >= 2u);
        } else {
            const float * pair_buf = (const float *) curr_buf;
            transfer_activation_row_pair_fp32_to_fp16(
                st->dst, pair_buf, pair_buf + st->k_block, r, st->k_block, st->k_valid,
                valid_rows >= 1u, valid_rows >= 2u);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        if (double_buf) {
            const uint32_t next_r = r + 4u;
            if (next_r < vtcm_end_row && next_r < st->n_rows) {
                const uint32_t nrows = hex_smin(st->n_rows - next_r, 2u);
                push_gathered_act_rows(dma_q, curr_buf, st->act_dma_addr, nrows, st->start_row, next_r,
                                       row_bytes, valid_bytes, st->matrix_rows, st->cur_a, st->mapping_stride,
                                       st->ne11, &st->ne11_div, st->nb11, st->nb12);
            }
        }
    }
}

static inline tiled_dequant_task_fn_t hmx_f16_get_dequant_worker_fn(int weight_type, bool is_tiled) {
    switch (weight_type) {
        case HTP_TYPE_Q4_0:    return dequantize_tiled_weight_to_fp16_task_q4_0;
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ4_XS:  return dequantize_tiled_weight_to_fp16_task_iq4_nl;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:    return dequantize_tiled_weight_to_fp16_task_q4_1;
        case HTP_TYPE_MXFP4:   return dequantize_tiled_weight_to_fp16_task_mxfp4;
        case HTP_TYPE_NVFP4:   return dequantize_tiled_weight_to_fp16_task_nvfp4;
        case HTP_TYPE_F8_E4M3: return dequantize_tiled_weight_to_fp16_task_f8_e4m3;
        case HTP_TYPE_IQ2_XXS: return dequantize_tiled_weight_to_fp16_task_iq2_xxs;
        case HTP_TYPE_Q8_0:    return dequantize_tiled_weight_to_fp16_task_q8_0;
        case HTP_TYPE_Q5_0:    return dequantize_tiled_weight_to_fp16_task_q5_0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:    return dequantize_tiled_weight_to_fp16_task_q5_k;
        case HTP_TYPE_Q6_K:    return dequantize_tiled_weight_to_fp16_task_q6_k;
        case HTP_TYPE_Q3_K:    return dequantize_tiled_weight_to_fp16_task_q3_k;
        case HTP_TYPE_Q2_K:    return dequantize_tiled_weight_to_fp16_task_q2_k;
        case HTP_TYPE_Q1_0:    return dequantize_tiled_weight_to_fp16_task_q1_0;
        case HTP_TYPE_Q2_0:    return dequantize_tiled_weight_to_fp16_task_q2_0;
        case HTP_TYPE_F16:     return is_tiled ? NULL : convert_f16_weight_to_fp16_tiles_task;
        case HTP_TYPE_BF16:    return convert_bf16_weight_to_fp16_tiles_task;
        case HTP_TYPE_F32:     return quantize_f32_weight_to_fp16_tiles_task;
        default:               return NULL;
    }
}

static inline tiled_dequant_task_fn_t hmx_f16_get_dequant_scaled_worker_fn(int weight_type) {
    switch (weight_type) {
        case HTP_TYPE_NVFP4:   return dequantize_tiled_weight_to_fp16_task_nvfp4_scaled;
        case HTP_TYPE_F8_E4M3: return dequantize_tiled_weight_to_fp16_task_f8_e4m3_scaled;
        default:               return NULL;
    }
}

static inline uint32_t hmx_f16_dequant_scale_limit_u32(int weight_type) {
    switch (weight_type) {
        case HTP_TYPE_NVFP4:   return 0x41C00000u; // 24.0f (448 * 6 * 24 <= 65504 FP16 max)
        case HTP_TYPE_F8_E4M3: return 0x43000000u; // 128.0f (448 * 128 <= 65504 FP16 max)
        default:               return 0u;
    }
}

static inline bool hmx_f16_scales_in_dequant(int weight_type, const float * vtcm_scale, size_t n_scales) {
    const uint32_t lim_u32 = hmx_f16_dequant_scale_limit_u32(weight_type);
    if (lim_u32 == 0u) {
        return false;
    }
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_lim      = Q6_V_vsplat_R((int32_t) lim_u32);
    const HVX_Vector v_one      = Q6_V_vsplat_R(1);
    HVX_Vector       v_bad      = Q6_V_vzero();

    size_t i = 0;
    for (; i + 32 <= n_scales; i += 32) {
        const HVX_Vector     v_abs = Q6_V_vand_VV(hvx_vmem(vtcm_scale + i), v_abs_mask);
        const HVX_VectorPred q_bad = Q6_Q_vcmp_gt_VuwVuw(v_abs, v_lim);
        v_bad = Q6_V_vor_VV(v_bad, Q6_V_vand_QV(q_bad, v_one));
    }
    if (i < n_scales) {
        const HVX_Vector     v_abs = Q6_V_vand_VV(hvx_vmem(vtcm_scale + i), v_abs_mask);
        const HVX_VectorPred q_bad = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VuwVuw(v_abs, v_lim),
                                                 Q6_Q_vsetq2_R((n_scales - i) * sizeof(float)));
        v_bad = Q6_V_vor_VV(v_bad, Q6_V_vand_QV(q_bad, v_one));
    }
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 64));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 32));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 16));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 8));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 4));
    return Q6_R_vextract_VR(v_bad, 0) == 0;
}

typedef struct {
    __fp16 *                vtcm_dst;
    const void *            weight_src_ddr;
    int                     n_cols;
    int                     k_block;
    size_t                  row_stride;
    int                     weight_type;
    int                     n_k_tiles;
    struct fastdiv_values   n_k_tiles_div;
    tiled_dequant_task_fn_t dequant_worker_fn;
    const float *           w_scale;
    uint32_t                w_scale_ct_stride;
} hmx_f16_dequant_weight_params_t;

static void hmx_f16_dequant_weight_chunk(
        struct htp_ops_context * octx,
        const hmx_f16_dequant_weight_params_t * p) {
    if (!p->dequant_worker_fn) {
        return;
    }

    assert(p->k_block % HTP_MM_HMX_TILE_N_COLS == 0);

    const int      n_hvx          = (int) octx->n_hvx;
    const size_t   n_col_tiles    = hmx_ceil_div(p->n_cols, HTP_MM_HMX_TILE_N_COLS);
    const uint32_t n_weight_tiles = p->k_block / htp_tensor_get_tile_k(p->weight_type);
    const size_t   n_tot_tiles    = n_col_tiles * n_weight_tiles;
    if (n_tot_tiles == 0) {
        return;
    }

    const size_t n_tiles_per_task = (n_hvx <= 1) ? n_tot_tiles
                                  : fastdiv(n_tot_tiles + (uint32_t) n_hvx - 1, &octx->n_hvx_div);

    tiled_dequantize_state_t state;
    state.n_tasks           = hex_smin((int) n_tot_tiles, n_hvx);
    state.n_tot_tiles       = n_tot_tiles;
    state.n_tiles_per_task  = n_tiles_per_task;
    state.dst               = p->vtcm_dst;
    state.src               = (const uint8_t *) p->weight_src_ddr;
    tiled_dequant_task_fn_t scaled_fn = p->w_scale ? hmx_f16_get_dequant_scaled_worker_fn(p->weight_type) : NULL;
    state.task_fn           = scaled_fn ? scaled_fn : p->dequant_worker_fn;
    state.n_cols            = p->n_cols;
    state.k_block           = p->k_block;
    state.row_stride        = p->row_stride;
    state.weight_type       = p->weight_type;
    state.n_k_tiles         = p->n_k_tiles;
    state.n_weight_tiles    = n_weight_tiles;
    state.n_k_tiles_div     = p->n_k_tiles_div;
    state.w_scale           = p->w_scale;
    state.w_scale_ct_stride = p->w_scale_ct_stride;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const bool is_tiled     = (kparams->tile_size > 0);
    state.tile_size         = is_tiled ? (int) htp_tensor_get_tile_size(p->weight_type) : 0;
    state.aligned_tile_size = is_tiled ? (int) htp_tensor_get_tile_padded_size(p->weight_type) : 0;

    work_queue_run(octx->ctx->hvx_queue, hmx_f16_dequant_weight_worker, &state, (int) state.n_tasks);
}

typedef struct {
    hmx_fp16_output_col_chunk_fn_t col_chunk_fn;
    void *                dst;
    const __fp16 *        vtcm_src;
    const void *          bias;
    const float *         w_scale;
    uint32_t              w_scale_c_mask;
    uint32_t              n_rows;
    uint32_t              n_cols;
    uint32_t              dst_stride;
    uint32_t              bias_stride;
    uint32_t              dst_cols;
    size_t                dst_elem_size;
    size_t                bias_elem_size;
    struct fastdiv_values n_hvx_div;
} hmx_f16_output_col_state_t;

static void hmx_f16_transfer_output_col_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    hmx_f16_output_col_state_t * st = (hmx_f16_output_col_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    uint32_t b_first;
    uint32_t b_last;
    if (st->dst_elem_size == sizeof(__fp16)) {
        uint32_t n_pairs = hmx_ceil_div(n_blocks, 2);
        b_first = fastdiv(n_pairs * i, &st->n_hvx_div) * 2;
        b_last  = MIN(n_blocks, fastdiv(n_pairs * (i + 1), &st->n_hvx_div) * 2);
    } else {
        b_first = fastdiv(n_blocks * i, &st->n_hvx_div);
        b_last  = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    }
    if (b_first >= b_last) {
        return;
    }
    uint32_t c_first = b_first * 32;
    uint32_t c_last  = b_last * 32;
    uint32_t c_len   = c_last - c_first;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);

    const __fp16 * vtcm_src = st->vtcm_src + b_first * HTP_MM_HMX_TILE_N_ELMS;
    const void *   bias     = st->bias ? ((const uint8_t *) st->bias + (size_t) c_first * st->bias_elem_size) : NULL;
    const float *  w_scale  = st->w_scale ? (st->w_scale + (c_first & st->w_scale_c_mask)) : NULL;
    void *         dst      = (uint8_t *) st->dst + (size_t) c_first * st->dst_elem_size;

    int chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols > 0) {
        st->col_chunk_fn(dst, bias, vtcm_src, 0, st->n_rows, c_len, st->n_cols,
                         st->dst_stride, st->bias_stride, (uint32_t) chunk_dst_cols, st->bias_elem_size,
                         w_scale, st->w_scale_c_mask);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

typedef struct {
    void *         dst;
    const void *   bias;
    const __fp16 * vtcm_src;
    int            n_rows;
    int            n_cols;
    int            dst_stride;
    uint32_t       bias_stride;
    int            dst_cols;
    size_t         dst_elem_size;
    size_t         bias_elem_size;
    const float *  w_scale;
    uint32_t       w_scale_c_mask;
} hmx_f16_output_params_t;

static void hmx_f16_transfer_output(
        struct htp_ops_context * octx,
        const hmx_f16_output_params_t * p) {
    if (p->n_rows <= 0 || p->dst_cols <= 0) {
        return;
    }

    const bool dst_aligned_nt = ((((uintptr_t) p->dst | ((size_t) p->dst_stride * p->dst_elem_size)) & 127u) == 0);
    const hmx_fp16_output_col_chunk_fn_t col_chunk_fn =
        resolve_fp16_output_col_chunk_fn(p->dst_elem_size, p->bias, p->bias_elem_size, dst_aligned_nt, p->w_scale);

    const int      n_hvx            = (int) octx->n_hvx;
    const uint32_t n_blocks         = hmx_ceil_div((uint32_t) p->n_cols, 32);
    const uint32_t n_units          = (p->dst_elem_size == sizeof(__fp16)) ? hmx_ceil_div(n_blocks, 2) : n_blocks;
    const bool     prefer_row_chunk = ((uint32_t) p->n_rows >= (uint32_t) n_hvx * 32u);
    if (n_hvx > 1 && !prefer_row_chunk && n_units >= (uint32_t) n_hvx) {
        const uint32_t n_row_pairs = ((uint32_t) p->n_rows + 1u) >> 1;
        const uint32_t row_max     = fastdiv(n_row_pairs + (uint32_t) n_hvx - 1u, &octx->n_hvx_div);
        const uint32_t col_max     = fastdiv(n_units + (uint32_t) n_hvx - 1u, &octx->n_hvx_div);
        if ((uint64_t) n_units * row_max > (uint64_t) n_row_pairs * col_max) {
            hmx_f16_output_col_state_t col_state;
            col_state.col_chunk_fn   = col_chunk_fn;
            col_state.dst            = p->dst;
            col_state.bias           = p->bias;
            col_state.w_scale        = p->w_scale;
            col_state.w_scale_c_mask = p->w_scale_c_mask;
            col_state.vtcm_src       = p->vtcm_src;
            col_state.n_rows         = (uint32_t) p->n_rows;
            col_state.n_cols         = (uint32_t) p->n_cols;
            col_state.dst_stride     = (uint32_t) p->dst_stride;
            col_state.bias_stride    = p->bias_stride;
            col_state.dst_cols       = (uint32_t) p->dst_cols;
            col_state.dst_elem_size  = p->dst_elem_size;
            col_state.bias_elem_size = p->bias_elem_size;
            col_state.n_hvx_div      = octx->n_hvx_div;

            work_queue_run(octx->ctx->hvx_queue, hmx_f16_transfer_output_col_worker, &col_state, n_hvx);
            return;
        }
    }

    const uint32_t chunk_align       = prefer_row_chunk ? 32u : 2u;
    uint32_t       n_chunks_per_task = (n_hvx <= 1) ? (uint32_t) p->n_rows
                                     : fastdiv((uint32_t) p->n_rows + (uint32_t) n_hvx - 1u, &octx->n_hvx_div);
    n_chunks_per_task                = hex_align_up(n_chunks_per_task, chunk_align);
    const int      actual_hvx        = hex_smin(n_hvx, ((int) p->n_rows + 1) >> 1);

    output_transfer_task_state_t state;
    state.col_chunk_fn      = col_chunk_fn;
    state.n_tasks           = (uint32_t) actual_hvx;
    state.n_tot_chunks      = (uint32_t) p->n_rows;
    state.n_chunks_per_task = n_chunks_per_task;
    state.dst               = p->dst;
    state.bias              = p->bias;
    state.w_scale           = p->w_scale;
    state.w_scale_c_mask    = p->w_scale_c_mask;
    state.vtcm_src          = p->vtcm_src;
    state.n_cols            = (uint32_t) p->n_cols;
    state.dst_stride        = (uint32_t) p->dst_stride;
    state.bias_stride       = p->bias_stride;
    state.dst_cols          = (uint32_t) p->dst_cols;
    state.dst_elem_size     = p->dst_elem_size;
    state.bias_elem_size    = p->bias_elem_size;

    work_queue_run(octx->ctx->hvx_queue, hmx_f16_transfer_output_row_worker, &state, actual_hvx);
}

struct hmx_f16_act_params {
    struct htp_context *          ctx;
    __fp16 *                      dst;
    dma_addr_t                    act_dma_addr;
    dma_addr_t                    gate_dma_addr;
    size_t                        gate_row_bytes;
    uint32_t                      gate_elem_size;
    uint32_t                      norm_group_size;
    uint8_t                       norm_glu_op;
    int                           n_rows;
    int                           k_block;
    int                           k_stride;
    int                           n_hvx;
    const struct fastdiv_values * act_hvx_div;
    const struct fastdiv_values * k_div;
    int                           k_valid;
    float *                       vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes;
    uint32_t                      act_elem_size;  // 4=F32 src1, 2=F16 src1
    const float *                 vtcm_norm;
    float                         norm_eps;
};

static void hmx_f16_transfer_act(const struct hmx_f16_act_params * params) {
    struct htp_context *          ctx                = params->ctx;
    __fp16 *                      dst                = params->dst;
    const dma_addr_t              act_dma_addr       = params->act_dma_addr;
    int                           n_rows             = params->n_rows;
    int                           k_block            = params->k_block;
    int                           k_stride           = params->k_stride;
    int                           n_hvx              = params->n_hvx;
    const struct fastdiv_values * act_hvx_div        = params->act_hvx_div;
    const struct fastdiv_values * k_div              = params->k_div;
    int                           k_valid            = params->k_valid;
    float *                       vtcm_f32_act       = params->vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes = params->vtcm_f32_act_bytes;
    const uint32_t                act_elem_size      = params->act_elem_size ? params->act_elem_size : (uint32_t) sizeof(float);

    if (n_rows <= 0) {
        return;
    }

    const size_t n_tasks = (n_rows + 31) >> 5;
    const bool col_chunk_ok = (act_elem_size == sizeof(float))
                            ? (k_block >= 32 * n_hvx)
                            : ((k_block & 63) == 0 && (k_block >> 6) >= n_hvx);
    if (!params->vtcm_norm && n_hvx > 1 && col_chunk_ok && n_tasks < (size_t) n_hvx) {
        uint32_t step_rows       = 2;
        uint32_t step_rows_shift = 1;
        if (vtcm_f32_act_bytes > 0) {
            size_t scratch_bytes_per_hvx = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_hvx_div), 128);
            size_t scratch_elems_per_hvx = scratch_bytes_per_hvx / act_elem_size;
            size_t step_rows_max         = fastdiv(scratch_elems_per_hvx / 2, k_div);
            if (step_rows_max >= 4) {
                step_rows       = 4;
                step_rows_shift = 2;
            }
        }

        hmx_f16_act_col_state_t col_state;
        col_state.dst                = dst;
        col_state.act_dma_addr       = act_dma_addr;
        col_state.n_rows             = n_rows;
        col_state.k_block            = k_block;
        col_state.k_stride           = k_stride;
        col_state.k_valid            = k_valid;
        col_state.n_col_chunks       = n_hvx;
        col_state.n_hvx_div          = *act_hvx_div;
        col_state.vtcm_f32_act       = vtcm_f32_act;
        col_state.vtcm_f32_act_bytes = vtcm_f32_act_bytes;
        col_state.step_rows          = step_rows;
        col_state.step_rows_shift    = step_rows_shift;
        col_state.act_elem_size      = act_elem_size;

        work_queue_run(ctx->hvx_queue, hmx_f16_transfer_act_col_worker, &col_state, n_hvx);
        return;
    }

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0 && k_stride % HTP_MM_HMX_TILE_N_COLS == 0);

    size_t n_tot_chunks      = n_rows;
    size_t n_chunks_per_task = (n_hvx == 1) ? n_tot_chunks : 32;

    hmx_f16_act_state_t state;
    state.n_tasks            = (n_hvx == 1) ? 1 : hmx_ceil_div(n_tot_chunks, 32);
    state.n_tot_chunks       = n_tot_chunks;
    state.n_chunks_per_task  = n_chunks_per_task;
    state.dst                = dst;
    state.act_dma_addr       = act_dma_addr;
    state.gate_dma_addr      = params->gate_dma_addr;
    state.gate_row_bytes     = params->gate_row_bytes;
    state.gate_elem_size     = params->gate_elem_size;
    state.norm_group_size    = params->norm_group_size;
    state.norm_glu_op        = params->norm_glu_op;
    state.k_block            = k_block;
    state.k_stride           = k_stride;
    state.k_valid            = k_valid;
    state.vtcm_f32_act       = vtcm_f32_act;
    state.act_elem_size      = act_elem_size;
    state.vtcm_norm          = params->vtcm_norm;
    state.norm_eps           = params->norm_eps;

    state.vtcm_f32_act_bytes_per_hvx = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_hvx_div), 128);

    uint32_t step_rows       = 2;
    uint32_t step_rows_shift = 1;
    const size_t pair_elem_size = act_elem_size + (params->gate_dma_addr != 0 ? params->gate_elem_size : 0u);
    if (state.vtcm_f32_act_bytes_per_hvx >= (size_t) 8u * (size_t) k_block * pair_elem_size) {
        step_rows       = 4;
        step_rows_shift = 2;
    }
    state.step_rows       = step_rows;
    state.step_rows_shift = step_rows_shift;

    work_queue_func_t worker = hmx_f16_transfer_act_worker;
    if (params->gate_dma_addr != 0) {
        worker = (act_elem_size == sizeof(__fp16)) ? hmx_f16_transfer_act_norm_glu_f16_worker
                                                   : hmx_f16_transfer_act_norm_glu_f32_worker;
    }
    int active_hvx = hex_smin(n_hvx, (int) state.n_tasks);
    work_queue_run(ctx->hvx_queue, worker, &state, active_hvx);
}

typedef struct {
    __fp16 *                        dst;
    dma_addr_t                      act_dma_addr;
    size_t                          act_elem_size;
    int                             start_row;
    int                             n_rows;
    int                             k_block;
    const struct mmid_row_mapping * matrix_rows;
    int                             cur_a;
    int                             mapping_stride;
    int                             ne11;
    size_t                          nb11;
    size_t                          nb12;
    int                             k_valid;
    int                             n_hvx;
    const struct fastdiv_values *   act_hvx_div;
    const struct fastdiv_values *   ne11_div;
    float *                         vtcm_f32_act;
    size_t                          vtcm_f32_act_bytes;
} hmx_f16_act_gathered_params_t;

static void hmx_f16_transfer_act_gathered(
        struct htp_ops_context * octx,
        const hmx_f16_act_gathered_params_t * p) {
    if (p->n_rows <= 0) {
        return;
    }
    const uint32_t mc_pad = hex_align_up((uint32_t) p->n_rows, HTP_MM_HMX_TILE_N_ROWS);
    uint32_t chunks_per_hvx = (p->n_hvx <= 1) ? mc_pad
                            : fastdiv(mc_pad + (uint32_t) p->n_hvx - 1u, p->act_hvx_div);
    chunks_per_hvx = hex_align_up(chunks_per_hvx, 2u);

    const int actual_hvx = (int) hmx_ceil_div(mc_pad, chunks_per_hvx);

    hmx_f16_act_gathered_state_t state = {
        .dst                        = p->dst,
        .act_dma_addr               = p->act_dma_addr,
        .vtcm_f32_act               = p->vtcm_f32_act,
        .vtcm_f32_act_bytes_per_hvx = hex_align_down(fastdiv(p->vtcm_f32_act_bytes, p->act_hvx_div), 128),
        .act_elem_size              = p->act_elem_size,
        .n_rows                     = (uint32_t) p->n_rows,
        .mc_pad                     = mc_pad,
        .n_chunks_per_task          = chunks_per_hvx,
        .k_block                    = (uint32_t) p->k_block,
        .matrix_rows                = p->matrix_rows,
        .cur_a                      = (uint32_t) p->cur_a,
        .mapping_stride             = (uint32_t) p->mapping_stride,
        .ne11                       = (uint32_t) p->ne11,
        .ne11_div                   = *p->ne11_div,
        .nb11                       = p->nb11,
        .nb12                       = p->nb12,
        .start_row                  = (uint32_t) p->start_row,
        .k_valid                    = (uint32_t) p->k_valid,
    };

    work_queue_run(octx->ctx->hvx_queue, hmx_f16_transfer_act_gathered_worker, &state, actual_hvx);
}

// --- Async F16 HMX Matmul Task ---

typedef struct {
    __fp16 *       output;
    const __fp16 * activation;
    const __fp16 * weight;
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
} hmx_f16_matmul_task_t;

static void hmx_f16_matmul_worker(const htp_thread_t * th, void * data) {
    (void) th;
    hmx_f16_matmul_task_t * task = (hmx_f16_matmul_task_t *) data;
    FARF(HIGH, "hmx-mm-f16-task: n_row_tiles %u n_col_tiles %u n_dot_tiles %u",
         task->n_row_tiles, task->n_col_tiles, task->n_dot_tiles);
    core_dot_chunk_fp16(task->output, task->activation, task->weight, task->scales,
                        task->n_row_tiles, task->n_col_tiles, task->n_dot_tiles);
}

static inline void hmx_f16_matmul_task_init(
        hmx_f16_matmul_task_t * task,
        __fp16 * output,
        const __fp16 * activation,
        const __fp16 * weight,
        const __fp16 * scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    task->output      = output;
    task->activation  = activation;
    task->weight      = weight;
    task->scales      = scales;
    task->n_row_tiles = n_row_tiles;
    task->n_col_tiles = n_col_tiles;
    task->n_dot_tiles = n_dot_tiles;
}

// --- F16 HMX Drivers ---

typedef struct {
    struct htp_ops_context *        octx;
    const hmx_mm_2d_params_t *      p;
    struct hmx_f16_act_params       act_params;
    hmx_f16_dequant_weight_params_t deq_p;
    hmx_f16_output_params_t         out_p;
    __fp16 *                        vtcm_weight_raw[2];
    __fp16 *                        vtcm_f16_act;
    __fp16 *                        vtcm_output;
    void *                          vtcm_scratch0;
    void *                          vtcm_scratch1;
    void *                          vtcm_scratch2;
    void *                          vtcm_res_in[2];
    void *                          vtcm_res_out[2];
    __fp16 *                        vtcm_scales;
    void *                          vtcm_bias;
    float *                         vtcm_scale;
    size_t                          m_chunk_n_rows;
    size_t                          n_chunk_n_cols;
    uint32_t                        n_chunk_cnt;
    uint32_t                        dma_dst_stride;
    uint32_t                        dma_src_stride;
    uint32_t                        dma_width_bytes;
    size_t                          weight_k_pad_bytes;  // > 0: zero this many bytes of each raw weight buffer after every act transfer
    int                             n_k_tiles;
    int                             n_weight_tiles;
    bool                            is_tiled;
    bool                            has_bias;
    bool                            has_2d_bias;
    bool                            scale_in_dequant;
    bool                            scale_in_epilogue;
} hmx_f16_mm_2d_rt_t;

// Zero K-padded VTCM weight buffers before DMA when flat K % 32 != 0 (activation staging aliases raw weight buffers).
static __attribute__((noinline)) void hmx_zero_weight_k_pad(void * buf, size_t bytes) {
    HVX_Vector * restrict p = (HVX_Vector *) buf;
    for (size_t o = 0; o < bytes / sizeof(HVX_Vector); ++o) {
        p[o] = Q6_V_vzero();
    }
}

static __attribute__((noinline)) void hmx_f16_mm_2d_pipe(hmx_f16_mm_2d_rt_t * rt) {
    struct htp_ops_context *   octx              = rt->octx;
    struct htp_context *       ctx               = octx->ctx;
    const hmx_mm_2d_params_t * p                 = rt->p;
    dma_queue * const          weight_dma        = p->weight_dma;
    const dma_addr_t           dst_dma_addr      = p->dst_dma_addr;
    const dma_addr_t           bias_addr         = p->bias_addr;
    const bool                 scale_per_channel = p->scale_per_channel;
    const dma_addr_t           act_dma_addr      = p->act_dma_addr;
    const dma_addr_t           weight            = p->weight;
    const int                  m                 = p->m;
    const int                  n                 = p->n;
    const int                  act_stride        = p->act_stride;
    const uint32_t             act_elem_size     = p->act_elem_size;
    const int                  weight_stride     = p->weight_stride;
    const int                  dst_stride        = p->dst_stride;
    const uint32_t             bias_stride       = p->bias_stride;
    const int                  dst_cols          = p->dst_cols;
    const uint32_t             dst_elem_size     = p->dst_elem_size;
    const uint32_t             bias_elem_size    = p->bias_elem_size;
    const size_t               m_chunk_n_rows    = rt->m_chunk_n_rows;
    const size_t               n_chunk_n_cols    = rt->n_chunk_n_cols;
    const uint32_t             n_chunk_cnt       = rt->n_chunk_cnt;
    const uint32_t             dma_dst_stride    = rt->dma_dst_stride;
    const uint32_t             dma_src_stride    = rt->dma_src_stride;
    const uint32_t             dma_width_bytes   = rt->dma_width_bytes;
    const int                  n_k_tiles         = rt->n_k_tiles;
    const int                  n_weight_tiles    = rt->n_weight_tiles;
    const bool                 is_tiled          = rt->is_tiled;
    const bool                 has_bias          = rt->has_bias;
    const bool                 has_2d_bias       = rt->has_2d_bias;
    const bool                 scale_in_dequant  = rt->scale_in_dequant;
    const bool                 scale_in_epilogue = rt->scale_in_epilogue;
    tiled_dequant_task_fn_t    dequant_worker_fn = rt->deq_p.dequant_worker_fn;

    if (n_chunk_cnt == 0) {
        return;
    }

    hmx_f16_matmul_task_t task_slots[2];
    void * vtcm_raw_bufs[4] = {
        rt->vtcm_weight_raw[0],
        rt->vtcm_weight_raw[1],
        dequant_worker_fn ? (void *) rt->vtcm_weight_raw[0] : rt->vtcm_scratch0,
        dequant_worker_fn ? (void *) rt->vtcm_weight_raw[1] : rt->vtcm_scratch1,
    };
    void * vtcm_weight_bufs[4] = {
        dequant_worker_fn ? rt->vtcm_scratch0 : (void *) rt->vtcm_weight_raw[0],
        dequant_worker_fn ? rt->vtcm_scratch1 : (void *) rt->vtcm_weight_raw[1],
        rt->vtcm_scratch0,
        rt->vtcm_scratch1,
    };
    __fp16 * vtcm_output_bufs[2] = { rt->vtcm_output, (__fp16 *) rt->vtcm_scratch2 };

    const size_t   dst_row_bytes        = (size_t) dst_stride * dst_elem_size;
    const size_t   bias_row_bytes       = (size_t) bias_stride * bias_elem_size;
    const size_t   res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
    const size_t   res_in_stride_bytes  = has_2d_bias ? hex_align_up(n_chunk_n_cols * bias_elem_size, 128) : 0;
    const uint32_t res_in_stride_elems  = has_2d_bias ? (uint32_t) (res_in_stride_bytes / bias_elem_size) : 0;

    rt->out_p.dst_stride  = res_out_stride_elems;
    rt->out_p.bias_stride = has_2d_bias ? res_in_stride_elems : bias_stride;

    for (size_t mr = 0; mr < (size_t) m; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin((size_t) m - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        // Preamble: transfer activations and prime chunk 0 + dummy output writeback
        rt->act_params.act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size;
        if (p->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = p->gate_dma_addr + (size_t) mr * p->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        if (rt->weight_k_pad_bytes) {
            hmx_zero_weight_k_pad(rt->vtcm_weight_raw[0], rt->weight_k_pad_bytes);
            hmx_zero_weight_k_pad(rt->vtcm_weight_raw[1], rt->weight_k_pad_bytes);
        }

        const size_t   n_cols0   = hex_smin((size_t) n, n_chunk_n_cols);
        const uint32_t height_A0 = is_tiled ? hmx_ceil_div(n_cols0, 32) * n_weight_tiles : n_cols0;
        dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                       dma_dst_stride, dma_src_stride, dma_width_bytes, height_A0);
        if (1 < n_chunk_cnt) {
            const size_t   n_cols_A1 = hex_smin((size_t) n - n_chunk_n_cols, n_chunk_n_cols);
            const uint32_t height_A1 = is_tiled ? hmx_ceil_div(n_cols_A1, 32) * n_weight_tiles : n_cols_A1;
            dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[1], weight + n_chunk_n_cols * weight_stride),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height_A1);
        }
        if (has_2d_bias) {
            const int    vcols0 = hex_smin((int) n_cols0, dst_cols);
            const size_t cbytes = (vcols0 > 0) ? (size_t) vcols0 * bias_elem_size : 0;
            dma_queue_push(weight_dma,
                           dma_make_data(rt->vtcm_res_in[0], bias_addr + (mr * bias_stride) * bias_elem_size),
                           res_in_stride_bytes, bias_row_bytes, cbytes, cbytes ? n_rows : 0);
        }

        rt->out_p.n_rows = (int) n_rows;

        void * raw0 = (void *) dma_queue_pop(weight_dma).dst;
        rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[0];
        rt->deq_p.weight_src_ddr = raw0;
        rt->deq_p.n_cols         = (int) n_cols0;
        rt->deq_p.w_scale        = scale_in_dequant ? rt->vtcm_scale : NULL;
        hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

        hmx_f16_matmul_task_init(&task_slots[0], vtcm_output_bufs[0],
                                 rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[0],
                                 rt->vtcm_scales, n_row_tiles,
                                 hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS), (uint32_t) n_k_tiles);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_slots[0]));

        dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

        if (2 < n_chunk_cnt) {
            const size_t   nc2       = 2u * n_chunk_n_cols;
            const size_t   n_cols_p2 = hex_smin((size_t) n - nc2, n_chunk_n_cols);
            const uint32_t height_p2 = is_tiled ? hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles : n_cols_p2;
            dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[2], weight + nc2 * weight_stride),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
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
            rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[i & 3];
            rt->deq_p.weight_src_ddr = curr_raw;
            rt->deq_p.n_cols         = (int) n_cols;
            rt->deq_p.w_scale        = scale_in_dequant ? (rt->vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

            hmx_queue_pop(ctx->hmx_queue);
            hmx_f16_matmul_task_init(&task_slots[cur], vtcm_output_bufs[cur],
                                     rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i & 3],
                                     rt->vtcm_scales, n_row_tiles,
                                     hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS), (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_slots[cur]));

            if (has_2d_bias) {
                dma_queue_pop(weight_dma);
            }

            const int chunk_dst_cols = dst_cols - (int) nc_prev;
            if (chunk_dst_cols > 0) {
                rt->out_p.dst      = rt->vtcm_res_out[prev];
                rt->out_p.bias     = has_2d_bias ? rt->vtcm_res_in[prev]
                                   : (has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc_prev) * bias_elem_size) : NULL);
                rt->out_p.vtcm_src = vtcm_output_bufs[prev];
                rt->out_p.n_cols   = (int) n_cols_p;
                rt->out_p.dst_cols = chunk_dst_cols;
                rt->out_p.w_scale  = scale_in_epilogue ? (rt->vtcm_scale + (scale_per_channel ? nc_prev : 0)) : NULL;
                hmx_f16_transfer_output(octx, &rt->out_p);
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
                const uint32_t height_p2 = is_tiled ? hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles : n_cols_p2;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 2) & 3], weight + nc_p2 * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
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
                rt->out_p.dst      = rt->vtcm_res_out[last];
                rt->out_p.bias     = has_2d_bias ? rt->vtcm_res_in[last]
                                   : (has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc_last) * bias_elem_size) : NULL);
                rt->out_p.vtcm_src = vtcm_output_bufs[last];
                rt->out_p.n_cols   = (int) n_cols_last;
                rt->out_p.dst_cols = chunk_dst_cols;
                rt->out_p.w_scale  = scale_in_epilogue ? (rt->vtcm_scale + (scale_per_channel ? nc_last : 0)) : NULL;
                hmx_f16_transfer_output(octx, &rt->out_p);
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

static __attribute__((noinline)) void hmx_f16_mm_2d_seq(hmx_f16_mm_2d_rt_t * rt) {
    struct htp_ops_context *   octx              = rt->octx;
    struct htp_context *       ctx               = octx->ctx;
    const hmx_mm_2d_params_t * p                 = rt->p;
    dma_queue * const          weight_dma        = p->weight_dma;
    const dma_addr_t           dst_dma_addr      = p->dst_dma_addr;
    const bool                 scale_per_channel = p->scale_per_channel;
    const dma_addr_t           act_dma_addr      = p->act_dma_addr;
    const dma_addr_t           weight            = p->weight;
    const int                  m                 = p->m;
    const int                  n                 = p->n;
    const int                  act_stride        = p->act_stride;
    const uint32_t             act_elem_size     = p->act_elem_size;
    const int                  weight_stride     = p->weight_stride;
    const int                  dst_stride        = p->dst_stride;
    const uint32_t             bias_stride       = p->bias_stride;
    const int                  dst_cols          = p->dst_cols;
    const uint32_t             dst_elem_size     = p->dst_elem_size;
    const uint32_t             bias_elem_size    = p->bias_elem_size;
    const size_t               m_chunk_n_rows    = rt->m_chunk_n_rows;
    const size_t               n_chunk_n_cols    = rt->n_chunk_n_cols;
    const uint32_t             n_chunk_cnt       = rt->n_chunk_cnt;
    const uint32_t             dma_dst_stride    = rt->dma_dst_stride;
    const uint32_t             dma_src_stride    = rt->dma_src_stride;
    const uint32_t             dma_width_bytes   = rt->dma_width_bytes;
    const int                  n_k_tiles         = rt->n_k_tiles;
    const int                  n_weight_tiles    = rt->n_weight_tiles;
    const bool                 is_tiled          = rt->is_tiled;
    const bool                 has_bias          = rt->has_bias;
    const bool                 scale_in_dequant  = rt->scale_in_dequant;
    const bool                 scale_in_epilogue = rt->scale_in_epilogue;
    tiled_dequant_task_fn_t    dequant_worker_fn = rt->deq_p.dequant_worker_fn;

    hmx_f16_matmul_task_t task;
    void * vtcm_raw_bufs[2]    = { rt->vtcm_weight_raw[0], dequant_worker_fn ? (void *) rt->vtcm_weight_raw[0] : rt->vtcm_scratch0 };
    void * vtcm_weight_bufs[2] = { dequant_worker_fn ? rt->vtcm_scratch0 : (void *) rt->vtcm_weight_raw[0], rt->vtcm_scratch0 };

    const size_t dst_row_bytes        = (size_t) dst_stride * dst_elem_size;
    const size_t res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int    res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);

    rt->out_p.dst         = rt->vtcm_res_out[0];
    rt->out_p.vtcm_src    = rt->vtcm_output;
    rt->out_p.dst_stride  = res_out_stride_elems;
    rt->out_p.bias_stride = bias_stride;

    for (size_t mr = 0; mr < (size_t) m; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin((size_t) m - mr, m_chunk_n_rows);

        rt->act_params.act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size;
        if (p->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = p->gate_dma_addr + (size_t) mr * p->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        if (rt->weight_k_pad_bytes) {
            hmx_zero_weight_k_pad(rt->vtcm_weight_raw[0], rt->weight_k_pad_bytes);
        }

        if (n > 0) {
            const size_t   n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * n_weight_tiles : n_cols;
            dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height);
        }

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
            const size_t nc          = (size_t) i * n_chunk_n_cols;
            const size_t n_cols      = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
            if (i > 0) {
                dma_queue_pop(weight_dma);
            }

            rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[i % 2];
            rt->deq_p.weight_src_ddr = curr_raw;
            rt->deq_p.n_cols         = (int) n_cols;
            rt->deq_p.w_scale        = scale_in_dequant ? (rt->vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

            const size_t nc_next = nc + n_chunk_n_cols;
            if (nc_next < (size_t) n) {
                const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * n_weight_tiles : n_cols_next;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
            }

            hmx_f16_matmul_task_init(&task, rt->vtcm_output, rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2],
                                     rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            const int chunk_dst_cols = dst_cols - (int) nc;
            if (chunk_dst_cols > 0) {
                rt->out_p.bias     = has_bias ? ((const uint8_t *) rt->vtcm_bias + (mr * bias_stride + nc) * bias_elem_size) : NULL;
                rt->out_p.n_cols   = (int) n_cols;
                rt->out_p.dst_cols = chunk_dst_cols;
                rt->out_p.w_scale  = scale_in_epilogue ? (rt->vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
                hmx_f16_transfer_output(octx, &rt->out_p);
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

int hmx_f16_mm_2d(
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
    const int         weight_stride     = p->weight_stride;
    const int         weight_type       = p->weight_type;
    const int         k_valid           = p->k_valid;
    const uint32_t    dst_elem_size     = p->dst_elem_size;
    const uint32_t    bias_elem_size    = p->bias_elem_size;

    const int                   m_chunk           = kparams->m_chunk;
    const int                   n_chunk           = kparams->n_chunk;
    const int                   pipeline          = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int                   act_hvx           = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div     = &kparams->div_n_act_hvx;
    const struct fastdiv_values * k_div           = &kparams->div_ne00_padded;
    const int                   tile_size         = kparams->tile_size;
    const int                   aligned_tile_size = kparams->aligned_tile_size;
    const struct fastdiv_values n_k_tiles_div     = kparams->div_n_k_tiles;

    const bool   is_tiled   = (tile_size > 0);
    const size_t row_stride = htp_tensor_get_row_size(weight_type, k);

    tiled_dequant_task_fn_t dequant_worker_fn = hmx_f16_get_dequant_worker_fn(weight_type, is_tiled);

    const int    n_k_tiles      = k >> 5;
    const int    n_weight_tiles = (weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / htp_tensor_get_tile_k(weight_type));
    const size_t vtcm_budget    = ctx->vtcm_size;

    const uint32_t dma_dst_stride  = is_tiled ? aligned_tile_size : row_stride;
    const uint32_t dma_src_stride  = is_tiled ? tile_size : weight_stride;
    const bool     pad_weight_k    = !is_tiled && p->weight_k_valid > 0 && p->weight_k_valid < k;
    const uint32_t dma_width_bytes = is_tiled ? tile_size : (pad_weight_k ? htp_tensor_get_row_size(weight_type, p->weight_k_valid) : row_stride);

    const size_t m_chunk_n_rows = m_chunk;
    const size_t n_chunk_n_cols = n_chunk;
    const size_t weight_k_pad_bytes = pad_weight_k ? hex_align_up(n_chunk_n_cols * row_stride, sizeof(HVX_Vector)) : 0;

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
    htp_mm_hmx_vtcm_layout_build_ex_scaled(&L, HTP_MM_KERNEL_HMX_F16_2D, weight_type, k,
                                           m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, aligned_tile_size, bias_bytes,
                                           vtcm_scale_bytes, res_in_elem_size, res_out_elem_size, vtcm_norm_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-f16-mm-2d: VTCM overflow: used %zu budget %zu, m %d k %d n %d mc %zu nc %zu",
             L.total_bytes, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return -1;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };
    __fp16  * vtcm_f16_act   = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   * vtcm_f32_act   = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  * vtcm_output    = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    * vtcm_scratch0  = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    * vtcm_scratch1  = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    * vtcm_scratch2  = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    void    * vtcm_res_in[2] = {
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_in[0], has_2d_bias),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_in[1], has_2d_bias),
    };
    void    * vtcm_res_out[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline),
    };
    __fp16  * vtcm_scales    = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00)); // scale: 1.0, bias: 0.0 in FP16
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
    const bool     scale_in_dequant  = has_scale && hmx_f16_scales_in_dequant(weight_type, vtcm_scale, scale_per_channel ? (size_t) n : 1u);
    const bool     scale_in_epilogue = has_scale && !scale_in_dequant;
    const uint32_t scale_ct_stride   = scale_per_channel ? 32u : 0u;
    const uint32_t scale_c_mask      = scale_per_channel ? ~0u : 0u;

    FARF(HIGH, "hmx-f16-mm-2d: m %d k %d n %d wtype %d mc %zu nc %zu vtcm %zu/%zu",
         m, k, n, weight_type, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    const uint32_t n_chunk_cnt = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_f16_mm_2d_rt_t rt = {
        .octx = octx,
        .p    = p,
        .act_params = {
            .ctx                = ctx,
            .dst                = vtcm_f16_act,
            .k_block            = k,
            .k_stride           = act_stride,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .k_div              = k_div,
            .k_valid            = k_valid,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = p->gate_dma_addr,
            .gate_row_bytes     = p->gate_row_bytes,
            .gate_elem_size     = p->gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .deq_p = {
            .k_block           = k,
            .row_stride        = row_stride,
            .weight_type       = weight_type,
            .n_k_tiles         = n_k_tiles,
            .n_k_tiles_div     = n_k_tiles_div,
            .dequant_worker_fn = dequant_worker_fn,
            .w_scale_ct_stride = scale_ct_stride,
        },
        .out_p = {
            .dst_elem_size  = dst_elem_size,
            .bias_elem_size = bias_elem_size,
            .w_scale_c_mask = scale_c_mask,
        },
        .vtcm_weight_raw   = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_f16_act      = vtcm_f16_act,
        .vtcm_output       = vtcm_output,
        .vtcm_scratch0     = vtcm_scratch0,
        .vtcm_scratch1     = vtcm_scratch1,
        .vtcm_scratch2     = vtcm_scratch2,
        .vtcm_res_in       = { vtcm_res_in[0], vtcm_res_in[1] },
        .vtcm_res_out      = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_scales       = vtcm_scales,
        .vtcm_bias         = vtcm_bias,
        .vtcm_scale        = vtcm_scale,
        .m_chunk_n_rows    = m_chunk_n_rows,
        .n_chunk_n_cols    = n_chunk_n_cols,
        .n_chunk_cnt       = n_chunk_cnt,
        .dma_dst_stride    = dma_dst_stride,
        .dma_src_stride    = dma_src_stride,
        .dma_width_bytes   = dma_width_bytes,
        .weight_k_pad_bytes = weight_k_pad_bytes,
        .n_k_tiles         = n_k_tiles,
        .n_weight_tiles    = n_weight_tiles,
        .is_tiled          = is_tiled,
        .has_bias          = has_bias,
        .has_2d_bias       = has_2d_bias,
        .scale_in_dequant  = scale_in_dequant,
        .scale_in_epilogue = scale_in_epilogue,
    };

    if (pipeline) {
        hmx_f16_mm_2d_pipe(&rt);
    } else {
        hmx_f16_mm_2d_seq(&rt);
    }

    return 0;
}

static int hmx_f16_mm_batched_simple(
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
            ret = hmx_f16_mm_2d(octx, kparams, &p2d);
        }
    }
    return ret;
}

int hmx_f16_mm_batched(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_batched_params_t * params) {
    struct htp_context * ctx = octx->ctx;
    const int                     m_chunk     = kparams->m_chunk;
    const int                     n_chunk     = kparams->n_chunk;
    const int                     act_hvx     = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div = &kparams->div_n_act_hvx;
    const struct fastdiv_values * k_div       = &kparams->div_ne00_padded;
    const int                     vtcm_size   = kparams->vtcm_size;

    const int    group_size  = params->r2;
    const size_t vtcm_budget = ctx->vtcm_size;

    bool run_grouped = ((kparams->flags & HTP_MM_FLAG_GROUPED) != 0 && (size_t) vtcm_size <= vtcm_budget);
    if (!run_grouped) {
        return hmx_f16_mm_batched_simple(octx, kparams, params);
    }

    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    size_t m_chunk_n_rows = m_chunk;
    size_t n_chunk_n_cols = n_chunk;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex(&L, HTP_MM_KERNEL_HMX_F16_BATCHED, HTP_TYPE_F16, params->k, m_chunk_n_rows, n_chunk_n_cols, group_size, false, act_hvx, 0, params->bias_bytes, 0, params->dst_elem_size);

    if (L.total_bytes > vtcm_budget) {
        FARF(HIGH, "%s: grouped layout overflowed VTCM, falling back to simple batched loop", __func__);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return hmx_f16_mm_batched_simple(octx, kparams, params);
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  * vtcm_weight   = VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]);
    __fp16  * vtcm_f16_act  = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    __fp16  * vtcm_output   = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    * vtcm_scratch0 = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    * vtcm_scratch1 = VTCM_LAYOUT_PTR(void, base, L.off_scratch[1]);
    void    * vtcm_res_out  = VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]);
    __fp16  * vtcm_scales   = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    float   * vtcm_f32_act  = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);

    const bool has_bias  = (params->bias_bytes > 0 && params->bias_addr != 0);
    void    *  vtcm_bias = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(params->weight_dma, dma_make_data(vtcm_bias, params->bias_addr), hex_align_up(params->bias_bytes, 128), 0, params->bias_bytes, 1);
        dma_queue_pop(params->weight_dma);
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    FARF(HIGH, "%s: grouped path m=%d k=%d n=%d group=%d streams=%d mc=%zu nc=%zu vtcm=%zu/%zu",
         __func__, params->m, params->k, params->n, group_size, params->ne13,
         m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    const size_t f16_row_bytes    = (size_t) params->k * sizeof(__fp16);
    const size_t weight_row_bytes = (size_t) params->weight_stride;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_f16_matmul_task_t task;
    struct hmx_f16_act_params act_params = {
        .ctx                = ctx,
        .k_block            = params->k,
        .k_stride           = params->act_stride,
        .n_hvx              = act_hvx,
        .act_hvx_div        = act_hvx_div,
        .k_div              = k_div,
        .k_valid            = params->k,
        .vtcm_f32_act       = vtcm_f32_act,
        .vtcm_f32_act_bytes = L.act_f32_bytes,
        .act_elem_size      = params->act_elem_size,
    };
    const size_t dst_row_bytes        = (size_t) params->dst_stride * params->dst_elem_size;
    const size_t res_out_stride_bytes = hex_align_up(n_chunk_n_cols * params->dst_elem_size, 128);
    const int    res_out_stride_elems = (int) (res_out_stride_bytes / params->dst_elem_size);
    hmx_f16_output_params_t out_p = {
        .dst            = vtcm_res_out,
        .vtcm_src       = vtcm_output,
        .dst_stride     = res_out_stride_elems,
        .bias_stride    = params->bias_stride,
        .dst_elem_size  = params->dst_elem_size,
        .bias_elem_size = params->bias_elem_size,
    };

    for (int b3 = 0; b3 < params->ne13; ++b3) {
        for (int b2_base = 0; b2_base < params->ne12; b2_base += group_size) {
            const dma_addr_t weight_group = hmx_mm_weight_batch_data(params, b2_base, b3);
            dma_queue *      weight_dma   = params->weight_dma;

            for (size_t mr = 0; mr < (size_t) params->m; mr += m_chunk_n_rows) {
                const size_t n_rows      = hex_smin((size_t) params->m - mr, m_chunk_n_rows);
                const size_t n_row_tiles = hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS);

                act_params.n_rows = (int) n_rows;
                for (int g = 0; g < group_size; ++g) {
                    act_params.dst          = vtcm_f16_act + (size_t) g * L.act_head_stride;
                    act_params.act_dma_addr = hmx_mm_act_batch_addr(params, b2_base + g, b3) +
                                              (size_t) mr * params->act_stride * params->act_elem_size;
                    hmx_f16_transfer_act(&act_params);
                }

                if (params->n > 0) {
                    const size_t n_cols_first = hex_smin((size_t) params->n, n_chunk_n_cols);
                    dma_queue_push(weight_dma, dma_make_data(vtcm_scratch0, weight_group),
                                   f16_row_bytes, weight_row_bytes, f16_row_bytes, n_cols_first);
                }

                out_p.n_rows = (int) n_rows;

                for (size_t nc = 0; nc < (size_t) params->n; nc += n_chunk_n_cols) {
                    const size_t n_cols      = hex_smin((size_t) params->n - nc, n_chunk_n_cols);
                    const size_t n_col_tiles = hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS);

                    void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                    if (nc > 0) {
                        dma_queue_pop(weight_dma);
                    }

                    const size_t n_cols_tiled = hex_align_up(n_cols, HTP_MM_HMX_TILE_N_COLS);
                    hmx_interleave_rows_to_tiles(vtcm_weight, (const __fp16 *) curr_raw, (uint32_t) n_cols, params->k, params->k, 0, (uint32_t) n_cols_tiled);

                    const size_t nc_next = nc + n_chunk_n_cols;
                    for (int g = 0; g < group_size; ++g) {
                        if (g == group_size - 1 && nc_next < (size_t) params->n) {
                            const size_t n_cols_next = hex_smin((size_t) params->n - nc_next, n_chunk_n_cols);
                            void * next_raw = (curr_raw == vtcm_scratch0) ? vtcm_scratch1 : vtcm_scratch0;
                            dma_queue_push(weight_dma, dma_make_data(next_raw, weight_group + nc_next * weight_row_bytes),
                                           f16_row_bytes, weight_row_bytes, f16_row_bytes, n_cols_next);
                        }

                        const __fp16 * vtcm_act_g = vtcm_f16_act + (size_t) g * L.act_head_stride;
                        hmx_f16_matmul_task_init(&task, vtcm_output, vtcm_act_g, vtcm_weight, vtcm_scales, n_row_tiles, n_col_tiles, params->k / 32);
                        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
                        hmx_queue_pop(ctx->hmx_queue);

                        const int chunk_dst_cols = params->dst_cols - (int) nc;
                        if (chunk_dst_cols > 0) {
                            out_p.bias     = has_bias ? ((const uint8_t *) vtcm_bias + (mr * params->bias_stride + nc) * params->bias_elem_size) : NULL;
                            out_p.n_cols   = (int) n_cols;
                            out_p.dst_cols = chunk_dst_cols;
                            hmx_f16_transfer_output(octx, &out_p);
                        }
                        const int        vcols_o  = hex_smin((int) n_cols, chunk_dst_cols);
                        const size_t     cbytes   = (vcols_o > 0) ? (size_t) vcols_o * params->dst_elem_size : 0;
                        const dma_addr_t out_addr = hmx_mm_dst_batch_addr(params, b2_base + g, b3) + (mr * params->dst_stride + nc) * params->dst_elem_size;
                        dma_queue_push(weight_dma, dma_make_data(out_addr, vtcm_res_out),
                                       dst_row_bytes, res_out_stride_bytes, cbytes, cbytes ? n_rows : 0);
                        if (g < group_size - 1) {
                            dma_queue_pop(weight_dma);
                        }
                    }
                }
                if (params->n > 0) {
                    dma_queue_pop(weight_dma);
                }
            }
        }
    }

    return 0;
}

typedef struct {
    struct htp_ops_context *        octx;
    hmx_output_glu_state_t          glu_state;
    struct hmx_f16_act_params       act_params;
    hmx_f16_dequant_weight_params_t deq_p;
    void *                          vtcm_weight_raw[2];
    __fp16 *                        vtcm_f16_act;
    __fp16 *                        vtcm_scales;
    __fp16 *                        vtcm_gate[2];
    __fp16 *                        vtcm_up[2];
    void *                          vtcm_scratch[2];
    void *                          vtcm_res_out[2];
    float *                         vtcm_scale_gate;
    float *                         vtcm_scale_up;
    dma_addr_t                      act_dma_addr;
    dma_addr_t                      gate_dma_addr;
    size_t                          gate_row_bytes;
    dma_addr_t                      w_gate;
    dma_addr_t                      w_up;
    dma_addr_t                      dst_dma_addr;
    size_t                          w_gate_stride;
    size_t                          w_up_stride;
    size_t                          dst_stride;
    size_t                          dst_row_bytes;
    size_t                          dst_elem_size;
    size_t                          res_out_stride_bytes;
    size_t                          n;
    size_t                          m_start;
    size_t                          mr_end;
    int                             m_chunk_n_rows;
    int                             n_chunk_n_cols;
    int                             act_stride;
    int                             dst_cols;
    int                             n_k_tiles;
    int                             n_weight_tiles;
    uint32_t                        act_elem_size;
    uint32_t                        n_chunk_cnt;
    uint32_t                        dma_dst_stride;
    uint32_t                        dma_width_bytes;
    uint32_t                        dma_src_stride_g;
    uint32_t                        dma_src_stride_u;
    uint32_t                        gate_ct_stride;
    uint32_t                        up_ct_stride;
    bool                            is_tiled;
    bool                            gate_per_ch;
    bool                            up_per_ch;
    bool                            scale_in_dequant;
    bool                            scale_in_epilogue;
} hmx_f16_mm_nx_glu_2d_rt_t;

static __attribute__((noinline)) void hmx_f16_mm_nx_glu_2d_pipe(hmx_f16_mm_nx_glu_2d_rt_t * rt) {
    struct htp_ops_context * octx                 = rt->octx;
    struct htp_context *     ctx                  = octx->ctx;
    dma_queue *              weight_dma           = ctx->dma[0];
    tiled_dequant_task_fn_t  dequant_worker_fn    = rt->deq_p.dequant_worker_fn;
    const size_t             n                    = rt->n;
    const size_t             mr_end               = rt->mr_end;
    const int                m_chunk_n_rows       = rt->m_chunk_n_rows;
    const int                n_chunk_n_cols       = rt->n_chunk_n_cols;
    const uint32_t           n_chunk_cnt          = rt->n_chunk_cnt;
    const int                n_k_tiles            = rt->n_k_tiles;
    const int                n_weight_tiles       = rt->n_weight_tiles;
    const uint32_t           dma_dst_stride       = rt->dma_dst_stride;
    const uint32_t           dma_width_bytes      = rt->dma_width_bytes;
    const uint32_t           dma_src_stride_g     = rt->dma_src_stride_g;
    const uint32_t           dma_src_stride_u     = rt->dma_src_stride_u;
    const size_t             dst_elem_size        = rt->dst_elem_size;
    const size_t             dst_stride           = rt->dst_stride;
    const size_t             dst_row_bytes        = rt->dst_row_bytes;
    const size_t             res_out_stride_bytes = rt->res_out_stride_bytes;
    const int                dst_cols             = rt->dst_cols;
    const bool               is_tiled             = rt->is_tiled;
    const bool               scale_in_dequant     = rt->scale_in_dequant;
    const bool               scale_in_epilogue    = rt->scale_in_epilogue;

    if (n_chunk_cnt == 0) {
        return;
    }

    void * gate_raw_buf[2] = { rt->vtcm_weight_raw[0], dequant_worker_fn ? rt->vtcm_weight_raw[0] : rt->vtcm_scratch[0] };
    void * up_raw_buf[2]   = { rt->vtcm_weight_raw[1], dequant_worker_fn ? rt->vtcm_weight_raw[1] : rt->vtcm_scratch[1] };
    void * gate_hmx_buf[2] = { dequant_worker_fn ? rt->vtcm_scratch[0] : rt->vtcm_weight_raw[0], rt->vtcm_scratch[0] };
    void * up_hmx_buf[2]   = { dequant_worker_fn ? rt->vtcm_scratch[1] : rt->vtcm_weight_raw[1], rt->vtcm_scratch[1] };

    hmx_f16_matmul_task_t task_gate[2];
    hmx_f16_matmul_task_t task_up[2];

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        // Preamble: transfer activations and prime chunk 0 (gate + up) + dummy output writeback
        rt->act_params.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        const size_t   n_cols0      = hex_smin(n, (size_t) n_chunk_n_cols);
        const size_t   n_col_tiles0 = hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS);
        const uint32_t height0      = is_tiled ? (hmx_ceil_div(n_cols0, 32) * n_weight_tiles) : (uint32_t) n_cols0;
        dma_queue_push(weight_dma, dma_make_data(gate_raw_buf[0], rt->w_gate),
                       dma_dst_stride, dma_src_stride_g, dma_width_bytes, height0);
        dma_queue_push(weight_dma, dma_make_data(up_raw_buf[0], rt->w_up),
                       dma_dst_stride, dma_src_stride_u, dma_width_bytes, height0);

        dma_queue_pop(weight_dma);
        if (dequant_worker_fn) {
            rt->deq_p.vtcm_dst          = (__fp16 *) gate_hmx_buf[0];
            rt->deq_p.weight_src_ddr    = gate_raw_buf[0];
            rt->deq_p.n_cols            = (int) n_cols0;
            rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_gate) ? rt->vtcm_scale_gate : NULL;
            rt->deq_p.w_scale_ct_stride = rt->gate_ct_stride;
            hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
        }

        hmx_f16_matmul_task_init(&task_gate[0], rt->vtcm_gate[0], rt->vtcm_f16_act, (__fp16 *) gate_hmx_buf[0],
                                 rt->vtcm_scales, n_row_tiles, n_col_tiles0, (uint32_t) n_k_tiles);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_gate[0]));

        if (1 < n_chunk_cnt) {
            const size_t   nc1     = (size_t) n_chunk_n_cols;
            const size_t   n_cols1 = hex_smin(n - nc1, (size_t) n_chunk_n_cols);
            const uint32_t height1 = is_tiled ? (hmx_ceil_div(n_cols1, 32) * n_weight_tiles) : (uint32_t) n_cols1;
            dma_queue_push(weight_dma, dma_make_data(gate_raw_buf[1], rt->w_gate + nc1 * rt->w_gate_stride),
                           dma_dst_stride, dma_src_stride_g, dma_width_bytes, height1);
        }

        dma_queue_pop(weight_dma);
        if (dequant_worker_fn) {
            rt->deq_p.vtcm_dst          = (__fp16 *) up_hmx_buf[0];
            rt->deq_p.weight_src_ddr    = up_raw_buf[0];
            rt->deq_p.n_cols            = (int) n_cols0;
            rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_up) ? rt->vtcm_scale_up : NULL;
            rt->deq_p.w_scale_ct_stride = rt->up_ct_stride;
            hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
        }

        hmx_f16_matmul_task_init(&task_up[0], rt->vtcm_up[0], rt->vtcm_f16_act, (__fp16 *) up_hmx_buf[0],
                                 rt->vtcm_scales, n_row_tiles, n_col_tiles0, (uint32_t) n_k_tiles);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_up[0]));

        if (1 < n_chunk_cnt) {
            const size_t   nc1     = (size_t) n_chunk_n_cols;
            const size_t   n_cols1 = hex_smin(n - nc1, (size_t) n_chunk_n_cols);
            const uint32_t height1 = is_tiled ? (hmx_ceil_div(n_cols1, 32) * n_weight_tiles) : (uint32_t) n_cols1;
            dma_queue_push(weight_dma, dma_make_data(up_raw_buf[1], rt->w_up + nc1 * rt->w_up_stride),
                           dma_dst_stride, dma_src_stride_u, dma_width_bytes, height1);
        }

        dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

        // Main loop: weight_dma FIFO invariant is [G(s), U(s), O(s-2)]
        for (uint32_t s = 1; s < n_chunk_cnt; ++s) {
            const int    cur         = s & 1;
            const int    next        = (s + 1) & 1;
            const int    prev        = (s - 1) & 1;
            const size_t nc          = (size_t) s * n_chunk_n_cols;
            const size_t n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            dma_queue_pop(weight_dma);
            hmx_queue_pop(ctx->hmx_queue);
            if (dequant_worker_fn) {
                rt->deq_p.vtcm_dst          = (__fp16 *) gate_hmx_buf[cur];
                rt->deq_p.weight_src_ddr    = gate_raw_buf[cur];
                rt->deq_p.n_cols            = (int) n_cols;
                rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_gate) ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc : 0)) : NULL;
                rt->deq_p.w_scale_ct_stride = rt->gate_ct_stride;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
            }

            hmx_f16_matmul_task_init(&task_gate[cur], rt->vtcm_gate[cur], rt->vtcm_f16_act, (__fp16 *) gate_hmx_buf[cur],
                                     rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_gate[cur]));

            if (s + 1 < n_chunk_cnt) {
                const size_t   nc_n     = (size_t) (s + 1) * n_chunk_n_cols;
                const size_t   n_cols_n = hex_smin(n - nc_n, (size_t) n_chunk_n_cols);
                const uint32_t height_n = is_tiled ? (hmx_ceil_div(n_cols_n, 32) * n_weight_tiles) : (uint32_t) n_cols_n;
                dma_queue_push(weight_dma, dma_make_data(gate_raw_buf[next], rt->w_gate + nc_n * rt->w_gate_stride),
                               dma_dst_stride, dma_src_stride_g, dma_width_bytes, height_n);
            }

            dma_queue_pop(weight_dma);
            hmx_queue_pop(ctx->hmx_queue);
            if (dequant_worker_fn) {
                rt->deq_p.vtcm_dst          = (__fp16 *) up_hmx_buf[cur];
                rt->deq_p.weight_src_ddr    = up_raw_buf[cur];
                rt->deq_p.n_cols            = (int) n_cols;
                rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_up) ? (rt->vtcm_scale_up + (rt->up_per_ch ? nc : 0)) : NULL;
                rt->deq_p.w_scale_ct_stride = rt->up_ct_stride;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
            }

            hmx_f16_matmul_task_init(&task_up[cur], rt->vtcm_up[cur], rt->vtcm_f16_act, (__fp16 *) up_hmx_buf[cur],
                                     rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_up[cur]));

            if (s + 1 < n_chunk_cnt) {
                const size_t   nc_n     = (size_t) (s + 1) * n_chunk_n_cols;
                const size_t   n_cols_n = hex_smin(n - nc_n, (size_t) n_chunk_n_cols);
                const uint32_t height_n = is_tiled ? (hmx_ceil_div(n_cols_n, 32) * n_weight_tiles) : (uint32_t) n_cols_n;
                dma_queue_push(weight_dma, dma_make_data(up_raw_buf[next], rt->w_up + nc_n * rt->w_up_stride),
                               dma_dst_stride, dma_src_stride_u, dma_width_bytes, height_n);
            }

            const size_t nc_prev        = (size_t) (s - 1) * n_chunk_n_cols;
            const size_t n_cols_p       = hex_smin(n - nc_prev, (size_t) n_chunk_n_cols);
            const int    chunk_dst_cols = dst_cols - (int) nc_prev;
            if (chunk_dst_cols > 0) {
                const float * wsg_ep = (scale_in_epilogue && rt->vtcm_scale_gate) ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc_prev : 0)) : NULL;
                const float * wsu_ep = (scale_in_epilogue && rt->vtcm_scale_up)   ? (rt->vtcm_scale_up   + (rt->up_per_ch   ? nc_prev : 0)) : NULL;
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[prev], rt->vtcm_gate[prev], rt->vtcm_up[prev],
                    wsg_ep, wsu_ep, (int) n_rows, (int) n_cols_p, chunk_dst_cols);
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
                const float * wsg_ep = (scale_in_epilogue && rt->vtcm_scale_gate) ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc_last : 0)) : NULL;
                const float * wsu_ep = (scale_in_epilogue && rt->vtcm_scale_up)   ? (rt->vtcm_scale_up   + (rt->up_per_ch   ? nc_last : 0)) : NULL;
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[last], rt->vtcm_gate[last], rt->vtcm_up[last],
                    wsg_ep, wsu_ep, (int) n_rows, (int) n_cols_last, chunk_dst_cols);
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

static __attribute__((noinline)) void hmx_f16_mm_nx_glu_2d_seq(hmx_f16_mm_nx_glu_2d_rt_t * rt) {
    struct htp_ops_context * octx                 = rt->octx;
    struct htp_context *     ctx                  = octx->ctx;
    dma_queue *              weight_dma           = ctx->dma[0];
    tiled_dequant_task_fn_t  dequant_worker_fn    = rt->deq_p.dequant_worker_fn;
    const size_t             n                    = rt->n;
    const size_t             mr_end               = rt->mr_end;
    const int                m_chunk_n_rows       = rt->m_chunk_n_rows;
    const int                n_chunk_n_cols       = rt->n_chunk_n_cols;
    const uint32_t           n_chunk_cnt          = rt->n_chunk_cnt;
    const int                n_k_tiles            = rt->n_k_tiles;
    const int                n_weight_tiles       = rt->n_weight_tiles;
    const uint32_t           dma_dst_stride       = rt->dma_dst_stride;
    const uint32_t           dma_width_bytes      = rt->dma_width_bytes;
    const uint32_t           dma_src_stride_g     = rt->dma_src_stride_g;
    const uint32_t           dma_src_stride_u     = rt->dma_src_stride_u;
    const size_t             dst_elem_size        = rt->dst_elem_size;
    const size_t             dst_stride           = rt->dst_stride;
    const size_t             dst_row_bytes        = rt->dst_row_bytes;
    const size_t             res_out_stride_bytes = rt->res_out_stride_bytes;
    const int                dst_cols             = rt->dst_cols;
    const bool               is_tiled             = rt->is_tiled;
    const bool               scale_in_dequant     = rt->scale_in_dequant;
    const bool               scale_in_epilogue    = rt->scale_in_epilogue;

    void * w_hmx = dequant_worker_fn ? rt->vtcm_scratch[0] : rt->vtcm_weight_raw[0];
    hmx_f16_matmul_task_t task;
    rt->deq_p.vtcm_dst       = (__fp16 *) w_hmx;
    rt->deq_p.weight_src_ddr = rt->vtcm_weight_raw[0];

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        rt->act_params.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        for (uint32_t s = 0; s < n_chunk_cnt; ++s) {
            const size_t   nc          = (size_t) s * n_chunk_n_cols;
            const size_t   n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
            const size_t   n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
            const uint32_t height      = is_tiled ? (hmx_ceil_div(n_cols, 32) * n_weight_tiles) : (uint32_t) n_cols;

            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_gate + nc * rt->w_gate_stride),
                           dma_dst_stride, dma_src_stride_g, dma_width_bytes, height);
            dma_queue_pop(weight_dma);
            if (dequant_worker_fn) {
                rt->deq_p.n_cols            = (int) n_cols;
                rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_gate) ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc : 0)) : NULL;
                rt->deq_p.w_scale_ct_stride = rt->gate_ct_stride;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
            }
            hmx_f16_matmul_task_init(&task, rt->vtcm_gate[0], rt->vtcm_f16_act, (__fp16 *) w_hmx,
                                     rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            dma_queue_push(weight_dma, dma_make_data(rt->vtcm_weight_raw[0], rt->w_up + nc * rt->w_up_stride),
                           dma_dst_stride, dma_src_stride_u, dma_width_bytes, height);
            dma_queue_pop(weight_dma);
            if (dequant_worker_fn) {
                rt->deq_p.w_scale           = (scale_in_dequant && rt->vtcm_scale_up) ? (rt->vtcm_scale_up + (rt->up_per_ch ? nc : 0)) : NULL;
                rt->deq_p.w_scale_ct_stride = rt->up_ct_stride;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);
            }
            hmx_f16_matmul_task_init(&task, rt->vtcm_up[0], rt->vtcm_f16_act, (__fp16 *) w_hmx,
                                     rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            const int chunk_dst_cols = dst_cols - (int) nc;
            if (chunk_dst_cols > 0) {
                const float * wsg_ep = (scale_in_epilogue && rt->vtcm_scale_gate) ? (rt->vtcm_scale_gate + (rt->gate_per_ch ? nc : 0)) : NULL;
                const float * wsu_ep = (scale_in_epilogue && rt->vtcm_scale_up)   ? (rt->vtcm_scale_up   + (rt->up_per_ch   ? nc : 0)) : NULL;
                hmx_transfer_output_glu(
                    octx, &rt->glu_state, rt->vtcm_res_out[0], rt->vtcm_gate[0], rt->vtcm_up[0],
                    wsg_ep, wsu_ep, (int) n_rows, (int) n_cols, chunk_dst_cols);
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

int hmx_f16_mm_nx_glu_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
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

    const int32_t kernel_type       = kparams->kernel_type;
    const int     tile_size         = kparams->tile_size;
    const int     aligned_tile_size = kparams->aligned_tile_size;
    const bool    is_tiled          = (tile_size > 0);
    const int     tile_k            = htp_tensor_get_tile_k(weight_type);

    if (n == 0) {
        return HTP_STATUS_OK;
    }

    const size_t row_stride = htp_tensor_get_row_size(weight_type, k);

    const struct htp_tensor * s_gate = ((kparams->scale_mask & 1u) != 0) ? octx->src[3] : NULL;
    const struct htp_tensor * s_up   = ((kparams->scale_mask & 2u) != 0) ? octx->src[4] : NULL;
    const bool has_any_scale         = (s_gate != NULL || s_up != NULL);

    const int                   n_k_tiles         = k >> 5;
    const int                   n_weight_tiles    = is_tiled ? ((weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / tile_k)) : 0;
    const struct fastdiv_values n_k_tiles_div     = kparams->div_n_k_tiles;
    tiled_dequant_task_fn_t     dequant_worker_fn = hmx_f16_get_dequant_worker_fn(weight_type, is_tiled);

    const size_t vtcm_budget                  = ctx->vtcm_size;
    const int    m_chunk_n_rows               = kparams->m_chunk;
    const int    n_chunk_n_cols               = kparams->n_chunk;
    const int    pipeline                     = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int    act_hvx                      = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div = &kparams->div_n_act_hvx;
    const struct fastdiv_values * k_div       = &kparams->div_ne00_padded;

    const struct htp_tensor * norm_w = (kparams->norm_w_idx != 0) ? octx->src[kparams->norm_w_idx] : NULL;
    const uint32_t norm_group_size   = norm_w ? (uint32_t) norm_w->ne[0] : (uint32_t) k_valid;
    const uint32_t norm_len_vtcm     = (norm_w && norm_w->ne[0] < (uint32_t) k_valid) ? (uint32_t) norm_w->ne[0] : (uint32_t) k;
    const size_t vtcm_norm_bytes     = norm_w ? htp_mm_fused_norm_vtcm_bytes(norm_len_vtcm) : 0;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_glu(&L, kernel_type, weight_type, k,
                                     m_chunk_n_rows, n_chunk_n_cols, pipeline, act_hvx, aligned_tile_size,
                                     dst_elem_size, (size_t) kparams->vtcm_scale_size, vtcm_norm_bytes);
    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-f16-mm-nx-glu: VTCM overflow: used %zu budget %zu, m %d k %d n %zu mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    void * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_weight[1], pipeline)
    };
    __fp16 * vtcm_f16_act = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float  * vtcm_f32_act = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16 * vtcm_scales  = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    __fp16 * vtcm_gate[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_dst[1], pipeline)
    };
    __fp16 * vtcm_up[2]   = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_dst_up[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_dst_up[1], pipeline)
    };
    void   * vtcm_scratch[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline)
    };
    void   * vtcm_res_out[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline)
    };

    const bool     gate_per_ch      = s_gate && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, 0));
    const bool     up_per_ch        = s_up   && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, 1));
    const uint32_t gate_ct_stride   = gate_per_ch ? 32u : 0u;
    const uint32_t up_ct_stride     = up_per_ch   ? 32u : 0u;
    const size_t   gate_scale_bytes = s_gate ? (gate_per_ch ? (n * sizeof(float)) : sizeof(float)) : 0;
    const size_t   up_scale_bytes   = s_up   ? (up_per_ch   ? (n * sizeof(float)) : sizeof(float)) : 0;
    const size_t   gate_scale_off   = L.off_scale;
    const size_t   up_scale_off     = L.off_scale + (s_gate ? hex_round_up(gate_scale_bytes, 128) : 0);
    float *        vtcm_scale_gate  = VTCM_LAYOUT_PTR_OPTIONAL(float, base, gate_scale_off, s_gate != NULL);
    float *        vtcm_scale_up    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, up_scale_off,   s_up != NULL);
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

    const bool gate_scale_ok     = !s_gate || hmx_f16_scales_in_dequant(weight_type, vtcm_scale_gate, gate_per_ch ? n : 1u);
    const bool up_scale_ok       = !s_up   || hmx_f16_scales_in_dequant(weight_type, vtcm_scale_up, up_per_ch ? n : 1u);
    const bool scale_in_dequant  = has_any_scale && gate_scale_ok && up_scale_ok;
    const bool scale_in_epilogue = has_any_scale && !scale_in_dequant;

    hmx_output_glu_state_t glu_state;
    if (!resolve_fp16_output_glu_fns(kparams->glu_op, dst_elem_size, scale_in_epilogue,
                                     &glu_state.col_chunk_fn, &glu_state.store_quad_fn,
                                     &glu_state.store_tail_fn, &glu_state.store_strip_fn)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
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

    FARF(HIGH, "hmx-f16-mm-nx-glu: glu %u m %d (%d..%d) k %d n %zu wtype %d mc %d nc %d vtcm %zu/%zu",
         (unsigned) kparams->glu_op, m, m_start, m_start + m_rows, k, n, weight_type,
         m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const size_t w_gate_stride        = src_gate->nb[1];
    const size_t w_up_stride          = src_up->nb[1];
    const size_t res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
    const int    res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);

    glu_state.vtcm_act_scales     = NULL;
    glu_state.vtcm_wt_scales_up   = NULL;
    glu_state.w_scale_gate_c_mask = gate_per_ch ? ~0u : 0u;
    glu_state.w_scale_up_c_mask   = up_per_ch   ? ~0u : 0u;
    glu_state.n_groups            = 1u;
    glu_state.dst_stride          = (uint32_t) res_out_stride_elems;
    glu_state.dst_elem_size       = dst_elem_size;

    hmx_f16_mm_nx_glu_2d_rt_t rt = {
        .octx      = octx,
        .glu_state = glu_state,
        .act_params = {
            .ctx                = ctx,
            .dst                = vtcm_f16_act,
            .k_block            = k,
            .k_stride           = act_stride,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .k_div              = k_div,
            .k_valid            = k_valid,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = gate_dma_addr,
            .gate_row_bytes     = gate_row_bytes,
            .gate_elem_size     = gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .deq_p = {
            .k_block           = k,
            .row_stride        = row_stride,
            .weight_type       = weight_type,
            .n_k_tiles         = n_k_tiles,
            .n_k_tiles_div     = n_k_tiles_div,
            .dequant_worker_fn = dequant_worker_fn,
        },
        .vtcm_weight_raw      = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_f16_act         = vtcm_f16_act,
        .vtcm_scales          = vtcm_scales,
        .vtcm_gate            = { vtcm_gate[0], vtcm_gate[1] },
        .vtcm_up              = { vtcm_up[0], vtcm_up[1] },
        .vtcm_scratch         = { vtcm_scratch[0], vtcm_scratch[1] },
        .vtcm_res_out         = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_scale_gate      = vtcm_scale_gate,
        .vtcm_scale_up        = vtcm_scale_up,
        .act_dma_addr         = act_dma_addr,
        .gate_dma_addr        = gate_dma_addr,
        .gate_row_bytes       = gate_row_bytes,
        .w_gate               = src_gate->data,
        .w_up                 = src_up->data,
        .dst_dma_addr         = dst->data,
        .w_gate_stride        = w_gate_stride,
        .w_up_stride          = w_up_stride,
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
        .act_elem_size        = act_elem_size,
        .n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols),
        .dma_dst_stride       = is_tiled ? (uint32_t) aligned_tile_size : (uint32_t) row_stride,
        .dma_width_bytes      = is_tiled ? (uint32_t) tile_size : (uint32_t) row_stride,
        .dma_src_stride_g     = is_tiled ? (uint32_t) tile_size : (uint32_t) w_gate_stride,
        .dma_src_stride_u     = is_tiled ? (uint32_t) tile_size : (uint32_t) w_up_stride,
        .gate_ct_stride       = gate_ct_stride,
        .up_ct_stride         = up_ct_stride,
        .is_tiled             = is_tiled,
        .gate_per_ch          = gate_per_ch,
        .up_per_ch            = up_per_ch,
        .scale_in_dequant     = scale_in_dequant,
        .scale_in_epilogue    = scale_in_epilogue,
    };

    if (pipeline) {
        hmx_f16_mm_nx_glu_2d_pipe(&rt);
    } else {
        hmx_f16_mm_nx_glu_2d_seq(&rt);
    }

    return HTP_STATUS_OK;
}

typedef struct {
    struct htp_ops_context *            octx;
    const struct htp_mm_kernel_params * kparams;
    struct hmx_f16_act_params           act_params;
    hmx_f16_dequant_weight_params_t     deq_p;
    hmx_f16_output_params_t             out_p;
    __fp16 *                            vtcm_weight_raw[2];
    __fp16 *                            vtcm_f16_act;
    __fp16 *                            vtcm_output;
    void *                              vtcm_scratch0;
    void *                              vtcm_scratch1;
    void *                              vtcm_scratch2;
    void *                              vtcm_res_out[2];
    __fp16 *                            vtcm_scales;
    float *                             vtcm_scale;
    dma_addr_t                          act_dma_addr;
    dma_addr_t                          gate_dma_addr;
    size_t                              gate_row_bytes;
    size_t                              m_start;
    size_t                              mr_end;
    uint32_t                            n_weights;
    uint32_t                            act_elem_size;
    int                                 k;
    int                                 act_stride;
    int                                 m_chunk_n_rows;
    int                                 n_chunk_n_cols;
    int                                 n_k_tiles;
    bool                                is_tiled;
} hmx_f16_mm_nx_2d_rt_t;

static __attribute__((noinline)) void hmx_f16_mm_nx_2d_pipe(hmx_f16_mm_nx_2d_rt_t * rt) {
    struct htp_ops_context *            octx              = rt->octx;
    struct htp_context *                ctx               = octx->ctx;
    const struct htp_mm_kernel_params * kparams           = rt->kparams;
    const uint32_t                      n_weights         = rt->n_weights;
    const size_t                        mr_end            = rt->mr_end;
    const int                           k                 = rt->k;
    const int                           m_chunk_n_rows    = rt->m_chunk_n_rows;
    const int                           n_chunk_n_cols    = rt->n_chunk_n_cols;
    const int                           n_k_tiles         = rt->n_k_tiles;
    const bool                          is_tiled          = rt->is_tiled;

    hmx_f16_matmul_task_t task_slots[2];
    __fp16 * vtcm_output_bufs[2] = { rt->vtcm_output, (__fp16 *) rt->vtcm_scratch2 };

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows      = hex_smin(mr_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        rt->act_params.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t p = 0; p < n_weights; p++) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            const dma_addr_t weight       = src_w->data;
            dma_queue *      weight_dma   = octx->ctx->dma[0];
            const dma_addr_t dst_dma_addr = dst->data;
            const size_t     n            = src_w->ne[1];
            if (n == 0) continue;

            const int                     weight_type       = (int) src_w->type;
            const size_t                  row_stride        = htp_tensor_get_row_size(weight_type, k);
            const int                     tile_size         = is_tiled ? (int) htp_tensor_get_tile_size(weight_type) : 0;
            const int                     aligned_tile_size = is_tiled ? (int) htp_tensor_get_tile_padded_size(weight_type) : 0;
            const int                     n_weight_tiles    = is_tiled ? ((weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / (int) htp_tensor_get_tile_k(weight_type))) : 0;
            const tiled_dequant_task_fn_t dequant_worker_fn = hmx_f16_get_dequant_worker_fn(weight_type, is_tiled);

            void * vtcm_raw_bufs[4] = {
                rt->vtcm_weight_raw[0],
                rt->vtcm_weight_raw[1],
                dequant_worker_fn ? (void *) rt->vtcm_weight_raw[0] : rt->vtcm_scratch0,
                dequant_worker_fn ? (void *) rt->vtcm_weight_raw[1] : rt->vtcm_scratch1,
            };
            void * vtcm_weight_bufs[4] = {
                dequant_worker_fn ? rt->vtcm_scratch0 : (void *) rt->vtcm_weight_raw[0],
                dequant_worker_fn ? rt->vtcm_scratch1 : (void *) rt->vtcm_weight_raw[1],
                rt->vtcm_scratch0,
                rt->vtcm_scratch1,
            };

            const size_t   weight_stride        = src_w->nb[1];
            const size_t   dst_elem_size        = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const size_t   dst_stride           = dst->nb[1] / dst_elem_size;
            const size_t   dst_row_bytes        = dst->nb[1];
            const size_t   res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
            const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
            const int      dst_cols             = (int) dst->ne[0];
            const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);
            const uint32_t dma_dst_stride       = is_tiled ? (uint32_t) aligned_tile_size : (uint32_t) row_stride;
            const uint32_t dma_src_stride       = is_tiled ? (uint32_t) tile_size : (uint32_t) weight_stride;
            const uint32_t dma_width_bytes      = is_tiled ? (uint32_t) tile_size : (uint32_t) row_stride;

            const struct htp_tensor * p_scale = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 1 + p] : NULL;
            const bool     p_per_ch           = p_scale && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, p));
            const uint32_t p_ct_stride        = p_per_ch ? 32u : 0u;
            const uint32_t p_c_mask           = p_per_ch ? ~0u : 0u;
            if (p_scale) {
                const size_t p_sbytes = p_per_ch ? (n * sizeof(float)) : sizeof(float);
                htp_mm_load_scale(weight_dma, rt->vtcm_scale, p_scale->data, p_sbytes, !p_per_ch);
            }
            const bool     p_scale_in_deq     = p_scale && hmx_f16_scales_in_dequant(weight_type, rt->vtcm_scale, p_per_ch ? n : 1u);
            const bool     p_scale_in_ep      = p_scale && !p_scale_in_deq;

            rt->deq_p.row_stride        = row_stride;
            rt->deq_p.weight_type       = weight_type;
            rt->deq_p.dequant_worker_fn = dequant_worker_fn;
            rt->deq_p.w_scale_ct_stride = p_ct_stride;
            rt->out_p.dst_stride        = res_out_stride_elems;
            rt->out_p.dst_elem_size     = dst_elem_size;
            rt->out_p.w_scale_c_mask    = p_c_mask;

            // Preamble: prime chunk 0 + dummy output writeback
            const size_t   n_cols0   = hex_smin(n, (size_t) n_chunk_n_cols);
            const uint32_t height_A0 = is_tiled ? hmx_ceil_div(n_cols0, 32) * n_weight_tiles : n_cols0;
            dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height_A0);
            if (1 < n_chunk_cnt) {
                const size_t   n_cols_A1 = hex_smin(n - (size_t) n_chunk_n_cols, (size_t) n_chunk_n_cols);
                const uint32_t height_A1 = is_tiled ? hmx_ceil_div(n_cols_A1, 32) * n_weight_tiles : n_cols_A1;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[1], weight + (size_t) n_chunk_n_cols * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_A1);
            }

            void * raw0 = (void *) dma_queue_pop(weight_dma).dst;
            rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[0];
            rt->deq_p.weight_src_ddr = raw0;
            rt->deq_p.n_cols         = (int) n_cols0;
            rt->deq_p.w_scale        = p_scale_in_deq ? rt->vtcm_scale : NULL;
            hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

            hmx_f16_matmul_task_init(&task_slots[0], vtcm_output_bufs[0],
                                     rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[0],
                                     rt->vtcm_scales, n_row_tiles,
                                     hmx_ceil_div(n_cols0, HTP_MM_HMX_TILE_N_COLS), (uint32_t) n_k_tiles);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_slots[0]));

            dma_queue_push(weight_dma, dma_make_data(0, rt->vtcm_res_out[0]), 0, 0, 0, 0);

            if (2 < n_chunk_cnt) {
                const size_t   nc2       = 2u * (size_t) n_chunk_n_cols;
                const size_t   n_cols_p2 = hex_smin(n - nc2, (size_t) n_chunk_n_cols);
                const uint32_t height_p2 = is_tiled ? hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles : n_cols_p2;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[2], weight + nc2 * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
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
                rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[i & 3];
                rt->deq_p.weight_src_ddr = curr_raw;
                rt->deq_p.n_cols         = (int) n_cols;
                rt->deq_p.w_scale        = p_scale_in_deq ? (rt->vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

                hmx_queue_pop(ctx->hmx_queue);
                hmx_f16_matmul_task_init(&task_slots[cur], vtcm_output_bufs[cur],
                                         rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i & 3],
                                         rt->vtcm_scales, n_row_tiles,
                                         hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS), (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task_slots[cur]));

                const int chunk_dst_cols = dst_cols - (int) nc_prev;
                if (chunk_dst_cols > 0) {
                    rt->out_p.dst      = rt->vtcm_res_out[prev];
                    rt->out_p.vtcm_src = vtcm_output_bufs[prev];
                    rt->out_p.n_cols   = (int) n_cols_p;
                    rt->out_p.dst_cols = chunk_dst_cols;
                    rt->out_p.w_scale  = p_scale_in_ep ? (rt->vtcm_scale + (p_per_ch ? nc_prev : 0)) : NULL;
                    hmx_f16_transfer_output(octx, &rt->out_p);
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
                    const uint32_t height_p2 = is_tiled ? hmx_ceil_div(n_cols_p2, 32) * n_weight_tiles : n_cols_p2;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 2) & 3], weight + nc_p2 * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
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
                    rt->out_p.dst      = rt->vtcm_res_out[last];
                    rt->out_p.vtcm_src = vtcm_output_bufs[last];
                    rt->out_p.n_cols   = (int) n_cols_last;
                    rt->out_p.dst_cols = chunk_dst_cols;
                    rt->out_p.w_scale  = p_scale_in_ep ? (rt->vtcm_scale + (p_per_ch ? nc_last : 0)) : NULL;
                    hmx_f16_transfer_output(octx, &rt->out_p);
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

static __attribute__((noinline)) void hmx_f16_mm_nx_2d_seq(hmx_f16_mm_nx_2d_rt_t * rt) {
    struct htp_ops_context *            octx              = rt->octx;
    struct htp_context *                ctx               = octx->ctx;
    const struct htp_mm_kernel_params * kparams           = rt->kparams;
    const uint32_t                      n_weights         = rt->n_weights;
    const size_t                        mr_end            = rt->mr_end;
    const int                           k                 = rt->k;
    const int                           m_chunk_n_rows    = rt->m_chunk_n_rows;
    const int                           n_chunk_n_cols    = rt->n_chunk_n_cols;
    const int                           n_k_tiles         = rt->n_k_tiles;
    const bool                          is_tiled          = rt->is_tiled;

    hmx_f16_matmul_task_t task;

    rt->out_p.dst      = rt->vtcm_res_out[0];
    rt->out_p.vtcm_src = rt->vtcm_output;

    for (size_t mr = rt->m_start; mr < mr_end; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

        rt->act_params.act_dma_addr = rt->act_dma_addr + (size_t) mr * rt->act_stride * rt->act_elem_size;
        if (rt->gate_dma_addr != 0) {
            rt->act_params.gate_dma_addr = rt->gate_dma_addr + (size_t) mr * rt->gate_row_bytes;
        }
        rt->act_params.n_rows       = (int) n_rows;
        hmx_f16_transfer_act(&rt->act_params);

        rt->out_p.n_rows = (int) n_rows;

        for (uint32_t p = 0; p < n_weights; p++) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            const dma_addr_t weight       = src_w->data;
            dma_queue *      weight_dma   = octx->ctx->dma[0];
            const dma_addr_t dst_dma_addr = dst->data;
            const size_t     n            = src_w->ne[1];
            if (n == 0) continue;

            const int                     weight_type       = (int) src_w->type;
            const size_t                  row_stride        = htp_tensor_get_row_size(weight_type, k);
            const int                     tile_size         = is_tiled ? (int) htp_tensor_get_tile_size(weight_type) : 0;
            const int                     aligned_tile_size = is_tiled ? (int) htp_tensor_get_tile_padded_size(weight_type) : 0;
            const int                     n_weight_tiles    = is_tiled ? ((weight_type == HTP_TYPE_Q4_0) ? n_k_tiles : (k / (int) htp_tensor_get_tile_k(weight_type))) : 0;
            const tiled_dequant_task_fn_t dequant_worker_fn = hmx_f16_get_dequant_worker_fn(weight_type, is_tiled);

            void * vtcm_raw_bufs[2]    = { rt->vtcm_weight_raw[0], dequant_worker_fn ? (void *) rt->vtcm_weight_raw[0] : rt->vtcm_scratch0 };
            void * vtcm_weight_bufs[2] = { dequant_worker_fn ? rt->vtcm_scratch0 : (void *) rt->vtcm_weight_raw[0], rt->vtcm_scratch0 };

            const size_t   weight_stride        = src_w->nb[1];
            const size_t   dst_elem_size        = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const size_t   dst_stride           = dst->nb[1] / dst_elem_size;
            const size_t   dst_row_bytes        = dst->nb[1];
            const size_t   res_out_stride_bytes = hex_align_up((size_t) n_chunk_n_cols * dst_elem_size, 128);
            const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);
            const int      dst_cols             = (int) dst->ne[0];
            const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);
            const uint32_t dma_dst_stride       = is_tiled ? (uint32_t) aligned_tile_size : (uint32_t) row_stride;
            const uint32_t dma_src_stride       = is_tiled ? (uint32_t) tile_size : (uint32_t) weight_stride;
            const uint32_t dma_width_bytes      = is_tiled ? (uint32_t) tile_size : (uint32_t) row_stride;

            const struct htp_tensor * p_scale = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 1 + p] : NULL;
            const bool     p_per_ch           = p_scale && htp_mm_scale_is_per_channel(htp_mm_scale_mode_get(kparams->scale_mode, p));
            const uint32_t p_ct_stride        = p_per_ch ? 32u : 0u;
            const uint32_t p_c_mask           = p_per_ch ? ~0u : 0u;
            if (p_scale) {
                const size_t p_sbytes = p_per_ch ? (n * sizeof(float)) : sizeof(float);
                htp_mm_load_scale(weight_dma, rt->vtcm_scale, p_scale->data, p_sbytes, !p_per_ch);
            }
            const bool     p_scale_in_deq     = p_scale && hmx_f16_scales_in_dequant(weight_type, rt->vtcm_scale, p_per_ch ? n : 1u);
            const bool     p_scale_in_ep      = p_scale && !p_scale_in_deq;

            rt->deq_p.row_stride        = row_stride;
            rt->deq_p.weight_type       = weight_type;
            rt->deq_p.dequant_worker_fn = dequant_worker_fn;
            rt->deq_p.w_scale_ct_stride = p_ct_stride;
            rt->out_p.dst_stride        = res_out_stride_elems;
            rt->out_p.dst_elem_size     = dst_elem_size;
            rt->out_p.w_scale_c_mask    = p_c_mask;

            if (n > 0) {
                const size_t   n_cols = hex_smin(n, (size_t) n_chunk_n_cols);
                const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * n_weight_tiles : n_cols;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height);
            }

            for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc          = (size_t) i * n_chunk_n_cols;
                const size_t n_cols      = hex_smin(n - nc, (size_t) n_chunk_n_cols);
                const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
                const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
                if (i > 0) {
                    dma_queue_pop(weight_dma);
                }

                rt->deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[i % 2];
                rt->deq_p.weight_src_ddr = curr_raw;
                rt->deq_p.n_cols         = (int) n_cols;
                rt->deq_p.w_scale        = p_scale_in_deq ? (rt->vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                hmx_f16_dequant_weight_chunk(octx, &rt->deq_p);

                const size_t nc_next = nc + (size_t) n_chunk_n_cols;
                if (nc_next < n) {
                    const size_t   n_cols_next = hex_smin(n - nc_next, (size_t) n_chunk_n_cols);
                    const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * n_weight_tiles : n_cols_next;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
                }

                hmx_f16_matmul_task_init(&task, rt->vtcm_output, rt->vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2],
                                         rt->vtcm_scales, n_row_tiles, n_col_tiles, (uint32_t) n_k_tiles);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
                hmx_queue_pop(ctx->hmx_queue);

                int chunk_dst_cols = dst_cols - (int) nc;
                if (chunk_dst_cols > 0) {
                    rt->out_p.n_cols   = (int) n_cols;
                    rt->out_p.dst_cols = chunk_dst_cols;
                    rt->out_p.w_scale  = p_scale_in_ep ? (rt->vtcm_scale + (p_per_ch ? nc : 0)) : NULL;
                    hmx_f16_transfer_output(octx, &rt->out_p);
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

int hmx_f16_mm_nx_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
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

    const int                   n_k_tiles         = k >> 5;
    const struct fastdiv_values n_k_tiles_div     = kparams->div_n_k_tiles;
    const bool                  is_tiled          = (kparams->tile_size > 0);
    const int                   vtcm_wtype        = (int) kparams->vtcm_wtype;
    const int                   aligned_tile_size = (int) kparams->aligned_tile_size;
    const size_t                vtcm_budget       = ctx->vtcm_size;

    const int                     m_chunk_n_rows = kparams->m_chunk;
    const int                     n_chunk_n_cols = kparams->n_chunk;
    const int                     pipeline       = (kparams->flags & HTP_MM_FLAG_PIPELINE) != 0;
    const int                     act_hvx        = kparams->n_act_hvx;
    const struct fastdiv_values * act_hvx_div    = &kparams->div_n_act_hvx;
    const struct fastdiv_values * k_div          = &kparams->div_ne00_padded;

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
    htp_mm_hmx_vtcm_layout_build_ex_scaled(&L, HTP_MM_KERNEL_HMX_F16_2D, vtcm_wtype, k,
                                           m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_hvx, aligned_tile_size, 0,
                                           (size_t) kparams->vtcm_scale_size, 0, max_dst_elem_size, vtcm_norm_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-f16-mm-nx-2d: VTCM overflow: used %zu budget %zu, m %d k %d mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  * vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };
    __fp16  * vtcm_f16_act   = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   * vtcm_f32_act   = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  * vtcm_output    = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    * vtcm_scratch0  = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    * vtcm_scratch1  = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    * vtcm_scratch2  = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    void    * vtcm_res_out[2] = {
        VTCM_LAYOUT_PTR(void, base, L.off_res_out[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_res_out[1], pipeline),
    };
    __fp16  * vtcm_scales    = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    const struct htp_tensor * norm_gate = (kparams->norm_glu_op != 0) ? octx->src[kparams->norm_w_idx + 1] : NULL;
    const dma_addr_t gate_dma_addr      = norm_gate ? norm_gate->data : 0;
    const size_t     gate_row_bytes     = norm_gate ? norm_gate->nb[1] : 0;
    const uint32_t   gate_elem_size     = norm_gate ? ((norm_gate->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float)) : 0;
    float   * vtcm_scale     = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, kparams->scale_mask != 0);
    float   * vtcm_norm      = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, norm_w != NULL);
    if (norm_w) {
        const bool deinterleave_norm = (act_elem_size == sizeof(__fp16)) && !(norm_gate != NULL && norm_group_size == 128u);
        htp_mm_load_norm(octx->ctx->dma[0], vtcm_norm, vtcm_f32_act, norm_w, norm_group_size, deinterleave_norm);
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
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

    FARF(HIGH, "hmx-f16-mm-nx-2d: n_weights %u m %d (%d..%d) k %d wtype %d mc %d nc %d vtcm %zu/%zu",
         n_weights, m, m_start, m_start + m_rows, k, vtcm_wtype, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_f16_mm_nx_2d_rt_t rt = {
        .octx    = octx,
        .kparams = kparams,
        .act_params = {
            .ctx                = ctx,
            .dst                = vtcm_f16_act,
            .k_block            = k,
            .k_stride           = act_stride,
            .n_hvx              = act_hvx,
            .act_hvx_div        = act_hvx_div,
            .k_div              = k_div,
            .k_valid            = k_valid,
            .vtcm_f32_act       = vtcm_f32_act,
            .vtcm_f32_act_bytes = L.act_f32_bytes,
            .act_elem_size      = act_elem_size,
            .vtcm_norm          = vtcm_norm,
            .norm_eps           = kparams->norm_eps,
            .gate_dma_addr      = gate_dma_addr,
            .gate_row_bytes     = gate_row_bytes,
            .gate_elem_size     = gate_elem_size,
            .norm_group_size    = norm_group_size,
            .norm_glu_op        = kparams->norm_glu_op,
        },
        .deq_p = {
            .k_block       = k,
            .n_k_tiles     = n_k_tiles,
            .n_k_tiles_div = n_k_tiles_div,
        },
        .out_p = {
            .bias_elem_size = sizeof(float),
        },
        .vtcm_weight_raw = { vtcm_weight_raw[0], vtcm_weight_raw[1] },
        .vtcm_f16_act    = vtcm_f16_act,
        .vtcm_output     = vtcm_output,
        .vtcm_scratch0   = vtcm_scratch0,
        .vtcm_scratch1   = vtcm_scratch1,
        .vtcm_scratch2   = vtcm_scratch2,
        .vtcm_res_out    = { vtcm_res_out[0], vtcm_res_out[1] },
        .vtcm_scales     = vtcm_scales,
        .vtcm_scale      = vtcm_scale,
        .act_dma_addr    = act_dma_addr,
        .gate_dma_addr   = gate_dma_addr,
        .gate_row_bytes  = gate_row_bytes,
        .m_start         = (size_t) m_start,
        .mr_end          = (size_t) (m_start + m_rows),
        .n_weights       = n_weights,
        .act_elem_size   = act_elem_size,
        .k               = k,
        .act_stride      = act_stride,
        .m_chunk_n_rows  = m_chunk_n_rows,
        .n_chunk_n_cols  = n_chunk_n_cols,
        .n_k_tiles       = n_k_tiles,
        .is_tiled        = is_tiled,
    };

    if (pipeline) {
        hmx_f16_mm_nx_2d_pipe(&rt);
    } else {
        hmx_f16_mm_nx_2d_seq(&rt);
    }

    return HTP_STATUS_OK;
}

int hmx_f16_mm_id_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_id_2d_params_t * p) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    dma_queue * const               weight_dma        = p->weight_dma;
    const dma_addr_t                dst               = p->dsts[0];
    const dma_addr_t                activation        = p->activation;
    const size_t                    act_elem_size     = p->act_elem_size;
    const size_t                    dst_elem_size     = p->dst_elem_size;
    const dma_addr_t                weight            = p->weights[0];
    const int                       m                 = p->m;
    const int                       k                 = p->k;
    const int                       n                 = p->n;
    const int                       k_valid           = p->k_valid;
    const int                       ne11              = p->ne11;
    const size_t                    act_nb1           = p->act_nb1;
    const size_t                    act_nb2           = p->act_nb2;
    const size_t                    dst_nb1           = p->dst_nb1;
    const size_t                    dst_nb2           = p->dst_nb2;
    const int                       weight_stride     = p->weight_stride;
    const int                       weight_type       = p->weight_type;
    const struct mmid_row_mapping * matrix_rows       = p->matrix_rows;
    const int                       cur_a             = p->cur_a;
    const int                       mapping_stride    = p->mapping_stride;
    const int                       m_start           = p->m_start;
    const int                       m_end             = p->m_end;
    const dma_addr_t                scale_addr        = (p->scale_addrs && p->scale_bytes_arr) ? p->scale_addrs[0] : 0;
    const size_t                    scale_bytes       = (p->scale_addrs && p->scale_bytes_arr) ? p->scale_bytes_arr[0] : 0;
    const bool                      scale_per_channel = (p->scale_per_ch_arr != NULL) && (p->scale_per_ch_arr[0] != 0);

    const int tile_size         = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;

    const int mr_limit     = hex_smin(m, m_end);
    const int m_valid_core = mr_limit - m_start;
    if (m_valid_core <= 0) {
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return 0;
    }

    const int    m_core_padded = hex_align_up(m_valid_core, HTP_MM_HMX_TILE_N_ROWS);
    const size_t row_stride    = htp_tensor_get_row_size(weight_type, k);

    const int                   n_k_tiles      = k / HTP_MM_HMX_TILE_N_COLS;
    const uint32_t              n_weight_tiles = k / htp_tensor_get_tile_k(weight_type);
    const struct fastdiv_values n_k_tiles_div  = kparams->div_n_k_tiles;
    const size_t                vtcm_budget    = ctx->vtcm_size;
    size_t                      vtcm_used      = 0;

    const bool              is_tiled          = (tile_size > 0);
    tiled_dequant_task_fn_t dequant_worker_fn = hmx_f16_get_dequant_worker_fn(weight_type, is_tiled);

    const uint32_t dma_dst_stride  = is_tiled ? aligned_tile_size : row_stride;
    const uint32_t dma_src_stride  = is_tiled ? tile_size : weight_stride;
    const uint32_t dma_width_bytes = is_tiled ? tile_size : row_stride;

    const bool   has_scale        = (scale_bytes > 0 && scale_addr != 0);
    const size_t vtcm_scale_bytes = has_scale ? hex_align_up(scale_bytes, 128) : 0;

    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0;
    int act_hvx = 0;
    if (!htp_mm_hmx_solve_2d_params_ex_scaled(
            HTP_MM_KERNEL_HMX_F16_2D, weight_type, (uint32_t) k, (uint32_t) m_core_padded,
            (uint32_t) n, (uint32_t) m_core_padded, (uint32_t) m_core_padded,
            (int) octx->n_hvx, /*pipeline=*/false, /*is_matmul_id=*/true,
            (uint32_t) aligned_tile_size, /*bias_size=*/0, vtcm_scale_bytes, 0, 0, dst_elem_size, vtcm_budget,
            &m_chunk_n_rows, &n_chunk_n_cols, &act_hvx, &vtcm_used)) {
        FARF(ERROR, "hmx-f16-mm-id-2d: VTCM too small: m %d k %d n %d budget %zu", m_core_padded, k, n, vtcm_budget);
        return -1;
    }

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex_scaled(
        &L, HTP_MM_KERNEL_HMX_F16_2D, weight_type, (uint32_t) k,
        m_chunk_n_rows, n_chunk_n_cols, 1, /*pipeline=*/false,
        (uint32_t) act_hvx, (uint32_t) aligned_tile_size, 0, vtcm_scale_bytes, 0, dst_elem_size, 0);

    uint8_t * const base   = (uint8_t *) ctx->vtcm_base;
    __fp16  * vtcm_weight   = VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]);
    __fp16  * vtcm_f16_act  = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   * vtcm_f32_act  = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  * vtcm_output   = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    * vtcm_scratch0 = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    uint8_t * vtcm_res_out  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_res_out[0]);
    __fp16  * vtcm_scales   = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    float   * vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, has_scale);
    uint8_t * vtcm_lut      = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_lut, L.lut_bytes > 0);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));
    if (has_scale) {
        htp_mm_load_scale(weight_dma, vtcm_scale, scale_addr, scale_bytes, !scale_per_channel);
    }
    const bool     scale_in_dequant  = has_scale && hmx_f16_scales_in_dequant(weight_type, vtcm_scale, scale_per_channel ? (size_t) n : 1u);
    const bool     scale_in_epilogue = has_scale && !scale_in_dequant;
    const uint32_t scale_ct_stride   = scale_per_channel ? 32u : 0u;
    const uint32_t scale_c_mask      = scale_per_channel ? ~0u : 0u;
    if (L.lut_bytes > 0) {
        iq2xxs_lut_copy(vtcm_lut);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const struct fastdiv_values act_hvx_div = init_fastdiv_values((uint32_t) act_hvx);
    hmx_f16_matmul_task_t task;
    void * vtcm_raw_bufs[2]    = { vtcm_weight, dequant_worker_fn ? vtcm_weight : vtcm_scratch0 };
    void * vtcm_weight_bufs[2] = { dequant_worker_fn ? vtcm_scratch0 : vtcm_weight, vtcm_scratch0 };
    const uint32_t n_chunk_cnt          = (uint32_t) hmx_ceil_div(n, n_chunk_n_cols);
    const size_t   res_out_stride_bytes = hex_align_up(n_chunk_n_cols * dst_elem_size, 128);
    const int      res_out_stride_elems = (int) (res_out_stride_bytes / dst_elem_size);

    hmx_f16_act_gathered_params_t act_p = {
        .dst                = vtcm_f16_act,
        .act_dma_addr       = activation,
        .act_elem_size      = act_elem_size,
        .k_block            = k,
        .matrix_rows        = matrix_rows,
        .cur_a              = cur_a,
        .mapping_stride     = mapping_stride,
        .ne11               = ne11,
        .nb11               = act_nb1,
        .nb12               = act_nb2,
        .k_valid            = k_valid,
        .n_hvx              = act_hvx,
        .act_hvx_div        = &act_hvx_div,
        .ne11_div           = &kparams->div_ne1,
        .vtcm_f32_act       = vtcm_f32_act,
        .vtcm_f32_act_bytes = L.act_f32_bytes,
    };
    hmx_f16_dequant_weight_params_t deq_p = {
        .k_block           = k,
        .row_stride        = row_stride,
        .weight_type       = weight_type,
        .n_k_tiles         = n_k_tiles,
        .n_k_tiles_div     = n_k_tiles_div,
        .dequant_worker_fn = dequant_worker_fn,
        .w_scale_ct_stride = scale_ct_stride,
    };
    hmx_f16_output_params_t out_p = {
        .dst            = vtcm_res_out,
        .vtcm_src       = vtcm_output,
        .dst_stride     = res_out_stride_elems,
        .dst_elem_size  = dst_elem_size,
        .bias_elem_size = sizeof(float),
        .w_scale_c_mask = scale_c_mask,
    };

    for (size_t mr = (size_t) m_start; mr < (size_t) mr_limit; mr += m_chunk_n_rows) {
        const size_t n_rows         = hex_smin((size_t) mr_limit - mr, m_chunk_n_rows);
        const size_t n_row_tiles    = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
        const bool   overlap_w_next = (n_rows <= 200u);

        act_p.start_row = (int) mr;
        act_p.n_rows    = (int) n_rows;
        hmx_f16_transfer_act_gathered(octx, &act_p);

        if (n > 0) {
            const size_t   n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height = is_tiled ? hmx_ceil_div(n_cols, 32) * n_weight_tiles : n_cols;
            dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[0], weight),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height);
        }

        out_p.n_rows = (int) n_rows;

        for (uint32_t i = 0; i < n_chunk_cnt; ++i) {
            const size_t nc          = (size_t) i * n_chunk_n_cols;
            const size_t n_cols      = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;
            if (overlap_w_next && i > 0) {
                for (size_t s = 0; s < n_rows; ++s) {
                    dma_queue_pop(weight_dma);
                }
            }

            deq_p.vtcm_dst       = (__fp16 *) vtcm_weight_bufs[i % 2];
            deq_p.weight_src_ddr = curr_raw;
            deq_p.n_cols         = (int) n_cols;
            deq_p.w_scale        = scale_in_dequant ? (vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_f16_dequant_weight_chunk(octx, &deq_p);

            const size_t nc_next = nc + n_chunk_n_cols;
            if (overlap_w_next && nc_next < (size_t) n) {
                const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * n_weight_tiles : n_cols_next;
                dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
            }

            hmx_f16_matmul_task_init(&task, vtcm_output, vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2],
                                     vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_f16_matmul_worker, &task));
            hmx_queue_pop(ctx->hmx_queue);

            out_p.n_cols   = (int) n_cols;
            out_p.dst_cols = (int) n_cols;
            out_p.w_scale  = scale_in_epilogue ? (vtcm_scale + (scale_per_channel ? nc : 0)) : NULL;
            hmx_f16_transfer_output(octx, &out_p);

            if (overlap_w_next) {
                push_scattered_dst_rows(
                    weight_dma, dst + nc * dst_elem_size, vtcm_res_out,
                    (uint32_t) mr, (uint32_t) n_rows, res_out_stride_bytes, n_cols * dst_elem_size,
                    matrix_rows, (uint32_t) cur_a, (uint32_t) mapping_stride, dst_nb1, dst_nb2);
            } else {
                sync_scattered_dst_rows(
                    weight_dma, dst + nc * dst_elem_size, vtcm_res_out,
                    (uint32_t) mr, (uint32_t) n_rows, res_out_stride_bytes, n_cols * dst_elem_size,
                    matrix_rows, (uint32_t) cur_a, (uint32_t) mapping_stride, dst_nb1, dst_nb2);
                if (nc_next < (size_t) n) {
                    const size_t   n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                    const uint32_t height_next = is_tiled ? hmx_ceil_div(n_cols_next, 32) * n_weight_tiles : n_cols_next;
                    dma_queue_push(weight_dma, dma_make_data(vtcm_raw_bufs[(i + 1) % 2], weight + nc_next * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
                }
            }
        }
        if (overlap_w_next && n_chunk_cnt > 0) {
            for (size_t s = 0; s < n_rows; ++s) {
                dma_queue_pop(weight_dma);
            }
        }
    }

    return 0;
}

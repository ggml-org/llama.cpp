#ifndef QWEN35_NPU_H
#define QWEN35_NPU_H

#if defined(__hexagon__)
#include <HAP_perf.h>
#endif

#include "qwen35-protocol.h"
#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// === flash-attn-ops.h ===

#define HTP_FA_HMX_TILE_SIZE   2048

#define HMX_FA_DMA_CACHE_SIZE  4
#define HTP_FA_M_INITIAL_VAL  -10000.0f
#define FA_MAX_KV_BLOCKS       2048
#define FA_MIN_KV_BLOCKS       3
#define FA_MAX_ROW_TILES       128

struct hmx_fa_vtcm_layout {
    size_t off_q_tiles;
    size_t off_q_dma;
    size_t off_o_tiles[2];
    size_t off_k_fp16[2];
    size_t off_v_fp16[2];
    size_t off_k_q8[2];
    size_t off_v_q8[2];
    size_t off_k_d[2];
    size_t off_v_d[2];
    size_t off_k_tiles[2];
    size_t off_v_tiles[2];
    size_t off_s_tiles[2];
    size_t off_p_tiles[2];
    size_t off_d_tiles[2];
    size_t off_m_vec;
    size_t off_l_vec;
    size_t off_row_bufs;
    size_t off_hmx_scales_id;
    size_t off_hmx_scales_qk;
    size_t off_mask_buf;

    size_t q_tile_bytes;
    size_t o_tile_bytes;
    size_t k_tile_bytes;
    size_t s_tile_bytes;
    size_t d_tile_bytes;
    size_t m_line_bytes;
    size_t m_buf_slot_bytes;
    size_t col_vec_bytes;
    size_t group_b_bytes;

    size_t row_buf_stride;
    size_t mask_buf_row_stride;

    bool   pipeline;
    size_t total_bytes;
};

static inline void hmx_fa_vtcm_layout_build(
        struct hmx_fa_vtcm_layout * L,
        size_t gqa_factor, size_t DK, size_t DV,
        size_t Br, size_t Bc, size_t n_hvx, bool pipeline, bool kv_is_q8) {
    const size_t g_br         = hex_align_up(gqa_factor * Br, HMX_FP16_TILE_N_ROWS);
    const size_t q_tile_size  = hex_align_up(g_br * DK * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t o_tile_size  = hex_align_up(g_br * DV * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t k_tile_size  = hex_align_up(Bc   * DK * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t v_tile_size  = hex_align_up(Bc   * DV * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t s_tile_size  = hex_align_up(g_br * Bc * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t d_tile_size  = (g_br / HMX_FP16_TILE_N_ROWS) * HTP_FA_HMX_TILE_SIZE;

    const size_t q_dma_size   = hex_align_up(g_br * hex_smax(DK, DV) * sizeof(__fp16), 128);
    const size_t k_dma_size   = hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 128);
    const size_t v_dma_size   = hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 128);
    const size_t k_q8_size    = hex_align_up(Bc * DK, 128);
    const size_t v_q8_size    = hex_align_up(Bc * DV, 128);
    const size_t kv_d_size    = hex_align_up(Bc * (DK / 32) * sizeof(__fp16) + 128u, 128);
    const size_t col_vec_size = hex_align_up((g_br >> 4) * 128u,  256);
    const size_t row_vec_size = hex_align_up(Bc   * sizeof(__fp16), 256);
    const size_t m_line_size  = hex_align_up(Bc   * sizeof(__fp16), 128);
    const size_t m_buf_slot   = hex_align_up(Br * m_line_size, 256);
    const size_t m_buf_size   = m_buf_slot * HMX_FA_DMA_CACHE_SIZE;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_q_tiles,       q_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[0],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[1],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_d_tiles[0],    d_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_d_tiles[1], d_tile_size, pipeline);

    size_t off_group_b_c = hex_align_up(off, HTP_FA_HMX_TILE_SIZE);

    size_t off_group_b = off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_b, off_k_tiles[0],    k_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_k_tiles[1], k_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_v_tiles[0],    v_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_v_tiles[1], v_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_s_tiles[0],    s_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_s_tiles[1], s_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_p_tiles[0],    s_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_p_tiles[1], s_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_row_bufs,      row_vec_size * 4 * n_hvx);

    const size_t group_b_size = off_group_b - off_group_b_c;

    size_t off_group_c = off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_c, off_q_dma,         q_dma_size);

    const size_t group_c_size = off_group_c - off_group_b_c;

    off = off_group_b_c + hex_smax(group_b_size, group_c_size);

    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_fp16[0], k_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_fp16[1], k_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_fp16[0], v_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_fp16[1], v_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_q8[0], k_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_q8[1], k_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_q8[0], v_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_q8[1], v_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_d[0],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_d[1],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_d[0],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_d[1],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC(off, off_m_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_l_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_id, 256);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_qk, 256);
    VTCM_LAYOUT_ALLOC(off, off_mask_buf,      m_buf_size);

    L->q_tile_bytes        = q_tile_size;
    L->o_tile_bytes        = o_tile_size;
    L->k_tile_bytes        = k_tile_size;
    L->col_vec_bytes       = col_vec_size;
    L->s_tile_bytes        = s_tile_size;
    L->d_tile_bytes        = (pipeline ? 2u : 1u) * d_tile_size;
    L->m_line_bytes        = m_line_size;
    L->m_buf_slot_bytes    = m_buf_slot;
    L->group_b_bytes       = group_b_size;
    L->row_buf_stride      = row_vec_size / 128;
    L->mask_buf_row_stride = m_line_size / sizeof(__fp16);
    L->pipeline            = pipeline;
    L->total_bytes         = off;
}

#if defined(__hexagon__)
struct htp_context;

int q35_stage_attn_fa_prefill(
        struct htp_context * ctx,
        uint64_t             q_addr,
        uint64_t             k_addr,
        uint64_t             v_addr,
        uint64_t             kd_addr,
        uint64_t             vd_addr,
        uint64_t             mask_addr,
        uint64_t             dst_addr,
        uint32_t             n_q,
        uint32_t             n_kv_padded,
        uint32_t             kv_slot_nb,
        uint32_t             kv_head_nb,
        uint32_t             kvd_slot_nb,
        uint32_t             kvd_head_nb,
        bool                 kv_is_q8,
        float                scale);
#endif

// === gated-delta-net-ops.h ===

#define HTP_GDN_CHUNK_SIZE 64

#if defined(__hexagon__)
struct htp_context;

int q35_stage_gdn_conv_rec(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_in_addr,
        uint64_t             gate_addr,
        uint64_t             beta_addr,
        uint64_t             ssm_state_addr,
        uint64_t             gdn_out_addr);

int q35_stage_gdn_conv_rec_range(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_in_addr,
        uint64_t             gate_addr,
        uint64_t             beta_addr,
        uint64_t             ssm_state_addr,
        uint64_t             gdn_out_addr,
        uint32_t             h_start,
        uint32_t             h_count);
#endif

// === ssm-conv.h ===

struct htp_context;

int q35_gdn_pre_core_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             beta_raw_addr,
        uint64_t             alpha_raw_addr,
        uint64_t             dt_bias_addr,
        uint64_t             ssm_a_addr,
        uint64_t             beta_out_addr,
        uint64_t             gate_out_addr,
        uint64_t             qkv_addr,
        uint64_t             conv_w_addr,
        uint64_t             conv_state_addr,
        uint64_t             conv_worker_bytes,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_out_addr);

int q35_gdn_scalar_gates_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             beta_raw_addr,
        uint64_t             alpha_raw_addr,
        uint64_t             dt_bias_addr,
        uint64_t             ssm_a_addr,
        uint64_t             beta_out_addr,
        uint64_t             gate_out_addr);

int q35_gdn_conv_range_f16(
        struct htp_context * ctx,
        uint32_t             n_tokens,
        uint64_t             qkv_addr,
        uint64_t             conv_w_addr,
        uint64_t             conv_state_addr,
        uint64_t             conv_worker_bytes,
        uint64_t             q_norm_addr,
        uint64_t             k_norm_addr,
        uint64_t             v_out_addr,
        uint32_t             w_start,
        uint32_t             w_count);

// === qwen35-comm.h ===

struct dma_queue_s;

static inline uint64_t q35_comm_slot_addr(uint64_t comm_addr, uint32_t slot) {
    return comm_addr + Q35_COMM_DATA_OFF + (uint64_t) (slot & 1u) * Q35_COMM_SLOT_BYTES;
}

// Split [0, total) across n_npu ranks (n_npu in {1, 2, 4}).
// When total >= n_npu * align, all rank boundaries are aligned to align.
static inline void q35_mdev_partition(
        uint32_t   total,
        uint32_t   align,
        uint32_t   rank,
        uint32_t   n_npu,
        uint32_t * start,
        uint32_t * count) {
    if (n_npu <= 1u) {
        *start = 0u;
        *count = total;
        return;
    }
    const uint32_t shift = (uint32_t) __builtin_ctz(n_npu);
    const uint32_t mask  = n_npu - 1u;
    const uint32_t eff_a = (align > 1u && total >= (align << shift)) ? align : 1u;

    const uint32_t n_units = (eff_a > 1u) ? (total / eff_a) : total;
    const uint32_t base    = n_units >> shift;
    const uint32_t rem     = n_units & mask;

    const uint32_t u_start = (rank < rem) ? (rank * (base + 1u)) : (rank * base + rem);
    const uint32_t u_cnt   = base + ((rank < rem) ? 1u : 0u);
    const uint32_t s       = u_start * eff_a;
    *start                 = s;
    if (rank + 1u == n_npu) {
        *count = (s < total) ? (total - s) : 0u;
    } else {
        *count = u_cnt * eff_a;
    }
}

// Cross-NPU barrier via 128B cache-line fence slots in shared comm_arena
uint32_t q35_npu_barrier(
        uint64_t   comm_addr,
        uint32_t   n_npu,
        uint32_t   rank,
        uint32_t * seq);

// Publish error status on rank's fence slot so peer ranks do not hang at the next barrier
void q35_npu_abort(
        uint64_t   comm_addr,
        uint32_t   rank,
        uint32_t * seq,
        uint32_t   status);

// Publish rank's disjoint slice into ping-pong comm slot and barrier once; returns Q35_STATUS_*
uint32_t q35_comm_t1_allgather_slice(
        struct dma_queue_s * dma_q,
        uint64_t             comm_addr,
        uint32_t             n_npu,
        uint32_t             rank,
        uint32_t *           seq,
        const void *         vtcm_slice,
        size_t               slice_byte_off,
        size_t               slice_bytes,
        uint32_t *           out_slot);

// Read assembled full buffer from ping-pong comm slot into VTCM
void q35_comm_t1_read_full(
        struct dma_queue_s * dma_q,
        uint64_t             comm_addr,
        uint32_t             slot,
        void *               vtcm_dst,
        size_t               total_bytes);

// === qwen35-hmx.h ===

static inline bool htp_is_int_hmx_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0 || wtype == HTP_TYPE_Q4_1 ||
           wtype == HTP_TYPE_Q8_0 || wtype == HTP_TYPE_Q6_K;
}

static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1;
}

#if defined(__hexagon__)
struct htp_context;

typedef struct {
    __fp16 *        output;
    const __fp16 *  activation;
    const __fp16 *  weight;
    const __fp16 *  scales;
    const uint8_t * weight_bias;
    uint32_t        n_row_tiles;
    uint32_t        n_col_tiles;
    uint32_t        n_dot_tiles;
    uint32_t        n_groups;
} q35_hmx_job_t;

void q35_hmx_submit_matmul(
    struct htp_context * ctx,
    q35_hmx_job_t *      job,
    __fp16 *             output,
    const __fp16 *       activation,
    const __fp16 *       weight,
    const __fp16 *       scales,
    uint32_t             n_row_tiles,
    uint32_t             n_col_tiles,
    uint32_t             n_dot_tiles
);

void q35_hmx_init_unit_scales(__fp16 * vtcm_scales);

void q35_hmx_init_type_tables(void);

bool q35_hmx_weight_needs_dequant(int weight_type, bool is_tiled);

void q35_hmx_dequant_tiled_weight_chunk(
    struct htp_context *  ctx,
    __fp16 *              vtcm_dst,
    const void *          weight_src_vtcm,
    uint32_t              n_cols,
    uint32_t              k_block,
    int                   weight_type,
    struct fastdiv_values n_k_tiles_div
);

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
    uint32_t             n_groups
);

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
    int                           weight_type
);
#endif

// === qwen35-step.h ===

struct htp_context;
struct q35_decode_plan;
struct q35_attn_ops;

typedef void (*q35_tiled_dequant_fn_t)(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row);

typedef struct {
    q35_tiled_dequant_fn_t tok_embd_dequant;
    uint64_t               tok_embd_w_data;
    uint32_t               tok_embd_n_k_tiles;
    uint32_t               tok_embd_tile_size;
    uint32_t               tok_embd_tile_stride;
    void *                 kv_partial_worker; // q35_spmd_fn_t
    const q35_wt_desc *    ffn_handoff_norm[Q35_N_LAYER];
    float                  theta_powers[32] __attribute__((aligned(128)));
    bool                   kv_is_q8;
    bool                   use_w8a8;
} q35_step_ops;

typedef struct {
    struct htp_context *           ctx;
    const q35_weight_dir *         dir;
    const uint64_t *               weights_addrs;
    uint64_t                       state_addr;
    uint64_t                       state_size;
    uint64_t                       scratch_addr;
    uint64_t                       comm_addr;
    uint32_t                       n_npu;
    uint32_t                       rank;
    uint32_t *                     comm_seq;
    uint8_t *                      io_base;
    const q35_state_layout *       state_layout;
    const q35_io_layout *          io;
    uint32_t                       flags;
    const q35_step_ops *           step_ops;
    const struct q35_attn_ops *    attn_ops;
    const struct q35_decode_plan * dec_plan;
    const q35_step_req *           req;
    uint32_t                       prof_mode;
    q35_stage_prof *               stages;
    uint32_t                       n_stages;
} q35_step_env;

void q35_step_init_ops(
    q35_step_ops *           ops,
    const q35_weight_dir *   dir,
    const uint64_t *         weights_addrs,
    const q35_state_layout * sl,
    uint32_t                 flags);

#if defined(__hexagon__)
static inline HVX_Vector q35_pack_f32_to_f16_clamped(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v1));
    return hvx_vec_f32_to_f16(v0, v1);
}

uint32_t q35_read_vtcm_i32(const uint8_t * vtcm_arr, uint32_t idx);

void q35_quant_f16_to_planar_q8_256(
        const HVX_Vector * restrict src_f16,
        HVX_Vector * restrict       dst_qs,
        __fp16 * restrict           dst_d);

typedef struct {
    uint64_t t_us;
    uint64_t cyc;
    uint32_t pmu[Q35_PMU_NCNT];
} q35_stage_snap;

static inline void q35_stage_begin(const q35_step_env * env, q35_stage_snap * s) {
    if (env->prof_mode == Q35_PROF_NONE || !env->stages || env->n_stages >= Q35_MAX_STAGES_PER_STEP) {
        return;
    }
    s->t_us = HAP_perf_get_time_us();
    s->cyc  = q35_hex_cycles();
    if (env->prof_mode == Q35_PROF_PMU) {
        q35_hex_read_pmu(s->pmu);
    }
}

static inline void q35_stage_end(
        q35_step_env *        env,
        const q35_stage_snap * s,
        uint16_t               stage_id,
        int16_t                layer,
        uint32_t               aux0,
        uint32_t               aux1) {
    if (env->prof_mode == Q35_PROF_NONE || !env->stages || env->n_stages >= Q35_MAX_STAGES_PER_STEP) {
        return;
    }
    q35_stage_prof * p = &env->stages[env->n_stages++];
    memset(p, 0, sizeof(*p));
    p->stage_id     = stage_id;
    p->layer        = layer;
    p->usecs        = (uint32_t) (HAP_perf_get_time_us() - s->t_us);
    p->cycles_start = s->cyc;
    p->cycles_stop  = q35_hex_cycles();
    p->aux0         = aux0;
    p->aux1         = aux1;
    if (env->prof_mode == Q35_PROF_PMU) {
        uint32_t end_pmu[Q35_PMU_NCNT];
        q35_hex_read_pmu(end_pmu);
        for (uint32_t i = 0u; i < Q35_PMU_NCNT; ++i) {
            p->pmu[i] = end_pmu[i] - s->pmu[i];
        }
    }
}
#endif

uint32_t q35_execute_step(q35_step_env * env);
uint32_t q35_execute_mem_op(q35_step_env * env);

// === qwen35-ffn.h ===

uint32_t q35_stage_ffn_prefill_hmx(
    q35_step_env *           env,
    const q35_layer_weights * lw,
    uint32_t                  il,
    uint32_t                  m_ffn,
    uint64_t *                cur_h_addr_io,
    uint64_t *                alt_h_addr_io,
    uint64_t                  buf_a_addr,
    bool                      preq_u8_in_vtcm
);

// === qwen35-gdn.h ===

uint32_t q35_stage_gdn_proj_prefill_hmx(
    q35_step_env *           env,
    const q35_layer_weights * lw,
    uint32_t                  m_rows,
    uint32_t                  t_total,
    uint64_t                  cur_h_addr,
    uint64_t                  buf_a_addr,
    uint64_t                  buf_b_addr,
    uint64_t                  buf_s0_addr,
    uint64_t                  buf_s1_addr
);

uint32_t q35_stage_gdn_out_prefill_hmx(
    q35_step_env *           env,
    const q35_layer_weights * lw,
    uint32_t                  m_rows,
    uint64_t                  gdn_out_addr,
    uint64_t                  z_addr,
    uint64_t *                cur_h_addr_io,
    uint64_t *                alt_h_addr_io,
    const q35_wt_desc *       next_norm_desc,
    bool *                    preq_u8_in_vtcm_out
);

// === qwen35-attn.h ===

typedef struct q35_attn_ops {
    q35_spmd_fn_t proj_epi_f16_norm;
    q35_spmd_fn_t proj_epi_f16_raw;
    q35_spmd_fn_t proj_epi_k;
    q35_spmd_fn_t proj_epi_v;
    bool          kv_is_q8;
} q35_attn_ops;

const q35_attn_ops * q35_attn_get_ops(bool kv_is_q8);

uint32_t q35_stage_attn_proj_prefill_w8a8(
    q35_step_env *           env,
    const q35_layer_weights * lw,
    uint32_t                  m_rows,
    uint64_t                  cur_h_addr,
    uint64_t                  pos_addr,
    uint64_t                  k_cache_addr,
    uint64_t                  v_cache_addr,
    uint64_t                  kd_cache_addr,
    uint64_t                  vd_cache_addr,
    uint64_t                  kv_head_bytes,
    uint64_t                  kvd_head_bytes,
    uint32_t                  kv_slot_base,
    bool                      kv_is_q8,
    uint64_t                  buf_q_addr,
    uint64_t                  buf_g_addr,
    bool                      compute_qg
);

uint32_t q35_stage_attn_out_prefill_hmx(
    q35_step_env *           env,
    const q35_layer_weights * lw,
    uint32_t                  m_rows,
    uint64_t                  fa_out_addr,
    uint64_t                  g_addr,
    uint64_t *                cur_h_addr_io,
    uint64_t *                alt_h_addr_io,
    const q35_wt_desc *       next_norm_desc,
    bool *                    preq_u8_in_vtcm_out
);

// === qwen35-decode.h ===

typedef void (*q35_dec_quant_128_fn_t)(const __fp16 * restrict x_blk, uint8_t * restrict dst_base, uint32_t blk_idx);

typedef struct {
    uint64_t               w_addr;
    void *                 vec_dot; // q35_vec_dot_32x1_fn_t
    q35_dec_quant_128_fn_t quant_128;
    uint32_t               k;
    uint32_t               n;
    uint32_t               n_k_tiles;
    uint32_t               tile_size;
    uint32_t               aligned_tile_size;
    uint32_t               tile_row_stride;
    uint32_t               tile_row_aligned;
    uint32_t               n_prefetch;
    uint8_t                act_fmt;
    uint8_t                pad[3];
} q35_dec_mat_t;

typedef struct {
    bool          is_gdn;
    q35_dec_mat_t m0;     // gdn: qkv,   attn: q
    q35_dec_mat_t m1;     // gdn: z,     attn: g
    q35_dec_mat_t m2;     // gdn: beta,  attn: k
    q35_dec_mat_t m3;     // gdn: alpha, attn: v
    q35_dec_mat_t m_out;  // gdn: ssm_out, attn: wo
    q35_dec_mat_t m_gate;
    q35_dec_mat_t m_up;
    q35_dec_mat_t m_down;
} q35_dec_layer_plan;

typedef struct q35_decode_plan {
    bool                   can_run;
    bool                   kv_is_q8;
    q35_spmd_fn_t          decode_t1_worker;
    q35_spmd_fn_t          crop_tail_worker;
    q35_tiled_dequant_fn_t tok_dequant;
    uint32_t               tok_n_k_tiles;
    uint32_t               tok_tile_k;
    uint32_t               tok_tile_size;
    uint32_t               tok_tile_stride;
    size_t                 worker_scratch_bytes;
    q35_dec_mat_t          m_lm;
    q35_dec_layer_plan     layers[Q35_N_LAYER];
} q35_decode_plan;

void q35_decode_plan_init(
    q35_decode_plan *        plan,
    struct htp_context *     ctx,
    const q35_weight_dir *   dir,
    const uint64_t *         weights_addrs,
    const q35_state_layout * sl);

bool     q35_decode_t1_can_run(const q35_step_env * env);
uint32_t q35_decode_t1_all_layers(q35_step_env * env);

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
    uint64_t *                alt_h_addr_io
);

uint32_t q35_stage_output_norm_lm_head(
    q35_step_env * env,
    uint64_t        cur_h_addr,
    uint64_t        logits_addr,
    uint32_t        n_outputs
);

#ifdef __cplusplus
}
#endif

#endif /* QWEN35_NPU_H */

#include <assert.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <math.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "htp-trace.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-flash-attn.h"
#include "htp-vtcm.h"
#include "work-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-quant.h"

#include "flash-attn-ops.h"
#include "hvx-fa-kernels.h"
#include "hmx-fa-fp16-kernels.h"
#include "hmx-fa-w8a8-kernels.h"
#include "hvx-fa-bias.h"

// Must be multiple of 32
#define FLASH_ATTN_BLOCK_SIZE (32 * 2)

// Large scratch lives in ctx->ddr_spad to keep stack usage low.
// Ops can run on the dspqueue callback thread, which has a small stack.
struct hvx_fa_ddr_spad {
    __fp16   slopes[512];
    uint16_t active_blocks[FA_MAX_KV_BLOCKS];
    uint16_t thread_active_blocks[HTP_MAX_NHVX][FA_MAX_KV_BLOCKS] __attribute__((aligned(128)));
    float    split_m[HTP_MAX_NHVX][FA_HVX_G_MAX] __attribute__((aligned(128)));
    float    split_s[HTP_MAX_NHVX][FA_HVX_G_MAX] __attribute__((aligned(128)));
};

struct hmx_fa_ddr_spad {
    uint16_t active_blocks[FA_MAX_KV_BLOCKS];
    uint32_t tile_mask[FA_MAX_KV_BLOCKS_CMASK][FA_MAX_ROW_TILES];
    __fp16   slopes[] __attribute__((aligned(128))); // [g_br]
};

static inline void * fa_get_ddr_spad(const struct htp_ops_context * octx, size_t size) {
    if (!octx->ctx->ddr_spad_base || octx->ctx->ddr_spad_size < size) {
        return NULL;
    }
    return octx->ctx->ddr_spad_base;
}

typedef void       (*fa_hvx_q_prep_fn_t)(uint8_t * q_ptr, uint32_t DK, float scale);
typedef void       (*fa_hvx_kv_prep_fn_t)(uint8_t * base, size_t row_stride, uint32_t n_rows, uint32_t dim);
typedef HVX_Vector (*fa_hvx_qk_dot_fn_t)(const uint8_t * restrict q_ptr, const uint8_t * restrict k_base,
                                         size_t k_stride, uint32_t DK, uint32_t n_rows, float scale);
typedef void       (*fa_hvx_qk_dot_2h_fn_t)(const uint8_t * restrict q0_ptr, const uint8_t * restrict q1_ptr,
                                            const uint8_t * restrict k_base, size_t k_stride, uint32_t DK,
                                            uint32_t n_rows, float scale,
                                            HVX_Vector * restrict scores0_out, HVX_Vector * restrict scores1_out);

struct htp_fa_context {
    const struct htp_ops_context * octx;

    struct fastdiv_values src0_div21;
    struct fastdiv_values src0_div1;

    struct fastdiv_values broadcast_rk2;
    struct fastdiv_values broadcast_rk3;
    struct fastdiv_values broadcast_rv2;
    struct fastdiv_values broadcast_rv3;

    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;

    float scale;
    float max_bias;
    bool  has_softcap;
    __fp16 logit_softcap;

    uint32_t n_head_log2;
    float m0;
    float m1;

    uint32_t n_blocks;
    uint32_t n_active_blocks;
    bool     shared_active_blocks;

    size_t size_q_row_padded;
    size_t size_k_row_padded;
    size_t size_v_row_padded;

    size_t size_k_block;
    size_t size_v_block;
    size_t size_m_block;

    uint32_t qrows;
    uint32_t qrows_per_hvx;
    uint32_t qrow_start;

    uint32_t kv_head_start;
    uint32_t n_kv_local;
    uint32_t G;
    uint32_t splits_per_kv;

    fa_hvx_q_prep_fn_t    q_prep_fn;
    fa_hvx_kv_prep_fn_t   k_prep_fn;
    fa_hvx_kv_prep_fn_t   v_prep_fn;
    fa_hvx_qk_dot_fn_t    qk_dot_fn;
    fa_hvx_qk_dot_2h_fn_t qk_dot_2h_fn;

    size_t size_q_block;
    size_t size_vkq_acc;

    uint8_t *  spad_q;
    uint8_t *  spad_k;
    uint8_t *  spad_v;
    uint8_t *  spad_m;
    uint8_t *  spad_a;
    float *    spad_sinks;

    struct hvx_fa_ddr_spad * ddr;
    dma_cache_dm *           m_cache; // [n_hvx]

    // Indexed bias
    enum htp_fa_bias_mode bias_mode;
    uint32_t   n_bins;
    size_t     size_bias_row;  // table row stride in VTCM
    uint8_t *  spad_bias_tab;  // [n_hvx][FA_HVX_G_MAX] rows
    uint8_t *  spad_bias_idx;  // [n_hvx][2][64 x I32]
    uint8_t *  spad_bias_scr;  // [n_hvx][2] vectors
    size_t     size_bias_tab;
    size_t     size_bias_idx;
    size_t     size_bias_scr;

    const struct htp_tensor * k;
    const struct htp_tensor * v;
};

struct hmx_fa_context {
    const struct htp_ops_context * octx;
    const struct htp_tensor *      sinks;  // attention sinks (src[4]), NULL if absent
    const struct htp_tensor *      k;
    const struct htp_tensor *      v;
    bool         pipeline;  // true when n_kv_blocks >= FA_MIN_KV_BLOCKS && n_hvx >= 2
    bool         is_w8a8;
    uint32_t     n_hvx;

    // Op parameters
    __fp16       scale;
    float        scale_f32;
    float        max_bias;
    bool         has_softcap;
    __fp16       logit_softcap;
    uint32_t     n_head_log2;
    float        m0, m1;

    // Dimensions
    uint32_t     DK, DV;
    uint32_t     DK_pad, DV_pad;  // head_dim rounded up to 64 for HMX tiling
    uint32_t     n_kv;        // kv_len
    uint32_t     n_kv_heads;  // number of KV heads
    uint32_t     n_heads;     // number of Q heads
    uint32_t     G;           // GQA factor = n_heads / n_kv_heads
    struct fastdiv_values div_G;
    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;
    uint32_t     n_kv_blocks;
    uint32_t     neq1;        // Q token count

    // Types
    bool         is_q_fp32;
    bool         is_dst_fp32;

    // Dynamic block sizes
    uint32_t     Br;    // Q tokens per block (before GQA expansion)
    uint32_t     Bc;
    uint32_t     g_br;  // hex_align_up(G * Br, 32) - actual tile row dim

    // VTCM buffers (allocated by vtcm_seq_alloc)
    __fp16 *     vtcm_q_dma;           // Q DMA fetch buffer
    __fp16 *     vtcm_q_tiles;         // Q tile format [g_br, D]
    __fp16 *     vtcm_o_tiles[2];      // O ping-pong [g_br, D]
    __fp16 *     vtcm_k_fp16[2];       // K DMA double-buffer [Bc, D]
    __fp16 *     vtcm_v_fp16[2];       // V DMA double-buffer [Bc, D]
    __fp16 *     vtcm_k_tiles[2];      // K tiles (transposed, double-buffered)
    __fp16 *     vtcm_v_tiles[2];      // V tiles (column-major, double-buffered)
    __fp16 *     vtcm_s_tiles[2];      // S = QK^T [g_br, Bc] (double-buffered)
    __fp16 *     vtcm_p_tiles[2];      // P = softmax(S) [g_br, Bc]
    __fp16 *     vtcm_d_tiles[2];      // Diagonal rescale, g_br/32 packed diagonal tiles (double-buffered)
    HVX_Vector * vtcm_m_vec;           // Row max [g_br]
    HVX_Vector * vtcm_l_vec;           // Row sum [g_br]
    HVX_Vector * vtcm_s_rowmax;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_p_rowsum;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_row_bufs;        // Per-HVX softmax row scratch [n_hvx][4][row_buf_stride]
    uint8_t *    vtcm_hmx_scales_id;   // HMX output scales (identity)
    uint8_t *    vtcm_hmx_scales_qk;   // HMX output scales (qk_scale)
    __fp16 *     vtcm_mask_buf;        // VTCM mask buffer [Br * m_line], DMA'd per KV block
    __fp16 *     vtcm_slopes;          // ALiBi slopes [g_br]
    float *      vtcm_sinks;           // Attention sinks
    float *      vtcm_q_scales;        // W8A8 Q per-row scales [g_br]
    float *      vtcm_k_scales[2];     // W8A8 K per-col scales [Bc]
    uint8_t *    vtcm_k_bias[2];       // W8A8 K HMX bias banks [n_col_tiles * 2 * 256]
    float *      vtcm_o_f32;           // W8A8 FP32 O accumulator [g_br, DV]
    uint8_t *    vtcm_do_tiles;        // W8A8 PV output tiles [n_row_tiles_64, DV/32, 2]
    float *      vtcm_v_scales[2];     // W8A8 V per-col scales [DV]
    uint8_t *    vtcm_v_bias[2];       // W8A8 V HMX bias banks [DV/32 * 2 * 256]
    float *      vtcm_p_scales[2];     // W8A8 P per-row scales [g_br]
    float *      vtcm_exp_mdiff[2];    // W8A8 exp2(m_prev - m_curr) [g_br]
    size_t       k_raw_row_padded;     // W8A8 raw Q8_0 K row stride in VTCM
    size_t       v_raw_row_padded;     // W8A8 raw Q8_0 V row stride in VTCM
    size_t       o_f32_bytes;
    __fp16 *     ddr_slopes;           // ALiBi slopes staging buffer in DDR [g_br]
    size_t       row_buf_stride;       // HVX vectors per row buffer (Bc/64)
    size_t       mask_buf_row_stride;  // elements (__fp16) per row in mask buffer
    size_t       q_tile_bytes;
    size_t       k_tile_bytes;
    size_t       o_tile_bytes;
    size_t       col_vec_bytes;
    size_t       d_tile_bytes;
    size_t       group_b_bytes;
    bool         mask_broadcast;       // true when mask->ne[2] == 1 (head-independent, single 2D DMA)
    dma_cache_fa * m_cache;

    // Indexed bias
    enum htp_fa_bias_mode bias_mode;
    uint8_t *    vtcm_bias_tab;        // table slab [n_rows_q][bias_tok_bytes], G rows of bias_row_bytes per token
    uint8_t *    vtcm_bias_idx[2];     // I32 index rows of a kv block [n_rows_q][bias_idx_row_bytes]
    HVX_Vector * vtcm_bias_rows;       // per-HVX-thread gathered rows [n_hvx][2 (F16) or 4 (W8A8)][bias_row_vecs]
    size_t       bias_row_bytes;
    size_t       bias_tok_bytes;
    size_t       bias_idx_row_bytes;
    size_t       bias_row_vecs;
    uint32_t     bias_t0;              // first flattened token (stream * neq1) of the current stream
};

static __attribute__((noinline)) void fa_scan_mask_strip_hvx(
        const uint8_t * m_buf,
        size_t          row_stride,
        uint32_t        r_base,
        uint32_t        strip_rows,
        uint32_t        G,
        uint32_t        n_row_tiles,
        uint32_t        nek1,
        uint32_t        Bc,
        uint32_t        b_start,
        uint32_t        b_end,
        uint8_t *       block_any,
        uint32_t        (*tile_mask)[FA_MAX_ROW_TILES],
        uint8_t *       has_nonbin) {
    const HVX_Vector v_ninf = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector v_abs  = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_Vh_vsplat_R(1);
    HVX_Vector       v_nb   = Q6_V_vzero();

    if (tile_mask) {
        // Group consecutive query rows that map to the same [rt_lo, rt_hi] row-tile range.
        for (uint32_t r_off = 0u; r_off < strip_rows; ) {
            const uint32_t q_row = r_base + r_off;
            const uint32_t rt_lo = (q_row * G) >> 5;
            const uint32_t rt_hi = MIN(n_row_tiles - 1u, ((q_row + 1u) * G - 1u) >> 5);
            uint32_t       r_end = r_off + 1u;
            while (r_end < strip_rows) {
                const uint32_t qn = r_base + r_end;
                if (((qn * G) >> 5) != rt_lo || MIN(n_row_tiles - 1u, ((qn + 1u) * G - 1u) >> 5) != rt_hi) {
                    break;
                }
                ++r_end;
            }
            const uint32_t  n_rq  = r_end - r_off;
            const uint8_t * r_ptr = m_buf + (size_t) r_off * row_stride;

            for (uint32_t b = b_start; b < b_end; ++b) {
                const uint32_t col0  = b * Bc;
                const uint32_t cols  = MIN(Bc, nek1 - col0);
                uint32_t       cmask = 0u;

                #pragma clang loop unroll(disable)
                for (uint32_t c = 0u; c < cols; c += 64u) {
                    const uint32_t  col_off = col0 + c;
                    HVX_Vector      v_diff  = Q6_V_vzero();
                    HVX_Vector      v_nb_c  = Q6_V_vzero();
                    const uint8_t * rp      = r_ptr;
                    #pragma clang loop pipeline(disable) unroll(disable)
                    for (uint32_t rq = 0u; rq < n_rq; ++rq) {
                        const HVX_Vector v_m = *(const HVX_Vector *) ((const __fp16 *) rp + col_off);
                        v_diff = Q6_V_vor_VV(v_diff, Q6_V_vxor_VV(v_m, v_ninf));
                        const HVX_VectorPred q_nz = Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(v_m, v_abs), v_zero));
                        const HVX_VectorPred q_ni = Q6_Q_not_Q(Q6_Q_vcmp_eq_VhVh(v_m, v_ninf));
                        v_nb_c = Q6_V_vor_VV(v_nb_c, Q6_V_vand_QV(Q6_Q_and_QQ(q_nz, q_ni), v_one));
                        rp += row_stride;
                    }

                    const uint32_t rem = cols - c;
                    if (rem < 64u) {
                        const HVX_VectorPred q_rem = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                        v_diff = Q6_V_vand_QV(q_rem, v_diff);
                        v_nb_c = Q6_V_vand_QV(q_rem, v_nb_c);
                    }
                    v_nb = Q6_V_vor_VV(v_nb, v_nb_c);

                    // Fold each 64-byte half (32 fp16 cols = 1 c_tile) independently into bytes [0..3] and [64..67].
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 32));
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 16));
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 8));
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 4));

                    const uint32_t ct = c >> 5;
                    if (Q6_R_vextract_VR(v_diff, 0) != 0) {
                        cmask |= (1u << ct);
                    }
                    if (c + 32u < cols && Q6_R_vextract_VR(v_diff, 64) != 0) {
                        cmask |= (1u << (ct + 1u));
                    }
                }

                for (uint32_t rt = rt_lo; rt <= rt_hi; ++rt) {
                    tile_mask[b][rt] |= cmask;
                }
            }
            r_off = r_end;
        }
        if (has_nonbin) {
            v_nb = Q6_V_vor_VV(v_nb, Q6_V_vror_VR(v_nb, 64));
            v_nb = Q6_V_vor_VV(v_nb, Q6_V_vror_VR(v_nb, 32));
            v_nb = Q6_V_vor_VV(v_nb, Q6_V_vror_VR(v_nb, 16));
            v_nb = Q6_V_vor_VV(v_nb, Q6_V_vror_VR(v_nb, 8));
            v_nb = Q6_V_vor_VV(v_nb, Q6_V_vror_VR(v_nb, 4));
            if (Q6_R_vextract_VR(v_nb, 0) != 0) {
                *has_nonbin = 1u;
            }
        }
        return;
    }

    for (uint32_t b = b_start; b < b_end; ++b) {
        if (block_any[b] != 0u) {
            continue;
        }
        const uint32_t col0 = b * Bc;
        const uint32_t cols = MIN(Bc, nek1 - col0);

        for (uint32_t r_off = 0u; r_off < strip_rows; ++r_off) {
            const __fp16 * row_ptr = (const __fp16 *) (m_buf + (size_t) r_off * row_stride) + col0;
            HVX_Vector     v_any   = Q6_V_vzero();
            uint32_t       c       = 0u;
            for (; c + 64u <= cols; c += 64u) {
                const HVX_Vector v_m = *(const HVX_Vector *) (row_ptr + c);
                v_any = Q6_V_vor_VV(v_any, Q6_V_vxor_VV(v_m, v_ninf));
            }
            if (c < cols) {
                const uint32_t       rem    = cols - c;
                const HVX_VectorPred q_rem  = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                const HVX_Vector     v_m    = *(const HVX_Vector *) (row_ptr + c);
                const HVX_Vector     v_diff = Q6_V_vand_QV(q_rem, Q6_V_vxor_VV(v_m, v_ninf));
                v_any = Q6_V_vor_VV(v_any, v_diff);
            }
            v_any = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 64));
            v_any = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 32));
            v_any = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 16));
            v_any = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 8));
            v_any = Q6_V_vor_VV(v_any, Q6_V_vror_VR(v_any, 4));
            if (Q6_R_vextract_VR(v_any, 0) != 0) {
                block_any[b] = 1u;
                break;
            }
        }
    }
}

typedef struct {
    const uint8_t *       m_buf;
    size_t                row_stride;
    uint32_t              r_base;
    uint32_t              strip_rows;
    uint32_t              rows_per_rtile;
    uint32_t              G;
    uint32_t              n_row_tiles;
    uint32_t              nek1;
    uint32_t              Bc;
    uint32_t              n_kv_blocks;
    uint8_t *             block_any;
    uint32_t              (*tile_mask)[FA_MAX_ROW_TILES];
    uint8_t *             has_nonbin;
    bool                  split_rows;
    struct fastdiv_values div_n;
} fa_scan_mask_args_t;

static void fa_scan_mask_strip_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    fa_scan_mask_args_t * args = (fa_scan_mask_args_t *) data;
    uint8_t *             nb_p = args->has_nonbin ? &args->has_nonbin[i] : NULL;

    if (args->split_rows) {
        const uint32_t rpr    = args->rows_per_rtile;
        const uint32_t rshift = (uint32_t) __builtin_ctz(rpr);
        const uint32_t n_grp  = (args->strip_rows + rpr - 1u) >> rshift;
        const uint32_t per_t  = fastdiv(n_grp + n - 1u, &args->div_n);
        const uint32_t g0     = i * per_t;
        if (g0 >= n_grp) {
            return;
        }
        const uint32_t r0 = g0 << rshift;
        const uint32_t r1 = MIN(args->strip_rows, (g0 + per_t) << rshift);
        fa_scan_mask_strip_hvx(args->m_buf + (size_t) r0 * args->row_stride, args->row_stride,
                               args->r_base + r0, r1 - r0, args->G, args->n_row_tiles,
                               args->nek1, args->Bc, 0u, args->n_kv_blocks,
                               args->block_any, args->tile_mask, nb_p);
    } else {
        const uint32_t per_t = fastdiv(args->n_kv_blocks + n - 1u, &args->div_n);
        const uint32_t b0    = i * per_t;
        if (b0 >= args->n_kv_blocks) {
            return;
        }
        const uint32_t b1 = MIN(args->n_kv_blocks, b0 + per_t);
        fa_scan_mask_strip_hvx(args->m_buf, args->row_stride,
                               args->r_base, args->strip_rows, args->G, args->n_row_tiles,
                               args->nek1, args->Bc, b0, b1,
                               args->block_any, args->tile_mask, nb_p);
    }
}

// Scan mask rows [q_start, q_start + n_rows_q) in VTCM-sized strips and build compact list of active KV blocks
// plus optional per-row-tile column masks and binary-mask detection.
static __attribute__((noinline)) uint32_t fa_scan_active_blocks(
        dma_queue *               dma_q,
        work_queue_t              wp,
        uint32_t                  n_hvx,
        const struct htp_tensor * mask,
        uint32_t                  q_start,
        uint32_t                  n_rows_q,
        uint32_t                  G,
        uint32_t                  n_row_tiles,
        uint32_t                  im2,
        uint32_t                  im3,
        uint32_t                  nek1,
        uint32_t                  Bc,
        uint32_t                  n_kv_blocks,
        void *                    vtcm_scratch,
        size_t                    scratch_bytes,
        uint16_t *                active_blocks,
        uint32_t                  (*tile_mask)[FA_MAX_ROW_TILES],
        bool *                    mask_is_binary_out) {
    const size_t   row_bytes      = (size_t) nek1 * sizeof(__fp16);
    const size_t   row_stride     = hex_round_up(row_bytes, 128);
    const bool     g_pow2_tile    = (tile_mask != NULL && G <= 32u && (G & (G - 1u)) == 0u);
    const uint32_t rows_per_rtile = g_pow2_tile ? (HMX_FP16_TILE_N_ROWS >> __builtin_ctz(G)) : 1u;

    if (mask_is_binary_out) {
        *mask_is_binary_out = false;
    }

    if ((size_t) rows_per_rtile * row_stride > scratch_bytes) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
            active_blocks[b] = (uint16_t) b;
            if (tile_mask) {
                memset(tile_mask[b], 0xFF, n_row_tiles * sizeof(uint32_t));
            }
        }
        return n_kv_blocks;
    }

    uint32_t max_strip_rows = hex_align_up(n_rows_q, rows_per_rtile);
    while (max_strip_rows > rows_per_rtile && (size_t) max_strip_rows * row_stride > scratch_bytes) {
        max_strip_rows = (max_strip_rows >> 1) & ~(rows_per_rtile - 1u);
        if (max_strip_rows < rows_per_rtile) {
            max_strip_rows = rows_per_rtile;
        }
    }

    uint8_t block_any[FA_MAX_KV_BLOCKS];
    if (tile_mask) {
        for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
            memset(tile_mask[b], 0, n_row_tiles * sizeof(uint32_t));
        }
    } else {
        memset(block_any, 0, n_kv_blocks);
    }

    uint8_t has_nonbin = 0u;
    for (uint32_t r_base = 0u; r_base < n_rows_q; r_base += max_strip_rows) {
        const uint32_t   strip_rows = MIN(max_strip_rows, n_rows_q - r_base);
        const dma_addr_t m_src      = mask->data + (uint64_t) (q_start + r_base) * mask->nb[1] + im2 * mask->nb[2] + im3 * mask->nb[3];
        dma_queue_push(dma_q, dma_make_data(vtcm_scratch, m_src), row_stride, mask->nb[1], row_bytes, strip_rows);
        const uint8_t * m_buf = (const uint8_t *) dma_queue_pop(dma_q).dst;

        const uint32_t n_rgrp     = g_pow2_tile ? ((strip_rows + rows_per_rtile - 1u) >> __builtin_ctz(rows_per_rtile)) : 1u;
        const bool     split_rows = g_pow2_tile && (n_rgrp >= n_kv_blocks);
        const uint32_t n_work     = split_rows ? n_rgrp : n_kv_blocks;
        const uint32_t n_use      = (wp && n_hvx > 1u && (size_t) strip_rows * nek1 >= 8192u) ? MIN(n_hvx, n_work) : 1u;

        if (n_use > 1u) {
            uint8_t nb_arr[HTP_MAX_NHVX];
            memset(nb_arr, 0, n_use);
            fa_scan_mask_args_t sargs = {
                .m_buf          = m_buf,
                .row_stride     = row_stride,
                .r_base         = r_base,
                .strip_rows     = strip_rows,
                .rows_per_rtile = rows_per_rtile,
                .G              = G,
                .n_row_tiles    = n_row_tiles,
                .nek1           = nek1,
                .Bc             = Bc,
                .n_kv_blocks    = n_kv_blocks,
                .block_any      = block_any,
                .tile_mask      = tile_mask,
                .has_nonbin     = mask_is_binary_out ? nb_arr : NULL,
                .split_rows     = split_rows,
                .div_n          = init_fastdiv_values(n_use),
            };
            work_queue_run(wp, fa_scan_mask_strip_worker, &sargs, n_use);
            if (mask_is_binary_out) {
                for (uint32_t t = 0u; t < n_use; ++t) {
                    has_nonbin |= nb_arr[t];
                }
            }
        } else {
            fa_scan_mask_strip_hvx(m_buf, row_stride, r_base, strip_rows, G, n_row_tiles, nek1, Bc, 0u, n_kv_blocks,
                                   block_any, tile_mask, mask_is_binary_out ? &has_nonbin : NULL);
        }
    }

    if (mask_is_binary_out) {
        *mask_is_binary_out = (has_nonbin == 0u);
    }

    uint32_t n_active = 0u;
    if (tile_mask) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
            uint32_t any = 0u;
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                any |= tile_mask[b][rt];
            }
            if (any != 0u) {
                active_blocks[n_active++] = (uint16_t) b;
            }
        }
    } else {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
            if (block_any[b] != 0u) {
                active_blocks[n_active++] = (uint16_t) b;
            }
        }
    }

    if (n_active == 0u) {
        active_blocks[0] = 0u;
        n_active = 1u;
    }
    return n_active;
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
}

static inline HVX_Vector fa_exp2_neg_f16(HVX_Vector x_v) {
    const HVX_Vector z   = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x_v, Q6_Vh_vsplat_R(0x7FFF)), Q6_Vh_vsplat_R(0x4E40));
    const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z, Q6_Vh_vsplat_R(0x2800)));
    const HVX_Vector rho = Q6_V_vand_VV(t, Q6_Vh_vsplat_R(0x03FF));
    const HVX_Vector r15 = Q6_Vh_vasl_VhR(rho, 5);
    HVX_Vector       r   = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15, HVX_EXP2_FIXED_G2_PAIR), Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G1));
    r                    = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, r15), Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G0));
    const HVX_Vector b   = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x6400), t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, rho));
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b, Q6_Vh_vsplat_R(0x1400)));
}
#else
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return hvx_vec_mul_f16_f16(a, b);
}

static inline HVX_Vector fa_exp2_neg_f16(HVX_Vector x_v) {
    return hvx_vec_exp2_neg_f16(x_v);
}
#endif

static __attribute__((noinline)) void fa_hvx_zero_acc(float * dst, uint32_t n) {
    hvx_splat_f32_a((uint8_t *) dst, 0, n);
}

static __attribute__((noinline)) void fa_hvx_q_f32_to_f16(uint8_t * dst, uint32_t DK, float scale) {
    (void) scale;
    hvx_copy_f16_f32_aa(dst, dst, DK);
}

static inline HVX_Vector fa_hvx_quant_block32_f32(
        HVX_Vector   vx,
        HVX_Vector   v_127,
        HVX_Vector   v_scale_inv127,
        HVX_Vector   v_half,
        HVX_Vector   v_sign_mask,
        HVX_Vector   v_eps,
        HVX_Vector * vd_scaled_out) {
    const HVX_Vector     vmax  = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx));
    const HVX_VectorPred is_nz = Q6_Q_vcmp_gt_VsfVsf(vmax, v_eps);
    const HVX_Vector     vinv  = Q6_V_vmux_QVV(is_nz, HVX_OP_MUL_F32(hvx_vec_inverse_f32(vmax), v_127), Q6_V_vzero());
    const HVX_Vector     v_q   = HVX_OP_MUL_F32(vx, vinv);
    const HVX_Vector     v_rnd = HVX_OP_ADD_F32(v_q, Q6_V_vor_VV(v_half, Q6_V_vand_VV(v_q, v_sign_mask)));
    *vd_scaled_out             = Q6_V_vmux_QVV(is_nz, HVX_OP_MUL_F32(vmax, v_scale_inv127), Q6_V_vzero());
    return Q6_Vw_equals_Vsf(v_rnd);
}

static inline HVX_Vector fa_hvx_quant_2blocks_f32(
        HVX_Vector   vx0,
        HVX_Vector   vx1,
        HVX_Vector   v_127,
        HVX_Vector   v_scale_inv127,
        HVX_Vector   v_half,
        HVX_Vector   v_sign_mask,
        HVX_Vector   v_eps,
        HVX_Vector * vd0,
        HVX_Vector * vd1) {
    const HVX_Vector q0 = fa_hvx_quant_block32_f32(vx0, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, vd0);
    const HVX_Vector q1 = fa_hvx_quant_block32_f32(vx1, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, vd1);
    return Q6_Vh_vpack_VwVw_sat(q1, q0);
}

static inline void fa_hvx_insert_4scales(
        HVX_Vector   vd0,
        HVX_Vector   vd1,
        HVX_Vector   vd2,
        HVX_Vector   vd3,
        uint32_t     g,
        HVX_Vector * v_d0,
        HVX_Vector * v_d1) {
    const HVX_Vector     vd02 = Q6_V_lo_W(Q6_W_vshuff_VVR(vd2, vd0, -4));
    const HVX_Vector     vd13 = Q6_V_lo_W(Q6_W_vshuff_VVR(vd3, vd1, -4));
    const HVX_Vector     vd03 = Q6_V_lo_W(Q6_W_vshuff_VVR(vd13, vd02, -4));
    const HVX_VectorPred q_lo = Q6_Q_vsetq_R((g & 7u) << 4);
    if (g < 8u) {
        *v_d0 = Q6_V_vmux_QVV(q_lo, *v_d0, vd03);
    } else {
        *v_d1 = Q6_V_vmux_QVV(q_lo, *v_d1, vd03);
    }
}

static inline void fa_hvx_quant_rem_f32(
        HVX_Vector * v_qs_dst,
        HVX_Vector   vx0,
        HVX_Vector   vx1,
        HVX_Vector   vx2,
        uint32_t     n_full,
        uint32_t     rem,
        HVX_Vector   v_127,
        HVX_Vector   v_scale_inv127,
        HVX_Vector   v_half,
        HVX_Vector   v_sign_mask,
        HVX_Vector   v_eps,
        HVX_Vector * v_d0,
        HVX_Vector * v_d1) {
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector vd0 = vzero, vd1 = vzero, vd2 = vzero;
    const HVX_Vector q0 = fa_hvx_quant_block32_f32(vx0, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd0);
    const HVX_Vector q1 = (rem >= 2u) ? fa_hvx_quant_block32_f32(vx1, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd1) : vzero;
    const HVX_Vector q2 = (rem >= 3u) ? fa_hvx_quant_block32_f32(vx2, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd2) : vzero;

    const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(q1, q0);
    const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(vzero, q2);
    const HVX_Vector b03 = Q6_Vb_vpack_VhVh_sat(h23, h01);
    hvx_vec_store_a(v_qs_dst, rem * QK8_0, b03);
    fa_hvx_insert_4scales(vd0, vd1, vd2, vzero, n_full, v_d0, v_d1);
}

static inline void fa_hvx_store_q_scales(uint8_t * q_ptr, uint32_t DK, uint32_t nb, HVX_Vector v_d0, HVX_Vector v_d1) {
    uint8_t *      q_d_dst = q_ptr + hex_round_up(DK, 64);
    const uint32_t d_bytes = nb * sizeof(float);
    if (d_bytes <= VLEN) {
        hvx_vec_store_u(q_d_dst, d_bytes, v_d0);
    } else {
        *(HVX_UVector *) q_d_dst = v_d0;
        hvx_vec_store_u(q_d_dst + VLEN, d_bytes - VLEN, v_d1);
    }
}

// Quantize one F32 Q row in-place to planar Q8_0: int8_t qs[DK] at +0, float d[DK/32] (pre-scaled) at +round_up(DK, 64).
static __attribute__((noinline)) void fa_hvx_quant_q_f32_to_q8(uint8_t * q_ptr, uint32_t DK, float scale) {
    const uint32_t nb     = DK / QK8_0;
    const uint32_t n_full = nb >> 2;
    const uint32_t rem    = nb & 3u;

    const HVX_Vector v_127          = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_scale_inv127 = hvx_vec_splat_f32(scale * (1.0f / 127.0f));
    const HVX_Vector v_half         = hvx_vec_splat_f32(0.5f);
    const HVX_Vector v_sign_mask    = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector v_eps          = hvx_vec_splat_f32(1e-30f);

    assert(DK <= 2048u);
    HVX_Vector   v_d0 = Q6_V_vzero();
    HVX_Vector   v_d1 = Q6_V_vzero();
    HVX_Vector * v_qs = (HVX_Vector *) q_ptr;

    for (uint32_t g = 0; g < n_full; ++g) {
        const HVX_Vector * vsrc = (const HVX_Vector *) (q_ptr + (size_t) g * 4u * VLEN);
        HVX_Vector vd0, vd1, vd2, vd3;
        const HVX_Vector h01 = fa_hvx_quant_2blocks_f32(vsrc[0], vsrc[1], v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd0, &vd1);
        const HVX_Vector h23 = fa_hvx_quant_2blocks_f32(vsrc[2], vsrc[3], v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd2, &vd3);
        v_qs[g]              = Q6_Vb_vpack_VhVh_sat(h23, h01);
        fa_hvx_insert_4scales(vd0, vd1, vd2, vd3, g, &v_d0, &v_d1);
    }

    if (rem) {
        const HVX_Vector * vsrc  = (const HVX_Vector *) (q_ptr + (size_t) n_full * 4u * VLEN);
        const HVX_Vector   vzero = Q6_V_vzero();
        const HVX_Vector   vx0   = vsrc[0];
        const HVX_Vector   vx1   = (rem >= 2u) ? vsrc[1] : vzero;
        const HVX_Vector   vx2   = (rem >= 3u) ? vsrc[2] : vzero;
        fa_hvx_quant_rem_f32(&v_qs[n_full], vx0, vx1, vx2, n_full, rem, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &v_d0, &v_d1);
    }

    fa_hvx_store_q_scales(q_ptr, DK, nb, v_d0, v_d1);
}

// Quantize one F16 Q row in-place to planar Q8_0: int8_t qs[DK] at +0, float d[DK/32] (pre-scaled) at +round_up(DK, 64).
static __attribute__((noinline)) void fa_hvx_quant_q_f16_to_q8(uint8_t * q_ptr, uint32_t DK, float scale) {
    const uint32_t nb     = DK / QK8_0;
    const uint32_t n_full = nb >> 2;
    const uint32_t rem    = nb & 3u;

    const HVX_Vector v_127          = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_scale_inv127 = hvx_vec_splat_f32(scale * (1.0f / 127.0f));
    const HVX_Vector v_half         = hvx_vec_splat_f32(0.5f);
    const HVX_Vector v_sign_mask    = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector v_eps          = hvx_vec_splat_f32(1e-30f);

    assert(DK <= 2048u);
    HVX_Vector   v_d0 = Q6_V_vzero();
    HVX_Vector   v_d1 = Q6_V_vzero();
    HVX_Vector * v_qs = (HVX_Vector *) q_ptr;

    for (uint32_t g = 0; g < n_full; ++g) {
        const HVX_Vector *   vsrc = (const HVX_Vector *) (q_ptr + (size_t) g * 2u * VLEN);
        HVX_Vector vd0, vd1, vd2, vd3;
        const HVX_VectorPair p01  = hvx_vec_f16_to_f32(vsrc[0]);
        const HVX_Vector     h01  = fa_hvx_quant_2blocks_f32(Q6_V_lo_W(p01), Q6_V_hi_W(p01), v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd0, &vd1);
        const HVX_VectorPair p23  = hvx_vec_f16_to_f32(vsrc[1]);
        const HVX_Vector     h23  = fa_hvx_quant_2blocks_f32(Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &vd2, &vd3);
        v_qs[g]                   = Q6_Vb_vpack_VhVh_sat(h23, h01);
        fa_hvx_insert_4scales(vd0, vd1, vd2, vd3, g, &v_d0, &v_d1);
    }

    if (rem) {
        const HVX_Vector *   vsrc  = (const HVX_Vector *) (q_ptr + (size_t) n_full * 2u * VLEN);
        const HVX_Vector     vzero = Q6_V_vzero();
        const HVX_VectorPair p01   = hvx_vec_f16_to_f32(vsrc[0]);
        const HVX_Vector     vx0   = Q6_V_lo_W(p01);
        const HVX_Vector     vx1   = (rem >= 2u) ? Q6_V_hi_W(p01) : vzero;
        const HVX_Vector     vx2   = (rem >= 3u) ? Q6_V_lo_W(hvx_vec_f16_to_f32(vsrc[1])) : vzero;
        fa_hvx_quant_rem_f32(&v_qs[n_full], vx0, vx1, vx2, n_full, rem, v_127, v_scale_inv127, v_half, v_sign_mask, v_eps, &v_d0, &v_d1);
    }

    fa_hvx_store_q_scales(q_ptr, DK, nb, v_d0, v_d1);
}

static __attribute__((noinline)) void fa_hvx_prep_q8_0_k_block_full(
        uint8_t * base,
        size_t    row_stride,
        uint32_t  n_rows,
        size_t    kd_off,
        uint32_t  n_full) {
    hvx_prep_q8_0_k_block_full(base, row_stride, n_rows, kd_off, n_full);
}

static __attribute__((noinline)) void fa_hvx_prep_q8_0_k_block_rem(
        uint8_t * base,
        size_t    row_stride,
        uint32_t  n_rows,
        size_t    kd_off,
        uint32_t  n_full,
        uint32_t  rem) {
    hvx_prep_q8_0_k_block_rem(base, row_stride, n_rows, kd_off, n_full, rem);
}

static __attribute__((noinline)) void fa_hvx_prep_q8_0_k_block(
        uint8_t * base,
        size_t    row_stride,
        uint32_t  n_rows,
        uint32_t  DK) {
    const uint32_t nb     = DK / QK8_0;
    const uint32_t n_full = nb >> 2;
    const uint32_t rem    = nb & 3u;
    const size_t   kd_off = hvx_fa_q8_0_kd_off(DK);

    if (n_full > 0u) {
        fa_hvx_prep_q8_0_k_block_full(base, row_stride, n_rows, kd_off, n_full);
    }
    if (rem > 0u) {
        fa_hvx_prep_q8_0_k_block_rem(base, row_stride, n_rows, kd_off, n_full, rem);
    }
}

static __attribute__((noinline)) HVX_Vector fa_hvx_dot_q8_0_rx32_full(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           n_rows) {
    return hvx_dot_q8_0_rx32_full(q_qs, q_d, k_base, k_stride, kd_off, n_full, n_rows);
}

static __attribute__((noinline)) HVX_Vector fa_hvx_dot_q8_0_rx32_rem(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem,
        const uint32_t           n_rows) {
    return hvx_dot_q8_0_rx32_rem(q_qs, q_d, k_base, k_stride, kd_off, n_full, rem, n_rows);
}

static __attribute__((noinline)) HVX_Vector fa_hvx_dot_q8_0_rx32(
        const uint8_t * restrict q_ptr,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const uint32_t           DK,
        const uint32_t           n_rows,
        const float              scale) {
    (void) scale;
    const uint8_t * restrict q_qs   = q_ptr;
    const float * restrict   q_d    = (const float *) (q_ptr + hex_round_up(DK, 64));
    const uint32_t           nb     = DK / QK8_0;
    const uint32_t           n_full = nb >> 2;
    const uint32_t           rem    = nb & 3u;
    const size_t             kd_off = hvx_fa_q8_0_kd_off(DK);

    HVX_Vector sums = (n_full > 0u) ? fa_hvx_dot_q8_0_rx32_full(q_qs, q_d, k_base, k_stride, kd_off, n_full, n_rows) : Q6_V_vzero();
    if (rem > 0u) {
        sums = HVX_OP_ADD_F32(sums, fa_hvx_dot_q8_0_rx32_rem(q_qs, q_d, k_base, k_stride, kd_off, n_full, rem, n_rows));
    }
    return sums;
}

static __attribute__((noinline)) HVX_Vector fa_hvx_dot_f16_rx32(
        const uint8_t * restrict q_ptr,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const uint32_t           DK,
        const uint32_t           n_rows,
        const float              scale) {
    (void) n_rows;
    return hvx_dot_f16_f16_aa_rx32(q_ptr, k_base, k_stride, DK, scale);
}

static __attribute__((noinline)) void fa_hvx_dot_q8_0_rx32_full_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           n_rows,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    hvx_dot_q8_0_rx32_full_2h(q0_qs, q0_d, q1_qs, q1_d, k_base, k_stride, kd_off, n_full, n_rows, scores0_out, scores1_out);
}

static __attribute__((noinline)) void fa_hvx_dot_q8_0_rx32_rem_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem,
        const uint32_t           n_rows,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    hvx_dot_q8_0_rx32_rem_2h(q0_qs, q0_d, q1_qs, q1_d, k_base, k_stride, kd_off, n_full, rem, n_rows, scores0_out, scores1_out);
}

static __attribute__((noinline)) void fa_hvx_dot_q8_0_rx32_2h(
        const uint8_t * restrict q0_ptr,
        const uint8_t * restrict q1_ptr,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const uint32_t           DK,
        const uint32_t           n_rows,
        const float              scale,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    (void) scale;
    const size_t           qd_off = hex_round_up(DK, 64);
    const float * restrict q0_d   = (const float *) (q0_ptr + qd_off);
    const float * restrict q1_d   = (const float *) (q1_ptr + qd_off);
    const uint32_t         nb     = DK / QK8_0;
    const uint32_t         n_full = nb >> 2;
    const uint32_t         rem    = nb & 3u;
    const size_t           kd_off = hvx_fa_q8_0_kd_off(DK);

    HVX_Vector sums0 = Q6_V_vzero();
    HVX_Vector sums1 = Q6_V_vzero();
    if (n_full > 0u) {
        fa_hvx_dot_q8_0_rx32_full_2h(q0_ptr, q0_d, q1_ptr, q1_d, k_base, k_stride, kd_off, n_full, n_rows, &sums0, &sums1);
    }
    if (rem > 0u) {
        HVX_Vector rem0, rem1;
        fa_hvx_dot_q8_0_rx32_rem_2h(q0_ptr, q0_d, q1_ptr, q1_d, k_base, k_stride, kd_off, n_full, rem, n_rows, &rem0, &rem1);
        sums0 = HVX_OP_ADD_F32(sums0, rem0);
        sums1 = HVX_OP_ADD_F32(sums1, rem1);
    }
    *scores0_out = sums0;
    *scores1_out = sums1;
}

static __attribute__((noinline)) void fa_hvx_dot_f16_rx32_2h(
        const uint8_t * restrict q0_ptr,
        const uint8_t * restrict q1_ptr,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const uint32_t           DK,
        const uint32_t           n_rows,
        const float              scale,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    hvx_dot_f16_f16_aa_rx32_2h(q0_ptr, q1_ptr, k_base, k_stride, DK, n_rows, scale, scores0_out, scores1_out);
}

static __attribute__((noinline)) float fa_hvx_exp_scalar(float x) {
    return hvx_vec_get_f32(hvx_vec_exp_f32(hvx_vec_splat_f32(x)));
}

static __attribute__((noinline)) void fa_hvx_split_exp_weights(float * dst, const float * src) {
    *(HVX_Vector *) dst = hvx_vec_exp_f32(*(const HVX_Vector *) src);
}

static __attribute__((noinline)) void fa_hvx_dequant_q8_0_block(
        uint8_t * base,
        size_t    row_stride,
        uint32_t  n_rows,
        uint32_t  dim) {
    for (uint32_t r = 0; r < n_rows; ++r) {
        __fp16 * row = (__fp16 *) (base + r * row_stride);
        hvx_dequantize_row_flat_q8_0_f16(row, row, dim);
    }
}

// Accumulate PV in dealt HVX_VectorPair order.
static __attribute__((always_inline)) inline void fa_hvx_pv_accum_fixed(
        float * restrict         vkq,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        HVX_Vector               P,
        HVX_Vector               ms_vec,
        uint32_t                 block_size,
        const uint32_t           n_pairs) {
    HVX_VectorPair * restrict vp = (HVX_VectorPair *) vkq;
    HVX_VectorPair acc[4];

    #pragma clang loop unroll(full)
    for (uint32_t p = 0; p < n_pairs; ++p) {
        acc[p] = Q6_W_vcombine_VV(
            HVX_OP_MUL_F32(Q6_V_hi_W(vp[p]), ms_vec),
            HVX_OP_MUL_F32(Q6_V_lo_W(vp[p]), ms_vec)
        );
    }

    const uint8_t * v_ptr   = v_base;
    const size_t    stride2 = v_stride * 2;
    uint32_t j = 0;
    for (; j + 1 < block_size; j += 2) {
        const HVX_Vector   S0  = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
        const HVX_Vector   S1  = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_stride);

        #pragma clang loop unroll(full)
        for (uint32_t p = 0; p < n_pairs; ++p) {
            acc[p] = hvx_vec_mpyacc_f32_f16(acc[p], vx0[p], S0);
            acc[p] = hvx_vec_mpyacc_f32_f16(acc[p], vx1[p], S1);
        }
        v_ptr += stride2;
    }
    if (j < block_size) {
        const HVX_Vector   S0  = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        #pragma clang loop unroll(full)
        for (uint32_t p = 0; p < n_pairs; ++p) {
            acc[p] = hvx_vec_mpyacc_f32_f16(acc[p], vx0[p], S0);
        }
    }

    #pragma clang loop unroll(full)
    for (uint32_t p = 0; p < n_pairs; ++p) {
        vp[p] = acc[p];
    }
}

static __attribute__((noinline)) void fa_hvx_pv_accum_64(
        float * restrict vkq, const uint8_t * restrict v_base, size_t v_stride,
        HVX_Vector P, HVX_Vector ms_vec, uint32_t block_size) {
    fa_hvx_pv_accum_fixed(vkq, v_base, v_stride, P, ms_vec, block_size, 1);
}

static __attribute__((noinline)) void fa_hvx_pv_accum_128(
        float * restrict vkq, const uint8_t * restrict v_base, size_t v_stride,
        HVX_Vector P, HVX_Vector ms_vec, uint32_t block_size) {
    fa_hvx_pv_accum_fixed(vkq, v_base, v_stride, P, ms_vec, block_size, 2);
}

static __attribute__((noinline)) void fa_hvx_pv_accum_256(
        float * restrict vkq, const uint8_t * restrict v_base, size_t v_stride,
        HVX_Vector P, HVX_Vector ms_vec, uint32_t block_size) {
    fa_hvx_pv_accum_fixed(vkq, v_base, v_stride, P, ms_vec, block_size, 4);
}

static __attribute__((noinline)) void fa_hvx_pv_accum_generic(
        float * restrict         vkq,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        HVX_Vector               P,
        HVX_Vector               ms_vec,
        uint32_t                 block_size,
        uint32_t                 DV) {
    const uint32_t n_pairs = (DV + 63) / 64;
    HVX_VectorPair * restrict vp = (HVX_VectorPair *) vkq;
    for (uint32_t p = 0; p < n_pairs; ++p) {
        HVX_VectorPair v = vp[p];
        vp[p] = Q6_W_vcombine_VV(
            HVX_OP_MUL_F32(Q6_V_hi_W(v), ms_vec),
            HVX_OP_MUL_F32(Q6_V_lo_W(v), ms_vec)
        );
    }

    const uint8_t * v_ptr   = v_base;
    const size_t    stride2 = v_stride * 2;
    uint32_t j = 0;
    for (; j + 1 < block_size; j += 2) {
        const HVX_Vector   S0  = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
        const HVX_Vector   S1  = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_stride);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            HVX_VectorPair acc = vp[p];
            acc = hvx_vec_mpyacc_f32_f16(acc, vx0[p], S0);
            acc = hvx_vec_mpyacc_f32_f16(acc, vx1[p], S1);
            vp[p] = acc;
        }
        v_ptr += stride2;
    }
    if (j < block_size) {
        const HVX_Vector   S0  = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        for (uint32_t p = 0; p < n_pairs; ++p) {
            vp[p] = hvx_vec_mpyacc_f32_f16(vp[p], vx0[p], S0);
        }
    }
}

static inline void fa_hvx_pv_accum(
        float * restrict         vkq,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        HVX_Vector               P,
        HVX_Vector               ms_vec,
        uint32_t                 block_size,
        uint32_t                 DV) {
    if (DV == 64) {
        fa_hvx_pv_accum_64(vkq, v_base, v_stride, P, ms_vec, block_size);
    } else if (DV == 128) {
        fa_hvx_pv_accum_128(vkq, v_base, v_stride, P, ms_vec, block_size);
    } else if (DV == 256) {
        fa_hvx_pv_accum_256(vkq, v_base, v_stride, P, ms_vec, block_size);
    } else {
        fa_hvx_pv_accum_generic(vkq, v_base, v_stride, P, ms_vec, block_size, DV);
    }
}

// 4-head dealt PV accumulation: 2 pairs per pass keeps register pressure under 32 HVX regs
static __attribute__((noinline)) void fa_hvx_pv_accum_4h(
        float * const * restrict vkq_ptrs,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        const HVX_Vector *       P_in,
        const float *            ms_in,
        uint32_t                 block_size,
        uint32_t                 DV) {
    HVX_VectorPair * restrict vp0 = (HVX_VectorPair *) vkq_ptrs[0];
    HVX_VectorPair * restrict vp1 = (HVX_VectorPair *) vkq_ptrs[1];
    HVX_VectorPair * restrict vp2 = (HVX_VectorPair *) vkq_ptrs[2];
    HVX_VectorPair * restrict vp3 = (HVX_VectorPair *) vkq_ptrs[3];

    union { HVX_Vector v; uint16_t h[64]; } p_s[4] __attribute__((aligned(128)));
    p_s[0].v = P_in[0];
    p_s[1].v = P_in[1];
    p_s[2].v = P_in[2];
    p_s[3].v = P_in[3];

    const uint32_t n_pairs = (DV + 63) / 64;
    uint32_t p = 0;

    #pragma clang loop unroll(disable)
    for (; p + 1 < n_pairs; p += 2) {
        const HVX_Vector ms0 = hvx_vec_splat_f32(ms_in[0]);
        const HVX_Vector ms1 = hvx_vec_splat_f32(ms_in[1]);
        const HVX_Vector ms2 = hvx_vec_splat_f32(ms_in[2]);
        const HVX_Vector ms3 = hvx_vec_splat_f32(ms_in[3]);

        HVX_VectorPair a0 = vp0[p + 0];
        HVX_VectorPair a1 = vp0[p + 1];
        HVX_VectorPair b0 = vp1[p + 0];
        HVX_VectorPair b1 = vp1[p + 1];
        HVX_VectorPair c0 = vp2[p + 0];
        HVX_VectorPair c1 = vp2[p + 1];
        HVX_VectorPair d0 = vp3[p + 0];
        HVX_VectorPair d1 = vp3[p + 1];

        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms0));
        a1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a1), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a1), ms0));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms1));
        b1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b1), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b1), ms1));
        c0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(c0), ms2), HVX_OP_MUL_F32(Q6_V_lo_W(c0), ms2));
        c1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(c1), ms2), HVX_OP_MUL_F32(Q6_V_lo_W(c1), ms2));
        d0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(d0), ms3), HVX_OP_MUL_F32(Q6_V_lo_W(d0), ms3));
        d1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(d1), ms3), HVX_OP_MUL_F32(Q6_V_lo_W(d1), ms3));

        const uint8_t * v_ptr = v_base + (size_t) p * VLEN;
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < block_size; ++j) {
            const HVX_Vector v0 = ((const HVX_Vector *) v_ptr)[0];
            const HVX_Vector v1 = ((const HVX_Vector *) v_ptr)[1];
            v_ptr += v_stride;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0].h[j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1].h[j]);
            const HVX_Vector s2 = Q6_Vh_vsplat_R((int32_t) p_s[2].h[j]);
            const HVX_Vector s3 = Q6_Vh_vsplat_R((int32_t) p_s[3].h[j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            a1 = hvx_vec_mpyacc_f32_f16(a1, v1, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
            b1 = hvx_vec_mpyacc_f32_f16(b1, v1, s1);
            c0 = hvx_vec_mpyacc_f32_f16(c0, v0, s2);
            c1 = hvx_vec_mpyacc_f32_f16(c1, v1, s2);
            d0 = hvx_vec_mpyacc_f32_f16(d0, v0, s3);
            d1 = hvx_vec_mpyacc_f32_f16(d1, v1, s3);
        }

        vp0[p + 0] = a0; vp0[p + 1] = a1;
        vp1[p + 0] = b0; vp1[p + 1] = b1;
        vp2[p + 0] = c0; vp2[p + 1] = c1;
        vp3[p + 0] = d0; vp3[p + 1] = d1;
    }

    if (p < n_pairs) {
        const HVX_Vector ms0 = hvx_vec_splat_f32(ms_in[0]);
        const HVX_Vector ms1 = hvx_vec_splat_f32(ms_in[1]);
        const HVX_Vector ms2 = hvx_vec_splat_f32(ms_in[2]);
        const HVX_Vector ms3 = hvx_vec_splat_f32(ms_in[3]);

        HVX_VectorPair a0 = vp0[p];
        HVX_VectorPair b0 = vp1[p];
        HVX_VectorPair c0 = vp2[p];
        HVX_VectorPair d0 = vp3[p];

        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms0));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms1));
        c0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(c0), ms2), HVX_OP_MUL_F32(Q6_V_lo_W(c0), ms2));
        d0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(d0), ms3), HVX_OP_MUL_F32(Q6_V_lo_W(d0), ms3));

        const uint8_t * v_ptr = v_base + (size_t) p * VLEN;
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < block_size; ++j) {
            const HVX_Vector v0 = ((const HVX_Vector *) v_ptr)[0];
            v_ptr += v_stride;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0].h[j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1].h[j]);
            const HVX_Vector s2 = Q6_Vh_vsplat_R((int32_t) p_s[2].h[j]);
            const HVX_Vector s3 = Q6_Vh_vsplat_R((int32_t) p_s[3].h[j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
            c0 = hvx_vec_mpyacc_f32_f16(c0, v0, s2);
            d0 = hvx_vec_mpyacc_f32_f16(d0, v0, s3);
        }

        vp0[p] = a0;
        vp1[p] = b0;
        vp2[p] = c0;
        vp3[p] = d0;
    }
}

static __attribute__((noinline)) void fa_hvx_pv_accum_2h(
        float * const * restrict vkq_ptrs,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        const HVX_Vector *       P_in,
        const float *            ms_in,
        uint32_t                 block_size,
        uint32_t                 DV) {
    HVX_VectorPair * restrict vp0 = (HVX_VectorPair *) vkq_ptrs[0];
    HVX_VectorPair * restrict vp1 = (HVX_VectorPair *) vkq_ptrs[1];

    union { HVX_Vector v; uint16_t h[64]; } p_s[2] __attribute__((aligned(128)));
    p_s[0].v = P_in[0];
    p_s[1].v = P_in[1];

    const uint32_t n_pairs = (DV + 63) / 64;
    uint32_t p = 0;

    #pragma clang loop unroll(disable)
    for (; p + 1 < n_pairs; p += 2) {
        const HVX_Vector ms0 = hvx_vec_splat_f32(ms_in[0]);
        const HVX_Vector ms1 = hvx_vec_splat_f32(ms_in[1]);

        HVX_VectorPair a0 = vp0[p + 0];
        HVX_VectorPair a1 = vp0[p + 1];
        HVX_VectorPair b0 = vp1[p + 0];
        HVX_VectorPair b1 = vp1[p + 1];

        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms0));
        a1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a1), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a1), ms0));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms1));
        b1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b1), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b1), ms1));

        const uint8_t * v_ptr = v_base + (size_t) p * VLEN;
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < block_size; ++j) {
            const HVX_Vector v0 = ((const HVX_Vector *) v_ptr)[0];
            const HVX_Vector v1 = ((const HVX_Vector *) v_ptr)[1];
            v_ptr += v_stride;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0].h[j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1].h[j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            a1 = hvx_vec_mpyacc_f32_f16(a1, v1, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
            b1 = hvx_vec_mpyacc_f32_f16(b1, v1, s1);
        }

        vp0[p + 0] = a0; vp0[p + 1] = a1;
        vp1[p + 0] = b0; vp1[p + 1] = b1;
    }

    if (p < n_pairs) {
        const HVX_Vector ms0 = hvx_vec_splat_f32(ms_in[0]);
        const HVX_Vector ms1 = hvx_vec_splat_f32(ms_in[1]);

        HVX_VectorPair a0 = vp0[p];
        HVX_VectorPair b0 = vp1[p];

        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms0), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms0));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms1), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms1));

        const uint8_t * v_ptr = v_base + (size_t) p * VLEN;
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < block_size; ++j) {
            const HVX_Vector v0 = ((const HVX_Vector *) v_ptr)[0];
            v_ptr += v_stride;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0].h[j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1].h[j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
        }

        vp0[p] = a0;
        vp1[p] = b0;
    }
}

static inline void fa_hvx_pv_accum_group(
        float * const * restrict vkq_ptrs,
        const uint8_t * restrict v_base,
        size_t                   v_stride,
        const HVX_Vector *       P_vecs,
        const float *            ms_vals,
        uint32_t                 G_local,
        uint32_t                 block_size,
        uint32_t                 DV) {
    uint32_t g = 0;
    for (; g + 3 < G_local; g += 4) {
        fa_hvx_pv_accum_4h(&vkq_ptrs[g], v_base, v_stride, &P_vecs[g], &ms_vals[g], block_size, DV);
    }
    for (; g + 1 < G_local; g += 2) {
        fa_hvx_pv_accum_2h(&vkq_ptrs[g], v_base, v_stride, &P_vecs[g], &ms_vals[g], block_size, DV);
    }
    if (g < G_local) {
        fa_hvx_pv_accum(vkq_ptrs[g], v_base, v_stride, P_vecs[g], hvx_vec_splat_f32(ms_vals[g]), block_size, DV);
    }
}

static __attribute__((noinline)) void fa_hvx_finalize_dealt_row_f32(
        void *        dst,
        const float * src,
        uint32_t      DV,
        float         scale_out) {
    const uint32_t n_pairs = (DV + 63) / 64;
    const HVX_Vector v_scale = hvx_vec_splat_f32(scale_out);
    const HVX_VectorPair * vp_src = (const HVX_VectorPair *) src;
    HVX_VectorPair * vp_dst = (HVX_VectorPair *) dst;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair vp = vp_src[p];
        const HVX_Vector lo = HVX_OP_MUL_F32(Q6_V_lo_W(vp), v_scale);
        const HVX_Vector hi = HVX_OP_MUL_F32(Q6_V_hi_W(vp), v_scale);
        vp_dst[p] = Q6_W_vshuff_VVR(hi, lo, -4);
    }
}

static __attribute__((noinline)) void fa_hvx_finalize_dealt_row_f16(
        void *        dst,
        const float * src,
        uint32_t      DV,
        float         scale_out) {
    const uint32_t n_pairs = (DV + 63) / 64;
    const HVX_Vector v_scale = hvx_vec_splat_f32(scale_out);
    const HVX_VectorPair * vp_src = (const HVX_VectorPair *) src;
    HVX_Vector * v_dst = (HVX_Vector *) dst;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair vp = vp_src[p];
        const HVX_Vector lo = HVX_OP_MUL_F32(Q6_V_lo_W(vp), v_scale);
        const HVX_Vector hi = HVX_OP_MUL_F32(Q6_V_hi_W(vp), v_scale);
        v_dst[p] = hvx_vec_f32_to_f16_shuff(lo, hi);
    }
}

static __attribute__((always_inline)) inline HVX_VectorPair fa_hvx_merge_dealt_pair(
        const uint8_t * restrict src_ptr,
        size_t                   worker_stride,
        uint32_t                 n_splits,
        const float * restrict   scales) {
    HVX_Vector v_lo = Q6_V_vzero();
    HVX_Vector v_hi = Q6_V_vzero();
    for (uint32_t s = 0; s < n_splits; ++s) {
        const HVX_VectorPair vp = *(const HVX_VectorPair *) src_ptr;
        const HVX_Vector vs = hvx_vec_splat_f32(scales[s]);
        v_lo = HVX_OP_ADD_F32(v_lo, HVX_OP_MUL_F32(Q6_V_lo_W(vp), vs));
        v_hi = HVX_OP_ADD_F32(v_hi, HVX_OP_MUL_F32(Q6_V_hi_W(vp), vs));
        src_ptr += worker_stride;
    }
    return Q6_W_vcombine_VV(v_hi, v_lo);
}

static __attribute__((noinline)) void fa_hvx_merge_and_store_row_f32(
        void * restrict          dst,
        const uint8_t * restrict spad_a_base,
        size_t                   worker_stride,
        uint32_t                 n_splits,
        const float * restrict   scales,
        uint32_t                 DV) {
    const uint32_t n_pairs = (DV + 63) / 64;
    HVX_VectorPair * restrict vp_dst = (HVX_VectorPair *) dst;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair sum = fa_hvx_merge_dealt_pair(spad_a_base + p * sizeof(HVX_VectorPair), worker_stride, n_splits, scales);
        vp_dst[p] = Q6_W_vshuff_VVR(Q6_V_hi_W(sum), Q6_V_lo_W(sum), -4);
    }
}

static __attribute__((noinline)) void fa_hvx_merge_and_store_row_f16(
        void * restrict          dst,
        const uint8_t * restrict spad_a_base,
        size_t                   worker_stride,
        uint32_t                 n_splits,
        const float * restrict   scales,
        uint32_t                 DV) {
    const uint32_t n_pairs = (DV + 63) / 64;
    HVX_Vector * restrict v_dst = (HVX_Vector *) dst;

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair sum = fa_hvx_merge_dealt_pair(spad_a_base + p * sizeof(HVX_VectorPair), worker_stride, n_splits, scales);
        v_dst[p] = hvx_vec_f32_to_f16_shuff(Q6_V_lo_W(sum), Q6_V_hi_W(sum));
    }
}

static inline __attribute__((always_inline)) void fa_hvx_scores_sfm_impl(
        const struct htp_fa_context * factx,
        HVX_Vector                    scores_f16,
        const __fp16 * restrict       m_base,
        uint32_t                      block_size,
        uint16_t                      slope_bits,
        const bool                    has_bias,
        HVX_Vector                    v_bias,
        float * restrict              io_m,
        float * restrict              io_s,
        HVX_Vector * restrict         out_P,
        float * restrict              out_ms) {
    if (factx->has_softcap) {
        scores_f16 = hvx_vec_tanh_f16(scores_f16);
        scores_f16 = hvx_vec_mul_f16_f16(scores_f16, hvx_vec_splat_f16(factx->logit_softcap));
    }

    const HVX_Vector     v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(block_size * sizeof(__fp16));

    if (m_base) {
        const HVX_Vector     vinf       = Q6_Vh_vsplat_R(0xFC00);
        const HVX_Vector     vmin       = Q6_Vh_vsplat_R(0xFBFF);
        HVX_Vector           m_vals_f16 = *(const HVX_UVector *) m_base;
        const HVX_VectorPred is_inf     = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        if (has_bias) {
            // (mask + bias) * slope; apply is_inf after bias so unwritten masked gather lanes cannot unmask the lane
            m_vals_f16 = Q6_Vhf_vmax_VhfVhf(hvx_vec_add_f16_f16(m_vals_f16, v_bias), vmin);
        }
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        const HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, Q6_Vh_vsplat_R(slope_bits));
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
    } else {
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
    }

    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    const HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));

    const HVX_Vector m_prev   = hvx_vec_splat_f32(*io_m);
    const HVX_Vector s_prev   = hvx_vec_splat_f32(*io_s);
    const HVX_Vector m_new    = Q6_Vsf_vmax_VsfVsf(v_max, m_prev);
    const HVX_Vector diff_vec = HVX_OP_SUB_F32(m_prev, m_new);
    const HVX_Vector diff_f16 = hvx_vec_f32_to_f16(diff_vec, diff_vec);
    const HVX_Vector ms_f16   = hvx_vec_exp2_neg_f16(hvx_vec_mul_f16_f16(diff_f16, v_log2e));
    const HVX_Vector ms_vec   = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

    const HVX_Vector v_m_f16 = hvx_vec_f32_to_f16(m_new, m_new);
    const HVX_Vector v_sm    = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_f16);
    const HVX_Vector v_sm_b2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_sm), v_log2e);
    HVX_Vector       P       = hvx_vec_exp2_neg_f16(v_sm_b2);
    P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

    const HVX_VectorPair P_pair    = hvx_vec_f16_to_f32(P);
    const HVX_Vector     p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pair), Q6_V_hi_W(P_pair)));
    const HVX_Vector     s_new     = HVX_OP_ADD_F32(HVX_OP_MUL_F32(s_prev, ms_vec), p_sum_vec);

    *io_m   = hvx_vec_get_f32(m_new);
    *io_s   = hvx_vec_get_f32(s_new);
    *out_P  = P;
    *out_ms = hvx_vec_get_f32(ms_vec);
}

static __attribute__((noinline)) void fa_hvx_scores_sfm(
        const struct htp_fa_context * factx,
        HVX_Vector                    scores_f16,
        const __fp16 * restrict       m_base,
        uint32_t                      block_size,
        uint16_t                      slope_bits,
        float * restrict              io_m,
        float * restrict              io_s,
        HVX_Vector * restrict         out_P,
        float * restrict              out_ms) {
    fa_hvx_scores_sfm_impl(factx, scores_f16, m_base, block_size, slope_bits, false, Q6_V_vzero(), io_m, io_s, out_P, out_ms);
}

static __attribute__((noinline)) void fa_hvx_scores_sfm_bias(
        const struct htp_fa_context * factx,
        HVX_Vector                    scores_f16,
        const __fp16 * restrict       m_base,
        uint32_t                      block_size,
        uint16_t                      slope_bits,
        HVX_Vector                    v_bias,
        float * restrict              io_m,
        float * restrict              io_s,
        HVX_Vector * restrict         out_P,
        float * restrict              out_ms) {
    fa_hvx_scores_sfm_impl(factx, scores_f16, m_base, block_size, slope_bits, true, v_bias, io_m, io_s, out_P, out_ms);
}

static inline void fa_hvx_scores_sfm_head(
        const struct htp_fa_context * factx,
        const enum htp_fa_bias_mode   bias_mode,
        HVX_Vector                    scores_f16,
        const __fp16 * restrict       m_base,
        uint32_t                      block_size,
        uint16_t                      slope_bits,
        const uint8_t *               bias_row,
        const uint8_t *               idx_block,
        HVX_Vector *                  scr,
        float * restrict              io_m,
        float * restrict              io_s,
        HVX_Vector * restrict         out_P,
        float * restrict              out_ms) {
    if (!bias_mode) {
        fa_hvx_scores_sfm(factx, scores_f16, m_base, block_size, slope_bits, io_m, io_s, out_P, out_ms);
        return;
    }
    const uint32_t     mu = factx->n_bins * htp_fa_bias_elem_size(bias_mode) - 1;
    const HVX_Vector * ix = (const HVX_Vector *) idx_block;
    if (bias_mode == HTP_FA_BIAS_F32) {
        fa_bias_gather64_f32(scr, bias_row, mu, ix);
    } else {
        fa_bias_gather64_f16(scr, bias_row, mu, ix);
    }
    hvx_gather_sync(scr);
    const HVX_Vector v_bias = fa_bias_load(scr, 0, bias_mode == HTP_FA_BIAS_F32);
    fa_hvx_scores_sfm_bias(factx, scores_f16, m_base, block_size, slope_bits, v_bias, io_m, io_s, out_P, out_ms);
}

// Compute QK + online softmax for all G_local heads, pairing heads via 2h dot kernels to halve K loads
static inline void fa_hvx_qk_sfm_group(
        struct htp_thread_trace *     tr,
        const struct htp_fa_context * factx,
        const enum htp_fa_bias_mode   bias_mode,
        uint8_t * const *             q_ptrs,
        const uint8_t * restrict      k_base,
        const __fp16 * restrict       m_base,
        const uint8_t *               spad_bt,
        const uint8_t *               i_base,
        HVX_Vector *                  spad_bs,
        const uint16_t *              slopes,
        uint32_t                      G_local,
        uint32_t                      base_ir,
        uint32_t                      block_size,
        float *                       M_vals,
        float *                       S_vals,
        HVX_Vector *                  P_vecs,
        float *                       ms_vals) {
    const uint32_t              DK           = factx->k->ne[0];
    const size_t                k_stride     = factx->size_k_row_padded;
    const fa_hvx_qk_dot_2h_fn_t qk_dot_2h_fn = factx->qk_dot_2h_fn;
    const fa_hvx_qk_dot_fn_t    qk_dot_fn    = factx->qk_dot_fn;

    uint32_t g = 0;
    for (; g + 1 < G_local; g += 2) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, base_ir + g);
        HVX_Vector s0_f16 = Q6_V_vzero();
        HVX_Vector s1_f16 = Q6_V_vzero();
        if (block_size > 0) {
            HVX_Vector lo0, lo1;
            qk_dot_2h_fn(q_ptrs[g], q_ptrs[g + 1], k_base, k_stride, DK, MIN(block_size, 32u), factx->scale, &lo0, &lo1);
            HVX_Vector hi0 = Q6_V_vzero();
            HVX_Vector hi1 = Q6_V_vzero();
            if (block_size > 32) {
                qk_dot_2h_fn(q_ptrs[g], q_ptrs[g + 1], k_base + 32 * k_stride, k_stride, DK, block_size - 32u, factx->scale, &hi0, &hi1);
            }
            s0_f16 = hvx_vec_f32_to_f16(lo0, hi0);
            s1_f16 = hvx_vec_f32_to_f16(lo1, hi1);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, base_ir + g);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, base_ir + g);
        fa_hvx_scores_sfm_head(factx, bias_mode, s0_f16, m_base, block_size, slopes[g],
                               bias_mode ? spad_bt + g * factx->size_bias_row : NULL, i_base, spad_bs,
                               &M_vals[g], &S_vals[g], &P_vecs[g], &ms_vals[g]);
        fa_hvx_scores_sfm_head(factx, bias_mode, s1_f16, m_base, block_size, slopes[g + 1],
                               bias_mode ? spad_bt + (g + 1) * factx->size_bias_row : NULL, i_base, spad_bs,
                               &M_vals[g + 1], &S_vals[g + 1], &P_vecs[g + 1], &ms_vals[g + 1]);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, base_ir + g);
    }

    if (g < G_local) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, base_ir + g);
        HVX_Vector s_f16 = Q6_V_vzero();
        if (block_size > 0) {
            HVX_Vector lo = qk_dot_fn(q_ptrs[g], k_base, k_stride, DK, MIN(block_size, 32u), factx->scale);
            HVX_Vector hi = (block_size > 32)
                ? qk_dot_fn(q_ptrs[g], k_base + 32 * k_stride, k_stride, DK, block_size - 32u, factx->scale)
                : Q6_V_vzero();
            s_f16 = hvx_vec_f32_to_f16(lo, hi);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, base_ir + g);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, base_ir + g);
        fa_hvx_scores_sfm_head(factx, bias_mode, s_f16, m_base, block_size, slopes[g],
                               bias_mode ? spad_bt + g * factx->size_bias_row : NULL, i_base, spad_bs,
                               &M_vals[g], &S_vals[g], &P_vecs[g], &ms_vals[g]);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, base_ir + g);
    }
}

static inline __attribute__((always_inline)) void flash_attn_ext_f16_thread_impl(
        const htp_thread_t *        th,
        unsigned int                nth,
        unsigned int                ith,
        void *                      data,
        const enum htp_fa_bias_mode bias_mode) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];

    const uint32_t nek0 = k->ne[0];
    const uint32_t nek1 = k->ne[1];

    const uint32_t nev0 = v->ne[0];

    const uint32_t nbq1 = q->nb[1];
    const uint32_t nbq2 = q->nb[2];
    const uint32_t nbq3 = q->nb[3];

    const uint32_t nbk1 = k->nb[1];
    const uint32_t nbk2 = k->nb[2];
    const uint32_t nbk3 = k->nb[3];

    const uint32_t nbv1 = v->nb[1];
    const uint32_t nbv2 = v->nb[2];
    const uint32_t nbv3 = v->nb[3];

    // total rows in q
    const uint32_t dr  = factx->qrows_per_hvx;
    const uint32_t ir0 = factx->qrow_start + dr * ith;
    const uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);

    if (ir0 >= ir1) return;

    struct htp_thread_trace * tr = th->trace;

    dma_queue * dma_q = th->dma_q;

    const uint32_t DK = nek0;
    const uint32_t DV = nev0;

    const size_t size_q_row = htp_tensor_get_row_size(q->type, DK);
    const size_t size_k_row = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row = htp_tensor_get_row_size(v->type, DV);

    // Scratchpad buffers for Q, K, V, Mask, and VKQ32 accumulator
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_k = factx->spad_k + factx->size_k_block * 2 * ith;
    uint8_t * spad_v = factx->spad_v + factx->size_v_block * 2 * ith;
    uint8_t * spad_m = factx->spad_m + (mask ? factx->size_m_block * HVX_FA_DMA_CACHE_SIZE : 0) * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;

    dma_cache_dm * m_cache = &factx->m_cache[ith];
    dma_cache_dm_init(m_cache, spad_m, factx->size_m_block, HVX_FA_DMA_CACHE_SIZE);

    // Indexed bias: table rows of this thread's heads, 2 index blocks, gather scratch
    const struct htp_tensor * bias_table   = bias_mode ? octx->src[6] : NULL;
    const struct htp_tensor * bias_indices = bias_mode ? octx->src[7] : NULL;
    const uint32_t            bias_row_len = bias_mode ? factx->n_bins * htp_fa_bias_elem_size(bias_mode) : 0;
    uint8_t *                 spad_bt      = bias_mode ? factx->spad_bias_tab + factx->size_bias_tab * ith : NULL;
    uint8_t *                 spad_bi      = bias_mode ? factx->spad_bias_idx + factx->size_bias_idx * ith : NULL;
    HVX_Vector *              spad_bs      = bias_mode ? (HVX_Vector *) (factx->spad_bias_scr + factx->size_bias_scr * ith) : NULL;

    uint16_t * thread_active_blocks = factx->ddr->thread_active_blocks[ith];
    const uint16_t * active_blocks = factx->shared_active_blocks ? factx->ddr->active_blocks : thread_active_blocks;
    uint32_t n_active_blocks       = factx->n_active_blocks;
    dma_addr_t prev_mp_base        = 0;

    if (!factx->shared_active_blocks && !mask) {
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0; b < factx->n_blocks; ++b) {
            thread_active_blocks[b] = (uint16_t) b;
        }
    }

    const size_t   size_vkq_acc_single = hex_round_up(DV * sizeof(float), 256);
    const uint32_t dv_zero_elems       = ((DV + 63) / 64) * 64;

    uint32_t ir = ir0;
    while (ir < ir1) {
        const uint32_t iq3 = fastdiv(ir, &factx->src0_div21);
        const uint32_t iq2 = fastdiv(ir - iq3*neq2*neq1, &factx->src0_div1);
        const uint32_t iq1 = (ir - iq3*neq2*neq1 - iq2 * neq1);

        const uint32_t ik3 = fastdiv(iq3, &factx->broadcast_rk3);
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);

        const uint32_t iv3 = fastdiv(iq3, &factx->broadcast_rv3);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);

        uint32_t G_local = 1;
        if (neq1 == 1 && (mask == NULL || mask->ne[2] == 1)) {
            while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX) {
                const uint32_t next_ir = ir + G_local;
                const uint32_t next_iq3 = fastdiv(next_ir, &factx->src0_div21);
                const uint32_t next_iq2 = fastdiv(next_ir - next_iq3*neq2*neq1, &factx->src0_div1);
                const uint32_t next_iq1 = (next_ir - next_iq3*neq2*neq1 - next_iq2 * neq1);

                const uint32_t next_ik3 = fastdiv(next_iq3, &factx->broadcast_rk3);
                const uint32_t next_ik2 = fastdiv(next_iq2, &factx->broadcast_rk2);

                const uint32_t next_iv3 = fastdiv(next_iq3, &factx->broadcast_rv3);
                const uint32_t next_iv2 = fastdiv(next_iq2, &factx->broadcast_rv2);

                if (next_ik2 != ik2 || next_ik3 != ik3 || next_iv2 != iv2 || next_iv3 != iv3 || next_iq1 != iq1 || next_iq3 != iq3) {
                    break;
                }
                G_local++;
            }
        }

        dma_addr_t mp_base = 0;
        if (mask) {
            const uint32_t im2 = fastmodulo(iq2, mask->ne[2], &factx->src3_div2);
            const uint32_t im3 = fastmodulo(iq3, mask->ne[3], &factx->src3_div3);
            mp_base = mask->data + iq1*mask->nb[1] + im2*mask->nb[2] + im3*mask->nb[3];
            if (!factx->shared_active_blocks && mp_base != prev_mp_base) {
                n_active_blocks = fa_scan_active_blocks(
                    dma_q, NULL, 1u, mask, iq1, 1, 1, 1, im2, im3, nek1, FLASH_ATTN_BLOCK_SIZE,
                    factx->n_blocks, spad_k, factx->size_k_block * 2, thread_active_blocks, NULL, NULL);
                prev_mp_base = mp_base;
            }
        }

        // all rows of a group share the token (G_local > 1 only when neq1 == 1)
        const dma_addr_t ip_base = bias_mode ? bias_indices->data + (iq3 * neq1 + iq1) * bias_indices->nb[1] : 0;

        HVX_Vector P_vecs[FA_HVX_G_MAX];
        float      ms_vals[FA_HVX_G_MAX];
        uint32_t   heads[FA_HVX_G_MAX];
        uint16_t   slopes[FA_HVX_G_MAX];
        float      S_vals[FA_HVX_G_MAX];
        float      M_vals[FA_HVX_G_MAX];
        uint8_t *  q_ptrs[FA_HVX_G_MAX];
        float *    vkq_ptrs[FA_HVX_G_MAX];

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t r = ir + g;
            const uint32_t r_iq3 = fastdiv(r, &factx->src0_div21);
            const uint32_t r_iq2 = fastdiv(r - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1 = (r - r_iq3*neq2*neq1 - r_iq2 * neq1);

            heads[g]  = r_iq2;
            memcpy(&slopes[g], &factx->ddr->slopes[r_iq2], sizeof(uint16_t));
            S_vals[g] = 0.0f;
            M_vals[g] = HTP_FA_M_INITIAL_VAL;

            uint8_t * q_dst = spad_q + g * factx->size_q_row_padded;
            q_ptrs[g] = q_dst;

            float * vkq_dst = (float *)(spad_a + g * size_vkq_acc_single);
            vkq_ptrs[g] = vkq_dst;
            fa_hvx_zero_acc(vkq_dst, dv_zero_elems);

            // Fetch Q row g
            const dma_addr_t q_row_ptr = q->data + r_iq1*nbq1 + r_iq2*nbq2 + r_iq3*nbq3;
            dma_queue_push(dma_q, dma_make_data(q_dst, q_row_ptr), factx->size_q_row_padded, nbq1, size_q_row, 1);

            if (bias_mode) {
                const dma_addr_t t_src = bias_table->data + (r_iq3 * neq1 + r_iq1) * bias_table->nb[2] + r_iq2 * bias_table->nb[1];
                uint8_t *        t_dst = spad_bt + g * factx->size_bias_row;
                dma_queue_push(dma_q, dma_make_data(t_dst, t_src), bias_row_len, bias_row_len, bias_row_len, 1);
            }
        }

        // Prefetch first two active blocks
        for (uint32_t step = 0; step < MIN(n_active_blocks, 2); ++step) {
            const uint32_t ib = active_blocks[step];
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // K
            const dma_addr_t k_src = k->data + ic_start*nbk1 + ik2*nbk2 + ik3*nbk3;
            uint8_t * k_dst = spad_k + (step % 2) * factx->size_k_block;
            dma_queue_push(dma_q, dma_make_data(k_dst, k_src), factx->size_k_row_padded, nbk1, size_k_row, current_block_size);

            // V
            const dma_addr_t v_src = v->data + ic_start*nbv1 + iv2*nbv2 + iv3*nbv3;
            uint8_t * v_dst = spad_v + (step % 2) * factx->size_v_block;
            dma_queue_push(dma_q, dma_make_data(v_dst, v_src), factx->size_v_row_padded, nbv1, size_v_row, current_block_size);

            // Mask
            if (mask) {
                const dma_addr_t m_src = mp_base + ic_start * sizeof(__fp16);
                dma_cache_dm_push(dma_q, m_cache, ib, m_src, current_block_size * 2, current_block_size * 2, current_block_size * 2, 1);
            }

            // Indexed bias: bins of this block (slot = step parity, freed again once all heads ran QK)
            if (bias_mode) {
                const dma_addr_t i_src = ip_base + ic_start * sizeof(int32_t);
                const uint32_t   i_len = current_block_size * sizeof(int32_t);
                dma_queue_push(dma_q, dma_make_data(spad_bi + step * FA_HVX_BIAS_IDX_BLOCK, i_src), i_len, i_len, i_len, 1);
            }
        }

        // Pop all Q rows
        for (uint32_t g = 0; g < G_local; ++g) {
            uint8_t * q_ptr_vtcm = (void *) dma_queue_pop(dma_q).dst;
            if (factx->q_prep_fn) {
                factx->q_prep_fn(q_ptr_vtcm, DK, factx->scale);
            }
            if (bias_mode) {
                dma_queue_pop(dma_q);  // table row of this head, pushed behind its Q row
            }
        }

        for (uint32_t step = 0; step < n_active_blocks; ++step) {
            const uint32_t ib = active_blocks[step];
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // Wait for DMA
            uint8_t * k_base = (void *) dma_queue_pop(dma_q).dst; // K
            uint8_t * v_base = (void *) dma_queue_pop(dma_q).dst; // V
            __fp16  * m_base = mask ? (__fp16 *) dma_queue_pop(dma_q).dst : NULL; // M
            const uint8_t * i_base = bias_mode ? (const uint8_t *) dma_queue_pop(dma_q).dst : NULL; // bins

            if (factx->k_prep_fn) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                factx->k_prep_fn(k_base, factx->size_k_row_padded, current_block_size, DK);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            }

            fa_hvx_qk_sfm_group(tr, factx, bias_mode, q_ptrs, k_base, m_base, spad_bt, i_base, spad_bs,
                                slopes, G_local, ir, current_block_size, M_vals, S_vals, P_vecs, ms_vals);

            // prefetch K for step + 2 once all heads finished QK
            if (step + 2 < n_active_blocks) {
                const uint32_t next_ib = active_blocks[step + 2];
                const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                const dma_addr_t k_src = k->data + next_ic_start*nbk1 + ik2*nbk2 + ik3*nbk3;
                dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);
            }

            if (factx->v_prep_fn) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                factx->v_prep_fn(v_base, factx->size_v_row_padded, current_block_size, DV);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            }

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);
            fa_hvx_pv_accum_group(vkq_ptrs, v_base, factx->size_v_row_padded, P_vecs, ms_vals, G_local, current_block_size, DV);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);

            // prefetch V, mask, and bias bins for step + 2 after all heads finished PV
            if (step + 2 < n_active_blocks) {
                const uint32_t next_ib = active_blocks[step + 2];
                const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                // V
                const dma_addr_t v_src = v->data + next_ic_start*nbv1 + iv2*nbv2 + iv3*nbv3;
                dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);

                // Mask
                if (mask) {
                    const dma_addr_t m_src = mp_base + next_ic_start * sizeof(__fp16);
                    dma_cache_dm_push(dma_q, m_cache, next_ib, m_src, next_block_size * 2, next_block_size * 2, next_block_size * 2, 1);
                }

                // Indexed bias: the bins slot of the block that just finished QK
                if (bias_mode) {
                    const dma_addr_t i_src = ip_base + next_ic_start * sizeof(int32_t);
                    const uint32_t   i_len = next_block_size * sizeof(int32_t);
                    dma_queue_push(dma_q, dma_make_data((void *) i_base, i_src), i_len, i_len, i_len, 1);
                }
            }
        } // end for step

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t head_ir = ir + g;
            const uint32_t h = heads[g];
            float * VKQ32 = vkq_ptrs[g];

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);

            float M = M_vals[g];
            float S = S_vals[g];
            float scale_out = 1.0f;

            if (sinks) {
                const float s = factx->spad_sinks[h];

                if (s > M) {
                    const float ms = fa_hvx_exp_scalar(M - s);
                    S = S * ms + 1.0f;
                    scale_out = ms;
                } else {
                    const float vs = fa_hvx_exp_scalar(s - M);
                    S += vs;
                }
            }

            scale_out = (S == 0.0f) ? 0.0f : (scale_out / S);

            const uint32_t r_iq3 = fastdiv(head_ir, &factx->src0_div21);
            const uint32_t r_iq2 = fastdiv(head_ir - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1 = (head_ir - r_iq3*neq2*neq1 - r_iq2 * neq1);

            const dma_addr_t dst_addr = dst->data + r_iq2 * dst->nb[1] + r_iq1 * dst->nb[2] + r_iq3 * dst->nb[3];

            if (dst->type == HTP_TYPE_F32) {
                fa_hvx_finalize_dealt_row_f32(VKQ32, VKQ32, DV, scale_out);
                const size_t row_bytes = DV * sizeof(float);
                dma_queue_push(dma_q, dma_make_data(dst_addr, VKQ32), row_bytes, row_bytes, row_bytes, 1);
            } else if (dst->type == HTP_TYPE_F16) {
                fa_hvx_finalize_dealt_row_f16(VKQ32, VKQ32, DV, scale_out);
                const size_t row_bytes = DV * sizeof(__fp16);
                dma_queue_push(dma_q, dma_make_data(dst_addr, VKQ32), row_bytes, row_bytes, row_bytes, 1);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
        }

        dma_queue_flush(dma_q);

        ir += G_local;
    }
}

static void flash_attn_ext_f16_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_thread_impl(th, nth, ith, data, HTP_FA_BIAS_NONE);
}

static void flash_attn_ext_f16_thread_bias_f16(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_thread_impl(th, nth, ith, data, HTP_FA_BIAS_F16);
}

static void flash_attn_ext_f16_thread_bias_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_thread_impl(th, nth, ith, data, HTP_FA_BIAS_F32);
}

static inline __attribute__((always_inline)) void flash_attn_ext_f16_split_kv_thread_impl(
        const htp_thread_t *        th,
        unsigned int                nth,
        unsigned int                ith,
        void *                      data,
        const enum htp_fa_bias_mode bias_mode) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];

    const uint32_t splits_per_kv = factx->splits_per_kv;
    const uint32_t n_workers     = factx->n_kv_local * splits_per_kv;
    if (ith >= n_workers) {
        return;
    }

    const uint32_t kv_local  = ith / splits_per_kv;
    const uint32_t split_idx = ith % splits_per_kv;
    const uint32_t kv_head   = factx->kv_head_start + kv_local;
    const uint32_t G         = factx->G;
    const uint32_t q_base    = kv_head * G;

    const uint32_t base_blocks = factx->n_active_blocks / splits_per_kv;
    const uint32_t rem_blocks  = factx->n_active_blocks % splits_per_kv;
    const uint32_t step_start  = split_idx * base_blocks + MIN(split_idx, rem_blocks);
    const uint32_t step_count  = base_blocks + (split_idx < rem_blocks ? 1 : 0);
    const uint32_t step_end    = step_start + step_count;

    const uint32_t DK   = k->ne[0];
    const uint32_t DV   = v->ne[0];
    const uint32_t nek1 = k->ne[1];

    const uint32_t nbq1 = q->nb[1];
    const uint32_t nbq2 = q->nb[2];
    const uint32_t nbk1 = k->nb[1];
    const uint32_t nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1];
    const uint32_t nbv2 = v->nb[2];

    const size_t size_q_row = htp_tensor_get_row_size(q->type, DK);
    const size_t size_k_row = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row = htp_tensor_get_row_size(v->type, DV);

    struct htp_thread_trace * tr = th->trace;
    dma_queue * dma_q = th->dma_q;

    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_k = factx->spad_k + factx->size_k_block * 2 * ith;
    uint8_t * spad_v = factx->spad_v + factx->size_v_block * 2 * ith;
    uint8_t * spad_m = factx->spad_m + (mask ? factx->size_m_block * HVX_FA_DMA_CACHE_SIZE : 0) * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;

    dma_cache_dm * m_cache = &factx->m_cache[ith];
    dma_cache_dm_init(m_cache, spad_m, factx->size_m_block, HVX_FA_DMA_CACHE_SIZE);

    // Indexed bias (split-kv is decode only: one token, so the token row is 0)
    const struct htp_tensor * bias_table   = bias_mode ? octx->src[6] : NULL;
    const struct htp_tensor * bias_indices = bias_mode ? octx->src[7] : NULL;
    const uint32_t            bias_row_len = bias_mode ? factx->n_bins * htp_fa_bias_elem_size(bias_mode) : 0;
    uint8_t *                 spad_bt      = bias_mode ? factx->spad_bias_tab + factx->size_bias_tab * ith : NULL;
    uint8_t *                 spad_bi      = bias_mode ? factx->spad_bias_idx + factx->size_bias_idx * ith : NULL;
    HVX_Vector *              spad_bs      = bias_mode ? (HVX_Vector *) (factx->spad_bias_scr + factx->size_bias_scr * ith) : NULL;
    const dma_addr_t          ip_base      = bias_mode ? bias_indices->data : 0;

    const uint16_t * active_blocks = factx->shared_active_blocks ? factx->ddr->active_blocks : NULL;
    const dma_addr_t mp_base       = mask ? mask->data : 0;

    const size_t   size_vkq_acc_single = hex_round_up(DV * sizeof(float), 256);
    const uint32_t dv_zero_elems       = ((DV + 63) / 64) * 64;

    HVX_Vector P_vecs[FA_HVX_G_MAX];
    float      ms_vals[FA_HVX_G_MAX];
    uint16_t   slopes[FA_HVX_G_MAX];
    float      S_vals[FA_HVX_G_MAX];
    float      M_vals[FA_HVX_G_MAX];
    uint8_t *  q_ptrs[FA_HVX_G_MAX];
    float *    vkq_ptrs[FA_HVX_G_MAX];

    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t qh = q_base + g;
        memcpy(&slopes[g], &factx->ddr->slopes[qh], sizeof(uint16_t));
        S_vals[g] = 0.0f;
        M_vals[g] = HTP_FA_M_INITIAL_VAL;

        uint8_t * q_dst = spad_q + g * factx->size_q_row_padded;
        q_ptrs[g] = q_dst;

        float * vkq_dst = (float *) (spad_a + g * size_vkq_acc_single);
        vkq_ptrs[g] = vkq_dst;
        fa_hvx_zero_acc(vkq_dst, dv_zero_elems);

        const dma_addr_t q_row_ptr = q->data + qh * nbq2;
        dma_queue_push(dma_q, dma_make_data(q_dst, q_row_ptr), factx->size_q_row_padded, nbq1, size_q_row, 1);

        if (bias_mode) {
            const dma_addr_t t_src = bias_table->data + qh * bias_table->nb[1];
            uint8_t *        t_dst = spad_bt + g * factx->size_bias_row;
            dma_queue_push(dma_q, dma_make_data(t_dst, t_src), bias_row_len, bias_row_len, bias_row_len, 1);
        }
    }

    const uint32_t n_prefetch = MIN(step_count, 2);
    for (uint32_t p = 0; p < n_prefetch; ++p) {
        const uint32_t step               = step_start + p;
        const uint32_t ib                 = active_blocks ? active_blocks[step] : step;
        const uint32_t ic_start           = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

        const dma_addr_t k_src = k->data + ic_start * nbk1 + kv_head * nbk2;
        uint8_t *        k_dst = spad_k + (p & 1) * factx->size_k_block;
        dma_queue_push(dma_q, dma_make_data(k_dst, k_src), factx->size_k_row_padded, nbk1, size_k_row, current_block_size);

        const dma_addr_t v_src = v->data + ic_start * nbv1 + kv_head * nbv2;
        uint8_t *        v_dst = spad_v + (p & 1) * factx->size_v_block;
        dma_queue_push(dma_q, dma_make_data(v_dst, v_src), factx->size_v_row_padded, nbv1, size_v_row, current_block_size);

        if (mask) {
            const dma_addr_t m_src = mp_base + ic_start * sizeof(__fp16);
            dma_cache_dm_push(dma_q, m_cache, ib, m_src, current_block_size * 2, current_block_size * 2, current_block_size * 2, 1);
        }

        if (bias_mode) {
            const dma_addr_t i_src = ip_base + ic_start * sizeof(int32_t);
            const uint32_t   i_len = current_block_size * sizeof(int32_t);
            dma_queue_push(dma_q, dma_make_data(spad_bi + (p & 1) * FA_HVX_BIAS_IDX_BLOCK, i_src), i_len, i_len, i_len, 1);
        }
    }

    for (uint32_t g = 0; g < G; ++g) {
        uint8_t * q_ptr_vtcm = (void *) dma_queue_pop(dma_q).dst;
        if (factx->q_prep_fn) {
            factx->q_prep_fn(q_ptr_vtcm, DK, factx->scale);
        }
        if (bias_mode) {
            dma_queue_pop(dma_q);  // table row of this head, pushed behind its Q row
        }
    }

    for (uint32_t step = step_start; step < step_end; ++step) {
        const uint32_t ib                 = active_blocks ? active_blocks[step] : step;
        const uint32_t ic_start           = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

        uint8_t * k_base = (void *) dma_queue_pop(dma_q).dst;
        uint8_t * v_base = (void *) dma_queue_pop(dma_q).dst;
        __fp16 *  m_base = mask ? (__fp16 *) dma_queue_pop(dma_q).dst : NULL;
        const uint8_t * i_base = bias_mode ? (const uint8_t *) dma_queue_pop(dma_q).dst : NULL;

        if (factx->k_prep_fn) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, q_base);
            factx->k_prep_fn(k_base, factx->size_k_row_padded, current_block_size, DK);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, q_base);
        }

        fa_hvx_qk_sfm_group(tr, factx, bias_mode, q_ptrs, k_base, m_base, spad_bt, i_base, spad_bs,
                            slopes, G, q_base, current_block_size, M_vals, S_vals, P_vecs, ms_vals);

        if (step + 2 < step_end) {
            const uint32_t next_ib         = active_blocks ? active_blocks[step + 2] : (step + 2);
            const uint32_t next_ic_start   = next_ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

            const dma_addr_t k_src = k->data + next_ic_start * nbk1 + kv_head * nbk2;
            dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);
        }

        if (factx->v_prep_fn) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, q_base);
            factx->v_prep_fn(v_base, factx->size_v_row_padded, current_block_size, DV);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, q_base);
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, q_base);
        fa_hvx_pv_accum_group(vkq_ptrs, v_base, factx->size_v_row_padded, P_vecs, ms_vals, G, current_block_size, DV);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, q_base);

        if (step + 2 < step_end) {
            const uint32_t next_ib         = active_blocks ? active_blocks[step + 2] : (step + 2);
            const uint32_t next_ic_start   = next_ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

            const dma_addr_t v_src = v->data + next_ic_start * nbv1 + kv_head * nbv2;
            dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);

            if (mask) {
                const dma_addr_t m_src = mp_base + next_ic_start * sizeof(__fp16);
                dma_cache_dm_push(dma_q, m_cache, next_ib, m_src, next_block_size * 2, next_block_size * 2, next_block_size * 2, 1);
            }

            if (bias_mode) {
                const dma_addr_t i_src = ip_base + next_ic_start * sizeof(int32_t);
                const uint32_t   i_len = next_block_size * sizeof(int32_t);
                dma_queue_push(dma_q, dma_make_data((void *) i_base, i_src), i_len, i_len, i_len, 1);
            }
        }
    }

    for (uint32_t g = 0; g < G; ++g) {
        factx->ddr->split_m[ith][g] = M_vals[g];
        factx->ddr->split_s[ith][g] = S_vals[g];
    }

    (void) nth;
}

static void flash_attn_ext_f16_split_kv_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_split_kv_thread_impl(th, nth, ith, data, HTP_FA_BIAS_NONE);
}

static void flash_attn_ext_f16_split_kv_thread_bias_f16(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_split_kv_thread_impl(th, nth, ith, data, HTP_FA_BIAS_F16);
}

static void flash_attn_ext_f16_split_kv_thread_bias_f32(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    flash_attn_ext_f16_split_kv_thread_impl(th, nth, ith, data, HTP_FA_BIAS_F32);
}

static void flash_attn_ext_f16_split_merge_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t G             = factx->G;
    const uint32_t splits_per_kv = factx->splits_per_kv;
    const uint32_t n_q_local     = factx->n_kv_local * G;
    const uint32_t h_per_t       = (n_q_local + nth - 1) / nth;
    const uint32_t h_start       = ith * h_per_t;
    const uint32_t h_end         = MIN(h_start + h_per_t, n_q_local);

    if (h_start >= h_end) {
        return;
    }

    const uint32_t DV         = v->ne[0];
    const size_t   row_bytes  = htp_tensor_get_row_size(dst->type, DV);
    const size_t   out_stride = hex_round_up(row_bytes, 256);
    const size_t   acc_stride = hex_round_up(DV * sizeof(float), 256);

    // spad_v is unused during merge and has 128 * size_v_row_padded bytes per thread.
    uint8_t * out_base = factx->spad_v + ith * factx->size_v_block * 2;

    struct htp_thread_trace * tr = th->trace;
    dma_queue * dma_q = th->dma_q;

    float diffs[32]   __attribute__((aligned(128)));
    float weights[32] __attribute__((aligned(128)));
    float scales[HTP_MAX_NHVX];

    uint32_t kv_local = h_start / G;
    uint32_t g        = h_start % G;

    for (uint32_t hl = h_start; hl < h_end; ++hl) {
        const uint32_t q_head = (factx->kv_head_start + kv_local) * G + g;
        const uint32_t w_base = kv_local * splits_per_kv;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, q_head);

        bool  has_valid = false;
        float m_global  = HTP_FA_M_INITIAL_VAL;
        for (uint32_t s = 0; s < splits_per_kv; ++s) {
            if (factx->ddr->split_s[w_base + s][g] > 0.0f) {
                const float ms = factx->ddr->split_m[w_base + s][g];
                if (!has_valid || ms > m_global) {
                    m_global  = ms;
                    has_valid = true;
                }
            }
        }

        float sink_val = 0.0f;
        if (sinks) {
            sink_val = factx->spad_sinks[q_head];
            if (!has_valid || sink_val > m_global) {
                m_global  = sink_val;
                has_valid = true;
            }
        }

        memset(diffs, 0, sizeof(diffs));
        for (uint32_t s = 0; s < splits_per_kv; ++s) {
            if (factx->ddr->split_s[w_base + s][g] > 0.0f) {
                diffs[s] = factx->ddr->split_m[w_base + s][g] - m_global;
            }
        }
        if (sinks) {
            diffs[splits_per_kv] = sink_val - m_global;
        }

        fa_hvx_split_exp_weights(weights, diffs);

        float l_global = sinks ? weights[splits_per_kv] : 0.0f;
        for (uint32_t s = 0; s < splits_per_kv; ++s) {
            const float ls = factx->ddr->split_s[w_base + s][g];
            if (ls > 0.0f) {
                l_global += ls * weights[s];
            }
        }

        const float inv_l = (l_global == 0.0f) ? 0.0f : (1.0f / l_global);
        for (uint32_t s = 0; s < splits_per_kv; ++s) {
            scales[s] = (factx->ddr->split_s[w_base + s][g] > 0.0f) ? (weights[s] * inv_l) : 0.0f;
        }

        uint8_t *       out_ptr     = out_base + (hl - h_start) * out_stride;
        const uint8_t * spad_a_base = factx->spad_a + w_base * factx->size_vkq_acc + g * acc_stride;
        if (dst->type == HTP_TYPE_F32) {
            fa_hvx_merge_and_store_row_f32(out_ptr, spad_a_base, factx->size_vkq_acc, splits_per_kv, scales, DV);
        } else {
            fa_hvx_merge_and_store_row_f16(out_ptr, spad_a_base, factx->size_vkq_acc, splits_per_kv, scales, DV);
        }

        const dma_addr_t dst_addr = dst->data + q_head * dst->nb[1];
        dma_queue_push(dma_q, dma_make_data(dst_addr, out_ptr), row_bytes, row_bytes, row_bytes, 1);

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, q_head);

        if (++g == G) {
            g = 0;
            ++kv_local;
        }
    }

    dma_queue_flush(dma_q);
}

// ============================================================================
// HMX Phase args and thread logic
// ============================================================================

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  curr_k;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_k_int_args_t;

static __attribute__((noinline)) void fa_k_dequant_interleave_q8_0(
        __fp16 * restrict        vtcm_dst,
        const uint8_t * restrict src_q8,
        size_t                   row_byte_stride,
        uint32_t                 n_cols,
        uint32_t                 DK,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const uint32_t       n_k_tiles   = DK >> 5;
    const uint32_t       n_groups    = DK >> 7;
    const HVX_Vector     v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector     v_scat_step = Q6_V_vsplat_R(4);
    const HVX_VectorPred q32         = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64         = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96         = Q6_Q_vsetq_R(96);
    const size_t         pair_region = (size_t) (2u * HMX_FP16_TILE_SIZE - 1u);
    const size_t         dst_step    = 2u * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector     vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t   ct       = r >> 5;
        const uint32_t   local_r  = r & 31u;
        const bool       r0_valid = r < n_cols;
        const bool       r1_valid = (r + 1u) < end_row && (r + 1u) < n_cols;
        const HVX_Vector v_off0   = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4u)));
        const HVX_Vector v_off1   = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        __fp16 *         tb       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;
        const uint8_t *  s0       = r0_valid ? (src_q8 + (size_t) r * row_byte_stride) : NULL;
        const uint8_t *  s1       = r1_valid ? (src_q8 + (size_t) (r + 1u) * row_byte_stride) : NULL;

        for (uint32_t g = 0u; g < n_groups; ++g) {
            HVX_Vector a0 = vzero, a1 = vzero;
            if (s0) {
                const uint8_t *      p0 = s0 + (size_t) g * 4u * sizeof(block_q8_0);
                const HVX_VectorPair pa = hvx_dequant_q8_0_x4_f16(*(const HVX_UVector *) p0, *(const HVX_UVector *) (p0 + VLEN), q32, q64, q96);
                a0 = Q6_V_lo_W(pa);
                a1 = Q6_V_hi_W(pa);
            }
            HVX_Vector b0 = vzero, b1 = vzero;
            if (s1) {
                const uint8_t *      p1 = s1 + (size_t) g * 4u * sizeof(block_q8_0);
                const HVX_VectorPair pb = hvx_dequant_q8_0_x4_f16(*(const HVX_UVector *) p1, *(const HVX_UVector *) (p1 + VLEN), q32, q64, q96);
                b0 = Q6_V_lo_W(pb);
                b1 = Q6_V_hi_W(pb);
            }
            Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off0, a0);
            Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off1, b0);
            Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off0, a1);
            Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off1, b1);
            tb += 2u * dst_step;
        }
    }
    hvx_gather_sync(vtcm_dst);
}

static void fa_k_interleave_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;

    if (start >= total_rows) {
        return;
    }

    const uint32_t end_valid = (uint32_t) hex_smin(start + rows_per_t, total_rows);
    const uint32_t end_tiled = (uint32_t) hex_smin(start + rows_per_t, hex_align_up(total_rows, HMX_FP16_TILE_N_ROWS));

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (factx->k->type == HTP_TYPE_Q8_0) {
        if ((factx->DK & 127u) == 0u && factx->DK == factx->DK_pad) {
            fa_k_dequant_interleave_q8_0(factx->vtcm_k_tiles[args->buf_idx], (const uint8_t *) args->curr_k,
                                         args->src_stride * sizeof(__fp16), total_rows, factx->DK, start, end_tiled);
        } else {
            for (uint32_t r = start; r < end_valid; ++r) {
                __fp16 * row_k = (__fp16 *)((char *)args->curr_k + r * args->src_stride * sizeof(__fp16));
                hvx_dequantize_row_flat_q8_0_f16(row_k, row_k, factx->DK);
            }
            hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k, total_rows, factx->DK_pad,
                                         args->src_stride, start, end_tiled);
        }
    } else {
        hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k, total_rows, factx->DK_pad,
                                     args->src_stride, start, end_tiled);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_w8a8_k_prep_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows  = args->kv_rows;
    const uint32_t n_col_tiles = hmx_ceil_div(total_rows, HMX_W8A8_TILE_N_COLS);
    const uint32_t tiles_per_t = hmx_ceil_div(n_col_tiles, n);
    const uint32_t ct_start    = i * tiles_per_t;
    const uint32_t ct_end      = (uint32_t) hex_smin(ct_start + tiles_per_t, n_col_tiles);

    if (ct_start >= n_col_tiles) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + ct_start * HMX_W8A8_TILE_N_COLS));

    const uint32_t n_dot   = factx->DK / 32;
    const size_t   buf_idx = args->buf_idx;

    for (uint32_t ct = ct_start; ct < ct_end; ++ct) {
        const uint32_t valid_rows = (uint32_t) hex_smin(HMX_W8A8_TILE_N_COLS, total_rows - ct * HMX_W8A8_TILE_N_COLS);
        const uint8_t * k_raw     = (const uint8_t *) args->curr_k + (size_t) ct * HMX_W8A8_TILE_N_COLS * factx->k_raw_row_padded;
        uint8_t *       dst_wt    = (uint8_t *) factx->vtcm_k_tiles[buf_idx] + (size_t) ct * n_dot * HMX_W8A8_WT_TILE_SIZE;
        float *         dst_sc    = factx->vtcm_k_scales[buf_idx] + (size_t) ct * HMX_W8A8_TILE_N_COLS;
        HVX_Vector *    bias_out  = (HVX_Vector *) (factx->vtcm_k_bias[buf_idx] + (size_t) ct * 2 * HMX_W8A8_BIAS_BANK_SIZE);
        hmx_fa_w8a8_k_prep_tile(k_raw, dst_wt, dst_sc, bias_out, valid_rows, n_dot, factx->k_raw_row_padded);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + ct_start * HMX_W8A8_TILE_N_COLS));
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, uint32_t kv_rows, size_t src_stride, void * curr_k, uint32_t kv_start, size_t buf_idx) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    if (factx->is_w8a8) {
        const uint32_t n_col_tiles = hmx_ceil_div(kv_rows, HMX_W8A8_TILE_N_COLS);
        const uint32_t n           = (uint32_t) hex_smin(factx->n_hvx, n_col_tiles);
        fa_k_int_args_t args       = { factx, kv_rows, src_stride, curr_k, kv_start, 0, buf_idx };
        work_queue_run(wp, fa_w8a8_k_prep_thread, &args, n);
        return;
    }
    const uint32_t n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_ROWS);
    const uint32_t n           = (uint32_t) hex_smin(factx->n_hvx, n_col_tiles);
    const uint32_t rows_per_t  = hmx_ceil_div(n_col_tiles, n) * HMX_FP16_TILE_N_ROWS;
    fa_k_int_args_t args = { factx, kv_rows, src_stride, curr_k, kv_start, rows_per_t, buf_idx };
    work_queue_run(wp, fa_k_interleave_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  v_src;
    void *                  v_tiles_dst;
    size_t                  n_col_tiles;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_v_int_args_t;

static __attribute__((noinline)) void fa_v_dequant_interleave_q8_0(
        __fp16 * restrict        tiles_out,
        const uint8_t * restrict src_q8,
        size_t                   row_byte_stride,
        uint32_t                 n_rows,
        uint32_t                 DV,
        uint32_t                 n_row_tiles,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const uint32_t       n_groups    = DV >> 7;
    const size_t         tile_stride = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_VectorPred q32         = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64         = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96         = Q6_Q_vsetq_R(96);
    const HVX_Vector     vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const bool      r1_valid = (r + 1u) < end_row && (r + 1u) < n_rows;
        const uint32_t  r0       = r >> 5;
        const uint32_t  r1_half  = (r & 31u) >> 1;
        __fp16 *        tb       = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        const uint8_t * s0       = src_q8 + (size_t) r * row_byte_stride;
        const uint8_t * s1       = r1_valid ? (src_q8 + (size_t) (r + 1u) * row_byte_stride) : NULL;

        for (uint32_t g = 0u; g < n_groups; ++g) {
            const uint8_t *      p0 = s0 + (size_t) g * 4u * sizeof(block_q8_0);
            const HVX_VectorPair pa = hvx_dequant_q8_0_x4_f16(*(const HVX_UVector *) p0, *(const HVX_UVector *) (p0 + VLEN), q32, q64, q96);
            HVX_Vector           b0 = vzero, b1 = vzero;
            if (s1) {
                const uint8_t *      p1 = s1 + (size_t) g * 4u * sizeof(block_q8_0);
                const HVX_VectorPair pb = hvx_dequant_q8_0_x4_f16(*(const HVX_UVector *) p1, *(const HVX_UVector *) (p1 + VLEN), q32, q64, q96);
                b0 = Q6_V_lo_W(pb);
                b1 = Q6_V_hi_W(pb);
            }
            const HVX_VectorPair vp0 = Q6_W_vshuff_VVR(b0, Q6_V_lo_W(pa), -2);
            ((HVX_Vector *) (tb + 0u * tile_stride))[r1_half] = Q6_V_lo_W(vp0);
            ((HVX_Vector *) (tb + 1u * tile_stride))[r1_half] = Q6_V_hi_W(vp0);

            const HVX_VectorPair vp1 = Q6_W_vshuff_VVR(b1, Q6_V_hi_W(pa), -2);
            ((HVX_Vector *) (tb + 2u * tile_stride))[r1_half] = Q6_V_lo_W(vp1);
            ((HVX_Vector *) (tb + 3u * tile_stride))[r1_half] = Q6_V_hi_W(vp1);

            tb += 4u * tile_stride;
        }
    }
}

static void fa_v_interleave_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    __fp16 * v_tiles_dst = (__fp16 *) args->v_tiles_dst;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
    if (factx->v->type == HTP_TYPE_Q8_0) {
        if ((factx->DV & 127u) == 0u && factx->DV == factx->DV_pad) {
            fa_v_dequant_interleave_q8_0(v_tiles_dst, (const uint8_t *) args->v_src,
                                         args->src_stride * sizeof(__fp16), total_rows, factx->DV,
                                         (uint32_t) args->n_col_tiles, start, end);
        } else {
            for (uint32_t r = start; r < end; ++r) {
                __fp16 * row_v = (__fp16 *)((char *)args->v_src + r * args->src_stride * sizeof(__fp16));
                hvx_dequantize_row_flat_q8_0_f16(row_v, row_v, factx->DV);
            }
            hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, factx->DV_pad,
                                         args->src_stride, (uint32_t) args->n_col_tiles, start, end);
        }
    } else {
        hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, factx->DV_pad,
                                     args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_w8a8_v_prep_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t n_v_tiles   = factx->DV / HMX_W8A8_TILE_N_COLS;
    const uint32_t tiles_per_t = hmx_ceil_div(n_v_tiles, n);
    const uint32_t dv_start    = i * tiles_per_t;
    const uint32_t dv_end      = (uint32_t) hex_smin(dv_start + tiles_per_t, n_v_tiles);

    if (dv_start >= n_v_tiles) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + dv_start * HMX_W8A8_TILE_N_COLS));

    const uint32_t kv_rows     = args->kv_rows;
    const uint32_t n_col_tiles = hmx_ceil_div(kv_rows, HMX_W8A8_TILE_N_COLS);
    const size_t   buf_idx     = args->buf_idx;

    for (uint32_t dv_tile = dv_start; dv_tile < dv_end; ++dv_tile) {
        const uint8_t * v_base   = (const uint8_t *) args->v_src + (size_t) dv_tile * 34;
        uint8_t *       dst_wt   = (uint8_t *) args->v_tiles_dst + (size_t) dv_tile * n_col_tiles * HMX_W8A8_WT_TILE_SIZE;
        float *         dst_sc   = factx->vtcm_v_scales[buf_idx] + (size_t) dv_tile * HMX_W8A8_TILE_N_COLS;
        HVX_Vector *    bias_out = (HVX_Vector *) (factx->vtcm_v_bias[buf_idx] + (size_t) dv_tile * 2 * HMX_W8A8_BIAS_BANK_SIZE);
        hmx_fa_w8a8_v_prep_tile(v_base, dst_wt, dst_sc, bias_out, kv_rows, n_col_tiles, factx->v_raw_row_padded);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + dv_start * HMX_W8A8_TILE_N_COLS));
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  uint32_t                kv_rows,
                                  size_t                  src_stride,
                                  void *                  v_src,
                                  void *                  v_tiles_dst,
                                  size_t                  n_col_tiles,
                                  uint32_t                kv_start,
                                  size_t                  buf_idx) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    if (factx->is_w8a8) {
        const uint32_t n_v_tiles = factx->DV / HMX_W8A8_TILE_N_COLS;
        const uint32_t n         = (uint32_t) hex_smin(factx->n_hvx, n_v_tiles);
        fa_v_int_args_t args     = { factx, kv_rows, src_stride, v_src, v_tiles_dst, n_col_tiles, kv_start, 0, buf_idx };
        work_queue_run(wp, fa_w8a8_v_prep_thread, &args, n);
        return;
    }
    uint32_t n = 1;
    if (factx->n_hvx > 1 && kv_rows >= factx->n_hvx * 2) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    fa_v_int_args_t args = { factx, kv_rows, src_stride, v_src, v_tiles_dst, n_col_tiles, kv_start, rows_per_t, buf_idx };
    work_queue_run(wp, fa_v_interleave_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                q_start;
    size_t                  n_rows_g;
    size_t                  rows_per_t;
    size_t                  n_rows_q;
    bool                    q_transposed;
    atomic_uint             barrier;
} fa_q_load_args_t;

static void fa_q_load_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DK       = factx->DK;

    // Partition the padded Q rows (g_br) across threads.
    // Keep start/end even so r and r+1 are always in the same thread's range.
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    // Parallel initialization of per-block state
    {
        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t d_tile_bytes  = factx->d_tile_bytes;

        // Initialize vtcm_l_vec & vtcm_m_vec
        const size_t l_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        const size_t m_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t m_start       = i * m_bytes_per_t;
        const size_t m_end         = hex_smin(m_start + m_bytes_per_t, col_vec_bytes);

        if (l_start < col_vec_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
        }
        if (m_start < col_vec_bytes) {
            hvx_splat_f32_a((char *) factx->vtcm_m_vec + m_start, HTP_FA_M_INITIAL_VAL, (m_end - m_start) / sizeof(float));
        }

        // Zero vtcm_d_tiles[0] and the optional vtcm_d_tiles[1] in one pass; scatter only writes the diagonal.
        const size_t d_bytes_per_t = hex_align_up(d_tile_bytes / n, 128);
        const size_t d_start       = i * d_bytes_per_t;
        const size_t d_end         = hex_smin(d_start + d_bytes_per_t, d_tile_bytes);
        if (d_start < d_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_d_tiles[0] + d_start, 0, d_end - d_start);
        }
    }

    if (start < factx->g_br) {
        __fp16 *     q_tiles    = factx->vtcm_q_tiles;
        const size_t DK_pad     = factx->DK_pad;
        const size_t g_rows_end = hex_smin(end, n_rows_g);
        const uint32_t d_limit  = factx->is_q_fp32 ? DK / 32 : DK / 64;

        uint8_t * q_flat = (uint8_t *) factx->vtcm_q_dma;
        if (DK_pad != DK) {
            if (factx->is_q_fp32) {
                hmx_fa_q_prep_fp32_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
            } else {
                hmx_fa_q_prep_fp16_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
            }
        } else if (factx->is_q_fp32) {
            switch (d_limit) {
            case 2:  hmx_fa_q_prep_fp32_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
            case 4:  hmx_fa_q_prep_fp32_d4(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
            default: hmx_fa_q_prep_fp32(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
            }
        } else {
            switch (d_limit) {
            case 1:  hmx_fa_q_prep_fp16_d1(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
            case 2:  hmx_fa_q_prep_fp16_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
            default: hmx_fa_q_prep_fp16(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
            }
        }
    }

    // Synchronize threads before zeroing out vtcm_o_tiles[0] to prevent race condition
    if (n > 1) {
        atomic_fetch_sub(&args->barrier, 1);
        while (atomic_load(&args->barrier) > 0) {
            // spin wait
        }
    }

    // Zero out vtcm_o_tiles[0] as it was used as temp_q_vtcm
    {
        const size_t o_tile_bytes  = factx->o_tile_bytes;
        const size_t o_bytes_per_t = hex_align_up(o_tile_bytes / n, 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_tile_bytes);
        if (o_start < o_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_tiles[0] + o_start, 0, o_end - o_start);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_w8a8_q_prep_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g   = args->n_rows_g;
    const size_t G          = factx->G;
    const size_t DK         = factx->DK;
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    // Parallel initialization of per-block state
    {
        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t o_f32_bytes   = factx->o_f32_bytes;

        const size_t l_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        const size_t m_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t m_start       = i * m_bytes_per_t;
        const size_t m_end         = hex_smin(m_start + m_bytes_per_t, col_vec_bytes);

        if (l_start < col_vec_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
        }
        if (m_start < col_vec_bytes) {
            hvx_splat_f32_a((char *) factx->vtcm_m_vec + m_start, HTP_FA_M_INITIAL_VAL, (m_end - m_start) / sizeof(float));
        }

        const size_t o_bytes_per_t = hex_align_up(o_f32_bytes / n, 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_f32_bytes);
        if (o_start < o_f32_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_f32 + o_start, 0, o_end - o_start);
        }
    }

    if (start < factx->g_br) {
        const size_t    g_rows_end = hex_smin(end, n_rows_g);
        uint8_t *       q_tiles    = (uint8_t *) factx->vtcm_q_tiles;
        const uint8_t * q_flat     = (const uint8_t *) factx->vtcm_q_dma;
        if (factx->is_q_fp32) {
            hmx_fa_w8a8_q_prep_f32(q_tiles, factx->vtcm_q_scales, q_flat, start, end, g_rows_end,
                                   DK, G, args->n_rows_q, &factx->div_G, args->q_transposed, factx->scale_f32);
        } else {
            hmx_fa_w8a8_q_prep_f16(q_tiles, factx->vtcm_q_scales, q_flat, start, end, g_rows_end,
                                   DK, G, args->n_rows_q, &factx->div_G, args->q_transposed, factx->scale_f32);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_q_load(struct hmx_fa_context *   factx,
                            const struct htp_tensor * q,
                            uint32_t                  q_start,
                            size_t                    n_rows_g) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t n = 1;
    const size_t row_align = factx->is_w8a8 ? 4 : 2;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * row_align)) {
        n = factx->n_hvx;
    }
    size_t rows_per_t = hex_align_up(hmx_ceil_div(factx->g_br, n), row_align);
    const uint32_t n_rows_q = hex_smin(factx->Br, factx->neq1 - q_start);
    fa_q_load_args_t args;
    args.factx = factx;
    args.q_start = q_start;
    args.n_rows_g = n_rows_g;
    args.rows_per_t = rows_per_t;
    args.n_rows_q = n_rows_q;
    args.q_transposed = q->nb[1] < q->nb[2];
    atomic_init(&args.barrier, n);
    work_queue_run(wp, factx->is_w8a8 ? fa_w8a8_q_prep_thread : fa_q_load_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint8_t *               vtcm_dst;
    const __fp16 *          o_tile_src;
    uint32_t                q_start;
    uint32_t                kv_head;
    size_t                  row_off;
    size_t                  n_rows;
    size_t                  rows_per_t;
    size_t                  o_stride;
} fa_o_store_args_t;

static __attribute__((noinline)) void fa_o_norm_unpack_tile_f32(
        uint8_t * restrict      vtcm_dst,
        const __fp16 * restrict tile_r0,
        const float * restrict  inv_l1,
        size_t                  o_stride,
        size_t                  DV,
        size_t                  row_off,
        size_t                  r_begin,
        size_t                  r_end) {
    const size_t row_bytes = DV * sizeof(float);
    const size_t d_full    = DV / 32u;
    const size_t rem       = DV - d_full * 32u;

    #pragma clang loop unroll(disable)
    for (size_t r = r_begin; r < r_end; ++r) {
        const size_t     r1     = r & 31u;
        const size_t     rl     = r - row_off;
        float *          out    = (float *) (vtcm_dst + rl * row_bytes);
        const HVX_Vector v_inv  = hvx_vec_splat_f32(inv_l1[r1]);

        for (size_t d = 0u; d < d_full; ++d) {
            const HVX_Vector *   in_tile = (const HVX_Vector *) (tile_r0 + d * o_stride);
            const HVX_VectorPair vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 >> 1]);
            const HVX_Vector     vd      = ((r1 & 1u) == 0u) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            *(HVX_UVector *) (out + d * 32u) = HVX_OP_MUL_F32(vd, v_inv);
        }
        if (rem) {
            const HVX_Vector *   in_tile = (const HVX_Vector *) (tile_r0 + d_full * o_stride);
            const HVX_VectorPair vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 >> 1]);
            const HVX_Vector     vd      = ((r1 & 1u) == 0u) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            hvx_vec_store_u((void *) (out + d_full * 32u), rem * sizeof(float), HVX_OP_MUL_F32(vd, v_inv));
        }
    }
}

static void fa_o_store_thread_f32(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows     = args->n_rows;
    const size_t G          = factx->G;
    const size_t DV         = factx->DV;
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows);

    if (start >= n_rows) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + args->row_off + start));

    const size_t r_start = args->row_off + start;
    const size_t r_end   = args->row_off + end;
    float        inv_l1[32] __attribute__((aligned(128)));

    for (size_t r = r_start; r < r_end; ) {
        const size_t         r0      = r >> 5;
        const size_t         r_t_end = hex_smin((r0 + 1u) << 5, r_end);
        const HVX_Vector     v_l     = factx->vtcm_l_vec[r0];
        const HVX_VectorPred q_nz    = Q6_Q_vcmp_gt_VsfVsf(v_l, Q6_V_vzero());
        *(HVX_Vector *) inv_l1       = Q6_V_vmux_QVV(q_nz, hvx_vec_inverse_f32(v_l), Q6_V_vzero());
        fa_o_norm_unpack_tile_f32(args->vtcm_dst, args->o_tile_src + r0 * HMX_FP16_TILE_N_ELMS,
                                  inv_l1, args->o_stride, DV, args->row_off, r, r_t_end);
        r = r_t_end;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + args->row_off + start));
}

static __attribute__((noinline)) void fa_o_norm_unpack_tile_f16(
        uint8_t * restrict       vtcm_dst,
        const __fp16 * restrict  tile_r0,
        const uint32_t *         inv_pairs,
        size_t                   o_stride,
        size_t                   DV,
        size_t                   row_off,
        size_t                   r_begin,
        size_t                   r_end) {
    const size_t row_bytes = DV * sizeof(__fp16);
    const size_t d_full    = (DV / 64u) * 2u;
    const size_t rem       = DV - (d_full * 32u);

    #pragma clang loop unroll(disable)
    for (size_t r = r_begin; r < r_end; ) {
        if ((r & 1u) == 0u && (r + 1u) < r_end) {
            const size_t     r1_half = (r & 31u) >> 1;
            const uint32_t   inv01   = inv_pairs[r1_half];
            const HVX_Vector v_inv0  = Q6_Vh_vsplat_R(inv01 & 0xFFFFu);
            const HVX_Vector v_inv1  = Q6_Vh_vsplat_R(inv01 >> 16);
            const size_t     rl      = r - row_off;
            __fp16 *         out0    = (__fp16 *) (vtcm_dst + rl * row_bytes);
            __fp16 *         out1    = (__fp16 *) (vtcm_dst + (rl + 1u) * row_bytes);

            for (size_t d = 0u; d < d_full; d += 2u) {
                const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + d * o_stride);
                const HVX_Vector *   in_tile1 = (const HVX_Vector *) (tile_r0 + (d + 1u) * o_stride);
                const HVX_VectorPair vp       = Q6_W_vdeal_VVR(in_tile1[r1_half], in_tile0[r1_half], -2);
                *(HVX_UVector *) (out0 + d * 32u) = fa_mul_f16_f16(Q6_V_lo_W(vp), v_inv0);
                *(HVX_UVector *) (out1 + d * 32u) = fa_mul_f16_f16(Q6_V_hi_W(vp), v_inv1);
            }
            if (rem) {
                const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + d_full * o_stride);
                const HVX_Vector     v_hi     = (rem > 32u) ? ((const HVX_Vector *) (tile_r0 + (d_full + 1u) * o_stride))[r1_half] : Q6_V_vzero();
                const HVX_VectorPair vp       = Q6_W_vdeal_VVR(v_hi, in_tile0[r1_half], -2);
                hvx_vec_store_u((void *) (out0 + d_full * 32u), rem * sizeof(__fp16), fa_mul_f16_f16(Q6_V_lo_W(vp), v_inv0));
                hvx_vec_store_u((void *) (out1 + d_full * 32u), rem * sizeof(__fp16), fa_mul_f16_f16(Q6_V_hi_W(vp), v_inv1));
            }
            r += 2u;
        } else {
            const size_t     r1      = r & 31u;
            const size_t     r1_half = r1 >> 1;
            const uint32_t   inv01   = inv_pairs[r1_half];
            const HVX_Vector v_inv   = Q6_Vh_vsplat_R(((r1 & 1u) == 0u) ? (inv01 & 0xFFFFu) : (inv01 >> 16));
            const size_t     rl      = r - row_off;
            __fp16 *         out     = (__fp16 *) (vtcm_dst + rl * row_bytes);

            for (size_t d = 0u; d < d_full; d += 2u) {
                const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + d * o_stride);
                const HVX_Vector *   in_tile1 = (const HVX_Vector *) (tile_r0 + (d + 1u) * o_stride);
                const HVX_VectorPair vp       = Q6_W_vdeal_VVR(in_tile1[r1_half], in_tile0[r1_half], -2);
                const HVX_Vector     vd       = ((r1 & 1u) == 0u) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
                *(HVX_UVector *) (out + d * 32u) = fa_mul_f16_f16(vd, v_inv);
            }
            if (rem) {
                const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + d_full * o_stride);
                const HVX_Vector     v_hi     = (rem > 32u) ? ((const HVX_Vector *) (tile_r0 + (d_full + 1u) * o_stride))[r1_half] : Q6_V_vzero();
                const HVX_VectorPair vp       = Q6_W_vdeal_VVR(v_hi, in_tile0[r1_half], -2);
                const HVX_Vector     vd       = ((r1 & 1u) == 0u) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
                hvx_vec_store_u((void *) (out + d_full * 32u), rem * sizeof(__fp16), fa_mul_f16_f16(vd, v_inv));
            }
            r += 1u;
        }
    }
}

static void fa_o_store_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows     = args->n_rows;
    const size_t rows_per_t = args->rows_per_t;
    const size_t G          = factx->G;
    const size_t DV         = factx->DV;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows);

    if (start >= n_rows) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + args->row_off + start));

    const size_t r_start = args->row_off + start;
    const size_t r_end   = args->row_off + end;
    uint32_t     inv_pairs[32] __attribute__((aligned(128)));

    for (size_t r = r_start; r < r_end; ) {
        const size_t         r0      = r >> 5;
        const size_t         r_t_end = hex_smin((r0 + 1u) << 5, r_end);
        const HVX_Vector     v_l     = factx->vtcm_l_vec[r0];
        const HVX_VectorPred q_nz    = Q6_Q_vcmp_gt_VsfVsf(v_l, Q6_V_vzero());
        const HVX_Vector     inv_sf  = Q6_V_vmux_QVV(q_nz, hvx_vec_inverse_f32(v_l), Q6_V_vzero());
        *(HVX_Vector *) inv_pairs    = hvx_vec_f32_to_f16(inv_sf, inv_sf);
        fa_o_norm_unpack_tile_f16(args->vtcm_dst, args->o_tile_src + r0 * HMX_FP16_TILE_N_ELMS,
                                  inv_pairs, args->o_stride, DV, args->row_off, r, r_t_end);
        r = r_t_end;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + args->row_off + start));
}

// Push [row_off, row_off + n_rows) from vtcm_src to dst->data via bypass DMA.
// Always leaves exactly 1 pending DMA descriptor on dma_q.
static void fa_push_o_dma(dma_queue *                   dma_q,
                          const struct htp_tensor *     dst,
                          const uint8_t *               vtcm_src,
                          size_t                        vtcm_row_stride,
                          size_t                        row_bytes,
                          uint32_t                      q_start,
                          uint32_t                      kv_head,
                          uint32_t                      ib3,
                          uint32_t                      G,
                          const struct fastdiv_values * div_G,
                          size_t                        row_off,
                          size_t                        n_rows) {
    const dma_addr_t dst_base = dst->data + ib3 * dst->nb[3] + (kv_head * G) * dst->nb[1];

    if (G == 1) {
        const dma_addr_t d = dst_base + (q_start + row_off) * dst->nb[2];
        dma_queue_push(dma_q, dma_make_data(d, vtcm_src), dst->nb[2], vtcm_row_stride, row_bytes, n_rows);
        return;
    }

    const size_t q0 = fastdiv(row_off, div_G);
    const size_t h0 = fastmodulo(row_off, G, div_G);
    if (h0 == 0 && (n_rows % G) == 0 && dst->nb[1] == row_bytes && vtcm_row_stride == row_bytes) {
        const size_t     n_q     = n_rows / G;
        const size_t     g_bytes = (size_t) G * row_bytes;
        const dma_addr_t d       = dst_base + (q_start + q0) * dst->nb[2];
        dma_queue_push(dma_q, dma_make_data(d, vtcm_src), dst->nb[2], g_bytes, g_bytes, n_q);
        return;
    }

    size_t q_idx = q0;
    size_t h_idx = h0;
    size_t done  = 0;
    while (done < n_rows) {
        const size_t     cnt = hex_smin(G - h_idx, n_rows - done);
        const dma_addr_t d   = dst_base + h_idx * dst->nb[1] + (q_start + q_idx) * dst->nb[2];
        const uint8_t *  s   = vtcm_src + done * vtcm_row_stride;
        if (!dma_queue_push(dma_q, dma_make_data(d, s), dst->nb[1], vtcm_row_stride, row_bytes, cnt)) {
            dma_queue_pop(dma_q);
            dma_queue_push(dma_q, dma_make_data(d, s), dst->nb[1], vtcm_row_stride, row_bytes, cnt);
        }
        done  += cnt;
        h_idx  = 0;
        q_idx += 1;
    }
    while (dma_queue_depth(dma_q) > 1) {
        dma_queue_pop(dma_q);
    }
}

static void fa_phase_o_store(struct hmx_fa_context *   factx,
                             dma_queue *               dma_q,
                             const struct htp_tensor * dst,
                             const __fp16 *            o_tile_src,
                             uint8_t *                 vtcm_dst,
                             uint32_t                  q_start,
                             uint32_t                  kv_head,
                             uint32_t                  ib3,
                             size_t                    n_rows_g,
                             size_t                    n_row_tiles_g_br) {
    work_queue_t      wp        = factx->octx->ctx->hvx_queue;
    const size_t      row_bytes = factx->DV * (factx->is_dst_fp32 ? sizeof(float) : sizeof(__fp16));
    const size_t      o_stride  = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    work_queue_func_t store_fn  = factx->is_dst_fp32 ? fa_o_store_thread_f32 : fa_o_store_thread_f16;

    size_t max_rows = factx->o_tile_bytes / row_bytes;
    if (max_rows >= factx->G && max_rows < n_rows_g) {
        max_rows = (max_rows / factx->G) * factx->G;
    }
    if (max_rows >= 2u && (max_rows & 1u) != 0u && max_rows < n_rows_g) {
        max_rows &= ~1u;
    }
    if (max_rows == 0) {
        max_rows = 1;
    }

    for (size_t row_off = 0; row_off < n_rows_g; row_off += max_rows) {
        if (row_off > 0) {
            dma_queue_pop(dma_q);
        }
        const size_t n_rows = hex_smin(max_rows, n_rows_g - row_off);
        uint32_t     n      = 1;
        if (factx->n_hvx > 1 && n_rows >= (size_t) (factx->n_hvx * 2)) {
            n = factx->n_hvx;
        }
        const size_t      rows_per_t = hex_align_up(hmx_ceil_div(n_rows, n), 2u);
        fa_o_store_args_t args       = { factx, vtcm_dst, o_tile_src, q_start, kv_head, row_off, n_rows, rows_per_t, o_stride };
        work_queue_run(wp, store_fn, &args, n);

        fa_push_o_dma(dma_q, dst, vtcm_dst, row_bytes, row_bytes,
                      q_start, kv_head, ib3, factx->G, &factx->div_G, row_off, n_rows);
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    size_t                    buf_idx;
    size_t                    kv_rows;
    size_t                    n_rows_g;
    size_t                    n_col_tiles;
    size_t                    n_tiles_per_bc;
    size_t                    n_row_tiles;
    size_t                    n_row_tiles_g_br;
    uint32_t                  Bc;
    uint32_t                  G;
    uint32_t                  kv_head;
    uint32_t                  kv_start;
    uint32_t                  q_start;
    uint32_t                  ib3;
    bool                      has_alibi;  // true when max_bias != 0 (need slope * mask + add)
    bool                      mask_is_binary; // true when mask only contains 0.0 and -inf
    __fp16 *                  slopes;
    const struct htp_tensor * mask;
    const __fp16 *            mask_vtcm;             // VTCM mask buffer base (NULL = DDR fallback)
    size_t                    mask_vtcm_row_stride;  // elements (__fp16) per row in VTCM mask buffer
    const uint32_t *          tile_cmask;
    const uint8_t *           bias_idx;              // indexed bias: I32 index rows of the current kv block (VTCM)
    struct fastdiv_values     thread_div;
} fa_softmax_args_t;

// Indexed bias for a softmax row pair.
// Each 64-wide kv chunk is gathered one active chunk ahead (<= 4 gathers per burst) to hide gather latency behind mask math.
// Rows r and r + 1 share one tile cmask (~0u means every chunk is active).
typedef struct {
    const uint8_t * row[2];  // (token, head) table rows in VTCM
    const uint8_t * idx[2];  // I32 bins of the token rows for the current kv block
    HVX_Vector *    dst[2];  // gathered rows, 1 vector per chunk (2 with an F32 table)
    uint32_t        mu;      // gather region size - 1
} fa_bias_pair_t;

static inline void fa_bias_row_ptrs(const struct hmx_fa_context * factx, const fa_softmax_args_t * args, uint32_t r,
                                    const uint8_t ** row, const uint8_t ** idx) {
    const uint32_t G  = args->G;
    const uint32_t tq = (G == 1) ? r : fastdiv(r, &factx->div_G);
    const uint32_t g  = r - tq * G;

    *row = factx->vtcm_bias_tab + (size_t) tq * factx->bias_tok_bytes + (size_t) g * factx->bias_row_bytes;
    *idx = args->bias_idx + (size_t) tq * factx->bias_idx_row_bytes;
}

// Rows r and r + 1; a row past n_rows_g reuses row r (its scores are all -inf, the bias is never kept).
static inline void fa_bias_pair_init(fa_bias_pair_t * bp, const struct hmx_fa_context * factx, const fa_softmax_args_t * args,
                                     uint32_t r, HVX_Vector * dst0, HVX_Vector * dst1) {
    const uint32_t r1 = (r + 1 < args->n_rows_g) ? r + 1 : r;
    fa_bias_row_ptrs(factx, args, r,  &bp->row[0], &bp->idx[0]);
    fa_bias_row_ptrs(factx, args, r1, &bp->row[1], &bp->idx[1]);
    bp->dst[0] = dst0;
    bp->dst[1] = dst1;
    bp->mu     = (uint32_t) factx->bias_row_bytes - 1;
}

// First active 64-wide chunk at or after ci, n_chunks if none. cmask has one bit per 32-wide column tile (the
// softmax skips a chunk when both of its tiles are masked out).
static inline size_t fa_bias_next_chunk(uint32_t cmask, size_t ci, size_t n_chunks) {
    if (cmask == ~0u) {
        return ci;
    }
    if (ci >= 16u) {
        return n_chunks;
    }
    const uint32_t act = ((cmask | (cmask >> 1)) & 0x55555555u) >> (2u * ci);
    return act ? ci + ((size_t) __builtin_ctz(act) >> 1) : n_chunks;
}

static inline void fa_bias_pair_issue(const fa_bias_pair_t * bp, size_t ci, const bool bias_f32) {
    for (int k = 0; k < 2; ++k) {
        const HVX_Vector * ix = (const HVX_Vector *) (bp->idx[k] + ci * 64 * sizeof(int32_t));
        if (bias_f32) {
            fa_bias_gather64_f32(bp->dst[k] + 2 * ci, bp->row[k], bp->mu, ix);
        } else {
            fa_bias_gather64_f16(bp->dst[k] + ci, bp->row[k], bp->mu, ix);
        }
    }
}

// Wait for chunk ci, then start the next active chunk (or chunk 0 of the next pair after the last chunk; only the
// W8A8 softmax chains pairs, and it runs without a tile cmask, so chunk 0 is active there).
static inline void fa_bias_pair_step(const fa_bias_pair_t * bp, const fa_bias_pair_t * next, size_t ci, size_t n_chunks,
                                     uint32_t cmask, const bool bias_f32) {
    hvx_gather_sync(bp->dst[1] + (bias_f32 ? 2 * ci : ci));
    const size_t cn = fa_bias_next_chunk(cmask, ci + 1, n_chunks);
    if (cn < n_chunks) {
        fa_bias_pair_issue(bp, cn, bias_f32);
    } else if (next) {
        fa_bias_pair_issue(next, 0, bias_f32);
    }
}

static __attribute__((noinline)) HVX_VectorPair fa_softmax_row_pair_s_max_mask_bin(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row0,
        const __fp16 * restrict mask_row1,
        HVX_Vector * restrict   my_row_buf0,
        HVX_Vector * restrict   my_row_buf1,
        uint32_t                r1,
        size_t                  kv_rows,
        uint32_t                cmask) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    HVX_Vector       v_s_rowmax0 = v_neg_inf;
    HVX_Vector       v_s_rowmax1 = v_neg_inf;
    const bool       same_mask   = (mask_row1 == mask_row0);

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + (r1 >> 1);
        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
        HVX_Vector     s0        = Q6_V_lo_W(vp_s_drow);
        HVX_Vector     s1        = Q6_V_hi_W(vp_s_drow);

        const size_t   ne          = hex_smin(kv_rows - c, 64);
        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
        HVX_Vector     v_mask0     = *(const HVX_Vector *) (mask_row0 + c);
        HVX_VectorPred q_keep0     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
        s0                         = Q6_V_vmux_QVV(q_keep0, s0, v_neg_inf);

        if (same_mask) {
            s1 = Q6_V_vmux_QVV(q_keep0, s1, v_neg_inf);
        } else if (mask_row1) {
            HVX_Vector     v_mask1 = *(const HVX_Vector *) (mask_row1 + c);
            HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);
            s1                     = Q6_V_vmux_QVV(q_keep1, s1, v_neg_inf);
        } else {
            s1 = v_neg_inf;
        }

        my_row_buf0[ci] = s0;
        my_row_buf1[ci] = s1;

        v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, s0);
        v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, s1);
    }

    return Q6_W_vcombine_VV(hvx_vec_reduce_max_f16(v_s_rowmax1), hvx_vec_reduce_max_f16(v_s_rowmax0));
}

static __attribute__((noinline)) HVX_VectorPair fa_softmax_row_pair_s_max_mask(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row0,
        const __fp16 * restrict mask_row1,
        HVX_Vector * restrict   my_row_buf0,
        HVX_Vector * restrict   my_row_buf1,
        uint32_t                r1,
        size_t                  kv_rows,
        uint32_t                cmask) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
    HVX_Vector       v_s_rowmax0 = v_neg_inf;
    HVX_Vector       v_s_rowmax1 = v_neg_inf;
    const bool       same_mask   = (mask_row1 == mask_row0);

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + (r1 >> 1);
        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
        HVX_Vector     s0        = Q6_V_lo_W(vp_s_drow);
        HVX_Vector     s1        = Q6_V_hi_W(vp_s_drow);

        const size_t   ne          = hex_smin(kv_rows - c, 64);
        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
        HVX_Vector     v_mask0     = *(const HVX_Vector *) (mask_row0 + c);
        HVX_VectorPred q_keep0     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
        HVX_Vector     v_m0_sc     = fa_mul_f16_f16(v_mask0, v_log2e);
        s0                         = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(s0, v_m0_sc), v_neg_inf);

        if (same_mask) {
            s1 = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(s1, v_m0_sc), v_neg_inf);
        } else if (mask_row1) {
            HVX_Vector     v_mask1 = *(const HVX_Vector *) (mask_row1 + c);
            HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);
            HVX_Vector     v_m1_sc = fa_mul_f16_f16(v_mask1, v_log2e);
            s1                     = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(s1, v_m1_sc), v_neg_inf);
        } else {
            s1 = v_neg_inf;
        }

        my_row_buf0[ci] = s0;
        my_row_buf1[ci] = s1;

        v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, s0);
        v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, s1);
    }

    return Q6_W_vcombine_VV(hvx_vec_reduce_max_f16(v_s_rowmax1), hvx_vec_reduce_max_f16(v_s_rowmax0));
}

// Add indexed bias after the mask keep predicate so a negative bias never masks a valid lane.
// Rows r and r + 1 have distinct bias rows even when sharing a mask row; first active chunk is already issued.
static inline __attribute__((always_inline)) HVX_VectorPair fa_softmax_row_pair_s_max_mask_bias_impl(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row0,
        const __fp16 * restrict mask_row1,
        HVX_Vector * restrict   my_row_buf0,
        HVX_Vector * restrict   my_row_buf1,
        uint32_t                r1,
        size_t                  kv_rows,
        uint32_t                cmask,
        const fa_bias_pair_t *  bp,
        const bool              bias_f32) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
    HVX_Vector       v_s_rowmax0 = v_neg_inf;
    HVX_Vector       v_s_rowmax1 = v_neg_inf;
    const bool       same_mask   = (mask_row1 == mask_row0);
    const size_t     n_chunks    = (kv_rows + 63u) >> 6;

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + (r1 >> 1);
        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
        HVX_Vector     s0        = Q6_V_lo_W(vp_s_drow);
        HVX_Vector     s1        = Q6_V_hi_W(vp_s_drow);

        const size_t   ne          = hex_smin(kv_rows - c, 64);
        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
        HVX_Vector     v_mask0     = *(const HVX_Vector *) (mask_row0 + c);
        HVX_VectorPred q_keep0     = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);

        fa_bias_pair_step(bp, NULL, ci, n_chunks, cmask, bias_f32);

        HVX_Vector v_m0_sc = fa_mul_f16_f16(hvx_vec_add_f16_f16(v_mask0, fa_bias_load(bp->dst[0], ci, bias_f32)), v_log2e);
        s0                 = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(s0, v_m0_sc), v_neg_inf);

        if (same_mask) {
            HVX_Vector v_m1_sc = fa_mul_f16_f16(hvx_vec_add_f16_f16(v_mask0, fa_bias_load(bp->dst[1], ci, bias_f32)), v_log2e);
            s1                 = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(s1, v_m1_sc), v_neg_inf);
        } else if (mask_row1) {
            HVX_Vector     v_mask1 = *(const HVX_Vector *) (mask_row1 + c);
            HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);
            HVX_Vector     v_m1_sc = fa_mul_f16_f16(hvx_vec_add_f16_f16(v_mask1, fa_bias_load(bp->dst[1], ci, bias_f32)), v_log2e);
            s1                     = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(s1, v_m1_sc), v_neg_inf);
        } else {
            s1 = v_neg_inf;
        }

        my_row_buf0[ci] = s0;
        my_row_buf1[ci] = s1;

        v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, s0);
        v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, s1);
    }

    return Q6_W_vcombine_VV(hvx_vec_reduce_max_f16(v_s_rowmax1), hvx_vec_reduce_max_f16(v_s_rowmax0));
}

static __attribute__((noinline)) HVX_VectorPair fa_softmax_row_pair_s_max_mask_bias_f16(
        const __fp16 * restrict s_ld_base, const __fp16 * restrict mask_row0, const __fp16 * restrict mask_row1,
        HVX_Vector * restrict my_row_buf0, HVX_Vector * restrict my_row_buf1, uint32_t r1, size_t kv_rows, uint32_t cmask,
        const fa_bias_pair_t * bp) {
    return fa_softmax_row_pair_s_max_mask_bias_impl(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows,
                                                    cmask, bp, false);
}

static __attribute__((noinline)) HVX_VectorPair fa_softmax_row_pair_s_max_mask_bias_f32(
        const __fp16 * restrict s_ld_base, const __fp16 * restrict mask_row0, const __fp16 * restrict mask_row1,
        HVX_Vector * restrict my_row_buf0, HVX_Vector * restrict my_row_buf1, uint32_t r1, size_t kv_rows, uint32_t cmask,
        const fa_bias_pair_t * bp) {
    return fa_softmax_row_pair_s_max_mask_bias_impl(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows,
                                                    cmask, bp, true);
}

static __attribute__((noinline)) HVX_VectorPair fa_softmax_row_pair_exp_sum(
        const HVX_Vector * restrict my_row_buf0,
        const HVX_Vector * restrict my_row_buf1,
        __fp16 * restrict           p_st_base,
        uint32_t                    r1,
        size_t                      kv_rows,
        uint32_t                    cmask,
        HVX_Vector                  v_dup_m0,
        HVX_Vector                  v_dup_m1) {
    HVX_Vector v_p_rowsum0 = Q6_V_vzero();
    HVX_Vector v_p_rowsum1 = Q6_V_vzero();

    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        HVX_Vector v_s_minus_m0 = Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci], v_dup_m0);
        HVX_Vector v_s_minus_m1 = Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci], v_dup_m1);

        HVX_Vector v_p_row0_hf  = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m0));
        HVX_Vector v_p_row1_hf  = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m1));
        __fp16 *     out_dtile  = p_st_base + ci * HMX_FP16_TILE_N_ELMS * 2;
        HVX_Vector * pv_p_out0  = ((HVX_Vector *) out_dtile) + (r1 >> 1);
        HVX_Vector * pv_p_out1  = pv_p_out0 + 16;

        HVX_VectorPair vp_p_dual = Q6_W_vshuff_VVR(v_p_row1_hf, v_p_row0_hf, -2);
        *pv_p_out0               = Q6_V_lo_W(vp_p_dual);
        *pv_p_out1               = Q6_V_hi_W(vp_p_dual);

        HVX_VectorPair vp_p0 = hvx_vec_f16_to_f32_shuff(v_p_row0_hf);
        HVX_VectorPair vp_p1 = hvx_vec_f16_to_f32_shuff(v_p_row1_hf);

        v_p_rowsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p0), Q6_V_hi_W(vp_p0)));
        v_p_rowsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p1), Q6_V_hi_W(vp_p1)));
    }

    HVX_Vector rowsum0_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum0));
    HVX_Vector rowsum1_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum1));
    return Q6_W_vcombine_VV(hvx_vec_f32_to_f16(rowsum1_sf, rowsum1_sf),
                            hvx_vec_f32_to_f16(rowsum0_sf, rowsum0_sf));
}

static __attribute__((noinline)) void fa_softmax_write_d_identity(
        __fp16 * restrict d_tiles_out,
        size_t            t0,
        size_t            t1,
        size_t            n_row_tiles) {
    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_m    = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    const HVX_Vector     v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    if (t0 < n_row_tiles) {
        Q6_vscatter_QRMVhV(q_32_m, (size_t) (d_tiles_out + t0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, v_one_f16);
    }
    if (t1 < n_row_tiles) {
        Q6_vscatter_QRMVhV(q_32_m, (size_t) (d_tiles_out + t1 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, v_one_f16);
    }
}

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_s_max_bin(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row,
        HVX_Vector * restrict   rb0,
        HVX_Vector * restrict   rb1,
        HVX_Vector * restrict   rb2,
        HVX_Vector * restrict   rb3,
        uint32_t                r1_half,
        size_t                  kv_rows,
        uint32_t                cmask) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    HVX_Vector       vmax0       = v_neg_inf;
    HVX_Vector       vmax1       = v_neg_inf;
    HVX_Vector       vmax2       = v_neg_inf;
    HVX_Vector       vmax3       = v_neg_inf;

    #pragma clang loop unroll(disable)
    for (size_t c = 0u; c < kv_rows; c += 64u) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *       in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector *   pv_in0   = ((const HVX_Vector *) in_dtile) + r1_half;
        const HVX_Vector *   pv_in1   = pv_in0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vdeal_VVR(pv_in1[0], pv_in0[0], -2);
        const HVX_VectorPair vp23 = Q6_W_vdeal_VVR(pv_in1[1], pv_in0[1], -2);

        const uint32_t       rem_bytes = (uint32_t) hex_smin(kv_rows - c, 64u) * (uint32_t) sizeof(__fp16);
        const HVX_Vector     v_mask    = *(const HVX_Vector *) (mask_row + c);
        const HVX_VectorPred q_keep    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold), Q6_Q_vsetq2_R(rem_bytes));

        const HVX_Vector s0 = Q6_V_vmux_QVV(q_keep, Q6_V_lo_W(vp01), v_neg_inf);
        const HVX_Vector s1 = Q6_V_vmux_QVV(q_keep, Q6_V_hi_W(vp01), v_neg_inf);
        const HVX_Vector s2 = Q6_V_vmux_QVV(q_keep, Q6_V_lo_W(vp23), v_neg_inf);
        const HVX_Vector s3 = Q6_V_vmux_QVV(q_keep, Q6_V_hi_W(vp23), v_neg_inf);

        rb0[ci] = s0;
        rb1[ci] = s1;
        rb2[ci] = s2;
        rb3[ci] = s3;

        vmax0 = Q6_Vhf_vmax_VhfVhf(vmax0, s0);
        vmax1 = Q6_Vhf_vmax_VhfVhf(vmax1, s1);
        vmax2 = Q6_Vhf_vmax_VhfVhf(vmax2, s2);
        vmax3 = Q6_Vhf_vmax_VhfVhf(vmax3, s3);
    }

    // 4-way FP16 max reduction: halfwords 0..3 hold row maxima 0..3.
    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vmax1, vmax0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vmax3, vmax2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));
    return m4;
}

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_s_max_add(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row,
        HVX_Vector * restrict   rb0,
        HVX_Vector * restrict   rb1,
        HVX_Vector * restrict   rb2,
        HVX_Vector * restrict   rb3,
        uint32_t                r1_half,
        size_t                  kv_rows,
        uint32_t                cmask) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    const HVX_Vector v_log2e     = hvx_vec_splat_f16(EXP_LOG2E_F);
    HVX_Vector       vmax0       = v_neg_inf;
    HVX_Vector       vmax1       = v_neg_inf;
    HVX_Vector       vmax2       = v_neg_inf;
    HVX_Vector       vmax3       = v_neg_inf;

    #pragma clang loop unroll(disable)
    for (size_t c = 0u; c < kv_rows; c += 64u) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *       in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector *   pv_in0   = ((const HVX_Vector *) in_dtile) + r1_half;
        const HVX_Vector *   pv_in1   = pv_in0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vdeal_VVR(pv_in1[0], pv_in0[0], -2);
        const HVX_VectorPair vp23 = Q6_W_vdeal_VVR(pv_in1[1], pv_in0[1], -2);

        const uint32_t       rem_bytes = (uint32_t) hex_smin(kv_rows - c, 64u) * (uint32_t) sizeof(__fp16);
        const HVX_Vector     v_mask    = *(const HVX_Vector *) (mask_row + c);
        const HVX_VectorPred q_keep    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold), Q6_Q_vsetq2_R(rem_bytes));
        const HVX_Vector     v_m_sc    = fa_mul_f16_f16(v_mask, v_log2e);

        const HVX_Vector s0 = Q6_V_vmux_QVV(q_keep, hvx_vec_add_f16_f16(Q6_V_lo_W(vp01), v_m_sc), v_neg_inf);
        const HVX_Vector s1 = Q6_V_vmux_QVV(q_keep, hvx_vec_add_f16_f16(Q6_V_hi_W(vp01), v_m_sc), v_neg_inf);
        const HVX_Vector s2 = Q6_V_vmux_QVV(q_keep, hvx_vec_add_f16_f16(Q6_V_lo_W(vp23), v_m_sc), v_neg_inf);
        const HVX_Vector s3 = Q6_V_vmux_QVV(q_keep, hvx_vec_add_f16_f16(Q6_V_hi_W(vp23), v_m_sc), v_neg_inf);

        rb0[ci] = s0;
        rb1[ci] = s1;
        rb2[ci] = s2;
        rb3[ci] = s3;

        vmax0 = Q6_Vhf_vmax_VhfVhf(vmax0, s0);
        vmax1 = Q6_Vhf_vmax_VhfVhf(vmax1, s1);
        vmax2 = Q6_Vhf_vmax_VhfVhf(vmax2, s2);
        vmax3 = Q6_Vhf_vmax_VhfVhf(vmax3, s3);
    }

    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vmax1, vmax0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vmax3, vmax2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));
    return m4;
}

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_exp_sum(
        const HVX_Vector * restrict rb0,
        const HVX_Vector * restrict rb1,
        const HVX_Vector * restrict rb2,
        const HVX_Vector * restrict rb3,
        __fp16 * restrict           p_st_base,
        uint32_t                    r1_half,
        size_t                      kv_rows,
        uint32_t                    cmask,
        HVX_Vector                  m4_new_hf) {
    const HVX_Vector vm0   = hvx_vec_repl_f16(m4_new_hf);
    const HVX_Vector vm1   = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 2));
    const HVX_Vector vm2   = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 4));
    const HVX_Vector vm3   = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 6));
    const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);

    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();
    HVX_Vector sum2 = Q6_V_vzero();
    HVX_Vector sum3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (size_t c = 0u; c < kv_rows; c += 64u) {
        const size_t ci = c >> 6;
        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const HVX_Vector p0 = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb0[ci], vm0)));
        const HVX_Vector p1 = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb1[ci], vm1)));
        const HVX_Vector p2 = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb2[ci], vm2)));
        const HVX_Vector p3 = fa_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb3[ci], vm3)));

        __fp16 *     out_dtile = p_st_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1_half;
        HVX_Vector * pv_out1   = pv_out0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vshuff_VVR(p1, p0, -2);
        const HVX_VectorPair vp23 = Q6_W_vshuff_VVR(p3, p2, -2);
        pv_out0[0]                = Q6_V_lo_W(vp01);
        pv_out1[0]                = Q6_V_hi_W(vp01);
        pv_out0[1]                = Q6_V_lo_W(vp23);
        pv_out1[1]                = Q6_V_hi_W(vp23);

        const HVX_VectorPair sp0 = Q6_Wqf32_vmpy_VhfVhf(p0, v_one);
        const HVX_VectorPair sp1 = Q6_Wqf32_vmpy_VhfVhf(p1, v_one);
        const HVX_VectorPair sp2 = Q6_Wqf32_vmpy_VhfVhf(p2, v_one);
        const HVX_VectorPair sp3 = Q6_Wqf32_vmpy_VhfVhf(p3, v_one);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)));
        sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)));
        sum3 = Q6_Vqf32_vadd_Vqf32Vqf32(sum3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)));
    }

    HVX_Vector_x4 sums = {
        .v = {
            Q6_Vsf_equals_Vqf32(sum0),
            Q6_Vsf_equals_Vqf32(sum1),
            Q6_Vsf_equals_Vqf32(sum2),
            Q6_Vsf_equals_Vqf32(sum3),
        }
    };
    return hvx_vec_reduce_sum_f32x4(sums);
}

static __attribute__((noinline)) void fa_softmax_update_mld(
        HVX_Vector * restrict     vtcm_m_vec,
        HVX_Vector * restrict     vtcm_l_vec,
        __fp16 * restrict         d_tiles_out,
        const uint16_t * restrict m_new_l1,
        const float * restrict    rsum_l1,
        size_t                    r_vec_idx,
        size_t                    n_row_tiles) {
    const size_t         t0              = r_vec_idx * 2u;
    const size_t         t1              = t0 + 1u;
    const HVX_Vector     m_prev_v0       = vtcm_m_vec[t0];
    const HVX_Vector     m_prev_v1       = vtcm_m_vec[t1];
    const HVX_Vector     rowmax_acc_v    = *(const HVX_Vector *) m_new_l1;
    const HVX_VectorPair rowmax_acc_pair = hvx_vec_f16_to_f32(rowmax_acc_v);
    const HVX_Vector     v_m_curr0       = Q6_Vsf_vmax_VsfVsf(m_prev_v0, Q6_V_lo_W(rowmax_acc_pair));
    const HVX_Vector     v_m_curr1       = Q6_Vsf_vmax_VsfVsf(m_prev_v1, Q6_V_hi_W(rowmax_acc_pair));
    const HVX_Vector     v_m_diff0       = HVX_OP_SUB_F32(m_prev_v0, v_m_curr0);
    const HVX_Vector     v_m_diff1       = HVX_OP_SUB_F32(m_prev_v1, v_m_curr1);
    const HVX_Vector     exp_m_diff_f16  = fa_exp2_neg_f16(hvx_vec_f32_to_f16(v_m_diff0, v_m_diff1));
    const HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
    const HVX_Vector     l_prev_v0       = vtcm_l_vec[t0];
    const HVX_Vector     l_prev_v1       = vtcm_l_vec[t1];
    const HVX_Vector     v_l_curr0       = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v0, Q6_V_lo_W(exp_m_diff_pair)), *(const HVX_Vector *) &rsum_l1[0]);
    const HVX_Vector     v_l_curr1       = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v1, Q6_V_hi_W(exp_m_diff_pair)), *(const HVX_Vector *) &rsum_l1[32]);

    vtcm_m_vec[t0] = v_m_curr0;
    vtcm_m_vec[t1] = v_m_curr1;
    vtcm_l_vec[t0] = v_l_curr0;
    vtcm_l_vec[t1] = v_l_curr1;

    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_m    = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    if (t0 < n_row_tiles) {
        Q6_vscatter_QRMVhV(q_32_m, (size_t) (d_tiles_out + t0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, exp_m_diff_f16);
    }
    if (t1 < n_row_tiles) {
        const HVX_Vector v_content = Q6_V_vror_VR(exp_m_diff_f16, 64);
        Q6_vscatter_QRMVhV(q_32_m, (size_t) (d_tiles_out + t1 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
    }
}

static void fa_softmax_thread_mask_broadcast_g4(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g      = args->n_rows_g;
    const size_t kv_rows       = args->kv_rows;
    const size_t Bc            = args->Bc;
    const size_t G             = args->G;
    const size_t n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));

    HVX_Vector     rb_l1[4][4] __attribute__((aligned(128)));
    const bool     use_l1    = (Bc <= 256u);
    const size_t   rb_stride = factx->row_buf_stride;
    HVX_Vector *   rb_vtcm   = factx->vtcm_row_bufs + i * 4 * rb_stride;
    HVX_Vector *   rb0       = use_l1 ? rb_l1[0] : (rb_vtcm + 0 * rb_stride);
    HVX_Vector *   rb1       = use_l1 ? rb_l1[1] : (rb_vtcm + 1 * rb_stride);
    HVX_Vector *   rb2       = use_l1 ? rb_l1[2] : (rb_vtcm + 2 * rb_stride);
    HVX_Vector *   rb3       = use_l1 ? rb_l1[3] : (rb_vtcm + 3 * rb_stride);

    const uint32_t * tile_cmask  = args->tile_cmask;
    const size_t     n_col_tiles = (kv_rows + 31u) >> 5;
    const uint32_t   full_mask   = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    __fp16 * const   d_tiles_out = factx->vtcm_d_tiles[args->buf_idx];
    const bool       is_bin      = args->mask_is_binary;

    uint16_t m_new_l1[64]  __attribute__((aligned(128)));
    float    rsum_l1[64]   __attribute__((aligned(128)));

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        const size_t   t0     = r_vec_idx * 2u;
        const size_t   t1     = t0 + 1u;
        const uint32_t cmask0 = tile_cmask ? (tile_cmask[t0] & full_mask) : ~0u;
        const uint32_t cmask1 = tile_cmask ? ((t1 < args->n_row_tiles) ? (tile_cmask[t1] & full_mask) : 0u) : ~0u;

        if (cmask0 == 0u && cmask1 == 0u) {
            fa_softmax_write_d_identity(d_tiles_out, t0, t1, args->n_row_tiles);
            continue;
        }

        const HVX_Vector v_m_prev    = hvx_vec_f32_to_f16(factx->vtcm_m_vec[t0], factx->vtcm_m_vec[t1]);
        *(HVX_Vector *) m_new_l1     = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) &rsum_l1[0]  = Q6_V_vzero();
        *(HVX_Vector *) &rsum_l1[32] = Q6_V_vzero();

        for (uint32_t r_vec_off = 0u; r_vec_off < 64u; r_vec_off += 4u) {
            const uint32_t r = (uint32_t) (r_vec_idx * 64u) + r_vec_off;
            if (r >= n_rows_g) {
                break;
            }

            const uint32_t cmask = (r_vec_off < 32u) ? cmask0 : cmask1;
            if (cmask == 0u) {
                r_vec_off += 28u;
                continue;
            }

            const uint32_t r0        = r >> 5;
            const uint32_t r1_half   = (r & 31u) >> 1;
            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            const size_t   qi        = fastdiv(r, &factx->div_G);
            const __fp16 * mask_row  = args->mask_vtcm + qi * args->mask_vtcm_row_stride;

            const HVX_Vector m4_s_hf = is_bin
                ? fa_softmax_quad_s_max_bin(s_ld_base, mask_row, rb0, rb1, rb2, rb3, r1_half, kv_rows, cmask)
                : fa_softmax_quad_s_max_add(s_ld_base, mask_row, rb0, rb1, rb2, rb3, r1_half, kv_rows, cmask);
            const HVX_Vector m4_prev   = Q6_V_vror_VR(v_m_prev, r_vec_off * 2u);
            const HVX_Vector m4_new_hf = Q6_Vhf_vmax_VhfVhf(m4_prev, m4_s_hf);

            const uint32_t       m_off = r_vec_off * (uint32_t) sizeof(uint16_t);
            const HVX_VectorPred q_m   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(m_off)), Q6_Q_vsetq2_R(m_off + 8u));
            Q6_vmem_QRIV(q_m, m_new_l1, Q6_V_vlalign_VVR(m4_new_hf, m4_new_hf, m_off));

            const HVX_Vector     rsum4_sf = fa_softmax_quad_exp_sum(rb0, rb1, rb2, rb3, p_st_base, r1_half, kv_rows, cmask, m4_new_hf);
            const uint32_t       rsum_off = (r_vec_off & 31u) * (uint32_t) sizeof(float);
            const HVX_VectorPred q_rsum   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(rsum_off)), Q6_Q_vsetq2_R(rsum_off + 16u));
            Q6_vmem_QRIV(q_rsum, &rsum_l1[r_vec_off & ~31u], Q6_V_vlalign_VVR(rsum4_sf, rsum4_sf, rsum_off));
        }

        fa_softmax_update_mld(factx->vtcm_m_vec, factx->vtcm_l_vec, d_tiles_out, m_new_l1, rsum_l1, r_vec_idx, args->n_row_tiles);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));
}

static inline void fa_softmax_impl(
    const htp_thread_t * th, unsigned int n, unsigned int i, void * data,
    const bool has_mask,
    const bool mask_broadcast,
    const bool is_g1,
    const bool has_alibi,
    const bool has_softcap,
    const enum htp_fa_bias_mode bias_mode
) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g       = args->n_rows_g;
    const size_t kv_rows        = args->kv_rows;
    const size_t Bc             = args->Bc;
    const size_t G              = args->G;
    const size_t n_row_vec_cnt  = hmx_ceil_div(n_rows_g, 64);

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));

    // Per-thread row scratch: thread i uses bufs at offset i * 4 * stride
    const size_t     row_buf_stride = factx->row_buf_stride;
    HVX_Vector *     my_row_buf0    = factx->vtcm_row_bufs + i * 4 * row_buf_stride;
    HVX_Vector *     my_row_buf1    = my_row_buf0 + row_buf_stride;
    const uint32_t * tile_cmask     = args->tile_cmask;
    const size_t     n_col_tiles    = (kv_rows + 31u) >> 5;
    const uint32_t   full_mask      = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    __fp16 * const   d_tiles_out    = factx->vtcm_d_tiles[args->buf_idx];

    HVX_Vector * my_bias0 = NULL;
    HVX_Vector * my_bias1 = NULL;
    if (bias_mode) {
        my_bias0 = factx->vtcm_bias_rows + i * 2 * factx->bias_row_vecs;
        my_bias1 = my_bias0 + factx->bias_row_vecs;
    }
    const bool   bias_f32      = (bias_mode == HTP_FA_BIAS_F32);
    const size_t bias_n_chunks = hmx_ceil_div(kv_rows, 64);

    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        const size_t   t0     = r_vec_idx * 2u;
        const size_t   t1     = t0 + 1u;
        const uint32_t cmask0 = tile_cmask ? (tile_cmask[t0] & full_mask) : ~0u;
        const uint32_t cmask1 = tile_cmask ? ((t1 < args->n_row_tiles) ? (tile_cmask[t1] & full_mask) : 0u) : ~0u;

        if (cmask0 == 0u && cmask1 == 0u) {
            fa_softmax_write_d_identity(d_tiles_out, t0, t1, args->n_row_tiles);
            continue;
        }

        HVX_Vector rowmax_acc_v = v_neg_inf;
        HVX_Vector rowsum_acc_v = Q6_V_vzero();

        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            uint32_t r = r_vec_idx * 64 + r_vec_off;
            if (r >= hex_align_up(n_rows_g, 2)) {
                break;
            }

            const uint32_t cmask = (r_vec_off < 32u) ? cmask0 : cmask1;
            if (cmask == 0u) {
                r_vec_off += 30u;
                continue;
            }

            uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
            uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;

            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            // Indexed bias: start the first active chunk of this row pair now, the S decode hides its latency
            fa_bias_pair_t bp = { .mu = 0 };
            if (bias_mode) {
                fa_bias_pair_init(&bp, factx, args, r, my_bias0, my_bias1);
                fa_bias_pair_issue(&bp, fa_bias_next_chunk(cmask, 0, bias_n_chunks), bias_f32);
            }

            HVX_Vector v_s_rowmax0;
            HVX_Vector v_s_rowmax1;

            if (has_mask && !has_alibi && !has_softcap) {
                const __fp16 * mask_row0;
                const __fp16 * mask_row1 = NULL;
                if (mask_broadcast) {
                    const size_t qi0 = is_g1 ? r : fastdiv(r, &factx->div_G);
                    mask_row0 = args->mask_vtcm + qi0 * args->mask_vtcm_row_stride;
                    if (r + 1 < n_rows_g) {
                        const size_t qi1 = is_g1 ? (r + 1) : fastdiv(r + 1, &factx->div_G);
                        mask_row1 = args->mask_vtcm + qi1 * args->mask_vtcm_row_stride;
                    }
                } else {
                    mask_row0 = args->mask_vtcm + r * args->mask_vtcm_row_stride;
                    if (r + 1 < n_rows_g) {
                        mask_row1 = args->mask_vtcm + (r + 1) * args->mask_vtcm_row_stride;
                    }
                }
                HVX_VectorPair vp_smax;
                if (bias_mode) {
                    vp_smax = bias_f32
                        ? fa_softmax_row_pair_s_max_mask_bias_f32(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows, cmask, &bp)
                        : fa_softmax_row_pair_s_max_mask_bias_f16(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows, cmask, &bp);
                } else {
                    vp_smax = args->mask_is_binary
                        ? fa_softmax_row_pair_s_max_mask_bin(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows, cmask)
                        : fa_softmax_row_pair_s_max_mask(s_ld_base, mask_row0, mask_row1, my_row_buf0, my_row_buf1, r1, kv_rows, cmask);
                }
                v_s_rowmax0 = Q6_V_lo_W(vp_smax);
                v_s_rowmax1 = Q6_V_hi_W(vp_smax);
            } else {
                // Decode 2 rows from S tiles into per-thread row buffers
                if (has_softcap) {
                    const HVX_Vector v_cap = hvx_vec_splat_f16(factx->logit_softcap);
                    for (size_t c = 0; c < kv_rows; c += 64) {
                        size_t ci = c / 64;
                        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
                            continue;
                        }
                        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1 / 2;
                        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

                        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                        HVX_Vector     v_s_row0  = Q6_V_lo_W(vp_s_drow);
                        HVX_Vector     v_s_row1  = Q6_V_hi_W(vp_s_drow);

                        HVX_Vector t0   = hvx_vec_tanh_f16(v_s_row0);
                        my_row_buf0[ci] = hvx_vec_mul_f16_f16(t0, v_cap);

                        HVX_Vector t1   = hvx_vec_tanh_f16(v_s_row1);
                        my_row_buf1[ci] = hvx_vec_mul_f16_f16(t1, v_cap);
                    }
                } else {
                    for (size_t c = 0; c < kv_rows; c += 64) {
                        size_t ci = c / 64;
                        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
                            continue;
                        }
                        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                        const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1 / 2;
                        const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

                        HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                        my_row_buf0[ci]          = Q6_V_lo_W(vp_s_drow);
                        my_row_buf1[ci]          = Q6_V_hi_W(vp_s_drow);
                    }
                }

                // Apply mask & compute rowmax(S)
                HVX_Vector v_slope0 = Q6_V_vzero();
                HVX_Vector v_slope1 = Q6_V_vzero();
                if (has_alibi) {
                    const HVX_Vector v_slopes = hvx_vmem(args->slopes + r_vec_idx * 64);
                    v_slope0 = hvx_vec_repl_f16(Q6_V_vror_VR(v_slopes, r_vec_off * 2));
                    v_slope1 = (r + 1 < n_rows_g) ? hvx_vec_repl_f16(Q6_V_vror_VR(v_slopes, (r_vec_off + 1) * 2)) : Q6_V_vzero();
                }

                const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0

                v_s_rowmax0 = v_neg_inf;
                v_s_rowmax1 = v_neg_inf;
                if (has_mask) {
                    for (size_t c = 0; c < kv_rows; c += 64) {
                        size_t ci = c / 64;
                        if (cmask != ~0u && ((cmask >> (ci * 2u)) & 3u) == 0u) {
                            continue;
                        }
                        const size_t   ne          = hex_smin(kv_rows - c, 64);
                        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));

                        if (bias_mode) {
                            fa_bias_pair_step(&bp, NULL, ci, bias_n_chunks, cmask, bias_f32);
                        }

                        HVX_Vector v_mask0, v_mask1;

                        if (mask_broadcast) {
                            if (is_g1) {
                                const size_t qi0 = r + 0;
                                v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                                v_mask1 = v_neg_inf;
                                if (r + 1 < n_rows_g) {
                                    const size_t qi1 = r + 1;
                                    v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                                }
                            } else {
                                const size_t qi0 = fastdiv(r + 0, &factx->div_G);
                                v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                                v_mask1 = v_neg_inf;
                                if (r + 1 < n_rows_g) {
                                    const size_t qi1 = fastdiv(r + 1, &factx->div_G);
                                    if (qi1 == qi0) {
                                        v_mask1 = v_mask0;
                                    } else {
                                        v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                                    }
                                }
                            }
                        } else {
                            // Head-dependent mask: pre-interleaved per row r.
                            const size_t m0 = r + 0;
                            v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + m0 * args->mask_vtcm_row_stride + c);
                            v_mask1 = v_neg_inf;
                            if (r + 1 < n_rows_g) {
                                const size_t m1 = r + 1;
                                v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + m1 * args->mask_vtcm_row_stride + c);
                            }
                        }

                        HVX_VectorPred q_keep0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
                        HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);

                        // The indexed bias joins the mask after the keep predicate (a very negative bias never turns a
                        // valid position into -inf)
                        const HVX_Vector v_log2e = hvx_vec_splat_f16(EXP_LOG2E_F);
                        HVX_Vector v_mb0 = v_mask0;
                        HVX_Vector v_mb1 = v_mask1;
                        if (bias_mode) {
                            v_mb0 = hvx_vec_add_f16_f16(v_mask0, fa_bias_load(bp.dst[0], ci, bias_f32));
                            v_mb1 = hvx_vec_add_f16_f16(v_mask1, fa_bias_load(bp.dst[1], ci, bias_f32));
                        }
                        HVX_Vector v_mask0_scaled = hvx_vec_mul_f16_f16(v_mb0, v_log2e);
                        HVX_Vector v_mask1_scaled = hvx_vec_mul_f16_f16(v_mb1, v_log2e);

                        if (has_alibi) {
                            HVX_Vector v_sm0 = hvx_vec_mul_f16_f16(v_mask0_scaled, v_slope0);
                            HVX_Vector v_sm1 = hvx_vec_mul_f16_f16(v_mask1_scaled, v_slope1);
                            my_row_buf0[ci]  = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_sm0), v_neg_inf);
                            my_row_buf1[ci]  = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_sm1), v_neg_inf);
                        } else {
                            my_row_buf0[ci] = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_mask0_scaled), v_neg_inf);
                            my_row_buf1[ci] = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_mask1_scaled), v_neg_inf);
                        }

                        v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                        v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                    }
                } else {
                    for (size_t c = 0; c < kv_rows; c += 64) {
                        size_t         ci          = c / 64;
                        const size_t   ne          = hex_smin(kv_rows - c, 64);
                        HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                        if (ne < 64) {
                            my_row_buf0[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf0[ci], v_neg_inf);
                            my_row_buf1[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf1[ci], v_neg_inf);
                        }
                        v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                        v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                    }
                }

                v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
                v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);
            }

            HVX_Vector m_prev_src = factx->vtcm_m_vec[r_vec_idx * 2 + (r_vec_off >> 5)];
            uint32_t   m_lane     = r_vec_off & 31u;
            HVX_Vector v0         = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_src, m_lane * 4));
            HVX_Vector v1         = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_src, (m_lane + 1) * 4));
            HVX_Vector v_dup_m0   = Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(v0, v0), v_s_rowmax0);
            HVX_Vector v_dup_m1   = (r + 1 < n_rows_g) ? Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(v1, v1), v_s_rowmax1) : Q6_V_vzero();

            // Insert row r, r+1 rowmax into rowmax_acc_v
            {
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane0, v_dup_m0, rowmax_acc_v);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane1, v_dup_m1, rowmax_acc_v);
            }

            HVX_VectorPair vp_rsum = fa_softmax_row_pair_exp_sum(
                my_row_buf0, my_row_buf1, p_st_base, r1, kv_rows, cmask, v_dup_m0, v_dup_m1);
            {
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane0, Q6_V_lo_W(vp_rsum), rowsum_acc_v);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane1, Q6_V_hi_W(vp_rsum), rowsum_acc_v);
            }
        }

        HVX_Vector m_prev_v0 = factx->vtcm_m_vec[t0];
        HVX_Vector m_prev_v1 = factx->vtcm_m_vec[t1];

        // Inline fa_ml_update_and_build_d for this vector (lock-free and in parallel)
        HVX_VectorPair rowmax_acc_pair    = hvx_vec_f16_to_f32(rowmax_acc_v);
        HVX_Vector     v_rowmax_acc_f32_0 = Q6_V_lo_W(rowmax_acc_pair);
        HVX_Vector     v_rowmax_acc_f32_1 = Q6_V_hi_W(rowmax_acc_pair);

        HVX_Vector v_m_curr0 = Q6_Vsf_vmax_VsfVsf(m_prev_v0, v_rowmax_acc_f32_0);
        HVX_Vector v_m_curr1 = Q6_Vsf_vmax_VsfVsf(m_prev_v1, v_rowmax_acc_f32_1);

        HVX_Vector v_m_diff0 = HVX_OP_SUB_F32(m_prev_v0, v_m_curr0);
        HVX_Vector v_m_diff1 = HVX_OP_SUB_F32(m_prev_v1, v_m_curr1);

        HVX_Vector v_m_diff_f16   = hvx_vec_f32_to_f16(v_m_diff0, v_m_diff1);
        HVX_Vector exp_m_diff_f16 = fa_exp2_neg_f16(v_m_diff_f16);

        HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
        HVX_Vector exp_m_diff0 = Q6_V_lo_W(exp_m_diff_pair);
        HVX_Vector exp_m_diff1 = Q6_V_hi_W(exp_m_diff_pair);

        HVX_VectorPair rowsum_acc_pair = hvx_vec_f16_to_f32(rowsum_acc_v);
        HVX_Vector     v_rowsum_acc_f32_0 = Q6_V_lo_W(rowsum_acc_pair);
        HVX_Vector     v_rowsum_acc_f32_1 = Q6_V_hi_W(rowsum_acc_pair);

        HVX_Vector l_prev_v0 = factx->vtcm_l_vec[t0];
        HVX_Vector l_prev_v1 = factx->vtcm_l_vec[t1];
        HVX_Vector v_l_curr0 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v0, exp_m_diff0), v_rowsum_acc_f32_0);
        HVX_Vector v_l_curr1 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v1, exp_m_diff1), v_rowsum_acc_f32_1);

        factx->vtcm_m_vec[t0] = v_m_curr0;
        factx->vtcm_m_vec[t1] = v_m_curr1;
        factx->vtcm_l_vec[t0] = v_l_curr0;
        factx->vtcm_l_vec[t1] = v_l_curr1;

        // Build diagonal tile D = diag(exp(m_diff))
        const HVX_Vector     v_offsets    = *(const HVX_Vector *) d_tile_scatter_offsets;
        const HVX_VectorPred q_32_mask    = Q6_Q_vsetq_R(32 * sizeof(__fp16));
        HVX_Vector           v_exp_m_diff = exp_m_diff_f16;

        if (t0 < args->n_row_tiles) {
            const HVX_Vector v_content = v_exp_m_diff;
            __fp16 *         out_base  = d_tiles_out + t0 * HMX_FP16_TILE_N_ELMS;
            Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        }

        if (t1 < args->n_row_tiles) {
            const HVX_Vector v_content = Q6_V_vror_VR(v_exp_m_diff, 64);
            __fp16 *         out_base  = d_tiles_out + t1 * HMX_FP16_TILE_N_ELMS;
            Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));
}

static void fa_softmax_thread_nomask(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/false,
                    /*mask_broadcast=*/false,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false,
                    HTP_FA_BIAS_NONE);
}

static void fa_softmax_thread_mask_broadcast_g1(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/true,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false,
                    HTP_FA_BIAS_NONE);
}

static void fa_softmax_thread_mask_broadcast_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(th, n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false,
                    HTP_FA_BIAS_NONE);
}

static void fa_softmax_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const bool has_mask       = (args->mask != NULL);
    const bool mask_broadcast = factx->mask_broadcast;
    const bool is_g1          = (args->G == 1);
    const bool has_alibi      = args->has_alibi;
    const bool has_softcap    = factx->has_softcap;

    fa_softmax_impl(th, n, i, data, has_mask, mask_broadcast, is_g1, has_alibi, has_softcap, HTP_FA_BIAS_NONE);
}

// Indexed bias always comes with a broadcast mask; alibi/softcap/G stay runtime flags.
static void fa_softmax_thread_bias_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    fa_softmax_impl(th, n, i, data, true, true, args->G == 1, args->has_alibi, factx->has_softcap, HTP_FA_BIAS_F16);
}

static void fa_softmax_thread_bias_f32(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    fa_softmax_impl(th, n, i, data, true, true, args->G == 1, args->has_alibi, factx->has_softcap, HTP_FA_BIAS_F32);
}

static inline HVX_Vector hvx_fa_load_sinks(const float * sinks_data, size_t idx, size_t count) {
    const HVX_Vector * v_src    = (const HVX_Vector *) sinks_data + (idx >> 5);
    const size_t       lane_off = idx & 31;
    const size_t       byte_off = lane_off * sizeof(float);
    return (lane_off + count > 32)
        ? Q6_V_valign_VVR(v_src[1], v_src[0], byte_off)
        : Q6_V_vror_VR(v_src[0], byte_off);
}

static __attribute__((noinline)) void fa_apply_sinks_to_l(struct hmx_fa_context * factx,
                                                          size_t                  n_row_tiles,
                                                          uint32_t                kv_head,
                                                          size_t                  n_rows_g) {
    // sinks: l += exp(sink - m * ln2) in f32, m and l are in the log2 domain
    const float *    sinks_data   = factx->vtcm_sinks;
    const size_t     G            = factx->G;
    const size_t     head_base    = (size_t) kv_head * G;
    const HVX_Vector v_ln2        = Q6_V_vsplat_R(EXP_LOGN2);
    const HVX_Vector v_head_sinks = (G <= 32) ? hvx_fa_load_sinks(sinks_data, head_base, G) : Q6_V_vzero();
    HVX_Vector       v_sink       = Q6_V_vzero();
    size_t           g_prev       = SIZE_MAX;

    for (size_t i = 0; i < n_row_tiles; ++i) {
        // the sink pattern of a tile only depends on (i * 32) % G, rebuild it when that changes
        const size_t r0 = i * 32;
        const size_t g0 = fastmodulo(r0, G, &factx->div_G);
        if (g0 != g_prev) {
            const size_t rem_g = G - g0;
            if (G <= 32) {
                const HVX_Vector v_lo = Q6_V_vror_VR(v_head_sinks, g0 * sizeof(float));
                const HVX_Vector v_hi = Q6_V_vror_VR(v_head_sinks, 128 - rem_g * sizeof(float));
                v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(rem_g * sizeof(float)), v_lo, v_hi);
                for (size_t len = G; len < 32; len <<= 1) {
                    const HVX_VectorPred q_keep    = Q6_Q_vsetq_R(len * sizeof(float));
                    const HVX_Vector     v_shifted = Q6_V_vror_VR(v_sink, 128 - len * sizeof(float));
                    v_sink = Q6_V_vmux_QVV(q_keep, v_sink, v_shifted);
                }
            } else if (rem_g >= 32) {
                v_sink = hvx_fa_load_sinks(sinks_data, head_base + g0, 32);
            } else {
                const HVX_Vector v_lo = hvx_fa_load_sinks(sinks_data, head_base + g0, rem_g);
                const HVX_Vector v_hi = hvx_fa_load_sinks(sinks_data, head_base, 32 - rem_g);
                v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem_g * sizeof(float)), v_lo, Q6_V_vror_VR(v_hi, 128 - rem_g * sizeof(float)));
            }
            g_prev = g0;
        }

        HVX_Vector v_d = HVX_OP_SUB_F32(v_sink, HVX_OP_MUL_F32(factx->vtcm_m_vec[i], v_ln2));
        if (r0 + 32 > n_rows_g) {
            const HVX_VectorPred q_valid = Q6_Q_vsetq_R((n_rows_g - r0) * sizeof(float));
            v_d = Q6_V_vmux_QVV(q_valid, v_d, Q6_V_vzero());
        }
        // Rows with no visible keys keep m at HTP_FA_M_INITIAL_VAL, so exp(v_d) saturates to FLT_MAX and 1/l becomes NaN.
        // Cap at 64: the sink already dominates l (1/l underflows F16), and normal rows are unchanged.
        v_d = Q6_Vsf_vmin_VsfVsf(v_d, hvx_vec_splat_f32(64.0f));
        factx->vtcm_l_vec[i] = HVX_OP_ADD_F32(factx->vtcm_l_vec[i], hvx_vec_exp_f32(v_d));
    }
}

static __attribute__((always_inline)) inline void fa_w8a8_mask_and_rowmax_pair(
    struct hmx_fa_context * factx,
    fa_softmax_args_t *     args,
    HVX_Vector *            row_buf0,
    HVX_Vector *            row_buf1,
    uint32_t                r,
    uint32_t                r_vec_off,
    size_t                  n_rows_g,
    size_t                  kv_rows,
    const __fp16 *          slopes_row64,
    HVX_Vector *            v_rowmax0_out,
    HVX_Vector *            v_rowmax1_out,
    const bool              has_mask,
    const bool              mask_broadcast,
    const bool              is_g1,
    const bool              has_alibi,
    const enum htp_fa_bias_mode bias_mode,
    const fa_bias_pair_t *  bp,       // indexed bias of rows r, r + 1 (chunk 0 already issued)
    const fa_bias_pair_t *  bp_next   // pair whose chunk 0 this pair issues after its last chunk, or NULL
) {
    HVX_Vector v_slope0 = Q6_V_vzero();
    HVX_Vector v_slope1 = Q6_V_vzero();
    if (has_alibi) {
        const HVX_Vector v_sl = hvx_vmem(slopes_row64);
        v_slope0 = hvx_vec_repl_f16(Q6_V_vror_VR(v_sl, r_vec_off * 2u));
        if (r + 1 < n_rows_g) {
            v_slope1 = hvx_vec_repl_f16(Q6_V_vror_VR(v_sl, (r_vec_off + 1u) * 2u));
        }
    }

    HVX_Vector v_s_rowmax0 = Q6_Vh_vsplat_R(0xfbff);
    HVX_Vector v_s_rowmax1 = Q6_Vh_vsplat_R(0xfbff);

    if (has_mask) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (size_t c = 0; c < kv_rows; c += 64) {
            const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
            const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00); // fp16 -16.0
            size_t           ci          = c / 64;
            const size_t     ne          = hex_smin(kv_rows - c, 64);
            HVX_VectorPred   q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));

            if (bias_mode) {
                fa_bias_pair_step(bp, bp_next, ci, hmx_ceil_div(kv_rows, 64), ~0u, bias_mode == HTP_FA_BIAS_F32);
            }

            HVX_Vector v_mask0, v_mask1;
            if (mask_broadcast) {
                if (is_g1) {
                    const size_t qi0 = r + 0;
                    v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                    v_mask1 = v_neg_inf;
                    if (r + 1 < n_rows_g) {
                        const size_t qi1 = r + 1;
                        v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                    }
                } else {
                    const size_t qi0 = fastdiv(r + 0, &factx->div_G);
                    v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                    v_mask1 = v_neg_inf;
                    if (r + 1 < n_rows_g) {
                        const size_t qi1 = fastdiv(r + 1, &factx->div_G);
                        if (qi1 == qi0) {
                            v_mask1 = v_mask0;
                        } else {
                            v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                        }
                    }
                }
            } else {
                const size_t m0 = r + 0;
                v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + m0 * args->mask_vtcm_row_stride + c);
                v_mask1 = v_neg_inf;
                if (r + 1 < n_rows_g) {
                    const size_t m1 = r + 1;
                    v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + m1 * args->mask_vtcm_row_stride + c);
                }
            }

            const HVX_Vector v_log2e  = hvx_vec_splat_f16(EXP_LOG2E_F);
            {
                HVX_VectorPred q_keep0   = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
                HVX_Vector     v_mb0     = v_mask0;
                if (bias_mode) {
                    v_mb0 = hvx_vec_add_f16_f16(v_mask0, fa_bias_load(bp->dst[0], ci, bias_mode == HTP_FA_BIAS_F32));
                }
                HVX_Vector     v_m0      = hvx_vec_mul_f16_f16(v_mb0, v_log2e);
                if (has_alibi) {
                    v_m0 = hvx_vec_mul_f16_f16(v_m0, v_slope0);
                }
                HVX_Vector v_r0 = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(row_buf0[ci], v_m0), v_neg_inf);
                row_buf0[ci]    = v_r0;
                v_s_rowmax0     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, v_r0);
            }
            {
                HVX_VectorPred q_keep1   = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);
                HVX_Vector     v_mb1     = v_mask1;
                if (bias_mode) {
                    v_mb1 = hvx_vec_add_f16_f16(v_mask1, fa_bias_load(bp->dst[1], ci, bias_mode == HTP_FA_BIAS_F32));
                }
                HVX_Vector     v_m1      = hvx_vec_mul_f16_f16(v_mb1, v_log2e);
                if (has_alibi) {
                    v_m1 = hvx_vec_mul_f16_f16(v_m1, v_slope1);
                }
                HVX_Vector v_r1 = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(row_buf1[ci], v_m1), v_neg_inf);
                row_buf1[ci]    = v_r1;
                v_s_rowmax1     = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, v_r1);
            }
        }
    } else {
        size_t c = 0;
        for (; c + 128 <= kv_rows; c += 128) {
            size_t ci0 = c / 64;
            size_t ci1 = ci0 + 1;
            v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, row_buf0[ci0]);
            v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, row_buf1[ci0]);
            v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, row_buf0[ci1]);
            v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, row_buf1[ci1]);
        }
        for (; c < kv_rows; c += 64) {
            const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
            size_t           ci          = c / 64;
            const size_t     ne          = hex_smin(kv_rows - c, 64);
            HVX_VectorPred   q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
            if (ne < 64) {
                row_buf0[ci] = Q6_V_vmux_QVV(q_tail_keep, row_buf0[ci], v_neg_inf);
                row_buf1[ci] = Q6_V_vmux_QVV(q_tail_keep, row_buf1[ci], v_neg_inf);
            }
            v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, row_buf0[ci]);
            v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, row_buf1[ci]);
        }
    }

    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    *v_rowmax0_out = (r + 0 < n_rows_g) ? hvx_vec_reduce_max_f16(v_s_rowmax0) : v_neg_inf;
    *v_rowmax1_out = (r + 1 < n_rows_g) ? hvx_vec_reduce_max_f16(v_s_rowmax1) : v_neg_inf;
}

static inline HVX_Vector fa_w8a8_exp_sum_row(
    HVX_Vector * restrict rb,
    size_t                kv_rows,
    HVX_Vector            v_sm
) {
    HVX_Vector v_sum = Q6_V_vzero();
    #pragma clang loop pipeline(disable) unroll(disable)
    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t   ci  = c / 64;
        HVX_Vector     v_p = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb[ci], v_sm)));
        rb[ci]             = v_p;
        HVX_VectorPair vp  = hvx_vec_f16_to_f32_shuff(v_p);
        v_sum              = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp), Q6_V_hi_W(vp)));
    }
    return Q6_Vsf_equals_Vqf32(v_sum);
}

static __attribute__((noinline)) void fa_w8a8_exp_quant_quad(
    HVX_Vector * restrict row_buf0,
    HVX_Vector * restrict row_buf1,
    HVX_Vector * restrict row_buf2,
    HVX_Vector * restrict row_buf3,
    uint8_t * restrict    p_row64_base,
    uint32_t              rg,
    size_t                kv_rows,
    uint32_t              n_col_tiles,
    HVX_Vector            v_smax0,
    HVX_Vector            v_smax1,
    HVX_Vector            v_smax2,
    HVX_Vector            v_smax3,
    HVX_Vector            v_rmp4,
    float * restrict      rowsum_dst
) {
    HVX_Vector_x4 sums;
    sums.v[0] = fa_w8a8_exp_sum_row(row_buf0, kv_rows, v_smax0);
    sums.v[1] = fa_w8a8_exp_sum_row(row_buf1, kv_rows, v_smax1);
    sums.v[2] = fa_w8a8_exp_sum_row(row_buf2, kv_rows, v_smax2);
    sums.v[3] = fa_w8a8_exp_sum_row(row_buf3, kv_rows, v_smax3);

    const HVX_Vector v_sum4 = hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32x4(sums), v_rmp4);
    hvx_vec_store_u(rowsum_dst, 4 * sizeof(float), v_sum4);

    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_255_hf  = hvx_vec_splat_f16(255.0f);
    const HVX_Vector v_sc0     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(v_smax0, v_neg_inf), v_255_hf, Q6_V_vzero());
    const HVX_Vector v_sc1     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(v_smax1, v_neg_inf), v_255_hf, Q6_V_vzero());
    const HVX_Vector v_sc2     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(v_smax2, v_neg_inf), v_255_hf, Q6_V_vzero());
    const HVX_Vector v_sc3     = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(v_smax3, v_neg_inf), v_255_hf, Q6_V_vzero());

    #pragma clang loop pipeline(disable) unroll(disable)
    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t   ci       = c / 64;
        const uint32_t kt       = (uint32_t) (ci * 2);
        const bool     write_hi = (kt + 1 < n_col_tiles);

        HVX_Vector hf0 = hvx_vec_mul_f16_f16(row_buf0[ci], v_sc0);
        HVX_Vector hf1 = hvx_vec_mul_f16_f16(row_buf1[ci], v_sc1);
        HVX_Vector hf2 = hvx_vec_mul_f16_f16(row_buf2[ci], v_sc2);
        HVX_Vector hf3 = hvx_vec_mul_f16_f16(row_buf3[ci], v_sc3);

        hmx_fa_w8a8_pack_p_quad_u8_sm(p_row64_base, kt, rg, write_hi, hf0, hf1, hf2, hf3);
    }
}

static __attribute__((noinline)) void fa_w8a8_decode_s_quad_rows_nocap(
    const uint8_t * restrict tile_base,
    const float * restrict   dw_base,
    HVX_Vector * restrict    row_buf0,
    HVX_Vector * restrict    row_buf1,
    HVX_Vector * restrict    row_buf2,
    HVX_Vector * restrict    row_buf3,
    size_t                   kv_rows,
    HVX_Vector               v_da4
) {
    const HVX_Vector v_da0 = hvx_vec_repl_f32(v_da4);
    const HVX_Vector v_da1 = hvx_vec_repl_f32(Q6_V_vror_VR(v_da4, 4));
    const HVX_Vector v_da2 = hvx_vec_repl_f32(Q6_V_vror_VR(v_da4, 8));
    const HVX_Vector v_da3 = hvx_vec_repl_f32(Q6_V_vror_VR(v_da4, 12));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (size_t c = 0; c < kv_rows; c += 64) {
        const size_t     ci      = c / 64;
        const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
        HVX_Vector s0_lo, s1_lo, s2_lo, s3_lo;
        hmx_fa_w8a8_eval_s_tile_quad(tile_base, dw_base, c, v_da0, v_da1, v_da2, v_da3, sign_80,
                                     &s0_lo, &s1_lo, &s2_lo, &s3_lo);

        HVX_Vector s0_hi = Q6_V_vzero();
        HVX_Vector s1_hi = Q6_V_vzero();
        HVX_Vector s2_hi = Q6_V_vzero();
        HVX_Vector s3_hi = Q6_V_vzero();
        if (c + 32 < kv_rows) {
            hmx_fa_w8a8_eval_s_tile_quad(tile_base, dw_base, c + 32, v_da0, v_da1, v_da2, v_da3, sign_80,
                                         &s0_hi, &s1_hi, &s2_hi, &s3_hi);
        }

        row_buf0[ci] = hvx_vec_f32_to_f16(s0_lo, s0_hi);
        row_buf1[ci] = hvx_vec_f32_to_f16(s1_lo, s1_hi);
        row_buf2[ci] = hvx_vec_f32_to_f16(s2_lo, s2_hi);
        row_buf3[ci] = hvx_vec_f32_to_f16(s3_lo, s3_hi);
    }
}

static __attribute__((noinline)) void fa_w8a8_decode_s_quad_rows_cap(
    const uint8_t * restrict tile_base,
    const float * restrict   dw_base,
    HVX_Vector * restrict    row_buf0,
    HVX_Vector * restrict    row_buf1,
    HVX_Vector * restrict    row_buf2,
    HVX_Vector * restrict    row_buf3,
    size_t                   kv_rows,
    HVX_Vector               v_da4,
    const __fp16 *           logit_softcap_ptr
) {
    fa_w8a8_decode_s_quad_rows_nocap(
        tile_base, dw_base, row_buf0, row_buf1, row_buf2, row_buf3,
        kv_rows, v_da4);

    HVX_Vector * bufs[4] = { row_buf0, row_buf1, row_buf2, row_buf3 };
    const __fp16 cap     = *logit_softcap_ptr;
    for (uint32_t k = 0; k < 4; ++k) {
        HVX_Vector * rb = bufs[k];
        #pragma clang loop pipeline(disable) unroll(disable)
        for (size_t c = 0; c < kv_rows; c += 64) {
            const size_t ci = c / 64;
            rb[ci] = hvx_vec_mul_f16_f16(hvx_vec_tanh_f16(rb[ci]), hvx_vec_splat_f16(cap));
        }
    }
}

static __attribute__((always_inline)) inline void fa_w8a8_softmax_impl(
    const htp_thread_t * th, unsigned int n, unsigned int i, void * data,
    const bool has_mask,
    const bool mask_broadcast,
    const bool is_g1,
    const bool has_alibi,
    const bool has_softcap,
    const enum htp_fa_bias_mode bias_mode
) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g      = args->n_rows_g;
    const size_t kv_rows       = args->kv_rows;
    const size_t G             = args->G;
    const size_t n_row_vec_cnt = hmx_ceil_div(n_rows_g, 64);

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));

    const size_t row_buf_stride = factx->row_buf_stride;
    HVX_Vector * my_row_buf0    = factx->vtcm_row_bufs + (size_t) i * 4 * row_buf_stride;
    HVX_Vector * my_row_buf1    = my_row_buf0 + row_buf_stride;
    HVX_Vector * my_row_buf2    = my_row_buf1 + row_buf_stride;
    HVX_Vector * my_row_buf3    = my_row_buf2 + row_buf_stride;

    HVX_Vector * my_bias0 = NULL;
    if (bias_mode) {
        my_bias0 = factx->vtcm_bias_rows + (size_t) i * 4 * factx->bias_row_vecs;
    }
    const size_t bias_row_vecs = factx->bias_row_vecs;

    const float *   dw_base   = factx->vtcm_k_scales[args->buf_idx];
    const uint8_t * s_base    = (const uint8_t *) factx->vtcm_s_tiles[args->buf_idx];
    uint8_t *       p_base    = (uint8_t *) factx->vtcm_p_tiles[args->buf_idx];
    float *         p_scales  = factx->vtcm_p_scales[args->buf_idx];
    float *         s_rowmax  = (float *) factx->vtcm_s_rowmax;
    float *         p_rowsum  = (float *) factx->vtcm_p_rowsum;
    const uint32_t  n_ct      = (uint32_t) args->n_col_tiles;

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        factx->vtcm_s_rowmax[r_vec_idx * 2 + 0] = factx->vtcm_m_vec[r_vec_idx * 2 + 0];
        factx->vtcm_s_rowmax[r_vec_idx * 2 + 1] = factx->vtcm_m_vec[r_vec_idx * 2 + 1];
        factx->vtcm_p_rowsum[r_vec_idx * 2 + 0] = Q6_V_vzero();
        factx->vtcm_p_rowsum[r_vec_idx * 2 + 1] = Q6_V_vzero();

        const uint8_t * s_row64_base = s_base + r_vec_idx * n_ct * 2 * HMX_W8A8_ACT_TILE_SIZE;
        uint8_t *       p_row64_base = p_base + r_vec_idx * n_ct * HMX_W8A8_ACT_TILE_SIZE;

        #pragma clang loop unroll(disable)
        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 4) {
            const uint32_t r = (uint32_t) (r_vec_idx * 64 + r_vec_off);
            if (r >= n_rows_g) {
                break;
            }

            const uint32_t  rg        = r_vec_off >> 2;
            const uint8_t * tile_base = s_row64_base + (size_t) rg * 128;

            const HVX_Vector v_da  = hvx_vmem(factx->vtcm_q_scales + r_vec_idx * 64 + (r_vec_off & 32u));
            const HVX_Vector v_da4 = Q6_V_vror_VR(v_da, (r_vec_off & 31u) * 4u);

            // Indexed bias: pair A (rows r, r + 1) starts chunk 0 now, the S decode hides it; pair B (r + 2, r + 3)
            // gets its chunk 0 from pair A's last step
            fa_bias_pair_t bpa, bpb;
            const bool     has_pair_b = (r + 2 < n_rows_g);
            if (bias_mode) {
                fa_bias_pair_init(&bpa, factx, args, r, my_bias0, my_bias0 + bias_row_vecs);
                if (has_pair_b) {
                    fa_bias_pair_init(&bpb, factx, args, r + 2, my_bias0 + 2 * bias_row_vecs, my_bias0 + 3 * bias_row_vecs);
                }
                fa_bias_pair_issue(&bpa, 0, bias_mode == HTP_FA_BIAS_F32);
            }

            if (has_softcap) {
                fa_w8a8_decode_s_quad_rows_cap(
                    tile_base, dw_base,
                    my_row_buf0, my_row_buf1, my_row_buf2, my_row_buf3,
                    kv_rows, v_da4, &factx->logit_softcap);
            } else {
                fa_w8a8_decode_s_quad_rows_nocap(
                    tile_base, dw_base,
                    my_row_buf0, my_row_buf1, my_row_buf2, my_row_buf3,
                    kv_rows, v_da4);
            }

            const HVX_Vector v_neg_inf    = Q6_Vh_vsplat_R(0xfbff);
            const __fp16 *   slopes_row64 = args->slopes + r_vec_idx * 64;
            HVX_Vector v_smax0, v_smax1, v_smax2, v_smax3;
            fa_w8a8_mask_and_rowmax_pair(
                factx, args, my_row_buf0, my_row_buf1,
                r + 0, r_vec_off + 0, n_rows_g, kv_rows, slopes_row64,
                &v_smax0, &v_smax1, has_mask, mask_broadcast, is_g1, has_alibi, bias_mode, &bpa, has_pair_b ? &bpb : NULL);
            if (has_pair_b) {
                fa_w8a8_mask_and_rowmax_pair(
                    factx, args, my_row_buf2, my_row_buf3,
                    r + 2, r_vec_off + 2, n_rows_g, kv_rows, slopes_row64,
                    &v_smax2, &v_smax3, has_mask, mask_broadcast, is_g1, has_alibi, bias_mode, &bpb, NULL);
            } else {
                v_smax2 = v_neg_inf;
                v_smax3 = v_neg_inf;
            }

            // Compute m_new = max(m_prev, s_rowmax) and store to vtcm_s_rowmax
            HVX_Vector m_src = factx->vtcm_m_vec[r_vec_idx * 2 + (r_vec_off >> 5)];
            uint32_t   m_off = r_vec_off & 31u;
            HVX_Vector mp0   = hvx_vec_repl_f32(Q6_V_vror_VR(m_src, (m_off + 0) * 4));
            HVX_Vector mp1   = hvx_vec_repl_f32(Q6_V_vror_VR(m_src, (m_off + 1) * 4));
            HVX_Vector mp2   = hvx_vec_repl_f32(Q6_V_vror_VR(m_src, (m_off + 2) * 4));
            HVX_Vector mp3   = hvx_vec_repl_f32(Q6_V_vror_VR(m_src, (m_off + 3) * 4));

            HVX_Vector v_dup_m0 = Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(mp0, mp0), v_smax0);
            HVX_Vector v_dup_m1 = Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(mp1, mp1), v_smax1);
            HVX_Vector v_dup_m2 = Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(mp2, mp2), v_smax2);
            HVX_Vector v_dup_m3 = Q6_Vhf_vmax_VhfVhf(hvx_vec_f32_to_f16(mp3, mp3), v_smax3);

            {
                HVX_Vector fm0 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_dup_m0));
                HVX_Vector fm1 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_dup_m1));
                HVX_Vector fm2 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_dup_m2));
                HVX_Vector fm3 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_dup_m3));
                HVX_Vector m02 = Q6_V_lo_W(Q6_W_vshuff_VVR(fm2, fm0, -4));
                HVX_Vector m13 = Q6_V_lo_W(Q6_W_vshuff_VVR(fm3, fm1, -4));
                hvx_vec_store_u(s_rowmax + r, 4 * sizeof(float), Q6_V_lo_W(Q6_W_vshuff_VVR(m13, m02, -4)));
            }

            // row_max_p = exp2(s_rowmax - m_new); zero if row is masked or out of bounds
            HVX_VectorPred q_ok0 = Q6_Q_vcmp_gt_VhfVhf(v_smax0, v_neg_inf);
            HVX_VectorPred q_ok1 = Q6_Q_vcmp_gt_VhfVhf(v_smax1, v_neg_inf);
            HVX_VectorPred q_ok2 = Q6_Q_vcmp_gt_VhfVhf(v_smax2, v_neg_inf);
            HVX_VectorPred q_ok3 = Q6_Q_vcmp_gt_VhfVhf(v_smax3, v_neg_inf);

            HVX_Vector v_rmp_hf0 = Q6_V_vmux_QVV(q_ok0, hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_smax0, v_dup_m0))), Q6_V_vzero());
            HVX_Vector v_rmp_hf1 = Q6_V_vmux_QVV(q_ok1, hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_smax1, v_dup_m1))), Q6_V_vzero());
            HVX_Vector v_rmp_hf2 = Q6_V_vmux_QVV(q_ok2, hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_smax2, v_dup_m2))), Q6_V_vzero());
            HVX_Vector v_rmp_hf3 = Q6_V_vmux_QVV(q_ok3, hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_smax3, v_dup_m3))), Q6_V_vzero());

            HVX_Vector v_rmp_sf0 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_rmp_hf0));
            HVX_Vector v_rmp_sf1 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_rmp_hf1));
            HVX_Vector v_rmp_sf2 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_rmp_hf2));
            HVX_Vector v_rmp_sf3 = Q6_V_lo_W(hvx_vec_f16_to_f32(v_rmp_hf3));
            HVX_Vector v_rmp02   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_rmp_sf2, v_rmp_sf0, -4));
            HVX_Vector v_rmp13   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_rmp_sf3, v_rmp_sf1, -4));
            HVX_Vector v_rmp4    = Q6_V_lo_W(Q6_W_vshuff_VVR(v_rmp13, v_rmp02, -4));

            hvx_vec_store_u(p_scales + r, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_rmp4, hvx_vec_splat_f32(1.0f / 255.0f)));

            fa_w8a8_exp_quant_quad(
                my_row_buf0, my_row_buf1, my_row_buf2, my_row_buf3,
                p_row64_base, rg, kv_rows, n_ct,
                v_smax0, v_smax1, v_smax2, v_smax3,
                v_rmp4, p_rowsum + r);
        }

        HVX_Vector m_prev_v0 = factx->vtcm_m_vec[r_vec_idx * 2 + 0];
        HVX_Vector m_prev_v1 = factx->vtcm_m_vec[r_vec_idx * 2 + 1];
        HVX_Vector v_m_curr0 = Q6_Vsf_vmax_VsfVsf(m_prev_v0, factx->vtcm_s_rowmax[r_vec_idx * 2 + 0]);
        HVX_Vector v_m_curr1 = Q6_Vsf_vmax_VsfVsf(m_prev_v1, factx->vtcm_s_rowmax[r_vec_idx * 2 + 1]);

        HVX_Vector v_m_diff0 = HVX_OP_SUB_F32(m_prev_v0, v_m_curr0);
        HVX_Vector v_m_diff1 = HVX_OP_SUB_F32(m_prev_v1, v_m_curr1);

        HVX_Vector     v_m_diff_f16    = hvx_vec_f32_to_f16(v_m_diff0, v_m_diff1);
        HVX_Vector     exp_m_diff_f16  = hvx_vec_exp2_neg_f16(v_m_diff_f16);
        HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
        HVX_Vector     exp_m_diff0     = Q6_V_lo_W(exp_m_diff_pair);
        HVX_Vector     exp_m_diff1     = Q6_V_hi_W(exp_m_diff_pair);

        HVX_Vector l_prev_v0 = factx->vtcm_l_vec[r_vec_idx * 2 + 0];
        HVX_Vector l_prev_v1 = factx->vtcm_l_vec[r_vec_idx * 2 + 1];
        HVX_Vector v_l_curr0 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v0, exp_m_diff0), factx->vtcm_p_rowsum[r_vec_idx * 2 + 0]);
        HVX_Vector v_l_curr1 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v1, exp_m_diff1), factx->vtcm_p_rowsum[r_vec_idx * 2 + 1]);

        factx->vtcm_m_vec[r_vec_idx * 2 + 0] = v_m_curr0;
        factx->vtcm_m_vec[r_vec_idx * 2 + 1] = v_m_curr1;
        factx->vtcm_l_vec[r_vec_idx * 2 + 0] = v_l_curr0;
        factx->vtcm_l_vec[r_vec_idx * 2 + 1] = v_l_curr1;

        HVX_Vector * exp_mdiff_out = (HVX_Vector *) (factx->vtcm_exp_mdiff[args->buf_idx] + r_vec_idx * 64);
        exp_mdiff_out[0] = exp_m_diff0;
        exp_mdiff_out[1] = exp_m_diff1;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));
}

static void fa_w8a8_softmax_thread_nomask(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_w8a8_softmax_impl(th, n, i, data, false, false, false, false, false, HTP_FA_BIAS_NONE);
}

static void fa_w8a8_softmax_thread_mask_broadcast_g1(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_w8a8_softmax_impl(th, n, i, data, true, true, true, false, false, HTP_FA_BIAS_NONE);
}

static void fa_w8a8_softmax_thread_mask_broadcast_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_w8a8_softmax_impl(th, n, i, data, true, true, false, false, false, HTP_FA_BIAS_NONE);
}

static void fa_w8a8_softmax_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    fa_w8a8_softmax_impl(th, n, i, data,
                         args->mask != NULL, factx->mask_broadcast, args->G == 1,
                         args->has_alibi, factx->has_softcap, HTP_FA_BIAS_NONE);
}

// Indexed bias always comes with a broadcast mask; alibi/softcap/G stay runtime flags.
static void fa_w8a8_softmax_thread_bias_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    fa_w8a8_softmax_impl(th, n, i, data, true, true, args->G == 1, args->has_alibi, factx->has_softcap, HTP_FA_BIAS_F16);
}

static void fa_w8a8_softmax_thread_bias_f32(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;
    fa_w8a8_softmax_impl(th, n, i, data, true, true, args->G == 1, args->has_alibi, factx->has_softcap, HTP_FA_BIAS_F32);
}

static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx,
                                         fa_softmax_args_t *     sargs,
                                         size_t                  n_row_tiles,
                                         size_t                  n_row_tiles_g_br) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    const size_t n_row_vec_cnt = hmx_ceil_div(sargs->n_rows_g, 64);

    work_queue_func_t softmax_fn;
    if (factx->is_w8a8) {
        softmax_fn = fa_w8a8_softmax_thread;
        if (sargs->mask == NULL && !factx->has_softcap && !sargs->has_alibi) {
            softmax_fn = fa_w8a8_softmax_thread_nomask;
        } else if (sargs->mask != NULL && factx->mask_broadcast && !factx->has_softcap && !sargs->has_alibi) {
            softmax_fn = (sargs->G == 1) ? fa_w8a8_softmax_thread_mask_broadcast_g1 : fa_w8a8_softmax_thread_mask_broadcast_gn;
        }
    } else {
        softmax_fn = fa_softmax_thread;
        if (sargs->mask == NULL && !factx->has_softcap && !sargs->has_alibi) {
            softmax_fn = fa_softmax_thread_nomask;
        } else if (sargs->mask != NULL && factx->mask_broadcast && !factx->has_softcap && !sargs->has_alibi) {
            if (sargs->G == 1) {
                softmax_fn = fa_softmax_thread_mask_broadcast_g1;
            } else if ((sargs->G & 3u) == 0u) {
                softmax_fn = fa_softmax_thread_mask_broadcast_g4;
            } else {
                softmax_fn = fa_softmax_thread_mask_broadcast_gn;
            }
        }
    }

    if (factx->bias_mode != HTP_FA_BIAS_NONE) {
        const bool bias_f32 = (factx->bias_mode == HTP_FA_BIAS_F32);
        if (factx->is_w8a8) {
            softmax_fn = bias_f32 ? fa_w8a8_softmax_thread_bias_f32 : fa_w8a8_softmax_thread_bias_f16;
        } else {
            softmax_fn = bias_f32 ? fa_softmax_thread_bias_f32 : fa_softmax_thread_bias_f16;
        }
    }

    uint32_t n_use = 1;
    if (factx->n_hvx > 1 && n_row_vec_cnt >= 2) {
        n_use = (uint32_t) hex_smin((size_t) factx->n_hvx, n_row_vec_cnt);
        sargs->thread_div = init_fastdiv_values(n_use);
    }
    work_queue_run(wp, softmax_fn, sargs, n_use);
}

typedef struct {
    struct hmx_fa_context * factx;
    size_t                  buf_idx;
    size_t                  n_rows_g;
    uint32_t                q_start;
    bool                    is_first;
} fa_w8a8_o_accum_args_t;

static __attribute__((noinline)) void fa_w8a8_o_accum_quad_first(
        const uint8_t * restrict tile_base,
        const float * restrict   dv_scales,
        float * restrict         o0,
        float * restrict         o1,
        float * restrict         o2,
        float * restrict         o3,
        size_t                   DV,
        HVX_Vector               v_dp4) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dp0   = hvx_vec_repl_f32(v_dp4);
    const HVX_Vector v_dp1   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 4));
    const HVX_Vector v_dp2   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 8));
    const HVX_Vector v_dp3   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 12));
    #pragma clang loop pipeline(disable) unroll(disable)
    for (size_t c = 0; c < DV; c += 32) {
        HVX_Vector do0, do1, do2, do3;
        hmx_fa_w8a8_eval_s_tile_quad(tile_base, dv_scales, c, v_dp0, v_dp1, v_dp2, v_dp3, sign_80,
                                     &do0, &do1, &do2, &do3);
        *(HVX_Vector *) (o0 + c) = do0;
        *(HVX_Vector *) (o1 + c) = do1;
        *(HVX_Vector *) (o2 + c) = do2;
        *(HVX_Vector *) (o3 + c) = do3;
    }
}

static __attribute__((noinline)) void fa_w8a8_o_accum_quad_update(
        const uint8_t * restrict tile_base,
        const float * restrict   dv_scales,
        float * restrict         o0,
        float * restrict         o1,
        float * restrict         o2,
        float * restrict         o3,
        size_t                   DV,
        HVX_Vector               v_dp4,
        HVX_Vector               v_em4) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dp0   = hvx_vec_repl_f32(v_dp4);
    const HVX_Vector v_dp1   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 4));
    const HVX_Vector v_dp2   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 8));
    const HVX_Vector v_dp3   = hvx_vec_repl_f32(Q6_V_vror_VR(v_dp4, 12));
    const HVX_Vector v_em0   = hvx_vec_repl_f32(v_em4);
    const HVX_Vector v_em1   = hvx_vec_repl_f32(Q6_V_vror_VR(v_em4, 4));
    const HVX_Vector v_em2   = hvx_vec_repl_f32(Q6_V_vror_VR(v_em4, 8));
    const HVX_Vector v_em3   = hvx_vec_repl_f32(Q6_V_vror_VR(v_em4, 12));
    #pragma clang loop pipeline(disable) unroll(disable)
    for (size_t c = 0; c < DV; c += 32) {
        HVX_Vector do0, do1, do2, do3;
        hmx_fa_w8a8_eval_s_tile_quad(tile_base, dv_scales, c, v_dp0, v_dp1, v_dp2, v_dp3, sign_80,
                                     &do0, &do1, &do2, &do3);
        *(HVX_Vector *) (o0 + c) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o0 + c), v_em0), do0));
        *(HVX_Vector *) (o1 + c) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o1 + c), v_em1), do1));
        *(HVX_Vector *) (o2 + c) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o2 + c), v_em2), do2));
        *(HVX_Vector *) (o3 + c) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o3 + c), v_em3), do3));
    }
}

static void fa_w8a8_o_accum_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_w8a8_o_accum_args_t * args  = (fa_w8a8_o_accum_args_t *) data;
    struct hmx_fa_context *  factx = args->factx;

    const size_t n_rows_g    = args->n_rows_g;
    const size_t n_quads     = hmx_ceil_div(n_rows_g, 4);
    const size_t quads_per_t = hmx_ceil_div(n_quads, n);
    const size_t q_start_idx = (size_t) i * quads_per_t;
    const size_t q_end_idx   = hex_smin(q_start_idx + quads_per_t, n_quads);

    if (q_start_idx >= n_quads) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * factx->G + q_start_idx * 4));

    const size_t    DV        = factx->DV;
    const size_t    n_v_tiles = DV / HMX_W8A8_TILE_N_COLS;
    const uint8_t * do_tiles  = factx->vtcm_do_tiles;
    const float *   dv_scales = factx->vtcm_v_scales[args->buf_idx];
    const float *   p_scales  = factx->vtcm_p_scales[args->buf_idx];
    const float *   exp_mdiff = factx->vtcm_exp_mdiff[args->buf_idx];
    float *         o_f32     = factx->vtcm_o_f32;
    const bool      is_first  = args->is_first;

    for (size_t quad = q_start_idx; quad < q_end_idx; ++quad) {
        const size_t   r         = quad * 4;
        const size_t   r_vec_idx = r >> 6;
        const size_t   r_tile    = r >> 5;
        const uint32_t r_vec_off = (uint32_t) (r & 63);
        const uint32_t rg        = r_vec_off >> 2;
        const int      off       = (int) ((r & 31u) * 4u);

        const HVX_Vector v_dp4 = Q6_V_vror_VR(hvx_vmem(p_scales + r_tile * 32), (uint32_t) off);

        const uint8_t * tile_base = do_tiles + r_vec_idx * n_v_tiles * 2 * HMX_W8A8_ACT_TILE_SIZE + (size_t) rg * 128;
        float * o0 = o_f32 + (r + 0) * DV;
        float * o1 = o_f32 + (r + 1) * DV;
        float * o2 = o_f32 + (r + 2) * DV;
        float * o3 = o_f32 + (r + 3) * DV;

        if (is_first) {
            fa_w8a8_o_accum_quad_first(tile_base, dv_scales, o0, o1, o2, o3, DV, v_dp4);
        } else {
            const HVX_Vector v_em4 = Q6_V_vror_VR(hvx_vmem(exp_mdiff + r_tile * 32), (uint32_t) off);
            fa_w8a8_o_accum_quad_update(tile_base, dv_scales, o0, o1, o2, o3, DV, v_dp4, v_em4);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * factx->G + q_start_idx * 4));
}

static void fa_phase_w8a8_o_accum(struct hmx_fa_context * factx,
                                  size_t                  buf_idx,
                                  size_t                  n_rows_g,
                                  uint32_t                q_start,
                                  bool                    is_first) {
    work_queue_t wp    = factx->octx->ctx->hvx_queue;
    const size_t n_q   = hmx_ceil_div(n_rows_g, 4);
    const uint32_t n   = (uint32_t) hex_smin((size_t) factx->n_hvx, n_q);
    fa_w8a8_o_accum_args_t args = { factx, buf_idx, n_rows_g, q_start, is_first };
    work_queue_run(wp, fa_w8a8_o_accum_thread, &args, n);
}

static void fa_w8a8_o_store_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows     = args->n_rows;
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows);

    if (start >= n_rows) {
        return;
    }

    const size_t G  = factx->G;
    const size_t DV = factx->DV;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    const uint32_t   kv_head      = args->kv_head;
    float *          o_f32        = factx->vtcm_o_f32;
    const bool       has_sinks    = (factx->sinks != NULL);
    const bool       is_f32       = factx->is_dst_fp32;
    const size_t     head_base    = (size_t) kv_head * G;
    const HVX_Vector v_ln2        = Q6_V_vsplat_R(EXP_LOGN2);
    const HVX_Vector v_one        = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_head_sinks = (has_sinks && G <= 32) ? hvx_fa_load_sinks(factx->vtcm_sinks, head_base, G) : Q6_V_vzero();

    size_t     prev_r_tile = SIZE_MAX;
    HVX_Vector v_sc        = Q6_V_vzero();

    for (size_t r = start; r < end; ++r) {
        const size_t r_tile = r >> 5;
        if (r_tile != prev_r_tile) {
            HVX_Vector v_l = factx->vtcm_l_vec[r_tile];
            if (has_sinks) {
                const size_t g0    = fastmodulo(r_tile * 32, G, &factx->div_G);
                const size_t rem_g = G - g0;
                HVX_Vector   v_sink;
                if (G <= 32) {
                    const HVX_Vector v_lo = Q6_V_vror_VR(v_head_sinks, g0 * sizeof(float));
                    const HVX_Vector v_hi = Q6_V_vror_VR(v_head_sinks, 128 - rem_g * sizeof(float));
                    v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(rem_g * sizeof(float)), v_lo, v_hi);
                    for (size_t len = G; len < 32; len <<= 1) {
                        const HVX_VectorPred q_keep    = Q6_Q_vsetq_R(len * sizeof(float));
                        const HVX_Vector     v_shifted = Q6_V_vror_VR(v_sink, 128 - len * sizeof(float));
                        v_sink = Q6_V_vmux_QVV(q_keep, v_sink, v_shifted);
                    }
                } else if (rem_g >= 32) {
                    v_sink = hvx_fa_load_sinks(factx->vtcm_sinks, head_base + g0, 32);
                } else {
                    const HVX_Vector v_lo = hvx_fa_load_sinks(factx->vtcm_sinks, head_base + g0, rem_g);
                    const HVX_Vector v_hi = hvx_fa_load_sinks(factx->vtcm_sinks, head_base, 32 - rem_g);
                    v_sink = Q6_V_vmux_QVV(Q6_Q_vsetq_R(rem_g * sizeof(float)), v_lo, Q6_V_vror_VR(v_hi, 128 - rem_g * sizeof(float)));
                }

                HVX_Vector     v_me    = HVX_OP_MUL_F32(factx->vtcm_m_vec[r_tile], v_ln2);
                HVX_VectorPred q_gt    = Q6_Q_vcmp_gt_VsfVsf(v_sink, v_me);
                HVX_Vector     v_diff  = Q6_V_vmux_QVV(q_gt, HVX_OP_SUB_F32(v_me, v_sink), HVX_OP_SUB_F32(v_sink, v_me));
                HVX_Vector     v_exp   = hvx_vec_exp_f32(v_diff);
                HVX_Vector     v_l_new = Q6_V_vmux_QVV(q_gt, HVX_OP_ADD_F32(HVX_OP_MUL_F32(v_l, v_exp), v_one), HVX_OP_ADD_F32(v_l, v_exp));
                HVX_Vector     v_num   = Q6_V_vmux_QVV(q_gt, v_exp, v_one);
                HVX_VectorPred q_nz    = Q6_Q_vcmp_gt_VsfVsf(v_l_new, Q6_V_vzero());
                v_sc                   = Q6_V_vmux_QVV(q_nz, HVX_OP_MUL_F32(v_num, hvx_vec_inverse_f32(v_l_new)), Q6_V_vzero());
            } else {
                HVX_VectorPred q_nz = Q6_Q_vcmp_gt_VsfVsf(v_l, Q6_V_vzero());
                v_sc                = Q6_V_vmux_QVV(q_nz, hvx_vec_inverse_f32(v_l), Q6_V_vzero());
            }
            prev_r_tile = r_tile;
        }

        const HVX_Vector v_sc_r = hvx_vec_repl_f32(Q6_V_vror_VR(v_sc, (r & 31u) * 4u));
        float *          o_row  = o_f32 + r * DV;

        // Normalize in-place in VTCM; caller writes out via bypass DMA.
        if (is_f32) {
            for (size_t c = 0; c < DV; c += 32) {
                *(HVX_Vector *) (o_row + c) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o_row + c), v_sc_r));
            }
        } else {
            __fp16 * out = (__fp16 *) o_row;
            size_t   c   = 0;
            for (; c + 64 <= DV; c += 64) {
                HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o_row + c + 0),  v_sc_r));
                HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o_row + c + 32), v_sc_r));
                *(HVX_Vector *) (out + c) = hvx_vec_f32_to_f16(v0, v1);
            }
            if (c < DV) {
                HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) (o_row + c), v_sc_r));
                hvx_vec_store_a(out + c, 32 * sizeof(__fp16), hvx_vec_f32_to_f16(v0, Q6_V_vzero()));
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_w8a8_o_store(struct hmx_fa_context *   factx,
                                  dma_queue *               dma_q,
                                  const struct htp_tensor * dst,
                                  uint32_t                  q_start,
                                  uint32_t                  kv_head,
                                  uint32_t                  ib3,
                                  size_t                    n_rows_g) {
    work_queue_t wp = factx->octx->ctx->hvx_queue;
    uint32_t     n  = 1;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * 2)) {
        n = factx->n_hvx;
    }
    const size_t      rows_per_t = hmx_ceil_div(n_rows_g, n);
    fa_o_store_args_t args       = { factx, (uint8_t *) factx->vtcm_o_f32, NULL, q_start, kv_head, 0, n_rows_g, rows_per_t, 0 };
    work_queue_run(wp, fa_w8a8_o_store_thread, &args, n);

    const size_t vtcm_row_stride = factx->DV * sizeof(float);
    const size_t row_bytes       = factx->DV * (factx->is_dst_fp32 ? sizeof(float) : sizeof(__fp16));
    fa_push_o_dma(dma_q, dst, (const uint8_t *) factx->vtcm_o_f32, vtcm_row_stride, row_bytes,
                  q_start, kv_head, ib3, factx->G, &factx->div_G, 0, n_rows_g);
}

// ============================================================================
// HMX job structs and worker functions
// ============================================================================

typedef struct {
    const __fp16 *   q_tiles;
    const __fp16 *   k_tiles;
    __fp16 *         s_tiles;
    const uint32_t * tile_cmask;
    size_t           n_row_tiles;
    size_t           n_col_tiles;
    size_t           n_dot_tiles;  // DK / 32
    size_t           n_tiles_per_bc;
    uint8_t *        hmx_scales;
} hmx_fa_qk_job_t;

static void hmx_fa_qk_dot_worker(const htp_thread_t * th, void * data) {
    hmx_fa_qk_job_t * job            = (hmx_fa_qk_job_t *) data;
    const size_t      n_row_tiles    = job->n_row_tiles;
    const size_t      n_col_tiles    = job->n_col_tiles;
    const size_t      n_dot_tiles    = job->n_dot_tiles;
    const size_t      n_tiles_per_bc = job->n_tiles_per_bc;
    const __fp16 * restrict q_tiles  = job->q_tiles;
    const __fp16 * restrict k_tiles  = job->k_tiles;
    __fp16 * restrict s_tiles        = job->s_tiles;
    const uint32_t *  tile_cmask     = job->tile_cmask;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t   dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range  = (uint32_t) (n_dot_tiles * HMX_FP16_TILE_SIZE - 1u);
    const bool     use_deep   = (n_dot_tiles <= 32u);
    const uint32_t full_mask  = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const uint32_t cmask = tile_cmask ? (tile_cmask[r] & full_mask) : full_mask;
        if (cmask == 0u) {
            continue;
        }
        const __fp16 * row_tiles = q_tiles + r * dot_stride;
        const __fp16 * col_tiles = k_tiles;
        __fp16 *       out_tile  = s_tiles + r * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

        if (use_deep) {
            if (cmask == full_mask) {
                for (size_t c = 0; c < n_col_tiles; ++c) {
                    asm volatile(
                        HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                        HMX_STORE_AFTER_F16("%3", "%4")
                        :
                        : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
                        : "memory"
                    );
                    col_tiles += dot_stride;
                    out_tile  += HMX_FP16_TILE_N_ELMS;
                }
            } else {
                for (size_t c = 0; c < n_col_tiles; ++c) {
                    if (cmask & (1u << c)) {
                        asm volatile(
                            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                            HMX_STORE_AFTER_F16("%3", "%4")
                            :
                            : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
                            : "memory"
                        );
                    }
                    col_tiles += dot_stride;
                    out_tile  += HMX_FP16_TILE_N_ELMS;
                }
            }
        } else {
            for (size_t c = 0; c < n_col_tiles; ++c) {
                if (!tile_cmask || (cmask & (1u << c))) {
                    hmx_fa_qk_dot_tile(row_tiles, col_tiles, out_tile, n_dot_tiles);
                }
                col_tiles += dot_stride;
                out_tile  += HMX_FP16_TILE_N_ELMS;
            }
        }
    }
}

typedef struct {
    __fp16 *         o_curr;
    const __fp16 *   o_prev;
    const __fp16 *   p_tiles;
    const __fp16 *   v_tiles;
    const __fp16 *   d_tiles;
    uint8_t *        hmx_scales;
    const uint32_t * tile_cmask;
    size_t           n_row_tiles;
    size_t           n_col_tiles;
    size_t           n_row_tiles_g_br;
    size_t           n_tiles_per_bc;
    size_t           DV;
} hmx_fa_o_update_job_t;

static void hmx_fa_o_update_worker(const htp_thread_t * th, void * data) {
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    const uint32_t *        tile_cmask       = job->tile_cmask;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t   o_stride  = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    const size_t   v_stride  = n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const uint32_t full_mask = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const uint32_t cmask      = tile_cmask ? (tile_cmask[r] & full_mask) : full_mask;
        const __fp16 * d_diag     = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * p_tile_in  = p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc       = o_prev + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * v_tile_in  = v_tiles;
        __fp16       * o_tile_out = o_curr + r * HMX_FP16_TILE_N_ELMS;

        if (cmask == full_mask) {
            if (n_col_tiles <= 32u) {
                const uint32_t pv_range = (uint32_t) (n_col_tiles * HMX_FP16_TILE_SIZE - 1u);
                for (size_t c = 0; c < DV_tiles; ++c) {
                    hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, pv_range);
                    o_rc       += o_stride;
                    v_tile_in  += v_stride;
                    o_tile_out += o_stride;
                }
            } else {
                for (size_t c = 0; c < DV_tiles; ++c) {
                    hmx_fa_o_update_tile(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_col_tiles);
                    o_rc       += o_stride;
                    v_tile_in  += v_stride;
                    o_tile_out += o_stride;
                }
            }
        } else if (cmask == 0u) {
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_norm_tile(d_diag, o_rc, o_tile_out);
                o_rc       += o_stride;
                o_tile_out += o_stride;
            }
        } else {
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_update_tile_masked(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_col_tiles, cmask);
                o_rc       += o_stride;
                v_tile_in  += v_stride;
                o_tile_out += o_stride;
            }
        }
    }
}

// Populate per-GQA-row ALiBi slopes for a given KV head.
static __attribute__((noinline)) void fa_compute_slopes(
                              const struct hmx_fa_context * factx,
                              uint32_t                      kv_head,
                              size_t                        n_rows_g) {
    __fp16 * slopes = factx->vtcm_slopes;
    if (factx->max_bias == 0.0f) {
        hvx_splat_f16_a(slopes, 1.0f, n_rows_g);
        return;
    }

    const uint32_t G           = factx->G;
    const uint32_t n_head_log2 = factx->n_head_log2;
    const float    m0          = factx->m0;
    const float    m1          = factx->m1;

    __fp16 * temp_slopes = factx->ddr_slopes;
    if (G <= 32) {
        // Fast path: Compute G unique slope values in vector registers
        HVX_Vector v_val = hvx_alibi_slopes(kv_head, G, n_head_log2, m0, m1);

        __fp16 temp_slopes_aligned[64] __attribute__((aligned(128)));
        hvx_vmem(temp_slopes_aligned) = hvx_vec_f32_to_f16(v_val, Q6_V_vzero());

        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = temp_slopes_aligned[i];
        }
    } else {
        // Fallback path: G > 32 (rare configurations)
        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = (__fp16)alibi_slope(kv_head * G + i, n_head_log2, m0, m1);
        }
    }

    // Replicate the G values in DDR to avoid scalar writes to VTCM (which generates L2 misses)
    for (size_t r = G; r < n_rows_g; ++r) {
        temp_slopes[r] = temp_slopes[r - G];
    }

    // Copy to VTCM slopes using HVX block copy (both are aligned to 128 bytes)
    hvx_copy_f16_aa((uint8_t *)slopes, (const uint8_t *)temp_slopes, n_rows_g);
}

static inline void fa_push_q_dma(dma_queue *               dma_q,
                                 const struct htp_tensor * q,
                                 void *                    vtcm_q_dma,
                                 uint32_t                  q_start,
                                 uint32_t                  kv_head,
                                 uint32_t                  ib3,
                                 uint32_t                  G,
                                 uint32_t                  n_rows_q,
                                 size_t                    q_elem_row_bytes,
                                 bool                      q_transposed) {
    const dma_addr_t q_ptr      = q->data + q_start * q->nb[1] + (kv_head * G) * q->nb[2] + ib3 * q->nb[3];
    const size_t     q_inner_nb = q_transposed ? q->nb[1] : q->nb[2];
    const size_t     q_outer_nb = q_transposed ? q->nb[2] : q->nb[1];
    const size_t     n_inner    = q_transposed ? n_rows_q : G;
    const size_t     n_outer    = q_transposed ? G : n_rows_q;

    if (__builtin_expect(q_inner_nb == q_elem_row_bytes, true)) {
        const size_t row_bytes = n_inner * q_elem_row_bytes;
        dma_queue_push(dma_q, dma_make_data(vtcm_q_dma, q_ptr), row_bytes, hex_smax(q_outer_nb, row_bytes), row_bytes, n_outer);
        return;
    }

    // Non-contiguous inner dim: one 2D DMA per outer slice, keeping dma_q depth at 2 (prev O + Q).
    uint8_t *    dst_ptr          = (uint8_t *) vtcm_q_dma;
    const size_t dst_outer_stride = n_inner * q_elem_row_bytes;
    const size_t src_inner_stride = hex_smax(q_inner_nb, q_elem_row_bytes);
    for (size_t o = 0; o < n_outer; ++o) {
        if (!dma_queue_push(dma_q, dma_make_data(dst_ptr + o * dst_outer_stride, q_ptr + o * q_outer_nb),
                            q_elem_row_bytes, src_inner_stride, q_elem_row_bytes, n_inner)) {
            dma_queue_pop(dma_q);
            dma_queue_push(dma_q, dma_make_data(dst_ptr + o * dst_outer_stride, q_ptr + o * q_outer_nb),
                           q_elem_row_bytes, src_inner_stride, q_elem_row_bytes, n_inner);
        }
    }
    while (dma_queue_depth(dma_q) > 2) {
        dma_queue_pop(dma_q);
    }
}

static void fa_push_mask_dma_gqa(
    dma_queue *               dma_q,
    const struct htp_tensor * mask,
    uint32_t                  q_start,
    uint32_t                  im3,
    uint32_t                  kv_start,
    uint32_t                  kv_head,
    uint32_t                  G,
    uint32_t                  m_line_bytes,
    uint32_t                  kv_rows,
    uint32_t                  n_rows_q,
    struct hmx_fa_context *   factx
) {
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t h_idx = kv_head * G + g;
        const uint32_t im2 = fastmodulo(h_idx, mask->ne[2], &factx->src3_div2);
        const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] +
                                  im2 * mask->nb[2] + im3 * mask->nb[3] + kv_start * sizeof(__fp16);
        uint8_t * ms_dst = (uint8_t *) factx->vtcm_mask_buf + g * m_line_bytes;
        dma_queue_push(dma_q, dma_make_data(ms_dst, ms_src), G * m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
    }
}

static void fa_pop_mask_dma_gqa(dma_queue * dma_q, uint32_t G) {
    for (uint32_t g = 0; g < G; ++g) {
        dma_queue_pop(dma_q);
    }
}

// Indexed bias: the G table rows (all heads of kv_head) of n_rows_q consecutive tokens, one 2D DMA.
// The table is contiguous [n_bins, n_head, T], so the heads of a kv head are adjacent in a token row.
static inline void fa_push_bias_tab_dma(dma_queue * dma_q, struct hmx_fa_context * factx,
                                        uint32_t q_start, uint32_t kv_head, uint32_t n_rows_q) {
    const struct htp_tensor * table = factx->octx->src[6];
    const uint32_t            t0    = factx->bias_t0 + q_start;
    const dma_addr_t src = table->data + t0 * table->nb[2] + kv_head * factx->G * table->nb[1];
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_bias_tab, src), factx->bias_tok_bytes, table->nb[2],
                   factx->G * factx->bias_row_bytes, n_rows_q);
}

// Indexed bias: I32 bins of the kv block [kv_start, kv_start + kv_rows) for n_rows_q consecutive tokens.
static inline void fa_push_bias_idx_dma(dma_queue * dma_q, struct hmx_fa_context * factx, uint32_t q_start,
                                        uint32_t kv_start, uint32_t kv_rows, uint32_t n_rows_q, size_t buf) {
    const struct htp_tensor * indices = factx->octx->src[7];
    const uint32_t            t0      = factx->bias_t0 + q_start;
    const dma_addr_t src = indices->data + t0 * indices->nb[1] + kv_start * sizeof(int32_t);
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_bias_idx[buf], src), factx->bias_idx_row_bytes, indices->nb[1],
                   kv_rows * sizeof(int32_t), n_rows_q);
}

// Push Q, optional bias table, and block-0 K/V/mask/bias_idx DMAs for one kv_head.
static inline void fa_push_kv_head_init(
        dma_queue * dma_q, struct hmx_fa_context * factx,
        const struct htp_tensor * q, const struct htp_tensor * k, const struct htp_tensor * v, const struct htp_tensor * mask,
        uint32_t q_start, uint32_t kv_head, uint32_t ib3, uint32_t ik3, uint32_t iv3, uint32_t im3,
        uint32_t n_rows_q, uint32_t q_elem_row_bytes, bool q_transposed,
        uint32_t n_active_blocks, uint32_t b0_start, uint32_t b0_rows,
        uint32_t size_k_row_padded, uint32_t size_k_row, uint32_t size_v_row_padded, uint32_t size_v_row,
        uint32_t m_line_bytes) {
    fa_push_q_dma(dma_q, q, factx->vtcm_q_dma, q_start, kv_head, ib3, factx->G, n_rows_q, q_elem_row_bytes, q_transposed);

    if (n_active_blocks > 0) {
        if (factx->bias_mode) {
            fa_push_bias_tab_dma(dma_q, factx, q_start, kv_head, n_rows_q);
        }

        const dma_addr_t k_src = k->data + b0_start * k->nb[1] + kv_head * k->nb[2] + ik3 * k->nb[3];
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[0], k_src), size_k_row_padded, k->nb[1], size_k_row, b0_rows);

        const dma_addr_t v_src = v->data + b0_start * v->nb[1] + kv_head * v->nb[2] + iv3 * v->nb[3];
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[0], v_src), size_v_row_padded, v->nb[1], size_v_row, b0_rows);

        if (factx->pipeline && mask) {
            if (__builtin_expect(factx->mask_broadcast, true)) {
                const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + b0_start * sizeof(__fp16);
                dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], b0_rows * sizeof(__fp16), n_rows_q);
            } else {
                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, b0_start, kv_head, factx->G, m_line_bytes, b0_rows, n_rows_q, factx);
            }
        }
        if (factx->bias_mode && factx->pipeline) {
            fa_push_bias_idx_dma(dma_q, factx, q_start, b0_start, b0_rows, n_rows_q, 0);
        }
    }
}

static inline void fa_prefetch_block(dma_queue * dma_q, const struct htp_tensor * k, const struct htp_tensor * v, const struct htp_tensor * mask,
                                     uint32_t b, size_t Bc, size_t size_k_row_padded, size_t size_k_row, size_t size_v_row_padded, size_t size_v_row,
                                     uint32_t ik2, uint32_t ik3, uint32_t iv2, uint32_t iv3, uint32_t q_start, uint32_t im3, uint32_t kv_head, uint32_t G,
                                     size_t m_line_bytes, size_t n_rows_q, size_t nek1, size_t prefetch_buf, struct hmx_fa_context * factx) {
    const uint32_t  prefetch_start = b * Bc;
    const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
    const dma_addr_t k_prefetch_src = k->data + prefetch_start * k->nb[1] + ik2 * k->nb[2] + ik3 * k->nb[3];
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[prefetch_buf], k_prefetch_src), size_k_row_padded, k->nb[1], size_k_row, prefetch_rows);
    const dma_addr_t v_prefetch_src = v->data + prefetch_start * v->nb[1] + iv2 * v->nb[2] + iv3 * v->nb[3];
    dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[prefetch_buf], v_prefetch_src), size_v_row_padded, v->nb[1], size_v_row, prefetch_rows);

    if (mask) {
        if (__builtin_expect(factx->mask_broadcast, true)) {
            const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + prefetch_start * sizeof(__fp16);
            dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], prefetch_rows * sizeof(__fp16), n_rows_q);
        } else {
            fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, prefetch_start, kv_head, G, m_line_bytes, prefetch_rows, n_rows_q, factx);
        }
    }
    if (factx->bias_mode) {
        fa_push_bias_idx_dma(dma_q, factx, q_start, prefetch_start, prefetch_rows, (uint32_t) n_rows_q, prefetch_buf);
    }
}

static void hmx_flash_attn_ext_kv_slab(
        struct hmx_fa_context *       factx,
        dma_queue *                   dma_q,
        hmx_queue_t                   hmx_q,
        const struct htp_tensor *     q,
        const struct htp_tensor *     k,
        const struct htp_tensor *     v,
        const struct htp_tensor *     mask,
        const struct htp_tensor *     dst,
        uint32_t                      q_start,
        uint32_t                      kv_head_min,
        uint32_t                      kv_head_max,
        uint32_t                      ib3,
        uint32_t                      ik3,
        uint32_t                      iv3,
        uint32_t                      im3,
        uint32_t                      n_rows_q,
        size_t                        n_rows_g,
        size_t                        n_row_tiles,
        size_t                        n_row_tiles_g_br,
        size_t                        n_tiles_per_bc,
        size_t                        q_elem_row_bytes,
        bool                          q_transposed,
        const uint16_t *              active_blocks,
        uint32_t                      n_active_blocks,
        size_t                        size_k_row,
        size_t                        size_v_row,
        size_t                        m_line_bytes) {
    struct htp_thread_trace * tr_hvx = &factx->octx->ctx->trace[0];
    const uint32_t sh        = kv_head_max - kv_head_min;
    const uint32_t Bc        = factx->Bc;
    const uint32_t G         = factx->G;
    const uint32_t nek1      = factx->n_kv;
    const uint32_t DK_pad    = factx->DK_pad;
    const uint32_t DV_pad    = factx->DV_pad;

    const size_t q_tile_elms  = factx->q_tile_bytes / sizeof(__fp16);
    const size_t o_tile_elms  = factx->o_tile_bytes / sizeof(__fp16);
    const size_t col_vec_vecs = factx->col_vec_bytes / sizeof(HVX_Vector);

    __fp16 * const     q_tiles_base = factx->vtcm_q_tiles;
    __fp16 * const     o_tiles_base[2] = { factx->vtcm_o_tiles[0], factx->vtcm_o_tiles[1] };
    HVX_Vector * const m_vec_base   = factx->vtcm_m_vec;
    HVX_Vector * const l_vec_base   = factx->vtcm_l_vec;

    const size_t k_slab_row_bytes = (size_t) sh * size_k_row;
    const size_t v_slab_row_bytes = (size_t) sh * size_v_row;
    const size_t k_slab_stride    = k_slab_row_bytes / sizeof(__fp16);
    const size_t v_slab_stride    = v_slab_row_bytes / sizeof(__fp16);

    const dma_addr_t k_head_base = k->data + kv_head_min * k->nb[2] + ik3 * k->nb[3];
    const dma_addr_t v_head_base = v->data + kv_head_min * v->nb[2] + iv3 * v->nb[3];

    const size_t q_head_bytes = hex_align_up((size_t) G * q_elem_row_bytes, 128);
    uint8_t * const q_dma_base = (uint8_t *) factx->vtcm_q_dma;

    uint8_t o_prev_idx[FA_MAX_SLAB_HEADS];
    memset(o_prev_idx, 0, sh);

    // Prologue: push Q DMA(s) first, then immediately enqueue block-0 K/V/mask slabs
    // so DRAM transfers overlap with Q prep and per-head state initialization.
    // vtcm_k_fp16 / vtcm_v_fp16 / vtcm_mask_buf live in Group A (disjoint from Group C vtcm_q_dma).
    const bool q_slab_contig = (!q_transposed && q->nb[2] == q_elem_row_bytes && q_head_bytes == (size_t) G * q_elem_row_bytes);
    if (q_slab_contig) {
        const dma_addr_t q_ptr = q->data + q_start * q->nb[1] + (kv_head_min * G) * q->nb[2] + ib3 * q->nb[3];
        const size_t     bytes = (size_t) sh * q_head_bytes;
        dma_queue_push(dma_q, dma_make_data(q_dma_base, q_ptr), bytes, bytes, bytes, 1);
    } else {
        for (uint32_t h = 0; h < sh; ++h) {
            fa_push_q_dma(dma_q, q, q_dma_base + (size_t) h * q_head_bytes, q_start, kv_head_min + h, ib3, G, n_rows_q, q_elem_row_bytes, q_transposed);
            dma_queue_pop(dma_q);
        }
    }

    if (n_active_blocks > 0) {
        const uint32_t b0_start = active_blocks[0] * Bc;
        const uint32_t b0_rows  = hex_smin(Bc, nek1 - b0_start);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[0], k_head_base + b0_start * k->nb[1]),
                       k_slab_row_bytes, k->nb[1], k_slab_row_bytes, b0_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[0], v_head_base + b0_start * v->nb[1]),
                       v_slab_row_bytes, v->nb[1], v_slab_row_bytes, b0_rows);
        if (mask) {
            const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + b0_start * sizeof(__fp16);
            dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], b0_rows * sizeof(__fp16), n_rows_q);
        }
    }

    if (q_slab_contig) {
        dma_queue_pop(dma_q);
    }
    for (uint32_t h = 0; h < sh; ++h) {
        factx->vtcm_q_dma      = (__fp16 *) (q_dma_base + (size_t) h * q_head_bytes);
        factx->vtcm_q_tiles    = q_tiles_base + (size_t) h * q_tile_elms;
        factx->vtcm_o_tiles[0] = o_tiles_base[0] + (size_t) h * o_tile_elms;
        factx->vtcm_m_vec      = m_vec_base + (size_t) h * col_vec_vecs;
        factx->vtcm_l_vec      = l_vec_base + (size_t) h * col_vec_vecs;
        fa_phase_q_load(factx, q, q_start, n_rows_g);
    }
    factx->vtcm_q_dma = (__fp16 *) q_dma_base;

    htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);
    fa_compute_slopes(factx, kv_head_min, n_rows_g);
    htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);

    if (n_active_blocks > 0) {
        hmx_fa_qk_job_t       qk_job[2];
        hmx_fa_o_update_job_t ou_job[2];

        uint8_t * k_slab[2]    = { NULL, NULL };
        uint8_t * v_slab[2]    = { NULL, NULL };
        __fp16 *  mask_vtcm[2] = { NULL, NULL };

        const uint32_t b0_start = active_blocks[0] * Bc;
        const uint32_t b0_rows  = hex_smin(Bc, nek1 - b0_start);

        // Prefetch block 1 slab DMAs.
        if (n_active_blocks > 1) {
            const uint32_t b1_start = active_blocks[1] * Bc;
            const uint32_t b1_rows  = hex_smin(Bc, nek1 - b1_start);
            dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[1], k_head_base + b1_start * k->nb[1]),
                           k_slab_row_bytes, k->nb[1], k_slab_row_bytes, b1_rows);
            dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[1], v_head_base + b1_start * v->nb[1]),
                           v_slab_row_bytes, v->nb[1], v_slab_row_bytes, b1_rows);
            if (mask) {
                const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + b1_start * sizeof(__fp16);
                dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], b1_rows * sizeof(__fp16), n_rows_q);
            }
        }

        // Wait block 0 K slab, prep head 0, and launch QK-dot(0, 0).
        k_slab[0] = (uint8_t *) dma_queue_pop(dma_q).dst;
        fa_phase_k_interleave(factx, b0_rows, k_slab_stride, k_slab[0], b0_start, 0);

        qk_job[0].q_tiles        = q_tiles_base;
        qk_job[0].k_tiles        = factx->vtcm_k_tiles[0];
        qk_job[0].s_tiles        = factx->vtcm_s_tiles[0];
        qk_job[0].tile_cmask     = NULL;
        qk_job[0].n_row_tiles    = n_row_tiles;
        qk_job[0].n_col_tiles    = hmx_ceil_div(b0_rows, HMX_FP16_TILE_N_COLS);
        qk_job[0].n_dot_tiles    = DK_pad / 32;
        qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
        qk_job[0].hmx_scales     = factx->vtcm_hmx_scales_qk;
        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0]));

        // Wait block 0 V slab and optional broadcast mask.
        v_slab[0] = (uint8_t *) dma_queue_pop(dma_q).dst;
        if (mask) {
            mask_vtcm[0] = (__fp16 *) dma_queue_pop(dma_q).dst;
        }

        const uint32_t total_iters = n_active_blocks * sh;
        uint32_t       step        = 0;
        uint32_t       h           = 0;
        uint32_t       prev_h      = 0;
        size_t         prev_ct     = 0;
        size_t         buf_idx     = 0;

        for (uint32_t iter = 0; iter < total_iters; ++iter) {
            const size_t   sbuf        = step & 1u;
            const size_t   next_buf    = buf_idx ^ 1u;
            const uint32_t kv_blk      = active_blocks[step];
            const uint32_t kv_start    = kv_blk * Bc;
            const uint32_t kv_rows     = hex_smin(Bc, nek1 - kv_start);
            const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

            // 1. V-prep for (step, h) directly from V slab.
            fa_phase_v_interleave(factx, kv_rows, v_slab_stride, v_slab[sbuf] + (size_t) h * size_v_row,
                                  factx->vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start, buf_idx);

            // 2. Push HMX O-update for iter - 1 (must precede next QK-dot to preserve FIFO pop order).
            if (iter > 0) {
                const uint32_t op = o_prev_idx[prev_h];
                ou_job[next_buf].o_curr           = o_tiles_base[op ^ 1u] + (size_t) prev_h * o_tile_elms;
                ou_job[next_buf].o_prev           = o_tiles_base[op]      + (size_t) prev_h * o_tile_elms;
                ou_job[next_buf].p_tiles          = factx->vtcm_p_tiles[next_buf];
                ou_job[next_buf].v_tiles          = factx->vtcm_v_tiles[next_buf];
                ou_job[next_buf].d_tiles          = factx->vtcm_d_tiles[next_buf];
                ou_job[next_buf].hmx_scales       = factx->vtcm_hmx_scales_id;
                ou_job[next_buf].tile_cmask       = NULL;
                ou_job[next_buf].n_row_tiles      = n_row_tiles;
                ou_job[next_buf].n_col_tiles      = prev_ct;
                ou_job[next_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                ou_job[next_buf].n_tiles_per_bc   = n_tiles_per_bc;
                ou_job[next_buf].DV               = DV_pad;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[next_buf]));
            }

            // 3. K-prep + launch QK-dot for iter + 1.
            if (iter + 1 < total_iters) {
                const uint32_t next_h    = (h + 1 == sh) ? 0 : (h + 1);
                const uint32_t next_step = (h + 1 == sh) ? (step + 1) : step;
                const size_t   next_sbuf = next_step & 1u;
                const uint32_t next_start = active_blocks[next_step] * Bc;
                const uint32_t next_rows  = hex_smin(Bc, nek1 - next_start);

                if (next_h == 0) {
                    k_slab[next_sbuf] = (uint8_t *) dma_queue_pop(dma_q).dst;
                }
                fa_phase_k_interleave(factx, next_rows, k_slab_stride, k_slab[next_sbuf] + (size_t) next_h * size_k_row,
                                      next_start, next_buf);

                qk_job[next_buf].q_tiles        = q_tiles_base + (size_t) next_h * q_tile_elms;
                qk_job[next_buf].k_tiles        = factx->vtcm_k_tiles[next_buf];
                qk_job[next_buf].s_tiles        = factx->vtcm_s_tiles[next_buf];
                qk_job[next_buf].tile_cmask     = NULL;
                qk_job[next_buf].n_row_tiles    = n_row_tiles;
                qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                qk_job[next_buf].hmx_scales     = factx->vtcm_hmx_scales_qk;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf]));
            }

            // 4. Wait QK-dot(step, h).
            hmx_queue_pop(hmx_q);

            // 5. Softmax + build_D for (step, h).
            factx->vtcm_m_vec = m_vec_base + (size_t) h * col_vec_vecs;
            factx->vtcm_l_vec = l_vec_base + (size_t) h * col_vec_vecs;

            fa_softmax_args_t sargs;
            memset(&sargs, 0, sizeof(sargs));
            sargs.factx                = factx;
            sargs.buf_idx              = buf_idx;
            sargs.kv_rows              = kv_rows;
            sargs.n_rows_g             = n_rows_g;
            sargs.n_col_tiles          = n_col_tiles;
            sargs.n_tiles_per_bc       = n_tiles_per_bc;
            sargs.n_row_tiles          = n_row_tiles;
            sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
            sargs.Bc                   = Bc;
            sargs.G                    = G;
            sargs.kv_head              = kv_head_min + h;
            sargs.kv_start             = kv_start;
            sargs.q_start              = q_start;
            sargs.ib3                  = ib3;
            sargs.has_alibi            = false;
            sargs.mask_is_binary       = false;
            sargs.mask                 = mask;
            sargs.mask_vtcm            = mask_vtcm[sbuf];
            sargs.mask_vtcm_row_stride = factx->mask_buf_row_stride;
            sargs.tile_cmask           = NULL;
            sargs.bias_idx             = NULL;
            sargs.slopes               = factx->vtcm_slopes;
            fa_phase_softmax_and_build_d(factx, &sargs, n_row_tiles, n_row_tiles_g_br);

            // 6. Wait O-update(iter - 1) and flip ping-pong index for prev_h.
            if (iter > 0) {
                hmx_queue_pop(hmx_q);
                o_prev_idx[prev_h] ^= 1u;
            }

            // 7. On last head of this KV block, advance V/mask slabs and prefetch step + 2.
            if (h + 1 == sh) {
                if (step + 1 < n_active_blocks) {
                    v_slab[sbuf ^ 1u] = (uint8_t *) dma_queue_pop(dma_q).dst;
                    if (mask) {
                        mask_vtcm[sbuf ^ 1u] = (__fp16 *) dma_queue_pop(dma_q).dst;
                    }
                }
                if (step + 2 < n_active_blocks) {
                    const uint32_t pf_start = active_blocks[step + 2] * Bc;
                    const uint32_t pf_rows  = hex_smin(Bc, nek1 - pf_start);
                    dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[sbuf], k_head_base + pf_start * k->nb[1]),
                                   k_slab_row_bytes, k->nb[1], k_slab_row_bytes, pf_rows);
                    dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[sbuf], v_head_base + pf_start * v->nb[1]),
                                   v_slab_row_bytes, v->nb[1], v_slab_row_bytes, pf_rows);
                    if (mask) {
                        const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + pf_start * sizeof(__fp16);
                        dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask->nb[1], pf_rows * sizeof(__fp16), n_rows_q);
                    }
                }
            }

            prev_h  = h;
            prev_ct = n_col_tiles;
            buf_idx = next_buf;
            if (++h == sh) {
                h = 0;
                ++step;
            }
        }

        // Epilogue: launch final O-update, overlap sinks update, then wait.
        const size_t   last_buf = buf_idx ^ 1u;
        const uint32_t op       = o_prev_idx[prev_h];
        ou_job[0].o_curr           = o_tiles_base[op ^ 1u] + (size_t) prev_h * o_tile_elms;
        ou_job[0].o_prev           = o_tiles_base[op]      + (size_t) prev_h * o_tile_elms;
        ou_job[0].p_tiles          = factx->vtcm_p_tiles[last_buf];
        ou_job[0].v_tiles          = factx->vtcm_v_tiles[last_buf];
        ou_job[0].d_tiles          = factx->vtcm_d_tiles[last_buf];
        ou_job[0].hmx_scales       = factx->vtcm_hmx_scales_id;
        ou_job[0].tile_cmask       = NULL;
        ou_job[0].n_row_tiles      = n_row_tiles;
        ou_job[0].n_col_tiles      = prev_ct;
        ou_job[0].n_row_tiles_g_br = n_row_tiles_g_br;
        ou_job[0].n_tiles_per_bc   = n_tiles_per_bc;
        ou_job[0].DV               = DV_pad;
        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[0]));

        if (factx->sinks) {
            htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
            for (uint32_t hi = 0; hi < sh; ++hi) {
                factx->vtcm_m_vec = m_vec_base + (size_t) hi * col_vec_vecs;
                factx->vtcm_l_vec = l_vec_base + (size_t) hi * col_vec_vecs;
                fa_apply_sinks_to_l(factx, n_row_tiles, kv_head_min + hi, n_rows_g);
            }
            htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
        }

        hmx_queue_pop(hmx_q);
        o_prev_idx[prev_h] ^= 1u;
    } else if (factx->sinks) {
        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
        for (uint32_t hi = 0; hi < sh; ++hi) {
            factx->vtcm_m_vec = m_vec_base + (size_t) hi * col_vec_vecs;
            factx->vtcm_l_vec = l_vec_base + (size_t) hi * col_vec_vecs;
            fa_apply_sinks_to_l(factx, n_row_tiles, kv_head_min + hi, n_rows_g);
        }
        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
    }

    // Store normalized O for all local KV heads.
    const uint32_t dma_cap_lim = dma_queue_capacity(dma_q) > 2 ? dma_queue_capacity(dma_q) - 2 : 1;
    for (uint32_t hi = 0; hi < sh; ++hi) {
        if (dma_queue_depth(dma_q) >= dma_cap_lim) {
            dma_queue_pop(dma_q);
        }
        factx->vtcm_m_vec = m_vec_base + (size_t) hi * col_vec_vecs;
        factx->vtcm_l_vec = l_vec_base + (size_t) hi * col_vec_vecs;
        const uint32_t op = o_prev_idx[hi];
        fa_phase_o_store(factx, dma_q, dst,
                         o_tiles_base[op] + (size_t) hi * o_tile_elms,
                         (uint8_t *) (o_tiles_base[op ^ 1u] + (size_t) hi * o_tile_elms),
                         q_start, kv_head_min + hi, ib3, n_rows_g, n_row_tiles_g_br);
    }
    dma_queue_flush(dma_q);

    factx->vtcm_q_tiles    = q_tiles_base;
    factx->vtcm_o_tiles[0] = o_tiles_base[0];
    factx->vtcm_o_tiles[1] = o_tiles_base[1];
    factx->vtcm_m_vec      = m_vec_base;
    factx->vtcm_l_vec      = l_vec_base;
}

// ============================================================================
// Core HMX flash attention algorithm (GQA-merged)
// ============================================================================

int hmx_flash_attn_ext(struct htp_ops_context * octx) {
    struct htp_thread_trace * tr_hvx = &octx->ctx->trace[0];
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = (octx->src[3] && octx->src[3]->data) ? octx->src[3] : NULL;
    const struct htp_tensor * dst  = octx->dst;

    struct htp_context * const ctx = octx->ctx;

    if (!ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // Dimensions
    const uint32_t neq0 = q->ne[0];  // head_dim (DK)
    const uint32_t neq1 = q->ne[1];  // n_tokens
    const uint32_t neq2 = q->ne[2];  // n_heads
    const uint32_t neq3 = q->ne[3];  // n_seqs

    const uint32_t nek1 = k->ne[1];  // kv_len

    const uint32_t nev0 = v->ne[0];  // head_dim (DV)

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    // HMX tiles head_dim in units of 64. head_dim need not be 64- (or 32-) aligned:
    // we can operate on DK/DV rounded up to 64 with tail lanes [D, D_pad) zero-filled.
    const uint32_t DK_pad = hex_round_up(DK, 64);
    const uint32_t DV_pad = hex_round_up(DV, 64);
    if (DK == 0 || DV == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const uint32_t n_kv_heads = k->ne[2];

    // ======== Build context ========
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx           = octx;
    factx.sinks          = octx->src[4];  // NULL if this op has no attention sinks
    factx.k              = k;
    factx.v              = v;
    factx.n_hvx          = kparams->n_hvx;
    factx.DK             = DK;
    factx.DV             = DV;
    factx.DK_pad         = DK_pad;
    factx.DV_pad         = DV_pad;
    factx.n_kv           = nek1;
    factx.n_kv_heads     = n_kv_heads;
    factx.n_heads        = neq2;
    factx.G              = kparams->G;
    factx.div_G          = kparams->u.hmx.div_G;
    factx.neq1           = neq1;
    factx.Br             = kparams->Br;
    factx.Bc             = kparams->Bc;
    factx.g_br           = kparams->u.hmx.g_br;
    factx.n_kv_blocks    = kparams->n_kv_blocks;
    factx.is_q_fp32      = (q->type == HTP_TYPE_F32);
    factx.is_dst_fp32    = (dst->type == HTP_TYPE_F32);
    factx.pipeline       = (kparams->flags & HTP_FA_FLAG_PIPELINE) != 0;
    factx.is_w8a8        = (kparams->kernel_type == HTP_FA_KERNEL_HMX_W8A8);
    factx.mask_broadcast = (kparams->flags & HTP_FA_FLAG_MASK_BCAST) != 0;
    factx.bias_mode      = htp_fa_bias_mode_from_flags(kparams->flags);
    if (mask) {
        factx.src3_div2  = kparams->src3_div2;
        factx.src3_div3  = kparams->src3_div3;
    }

    factx.has_softcap   = (kparams->logit_softcap != 0.0f);
    factx.scale         = (__fp16) kparams->scale;
    factx.scale_f32     = kparams->scale;
    factx.max_bias      = kparams->max_bias;
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t Br = factx.Br;
    const uint32_t Bc = factx.Bc;
    const uint32_t g_br = factx.g_br;
    const bool pipeline = factx.pipeline;
    const uint32_t n_hvx = factx.n_hvx;
    const uint32_t G = factx.G;

    // Multi-device: prefer head-parallel partitioning (each core owns a disjoint head
    // shard), falling back to Q-block (token) split when heads don't divide evenly.
    const uint32_t n_q_blocks = (neq1 + Br - 1) / Br;
    uint32_t q_start_min  = 0;
    uint32_t q_start_max  = neq1;
    uint32_t kv_head_min  = 0;
    uint32_t kv_head_max  = n_kv_heads;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;

        if (kparams->flags & HTP_FA_FLAG_TEAM_SPLIT) {
            // KV heads split across teams, Q-blocks split within a team
            uint32_t n_teams, team_size;
            htp_fa_mdev_teams(n_kv_heads, mdev_count, (kparams->flags & HTP_FA_FLAG_HEAD_SPLIT) != 0, &n_teams, &team_size);

            const uint32_t team        = mdev_idx / team_size;
            const uint32_t member      = mdev_idx - team * team_size;
            const uint32_t kv_per_team = n_kv_heads / n_teams;
            kv_head_min = team * kv_per_team;
            kv_head_max = kv_head_min + kv_per_team;

            const uint32_t base  = n_q_blocks / team_size;
            const uint32_t rem   = n_q_blocks - base * team_size;
            const uint32_t b0    = member * base + MIN(member, rem);
            const uint32_t nblk  = base + (member < rem ? 1 : 0);

            if (nblk == 0) {
                return HTP_STATUS_OK;
            }

            q_start_min = b0 * Br;
            q_start_max = MIN((b0 + nblk) * Br, neq1);
        } else if ((kparams->flags & HTP_FA_FLAG_HEAD_SPLIT) && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t kv_per_core = n_kv_heads / mdev_count;
            kv_head_min = mdev_idx * kv_per_core;
            kv_head_max = kv_head_min + kv_per_core;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_q_blocks, 1, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            const uint32_t block_start = range.start;
            const uint32_t block_end   = range.start + range.count;

            if (block_start >= block_end) {
                return HTP_STATUS_OK;
            }

            q_start_min = block_start * Br;
            q_start_max = MIN(block_end * Br, neq1);
        }
    }

    // ======== VTCM allocation (GQA-aware) ========
    // K/V row sizes drive the DMA descriptors (not the VTCM layout) and are used
    // throughout the KV loop below. The DMA copies only the real DK/DV columns; the
    // staging rows are padded to hold DK_pad/DV_pad columns (tail zero-filled below)
    // so the HMX interleave/tile logic can operate on 64-aligned head dims.
    // Build the VTCM layout once (shared with the host estimator) and place every
    // scratch buffer at its computed offset. Padded head dims size the HMX tiles.
    const uint32_t n_kv_local = kv_head_max - kv_head_min;
    const bool     kv_slab    = (kparams->flags & HTP_FA_FLAG_KV_SLAB) != 0 &&
                                n_kv_local >= 2 && n_kv_local <= FA_MAX_SLAB_HEADS;
    const struct hmx_fa_layout_params lp = {
        .kernel_type    = kparams->kernel_type,
        .q_type         = q->type,
        .gqa_factor     = G,
        .DK             = DK_pad,
        .DV             = DV_pad,
        .Br             = Br,
        .Bc             = Bc,
        .n_hvx          = n_hvx,
        .n_heads        = factx.n_heads,
        .pipeline       = pipeline,
        .has_mask       = mask != NULL,
        .mask_broadcast = factx.mask_broadcast,
        .has_sinks      = factx.sinks != NULL,
        .has_bias       = factx.bias_mode != HTP_FA_BIAS_NONE,
        .n_bins         = kparams->n_bins,
        .bias_es        = htp_fa_bias_elem_size(factx.bias_mode),
        .slab_heads     = kv_slab ? n_kv_local : 1,
    };
    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, &lp);

    if (L.total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t size_k_row        = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row        = htp_tensor_get_row_size(v->type, DV);
    const size_t size_k_row_padded = factx.is_w8a8 ? L.k_raw_row_padded : hex_round_up(DK_pad * sizeof(__fp16), 128);
    const size_t size_v_row_padded = factx.is_w8a8 ? L.v_raw_row_padded : hex_round_up(DV_pad * sizeof(__fp16), 128);

    uint8_t * const base = ctx->vtcm_base;

    factx.vtcm_q_dma          = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_dma);
    factx.vtcm_q_tiles        = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_tiles);
    factx.vtcm_o_tiles[0]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_o_tiles[0], !factx.is_w8a8);
    factx.vtcm_o_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_o_tiles[1], !factx.is_w8a8);
    factx.vtcm_k_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[0]);
    factx.vtcm_k_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[1]);
    factx.vtcm_v_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[0]);
    factx.vtcm_v_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[1]);
    factx.vtcm_k_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_tiles[0]);
    factx.vtcm_k_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_tiles[1], pipeline);
    factx.vtcm_v_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_tiles[0]);
    factx.vtcm_v_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_tiles[1], pipeline);
    factx.vtcm_s_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_s_tiles[0]);
    factx.vtcm_s_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_s_tiles[1], pipeline);
    factx.vtcm_p_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_p_tiles[0]);
    factx.vtcm_p_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_p_tiles[1], pipeline);
    factx.vtcm_d_tiles[0]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[0], !factx.is_w8a8);
    factx.vtcm_d_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[1], !factx.is_w8a8 && pipeline);
    factx.vtcm_m_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_m_vec);
    factx.vtcm_l_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_l_vec);
    factx.vtcm_s_rowmax       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_s_rowmax);
    factx.vtcm_p_rowsum       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_p_rowsum);
    factx.vtcm_row_bufs       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_row_bufs);
    factx.row_buf_stride      = L.row_buf_stride;
    factx.vtcm_hmx_scales_id  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_id);
    factx.vtcm_hmx_scales_qk  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_qk);
    factx.vtcm_mask_buf       = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_mask_buf, mask != NULL);
    factx.mask_buf_row_stride = L.mask_buf_row_stride;
    factx.q_tile_bytes        = L.q_tile_bytes;
    factx.k_tile_bytes        = L.k_tile_bytes;
    factx.o_tile_bytes        = L.o_tile_bytes;
    factx.col_vec_bytes       = L.col_vec_bytes;
    factx.d_tile_bytes        = L.d_tile_bytes;
    factx.group_b_bytes       = L.group_b_bytes;
    factx.o_f32_bytes         = L.o_f32_bytes;
    factx.vtcm_slopes         = VTCM_LAYOUT_PTR(__fp16, base, L.off_slopes);
    factx.vtcm_sinks          = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, factx.sinks != NULL);
    const bool use_bias       = (factx.bias_mode != HTP_FA_BIAS_NONE);
    factx.vtcm_bias_tab       = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t,    base, L.off_bias_tab,    use_bias);
    factx.vtcm_bias_idx[0]    = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t,    base, L.off_bias_idx[0], use_bias);
    factx.vtcm_bias_idx[1]    = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t,    base, L.off_bias_idx[1], use_bias && pipeline);
    factx.vtcm_bias_rows      = VTCM_LAYOUT_PTR_OPTIONAL(HVX_Vector, base, L.off_bias_rows,   use_bias);
    factx.bias_row_bytes      = L.bias_row_bytes;
    factx.bias_tok_bytes      = L.bias_tok_bytes;
    factx.bias_idx_row_bytes  = L.bias_idx_row_bytes;
    factx.bias_row_vecs       = L.bias_row_vecs;
    factx.vtcm_q_scales       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_q_scales, factx.is_w8a8);
    factx.vtcm_k_scales[0]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_k_scales[0], factx.is_w8a8);
    factx.vtcm_k_scales[1]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_k_scales[1], factx.is_w8a8 && pipeline);
    factx.vtcm_k_bias[0]      = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_bias[0], factx.is_w8a8);
    factx.vtcm_k_bias[1]      = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_bias[1], factx.is_w8a8 && pipeline);
    factx.vtcm_o_f32          = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_o_f32, factx.is_w8a8);
    factx.vtcm_do_tiles       = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_do_tiles, factx.is_w8a8);
    factx.vtcm_v_scales[0]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_v_scales[0], factx.is_w8a8);
    factx.vtcm_v_scales[1]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_v_scales[1], factx.is_w8a8 && pipeline);
    factx.vtcm_v_bias[0]      = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_bias[0], factx.is_w8a8);
    factx.vtcm_v_bias[1]      = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_bias[1], factx.is_w8a8 && pipeline);
    factx.vtcm_p_scales[0]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_p_scales[0], factx.is_w8a8);
    factx.vtcm_p_scales[1]    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_p_scales[1], factx.is_w8a8 && pipeline);
    factx.vtcm_exp_mdiff[0]   = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_exp_mdiff[0], factx.is_w8a8);
    factx.vtcm_exp_mdiff[1]   = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_exp_mdiff[1], factx.is_w8a8 && pipeline);
    factx.k_raw_row_padded    = L.k_raw_row_padded;
    factx.v_raw_row_padded    = L.v_raw_row_padded;

    const size_t m_line_bytes = L.m_line_bytes;  // used by the mask DMAs in the KV loop

    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) fa_get_ddr_spad(octx, sizeof(struct hmx_fa_ddr_spad) + factx.g_br * sizeof(__fp16));
    if (!ddr) {
        return HTP_STATUS_INTERNAL_ERR;
    }

    factx.ddr_slopes = ddr->slopes;
    factx.m_cache    = &octx->dma_cache_fa[0];
    if (mask && factx.mask_broadcast) {
        dma_cache_fa_init(factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);
    }

    // Head-dim padding: the K/V DMA staging buffers and the flat-Q buffer are laid out
    // with padded row strides (size_{k,v,q}_row_padded, covering D_pad columns) but the
    // DMA only writes the real D columns per row. Zero the whole staging buffers once up
    // front so tail lanes [D, D_pad) stay zero for all KV blocks. No-op when already aligned.
    if (DK_pad != DK || DV_pad != DV) {
        const size_t k_buf_bytes = (size_t) factx.Bc * size_k_row_padded;
        const size_t v_buf_bytes = (size_t) factx.Bc * size_v_row_padded;
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[0], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[1], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[0], 0, v_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[1], 0, v_buf_bytes);
    }

    // ======== Initialize HMX output scales ========
    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00)); // 1.0
    {
        union { __fp16 f; uint16_t u; } sc = { .f = factx.scale };
        hmx_init_column_scales(factx.vtcm_hmx_scales_qk, Q6_V_vsplat_R(sc.u));
    }

    // ======== DMA setup ========
    dma_queue * const dma_q = ctx->dma[0];

    if (factx.sinks) {
        dma_queue_push(dma_q, dma_make_data(factx.vtcm_sinks, factx.sinks->data), L.sinks_bytes, 0, factx.sinks->size, 1);
        dma_queue_pop(dma_q);
    }

    const size_t n_row_tiles_g_br = g_br / HMX_FP16_TILE_N_ROWS;
    const size_t n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;

    const size_t qo_element_size  = factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16);
    const bool   q_transposed     = q->nb[1] < q->nb[2];
    const size_t q_elem_row_bytes = factx.DK * qo_element_size;

    // ======== Reusable job descriptors for pipeline ========
    hmx_fa_qk_job_t       qk_job;
    hmx_fa_w8a8_qk_job_t  w8a8_qk_job;
    hmx_fa_w8a8_pv_job_t  w8a8_pv_job;
    hmx_fa_o_update_job_t ou_job;

    // ======== Main loop ========
    for (uint32_t ib3 = 0; ib3 < neq3; ++ib3) {
        const uint32_t im3 = mask ? fastmodulo(ib3, mask->ne[3], &factx.src3_div3) : 0;
        factx.bias_t0 = ib3 * neq1;
        for (uint32_t q_start = q_start_min; q_start < q_start_max; q_start += Br) {
            const uint32_t n_rows_q       = hex_smin(Br, neq1 - q_start);
            const size_t   n_rows_g       = n_rows_q * G;
            const size_t   g_br_actual    = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
            const size_t   n_row_tiles    = g_br_actual / HMX_FP16_TILE_N_ROWS;
            const uint32_t n_row_tiles_64 = (uint32_t) hmx_ceil_div(n_rows_g, HMX_W8A8_ACT_TILE_N_ROWS);

            uint16_t * active_blocks  = ddr->active_blocks;
            uint32_t   n_active_blocks = factx.n_kv_blocks;
            bool       mask_is_binary = false;
            const bool use_tile_cmask = (mask != NULL && factx.mask_broadcast && !factx.is_w8a8 &&
                                         n_rows_q > 1u && Bc <= 1024u && n_row_tiles <= FA_MAX_ROW_TILES &&
                                         factx.n_kv_blocks <= FA_MAX_KV_BLOCKS_CMASK);
            if (mask && factx.mask_broadcast && (use_tile_cmask || factx.n_kv_blocks > 1u)) {
                n_active_blocks = fa_scan_active_blocks(
                    dma_q, octx->ctx->hvx_queue, factx.n_hvx, mask, q_start, n_rows_q, G, (uint32_t) n_row_tiles, 0, im3, nek1, Bc,
                    factx.n_kv_blocks, factx.vtcm_k_tiles[0], factx.group_b_bytes, active_blocks,
                    use_tile_cmask ? ddr->tile_mask : NULL,
                    use_tile_cmask ? &mask_is_binary : NULL);
            } else {
                #pragma clang loop vectorize(disable)
                for (uint32_t b = 0; b < factx.n_kv_blocks; ++b) {
                    active_blocks[b] = (uint16_t) b;
                }
            }
            const uint32_t b0       = (n_active_blocks > 0) ? active_blocks[0] : 0;
            const uint32_t b0_start = b0 * Bc;
            const uint32_t b0_rows  = hex_smin(Bc, nek1 - b0_start);

            const uint32_t ik3 = fastdiv(ib3, &kparams->broadcast_rk3);
            const uint32_t iv3 = fastdiv(ib3, &kparams->broadcast_rv3);

            if (kv_slab && kv_head_min < kv_head_max) {
                hmx_flash_attn_ext_kv_slab(
                    &factx, dma_q, ctx->hmx_queue, q, k, v, mask, dst,
                    q_start, kv_head_min, kv_head_max, ib3, ik3, iv3, im3,
                    n_rows_q, n_rows_g, n_row_tiles, n_row_tiles_g_br, n_tiles_per_bc,
                    q_elem_row_bytes, q_transposed, active_blocks, n_active_blocks,
                    size_k_row, size_v_row, m_line_bytes);
                continue;
            }

            // Prologue: dummy O writeback + first kv_head Q/bias_tab/b0 DMAs.
            dma_queue_push(dma_q, dma_make_data(dst->data, factx.vtcm_o_tiles[0]), 0, 0, 0, 0);
            if (kv_head_min < kv_head_max) {
                fa_push_kv_head_init(dma_q, &factx, q, k, v, mask,
                                     q_start, kv_head_min, ib3, ik3, iv3, im3,
                                     n_rows_q, q_elem_row_bytes, q_transposed,
                                     n_active_blocks, b0_start, b0_rows,
                                     size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                     m_line_bytes);
            }

            for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
                const uint32_t ik2 = kv_head;
                const uint32_t iv2 = kv_head;

                // Pop previous kv_head's O writeback and current Q DMA.
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);

                // ---- Load Q block & Initialize per-block state ----
                fa_phase_q_load(&factx, q, q_start, n_rows_g);

                if (factx.bias_mode && n_active_blocks > 0) {
                    dma_queue_pop(dma_q); // bias table slab pushed behind Q
                }

                __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
                __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];

                // ---- KV block loop with DMA double-buffering ----
                size_t buf_idx = 0;

                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);
                fa_compute_slopes(&factx, kv_head, n_rows_g);
                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);

                const size_t k_src_stride = size_k_row_padded / sizeof(__fp16);
                const size_t v_src_stride = size_v_row_padded / sizeof(__fp16);

                hmx_queue_t hmx_q = ctx->hmx_queue;

                if (factx.pipeline) {
                    // Double-buffered job structs because HMX queue runs asynchronously
                    hmx_fa_qk_job_t qk_job[2];
                    hmx_fa_w8a8_qk_job_t w8a8_qk_job[2];
                    hmx_fa_w8a8_pv_job_t w8a8_pv_job[2];
                    hmx_fa_o_update_job_t ou_job[2];

                    // Prefetch second active block early if there are multiple active blocks
                    if (n_active_blocks > 1) {
                        fa_prefetch_block(dma_q, k, v, mask, active_blocks[1], Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                          ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, 1, &factx);
                    }

                    // Prep and start QK-dot(0)
                    void * curr_k0 = (void *) dma_queue_pop(dma_q).dst;
                    fa_phase_k_interleave(&factx, b0_rows, k_src_stride, curr_k0, b0_start, 0);

                    if (factx.is_w8a8) {
                        w8a8_qk_job[0].q_tiles        = (const uint8_t *) factx.vtcm_q_tiles;
                        w8a8_qk_job[0].k_tiles        = (const uint8_t *) factx.vtcm_k_tiles[0];
                        w8a8_qk_job[0].k_bias         = factx.vtcm_k_bias[0];
                        w8a8_qk_job[0].s_tiles        = (uint8_t *) factx.vtcm_s_tiles[0];
                        w8a8_qk_job[0].n_row_tiles_64 = n_row_tiles_64;
                        w8a8_qk_job[0].n_col_tiles    = (uint32_t) hmx_ceil_div(b0_rows, HMX_W8A8_TILE_N_COLS);
                        w8a8_qk_job[0].n_dot_tiles    = DK / 32;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_w8a8_qk_dot_worker, &w8a8_qk_job[0]));
                    } else {
                        qk_job[0].q_tiles        = factx.vtcm_q_tiles;
                        qk_job[0].k_tiles        = factx.vtcm_k_tiles[0];
                        qk_job[0].s_tiles        = factx.vtcm_s_tiles[0];
                        qk_job[0].tile_cmask     = use_tile_cmask ? ddr->tile_mask[b0] : NULL;
                        qk_job[0].n_row_tiles    = n_row_tiles;
                        qk_job[0].n_col_tiles    = hmx_ceil_div(b0_rows, HMX_FP16_TILE_N_COLS);
                        qk_job[0].n_dot_tiles    = DK_pad / 32;
                        qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
                        qk_job[0].hmx_scales     = factx.vtcm_hmx_scales_qk;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0]));
                    }

                    for (uint32_t step = 0; step < n_active_blocks; ++step) {
                        const uint32_t kv_blk      = active_blocks[step];
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

                        // ---- 1. Pop and run V-prep for current block ----
                        void * curr_v = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start, buf_idx);

                        // ---- 2. Pop and run mask-prep for current block ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }
                        const uint8_t * current_bias_idx = NULL;
                        if (factx.bias_mode) {
                            current_bias_idx = (const uint8_t *) dma_queue_pop(dma_q).dst;
                        }

                        // ---- 3. Start HMX O update / PV for step - 1 (reads P[1 - buf_idx], V[1 - buf_idx]) ----
                        // MUST be pushed before the next block's QK-dot: hmx_queue_pop() retires the
                        // oldest descriptor, so push order alone decides which pop waits for which job.
                        if (step > 0) {
                            const uint32_t prev_blk = active_blocks[step - 1];
                            const size_t   prev_buf = 1 - buf_idx;
                            const size_t   prev_ct  = hmx_ceil_div(hex_smin(Bc, nek1 - prev_blk * Bc), HMX_FP16_TILE_N_COLS);
                            if (factx.is_w8a8) {
                                w8a8_pv_job[prev_buf].p_tiles        = (const uint8_t *) factx.vtcm_p_tiles[prev_buf];
                                w8a8_pv_job[prev_buf].v_tiles        = (const uint8_t *) factx.vtcm_v_tiles[prev_buf];
                                w8a8_pv_job[prev_buf].v_bias         = factx.vtcm_v_bias[prev_buf];
                                w8a8_pv_job[prev_buf].do_tiles       = factx.vtcm_do_tiles;
                                w8a8_pv_job[prev_buf].n_row_tiles_64 = n_row_tiles_64;
                                w8a8_pv_job[prev_buf].n_v_tiles      = DV / HMX_W8A8_TILE_N_COLS;
                                w8a8_pv_job[prev_buf].n_dot_tiles    = (uint32_t) prev_ct;
                                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_w8a8_pv_worker, &w8a8_pv_job[prev_buf]));
                            } else {
                                ou_job[prev_buf].o_curr           = o_tile_curr;
                                ou_job[prev_buf].o_prev           = o_tile_prev;
                                ou_job[prev_buf].p_tiles          = factx.vtcm_p_tiles[prev_buf];
                                ou_job[prev_buf].v_tiles          = factx.vtcm_v_tiles[prev_buf];
                                ou_job[prev_buf].d_tiles          = factx.vtcm_d_tiles[prev_buf];
                                ou_job[prev_buf].hmx_scales       = factx.vtcm_hmx_scales_id;
                                ou_job[prev_buf].tile_cmask       = use_tile_cmask ? ddr->tile_mask[prev_blk] : NULL;
                                ou_job[prev_buf].n_row_tiles      = n_row_tiles;
                                ou_job[prev_buf].n_col_tiles      = prev_ct;
                                ou_job[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                                ou_job[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                                ou_job[prev_buf].DV               = DV_pad;
                                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[prev_buf]));
                            }
                        }

                        // ---- 4. Pop and run K-prep for next active block & push next QK-dot ----
                        if (step + 1 < n_active_blocks) {
                            const uint32_t next_blk   = active_blocks[step + 1];
                            const uint32_t next_start = next_blk * Bc;
                            const uint32_t next_rows  = hex_smin(Bc, nek1 - next_start);
                            const size_t   next_buf   = 1 - buf_idx;

                            void * next_k = (void *) dma_queue_pop(dma_q).dst;
                            fa_phase_k_interleave(&factx, next_rows, k_src_stride, next_k, next_start, next_buf);

                            if (factx.is_w8a8) {
                                w8a8_qk_job[next_buf].q_tiles        = (const uint8_t *) factx.vtcm_q_tiles;
                                w8a8_qk_job[next_buf].k_tiles        = (const uint8_t *) factx.vtcm_k_tiles[next_buf];
                                w8a8_qk_job[next_buf].k_bias         = factx.vtcm_k_bias[next_buf];
                                w8a8_qk_job[next_buf].s_tiles        = (uint8_t *) factx.vtcm_s_tiles[next_buf];
                                w8a8_qk_job[next_buf].n_row_tiles_64 = n_row_tiles_64;
                                w8a8_qk_job[next_buf].n_col_tiles    = (uint32_t) hmx_ceil_div(next_rows, HMX_W8A8_TILE_N_COLS);
                                w8a8_qk_job[next_buf].n_dot_tiles    = DK / 32;
                                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_w8a8_qk_dot_worker, &w8a8_qk_job[next_buf]));
                            } else {
                                qk_job[next_buf].q_tiles        = factx.vtcm_q_tiles;
                                qk_job[next_buf].k_tiles        = factx.vtcm_k_tiles[next_buf];
                                qk_job[next_buf].s_tiles        = factx.vtcm_s_tiles[next_buf];
                                qk_job[next_buf].tile_cmask     = use_tile_cmask ? ddr->tile_mask[next_blk] : NULL;
                                qk_job[next_buf].n_row_tiles    = n_row_tiles;
                                qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                                qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                                qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                                qk_job[next_buf].hmx_scales     = factx.vtcm_hmx_scales_qk;
                                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf]));
                            }
                        }

                        // ---- 5. Wait for current block's QK-dot to finish ----
                        hmx_queue_pop(hmx_q);

                        // ---- 6. Phase 2: softmax + build_D ----
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.buf_idx              = buf_idx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask_is_binary       = mask_is_binary;
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.tile_cmask           = use_tile_cmask ? ddr->tile_mask[kv_blk] : NULL;
                        sargs.bias_idx             = current_bias_idx;
                        sargs.slopes               = factx.vtcm_slopes;

                        // Run Softmax on HVX (blocking call)
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);

                        // Wait for HMX O update / PV for step - 1 to finish
                        if (step > 0) {
                            hmx_queue_pop(hmx_q);
                            if (factx.is_w8a8) {
                                fa_phase_w8a8_o_accum(&factx, 1 - buf_idx, n_rows_g, q_start, step == 1);
                            } else {
                                hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                            }
                        }

                        // Prefetch block step + 2
                        if (step + 2 < n_active_blocks) {
                            fa_prefetch_block(dma_q, k, v, mask, active_blocks[step + 2], Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                              ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, buf_idx, &factx);
                        }

                        buf_idx = 1 - buf_idx;
                    }

                    // Epilogue
                    if (n_active_blocks > 0) {
                        const uint32_t last_blk  = active_blocks[n_active_blocks - 1];
                        const size_t   last_cols = hmx_ceil_div(hex_smin(Bc, nek1 - last_blk * Bc), HMX_FP16_TILE_N_COLS);
                        const size_t   last_buf  = 1 - buf_idx;
                        if (factx.is_w8a8) {
                            w8a8_pv_job[0].p_tiles        = (const uint8_t *) factx.vtcm_p_tiles[last_buf];
                            w8a8_pv_job[0].v_tiles        = (const uint8_t *) factx.vtcm_v_tiles[last_buf];
                            w8a8_pv_job[0].v_bias         = factx.vtcm_v_bias[last_buf];
                            w8a8_pv_job[0].do_tiles       = factx.vtcm_do_tiles;
                            w8a8_pv_job[0].n_row_tiles_64 = n_row_tiles_64;
                            w8a8_pv_job[0].n_v_tiles      = DV / HMX_W8A8_TILE_N_COLS;
                            w8a8_pv_job[0].n_dot_tiles    = (uint32_t) last_cols;
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_w8a8_pv_worker, &w8a8_pv_job[0]));
                            hmx_queue_pop(hmx_q);
                            fa_phase_w8a8_o_accum(&factx, last_buf, n_rows_g, q_start, n_active_blocks == 1);
                        } else {
                            ou_job[0].o_curr           = o_tile_curr;
                            ou_job[0].o_prev           = o_tile_prev;
                            ou_job[0].p_tiles          = factx.vtcm_p_tiles[last_buf];
                            ou_job[0].v_tiles          = factx.vtcm_v_tiles[last_buf];
                            ou_job[0].d_tiles          = factx.vtcm_d_tiles[last_buf];
                            ou_job[0].hmx_scales       = factx.vtcm_hmx_scales_id;
                            ou_job[0].tile_cmask       = use_tile_cmask ? ddr->tile_mask[last_blk] : NULL;
                            ou_job[0].n_row_tiles      = n_row_tiles;
                            ou_job[0].n_col_tiles      = last_cols;
                            ou_job[0].n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job[0].n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job[0].DV               = DV_pad;
                            hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[0]));
                            if (factx.sinks) {
                                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                                fa_apply_sinks_to_l(&factx, n_row_tiles, kv_head, n_rows_g);
                                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                            }
                            hmx_queue_pop(hmx_q);

                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }
                    }

                } else {
                    // Fallback path
                    for (uint32_t step = 0; step < n_active_blocks; ++step) {
                        const uint32_t kv_blk      = active_blocks[step];
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

                        if (mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + kv_start * sizeof(__fp16);
                                dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, kv_start, kv_head, G, m_line_bytes, kv_rows, n_rows_q, &factx);
                            }
                        }
                        if (factx.bias_mode) {
                            fa_push_bias_idx_dma(dma_q, &factx, q_start, kv_start, kv_rows, n_rows_q, 0);
                        }

                        if (step + 1 < n_active_blocks) {
                            const uint32_t  prefetch_blk   = active_blocks[step + 1];
                            const uint32_t  prefetch_start = prefetch_blk * Bc;
                            const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
                            const size_t    prefetch_buf   = 1 - buf_idx;
                            const dma_addr_t k_prefetch_src = k->data + prefetch_start * k->nb[1] + ik2 * k->nb[2] + ik3 * k->nb[3];
                            dma_queue_push(dma_q, dma_make_data(factx.vtcm_k_fp16[prefetch_buf], k_prefetch_src), size_k_row_padded, k->nb[1], size_k_row, prefetch_rows);
                            const dma_addr_t v_prefetch_src = v->data + prefetch_start * v->nb[1] + iv2 * v->nb[2] + iv3 * v->nb[3];
                            dma_queue_push(dma_q, dma_make_data(factx.vtcm_v_fp16[prefetch_buf], v_prefetch_src), size_v_row_padded, v->nb[1], size_v_row, prefetch_rows);
                        }

                        // Wait for current K DMA and interleave
                        void * curr_k = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_k_interleave(&factx, kv_rows, k_src_stride, curr_k, kv_start, 0);

                        if (factx.is_w8a8) {
                            w8a8_qk_job.q_tiles        = (const uint8_t *) factx.vtcm_q_tiles;
                            w8a8_qk_job.k_tiles        = (const uint8_t *) factx.vtcm_k_tiles[0];
                            w8a8_qk_job.k_bias         = factx.vtcm_k_bias[0];
                            w8a8_qk_job.s_tiles        = (uint8_t *) factx.vtcm_s_tiles[0];
                            w8a8_qk_job.n_row_tiles_64 = n_row_tiles_64;
                            w8a8_qk_job.n_col_tiles    = (uint32_t) n_col_tiles;
                            w8a8_qk_job.n_dot_tiles    = DK / 32;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_w8a8_qk_dot_worker, &w8a8_qk_job));
                            hmx_queue_pop(ctx->hmx_queue);
                        } else {
                            qk_job.q_tiles        = factx.vtcm_q_tiles;
                            qk_job.k_tiles        = factx.vtcm_k_tiles[0];
                            qk_job.s_tiles        = factx.vtcm_s_tiles[0];
                            qk_job.tile_cmask     = use_tile_cmask ? ddr->tile_mask[kv_blk] : NULL;
                            qk_job.n_row_tiles    = n_row_tiles;
                            qk_job.n_col_tiles    = n_col_tiles;
                            qk_job.n_dot_tiles    = (size_t) (DK_pad / 32);
                            qk_job.n_tiles_per_bc = n_tiles_per_bc;
                            qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));
                            hmx_queue_pop(ctx->hmx_queue);
                        }

                        // Wait for current V DMA and interleave
                        void * curr_v = (void *) dma_queue_pop(dma_q).dst;
                        fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[0], n_tiles_per_bc, kv_start, 0);

                        // ---- Phase 3: softmax + build_D ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }
                        const uint8_t * current_bias_idx = NULL;
                        if (factx.bias_mode) {
                            current_bias_idx = (const uint8_t *) dma_queue_pop(dma_q).dst;
                        }

                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask_is_binary       = mask_is_binary;
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.tile_cmask           = use_tile_cmask ? ddr->tile_mask[kv_blk] : NULL;
                        sargs.bias_idx             = current_bias_idx;
                        sargs.slopes               = factx.vtcm_slopes;
                        fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br);

                        if (factx.is_w8a8) {
                            w8a8_pv_job.p_tiles        = (const uint8_t *) factx.vtcm_p_tiles[0];
                            w8a8_pv_job.v_tiles        = (const uint8_t *) factx.vtcm_v_tiles[0];
                            w8a8_pv_job.v_bias         = factx.vtcm_v_bias[0];
                            w8a8_pv_job.do_tiles       = factx.vtcm_do_tiles;
                            w8a8_pv_job.n_row_tiles_64 = n_row_tiles_64;
                            w8a8_pv_job.n_v_tiles      = DV / HMX_W8A8_TILE_N_COLS;
                            w8a8_pv_job.n_dot_tiles    = (uint32_t) n_col_tiles;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_w8a8_pv_worker, &w8a8_pv_job));
                            hmx_queue_pop(ctx->hmx_queue);
                            fa_phase_w8a8_o_accum(&factx, 0, n_rows_g, q_start, step == 0);
                        } else {
                            ou_job.o_curr           = o_tile_curr;
                            ou_job.o_prev           = o_tile_prev;
                            ou_job.p_tiles          = factx.vtcm_p_tiles[0];
                            ou_job.v_tiles          = factx.vtcm_v_tiles[0];
                            ou_job.d_tiles          = factx.vtcm_d_tiles[0];
                            ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                            ou_job.tile_cmask       = use_tile_cmask ? ddr->tile_mask[kv_blk] : NULL;
                            ou_job.n_row_tiles      = n_row_tiles;
                            ou_job.n_col_tiles      = n_col_tiles;
                            ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job.DV               = DV_pad;

                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                            if (step + 1 == n_active_blocks && factx.sinks) {
                                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                                fa_apply_sinks_to_l(&factx, n_row_tiles, kv_head, n_rows_g);
                                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                            }
                            hmx_queue_pop(ctx->hmx_queue);

                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }

                        buf_idx = 1 - buf_idx;
                    }
                }

                // ---- Final normalization & Store O block (via bypass DMA) ----
                if (factx.is_w8a8) {
                    fa_phase_w8a8_o_store(&factx, dma_q, dst, q_start, kv_head, ib3, n_rows_g);
                } else {
                    fa_phase_o_store(&factx, dma_q, dst, o_tile_prev, (uint8_t *) o_tile_curr, q_start, kv_head, ib3, n_rows_g, n_row_tiles_g_br);
                }

                // Enqueue DMAs for the next kv_head behind O writeback on dma_q.
                const uint32_t next_kv_head = kv_head + 1;
                const bool     has_next     = (next_kv_head < kv_head_max);

                if (has_next) {
                    fa_push_kv_head_init(dma_q, &factx, q, k, v, mask,
                                         q_start, next_kv_head, ib3, ik3, iv3, im3,
                                         n_rows_q, q_elem_row_bytes, q_transposed,
                                         n_active_blocks, b0_start, b0_rows,
                                         size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                         m_line_bytes);
                }
            }

            dma_queue_pop(dma_q);
        }
    }

    return HTP_STATUS_OK;
}

int op_flash_attn_ext(struct htp_ops_context * octx) {
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->kernel_type == HTP_FA_KERNEL_HMX_F16 || kparams->kernel_type == HTP_FA_KERNEL_HMX_W8A8) {
        return hmx_flash_attn_ext(octx);
    }

    struct htp_fa_context factx;
    factx.octx = octx;
    factx.k = k;
    factx.v = v;

    factx.src0_div21 = kparams->u.hvx.src0_div21;
    factx.src0_div1  = kparams->u.hvx.src0_div1;

    factx.broadcast_rk2 = kparams->broadcast_rk2;
    factx.broadcast_rk3 = kparams->broadcast_rk3;
    factx.broadcast_rv2 = kparams->broadcast_rv2;
    factx.broadcast_rv3 = kparams->broadcast_rv3;

    if (mask) {
        factx.src3_div2 = kparams->src3_div2;
        factx.src3_div3 = kparams->src3_div3;
    }

    const bool is_q_fp32    = (q->type == HTP_TYPE_F32);
    const bool use_q8_vrmpy = (k->type == HTP_TYPE_Q8_0 && k->ne[0] <= 2048u);
    if (use_q8_vrmpy) {
        factx.q_prep_fn    = is_q_fp32 ? fa_hvx_quant_q_f32_to_q8 : fa_hvx_quant_q_f16_to_q8;
        factx.k_prep_fn    = fa_hvx_prep_q8_0_k_block;
        factx.qk_dot_fn    = fa_hvx_dot_q8_0_rx32;
        factx.qk_dot_2h_fn = fa_hvx_dot_q8_0_rx32_2h;
    } else {
        factx.q_prep_fn    = is_q_fp32 ? fa_hvx_q_f32_to_f16 : NULL;
        factx.k_prep_fn    = (k->type == HTP_TYPE_Q8_0) ? fa_hvx_dequant_q8_0_block : NULL;
        factx.qk_dot_fn    = fa_hvx_dot_f16_rx32;
        factx.qk_dot_2h_fn = fa_hvx_dot_f16_rx32_2h;
    }
    factx.v_prep_fn = (v->type == HTP_TYPE_Q8_0) ? fa_hvx_dequant_q8_0_block : NULL;
    factx.size_q_row_padded = kparams->u.hvx.size_q_row_padded;
    factx.size_k_row_padded = kparams->u.hvx.size_k_row_padded;
    factx.size_v_row_padded = kparams->u.hvx.size_v_row_padded;

    factx.n_blocks = kparams->n_kv_blocks;

    factx.scale = kparams->scale;
    factx.max_bias = kparams->max_bias;
    factx.has_softcap = (kparams->logit_softcap != 0.0f);
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t n_head = q->ne[2];

    factx.ddr = (struct hvx_fa_ddr_spad *) fa_get_ddr_spad(octx, sizeof(struct hvx_fa_ddr_spad));
    if (!factx.ddr) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    factx.m_cache = octx->dma_cache_dm;

    for (uint32_t h = 0; h < n_head; ++h) {
        factx.ddr->slopes[h] = (__fp16) ((kparams->max_bias > 0.0f) ? alibi_slope(h, factx.n_head_log2, factx.m0, factx.m1) : 1.0f);
    }

    // total rows in q
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t neq3 = q->ne[3];
    const uint32_t total_qrows = neq1 * neq2 * neq3;

    uint32_t qrow_start    = 0;
    uint32_t qrows         = total_qrows;
    uint32_t kv_head_start = 0;
    uint32_t n_kv_local    = k->ne[2];

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;
        const uint32_t n_kv_heads = k->ne[2];

        // head range is contiguous in flat row space only when neq3 == 1
        if ((kparams->flags & HTP_FA_FLAG_HEAD_SPLIT) && neq3 == 1 && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t G              = kparams->G;
            const uint32_t kv_per_core    = n_kv_heads / mdev_count;
            const uint32_t heads_per_core = kv_per_core * G;
            const uint32_t head_start     = mdev_idx * heads_per_core;
            qrow_start    = head_start * neq1;
            qrows         = heads_per_core * neq1;
            kv_head_start = mdev_idx * kv_per_core;
            n_kv_local    = kv_per_core;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_qrows, 1, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            qrow_start = range.start;
            qrows      = range.count;
            n_kv_local = 0;
        }
    }

    if (qrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    factx.qrows         = qrows;
    factx.qrow_start    = qrow_start;
    factx.qrows_per_hvx = fastdiv(qrows + n_hvx - 1, &octx->n_hvx_div);
    factx.kv_head_start = kv_head_start;
    factx.n_kv_local    = n_kv_local;
    factx.G             = kparams->G;
    factx.splits_per_kv = 1;

    const bool has_mask  = (mask != NULL);
    const bool has_sinks = (octx->src[4] != NULL);

    factx.bias_mode = htp_fa_bias_mode_from_flags(kparams->flags);
    factx.n_bins    = kparams->n_bins;

    const struct hvx_fa_layout_params lp = {
        .q_type    = q->type,
        .DK        = k->ne[0],
        .DV        = v->ne[0],
        .n_heads   = n_head,
        .n_hvx     = n_hvx,
        .has_mask  = has_mask,
        .has_sinks = has_sinks,
        .has_bias  = factx.bias_mode != HTP_FA_BIAS_NONE,
        .n_bins    = kparams->n_bins,
        .bias_es   = htp_fa_bias_elem_size(factx.bias_mode),
    };
    struct hvx_fa_vtcm_layout L;
    hvx_fa_vtcm_layout_build(&L, &lp);

    if (L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    factx.size_q_block = L.size_q_block;
    factx.size_k_block = L.size_k_block;
    factx.size_v_block = L.size_v_block;
    factx.size_m_block = L.size_m_block;
    factx.size_vkq_acc = L.size_vkq_acc;

    uint8_t * const base = octx->ctx->vtcm_base;

    factx.spad_q               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_q);
    factx.spad_k               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_k);
    factx.spad_v               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_v);
    factx.spad_m               = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_m, has_mask);
    factx.spad_a               = VTCM_LAYOUT_PTR(uint8_t, base, L.off_a);
    factx.spad_sinks           = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, has_sinks);
    const bool use_bias        = (factx.bias_mode != HTP_FA_BIAS_NONE);
    factx.spad_bias_tab        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_bias_tab, use_bias);
    factx.spad_bias_idx        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_bias_idx, use_bias);
    factx.spad_bias_scr        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_bias_scr, use_bias);
    factx.size_bias_row        = L.size_bias_row;
    factx.size_bias_tab        = L.size_bias_tab;
    factx.size_bias_idx        = L.size_bias_idx;
    factx.size_bias_scr        = L.size_bias_scr;
    factx.n_active_blocks      = factx.n_blocks;
    factx.shared_active_blocks = false;

    if (has_mask && neq1 == 1 && neq3 == 1 && mask->ne[2] == 1 && factx.n_blocks > 1 && factx.n_blocks <= FA_MAX_KV_BLOCKS) {
        factx.n_active_blocks = fa_scan_active_blocks(
            octx->ctx->dma[0], octx->ctx->hvx_queue, octx->ctx->n_hvx, mask, 0, 1, 1, 1, 0, 0, k->ne[1], FLASH_ATTN_BLOCK_SIZE,
            factx.n_blocks, factx.spad_k, factx.size_k_block * 2, factx.ddr->active_blocks, NULL, NULL);
        factx.shared_active_blocks = true;
    }

    if (has_sinks) {
        const struct htp_tensor * sinks = octx->src[4];
        dma_queue * dma_q = octx->ctx->dma[0];
        dma_queue_push(dma_q, dma_make_data(factx.spad_sinks, sinks->data), L.size_sinks, 0, sinks->size, 1);
        dma_queue_pop(dma_q);
    }

    const bool can_split_kv =
        (neq1 == 1) &&
        (neq3 == 1) &&
        (k->ne[2] == v->ne[2]) &&
        (!has_mask || mask->ne[2] == 1) &&
        (n_kv_local > 0 && n_kv_local < n_hvx) &&
        (factx.G > 0 && factx.G <= FA_HVX_G_MAX) &&
        (factx.n_active_blocks >= 4);

    if (can_split_kv) {
        const uint32_t max_splits = MIN(n_hvx / n_kv_local, factx.n_active_blocks / 2);
        if (max_splits >= 2) {
            factx.splits_per_kv = max_splits;
            const uint32_t n_workers = n_kv_local * max_splits;
            const uint32_t n_merge   = MIN(n_hvx, n_kv_local * factx.G);
            const work_queue_func_t split_fn =
                (factx.bias_mode == HTP_FA_BIAS_F32) ? flash_attn_ext_f16_split_kv_thread_bias_f32 :
                (factx.bias_mode == HTP_FA_BIAS_F16) ? flash_attn_ext_f16_split_kv_thread_bias_f16 :
                                                       flash_attn_ext_f16_split_kv_thread;
            work_queue_run(octx->ctx->hvx_queue, split_fn, &factx, n_workers);
            work_queue_run(octx->ctx->hvx_queue, flash_attn_ext_f16_split_merge_thread, &factx, n_merge);
            return HTP_STATUS_OK;
        }
    }

    const work_queue_func_t thread_fn =
        (factx.bias_mode == HTP_FA_BIAS_F32) ? flash_attn_ext_f16_thread_bias_f32 :
        (factx.bias_mode == HTP_FA_BIAS_F16) ? flash_attn_ext_f16_thread_bias_f16 :
                                               flash_attn_ext_f16_thread;
    work_queue_run(octx->ctx->hvx_queue, thread_fn, &factx, n_hvx);

    return HTP_STATUS_OK;
}

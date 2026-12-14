#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include <assert.h>
#include <HAP_farf.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "htp-base.h"
#include "hmx-ops.h"
#include "hvx-ops.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "qwen4-npu.h"

// ---------------------------------------------------------------------------
// HMX FlashAttention prefill
// ---------------------------------------------------------------------------

struct hmx_fa_ddr_spad {
    uint16_t active_blocks[FA_MAX_KV_BLOCKS];
    uint32_t tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES];
};

struct hmx_fa_context {
    struct htp_context * ctx;
    bool         pipeline;
    bool         kv_is_q8;
    uint32_t     n_hvx;

    uint32_t     n_kv;
    uint32_t     n_kv_blocks;
    uint32_t     neq1;

    uint32_t     Br;
    uint32_t     Bc;
    uint32_t     g_br;
    struct fastdiv_values div_G;

    uint64_t     dst_addr;

    __fp16 *     vtcm_q_dma;
    __fp16 *     vtcm_q_tiles;
    __fp16 *     vtcm_o_tiles[2];
    __fp16 *     vtcm_k_fp16[2];
    __fp16 *     vtcm_v_fp16[2];
    uint8_t *    vtcm_k_q8[2];
    uint8_t *    vtcm_v_q8[2];
    __fp16 *     vtcm_k_d[2];
    __fp16 *     vtcm_v_d[2];
    __fp16 *     vtcm_k_tiles[2];
    __fp16 *     vtcm_v_tiles[2];
    __fp16 *     vtcm_s_tiles[2];
    __fp16 *     vtcm_p_tiles[2];
    __fp16 *     vtcm_d_tiles[2];
    HVX_Vector * vtcm_m_vec;
    HVX_Vector * vtcm_l_vec;
    HVX_Vector * vtcm_row_bufs;
    uint8_t *    vtcm_hmx_scales_id;
    uint8_t *    vtcm_hmx_scales_qk;
    __fp16 *     vtcm_mask_buf;
    size_t       row_buf_stride;
    size_t       mask_buf_row_stride;
    size_t       q_tile_bytes;
    size_t       k_tile_bytes;
    size_t       o_tile_bytes;
    size_t       col_vec_bytes;
    size_t       d_tile_bytes;
    size_t       group_b_bytes;
    dma_cache_fa * m_cache;
    q35_spmd_fn_t  k_interleave_fn;
    q35_spmd_fn_t  v_interleave_fn;
};

static __attribute__((noinline)) int fa_select_tiling(
        uint32_t   n_q,
        uint32_t   n_kv_padded,
        uint32_t   sess_n_hvx,
        size_t     vtcm_budget,
        bool       kv_is_q8,
        uint32_t * br_out,
        uint32_t * bc_out,
        uint32_t * n_kv_blocks_out,
        uint32_t * n_hvx_out,
        bool *     pipeline_out) {
    const size_t G            = Q35_ATTN_GQA_RATIO;
    const size_t DK           = Q35_ATTN_D_HEAD;
    const size_t DV           = Q35_ATTN_D_HEAD;
    const size_t br_unit      = HMX_FP16_TILE_N_ROWS / G;
    const size_t bc_unit      = HMX_FP16_TILE_N_COLS * 2;
    const bool   can_pipeline = (n_kv_padded >= FA_MIN_KV_BLOCKS * bc_unit && sess_n_hvx >= 2);

    size_t Br_max       = n_q >= br_unit ? hex_align_down(n_q, br_unit) : br_unit;
    if (Br_max > FA_MAX_ROW_TILES * br_unit) {
        Br_max = FA_MAX_ROW_TILES * br_unit;
    }
    size_t Bc_limit     = can_pipeline ? hex_align_down(n_kv_padded / FA_MIN_KV_BLOCKS, bc_unit) :
                                         (n_kv_padded >= bc_unit ? hex_align_down(n_kv_padded, bc_unit) : bc_unit);
    // Cap Bc at 1024 (32 col tiles) to fit single HMX_LOAD_MPY_DEEP_F16 (64 KB) and 32-bit tile_mask.
    if (Bc_limit > 1024 && n_kv_padded <= 1024u * FA_MAX_KV_BLOCKS) {
        Bc_limit = 1024;
    }

    const size_t c_q_fixed   = 800;
    const size_t c_iter_base = 200;
    const size_t c_softmax   = 150;

    size_t best_cost = SIZE_MAX, best_mn = 0;
    size_t best_Br = 0, best_Bc = 0;

    for (size_t Br = Br_max; Br >= br_unit; Br -= br_unit) {
        for (size_t Bc = Bc_limit; Bc >= bc_unit; Bc -= bc_unit) {
            struct hmx_fa_vtcm_layout L;
            hmx_fa_vtcm_layout_build(&L, G, DK, DV, Br, Bc, sess_n_hvx, can_pipeline, kv_is_q8);
            if (L.total_bytes <= vtcm_budget) {
                const size_t q_blocks     = (n_q + Br - 1) / Br;
                const size_t kv_blocks    = (n_kv_padded + Bc - 1) / Bc;
                const size_t actual_hvx   = (kv_blocks >= 3 && sess_n_hvx >= 2) ? sess_n_hvx : 1;
                const size_t n_rows_g     = Br * G;
                const size_t n_half_tiles = (n_rows_g + 15) / 16;
                const size_t n_use        = n_half_tiles < actual_hvx ? n_half_tiles : actual_hvx;
                const size_t halves_per_t = n_use > 0 ? (n_half_tiles + n_use - 1) / n_use : 1;

                const size_t c_iter_actual = c_iter_base + c_softmax * halves_per_t;
                const size_t cost          = q_blocks * (c_q_fixed + kv_blocks * c_iter_actual);
                const size_t mn            = Br * Bc;

                if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
                    best_cost = cost;
                    best_mn   = mn;
                    best_Br   = Br;
                    best_Bc   = Bc;
                }
                break;
            }
        }
        if (Br == br_unit) {
            break;
        }
    }

    if (best_Br == 0 || best_Bc == 0) {
        return -1;
    }

    const uint32_t n_kv_blocks = (uint32_t) ((n_kv_padded + best_Bc - 1) / best_Bc);
    if (n_kv_blocks > FA_MAX_KV_BLOCKS) {
        return -1;
    }

    const bool pipe = (n_kv_blocks >= FA_MIN_KV_BLOCKS && sess_n_hvx >= 2);
    *br_out          = (uint32_t) best_Br;
    *bc_out          = (uint32_t) best_Bc;
    *n_kv_blocks_out = n_kv_blocks;
    *n_hvx_out       = pipe ? sess_n_hvx : 1u;
    *pipeline_out    = pipe;
    return 0;
}

static __attribute__((noinline)) void fa_scan_mask_strip_hvx(
        const uint8_t * m_buf,
        size_t          row_stride,
        uint32_t        r_base,
        uint32_t        strip_rows,
        uint32_t        nek1,
        uint32_t        Bc,
        uint32_t        b_start,
        uint32_t        b_end,
        uint32_t        tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES]) {
    const uint32_t   rows_per_rtile = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;
    const HVX_Vector v_ninf         = Q6_Vh_vsplat_R(0xFC00);

    for (uint32_t r_off = 0u; r_off < strip_rows; r_off += rows_per_rtile) {
        const uint32_t  rt    = (r_base + r_off) / rows_per_rtile;
        const uint32_t  n_rq  = MIN(rows_per_rtile, strip_rows - r_off);
        const uint8_t * r_ptr = m_buf + (size_t) r_off * row_stride;

        for (uint32_t b = b_start; b < b_end; ++b) {
            const uint32_t col0 = b * Bc;
            const uint32_t cols = MIN(Bc, nek1 - col0);
            uint32_t cmask = 0u;

            #pragma clang loop unroll(disable)
            for (uint32_t c = 0u; c < cols; c += 64u) {
                const uint32_t  col_off = col0 + c;
                HVX_Vector      v_diff  = Q6_V_vzero();
                const uint8_t * rp      = r_ptr;
                #pragma clang loop unroll(disable)
                for (uint32_t rq = 0u; rq < n_rq; ++rq) {
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vxor_VV(*(const HVX_Vector *) ((const __fp16 *) rp + col_off), v_ninf));
                    rp += row_stride;
                }

                const uint32_t rem = cols - c;
                if (rem < 64u) {
                    const HVX_VectorPred q_rem = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                    v_diff = Q6_V_vand_QV(q_rem, v_diff);
                }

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

            tile_mask[b][rt] = cmask;
        }
    }
}

typedef struct {
    const uint8_t *       m_buf;
    size_t                row_stride;
    uint32_t              r_base;
    uint32_t              strip_rows;
    uint32_t              nek1;
    uint32_t              Bc;
    uint32_t              n_kv_blocks;
    uint32_t              (*tile_mask)[FA_MAX_ROW_TILES];
    bool                  split_rows;
    struct fastdiv_values div_n;
} fa_scan_mask_args_t;

static void fa_scan_mask_strip_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    fa_scan_mask_args_t * args = (fa_scan_mask_args_t *) data;
    const uint32_t        rpr  = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;

    if (args->split_rows) {
        const uint32_t n_grp = (args->strip_rows + rpr - 1u) / rpr;
        const uint32_t per_t = fastdiv(n_grp + n - 1u, &args->div_n);
        const uint32_t g0    = i * per_t;
        if (g0 >= n_grp) {
            return;
        }
        const uint32_t r0 = g0 * rpr;
        const uint32_t r1 = MIN(args->strip_rows, (g0 + per_t) * rpr);
        fa_scan_mask_strip_hvx(args->m_buf + (size_t) r0 * args->row_stride, args->row_stride,
                               args->r_base + r0, r1 - r0, args->nek1, args->Bc, 0u, args->n_kv_blocks,
                               args->tile_mask);
    } else {
        const uint32_t per_t = fastdiv(args->n_kv_blocks + n - 1u, &args->div_n);
        const uint32_t b0    = i * per_t;
        if (b0 >= args->n_kv_blocks) {
            return;
        }
        const uint32_t b1 = MIN(args->n_kv_blocks, b0 + per_t);
        fa_scan_mask_strip_hvx(args->m_buf, args->row_stride,
                               args->r_base, args->strip_rows, args->nek1, args->Bc, b0, b1,
                               args->tile_mask);
    }
}

static __attribute__((noinline)) uint32_t fa_scan_active_blocks(
        struct htp_context * ctx,
        dma_queue *          dma_q,
        uint32_t             n_hvx,
        uint64_t             mask_addr,
        uint32_t             mask_nb1,
        uint32_t             q_start,
        uint32_t             n_rows_q,
        uint32_t             n_row_tiles,
        uint32_t             nek1,
        uint32_t             Bc,
        uint32_t             n_kv_blocks,
        void *               vtcm_scratch,
        size_t               scratch_bytes,
        uint16_t *           active_blocks,
        uint32_t             tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES]) {
    const uint32_t rows_per_rtile = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;
    const size_t   row_bytes      = (size_t) nek1 * sizeof(__fp16);
    const size_t   row_stride     = hex_round_up(row_bytes, 128);

    if (n_kv_blocks == 0u || n_kv_blocks > FA_MAX_KV_BLOCKS ||
        Bc > 1024u || n_row_tiles > FA_MAX_ROW_TILES ||
        (size_t) rows_per_rtile * row_stride > scratch_bytes) {
        const uint32_t nb = MIN(n_kv_blocks, FA_MAX_KV_BLOCKS);
        const uint32_t nr = MIN(n_row_tiles, FA_MAX_ROW_TILES);
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0u; b < nb; ++b) {
            active_blocks[b] = (uint16_t) b;
            memset(tile_mask[b], 0xFF, nr * sizeof(uint32_t));
        }
        return nb;
    }

    uint32_t max_strip_rows = hex_align_up(n_rows_q, rows_per_rtile);
    while (max_strip_rows > rows_per_rtile && (size_t) max_strip_rows * row_stride > scratch_bytes) {
        max_strip_rows = (max_strip_rows >> 1) & ~(rows_per_rtile - 1u);
        if (max_strip_rows < rows_per_rtile) {
            max_strip_rows = rows_per_rtile;
        }
    }

    for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
        memset(tile_mask[b], 0, n_row_tiles * sizeof(uint32_t));
    }

    for (uint32_t r_base = 0u; r_base < n_rows_q; r_base += max_strip_rows) {
        const uint32_t   strip_rows = MIN(max_strip_rows, n_rows_q - r_base);
        const dma_addr_t m_src      = mask_addr + (uint64_t) (q_start + r_base) * mask_nb1;
        dma_queue_push(dma_q, dma_make_data(vtcm_scratch, m_src), row_stride, mask_nb1, row_bytes, strip_rows);
        const uint8_t * m_buf = (const uint8_t *) dma_queue_pop(dma_q).dst;

        const uint32_t n_rgrp     = (strip_rows + rows_per_rtile - 1u) / rows_per_rtile;
        const bool     split_rows = (n_rgrp >= n_kv_blocks);
        const uint32_t n_work     = split_rows ? n_rgrp : n_kv_blocks;
        const uint32_t n_use      = (n_hvx > 1u && (size_t) strip_rows * nek1 >= 8192u) ? MIN(n_hvx, n_work) : 1u;

        if (n_use > 1u) {
            fa_scan_mask_args_t sargs = {
                .m_buf       = m_buf,
                .row_stride  = row_stride,
                .r_base      = r_base,
                .strip_rows  = strip_rows,
                .nek1        = nek1,
                .Bc          = Bc,
                .n_kv_blocks = n_kv_blocks,
                .tile_mask   = tile_mask,
                .split_rows  = split_rows,
                .div_n       = ctx->n_hvx_divs[n_use],
            };
            q35_spmd_run(ctx, fa_scan_mask_strip_worker, &sargs, n_use);
        } else {
            fa_scan_mask_strip_hvx(m_buf, row_stride, r_base, strip_rows, nek1, Bc, 0u, n_kv_blocks, tile_mask);
        }
    }

    uint32_t n_active = 0u;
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

    if (n_active == 0u && n_kv_blocks > 0u) {
        active_blocks[0] = 0u;
        n_active = 1u;
    }
    return n_active;
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
}
#else
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return hvx_vec_mul_f16_f16(a, b);
}
#endif

static __attribute__((noinline)) void fa_k_dequant_interleave_q8(
        __fp16 * restrict        vtcm_dst,
        const uint8_t * restrict src_q8,
        const __fp16 * restrict  src_d,
        uint32_t                 n_cols,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const uint32_t   n_k_tiles   = Q35_ATTN_D_HEAD >> 5;
    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t     pair_region = (size_t) (2u * HMX_FP16_TILE_SIZE - 1u);
    const size_t     dst_step    = 2u * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t   ct       = r >> 5;
        const uint32_t   local_r  = r & 31u;
        const bool       r1_valid = (r + 1u) < end_row && (r + 1u) < n_cols;
        const HVX_Vector v_off0   = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4u)));
        const HVX_Vector v_off1   = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        __fp16 *         tb       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

        const HVX_Vector     vd0  = hvx_vmemu(src_d + (size_t) r * 8u);
        const HVX_Vector *   vq0  = (const HVX_Vector *) (src_q8 + (size_t) r * 256u);
        const HVX_VectorPair qh00 = Q6_Wh_vunpack_Vb(vq0[0]);
        const HVX_VectorPair qh01 = Q6_Wh_vunpack_Vb(vq0[1]);

        const HVX_Vector a0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh00)), hvx_vec_repl_2x_f16(vd0));
        const HVX_Vector a1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh00)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 4)));
        const HVX_Vector a2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 8)));
        const HVX_Vector a3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 12)));

        HVX_Vector b0 = vzero, b1 = vzero, b2 = vzero, b3 = vzero;
        if (r1_valid) {
            const HVX_Vector     vd1  = Q6_V_vror_VR(vd0, 16);
            const HVX_Vector *   vq1  = (const HVX_Vector *) (src_q8 + (size_t) (r + 1u) * 256u);
            const HVX_VectorPair qh10 = Q6_Wh_vunpack_Vb(vq1[0]);
            const HVX_VectorPair qh11 = Q6_Wh_vunpack_Vb(vq1[1]);
            b0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh10)), hvx_vec_repl_2x_f16(vd1));
            b1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh10)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 4)));
            b2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 8)));
            b3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 12)));
        }

        Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off0, a0);
        Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off1, b0);
        Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off0, a1);
        Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off1, b1);
        Q6_vscatter_RMVwV((size_t) (tb + 2u * dst_step), pair_region, v_off0, a2);
        Q6_vscatter_RMVwV((size_t) (tb + 2u * dst_step), pair_region, v_off1, b2);
        Q6_vscatter_RMVwV((size_t) (tb + 3u * dst_step), pair_region, v_off0, a3);
        Q6_vscatter_RMVwV((size_t) (tb + 3u * dst_step), pair_region, v_off1, b3);
    }
    hvx_gather_sync(vtcm_dst);
}

static __attribute__((noinline)) void fa_v_dequant_interleave_q8(
        __fp16 * restrict        tiles_out,
        const uint8_t * restrict src_q8,
        const __fp16 * restrict  src_d,
        uint32_t                 n_rows,
        uint32_t                 n_row_tiles,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const size_t     tile_stride = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const bool     r1_valid = (r + 1u) < end_row && (r + 1u) < n_rows;
        const uint32_t r0       = r >> 5;
        const uint32_t r1_half  = (r & 31u) >> 1;
        __fp16 *       tb       = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;

        const HVX_Vector     vd0  = hvx_vmemu(src_d + (size_t) r * 8u);
        const HVX_Vector *   vq0  = (const HVX_Vector *) (src_q8 + (size_t) r * 256u);
        const HVX_VectorPair qh00 = Q6_Wh_vunpack_Vb(vq0[0]);
        const HVX_VectorPair qh01 = Q6_Wh_vunpack_Vb(vq0[1]);

        const HVX_Vector a0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh00)), hvx_vec_repl_2x_f16(vd0));
        const HVX_Vector a1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh00)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 4)));
        const HVX_Vector a2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 8)));
        const HVX_Vector a3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 12)));

        HVX_Vector b0 = vzero, b1 = vzero, b2 = vzero, b3 = vzero;
        if (r1_valid) {
            const HVX_Vector     vd1  = Q6_V_vror_VR(vd0, 16);
            const HVX_Vector *   vq1  = (const HVX_Vector *) (src_q8 + (size_t) (r + 1u) * 256u);
            const HVX_VectorPair qh10 = Q6_Wh_vunpack_Vb(vq1[0]);
            const HVX_VectorPair qh11 = Q6_Wh_vunpack_Vb(vq1[1]);
            b0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh10)), hvx_vec_repl_2x_f16(vd1));
            b1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh10)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 4)));
            b2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 8)));
            b3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 12)));
        }

        const HVX_VectorPair vp0 = Q6_W_vshuff_VVR(b0, a0, -2);
        ((HVX_Vector *) (tb + 0u * tile_stride))[r1_half] = Q6_V_lo_W(vp0);
        ((HVX_Vector *) (tb + 1u * tile_stride))[r1_half] = Q6_V_hi_W(vp0);

        const HVX_VectorPair vp1 = Q6_W_vshuff_VVR(b1, a1, -2);
        ((HVX_Vector *) (tb + 2u * tile_stride))[r1_half] = Q6_V_lo_W(vp1);
        ((HVX_Vector *) (tb + 3u * tile_stride))[r1_half] = Q6_V_hi_W(vp1);

        const HVX_VectorPair vp2 = Q6_W_vshuff_VVR(b2, a2, -2);
        ((HVX_Vector *) (tb + 4u * tile_stride))[r1_half] = Q6_V_lo_W(vp2);
        ((HVX_Vector *) (tb + 5u * tile_stride))[r1_half] = Q6_V_hi_W(vp2);

        const HVX_VectorPair vp3 = Q6_W_vshuff_VVR(b3, a3, -2);
        ((HVX_Vector *) (tb + 6u * tile_stride))[r1_half] = Q6_V_lo_W(vp3);
        ((HVX_Vector *) (tb + 7u * tile_stride))[r1_half] = Q6_V_hi_W(vp3);
    }
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  curr_k;
    const __fp16 *          curr_k_d;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_k_int_args_t;

static inline void fa_k_interleave_thread_impl(const htp_thread_t * th, unsigned int n, unsigned int i, void * data, const bool kv_is_q8) {
    (void) n;
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (kv_is_q8) {
        fa_k_dequant_interleave_q8(factx->vtcm_k_tiles[args->buf_idx],
                                   (const uint8_t *) args->curr_k, args->curr_k_d,
                                   total_rows, start, end);
    } else {
        hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k,
                                     total_rows, Q35_ATTN_D_HEAD, args->src_stride, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_k_interleave_thread_q8(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_interleave_thread_impl(th, n, i, data, true);
}

static void fa_k_interleave_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_interleave_thread_impl(th, n, i, data, false);
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, uint32_t kv_rows, size_t src_stride, void * curr_k, const __fp16 * curr_k_d, uint32_t kv_start, size_t buf_idx) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && kv_rows >= factx->n_hvx * 2) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up((n == 1) ? kv_rows : fastdiv(kv_rows + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    fa_k_int_args_t args = { factx, kv_rows, src_stride, curr_k, curr_k_d, kv_start, rows_per_t, buf_idx };
    q35_spmd_run(factx->ctx, factx->k_interleave_fn, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  v_src;
    const __fp16 *          v_d_src;
    void *                  v_tiles_dst;
    size_t                  n_col_tiles;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_v_int_args_t;

static inline void fa_v_interleave_thread_impl(const htp_thread_t * th, unsigned int n, unsigned int i, void * data, const bool kv_is_q8) {
    (void) n;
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
    if (kv_is_q8) {
        fa_v_dequant_interleave_q8(v_tiles_dst, (const uint8_t *) args->v_src, args->v_d_src,
                                   total_rows, (uint32_t) args->n_col_tiles, start, end);
    } else {
        hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, Q35_ATTN_D_HEAD,
                                     args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_v_interleave_thread_q8(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_interleave_thread_impl(th, n, i, data, true);
}

static void fa_v_interleave_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_interleave_thread_impl(th, n, i, data, false);
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  uint32_t                kv_rows,
                                  size_t                  src_stride,
                                  void *                  v_src,
                                  const __fp16 *          v_d_src,
                                  void *                  v_tiles_dst,
                                  size_t                  n_col_tiles,
                                  uint32_t                kv_start,
                                  size_t                  buf_idx) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && kv_rows >= factx->n_hvx * 2) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up((n == 1) ? kv_rows : fastdiv(kv_rows + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    fa_v_int_args_t args = { factx, kv_rows, src_stride, v_src, v_d_src, v_tiles_dst, n_col_tiles, kv_start, rows_per_t, buf_idx };
    q35_spmd_run(factx->ctx, factx->v_interleave_fn, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                q_start;
    size_t                  n_rows_g;
    size_t                  rows_per_t;
    size_t                  n_rows_q;
    atomic_uint             barrier;
} fa_q_load_args_t;

static void fa_q_load_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = Q35_ATTN_GQA_RATIO;
    const size_t DK       = Q35_ATTN_D_HEAD;

    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    {
        const struct fastdiv_values * div_n = &factx->ctx->n_hvx_divs[n];

        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t d_tile_bytes  = factx->d_tile_bytes;

        const size_t l_bytes_per_t = hex_align_up(fastdiv(col_vec_bytes, div_n), 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        if (l_start < col_vec_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
            hvx_splat_f32_a((char *) factx->vtcm_m_vec + l_start, HTP_FA_M_INITIAL_VAL, (l_end - l_start) / sizeof(float));
        }

        const size_t d_bytes_per_t = hex_align_up(fastdiv(d_tile_bytes, div_n), 128);
        const size_t d_start       = i * d_bytes_per_t;
        const size_t d_end         = hex_smin(d_start + d_bytes_per_t, d_tile_bytes);
        if (d_start < d_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_d_tiles[0] + d_start, 0, d_end - d_start);
        }
    }

    if (start < factx->g_br) {
        const size_t       g_rows_end = hex_smin(end, n_rows_g);
        const HVX_Vector   vzero      = Q6_V_vzero();
        for (size_t r = start; r < end; r += 2u) {
            const size_t r0       = r >> 5;
            const size_t r1_half  = (r & 31u) >> 1;
            __fp16 *     out_base = factx->vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            if (r >= g_rows_end) {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    HVX_Vector * pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]           = vzero;
                    pv_out0[16]          = vzero;
                }
                continue;
            }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (factx->vtcm_q_dma + r * DK);
            if (r + 1u < g_rows_end) {
                const HVX_Vector * pv_in1 = pv_in0 + 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const HVX_VectorPair vp      = Q6_W_vshuff_VVR(pv_in1[d], pv_in0[d], -2);
                    HVX_Vector *         pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]                   = Q6_V_lo_W(vp);
                    pv_out0[16]                  = Q6_V_hi_W(vp);
                }
            } else {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const HVX_VectorPair vp      = Q6_W_vshuff_VVR(vzero, pv_in0[d], -2);
                    HVX_Vector *         pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]                   = Q6_V_lo_W(vp);
                    pv_out0[16]                  = Q6_V_hi_W(vp);
                }
            }
        }
    }

    {
        const struct fastdiv_values * div_n = &factx->ctx->n_hvx_divs[n];
        const size_t o_tile_bytes  = factx->o_tile_bytes;
        const size_t o_bytes_per_t = hex_align_up(fastdiv(o_tile_bytes, div_n), 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_tile_bytes);
        if (o_start < o_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_tiles[0] + o_start, 0, o_end - o_start);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_q_load(struct hmx_fa_context * factx, uint32_t q_start, size_t n_rows_g) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * 2)) {
        n = factx->n_hvx;
    }
    size_t rows_per_t = hex_align_up((n == 1) ? (size_t) factx->g_br : fastdiv(factx->g_br + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    const uint32_t n_rows_q = hex_smin(factx->Br, factx->neq1 - q_start);
    fa_q_load_args_t args;
    args.factx      = factx;
    args.q_start    = q_start;
    args.n_rows_g   = n_rows_g;
    args.rows_per_t = rows_per_t;
    args.n_rows_q   = n_rows_q;
    atomic_init(&args.barrier, n);
    q35_spmd_run(factx->ctx, fa_q_load_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    __fp16 *                vtcm_dst;
    const __fp16 *          o_tile_src;
    uint32_t                q_start;
    uint32_t                n_rows_q;
    uint32_t                toks_per_t;
    size_t                  o_stride;
} fa_o_store_args_t;

static __attribute__((noinline)) void fa_o_norm_unpack_tile_f16(
        __fp16 * restrict       vtcm_dst,
        const __fp16 * restrict tile_r0,
        const uint32_t *        inv_pairs,
        size_t                  o_stride,
        size_t                  r_begin,
        size_t                  r_end) {
    const size_t DV = Q35_ATTN_D_HEAD;

    #pragma clang loop unroll(disable)
    for (size_t r = r_begin; r < r_end; r += 2u) {
        const size_t     r1_half = (r & 31u) >> 1;
        const uint32_t   inv01   = inv_pairs[r1_half];
        const HVX_Vector v_inv0  = Q6_Vh_vsplat_R(inv01 & 0xFFFFu);
        const HVX_Vector v_inv1  = Q6_Vh_vsplat_R(inv01 >> 16);
        __fp16 *         out0    = vtcm_dst + r * DV;
        __fp16 *         out1    = out0 + DV;

        #pragma unroll(4)
        for (uint32_t d = 0u; d < DV / 32u; d += 2u) {
            const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + (size_t) d * o_stride);
            const HVX_Vector *   in_tile1 = (const HVX_Vector *) (tile_r0 + (size_t) (d + 1u) * o_stride);
            const HVX_VectorPair vp       = Q6_W_vdeal_VVR(in_tile1[r1_half], in_tile0[r1_half], -2);
            hvx_vmem(out0 + d * 32u)      = fa_mul_f16_f16(Q6_V_lo_W(vp), v_inv0);
            hvx_vmem(out1 + d * 32u)      = fa_mul_f16_f16(Q6_V_hi_W(vp), v_inv1);
        }
    }
}

static void fa_o_store_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t   G           = Q35_ATTN_GQA_RATIO;
    const uint32_t q_tok_start = i * args->toks_per_t;
    const uint32_t q_tok_end   = (uint32_t) hex_smin(q_tok_start + args->toks_per_t, args->n_rows_q);

    if (q_tok_start >= q_tok_end) {
        return;
    }

    const size_t start = (size_t) q_tok_start * G;
    const size_t end   = (size_t) q_tok_end * G;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    uint32_t inv_pairs[32] __attribute__((aligned(128)));
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    for (size_t r = start; r < end; ) {
        const size_t     r0      = r >> 5;
        const size_t     r_t_end = hex_smin((r0 + 1u) << 5, end);
        const HVX_Vector l_lo    = factx->vtcm_l_vec[2u * r0 + 0u];
        const HVX_Vector l_hi    = factx->vtcm_l_vec[2u * r0 + 1u];
        const HVX_Vector l_32    = Q6_V_vmux_QVV(q_lo16, l_lo, Q6_V_vror_VR(l_hi, 64));
        const HVX_Vector inv_sf  = hvx_vec_inverse_f32(l_32);
        *(HVX_Vector *) inv_pairs = hvx_vec_f32_to_f16(inv_sf, inv_sf);
        fa_o_norm_unpack_tile_f16(args->vtcm_dst, args->o_tile_src + r0 * HMX_FP16_TILE_N_ELMS,
                                  inv_pairs, args->o_stride, r, r_t_end);
        r = r_t_end;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_o_store(struct hmx_fa_context * factx,
                             dma_queue *             dma_q,
                             const __fp16 *          o_tile_src,
                             __fp16 *                vtcm_dst,
                             uint32_t                q_start,
                             uint32_t                kv_head,
                             uint32_t                n_rows_q,
                             size_t                  n_row_tiles_g_br) {
    uint32_t n = 1u;
    if (factx->n_hvx > 1u && n_rows_q >= 2u) {
        n = (uint32_t) hex_smin(factx->n_hvx, n_rows_q);
    }
    const uint32_t toks_per_t = (n == 1u) ? n_rows_q : fastdiv(n_rows_q + n - 1u, &factx->ctx->n_hvx_divs[n]);
    fa_o_store_args_t args = {
        factx, vtcm_dst, o_tile_src, q_start, n_rows_q, toks_per_t,
        n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS
    };
    q35_spmd_run(factx->ctx, fa_o_store_thread_f16, &args, n);

    const uint32_t   dst_nb1   = Q35_ATTN_D_HEAD * (uint32_t) sizeof(__fp16);
    const uint32_t   dst_nb2   = Q35_ATTN_Q_DIM * (uint32_t) sizeof(__fp16);
    const size_t     tok_bytes = Q35_ATTN_GQA_RATIO * dst_nb1;
    const dma_addr_t dst_tok   = factx->dst_addr + (uint64_t) (kv_head * Q35_ATTN_GQA_RATIO) * dst_nb1 +
                                 (uint64_t) q_start * dst_nb2;
    dma_queue_push(dma_q, dma_make_data(dst_tok, vtcm_dst), dst_nb2, tok_bytes, tok_bytes, n_rows_q);
}

typedef struct {
    struct hmx_fa_context * factx;
    size_t                  buf_idx;
    size_t                  kv_rows;
    size_t                  n_rows_g;
    size_t                  n_row_tiles;
    uint32_t                Bc;
    uint32_t                q_start;
    const __fp16 *          mask_vtcm;
    size_t                  mask_vtcm_row_stride;
    const uint32_t *        tile_cmask;
    struct fastdiv_values   thread_div;
} fa_softmax_args_t;

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_s_max(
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
        if (((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1_half;
        const HVX_Vector * pv_in1   = pv_in0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vdeal_VVR(pv_in1[0], pv_in0[0], -2);
        const HVX_VectorPair vp23 = Q6_W_vdeal_VVR(pv_in1[1], pv_in0[1], -2);

        const uint32_t   rem_bytes = (uint32_t) hex_smin(kv_rows - c, 64u) * (uint32_t) sizeof(__fp16);
        const HVX_Vector v_mask    = *(const HVX_Vector *) (mask_row + c);
        HVX_VectorPred   q_keep    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold), Q6_Q_vsetq2_R(rem_bytes));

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
        if (((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const HVX_Vector p0 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb0[ci], vm0)));
        const HVX_Vector p1 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb1[ci], vm1)));
        const HVX_Vector p2 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb2[ci], vm2)));
        const HVX_Vector p3 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb3[ci], vm3)));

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

static __attribute__((noinline)) void fa_softmax_write_d_identity_half(
        __fp16 * restrict d_tiles_out,
        size_t            h_idx,
        size_t            n_row_tiles) {
    const size_t r0 = h_idx >> 1;
    if (r0 >= n_row_tiles) {
        return;
    }
    const HVX_Vector     v_base    = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_Vector     v_offsets = (h_idx & 1u) ? Q6_V_vror_VR(v_base, 32) : v_base;
    const HVX_VectorPred q_16_m    = Q6_Q_vsetq_R(16 * sizeof(__fp16));
    const HVX_Vector     v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    Q6_vscatter_QRMVhV(q_16_m, (size_t) (d_tiles_out + r0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, v_one_f16);
}

static __attribute__((noinline)) void fa_softmax_update_mld_half(
        HVX_Vector * restrict       vtcm_m_vec,
        HVX_Vector * restrict       vtcm_l_vec,
        __fp16 * restrict           d_tiles_out,
        const uint16_t * restrict   m_new_l1,
        const float * restrict      rsum_l1,
        size_t                      h_idx,
        size_t                      n_row_tiles) {
    const size_t         r0              = h_idx >> 1;
    const HVX_Vector     m_prev_v        = vtcm_m_vec[h_idx];
    const HVX_Vector     rowmax_acc_v    = *(const HVX_Vector *) m_new_l1;
    const HVX_VectorPair rowmax_acc_pair = hvx_vec_f16_to_f32(rowmax_acc_v);
    const HVX_Vector     v_m_curr        = Q6_Vsf_vmax_VsfVsf(m_prev_v, Q6_V_lo_W(rowmax_acc_pair));
    const HVX_Vector     v_m_diff        = HVX_OP_SUB_F32(m_prev_v, v_m_curr);
    const HVX_Vector     exp_m_diff_f16  = hvx_vec_exp2_neg_f16(hvx_vec_f32_to_f16(v_m_diff, v_m_diff));
    const HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
    const HVX_Vector     l_prev_v        = vtcm_l_vec[h_idx];
    const HVX_Vector     v_l_curr        = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v, Q6_V_lo_W(exp_m_diff_pair)), *(const HVX_Vector *) rsum_l1);

    vtcm_m_vec[h_idx] = v_m_curr;
    vtcm_l_vec[h_idx] = v_l_curr;

    if (r0 < n_row_tiles) {
        const HVX_Vector     v_base    = *(const HVX_Vector *) d_tile_scatter_offsets;
        const HVX_Vector     v_offsets = (h_idx & 1u) ? Q6_V_vror_VR(v_base, 32) : v_base;
        const HVX_VectorPred q_16_m    = Q6_Q_vsetq_R(16 * sizeof(__fp16));
        Q6_vscatter_QRMVhV(q_16_m, (size_t) (d_tiles_out + r0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, exp_m_diff_f16);
    }
}

static void fa_softmax_thread_mask_broadcast_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g     = args->n_rows_g;
    const size_t kv_rows      = args->kv_rows;
    const size_t Bc           = args->Bc;
    const size_t G            = Q35_ATTN_GQA_RATIO;
    const size_t n_half_tiles = hmx_ceil_div(n_rows_g, 16);

    if (i >= n_half_tiles) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + i * 16));

    HVX_Vector   rb_l1[4][4] __attribute__((aligned(128)));
    const bool   use_l1    = (Bc <= 256u);
    const size_t rb_stride = factx->row_buf_stride;
    HVX_Vector * rb_vtcm   = factx->vtcm_row_bufs + (size_t) i * 4u * rb_stride;
    HVX_Vector * rb0       = use_l1 ? rb_l1[0] : (rb_vtcm + 0u * rb_stride);
    HVX_Vector * rb1       = use_l1 ? rb_l1[1] : (rb_vtcm + 1u * rb_stride);
    HVX_Vector * rb2       = use_l1 ? rb_l1[2] : (rb_vtcm + 2u * rb_stride);
    HVX_Vector * rb3       = use_l1 ? rb_l1[3] : (rb_vtcm + 3u * rb_stride);

    const uint32_t * tile_cmask  = args->tile_cmask;
    const size_t     n_col_tiles = (kv_rows + 31u) >> 5;
    const uint32_t   full_mask   = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    __fp16 * const   d_tiles_out = factx->vtcm_d_tiles[args->buf_idx];

    uint16_t m_new_l1[64] __attribute__((aligned(128)));
    float    rsum_l1[32]  __attribute__((aligned(128)));

    // Zig-zag 16-row half-tile assignment balances both tail remainder and causal triangle skew
    for (size_t g = 0u; g * n < n_half_tiles; ++g) {
        const size_t slot  = (g & 1u) ? (n - 1u - i) : i;
        const size_t h_idx = g * n + slot;
        if (h_idx >= n_half_tiles) {
            continue;
        }
        const size_t   r0    = h_idx >> 1;
        const uint32_t cmask = (tile_cmask && r0 < args->n_row_tiles) ? (tile_cmask[r0] & full_mask) : full_mask;

        if (cmask == 0u) {
            fa_softmax_write_d_identity_half(d_tiles_out, h_idx, args->n_row_tiles);
            continue;
        }

        const HVX_Vector v_m_prev = hvx_vec_f32_to_f16(factx->vtcm_m_vec[h_idx], factx->vtcm_m_vec[h_idx]);
        *(HVX_Vector *) m_new_l1  = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) rsum_l1   = Q6_V_vzero();

        const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
        __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

        for (uint32_t r_off = 0u; r_off < 16u; r_off += 4u) {
            const uint32_t r = (uint32_t) (h_idx * 16u) + r_off;
            if (r >= n_rows_g) {
                break;
            }

            const uint32_t r1_half  = (r & 31u) >> 1;
            const __fp16 * mask_row = args->mask_vtcm + (r / G) * args->mask_vtcm_row_stride;

            const HVX_Vector m4_s_hf   = fa_softmax_quad_s_max(s_ld_base, mask_row, rb0, rb1, rb2, rb3, r1_half, kv_rows, cmask);
            const HVX_Vector m4_prev   = Q6_V_vror_VR(v_m_prev, r_off * 2u);
            const HVX_Vector m4_new_hf = Q6_Vhf_vmax_VhfVhf(m4_prev, m4_s_hf);

            const uint32_t       m_off = r_off * (uint32_t) sizeof(uint16_t);
            const HVX_VectorPred q_m   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(m_off)), Q6_Q_vsetq2_R(m_off + 8u));
            Q6_vmem_QRIV(q_m, m_new_l1, Q6_V_vlalign_VVR(m4_new_hf, m4_new_hf, m_off));

            const HVX_Vector     rsum4_sf = fa_softmax_quad_exp_sum(rb0, rb1, rb2, rb3, p_st_base, r1_half, kv_rows, cmask, m4_new_hf);
            const uint32_t       rsum_off = r_off * (uint32_t) sizeof(float);
            const HVX_VectorPred q_rsum   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(rsum_off)), Q6_Q_vsetq2_R(rsum_off + 16u));
            Q6_vmem_QRIV(q_rsum, rsum_l1, Q6_V_vlalign_VVR(rsum4_sf, rsum4_sf, rsum_off));
        }

        fa_softmax_update_mld_half(factx->vtcm_m_vec, factx->vtcm_l_vec, d_tiles_out, m_new_l1, rsum_l1, h_idx, args->n_row_tiles);
    }
    hvx_gather_sync(d_tiles_out);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + i * 16));
}

static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx, fa_softmax_args_t * sargs) {
    const size_t n_half_tiles = hmx_ceil_div(sargs->n_rows_g, 16);

    uint32_t n_use = 1;
    if (factx->n_hvx > 1 && n_half_tiles >= 2) {
        n_use = (uint32_t) hex_smin((size_t) factx->n_hvx, n_half_tiles);
    }
    q35_spmd_run(factx->ctx, fa_softmax_thread_mask_broadcast_gn, sargs, n_use);
}

typedef struct {
    const __fp16 *   q_tiles;
    const __fp16 *   k_tiles;
    __fp16 *         s_tiles;
    const uint32_t * tile_cmask;
    size_t           n_row_tiles;
    size_t           n_col_tiles;
    size_t           n_dot_tiles;
    size_t           n_tiles_per_bc;
    uint8_t *        hmx_scales;
} hmx_fa_qk_job_t;

static void hmx_fa_qk_dot_worker(const htp_thread_t * th, void * data) {
    (void) th;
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
    const uint32_t full_mask  = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const uint32_t cmask = tile_cmask ? (tile_cmask[r] & full_mask) : full_mask;
        if (cmask == 0u) {
            continue;
        }
        const __fp16 * row_tiles = q_tiles + r * dot_stride;
        const __fp16 * col_tiles = k_tiles;
        __fp16 *       out_tile  = s_tiles + r * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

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
    }
}

static inline void hmx_fa_o_update_tile_deep(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        HMX_LOAD_MPY_DEEP_F16("%4", "%5", "%3")
        HMX_STORE_AFTER_F16("%6", "%7")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc),
          "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
          "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_masked(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask
) {
    if ((cmask & (cmask + 1u)) == 0u) {
        const uint32_t n_prefix = 32u - (uint32_t) __builtin_clz(cmask);
        hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_prefix * HMX_FP16_TILE_SIZE - 1u);
        return;
    }
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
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
} hmx_fa_o_update_job_t;

static void hmx_fa_o_update_worker(const htp_thread_t * th, void * data) {
    (void) th;
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = Q35_ATTN_D_HEAD >> 5;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    const uint32_t *        tile_cmask       = job->tile_cmask;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);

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
        __fp16 *       o_tile_out = o_curr + r * HMX_FP16_TILE_N_ELMS;

        if (cmask == full_mask) {
            const uint32_t pv_range = (uint32_t) (n_col_tiles * HMX_FP16_TILE_SIZE - 1u);
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, pv_range);
                o_rc       += o_stride;
                v_tile_in  += v_stride;
                o_tile_out += o_stride;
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

static inline void fa_push_kv_block(
        dma_queue *             dma_q,
        uint64_t                k_addr,
        uint64_t                v_addr,
        uint64_t                kd_addr,
        uint64_t                vd_addr,
        uint32_t                kv_slot_nb,
        uint32_t                kv_head_nb,
        uint32_t                kvd_slot_nb,
        uint32_t                kvd_head_nb,
        uint32_t                start_row,
        uint32_t                n_rows,
        size_t                  kv_row_bytes,
        uint32_t                kv_head,
        size_t                  buf_idx,
        struct hmx_fa_context * factx) {
    const dma_addr_t k_src = k_addr + (uint64_t) start_row * kv_slot_nb + (uint64_t) kv_head * kv_head_nb;
    const dma_addr_t v_src = v_addr + (uint64_t) start_row * kv_slot_nb + (uint64_t) kv_head * kv_head_nb;
    if (factx->kv_is_q8) {
        const size_t     kvd_row_bytes = 8u * sizeof(__fp16);
        const dma_addr_t kd_src        = kd_addr + (uint64_t) start_row * kvd_slot_nb + (uint64_t) kv_head * kvd_head_nb;
        const dma_addr_t vd_src        = vd_addr + (uint64_t) start_row * kvd_slot_nb + (uint64_t) kv_head * kvd_head_nb;
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_q8[buf_idx], k_src),  kv_row_bytes,  kv_slot_nb,  kv_row_bytes,  n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_d[buf_idx],  kd_src), kvd_row_bytes, kvd_slot_nb, kvd_row_bytes, n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_q8[buf_idx], v_src),  kv_row_bytes,  kv_slot_nb,  kv_row_bytes,  n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_d[buf_idx],  vd_src), kvd_row_bytes, kvd_slot_nb, kvd_row_bytes, n_rows);
    } else {
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[buf_idx], k_src), kv_row_bytes, kv_slot_nb, kv_row_bytes, n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[buf_idx], v_src), kv_row_bytes, kv_slot_nb, kv_row_bytes, n_rows);
    }
}

static inline void fa_prefetch_block(
        dma_queue * dma_q,
        uint64_t    k_addr,
        uint64_t    v_addr,
        uint64_t    kd_addr,
        uint64_t    vd_addr,
        uint64_t    mask_addr,
        uint32_t    kv_slot_nb,
        uint32_t    kv_head_nb,
        uint32_t    kvd_slot_nb,
        uint32_t    kvd_head_nb,
        uint32_t    mask_nb1,
        uint32_t    b,
        size_t      Bc,
        size_t      row_bytes,
        uint32_t    kv_head,
        uint32_t    q_start,
        size_t      m_line_bytes,
        size_t      n_rows_q,
        size_t      nek1,
        size_t      prefetch_buf,
        struct hmx_fa_context * factx) {
    const uint32_t prefetch_start = b * Bc;
    const uint32_t prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                     prefetch_start, prefetch_rows, row_bytes, kv_head, prefetch_buf, factx);
    const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) prefetch_start * sizeof(__fp16);
    dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask_nb1, prefetch_rows * sizeof(__fp16), n_rows_q);
}

static int q35_stage_attn_fa_prefill(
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
        float                scale) {
    if (!ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }
#if __HVX_ARCH__ <= 79
    if (((q_addr | k_addr | v_addr | kd_addr | vd_addr | mask_addr | dst_addr) >> 32) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
#endif
    if (n_q == 0u) {
        return HTP_STATUS_OK;
    }

    uint32_t Br = 0u, Bc = 0u, n_kv_blocks = 0u, n_hvx = 1u;
    bool pipeline = false;
    if (fa_select_tiling(n_q, n_kv_padded, ctx->n_hvx, ctx->vtcm_size, kv_is_q8,
                         &Br, &Bc, &n_kv_blocks, &n_hvx, &pipeline) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t DK   = Q35_ATTN_D_HEAD;
    const uint32_t DV   = Q35_ATTN_D_HEAD;
    const uint32_t G    = Q35_ATTN_GQA_RATIO;
    const uint32_t g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);

    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, G, DK, DV, Br, Bc, n_hvx, pipeline, kv_is_q8);
    if (L.total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (!ctx->ddr_spad_base || ctx->ddr_spad_size < sizeof(struct hmx_fa_ddr_spad)) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) ctx->ddr_spad_base;

    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.ctx                 = ctx;
    factx.pipeline            = pipeline;
    factx.kv_is_q8            = kv_is_q8;
    factx.n_hvx               = n_hvx;
    factx.n_kv                = n_kv_padded;
    factx.n_kv_blocks         = n_kv_blocks;
    factx.neq1                = n_q;
    factx.Br                  = Br;
    factx.Bc                  = Bc;
    factx.g_br                = g_br;
    factx.div_G               = init_fastdiv_values(G);
    factx.dst_addr            = dst_addr;

    uint8_t * const base      = ctx->vtcm_base;
    factx.vtcm_q_dma          = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_dma);
    factx.vtcm_q_tiles        = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_tiles);
    factx.vtcm_o_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[0]);
    factx.vtcm_o_tiles[1]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[1]);
    factx.vtcm_k_fp16[0]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_fp16[0], !kv_is_q8);
    factx.vtcm_k_fp16[1]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_fp16[1], !kv_is_q8);
    factx.vtcm_v_fp16[0]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_fp16[0], !kv_is_q8);
    factx.vtcm_v_fp16[1]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_fp16[1], !kv_is_q8);
    factx.vtcm_k_q8[0]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_q8[0], kv_is_q8);
    factx.vtcm_k_q8[1]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_q8[1], kv_is_q8);
    factx.vtcm_v_q8[0]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_q8[0], kv_is_q8);
    factx.vtcm_v_q8[1]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_q8[1], kv_is_q8);
    factx.vtcm_k_d[0]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_k_d[0],  kv_is_q8);
    factx.vtcm_k_d[1]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_k_d[1],  kv_is_q8);
    factx.vtcm_v_d[0]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_v_d[0],  kv_is_q8);
    factx.vtcm_v_d[1]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_v_d[1],  kv_is_q8);
    factx.vtcm_k_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_tiles[0]);
    factx.vtcm_k_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_tiles[1], pipeline);
    factx.vtcm_v_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_tiles[0]);
    factx.vtcm_v_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_tiles[1], pipeline);
    factx.vtcm_s_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_s_tiles[0]);
    factx.vtcm_s_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_s_tiles[1], pipeline);
    factx.vtcm_p_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_p_tiles[0]);
    factx.vtcm_p_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_p_tiles[1], pipeline);
    factx.vtcm_d_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_tiles[0]);
    factx.vtcm_d_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[1], pipeline);
    factx.vtcm_m_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_m_vec);
    factx.vtcm_l_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_l_vec);
    factx.vtcm_row_bufs       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_row_bufs);
    factx.row_buf_stride      = L.row_buf_stride;
    factx.vtcm_hmx_scales_id  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_id);
    factx.vtcm_hmx_scales_qk  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_qk);
    factx.vtcm_mask_buf       = VTCM_LAYOUT_PTR(__fp16, base, L.off_mask_buf);
    factx.mask_buf_row_stride = L.mask_buf_row_stride;
    factx.q_tile_bytes        = L.q_tile_bytes;
    factx.k_tile_bytes        = L.k_tile_bytes;
    factx.o_tile_bytes        = L.o_tile_bytes;
    factx.col_vec_bytes       = L.col_vec_bytes;
    factx.d_tile_bytes        = L.d_tile_bytes;
    factx.group_b_bytes       = L.group_b_bytes;
    factx.m_cache             = &ctx->dma_cache_fa[0];
    factx.k_interleave_fn     = kv_is_q8 ? fa_k_interleave_thread_q8 : fa_k_interleave_thread_f16;
    factx.v_interleave_fn     = kv_is_q8 ? fa_v_interleave_thread_q8 : fa_v_interleave_thread_f16;

    dma_cache_fa_init(factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);

    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00));
    {
        const HVX_Vector v_sc_f32 = hvx_vec_splat_f32(scale * 1.44269504088896340736f);
        const HVX_Vector v_sc_f16 = hvx_vec_f32_to_f16(v_sc_f32, v_sc_f32);
        hmx_init_column_scales(factx.vtcm_hmx_scales_qk, Q6_V_vand_VV(v_sc_f16, Q6_V_vsplat_R(0x0000FFFF)));
    }

    struct htp_thread_trace * tr_hvx = &ctx->trace[0];
    dma_queue * const dma_q          = ctx->dma[0];
    hmx_queue_t       hmx_q          = ctx->hmx_queue;

    const size_t   m_line_bytes     = L.m_line_bytes;
    const size_t   n_row_tiles_g_br = g_br >> 5;
    const size_t   n_tiles_per_bc   = Bc >> 5;
    const size_t   kv_row_bytes     = kv_is_q8 ? (size_t) DK : (DK * sizeof(__fp16));
    const size_t   q_head_nb        = DK * sizeof(__fp16);
    const size_t   q_tok_nb         = Q35_ATTN_Q_DIM * sizeof(__fp16);
    const size_t   q_row_bytes      = G * DK * sizeof(__fp16);
    const uint32_t mask_nb1         = n_kv_padded * (uint32_t) sizeof(__fp16);

    hmx_fa_qk_job_t       qk_job;
    hmx_fa_o_update_job_t ou_job;

    for (uint32_t q_start = 0u; q_start < n_q; q_start += Br) {
        const uint32_t n_rows_q    = hex_smin(Br, n_q - q_start);
        const size_t   n_rows_g    = n_rows_q * G;
        const size_t   g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
        const size_t   n_row_tiles = g_br_actual >> 5;

        uint16_t * active_blocks = ddr->active_blocks;
        uint32_t n_active_blocks = fa_scan_active_blocks(
            ctx, dma_q, factx.n_hvx, mask_addr, mask_nb1, q_start, n_rows_q, (uint32_t) n_row_tiles,
            n_kv_padded, Bc, n_kv_blocks, factx.vtcm_k_tiles[0], factx.group_b_bytes,
            active_blocks, ddr->tile_mask);
        const uint32_t b0       = (n_active_blocks > 0u) ? active_blocks[0] : 0u;
        const uint32_t b0_start = b0 * Bc;
        const uint32_t b0_rows  = hex_smin(Bc, n_kv_padded - b0_start);

        // Dummy O writeback so every kv_head iteration pops prev O then curr Q unconditionally.
        dma_queue_push(dma_q, dma_make_data(dst_addr, factx.vtcm_o_tiles[0]), 0, 0, 0, 0);

        for (uint32_t kv_head = 0u; kv_head < Q35_ATTN_N_HEAD_KV; ++kv_head) {
            if (kv_head == 0u) {
                const dma_addr_t q_ptr = q_addr + (uint64_t) q_start * q_tok_nb;
                dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, q_ptr), q_row_bytes, q_tok_nb, q_row_bytes, n_rows_q);

                if (n_active_blocks > 0u) {
                    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                     b0_start, b0_rows, kv_row_bytes, 0u, 0u, &factx);

                    if (pipeline) {
                        const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) b0_start * sizeof(__fp16);
                        dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, b0_rows * sizeof(__fp16), n_rows_q);
                    }
                }
            }

            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);

            fa_phase_q_load(&factx, q_start, n_rows_g);

            __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
            __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];
            size_t   buf_idx     = 0u;

            if (pipeline) {
                hmx_fa_qk_job_t       qk_job_p[2];
                hmx_fa_o_update_job_t ou_job_p[2];

                if (n_active_blocks > 1u) {
                    fa_prefetch_block(dma_q, k_addr, v_addr, kd_addr, vd_addr, mask_addr,
                                      kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb, mask_nb1,
                                      active_blocks[1], Bc, kv_row_bytes, kv_head, q_start, m_line_bytes,
                                      n_rows_q, n_kv_padded, 1u, &factx);
                }

                void *         curr_k0   = (void *) dma_queue_pop(dma_q).dst;
                const __fp16 * curr_k0_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                fa_phase_k_interleave(&factx, b0_rows, DK, curr_k0, curr_k0_d, b0_start, 0u);

                qk_job_p[0].q_tiles        = factx.vtcm_q_tiles;
                qk_job_p[0].k_tiles        = factx.vtcm_k_tiles[0];
                qk_job_p[0].s_tiles        = factx.vtcm_s_tiles[0];
                qk_job_p[0].tile_cmask     = ddr->tile_mask[b0];
                qk_job_p[0].n_row_tiles    = n_row_tiles;
                qk_job_p[0].n_col_tiles    = (b0_rows + 31u) >> 5;
                qk_job_p[0].n_dot_tiles    = DK >> 5;
                qk_job_p[0].n_tiles_per_bc = n_tiles_per_bc;
                qk_job_p[0].hmx_scales     = factx.vtcm_hmx_scales_qk;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job_p[0]));

                for (uint32_t step = 0u; step < n_active_blocks; ++step) {
                    const uint32_t kv_blk   = active_blocks[step];
                    const uint32_t kv_start = kv_blk * Bc;
                    const uint32_t kv_rows  = hex_smin(Bc, n_kv_padded - kv_start);

                    void *         curr_v   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_v_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_v_interleave(&factx, kv_rows, DV, curr_v, curr_v_d, factx.vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start, buf_idx);

                    __fp16 * current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;

                    if (step > 0u) {
                        const uint32_t prev_blk          = active_blocks[step - 1u];
                        const size_t   prev_buf          = 1u - buf_idx;
                        ou_job_p[prev_buf].o_curr        = o_tile_curr;
                        ou_job_p[prev_buf].o_prev        = o_tile_prev;
                        ou_job_p[prev_buf].p_tiles       = factx.vtcm_p_tiles[prev_buf];
                        ou_job_p[prev_buf].v_tiles       = factx.vtcm_v_tiles[prev_buf];
                        ou_job_p[prev_buf].d_tiles       = factx.vtcm_d_tiles[prev_buf];
                        ou_job_p[prev_buf].hmx_scales    = factx.vtcm_hmx_scales_id;
                        ou_job_p[prev_buf].tile_cmask    = ddr->tile_mask[prev_blk];
                        ou_job_p[prev_buf].n_row_tiles   = n_row_tiles;
                        ou_job_p[prev_buf].n_col_tiles   = (hex_smin(Bc, n_kv_padded - prev_blk * Bc) + 31u) >> 5;
                        ou_job_p[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                        ou_job_p[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job_p[prev_buf]));
                    }

                    if (step + 1u < n_active_blocks) {
                        const uint32_t next_blk   = active_blocks[step + 1u];
                        const uint32_t next_start = next_blk * Bc;
                        const uint32_t next_rows  = hex_smin(Bc, n_kv_padded - next_start);
                        const size_t   next_buf   = 1u - buf_idx;

                        void *         next_k   = (void *) dma_queue_pop(dma_q).dst;
                        const __fp16 * next_k_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                        fa_phase_k_interleave(&factx, next_rows, DK, next_k, next_k_d, next_start, next_buf);

                        qk_job_p[next_buf].q_tiles        = factx.vtcm_q_tiles;
                        qk_job_p[next_buf].k_tiles        = factx.vtcm_k_tiles[next_buf];
                        qk_job_p[next_buf].s_tiles        = factx.vtcm_s_tiles[next_buf];
                        qk_job_p[next_buf].tile_cmask     = ddr->tile_mask[next_blk];
                        qk_job_p[next_buf].n_row_tiles    = n_row_tiles;
                        qk_job_p[next_buf].n_col_tiles    = (next_rows + 31u) >> 5;
                        qk_job_p[next_buf].n_dot_tiles    = DK >> 5;
                        qk_job_p[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                        qk_job_p[next_buf].hmx_scales     = factx.vtcm_hmx_scales_qk;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job_p[next_buf]));
                    }

                    hmx_queue_pop(hmx_q);

                    fa_softmax_args_t sargs;
                    memset(&sargs, 0, sizeof(sargs));
                    sargs.factx                = &factx;
                    sargs.buf_idx              = buf_idx;
                    sargs.kv_rows              = kv_rows;
                    sargs.n_rows_g             = n_rows_g;
                    sargs.n_row_tiles          = n_row_tiles;
                    sargs.Bc                   = Bc;
                    sargs.q_start              = q_start;
                    sargs.mask_vtcm            = current_mask_vtcm;
                    sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                    sargs.tile_cmask           = ddr->tile_mask[kv_blk];
                    fa_phase_softmax_and_build_d(&factx, &sargs);

                    if (step > 0u) {
                        hmx_queue_pop(hmx_q);
                        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                    }

                    if (step + 2u < n_active_blocks) {
                        fa_prefetch_block(dma_q, k_addr, v_addr, kd_addr, vd_addr, mask_addr,
                                          kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb, mask_nb1,
                                          active_blocks[step + 2u], Bc, kv_row_bytes, kv_head, q_start,
                                          m_line_bytes, n_rows_q, n_kv_padded, buf_idx, &factx);
                    }

                    buf_idx = 1u - buf_idx;
                }

                if (n_active_blocks > 0u) {
                    const uint32_t last_blk    = active_blocks[n_active_blocks - 1u];
                    const size_t   last_cols   = (hex_smin(Bc, n_kv_padded - last_blk * Bc) + 31u) >> 5;
                    ou_job_p[0].o_curr           = o_tile_curr;
                    ou_job_p[0].o_prev           = o_tile_prev;
                    ou_job_p[0].p_tiles          = factx.vtcm_p_tiles[1u - buf_idx];
                    ou_job_p[0].v_tiles          = factx.vtcm_v_tiles[1u - buf_idx];
                    ou_job_p[0].d_tiles          = factx.vtcm_d_tiles[1u - buf_idx];
                    ou_job_p[0].hmx_scales       = factx.vtcm_hmx_scales_id;
                    ou_job_p[0].tile_cmask       = ddr->tile_mask[last_blk];
                    ou_job_p[0].n_row_tiles      = n_row_tiles;
                    ou_job_p[0].n_col_tiles      = last_cols;
                    ou_job_p[0].n_row_tiles_g_br = n_row_tiles_g_br;
                    ou_job_p[0].n_tiles_per_bc   = n_tiles_per_bc;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job_p[0]));
                    hmx_queue_pop(hmx_q);

                    hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                }
            } else {
                for (uint32_t step = 0u; step < n_active_blocks; ++step) {
                    const uint32_t kv_blk      = active_blocks[step];
                    const uint32_t kv_start    = kv_blk * Bc;
                    const uint32_t kv_rows     = hex_smin(Bc, n_kv_padded - kv_start);
                    const size_t   n_col_tiles = (kv_rows + 31u) >> 5;

                    const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) kv_start * sizeof(__fp16);
                    dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, kv_rows * sizeof(__fp16), n_rows_q);

                    if (step + 1u < n_active_blocks) {
                        const uint32_t prefetch_blk   = active_blocks[step + 1u];
                        const uint32_t prefetch_start = prefetch_blk * Bc;
                        const uint32_t prefetch_rows  = hex_smin(Bc, n_kv_padded - prefetch_start);
                        const size_t   prefetch_buf   = 1u - buf_idx;
                        fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                         kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                         prefetch_start, prefetch_rows, kv_row_bytes, kv_head, prefetch_buf, &factx);
                    }

                    void *         curr_k   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_k_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_k_interleave(&factx, kv_rows, DK, curr_k, curr_k_d, kv_start, 0u);

                    qk_job.q_tiles        = factx.vtcm_q_tiles;
                    qk_job.k_tiles        = factx.vtcm_k_tiles[0];
                    qk_job.s_tiles        = factx.vtcm_s_tiles[0];
                    qk_job.tile_cmask     = ddr->tile_mask[kv_blk];
                    qk_job.n_row_tiles    = n_row_tiles;
                    qk_job.n_col_tiles    = n_col_tiles;
                    qk_job.n_dot_tiles    = DK >> 5;
                    qk_job.n_tiles_per_bc = n_tiles_per_bc;
                    qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));
                    hmx_queue_pop(hmx_q);

                    void *         curr_v   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_v_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_v_interleave(&factx, kv_rows, DV, curr_v, curr_v_d, factx.vtcm_v_tiles[0], n_tiles_per_bc, kv_start, 0u);

                    __fp16 * current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;

                    fa_softmax_args_t sargs;
                    memset(&sargs, 0, sizeof(sargs));
                    sargs.factx                = &factx;
                    sargs.kv_rows              = kv_rows;
                    sargs.n_rows_g             = n_rows_g;
                    sargs.n_row_tiles          = n_row_tiles;
                    sargs.Bc                   = Bc;
                    sargs.q_start              = q_start;
                    sargs.mask_vtcm            = current_mask_vtcm;
                    sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                    sargs.tile_cmask           = ddr->tile_mask[kv_blk];
                    fa_phase_softmax_and_build_d(&factx, &sargs);

                    ou_job.o_curr           = o_tile_curr;
                    ou_job.o_prev           = o_tile_prev;
                    ou_job.p_tiles          = factx.vtcm_p_tiles[0];
                    ou_job.v_tiles          = factx.vtcm_v_tiles[0];
                    ou_job.d_tiles          = factx.vtcm_d_tiles[0];
                    ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                    ou_job.tile_cmask       = ddr->tile_mask[kv_blk];
                    ou_job.n_row_tiles      = n_row_tiles;
                    ou_job.n_col_tiles      = n_col_tiles;
                    ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                    ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                    hmx_queue_pop(hmx_q);
                    hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);

                    buf_idx = 1u - buf_idx;
                }
            }

            fa_phase_o_store(&factx, dma_q, o_tile_prev, o_tile_curr, q_start, kv_head, n_rows_q, n_row_tiles_g_br);

            const uint32_t next_kv_head = kv_head + 1u;
            if (next_kv_head < Q35_ATTN_N_HEAD_KV) {
                const dma_addr_t next_q_ptr = q_addr + (uint64_t) q_start * q_tok_nb + (uint64_t) (next_kv_head * G) * q_head_nb;
                dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, next_q_ptr), q_row_bytes, q_tok_nb, q_row_bytes, n_rows_q);

                if (n_active_blocks > 0u) {
                    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                     b0_start, b0_rows, kv_row_bytes, next_kv_head, 0u, &factx);

                    if (pipeline) {
                        const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) b0_start * sizeof(__fp16);
                        dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, b0_rows * sizeof(__fp16), n_rows_q);
                    }
                }
            }
        }
        dma_queue_pop(dma_q);
    }

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Qwen4 attention + sparse indexer
// ---------------------------------------------------------------------------

static const float k_rope_inv_freq[Q4_ATTN_N_ROT / 2u] __attribute__((aligned(128))) = {
    1.000000000e+00f,
    6.042963902e-01f,
    3.651741273e-01f,
    2.206734069e-01f,
    1.333521432e-01f,
    8.058421878e-02f,
    4.869675252e-02f,
    2.942727176e-02f,
    1.778279410e-02f,
    1.074607828e-02f,
    6.493816316e-03f,
    3.924189758e-03f,
    2.371373706e-03f,
    1.433012570e-03f,
    8.659643234e-04f,
    5.232991147e-04f,
    3.162277660e-04f,
    1.910952975e-04f,
    1.154781985e-04f,
    6.978305849e-05f,
    4.216965034e-05f,
    2.548296748e-05f,
    1.539926526e-05f,
    9.305720409e-06f,
    5.623413252e-06f,
    3.398208329e-06f,
    2.053525026e-06f,
    1.240937761e-06f,
    7.498942093e-07f,
    4.531583638e-07f,
    2.738419634e-07f,
    1.654817100e-07f,
};

static inline void q4_rope_compute_cs_hvx(int32_t pos, HVX_Vector * out_cos, HVX_Vector * out_sin) {
    const HVX_Vector v_theta = hvx_vec_mul_f32_f32(
        hvx_vec_splat_f32((float) pos), *(const HVX_Vector *) k_rope_inv_freq);
    hvx_vec_sincos_f32(v_theta, out_cos, out_sin);
}

static inline void q4_quant_kv_q8_planar_hvx(const HVX_Vector f[8], int8_t * dst_q, __fp16 * dst_d) {
    const HVX_Vector v_p127    = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_n127    = hvx_vec_splat_f32(-127.0f);
    const HVX_Vector v_inv127  = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_0p5     = Q6_V_vsplat_R(0x3F000000);
    const HVX_Vector v_sign    = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector v_zero    = Q6_V_vzero();

    HVX_Vector q_i32[8];
    float      d_l1[32] __attribute__((aligned(128)));
    for (uint32_t b = 0u; b < 8u; ++b) {
        const HVX_Vector     v_amax = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(f[b]));
        const HVX_Vector     v_d    = hvx_vec_mul_f32_f32(v_amax, v_inv127);
        const HVX_VectorPred p_nz   = Q6_Q_vcmp_gt_VsfVsf(v_amax, v_zero);
        const HVX_Vector     v_id   = Q6_V_vmux_QVV(p_nz, hvx_vec_mul_f32_f32(v_p127, hvx_vec_inverse_f32(v_amax)), v_zero);
        d_l1[b]                     = hvx_vec_get_f32(v_d);

        HVX_Vector qf = hvx_vec_mul_f32_f32(f[b], v_id);
        qf            = Q6_Vsf_vmax_VsfVsf(v_n127, Q6_Vsf_vmin_VsfVsf(v_p127, qf));
        const HVX_Vector half = Q6_V_vor_VV(v_0p5, Q6_V_vand_VV(qf, v_sign));
        q_i32[b]              = Q6_Vw_equals_Vsf(hvx_vec_add_f32_f32(qf, half));
    }
    hvx_vec_store_u(dst_d, 8u * sizeof(__fp16), hvx_vec_f32_to_f16(*(const HVX_Vector *) d_l1, v_zero));

    const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q_i32[1], q_i32[0]);
    const HVX_Vector h23 = Q6_Vh_vpacke_VwVw(q_i32[3], q_i32[2]);
    const HVX_Vector h45 = Q6_Vh_vpacke_VwVw(q_i32[5], q_i32[4]);
    const HVX_Vector h67 = Q6_Vh_vpacke_VwVw(q_i32[7], q_i32[6]);

    HVX_Vector * dst_v = (HVX_Vector *) dst_q;
    dst_v[0]           = Q6_Vb_vpack_VhVh_sat(h23, h01);
    dst_v[1]           = Q6_Vb_vpack_VhVh_sat(h67, h45);
}

// ---------------------------------------------------------------------------
// Build causal FP16 mask for HMX FlashAttention prefill
// ---------------------------------------------------------------------------

typedef struct {
    const int32_t * vtcm_pos;
    const int32_t * vtcm_kv_pos;
    uint8_t *       vtcm_work;
    uint64_t        kq_mask_addr;
    uint32_t        T;
    uint32_t        n_q_padded;
    uint32_t        n_kv_padded;
    uint32_t        rows_per_chunk;
    size_t          w_stride;
} q4_kq_mask_ctx;

static void q4_build_kq_mask_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_kq_mask_ctx * st = (const q4_kq_mask_ctx *) data;
    dma_queue *            dq = th->dma_q;

    const uint32_t n_q    = st->n_q_padded;
    const uint32_t n_kv   = st->n_kv_padded;
    const uint32_t r_per  = (n_q + nth - 1u) / nth;
    const uint32_t r0_all = ith * r_per;
    const uint32_t r1_all = hex_smin(r0_all + r_per, n_q);
    if (r0_all >= r1_all) {
        return;
    }

    const size_t       row_b   = (size_t) n_kv * sizeof(__fp16);
    const uint32_t     n_vecs  = n_kv / 64u;
    const uint32_t     c_tail  = n_vecs * 64u;
    const HVX_Vector * kp_v    = (const HVX_Vector *) st->vtcm_kv_pos;
    const HVX_Vector   v_zero  = Q6_V_vzero();
    const HVX_Vector   v_neg1  = Q6_V_vsplat_R(-1);
    const HVX_Vector   v_ninf  = Q6_Vh_vsplat_R(0xFC00); // (__fp16) -inf
    const __fp16       neg_inf = (__fp16) -INFINITY;
    const __fp16       zero_h  = (__fp16) 0.0f;

    uint8_t * const w_buf = st->vtcm_work + (size_t) ith * st->w_stride;

    for (uint32_t r_start = r0_all; r_start < r1_all; r_start += st->rows_per_chunk) {
        const uint32_t nr = hex_smin(st->rows_per_chunk, r1_all - r_start);
        for (uint32_t j = 0u; j < nr; ++j) {
            const uint32_t r   = r_start + j;
            __fp16 *       row = (__fp16 *) (w_buf + (size_t) j * row_b);
            HVX_UVector *  dv  = (HVX_UVector *) row;
            if (r < st->T) {
                const int32_t    q_pos  = st->vtcm_pos[r];
                const HVX_Vector v_qpos = Q6_V_vsplat_R(q_pos);
                #pragma clang loop unroll(disable)
                for (uint32_t b = 0u; b < n_vecs; ++b) {
                    const HVX_Vector     kp0 = kp_v[2u * b + 0u];
                    const HVX_Vector     kp1 = kp_v[2u * b + 1u];
                    const HVX_VectorPred ok0 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VwVw(kp0, v_neg1), Q6_Q_vcmp_gt_VwVw(kp0, v_qpos));
                    const HVX_VectorPred ok1 = Q6_Q_and_QQn(Q6_Q_vcmp_gt_VwVw(kp1, v_neg1), Q6_Q_vcmp_gt_VwVw(kp1, v_qpos));
                    const HVX_Vector     m0  = Q6_V_vmux_QVV(ok0, v_zero, v_ninf);
                    const HVX_Vector     m1  = Q6_V_vmux_QVV(ok1, v_zero, v_ninf);
                    dv[b]                    = Q6_Vh_vpacke_VwVw(m1, m0);
                }
                if (c_tail < n_kv) {
                    __fp16 tail_l1[64] __attribute__((aligned(128)));
                    for (uint32_t c = c_tail; c < n_kv; ++c) {
                        const int32_t kp = st->vtcm_kv_pos[c];
                        tail_l1[c - c_tail] = (kp >= 0 && kp <= q_pos) ? zero_h : neg_inf;
                    }
                    hvx_vec_store_u(row + c_tail, (size_t) (n_kv - c_tail) * sizeof(__fp16), hvx_vmem(tail_l1));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint32_t b = 0u; b < n_vecs; ++b) {
                    dv[b] = v_ninf;
                }
                if (c_tail < n_kv) {
                    hvx_vec_store_u(row + c_tail, (size_t) (n_kv - c_tail) * sizeof(__fp16), v_ninf);
                }
            }
        }
        dma_sync_write(dq, st->kq_mask_addr + (uint64_t) r_start * row_b, w_buf, (size_t) nr * row_b);
    }
}

int q4_build_kq_mask(
        struct htp_context * ctx,
        const int32_t *      pos_host,
        const int32_t *      kv_pos_host,
        uint64_t             kq_mask_addr,
        uint32_t             T,
        uint32_t             n_q_padded,
        uint32_t             kv_len,
        uint32_t             n_kv_padded) {
    if (T == 0u || n_kv_padded == 0u) {
        return HTP_STATUS_OK;
    }

    const uint32_t kvp_pad = (uint32_t) hex_align_up(n_kv_padded, 64u);
    const uint32_t copy_kv = hex_smin(kv_len, kvp_pad);
    int32_t * ddr_kv_pos   = (int32_t *) ctx->ddr_spad_base;
    if (copy_kv > 0u) {
        memcpy(ddr_kv_pos, kv_pos_host, (size_t) copy_kv * sizeof(int32_t));
    }
    for (uint32_t c = copy_kv; c < kvp_pad; ++c) {
        ddr_kv_pos[c] = -1;
    }

    const size_t   row_b = (size_t) n_kv_padded * sizeof(__fp16);
    uint32_t       rows_per_chunk = 1u;
    if ((row_b & 127u) == 0u) {
        const size_t max_w_buf = 65536u;
        rows_per_chunk         = (row_b < max_w_buf) ? (uint32_t) (max_w_buf / row_b) : 1u;
        if (rows_per_chunk > 32u) {
            rows_per_chunk = 32u;
        }
    }
    const size_t w_stride = hex_align_up((size_t) rows_per_chunk * row_b, 128u);

    q4_kq_mask_ctx mst = {
        .vtcm_pos       = pos_host,
        .vtcm_kv_pos    = ddr_kv_pos,
        .vtcm_work      = ctx->vtcm_base,
        .kq_mask_addr   = kq_mask_addr,
        .T              = T,
        .n_q_padded     = n_q_padded,
        .n_kv_padded    = n_kv_padded,
        .rows_per_chunk = rows_per_chunk,
        .w_stride       = w_stride,
    };
    q4_spmd_dispatch(ctx->spmd, q4_build_kq_mask_worker, &mst, hex_smin(Q4_N_WORKERS, n_q_padded));

    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Q/K RMSNorm + Partial NeoX RoPE + Planar Q8_0 KV Write + Q/Gate Split
// ---------------------------------------------------------------------------

typedef struct {
    const float *           vtcm_q_norm;
    const float *           vtcm_k_norm;
    const int32_t *         vtcm_pos;
    uint8_t *               vtcm_work;
    const q4_state_layout * sl;
    uint64_t                qg_addr;
    uint64_t                k_in_addr;
    uint64_t                v_in_addr;
    uint64_t                q_out_addr;
    uint64_t                gate_out_addr;
    uint64_t                k_cache_base;
    uint64_t                v_cache_base;
    uint64_t                kd_cache_base;
    uint64_t                vd_cache_base;
    uint32_t                T;
    uint32_t                kv_slot_base;
} q4_attn_prep_ctx;

static __attribute__((noinline)) void q4_attn_prep_q_heads_hvx(
        const __fp16 *     qg_buf,
        __fp16 *           q_out,
        __fp16 *           g_out,
        const HVX_Vector * vw_q,
        HVX_Vector         v_cos,
        HVX_Vector         v_sin) {
    const HVX_Vector v_inv_hd = hvx_vec_splat_f32(1.0f / (float) Q4_ATTN_HEAD_DIM);
    const HVX_Vector v_eps    = hvx_vec_splat_f32(Q4_RMS_EPS);

    #pragma clang loop unroll(disable)
    for (uint32_t h = 0u; h < Q4_ATTN_N_HEAD; ++h) {
        const HVX_Vector * vx_q = (const HVX_Vector *) (qg_buf + (size_t) h * 512u);
        const HVX_Vector * vx_g = vx_q + 4u;

#if __HVX_ARCH__ >= 79
        HVX_VectorPair wp = Q6_Wsf_vmpy_VhfVhf(vx_q[0], vx_q[0]);
        wp = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vx_q[1], vx_q[1]);
        wp = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vx_q[2], vx_q[2]);
        wp = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vx_q[3], vx_q[3]);
        const HVX_Vector v_sum2 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wp), Q6_V_hi_W(wp));
#else
        HVX_Vector v_sum2 = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t v = 0u; v < 4u; ++v) {
            const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx_q[v]);
            const HVX_Vector     f0 = Q6_V_lo_W(fp);
            const HVX_Vector     f1 = Q6_V_hi_W(fp);
            v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f0, f0));
            v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f1, f1));
        }
#endif
        const HVX_Vector v_inv = hvx_vec_rsqrt_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(v_sum2), v_inv_hd), v_eps));

        HVX_Vector * vq_dst = (HVX_Vector *) (q_out + (size_t) h * Q4_ATTN_HEAD_DIM);
        HVX_Vector * vg_dst = (HVX_Vector *) (g_out + (size_t) h * Q4_ATTN_HEAD_DIM);

        // Partial NeoX RoPE on dims 0..63 (v = 0: lo = 0..31, hi = 32..63)
        {
            const HVX_VectorPair fp0 = hvx_vec_f16_to_f32(vx_q[0]);
            const HVX_Vector     rx0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(fp0), v_inv), vw_q[0]);
            const HVX_Vector     rx1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(fp0), v_inv), vw_q[1]);
            const HVX_Vector     y0  = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(rx0, v_cos), hvx_vec_mul_f32_f32(rx1, v_sin));
            const HVX_Vector     y1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(rx0, v_sin), hvx_vec_mul_f32_f32(rx1, v_cos));
            vq_dst[0] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(y0), q4_clamp_f16_vec(y1));
            vg_dst[0] = vx_g[0];
        }
        #pragma clang loop unroll(disable)
        for (uint32_t v = 1u; v < 4u; ++v) {
            const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx_q[v]);
            const HVX_Vector     y0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(fp), v_inv), vw_q[2u * v + 0u]);
            const HVX_Vector     y1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(fp), v_inv), vw_q[2u * v + 1u]);
            vq_dst[v] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(y0), q4_clamp_f16_vec(y1));
            vg_dst[v] = vx_g[v];
        }
    }
}

static inline void q4_attn_prep_k_head_hvx(
        const __fp16 *     k_head,
        const HVX_Vector * vw_k,
        HVX_Vector         v_cos,
        HVX_Vector         v_sin,
        HVX_Vector         kf[8]) {
    const HVX_Vector   v_inv_hd = hvx_vec_splat_f32(1.0f / (float) Q4_ATTN_HEAD_DIM);
    const HVX_Vector   v_eps    = hvx_vec_splat_f32(Q4_RMS_EPS);
    const HVX_Vector * vx_k     = (const HVX_Vector *) k_head;

    HVX_Vector v_sum2 = Q6_V_vzero();
    for (uint32_t v = 0u; v < 4u; ++v) {
        const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx_k[v]);
        const HVX_Vector     f0 = Q6_V_lo_W(fp);
        const HVX_Vector     f1 = Q6_V_hi_W(fp);
        kf[2u * v + 0u]         = f0;
        kf[2u * v + 1u]         = f1;
        v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f0, f0));
        v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(f1, f1));
    }
    const HVX_Vector v_inv = hvx_vec_rsqrt_f32(
        hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(v_sum2), v_inv_hd), v_eps));

    for (uint32_t i = 0u; i < 8u; ++i) {
        kf[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(kf[i], v_inv), vw_k[i]);
    }

    const HVX_Vector rx0 = kf[0];
    const HVX_Vector rx1 = kf[1];
    kf[0] = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(rx0, v_cos), hvx_vec_mul_f32_f32(rx1, v_sin));
    kf[1] = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(rx0, v_sin), hvx_vec_mul_f32_f32(rx1, v_cos));
}

static inline void q4_attn_prep_q8_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 do_qg) {
    const q4_attn_prep_ctx * st = (const q4_attn_prep_ctx *) data;
    dma_queue *              dq = th->dma_q;

    const size_t qg_row_b = Q4_ATTN_QG_DIM * sizeof(__fp16);
    const size_t q_row_b  = Q4_ATTN_Q_DIM  * sizeof(__fp16);
    const size_t kv_row_b = Q4_ATTN_KV_DIM * sizeof(__fp16);
    const size_t w_stride = qg_row_b + 2u * q_row_b + 2u * kv_row_b + 1024u;

    uint8_t * base   = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  qg_buf = (__fp16 *) base;
    __fp16 *  q_out  = (__fp16 *) (base + qg_row_b);
    __fp16 *  g_out  = (__fp16 *) (base + qg_row_b + q_row_b);
    __fp16 *  k_buf  = (__fp16 *) (base + qg_row_b + 2u * q_row_b);
    __fp16 *  v_buf  = (__fp16 *) (base + qg_row_b + 2u * q_row_b + kv_row_b);
    int8_t *  k_q8   = (int8_t *) (base + qg_row_b + 2u * q_row_b + 2u * kv_row_b);
    int8_t *  v_q8   = k_q8 + 256u;
    __fp16 *  k_d    = (__fp16 *) (k_q8 + 512u);
    __fp16 *  v_d    = (__fp16 *) (k_q8 + 640u);

    const HVX_Vector * vw_q = (const HVX_Vector *) st->vtcm_q_norm;
    const HVX_Vector * vw_k = (const HVX_Vector *) st->vtcm_k_norm;

    for (uint32_t t = ith; t < st->T; t += nth) {
        const int32_t  pos  = st->vtcm_pos[t];
        const uint32_t slot = st->kv_slot_base + t;

        if (do_qg) {
            dma_queue_push(dq, dma_make_data(qg_buf, st->qg_addr + (uint64_t) t * qg_row_b), qg_row_b, qg_row_b, qg_row_b, 1u);
        }
        dma_queue_push(dq, dma_make_data(k_buf,  st->k_in_addr + (uint64_t) t * kv_row_b), kv_row_b, kv_row_b, kv_row_b, 1u);
        dma_queue_push(dq, dma_make_data(v_buf,  st->v_in_addr + (uint64_t) t * kv_row_b), kv_row_b, kv_row_b, kv_row_b, 1u);

        HVX_Vector v_cos, v_sin;
        q4_rope_compute_cs_hvx(pos, &v_cos, &v_sin);

        if (do_qg) {
            dma_queue_pop(dq);
        }
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        if (do_qg) {
            q4_attn_prep_q_heads_hvx(qg_buf, q_out, g_out, vw_q, v_cos, v_sin);
            dma_queue_push(dq, dma_make_data(st->q_out_addr    + (uint64_t) t * q_row_b, q_out), q_row_b, q_row_b, q_row_b, 1u);
            dma_queue_push(dq, dma_make_data(st->gate_out_addr + (uint64_t) t * q_row_b, g_out), q_row_b, q_row_b, q_row_b, 1u);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
        }

        const size_t kd_b = (Q4_ATTN_HEAD_DIM / 32u) * sizeof(__fp16);
        for (uint32_t h = 0u; h < Q4_ATTN_N_HEAD_KV; ++h) {
            HVX_Vector kf[8];
            q4_attn_prep_k_head_hvx(k_buf + (size_t) h * Q4_ATTN_HEAD_DIM, vw_k, v_cos, v_sin, kf);
            q4_quant_kv_q8_planar_hvx(kf, k_q8, k_d);

            const HVX_Vector * vx_v = (const HVX_Vector *) (v_buf + (size_t) h * Q4_ATTN_HEAD_DIM);
            HVX_Vector         vf[8];
            for (uint32_t v = 0u; v < 4u; ++v) {
                const HVX_VectorPair fp = hvx_vec_f16_to_f32(vx_v[v]);
                vf[2u * v + 0u]         = Q6_V_lo_W(fp);
                vf[2u * v + 1u]         = Q6_V_hi_W(fp);
            }
            q4_quant_kv_q8_planar_hvx(vf, v_q8, v_d);

            const uint64_t k_dst  = st->k_cache_base  + (uint64_t) h * st->sl->kv_head_bytes  + (uint64_t) slot * st->sl->kv_slot_bytes;
            const uint64_t kd_dst = st->kd_cache_base + (uint64_t) h * st->sl->kvd_head_bytes + (uint64_t) slot * st->sl->kvd_slot_bytes;
            const uint64_t v_dst  = st->v_cache_base  + (uint64_t) h * st->sl->kv_head_bytes  + (uint64_t) slot * st->sl->kv_slot_bytes;
            const uint64_t vd_dst = st->vd_cache_base + (uint64_t) h * st->sl->kvd_head_bytes + (uint64_t) slot * st->sl->kvd_slot_bytes;

            dma_queue_push(dq, dma_make_data(k_dst,  k_q8), Q4_ATTN_HEAD_DIM, Q4_ATTN_HEAD_DIM, Q4_ATTN_HEAD_DIM, 1u);
            dma_queue_push(dq, dma_make_data(kd_dst, k_d),  kd_b,             kd_b,             kd_b,             1u);
            dma_queue_push(dq, dma_make_data(v_dst,  v_q8), Q4_ATTN_HEAD_DIM, Q4_ATTN_HEAD_DIM, Q4_ATTN_HEAD_DIM, 1u);
            dma_queue_push(dq, dma_make_data(vd_dst, v_d),  kd_b,             kd_b,             kd_b,             1u);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
        }
    }
}

static void q4_attn_prep_full_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_prep_q8_worker_impl(th, nth, ith, data, true);
}

static void q4_attn_prep_kv_only_q8_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_prep_q8_worker_impl(th, nth, ith, data, false);
}

static inline void q4_attn_prep_f16_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 do_qg) {
    const q4_attn_prep_ctx * st = (const q4_attn_prep_ctx *) data;
    dma_queue *              dq = th->dma_q;

    const size_t qg_row_b   = Q4_ATTN_QG_DIM * sizeof(__fp16);
    const size_t q_row_b    = Q4_ATTN_Q_DIM  * sizeof(__fp16);
    const size_t kv_row_b   = Q4_ATTN_KV_DIM * sizeof(__fp16);
    const size_t head_f16_b = Q4_ATTN_HEAD_DIM * sizeof(__fp16);
    const size_t w_stride   = qg_row_b + 2u * q_row_b + 2u * kv_row_b;

    uint8_t * base   = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *  qg_buf = (__fp16 *) base;
    __fp16 *  q_out  = (__fp16 *) (base + qg_row_b);
    __fp16 *  g_out  = (__fp16 *) (base + qg_row_b + q_row_b);
    __fp16 *  k_buf  = (__fp16 *) (base + qg_row_b + 2u * q_row_b);
    __fp16 *  v_buf  = (__fp16 *) (base + qg_row_b + 2u * q_row_b + kv_row_b);

    const HVX_Vector * vw_q = (const HVX_Vector *) st->vtcm_q_norm;
    const HVX_Vector * vw_k = (const HVX_Vector *) st->vtcm_k_norm;

    for (uint32_t t = ith; t < st->T; t += nth) {
        const int32_t  pos  = st->vtcm_pos[t];
        const uint32_t slot = st->kv_slot_base + t;

        if (do_qg) {
            dma_queue_push(dq, dma_make_data(qg_buf, st->qg_addr + (uint64_t) t * qg_row_b), qg_row_b, qg_row_b, qg_row_b, 1u);
        }
        dma_queue_push(dq, dma_make_data(k_buf, st->k_in_addr + (uint64_t) t * kv_row_b), kv_row_b, kv_row_b, kv_row_b, 1u);
        dma_queue_push(dq, dma_make_data(v_buf, st->v_in_addr + (uint64_t) t * kv_row_b), kv_row_b, kv_row_b, kv_row_b, 1u);

        HVX_Vector v_cos, v_sin;
        q4_rope_compute_cs_hvx(pos, &v_cos, &v_sin);

        if (do_qg) {
            dma_queue_pop(dq);
        }
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        if (do_qg) {
            q4_attn_prep_q_heads_hvx(qg_buf, q_out, g_out, vw_q, v_cos, v_sin);
            dma_queue_push(dq, dma_make_data(st->q_out_addr    + (uint64_t) t * q_row_b, q_out), q_row_b, q_row_b, q_row_b, 1u);
            dma_queue_push(dq, dma_make_data(st->gate_out_addr + (uint64_t) t * q_row_b, g_out), q_row_b, q_row_b, q_row_b, 1u);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
        }

        for (uint32_t h = 0u; h < Q4_ATTN_N_HEAD_KV; ++h) {
            __fp16 *   k_head = k_buf + (size_t) h * Q4_ATTN_HEAD_DIM;
            __fp16 *   v_head = v_buf + (size_t) h * Q4_ATTN_HEAD_DIM;
            HVX_Vector kf[8];
            q4_attn_prep_k_head_hvx(k_head, vw_k, v_cos, v_sin, kf);

            HVX_Vector * vk_dst = (HVX_Vector *) k_head;
            for (uint32_t v = 0u; v < 4u; ++v) {
                vk_dst[v] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(kf[2u * v + 0u]),
                                               q4_clamp_f16_vec(kf[2u * v + 1u]));
            }

            const uint64_t k_dst = st->k_cache_base + (uint64_t) h * st->sl->kv_head_bytes + (uint64_t) slot * st->sl->kv_slot_bytes;
            const uint64_t v_dst = st->v_cache_base + (uint64_t) h * st->sl->kv_head_bytes + (uint64_t) slot * st->sl->kv_slot_bytes;
            dma_queue_push(dq, dma_make_data(k_dst, k_head), head_f16_b, head_f16_b, head_f16_b, 1u);
            dma_queue_push(dq, dma_make_data(v_dst, v_head), head_f16_b, head_f16_b, head_f16_b, 1u);
            dma_queue_pop(dq);
            dma_queue_pop(dq);
        }
    }
}

static void q4_attn_prep_full_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_prep_f16_worker_impl(th, nth, ith, data, true);
}

static void q4_attn_prep_kv_only_f16_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_prep_f16_worker_impl(th, nth, ith, data, false);
}

// ---------------------------------------------------------------------------
// Apply sigmoid(gate) after HMX FlashAttention prefill
// ---------------------------------------------------------------------------

typedef struct {
    uint64_t  fa_out_addr;
    uint64_t  gate_addr;
    uint8_t * vtcm_work;
    uint32_t  T;
} q4_attn_gate_ctx;

static void q4_attn_gate_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_attn_gate_ctx * st = (const q4_attn_gate_ctx *) data;
    dma_queue *              dq = th->dma_q;

    if (ith >= st->T) {
        return;
    }

    const size_t row_b    = Q4_ATTN_Q_DIM * sizeof(__fp16);
    uint8_t *    base     = st->vtcm_work + (size_t) ith * 4u * row_b;
    __fp16 *     o_buf[2] = { (__fp16 *) base, (__fp16 *) (base + 2u * row_b) };
    __fp16 *     g_buf[2] = { o_buf[0] + Q4_ATTN_Q_DIM, o_buf[1] + Q4_ATTN_Q_DIM };

    dma_queue_push(dq, dma_make_data(o_buf[0], st->fa_out_addr + (uint64_t) ith * row_b), row_b, row_b, row_b, 1u);
    dma_queue_push(dq, dma_make_data(g_buf[0], st->gate_addr   + (uint64_t) ith * row_b), row_b, row_b, row_b, 1u);
    dma_queue_push(dq, dma_make_data(0, o_buf[1]), 0u, 0u, 0u, 0u);

    for (uint32_t t = ith, cur = 0u; t < st->T; t += nth, cur ^= 1u) {
        dma_queue_pop(dq);
        dma_queue_pop(dq);
        dma_queue_pop(dq);

        const uint32_t nxt_t = t + nth;
        if (nxt_t < st->T) {
            const uint32_t nxt = cur ^ 1u;
            dma_queue_push(dq, dma_make_data(o_buf[nxt], st->fa_out_addr + (uint64_t) nxt_t * row_b), row_b, row_b, row_b, 1u);
            dma_queue_push(dq, dma_make_data(g_buf[nxt], st->gate_addr   + (uint64_t) nxt_t * row_b), row_b, row_b, row_b, 1u);
        }

        HVX_Vector *       vo        = (HVX_Vector *) o_buf[cur];
        const HVX_Vector * vg        = (const HVX_Vector *) g_buf[cur];
        const HVX_Vector   v_one     = hvx_vec_splat_f32(1.0f);
        const HVX_Vector   v_max_exp = hvx_vec_splat_f32(87.0f);
        const HVX_Vector   v_min_exp = hvx_vec_splat_f32(-87.0f);
        #pragma clang loop unroll(disable)
        for (uint32_t v = 0u; v < Q4_ATTN_Q_DIM / 64u; ++v) {
            const HVX_VectorPair gp    = hvx_vec_f16_to_f32(vg[v]);
            const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(gp), Q6_V_hi_W(gp), v_one, v_max_exp, v_min_exp);
            const HVX_VectorPair op    = hvx_vec_f16_to_f32(vo[v]);
            const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(Q6_V_lo_W(op), Q6_V_lo_W(sig01)));
            const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(Q6_V_hi_W(op), Q6_V_hi_W(sig01)));
            vo[v]                      = hvx_vec_f32_to_f16(y0, y1);
        }

        dma_queue_push(dq, dma_make_data(st->fa_out_addr + (uint64_t) t * row_b, o_buf[cur]), row_b, row_b, row_b, 1u);
    }
    dma_queue_pop(dq);
}

// ---------------------------------------------------------------------------
// Planar Q8_0 FlashAttention (dense for decode/small T, or sparse top-2048)
// ---------------------------------------------------------------------------

#define Q4_FA_Q8_CHUNK   64u
#define Q4_FA_SPLIT_K    4u
#define Q4_FA_MAX_POOLS  (Q4_IDX_TOP_POOLS + 2u)

#define Q4_FA_MAX_BATCH       4u
#define Q4_FA_MAX_POOLS_BATCH (Q4_FA_MAX_BATCH * (Q4_IDX_TOP_POOLS + 1u))

typedef struct __attribute__((aligned(128))) {
    float o[Q4_ATTN_GQA_RATIO][Q4_ATTN_HEAD_DIM];
    float m[Q4_ATTN_GQA_RATIO];
    float l[Q4_ATTN_GQA_RATIO];
    uint8_t pad[64];
} q4_fa_split_partial;

typedef struct {
    const q4_state_layout * sl;
    const int32_t *         vtcm_kv_pos;
    const uint32_t *        vtcm_sorted_pools; // [n_sorted_pools] when is_sparse
    const uint8_t *         vtcm_sorted_masks; // [n_sorted_pools] bitmask of tokens in 0..T-1 selecting each pool
    q4_fa_split_partial *   vtcm_partials;     // [T][2][Q4_FA_SPLIT_K]
    uint8_t *               vtcm_work;
    uint64_t                q_addr;
    uint64_t                gate_addr;
    uint64_t                dst_addr;
    uint64_t                k_cache_base;
    uint64_t                v_cache_base;
    uint64_t                kd_cache_base;
    uint64_t                vd_cache_base;
    uint32_t                tok_base;
    uint32_t                T_batch;
    int32_t                 q_pos[Q4_FA_MAX_BATCH];
    uint32_t                kv_len;
    uint32_t                n_sorted_pools;
    bool                    is_sparse;
} q4_attn_fa_q8_split_ctx;

static inline void q4_fa_q8_push_chunk(
        dma_queue *             dq,
        int8_t *                k_dst,
        __fp16 *                kd_dst,
        int8_t *                v_dst,
        __fp16 *                vd_dst,
        uint64_t                kh_base,
        uint64_t                kdh_base,
        uint64_t                vh_base,
        uint64_t                vdh_base,
        const q4_state_layout * sl,
        uint32_t                slot0,
        uint32_t                n_slots) {
    const size_t kv_b  = (size_t) n_slots * (size_t) sl->kv_slot_bytes;
    const size_t kvd_b = (size_t) n_slots * (size_t) sl->kvd_slot_bytes;
    dma_queue_push(dq, dma_make_data(k_dst,  kh_base  + (uint64_t) slot0 * sl->kv_slot_bytes),  kv_b,  kv_b,  kv_b,  1u);
    dma_queue_push(dq, dma_make_data(kd_dst, kdh_base + (uint64_t) slot0 * sl->kvd_slot_bytes), kvd_b, kvd_b, kvd_b, 1u);
    dma_queue_push(dq, dma_make_data(v_dst,  vh_base  + (uint64_t) slot0 * sl->kv_slot_bytes),  kv_b,  kv_b,  kv_b,  1u);
    dma_queue_push(dq, dma_make_data(vd_dst, vdh_base + (uint64_t) slot0 * sl->kvd_slot_bytes), kvd_b, kvd_b, kvd_b, 1u);
}

// Reduce max independently across each 32-element half of a 64-element FP16 vector
static inline HVX_Vector q4_fa_reduce_max_32_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    const HVX_Vector pair = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), v, Q6_V_vror_VR(v, 62));
    return hvx_vec_repl_2x_f16(pair);
}

// Quantize 1 Q head (256 FP16) -> 2 int8 vectors + 1 F32 scale vector (8 scales * Q4_ATTN_SCALE repeated 4x)
static __attribute__((noinline)) void q4_fa_quant_q_to_q8_256(
        const HVX_Vector * restrict q_f16,
        HVX_Vector * restrict       q_qs_out,
        HVX_Vector * restrict       q_d_4x_out) {
    const HVX_Vector     inv127_hf = Q6_Vh_vsplat_R(0x2008);
    const HVX_VectorPred q2        = Q6_Q_vsetq_R(2);
    const HVX_VectorPred q4        = Q6_Q_vsetq_R(4);
    const HVX_VectorPred q8        = Q6_Q_vsetq_R(8);

    HVX_Vector s03, s47;
    {
        const HVX_Vector vx01    = q_f16[0];
        const HVX_Vector vx23    = q_f16[1];
        const HVX_Vector vmax01  = q4_fa_reduce_max_32_f16(hvx_vec_abs_f16(vx01));
        const HVX_Vector vmax23  = q4_fa_reduce_max_32_f16(hvx_vec_abs_f16(vx23));
        const HVX_Vector vd01    = fa_mul_f16_f16(vmax01, inv127_hf);
        const HVX_Vector vd23    = fa_mul_f16_f16(vmax23, inv127_hf);
        const HVX_Vector q01_i16 = hvx_vec_i16_from_hf_rnd_sat(fa_mul_f16_f16(vx01, hvx_vec_inverse_f16(vd01)));
        const HVX_Vector q23_i16 = hvx_vec_i16_from_hf_rnd_sat(fa_mul_f16_f16(vx23, hvx_vec_inverse_f16(vd23)));
        q_qs_out[0]              = Q6_Vb_vpack_VhVh_sat(q23_i16, q01_i16);
        const HVX_Vector s01     = Q6_V_vmux_QVV(q2, vd01, Q6_V_vror_VR(vd01, 62));
        const HVX_Vector s23     = Q6_V_vmux_QVV(q2, vd23, Q6_V_vror_VR(vd23, 62));
        s03                      = Q6_V_vmux_QVV(q4, s01, Q6_V_vror_VR(s23, 124));
    }
    {
        const HVX_Vector vx45    = q_f16[2];
        const HVX_Vector vx67    = q_f16[3];
        const HVX_Vector vmax45  = q4_fa_reduce_max_32_f16(hvx_vec_abs_f16(vx45));
        const HVX_Vector vmax67  = q4_fa_reduce_max_32_f16(hvx_vec_abs_f16(vx67));
        const HVX_Vector vd45    = fa_mul_f16_f16(vmax45, inv127_hf);
        const HVX_Vector vd67    = fa_mul_f16_f16(vmax67, inv127_hf);
        const HVX_Vector q45_i16 = hvx_vec_i16_from_hf_rnd_sat(fa_mul_f16_f16(vx45, hvx_vec_inverse_f16(vd45)));
        const HVX_Vector q67_i16 = hvx_vec_i16_from_hf_rnd_sat(fa_mul_f16_f16(vx67, hvx_vec_inverse_f16(vd67)));
        q_qs_out[1]              = Q6_Vb_vpack_VhVh_sat(q67_i16, q45_i16);
        const HVX_Vector s45     = Q6_V_vmux_QVV(q2, vd45, Q6_V_vror_VR(vd45, 62));
        const HVX_Vector s67     = Q6_V_vmux_QVV(q2, vd67, Q6_V_vror_VR(vd67, 62));
        s47                      = Q6_V_vmux_QVV(q4, s45, Q6_V_vror_VR(s67, 124));
    }
    const HVX_Vector s07    = Q6_V_vmux_QVV(q8, s03, Q6_V_vror_VR(s47, 120));
    const HVX_Vector d8_f32 = hvx_vec_mul_f32_f32(Q6_V_lo_W(hvx_vec_f16_to_f32(s07)), hvx_vec_splat_f32(Q4_ATTN_SCALE));
    const HVX_Vector d16    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), d8_f32, Q6_V_vror_VR(d8_f32, 96));
    *q_d_4x_out             = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), d16,    Q6_V_vror_VR(d16,    64));
}

// Native INT8 block-32 dot product for 4 KV slots x 256 dims -> 32 int32s [slot0.b0..b7 .. slot3.b0..b7]
static inline HVX_Vector q4_fa_q8_dot4_i32(
        const HVX_Vector * restrict k_qs,
        HVX_Vector                  q0,
        HVX_Vector                  q1) {
    const HVX_VectorPair p0  = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[1], q1), Q6_Vw_vrmpy_VbVb(k_qs[0], q0), -4);
    const HVX_Vector     t0  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0), Q6_V_hi_W(p0));

    const HVX_VectorPair p1  = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[3], q1), Q6_Vw_vrmpy_VbVb(k_qs[2], q0), -4);
    const HVX_Vector     t1  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p1), Q6_V_hi_W(p1));

    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(t1, t0, -4);
    const HVX_Vector     t01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01));

    const HVX_VectorPair p2  = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[5], q1), Q6_Vw_vrmpy_VbVb(k_qs[4], q0), -4);
    const HVX_Vector     t2  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p2), Q6_V_hi_W(p2));

    const HVX_VectorPair p3  = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(k_qs[7], q1), Q6_Vw_vrmpy_VbVb(k_qs[6], q0), -4);
    const HVX_Vector     t3  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p3), Q6_V_hi_W(p3));

    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(t3, t2, -4);
    const HVX_Vector     t23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23));

    const HVX_VectorPair p03 = Q6_W_vdeal_VVR(t23, t01, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p03), Q6_V_hi_W(p03));
}

static inline HVX_Vector q4_fa_q8_dot8_f32(
        const HVX_Vector * restrict k_qs,
        HVX_Vector                  kd_lo,
        HVX_Vector                  kd_hi,
        HVX_Vector                  q0,
        HVX_Vector                  q1,
        HVX_Vector                  qd_4x) {
    const HVX_Vector     d03  = q4_fa_q8_dot4_i32(k_qs + 0u, q0, q1);
    const HVX_Vector     sc03 = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(d03), hvx_vec_mul_f32_f32(qd_4x, kd_lo));
    const HVX_Vector     d47  = q4_fa_q8_dot4_i32(k_qs + 8u, q0, q1);
    const HVX_Vector     sc47 = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(d47), hvx_vec_mul_f32_f32(qd_4x, kd_hi));
    const HVX_VectorPair dp   = Q6_W_vdeal_VVR(sc47, sc03, -4);
    return hvx_vec_add_f32_f32(Q6_V_lo_W(dp), Q6_V_hi_W(dp));
}

// Compute 32 QK dot scores (F32) directly from planar Q8_0 K without dequantizing K
static __attribute__((noinline)) HVX_Vector q4_fa_q8_dot32_f32(
        const HVX_Vector * restrict k_qs,
        const HVX_Vector * restrict k_d_f32,
        HVX_Vector                  q0,
        HVX_Vector                  q1,
        HVX_Vector                  qd_4x) {
    const HVX_Vector     p0  = q4_fa_q8_dot8_f32(k_qs + 0u,  k_d_f32[0], k_d_f32[1], q0, q1, qd_4x);
    const HVX_Vector     p1  = q4_fa_q8_dot8_f32(k_qs + 16u, k_d_f32[2], k_d_f32[3], q0, q1, qd_4x);
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(p1, p0, -4);
    const HVX_Vector     s01 = hvx_vec_add_f32_f32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));

    const HVX_Vector     p2  = q4_fa_q8_dot8_f32(k_qs + 32u, k_d_f32[4], k_d_f32[5], q0, q1, qd_4x);
    const HVX_Vector     p3  = q4_fa_q8_dot8_f32(k_qs + 48u, k_d_f32[6], k_d_f32[7], q0, q1, qd_4x);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(p3, p2, -4);
    const HVX_Vector     s23 = hvx_vec_add_f32_f32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));

    const HVX_VectorPair p03 = Q6_W_vdeal_VVR(s23, s01, -4);
    return hvx_vec_add_f32_f32(Q6_V_lo_W(p03), Q6_V_hi_W(p03));
}

// Dequantize 1 planar Q8_0 V block (nb <= 64 slots) -> FP16 once for all 8 GQA Q heads x Tb tokens
static __attribute__((noinline)) void q4_fa_q8_dequant_v_block(
        __fp16 * restrict        dst_f16,
        const int8_t * restrict  v_qs_base,
        const __fp16 * restrict  v_d_base,
        uint32_t                 nb) {
    const HVX_Vector * restrict v_qs_v = (const HVX_Vector *) v_qs_base;
    const HVX_Vector * restrict v_d_v  = (const HVX_Vector *) v_d_base;
    HVX_Vector * restrict       vo     = (HVX_Vector *) dst_f16;

    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t j0 = g << 3;
        if (j0 >= nb) {
            break;
        }
        HVX_Vector     vd_cur = v_d_v[g];
        const uint32_t k_lim  = (nb - j0 < 8u) ? (nb - j0) : 8u;
        #pragma clang loop unroll(disable)
        for (uint32_t k = 0u; k < k_lim; ++k) {
            const HVX_Vector     s01 = hvx_vec_repl_2x_f16(vd_cur);
            const HVX_Vector     s23 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 4));
            const HVX_Vector     s45 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 8));
            const HVX_Vector     s67 = hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd_cur, 12));
            const HVX_VectorPair qh0 = Q6_Wh_vunpack_Vb(v_qs_v[0]);
            const HVX_VectorPair qh1 = Q6_Wh_vunpack_Vb(v_qs_v[1]);

            vo[0] = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh0)), s01);
            vo[1] = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh0)), s23);
            vo[2] = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh1)), s45);
            vo[3] = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh1)), s67);

            v_qs_v += 2u;
            vo     += 4u;
            vd_cur  = Q6_V_vror_VR(vd_cur, 16);
        }
    }
}

// Compute 32 QK dot scores (F32) for 2 Q heads sharing up to 32 FP16 K rows (D=256)
static __attribute__((noinline)) void q4_fa_f16_qk_dot32_2h(
        const uint8_t * restrict q0_ptr,
        const uint8_t * restrict q1_ptr,
        const uint8_t * restrict k_base,
        uint32_t                 n_rows,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    const HVX_Vector * restrict vq0 = (const HVX_Vector *) q0_ptr;
    const HVX_Vector * restrict vq1 = (const HVX_Vector *) q1_ptr;

    HVX_Vector sums0 = Q6_V_vzero();
    HVX_Vector sums1 = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t j = 0u; j < n_rows; j += 4u) {
        const HVX_Vector * restrict q0_p = vq0;
        const HVX_Vector * restrict q1_p = vq1;
        __asm__ volatile("" : "+r"(q0_p), "+r"(q1_p));

        const uint32_t j1 = (j + 1u < n_rows) ? (j + 1u) : j;
        const uint32_t j2 = (j + 2u < n_rows) ? (j + 2u) : j;
        const uint32_t j3 = (j + 3u < n_rows) ? (j + 3u) : j;

        const HVX_Vector * restrict vk0 = (const HVX_Vector *) (k_base + (size_t) j  * 512u);
        const HVX_Vector * restrict vk1 = (const HVX_Vector *) (k_base + (size_t) j1 * 512u);
        const HVX_Vector * restrict vk2 = (const HVX_Vector *) (k_base + (size_t) j2 * 512u);
        const HVX_Vector * restrict vk3 = (const HVX_Vector *) (k_base + (size_t) j3 * 512u);

        HVX_VectorPair a0 = Q6_W_vzero();
        HVX_VectorPair a1 = Q6_W_vzero();
        HVX_VectorPair b0 = Q6_W_vzero();
        HVX_VectorPair b1 = Q6_W_vzero();

        #pragma unroll(4)
        for (uint32_t i = 0u; i < 4u; ++i) {
            const HVX_Vector q0_v = q0_p[i];
            const HVX_Vector q1_v = q1_p[i];
            const HVX_Vector k0_v = vk0[i];
            const HVX_Vector k1_v = vk1[i];

            a0 = hvx_vec_mpyacc_f32_f16(a0, k0_v, q0_v);
            b0 = hvx_vec_mpyacc_f32_f16(b0, k0_v, q1_v);
            a1 = hvx_vec_mpyacc_f32_f16(a1, k1_v, q0_v);
            b1 = hvx_vec_mpyacc_f32_f16(b1, k1_v, q1_v);
        }

        HVX_Vector ra0 = hvx_vec_add_f32_f32(Q6_V_lo_W(a0), Q6_V_hi_W(a0));
        HVX_Vector ra1 = hvx_vec_add_f32_f32(Q6_V_lo_W(a1), Q6_V_hi_W(a1));
        HVX_Vector rb0 = hvx_vec_add_f32_f32(Q6_V_lo_W(b0), Q6_V_hi_W(b0));
        HVX_Vector rb1 = hvx_vec_add_f32_f32(Q6_V_lo_W(b1), Q6_V_hi_W(b1));
        __asm__ volatile("" : "+v"(ra0), "+v"(ra1), "+v"(rb0), "+v"(rb1));

        HVX_VectorPair a2 = Q6_W_vzero();
        HVX_VectorPair a3 = Q6_W_vzero();
        HVX_VectorPair b2 = Q6_W_vzero();
        HVX_VectorPair b3 = Q6_W_vzero();

        #pragma unroll(4)
        for (uint32_t i = 0u; i < 4u; ++i) {
            const HVX_Vector q0_v = q0_p[i];
            const HVX_Vector q1_v = q1_p[i];
            const HVX_Vector k2_v = vk2[i];
            const HVX_Vector k3_v = vk3[i];

            a2 = hvx_vec_mpyacc_f32_f16(a2, k2_v, q0_v);
            b2 = hvx_vec_mpyacc_f32_f16(b2, k2_v, q1_v);
            a3 = hvx_vec_mpyacc_f32_f16(a3, k3_v, q0_v);
            b3 = hvx_vec_mpyacc_f32_f16(b3, k3_v, q1_v);
        }

        const HVX_Vector_x4 ra = { .v = {
            ra0,
            ra1,
            hvx_vec_add_f32_f32(Q6_V_lo_W(a2), Q6_V_hi_W(a2)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(a3), Q6_V_hi_W(a3)),
        } };
        const HVX_Vector_x4 rb = { .v = {
            rb0,
            rb1,
            hvx_vec_add_f32_f32(Q6_V_lo_W(b2), Q6_V_hi_W(b2)),
            hvx_vec_add_f32_f32(Q6_V_lo_W(b3), Q6_V_hi_W(b3)),
        } };
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * sizeof(float));
        sums0 = Q6_V_vmux_QVV(pred, sums0, hvx_vec_reduce_sum_f32x4(ra));
        sums1 = Q6_V_vmux_QVV(pred, sums1, hvx_vec_reduce_sum_f32x4(rb));
    }

    const HVX_Vector v_scale = hvx_vec_splat_f32(Q4_ATTN_SCALE);
    *scores0_out = hvx_vec_mul_f32_f32(v_scale, sums0);
    *scores1_out = hvx_vec_mul_f32_f32(v_scale, sums1);
}

// Vectorized online softmax for 1 Q head on 1 KV block (up to 64 slots) -> FP16 P + F32 rescale alpha
static __attribute__((noinline)) void q4_fa_softmax_head_f32(
        HVX_Vector            scores0,
        HVX_Vector            scores1,
        HVX_Vector            vm0,
        HVX_Vector            vm1,
        int32_t               t_bit,
        float * restrict      m_io,
        float * restrict      l_io,
        HVX_Vector * restrict P_f16_out,
        HVX_Vector * restrict alpha_out) {
    const HVX_Vector     v_zero    = Q6_V_vzero();
    const HVX_Vector     v_neg_big = hvx_vec_splat_f32(-1e30f);
    const HVX_Vector     v_min_exp = hvx_vec_splat_f32(-40.0f);
    const HVX_Vector     v_bit     = Q6_V_vsplat_R(t_bit);
    const HVX_VectorPred p_val0    = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vm0, v_bit), v_bit);
    const HVX_VectorPred p_val1    = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vm1, v_bit), v_bit);

    const HVX_Vector s0    = Q6_V_vmux_QVV(p_val0, scores0, v_neg_big);
    const HVX_Vector s1    = Q6_V_vmux_QVV(p_val1, scores1, v_neg_big);
    const float      m_blk = hvx_vec_get_f32(hvx_vec_reduce_max_f32(Q6_Vsf_vmax_VsfVsf(s0, s1)));
    const float      l_old = *l_io;
    const float      m_old = *m_io;
    const float      m_new = (l_old == 0.0f) ? m_blk : ((m_blk > m_old) ? m_blk : m_old);
    const float      m_dif = (l_old == 0.0f) ? -80.0f : (m_old - m_new);

    HVX_Vector v_alpha;
    float      alpha;
    if (l_old == 0.0f) {
        v_alpha = v_zero;
        alpha   = 0.0f;
    } else if (m_dif == 0.0f) {
        v_alpha = hvx_vec_splat_f32(1.0f);
        alpha   = 1.0f;
    } else {
        const HVX_Vector     v_md  = hvx_vec_splat_f32(m_dif);
        const HVX_VectorPred p_aok = Q6_Q_vcmp_gt_VsfVsf(v_md, v_min_exp);
        v_alpha = Q6_V_vmux_QVV(p_aok, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(v_md, v_min_exp)), v_zero);
        alpha   = hvx_vec_get_f32(v_alpha);
    }

    const HVX_Vector     v_mn   = hvx_vec_splat_f32(m_new);
    const HVX_Vector     d0     = hvx_vec_sub_f32_f32(s0, v_mn);
    const HVX_Vector     d1     = hvx_vec_sub_f32_f32(s1, v_mn);
    const HVX_VectorPred p0     = Q6_Q_and_QQ(p_val0, Q6_Q_vcmp_gt_VsfVsf(d0, v_min_exp));
    const HVX_VectorPred p1     = Q6_Q_and_QQ(p_val1, Q6_Q_vcmp_gt_VsfVsf(d1, v_min_exp));
    const HVX_Vector     v_ones = Q6_V_vsplat_R(-1);
    const HVX_Vector     ok_f16 = Q6_Vh_vpacke_VwVw(Q6_V_vmux_QVV(p1, v_ones, v_zero),
                                                    Q6_V_vmux_QVV(p0, v_ones, v_zero));

#if __HVX_ARCH__ >= 81
    const HVX_Vector v_log2e = hvx_vec_splat_f32(1.4426950408889634f);
    const HVX_Vector v_n60   = hvx_vec_splat_f32(-60.0f);
    const HVX_Vector e0      = Q6_V_vmux_QVV(p0, hvx_vec_mul_f32_f32(Q6_Vsf_vmax_VsfVsf(d0, v_min_exp), v_log2e), v_n60);
    const HVX_Vector e1      = Q6_V_vmux_QVV(p1, hvx_vec_mul_f32_f32(Q6_Vsf_vmax_VsfVsf(d1, v_min_exp), v_log2e), v_n60);
    const HVX_Vector P_f16   = Q6_V_vand_VV(hvx_vec_exp2_neg_f16(hvx_vec_f32_to_f16(e0, e1)), ok_f16);
#else
    const HVX_Vector w0_f32  = Q6_V_vmux_QVV(p0, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(d0, v_min_exp)), v_zero);
    const HVX_Vector w1_f32  = Q6_V_vmux_QVV(p1, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(d1, v_min_exp)), v_zero);
    const HVX_Vector P_f16   = Q6_V_vand_VV(hvx_vec_f32_to_f16(w0_f32, w1_f32), ok_f16);
#endif

    const HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P_f16);
    const float          w_sum  = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(
        hvx_vec_add_f32_f32(Q6_V_lo_W(P_pair), Q6_V_hi_W(P_pair))));

    *l_io      = l_old * alpha + w_sum;
    *m_io      = m_new;
    *P_f16_out = P_f16;
    *alpha_out = v_alpha;
}

// 4-Q-head fused 2-pass PV accumulation for D=256 in dealt layout (4x fewer V loads, fused rescale)
static __attribute__((noinline)) void q4_fa_pv_accum_256_4h_dealt(
        float * restrict        o_4h,
        const __fp16 * restrict v_base,
        const HVX_Vector *      P_in,
        const HVX_Vector *      alpha_in,
        uint32_t                nb) {
    HVX_VectorPair * const vp0 = (HVX_VectorPair *) (o_4h + 0u * Q4_ATTN_HEAD_DIM);
    HVX_VectorPair * const vp1 = (HVX_VectorPair *) (o_4h + 1u * Q4_ATTN_HEAD_DIM);
    HVX_VectorPair * const vp2 = (HVX_VectorPair *) (o_4h + 2u * Q4_ATTN_HEAD_DIM);
    HVX_VectorPair * const vp3 = (HVX_VectorPair *) (o_4h + 3u * Q4_ATTN_HEAD_DIM);

    uint16_t p_s[4][64] __attribute__((aligned(128)));
    ((HVX_Vector *) p_s[0])[0] = P_in[0];
    ((HVX_Vector *) p_s[1])[0] = P_in[1];
    ((HVX_Vector *) p_s[2])[0] = P_in[2];
    ((HVX_Vector *) p_s[3])[0] = P_in[3];

    #pragma clang loop unroll(disable)
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t   off = half << 1;
        const HVX_Vector ms0 = alpha_in[0];
        const HVX_Vector ms1 = alpha_in[1];
        const HVX_Vector ms2 = alpha_in[2];
        const HVX_Vector ms3 = alpha_in[3];

        HVX_VectorPair a0 = vp0[off + 0u];
        HVX_VectorPair a1 = vp0[off + 1u];
        HVX_VectorPair b0 = vp1[off + 0u];
        HVX_VectorPair b1 = vp1[off + 1u];
        HVX_VectorPair c0 = vp2[off + 0u];
        HVX_VectorPair c1 = vp2[off + 1u];
        HVX_VectorPair d0 = vp3[off + 0u];
        HVX_VectorPair d1 = vp3[off + 1u];

        a0 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(a0), ms0), hvx_vec_mul_f32_f32(Q6_V_lo_W(a0), ms0));
        a1 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(a1), ms0), hvx_vec_mul_f32_f32(Q6_V_lo_W(a1), ms0));
        b0 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(b0), ms1), hvx_vec_mul_f32_f32(Q6_V_lo_W(b0), ms1));
        b1 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(b1), ms1), hvx_vec_mul_f32_f32(Q6_V_lo_W(b1), ms1));
        c0 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(c0), ms2), hvx_vec_mul_f32_f32(Q6_V_lo_W(c0), ms2));
        c1 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(c1), ms2), hvx_vec_mul_f32_f32(Q6_V_lo_W(c1), ms2));
        d0 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(d0), ms3), hvx_vec_mul_f32_f32(Q6_V_lo_W(d0), ms3));
        d1 = Q6_W_vcombine_VV(hvx_vec_mul_f32_f32(Q6_V_hi_W(d1), ms3), hvx_vec_mul_f32_f32(Q6_V_lo_W(d1), ms3));

        const HVX_Vector * v_ptr = ((const HVX_Vector *) v_base) + off;
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0u; j < nb; ++j) {
            const HVX_Vector v0 = v_ptr[0];
            const HVX_Vector v1 = v_ptr[1];
            v_ptr += 4u;

            const HVX_Vector s0 = Q6_Vh_vsplat_R((int32_t) p_s[0][j]);
            const HVX_Vector s1 = Q6_Vh_vsplat_R((int32_t) p_s[1][j]);
            const HVX_Vector s2 = Q6_Vh_vsplat_R((int32_t) p_s[2][j]);
            const HVX_Vector s3 = Q6_Vh_vsplat_R((int32_t) p_s[3][j]);

            a0 = hvx_vec_mpyacc_f32_f16(a0, v0, s0);
            a1 = hvx_vec_mpyacc_f32_f16(a1, v1, s0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, v0, s1);
            b1 = hvx_vec_mpyacc_f32_f16(b1, v1, s1);
            c0 = hvx_vec_mpyacc_f32_f16(c0, v0, s2);
            c1 = hvx_vec_mpyacc_f32_f16(c1, v1, s2);
            d0 = hvx_vec_mpyacc_f32_f16(d0, v0, s3);
            d1 = hvx_vec_mpyacc_f32_f16(d1, v1, s3);
        }

        vp0[off + 0u] = a0; vp0[off + 1u] = a1;
        vp1[off + 0u] = b0; vp1[off + 1u] = b1;
        vp2[off + 0u] = c0; vp2[off + 1u] = c1;
        vp3[off + 0u] = d0; vp3[off + 1u] = d1;
    }
}

static __attribute__((noinline)) void q4_fa_undeal_o_8h(float * restrict o_8h) {
    HVX_VectorPair * const vp = (HVX_VectorPair *) o_8h;
    #pragma unroll(4)
    for (uint32_t i = 0u; i < 32u; ++i) {
        const HVX_VectorPair v = vp[i];
        vp[i] = Q6_W_vshuff_VVR(Q6_V_hi_W(v), Q6_V_lo_W(v), -4);
    }
}

static inline uint32_t q4_fa_unpack_valid_mask(
        const uint8_t * restrict valid_mask,
        uint32_t                 nb,
        HVX_Vector * restrict    vm0_out,
        HVX_Vector * restrict    vm1_out) {
    const HVX_Vector     v_vm = Q6_V_vand_QV(Q6_Q_vsetq_R(nb), *(const HVX_Vector *) valid_mask);
    const HVX_VectorPair vw   = Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_vm)));
    const HVX_Vector     vm0  = Q6_V_lo_W(vw);
    const HVX_Vector     vm1  = Q6_V_hi_W(vw);
    *vm0_out = vm0;
    *vm1_out = vm1;

    HVX_Vector v_act = Q6_V_vor_VV(vm0, vm1);
    v_act = Q6_V_vor_VV(v_act, Q6_V_vror_VR(v_act, 64));
    v_act = Q6_V_vor_VV(v_act, Q6_V_vror_VR(v_act, 32));
    v_act = Q6_V_vor_VV(v_act, Q6_V_vror_VR(v_act, 16));
    v_act = Q6_V_vor_VV(v_act, Q6_V_vror_VR(v_act, 8));
    v_act = Q6_V_vor_VV(v_act, Q6_V_vror_VR(v_act, 4));
    return (uint32_t) Q6_R_vextract_VR(v_act, 0);
}

// Process a block of nb <= 64 planar Q8_0 KV slots using zero-dequant vrmpy QK and 4-head dealt PV
static __attribute__((noinline)) void q4_fa_q8_gqa8_block_batch(
        const int8_t * restrict   k_blk,
        const __fp16 * restrict   kd_blk,
        const int8_t * restrict   v_blk,
        const __fp16 * restrict   vd_blk,
        const uint8_t * restrict  valid_mask,
        uint32_t                  nb,
        uint32_t                  Tb,
        const HVX_Vector *        q_qs_base,
        const HVX_Vector *        q_d4x_base,
        HVX_Vector * restrict     kd_f32,
        __fp16 * restrict         v_f16_tmp,
        q4_fa_split_partial *     partials_base,
        uint32_t                  h_kv,
        uint32_t                  sp,
        float                     m_max[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO],
        float                     l_sum[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO]) {
    if (nb == 0u) {
        return;
    }

    HVX_Vector     vm0, vm1;
    const uint32_t active_t = q4_fa_unpack_valid_mask(valid_mask, nb, &vm0, &vm1);
    if (active_t == 0u) {
        return;
    }

    const HVX_Vector * const kd_v = (const HVX_Vector *) kd_blk;
    const uint32_t           n_kd = (nb > 32u) ? 8u : 4u;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < n_kd; ++i) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(kd_v[i]);
        kd_f32[2u * i + 0u] = Q6_V_lo_W(p);
        kd_f32[2u * i + 1u] = Q6_V_hi_W(p);
    }

    q4_fa_q8_dequant_v_block(v_f16_tmp, v_blk, vd_blk, nb);

    const HVX_Vector * const k_qs_v = (const HVX_Vector *) k_blk;
    for (uint32_t t = 0u; t < Tb; ++t) {
        if (((active_t >> t) & 1u) == 0u) {
            continue;
        }
        const int32_t        t_bit = (int32_t) (1u << t);
        const HVX_Vector *   q_qs  = q_qs_base  + (size_t) t * Q4_ATTN_GQA_RATIO * 2u;
        const HVX_Vector *   q_d4x = q_d4x_base + (size_t) t * Q4_ATTN_GQA_RATIO;
        q4_fa_split_partial * op   = partials_base + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;

        #pragma clang loop unroll(disable)
        for (uint32_t g0 = 0u; g0 < Q4_ATTN_GQA_RATIO; g0 += 4u) {
            HVX_Vector P4[4], A4[4];
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t   g   = g0 + k;
                const HVX_Vector q0  = q_qs[2u * g + 0u];
                const HVX_Vector q1  = q_qs[2u * g + 1u];
                const HVX_Vector qd  = q_d4x[g];
                const HVX_Vector s0  = q4_fa_q8_dot32_f32(k_qs_v, kd_f32, q0, q1, qd);
                const HVX_Vector s1  = (nb > 32u)
                    ? q4_fa_q8_dot32_f32(k_qs_v + 64u, kd_f32 + 8u, q0, q1, qd)
                    : Q6_V_vzero();
                q4_fa_softmax_head_f32(s0, s1, vm0, vm1, t_bit, &m_max[t][g], &l_sum[t][g], &P4[k], &A4[k]);
            }
            q4_fa_pv_accum_256_4h_dealt(op->o[g0], v_f16_tmp, P4, A4, nb);
        }
    }
}

static inline uint32_t q4_fa_q8_sparse_push_block(
        dma_queue *                     dq,
        const q4_attn_fa_q8_split_ctx * st,
        uint64_t                        kh_base,
        uint64_t                        kdh_base,
        uint64_t                        vh_base,
        uint64_t                        vdh_base,
        int8_t *                        k_dst,
        __fp16 *                        kd_dst,
        int8_t *                        v_dst,
        __fp16 *                        vd_dst,
        uint8_t *                       valid_mask,
        uint32_t *                      pi_io,
        uint32_t                        p_end,
        uint32_t *                      n_dma_out) {
    uint32_t pi     = *pi_io;
    uint32_t nb     = 0u;
    uint32_t n_dmas = 0u;
    const uint32_t Tb = st->T_batch;

    while (pi < p_end && nb + Q4_IDX_KPOOL <= Q4_FA_Q8_CHUNK) {
        const uint32_t run_p0 = st->vtcm_sorted_pools[pi];
        uint32_t       run_np = 1u;
        while (pi + run_np < p_end &&
               nb + (run_np + 1u) * Q4_IDX_KPOOL <= Q4_FA_Q8_CHUNK &&
               st->vtcm_sorted_pools[pi + run_np] == run_p0 + run_np) {
            run_np++;
        }
        const uint32_t slot0 = run_p0 * Q4_IDX_KPOOL;
        const uint32_t n_sl  = (slot0 < st->kv_len) ? hex_smin(run_np * Q4_IDX_KPOOL, st->kv_len - slot0) : 0u;
        if (n_sl > 0u) {
            q4_fa_q8_push_chunk(dq,
                                k_dst  + (size_t) nb * Q4_ATTN_HEAD_DIM,
                                kd_dst + (size_t) nb * 8u,
                                v_dst  + (size_t) nb * Q4_ATTN_HEAD_DIM,
                                vd_dst + (size_t) nb * 8u,
                                kh_base, kdh_base, vh_base, vdh_base, st->sl, slot0, n_sl);
            n_dmas += 4u;
            for (uint32_t j = 0u; j < n_sl; ++j) {
                const uint32_t p_off = j >> 2;
                const uint8_t  pm    = st->vtcm_sorted_masks[pi + p_off];
                const int32_t  kp    = st->vtcm_kv_pos[slot0 + j];
                uint8_t        vm    = 0u;
                if (kp >= 0) {
                    for (uint32_t t = 0u; t < Tb; ++t) {
                        if (((pm >> t) & 1u) != 0u && kp <= st->q_pos[t]) {
                            vm |= (uint8_t) (1u << t);
                        }
                    }
                }
                valid_mask[nb + j] = vm;
            }
            nb += n_sl;
        }
        pi += run_np;
    }
    *pi_io     = pi;
    *n_dma_out = n_dmas;
    return nb;
}

// 8 workers = 2 KV heads x 4 KV splits; each worker shares K/V DMAs across T_batch <= 4 tokens and 8 GQA Q-heads
static inline void q4_attn_fa_q8_split_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 is_sparse) {
    (void) nth;
    const q4_attn_fa_q8_split_ctx * st = (const q4_attn_fa_q8_split_ctx *) data;
    dma_queue *                     dq = th->dma_q;

    const uint32_t h_kv = ith >> 2;
    const uint32_t sp   = ith & 3u;
    const uint32_t Tb   = st->T_batch;

    const size_t q_grp_b   = (size_t) Q4_ATTN_GQA_RATIO * Q4_ATTN_HEAD_DIM * sizeof(__fp16); // 4 KB
    const size_t q_qs_b    = (size_t) Tb * Q4_ATTN_GQA_RATIO * 256u;                         // 2..8 KB
    const size_t q_d4x_b   = (size_t) Tb * Q4_ATTN_GQA_RATIO * 128u;                         // 1..4 KB
    const size_t kv_blk_b  = (size_t) Q4_FA_Q8_CHUNK * Q4_ATTN_HEAD_DIM;                     // 16 KB
    const size_t kvd_blk_b = (size_t) Q4_FA_Q8_CHUNK * 16u;                                  // 1 KB
    const size_t pp_blk_b  = 2u * kv_blk_b + 2u * kvd_blk_b;                                 // 34 KB
    const size_t vf16_b    = (size_t) Q4_FA_Q8_CHUNK * Q4_ATTN_HEAD_DIM * sizeof(__fp16);    // 32 KB
    const size_t kdf32_b   = 16u * sizeof(HVX_Vector);                                       // 2 KB
    const size_t w_stride  = q_grp_b + q_qs_b + q_d4x_b + 2u * pp_blk_b + vf16_b + kdf32_b;

    uint8_t *    base      = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *     q_grp     = (__fp16 *) base;
    HVX_Vector * q_qs_buf  = (HVX_Vector *) (base + q_grp_b);
    HVX_Vector * q_d4x_buf = (HVX_Vector *) (base + q_grp_b + q_qs_b);
    int8_t *     k_buf[2];
    int8_t *     v_buf[2];
    __fp16 *     kd_buf[2];
    __fp16 *     vd_buf[2];
    uint8_t *    pp_base   = base + q_grp_b + q_qs_b + q_d4x_b;
    for (uint32_t p = 0u; p < 2u; ++p) {
        uint8_t * pb = pp_base + (size_t) p * pp_blk_b;
        k_buf[p]     = (int8_t *) pb;
        v_buf[p]     = (int8_t *) (pb + kv_blk_b);
        kd_buf[p]    = (__fp16 *) (pb + 2u * kv_blk_b);
        vd_buf[p]    = (__fp16 *) (pb + 2u * kv_blk_b + kvd_blk_b);
    }
    __fp16 *     v_f16_tmp = (__fp16 *)     (pp_base + 2u * pp_blk_b);
    HVX_Vector * kd_f32    = (HVX_Vector *) (pp_base + 2u * pp_blk_b + vf16_b);

    float m_max[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO];
    float l_sum[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO];

    for (uint32_t t = 0u; t < Tb; ++t) {
        const uint64_t q_off = ((uint64_t) (st->tok_base + t) * Q4_ATTN_Q_DIM
                              + (uint64_t) h_kv * Q4_ATTN_GQA_RATIO * Q4_ATTN_HEAD_DIM) * sizeof(__fp16);
        dma_sync_read(dq, q_grp, st->q_addr + q_off, q_grp_b);

        HVX_Vector *          q_qs_t  = q_qs_buf  + (size_t) t * Q4_ATTN_GQA_RATIO * 2u;
        HVX_Vector *          q_d4x_t = q_d4x_buf + (size_t) t * Q4_ATTN_GQA_RATIO;
        q4_fa_split_partial * op      = st->vtcm_partials + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;
        HVX_Vector (*o_acc_t)[8]      = (HVX_Vector (*)[8]) op->o;

        for (uint32_t g = 0u; g < Q4_ATTN_GQA_RATIO; ++g) {
            q4_fa_quant_q_to_q8_256((const HVX_Vector *) (q_grp + (size_t) g * Q4_ATTN_HEAD_DIM),
                                    q_qs_t + 2u * g, &q_d4x_t[g]);
            for (uint32_t i = 0u; i < 8u; ++i) {
                o_acc_t[g][i] = Q6_V_vzero();
            }
            m_max[t][g] = -1e30f;
            l_sum[t][g] = 0.0f;
        }
    }

    const uint64_t kh_base  = st->k_cache_base  + (uint64_t) h_kv * st->sl->kv_head_bytes;
    const uint64_t vh_base  = st->v_cache_base  + (uint64_t) h_kv * st->sl->kv_head_bytes;
    const uint64_t kdh_base = st->kd_cache_base + (uint64_t) h_kv * st->sl->kvd_head_bytes;
    const uint64_t vdh_base = st->vd_cache_base + (uint64_t) h_kv * st->sl->kvd_head_bytes;
    uint8_t        valid_mask[128] __attribute__((aligned(128)));

    if (!is_sparse) {
        const uint32_t s_per = (st->kv_len + Q4_FA_SPLIT_K - 1u) / Q4_FA_SPLIT_K;
        const uint32_t s_beg = sp * s_per;
        const uint32_t s_end = hex_smin(s_beg + s_per, st->kv_len);

        if (s_beg < s_end) {
            const uint32_t nb0 = hex_smin(Q4_FA_Q8_CHUNK, s_end - s_beg);
            q4_fa_q8_push_chunk(dq, k_buf[0], kd_buf[0], v_buf[0], vd_buf[0],
                                kh_base, kdh_base, vh_base, vdh_base, st->sl, s_beg, nb0);

            for (uint32_t s0 = s_beg; s0 < s_end; s0 += Q4_FA_Q8_CHUNK) {
                const uint32_t cur = ((s0 - s_beg) / Q4_FA_Q8_CHUNK) & 1u;
                const uint32_t nb  = hex_smin(Q4_FA_Q8_CHUNK, s_end - s0);
                dma_queue_pop(dq); dma_queue_pop(dq); dma_queue_pop(dq); dma_queue_pop(dq);

                const uint32_t nxt_s0 = s0 + Q4_FA_Q8_CHUNK;
                if (nxt_s0 < s_end) {
                    const uint32_t nxt = cur ^ 1u;
                    q4_fa_q8_push_chunk(dq, k_buf[nxt], kd_buf[nxt], v_buf[nxt], vd_buf[nxt],
                                        kh_base, kdh_base, vh_base, vdh_base,
                                        st->sl, nxt_s0, hex_smin(Q4_FA_Q8_CHUNK, s_end - nxt_s0));
                }

                for (uint32_t j = 0u; j < nb; ++j) {
                    const int32_t kp = st->vtcm_kv_pos[s0 + j];
                    uint8_t       vm = 0u;
                    if (kp >= 0) {
                        for (uint32_t t = 0u; t < Tb; ++t) {
                            if (kp <= st->q_pos[t]) {
                                vm |= (uint8_t) (1u << t);
                            }
                        }
                    }
                    valid_mask[j] = vm;
                }
                q4_fa_q8_gqa8_block_batch(k_buf[cur], kd_buf[cur], v_buf[cur], vd_buf[cur],
                                          valid_mask, nb, Tb, q_qs_buf, q_d4x_buf, kd_f32, v_f16_tmp,
                                          st->vtcm_partials, h_kv, sp, m_max, l_sum);
            }
        }
    } else {
        // Sparse path: ping-pong double-buffered 64-slot coalesced pool runs
        const uint32_t p_per = (st->n_sorted_pools + Q4_FA_SPLIT_K - 1u) / Q4_FA_SPLIT_K;
        const uint32_t p_beg = sp * p_per;
        const uint32_t p_end = hex_smin(p_beg + p_per, st->n_sorted_pools);

        uint8_t  vm_pp[2][128] __attribute__((aligned(128)));
        uint32_t pi      = p_beg;
        uint32_t nb_pp[2]   = { 0u, 0u };
        uint32_t ndma_pp[2] = { 0u, 0u };

        while (pi < p_end && nb_pp[0] == 0u) {
            nb_pp[0] = q4_fa_q8_sparse_push_block(dq, st, kh_base, kdh_base, vh_base, vdh_base,
                                                  k_buf[0], kd_buf[0], v_buf[0], vd_buf[0],
                                                  vm_pp[0], &pi, p_end, &ndma_pp[0]);
        }

        uint32_t cur = 0u;
        while (nb_pp[cur] > 0u) {
            for (uint32_t d = 0u; d < ndma_pp[cur]; ++d) {
                dma_queue_pop(dq);
            }
            const uint32_t nxt = cur ^ 1u;
            nb_pp[nxt]   = 0u;
            ndma_pp[nxt] = 0u;
            while (pi < p_end && nb_pp[nxt] == 0u) {
                nb_pp[nxt] = q4_fa_q8_sparse_push_block(dq, st, kh_base, kdh_base, vh_base, vdh_base,
                                                        k_buf[nxt], kd_buf[nxt], v_buf[nxt], vd_buf[nxt],
                                                        vm_pp[nxt], &pi, p_end, &ndma_pp[nxt]);
            }
            q4_fa_q8_gqa8_block_batch(k_buf[cur], kd_buf[cur], v_buf[cur], vd_buf[cur],
                                      vm_pp[cur], nb_pp[cur], Tb, q_qs_buf, q_d4x_buf, kd_f32, v_f16_tmp,
                                      st->vtcm_partials, h_kv, sp, m_max, l_sum);
            cur = nxt;
        }

        // Split 3 handles KV tail (< 4 slots)
        if (sp == Q4_FA_SPLIT_K - 1u) {
            const uint32_t tail_len  = st->kv_len & 3u;
            const uint32_t tail_base = st->kv_len & ~3u;
            if (tail_len > 0u) {
                q4_fa_q8_push_chunk(dq, k_buf[0], kd_buf[0], v_buf[0], vd_buf[0],
                                    kh_base, kdh_base, vh_base, vdh_base, st->sl, tail_base, tail_len);
                dma_queue_flush(dq);
                for (uint32_t j = 0u; j < tail_len; ++j) {
                    const int32_t kp = st->vtcm_kv_pos[tail_base + j];
                    uint8_t       vm = 0u;
                    if (kp >= 0) {
                        for (uint32_t t = 0u; t < Tb; ++t) {
                            if (kp <= st->q_pos[t]) {
                                vm |= (uint8_t) (1u << t);
                            }
                        }
                    }
                    valid_mask[j] = vm;
                }
                q4_fa_q8_gqa8_block_batch(k_buf[0], kd_buf[0], v_buf[0], vd_buf[0],
                                          valid_mask, tail_len, Tb, q_qs_buf, q_d4x_buf, kd_f32, v_f16_tmp,
                                          st->vtcm_partials, h_kv, sp, m_max, l_sum);
            }
        }
    }

    for (uint32_t t = 0u; t < Tb; ++t) {
        q4_fa_split_partial * op = st->vtcm_partials + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;
        q4_fa_undeal_o_8h(&op->o[0][0]);
        hvx_vec_store_u(op->m, Q4_ATTN_GQA_RATIO * sizeof(float), hvx_vmemu(m_max[t]));
        hvx_vec_store_u(op->l, Q4_ATTN_GQA_RATIO * sizeof(float), hvx_vmemu(l_sum[t]));
    }
}

static void q4_attn_fa_q8_dense_split_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_fa_q8_split_worker_impl(th, nth, ith, data, false);
}

static void q4_attn_fa_q8_sparse_split_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_fa_q8_split_worker_impl(th, nth, ith, data, true);
}

// ---------------------------------------------------------------------------
// Native FP16 FlashAttention (dense for decode/small T, or sparse top-2048)
// ---------------------------------------------------------------------------

static inline void q4_fa_f16_push_chunk(
        dma_queue *             dq,
        __fp16 *                k_dst,
        __fp16 *                v_dst,
        uint64_t                kh_base,
        uint64_t                vh_base,
        const q4_state_layout * sl,
        uint32_t                slot0,
        uint32_t                n_slots) {
    const size_t kv_b = (size_t) n_slots * (size_t) sl->kv_slot_bytes;
    dma_queue_push(dq, dma_make_data(k_dst, kh_base + (uint64_t) slot0 * sl->kv_slot_bytes), kv_b, kv_b, kv_b, 1u);
    dma_queue_push(dq, dma_make_data(v_dst, vh_base + (uint64_t) slot0 * sl->kv_slot_bytes), kv_b, kv_b, kv_b, 1u);
}

// Process a block of nb <= 64 FP16 KV slots using 2-head dot32 QK and 4-head dealt PV
static __attribute__((noinline)) void q4_fa_f16_gqa8_block_batch(
        const __fp16 * restrict  k_blk,
        const __fp16 * restrict  v_blk,
        const uint8_t * restrict valid_mask,
        uint32_t                 nb,
        uint32_t                 Tb,
        const uint8_t *          q_p,
        size_t                   q_stride_b,
        q4_fa_split_partial *    partials_base,
        uint32_t                 h_kv,
        uint32_t                 sp,
        float                    m_max[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO],
        float                    l_sum[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO]) {
    if (nb == 0u) {
        return;
    }

    HVX_Vector     vm0, vm1;
    const uint32_t active_t = q4_fa_unpack_valid_mask(valid_mask, nb, &vm0, &vm1);
    if (active_t == 0u) {
        return;
    }

    const uint8_t * const k_bytes = (const uint8_t *) k_blk;
    const uint32_t        n0      = hex_smin(nb, 32u);
    const uint32_t        n1      = (nb > 32u) ? (nb - 32u) : 0u;

    for (uint32_t t = 0u; t < Tb; ++t) {
        if (((active_t >> t) & 1u) == 0u) {
            continue;
        }
        const int32_t         t_bit   = (int32_t) (1u << t);
        const uint8_t *       q_tok   = q_p + (size_t) t * q_stride_b;
        q4_fa_split_partial * op      = partials_base + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;

        #pragma clang loop unroll(disable)
        for (uint32_t g0 = 0u; g0 < Q4_ATTN_GQA_RATIO; g0 += 4u) {
            HVX_Vector P4[4], A4[4];
            #pragma clang loop unroll(disable)
            for (uint32_t p = 0u; p < 4u; p += 2u) {
                const uint32_t  g   = g0 + p;
                const uint8_t * qp0 = q_tok + (size_t) (g + 0u) * 512u;
                const uint8_t * qp1 = q_tok + (size_t) (g + 1u) * 512u;
                HVX_Vector      s0a, s1a, s0b = Q6_V_vzero(), s1b = Q6_V_vzero();
                q4_fa_f16_qk_dot32_2h(qp0, qp1, k_bytes, n0, &s0a, &s1a);
                if (n1 > 0u) {
                    q4_fa_f16_qk_dot32_2h(qp0, qp1, k_bytes + 32u * 512u, n1, &s0b, &s1b);
                }
                q4_fa_softmax_head_f32(s0a, s0b, vm0, vm1, t_bit, &m_max[t][g + 0u], &l_sum[t][g + 0u], &P4[p + 0u], &A4[p + 0u]);
                q4_fa_softmax_head_f32(s1a, s1b, vm0, vm1, t_bit, &m_max[t][g + 1u], &l_sum[t][g + 1u], &P4[p + 1u], &A4[p + 1u]);
            }
            q4_fa_pv_accum_256_4h_dealt(op->o[g0], v_blk, P4, A4, nb);
        }
    }
}

static inline uint32_t q4_fa_f16_sparse_push_block(
        dma_queue *                     dq,
        const q4_attn_fa_q8_split_ctx * st,
        uint64_t                        kh_base,
        uint64_t                        vh_base,
        __fp16 *                        k_dst,
        __fp16 *                        v_dst,
        uint8_t *                       valid_mask,
        uint32_t *                      pi_io,
        uint32_t                        p_end,
        uint32_t *                      n_dma_out) {
    uint32_t pi     = *pi_io;
    uint32_t nb     = 0u;
    uint32_t n_dmas = 0u;
    const uint32_t Tb = st->T_batch;

    while (pi < p_end && nb + Q4_IDX_KPOOL <= Q4_FA_Q8_CHUNK) {
        const uint32_t run_p0 = st->vtcm_sorted_pools[pi];
        uint32_t       run_np = 1u;
        while (pi + run_np < p_end &&
               nb + (run_np + 1u) * Q4_IDX_KPOOL <= Q4_FA_Q8_CHUNK &&
               st->vtcm_sorted_pools[pi + run_np] == run_p0 + run_np) {
            run_np++;
        }
        const uint32_t slot0 = run_p0 * Q4_IDX_KPOOL;
        const uint32_t n_sl  = (slot0 < st->kv_len) ? hex_smin(run_np * Q4_IDX_KPOOL, st->kv_len - slot0) : 0u;
        if (n_sl > 0u) {
            q4_fa_f16_push_chunk(dq,
                                 k_dst + (size_t) nb * Q4_ATTN_HEAD_DIM,
                                 v_dst + (size_t) nb * Q4_ATTN_HEAD_DIM,
                                 kh_base, vh_base, st->sl, slot0, n_sl);
            n_dmas += 2u;
            for (uint32_t j = 0u; j < n_sl; ++j) {
                const uint32_t p_off = j >> 2;
                const uint8_t  pm    = st->vtcm_sorted_masks[pi + p_off];
                const int32_t  kp    = st->vtcm_kv_pos[slot0 + j];
                uint8_t        vm    = 0u;
                if (kp >= 0) {
                    for (uint32_t t = 0u; t < Tb; ++t) {
                        if (((pm >> t) & 1u) != 0u && kp <= st->q_pos[t]) {
                            vm |= (uint8_t) (1u << t);
                        }
                    }
                }
                valid_mask[nb + j] = vm;
            }
            nb += n_sl;
        }
        pi += run_np;
    }
    *pi_io     = pi;
    *n_dma_out = n_dmas;
    return nb;
}

static inline void q4_attn_fa_f16_split_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        bool                 is_sparse) {
    (void) nth;
    const q4_attn_fa_q8_split_ctx * st = (const q4_attn_fa_q8_split_ctx *) data;
    dma_queue *                     dq = th->dma_q;

    const uint32_t h_kv = ith >> 2;
    const uint32_t sp   = ith & 3u;
    const uint32_t Tb   = st->T_batch;

    const size_t q_grp_b  = (size_t) Q4_ATTN_GQA_RATIO * Q4_ATTN_HEAD_DIM * sizeof(__fp16); // 4 KB
    const size_t q_str_b  = q_grp_b;
    const size_t q_hdr_b  = (size_t) Tb * q_str_b;
    const size_t kv_blk_b = (size_t) Q4_FA_Q8_CHUNK * Q4_ATTN_HEAD_DIM * sizeof(__fp16);    // 32 KB
    const size_t pp_blk_b = 2u * kv_blk_b;                                                  // 64 KB
    const size_t w_stride = q_hdr_b + 2u * pp_blk_b;

    uint8_t * base  = st->vtcm_work + (size_t) ith * w_stride;
    uint8_t * q_p   = base;
    __fp16 *  k_buf[2];
    __fp16 *  v_buf[2];
    for (uint32_t p = 0u; p < 2u; ++p) {
        uint8_t * pb = base + q_hdr_b + (size_t) p * pp_blk_b;
        k_buf[p]     = (__fp16 *) pb;
        v_buf[p]     = (__fp16 *) (pb + kv_blk_b);
    }

    float m_max[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO];
    float l_sum[Q4_FA_MAX_BATCH][Q4_ATTN_GQA_RATIO];

    for (uint32_t t = 0u; t < Tb; ++t) {
        const uint64_t q_off = ((uint64_t) (st->tok_base + t) * Q4_ATTN_Q_DIM
                              + (uint64_t) h_kv * Q4_ATTN_GQA_RATIO * Q4_ATTN_HEAD_DIM) * sizeof(__fp16);
        q4_fa_split_partial * op = st->vtcm_partials + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;
        HVX_Vector (*o_acc_t)[8] = (HVX_Vector (*)[8]) op->o;

        dma_sync_read(dq, q_p + (size_t) t * q_str_b, st->q_addr + q_off, q_grp_b);
        for (uint32_t g = 0u; g < Q4_ATTN_GQA_RATIO; ++g) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                o_acc_t[g][i] = Q6_V_vzero();
            }
            m_max[t][g] = -1e30f;
            l_sum[t][g] = 0.0f;
        }
    }

    const uint64_t kh_base = st->k_cache_base + (uint64_t) h_kv * st->sl->kv_head_bytes;
    const uint64_t vh_base = st->v_cache_base + (uint64_t) h_kv * st->sl->kv_head_bytes;
    uint8_t        valid_mask[128] __attribute__((aligned(128)));

    if (!is_sparse) {
        const uint32_t s_per = (st->kv_len + Q4_FA_SPLIT_K - 1u) / Q4_FA_SPLIT_K;
        const uint32_t s_beg = sp * s_per;
        const uint32_t s_end = hex_smin(s_beg + s_per, st->kv_len);

        if (s_beg < s_end) {
            const uint32_t nb0 = hex_smin(Q4_FA_Q8_CHUNK, s_end - s_beg);
            q4_fa_f16_push_chunk(dq, k_buf[0], v_buf[0], kh_base, vh_base, st->sl, s_beg, nb0);

            for (uint32_t s0 = s_beg; s0 < s_end; s0 += Q4_FA_Q8_CHUNK) {
                const uint32_t cur = ((s0 - s_beg) / Q4_FA_Q8_CHUNK) & 1u;
                const uint32_t nb  = hex_smin(Q4_FA_Q8_CHUNK, s_end - s0);
                dma_queue_pop(dq); dma_queue_pop(dq);

                const uint32_t nxt_s0 = s0 + Q4_FA_Q8_CHUNK;
                if (nxt_s0 < s_end) {
                    const uint32_t nxt = cur ^ 1u;
                    q4_fa_f16_push_chunk(dq, k_buf[nxt], v_buf[nxt], kh_base, vh_base,
                                         st->sl, nxt_s0, hex_smin(Q4_FA_Q8_CHUNK, s_end - nxt_s0));
                }

                for (uint32_t j = 0u; j < nb; ++j) {
                    const int32_t kp = st->vtcm_kv_pos[s0 + j];
                    uint8_t       vm = 0u;
                    if (kp >= 0) {
                        for (uint32_t t = 0u; t < Tb; ++t) {
                            if (kp <= st->q_pos[t]) {
                                vm |= (uint8_t) (1u << t);
                            }
                        }
                    }
                    valid_mask[j] = vm;
                }
                q4_fa_f16_gqa8_block_batch(k_buf[cur], v_buf[cur], valid_mask, nb, Tb, q_p, q_str_b,
                                           st->vtcm_partials, h_kv, sp, m_max, l_sum);
            }
        }
    } else {
        const uint32_t p_per = (st->n_sorted_pools + Q4_FA_SPLIT_K - 1u) / Q4_FA_SPLIT_K;
        const uint32_t p_beg = sp * p_per;
        const uint32_t p_end = hex_smin(p_beg + p_per, st->n_sorted_pools);

        uint8_t  vm_pp[2][128] __attribute__((aligned(128)));
        uint32_t pi      = p_beg;
        uint32_t nb_pp[2]   = { 0u, 0u };
        uint32_t ndma_pp[2] = { 0u, 0u };

        while (pi < p_end && nb_pp[0] == 0u) {
            nb_pp[0] = q4_fa_f16_sparse_push_block(dq, st, kh_base, vh_base, k_buf[0], v_buf[0],
                                                   vm_pp[0], &pi, p_end, &ndma_pp[0]);
        }

        uint32_t cur = 0u;
        while (nb_pp[cur] > 0u) {
            for (uint32_t d = 0u; d < ndma_pp[cur]; ++d) {
                dma_queue_pop(dq);
            }
            const uint32_t nxt = cur ^ 1u;
            nb_pp[nxt]   = 0u;
            ndma_pp[nxt] = 0u;
            while (pi < p_end && nb_pp[nxt] == 0u) {
                nb_pp[nxt] = q4_fa_f16_sparse_push_block(dq, st, kh_base, vh_base, k_buf[nxt], v_buf[nxt],
                                                         vm_pp[nxt], &pi, p_end, &ndma_pp[nxt]);
            }
            q4_fa_f16_gqa8_block_batch(k_buf[cur], v_buf[cur], vm_pp[cur], nb_pp[cur], Tb, q_p, q_str_b,
                                       st->vtcm_partials, h_kv, sp, m_max, l_sum);
            cur = nxt;
        }

        if (sp == Q4_FA_SPLIT_K - 1u) {
            const uint32_t tail_len  = st->kv_len & 3u;
            const uint32_t tail_base = st->kv_len & ~3u;
            if (tail_len > 0u) {
                q4_fa_f16_push_chunk(dq, k_buf[0], v_buf[0], kh_base, vh_base, st->sl, tail_base, tail_len);
                dma_queue_flush(dq);
                for (uint32_t j = 0u; j < tail_len; ++j) {
                    const int32_t kp = st->vtcm_kv_pos[tail_base + j];
                    uint8_t       vm = 0u;
                    if (kp >= 0) {
                        for (uint32_t t = 0u; t < Tb; ++t) {
                            if (kp <= st->q_pos[t]) {
                                vm |= (uint8_t) (1u << t);
                            }
                        }
                    }
                    valid_mask[j] = vm;
                }
                q4_fa_f16_gqa8_block_batch(k_buf[0], v_buf[0], valid_mask, tail_len, Tb, q_p, q_str_b,
                                           st->vtcm_partials, h_kv, sp, m_max, l_sum);
            }
        }
    }

    for (uint32_t t = 0u; t < Tb; ++t) {
        q4_fa_split_partial * op = st->vtcm_partials + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K + sp;
        q4_fa_undeal_o_8h(&op->o[0][0]);
        hvx_vec_store_u(op->m, Q4_ATTN_GQA_RATIO * sizeof(float), hvx_vmemu(m_max[t]));
        hvx_vec_store_u(op->l, Q4_ATTN_GQA_RATIO * sizeof(float), hvx_vmemu(l_sum[t]));
    }
}

static void q4_attn_fa_f16_dense_split_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_fa_f16_split_worker_impl(th, nth, ith, data, false);
}

static void q4_attn_fa_f16_sparse_split_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q4_attn_fa_f16_split_worker_impl(th, nth, ith, data, true);
}

// 8 workers merge 4 splits for 16 Q-heads across T_batch <= 4 tokens, apply sigmoid gate, write FP16 output
static void q4_attn_fa_q8_merge_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_attn_fa_q8_split_ctx * st = (const q4_attn_fa_q8_split_ctx *) data;
    dma_queue *                     dq = th->dma_q;

    const size_t     head_f16_b = Q4_ATTN_HEAD_DIM * sizeof(__fp16);
    __fp16 *         g_buf      = (__fp16 *) (st->vtcm_work + (size_t) ith * head_f16_b);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_min_exp  = hvx_vec_splat_f32(-40.0f);

    float ml_l1_buf[Q4_FA_SPLIT_K][32] __attribute__((aligned(128)));
    float (*ml_l1)[32] = ml_l1_buf;
    asm("" : "+r"(ml_l1));

    for (uint32_t t = 0u; t < st->T_batch; ++t) {
        for (uint32_t h_q = ith; h_q < Q4_ATTN_N_HEAD; h_q += nth) {
            const uint32_t h_kv = h_q / Q4_ATTN_GQA_RATIO;
            const uint32_t g    = h_q % Q4_ATTN_GQA_RATIO;
            const q4_fa_split_partial * p_base = st->vtcm_partials + ((size_t) t * Q4_ATTN_N_HEAD_KV + h_kv) * Q4_FA_SPLIT_K;

            for (uint32_t s = 0u; s < Q4_FA_SPLIT_K; ++s) {
                hvx_vmem(ml_l1[s]) = hvx_vmemu(p_base[s].m);
            }

            float m_all = -1e30f;
            for (uint32_t s = 0u; s < Q4_FA_SPLIT_K; ++s) {
                const float ms = ml_l1[s][g];
                const float ls = ml_l1[s][Q4_ATTN_GQA_RATIO + g];
                if (ls > 0.0f && ms > m_all) {
                    m_all = ms;
                }
            }

            float m_diff[32] __attribute__((aligned(128)));
            for (uint32_t s = 0u; s < 32u; ++s) {
                m_diff[s] = (s < Q4_FA_SPLIT_K && ml_l1[s][Q4_ATTN_GQA_RATIO + g] > 0.0f) ? (ml_l1[s][g] - m_all) : -80.0f;
            }
            const HVX_Vector     v_md = *(const HVX_Vector *) m_diff;
            const HVX_VectorPred p_ok = Q6_Q_vcmp_gt_VsfVsf(v_md, v_min_exp);
            float w_sp[32] __attribute__((aligned(128)));
            *(HVX_Vector *) w_sp = Q6_V_vmux_QVV(p_ok, hvx_vec_exp_f32(Q6_Vsf_vmax_VsfVsf(v_md, v_min_exp)), v_zero);

            float l_all = 0.0f;
            for (uint32_t s = 0u; s < Q4_FA_SPLIT_K; ++s) {
                l_all += ml_l1[s][Q4_ATTN_GQA_RATIO + g] * w_sp[s];
            }
            const HVX_Vector v_inv = (l_all > 0.0f) ? hvx_vec_inverse_f32(hvx_vec_splat_f32(l_all)) : v_zero;

            HVX_Vector o_fin[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                o_fin[i] = v_zero;
            }
            for (uint32_t s = 0u; s < Q4_FA_SPLIT_K; ++s) {
                if (w_sp[s] == 0.0f) {
                    continue;
                }
                const HVX_Vector   v_ws = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(w_sp[s]), v_inv);
                const HVX_Vector * vo   = (const HVX_Vector *) p_base[s].o[g];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    o_fin[i] = hvx_vec_add_f32_f32(o_fin[i], hvx_vec_mul_f32_f32(vo[i], v_ws));
                }
            }

            const uint64_t q_off = ((uint64_t) (st->tok_base + t) * Q4_ATTN_Q_DIM + (uint64_t) h_q * Q4_ATTN_HEAD_DIM) * sizeof(__fp16);
            dma_sync_read(dq, g_buf, st->gate_addr + q_off, head_f16_b);
            HVX_Vector *     vg        = (HVX_Vector *) g_buf;
            const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
            const HVX_Vector v_max_sig = hvx_vec_splat_f32(87.0f);
            const HVX_Vector v_min_sig = hvx_vec_splat_f32(-87.0f);
            #pragma clang loop unroll(disable)
            for (uint32_t v = 0u; v < 4u; ++v) {
                const HVX_VectorPair gp    = hvx_vec_f16_to_f32(vg[v]);
                const HVX_VectorPair sig01 = hvx_vec_fast_sigmoid_f32_guard_pair(Q6_V_lo_W(gp), Q6_V_hi_W(gp), v_one, v_max_sig, v_min_sig);
                const HVX_Vector     y0    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(o_fin[2u * v + 0u], Q6_V_lo_W(sig01)));
                const HVX_Vector     y1    = q4_clamp_f16_vec(hvx_vec_mul_f32_f32(o_fin[2u * v + 1u], Q6_V_hi_W(sig01)));
                vg[v]                      = hvx_vec_f32_to_f16(y0, y1);
            }
            dma_sync_write(dq, st->dst_addr + q_off, g_buf, head_f16_b);
        }
    }
}

// Sort and union selected pool indices across T_batch <= 4 tokens with per-pool token bitmask
static uint32_t q4_sort_dedup_pools_batch(
        const uint32_t * raw_pools,
        uint32_t         T_batch,
        uint32_t         n_pools_avail,
        const int32_t *  q_pos_arr,
        uint8_t *        mask_vtcm,
        uint32_t *       out_sorted,
        uint8_t *        out_masks) {
    memset(mask_vtcm, 0, n_pools_avail);
    for (uint32_t t = 0u; t < T_batch; ++t) {
        const uint8_t    bit   = (uint8_t) (1u << t);
        const uint32_t * rp    = raw_pools + (size_t) t * Q4_IDX_TOP_POOLS;
        for (uint32_t i = 0u; i < Q4_IDX_TOP_POOLS; ++i) {
            const uint32_t p = rp[i];
            if (p < n_pools_avail) {
                mask_vtcm[p] |= bit;
            }
        }
        if (q_pos_arr[t] >= 0) {
            const uint32_t self_p = ((uint32_t) q_pos_arr[t]) >> 2;
            if (self_p < n_pools_avail) {
                mask_vtcm[self_p] |= bit;
            }
        }
    }
    uint32_t n_out = 0u;
    for (uint32_t p = 0u; p < n_pools_avail; ++p) {
        const uint8_t m = mask_vtcm[p];
        if (m != 0u) {
            out_sorted[n_out] = p;
            out_masks[n_out]  = m;
            ++n_out;
        }
    }
    return n_out;
}

// ---------------------------------------------------------------------------
// Sparse Indexer (QSA): K cache update + 4-pool build + top-512 pool selection
// ---------------------------------------------------------------------------

typedef struct {
    const float * vtcm_k_norm;
    uint8_t *     vtcm_work;
    uint64_t      idx_raw_base;
    uint64_t      idx_pool_base;
    uint32_t      pool_start;
    uint32_t      n_pools;
} q4_idx_pool_ctx;

static void q4_idx_pool_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_idx_pool_ctx * st = (const q4_idx_pool_ctx *) data;
    dma_queue *             dq = th->dma_q;

    const size_t       k_row_b  = Q4_IDX_HEAD_DIM * sizeof(__fp16);
    const size_t       raw4_b   = Q4_IDX_KPOOL * k_row_b;
    __fp16 *           raw4     = (__fp16 *) (st->vtcm_work + (size_t) ith * raw4_b);
    const HVX_Vector * vw       = (const HVX_Vector *) st->vtcm_k_norm;
    const HVX_Vector   v_qtr    = hvx_vec_splat_f32(0.25f);
    const HVX_Vector   v_inv_id = hvx_vec_splat_f32(1.0f / (float) Q4_IDX_HEAD_DIM);
    const HVX_Vector   v_eps    = hvx_vec_splat_f32(Q4_RMS_EPS);

    for (uint32_t idx = ith; idx < st->n_pools; idx += nth) {
        const uint32_t b  = st->pool_start + idx;
        const uint32_t p0 = b * Q4_IDX_KPOOL;

        dma_queue_push(dq, dma_make_data(raw4, st->idx_raw_base + (uint64_t) p0 * k_row_b), raw4_b, raw4_b, raw4_b, 1u);
        HVX_Vector v_cos, v_sin;
        q4_rope_compute_cs_hvx((int32_t) p0, &v_cos, &v_sin);
        dma_queue_pop(dq);

        const HVX_Vector * vr = (const HVX_Vector *) raw4;
        HVX_Vector         kf[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            kf[i] = Q6_V_vzero();
        }
        for (uint32_t r = 0u; r < Q4_IDX_KPOOL; ++r) {
            const HVX_VectorPair p01 = hvx_vec_f16_to_f32(vr[r * 2u + 0u]);
            const HVX_VectorPair p23 = hvx_vec_f16_to_f32(vr[r * 2u + 1u]);
            kf[0] = hvx_vec_add_f32_f32(kf[0], Q6_V_lo_W(p01));
            kf[1] = hvx_vec_add_f32_f32(kf[1], Q6_V_hi_W(p01));
            kf[2] = hvx_vec_add_f32_f32(kf[2], Q6_V_lo_W(p23));
            kf[3] = hvx_vec_add_f32_f32(kf[3], Q6_V_hi_W(p23));
        }

        HVX_Vector v_sum2 = Q6_V_vzero();
        for (uint32_t i = 0u; i < 4u; ++i) {
            kf[i]  = hvx_vec_mul_f32_f32(kf[i], v_qtr);
            v_sum2 = hvx_vec_add_f32_f32(v_sum2, hvx_vec_mul_f32_f32(kf[i], kf[i]));
        }
        const HVX_Vector v_inv = hvx_vec_rsqrt_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(v_sum2), v_inv_id), v_eps));

        for (uint32_t i = 0u; i < 4u; ++i) {
            kf[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(kf[i], v_inv), vw[i]);
        }

        // Partial NeoX RoPE on dims 0..63 (kf[0]=0..31, kf[1]=32..63)
        const HVX_Vector rx0 = kf[0];
        const HVX_Vector rx1 = kf[1];
        kf[0] = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(rx0, v_cos), hvx_vec_mul_f32_f32(rx1, v_sin));
        kf[1] = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(rx0, v_sin), hvx_vec_mul_f32_f32(rx1, v_cos));

        HVX_Vector * vdst = (HVX_Vector *) raw4;
        vdst[0] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(kf[0]), q4_clamp_f16_vec(kf[1]));
        vdst[1] = hvx_vec_f32_to_f16(q4_clamp_f16_vec(kf[2]), q4_clamp_f16_vec(kf[3]));

        dma_sync_write(dq, st->idx_pool_base + (uint64_t) b * k_row_b, raw4, k_row_b);
    }
}

static int q4_idx_update_k_cache(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout *  sl,
        uint64_t                 state_addr,
        uint64_t                 x_in_addr,
        uint64_t                 scratch_k_addr,
        uint32_t                 attn_idx,
        uint32_t                 T,
        uint32_t                 seq_id,
        uint32_t                 kv_slot_base,
        bool                     use_fp16_hmx) {
    if (lw->idx_k_proj.size == 0u || sl->idx_raw_seq_bytes == 0u) {
        return HTP_STATUS_OK;
    }

    // Project idx_k: [T, 2048] -> [T, 128] FP16
    const int rc = q4_linear_desc(ctx, weights_addrs, &lw->idx_k_proj, x_in_addr, scratch_k_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    const uint64_t idx_raw_base  = state_addr + sl->idx_raw_base_off
                                 + ((uint64_t) attn_idx * sl->n_seq_max + seq_id) * sl->idx_raw_seq_bytes;
    const uint64_t idx_pool_base = state_addr + sl->idx_pool_base_off
                                 + ((uint64_t) attn_idx * sl->n_seq_max + seq_id) * sl->idx_pool_seq_bytes;

    dma_queue *  dq      = ctx->dma[0];
    const size_t k_row_b = Q4_IDX_HEAD_DIM * sizeof(__fp16);
    __fp16 *     tmp_k   = (__fp16 *) ctx->vtcm_base;

    // Copy newly projected raw K into idx_raw cache in chunks of up to 256 tokens
    const uint32_t copy_chunk = 256u;
    for (uint32_t t0 = 0u; t0 < T; t0 += copy_chunk) {
        const uint32_t nt = hex_smin(copy_chunk, T - t0);
        const size_t   nb = (size_t) nt * k_row_b;
        dma_sync_read(dq,  tmp_k, scratch_k_addr + (uint64_t) t0 * k_row_b, nb);
        dma_sync_write(dq, idx_raw_base + (uint64_t) (kv_slot_base + t0) * k_row_b, tmp_k, nb);
    }

    // Build newly completed 4-token pooled K blocks across 8 workers
    const uint32_t kv_len     = kv_slot_base + T;
    const uint32_t pool_start = kv_slot_base / Q4_IDX_KPOOL;
    const uint32_t pool_end   = kv_len / Q4_IDX_KPOOL;
    if (pool_end <= pool_start) {
        return HTP_STATUS_OK;
    }

    float * k_norm_w = (float *) ctx->vtcm_base;
    dma_sync_read(dq, k_norm_w, weights_addrs[lw->idx_k_norm.slab_idx] + lw->idx_k_norm.off, Q4_IDX_HEAD_DIM * sizeof(float));

    const uint32_t  n_pools = pool_end - pool_start;
    q4_idx_pool_ctx pst = {
        .vtcm_k_norm   = k_norm_w,
        .vtcm_work     = ctx->vtcm_base + hex_align_up(Q4_IDX_HEAD_DIM * sizeof(float), 128u),
        .idx_raw_base  = idx_raw_base,
        .idx_pool_base = idx_pool_base,
        .pool_start    = pool_start,
        .n_pools       = n_pools,
    };
    q4_spmd_dispatch(ctx->spmd, q4_idx_pool_worker, &pst, hex_smin(Q4_N_WORKERS, n_pools));
    return HTP_STATUS_OK;
}

typedef struct {
    const int32_t *  vtcm_pos;
    const int32_t *  vtcm_kv_pos;
    const uint32_t * top_pools_ddr;
    uint8_t *        vtcm_work;
    uint8_t *        ddr_row_work;
    uint64_t         kq_mask_addr;
    uint32_t         T;
    uint32_t         n_q_padded;
    uint32_t         kv_len;
    uint32_t         n_kv_padded;
    uint32_t         rows_per_chunk;
    size_t           w_stride;
    size_t           row_stride;
} q4_sparse_kq_mask_ctx;

static void q4_build_sparse_kq_mask_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_sparse_kq_mask_ctx * st = (const q4_sparse_kq_mask_ctx *) data;
    dma_queue *                   dq = th->dma_q;

    const uint32_t n_q    = st->n_q_padded;
    const uint32_t n_kv   = st->n_kv_padded;
    const uint32_t r_per  = (n_q + nth - 1u) / nth;
    const uint32_t r0_all = ith * r_per;
    const uint32_t r1_all = hex_smin(r0_all + r_per, n_q);
    if (r0_all >= r1_all) {
        return;
    }

    const size_t     row_b     = (size_t) n_kv * sizeof(__fp16);
    const uint32_t   n_vecs    = n_kv / 64u;
    const uint32_t   c_tail    = n_vecs * 64u;
    const HVX_Vector v_ninf    = Q6_Vh_vsplat_R(0xFC00); // (__fp16) -inf
    const __fp16     neg_inf   = (__fp16) -INFINITY;
    const __fp16     zero_h    = (__fp16) 0.0f;
    const uint32_t   tail_base = st->kv_len & ~3u;
    const uint32_t   tail_len  = st->kv_len & 3u;

    uint8_t * const w_buf   = st->vtcm_work + (size_t) ith * st->w_stride;
    __fp16 * const  row_ddr = (__fp16 *) (st->ddr_row_work + (size_t) ith * st->row_stride);

    for (uint32_t r_start = r0_all; r_start < r1_all; r_start += st->rows_per_chunk) {
        const uint32_t nr = hex_smin(st->rows_per_chunk, r1_all - r_start);
        for (uint32_t j = 0u; j < nr; ++j) {
            const uint32_t r   = r_start + j;
            __fp16 *       row = row_ddr;
            HVX_UVector *  dv  = (HVX_UVector *) row;
            for (uint32_t b = 0u; b < n_vecs; ++b) {
                dv[b] = v_ninf;
            }
            for (uint32_t c = c_tail; c < n_kv; ++c) {
                row[c] = neg_inf;
            }

            if (r < st->T) {
                const int32_t    q_pos = st->vtcm_pos[r];
                const uint32_t * top_p = st->top_pools_ddr + (size_t) r * Q4_IDX_TOP_POOLS;
                for (uint32_t pi = 0u; pi < Q4_IDX_TOP_POOLS; ++pi) {
                    const uint32_t p0 = top_p[pi] * Q4_IDX_KPOOL;
                    const uint32_t nb = (p0 < st->kv_len) ? hex_smin(Q4_IDX_KPOOL, st->kv_len - p0) : 0u;
                    for (uint32_t k = 0u; k < nb; ++k) {
                        const uint32_t slot = p0 + k;
                        const int32_t  kp   = st->vtcm_kv_pos[slot];
                        if (kp >= 0 && kp <= q_pos) {
                            row[slot] = zero_h;
                        }
                    }
                }
                // Always unmask current token's own partial pool and KV tail
                if (q_pos >= 0) {
                    const uint32_t self_p0 = ((uint32_t) q_pos) & ~3u;
                    const uint32_t self_nb = (self_p0 < st->kv_len) ? hex_smin(Q4_IDX_KPOOL, st->kv_len - self_p0) : 0u;
                    for (uint32_t k = 0u; k < self_nb; ++k) {
                        const uint32_t slot = self_p0 + k;
                        const int32_t  kp   = st->vtcm_kv_pos[slot];
                        if (kp >= 0 && kp <= q_pos) {
                            row[slot] = zero_h;
                        }
                    }
                }
                for (uint32_t k = 0u; k < tail_len; ++k) {
                    const uint32_t slot = tail_base + k;
                    const int32_t  kp   = st->vtcm_kv_pos[slot];
                    if (kp >= 0 && kp <= q_pos) {
                        row[slot] = zero_h;
                    }
                }
            }
            // Copy cached DDR row into VTCM staging buffer via HVX vectors
            __fp16 *      dst_row = (__fp16 *) (w_buf + (size_t) j * row_b);
            HVX_UVector * dst_v   = (HVX_UVector *) dst_row;
            for (uint32_t b = 0u; b < n_vecs; ++b) {
                dst_v[b] = dv[b];
            }
            if (c_tail < n_kv) {
                hvx_vec_store_u(dst_row + c_tail, (size_t) (n_kv - c_tail) * sizeof(__fp16), hvx_vmemu(row + c_tail));
            }
        }
        dma_sync_write(dq, st->kq_mask_addr + (uint64_t) r_start * row_b, w_buf, (size_t) nr * row_b);
    }
}

static int q4_build_sparse_kq_mask(
        struct htp_context * ctx,
        const int32_t *      pos_host,
        const int32_t *      kv_pos_host,
        const uint32_t *     top_pools_ddr,
        uint64_t             kq_mask_addr,
        uint32_t             T,
        uint32_t             n_q_padded,
        uint32_t             kv_len,
        uint32_t             n_kv_padded) {
    if (T == 0u || n_kv_padded == 0u) {
        return HTP_STATUS_OK;
    }

    size_t       ddr_off   = hex_align_up((size_t) T * Q4_IDX_TOP_POOLS * sizeof(uint32_t), 128u);
    const size_t kvp_bytes = hex_align_up((size_t) n_kv_padded * sizeof(int32_t), 128u);
    if (!ctx->ddr_spad_base || ddr_off > ctx->ddr_spad_size || kvp_bytes > ctx->ddr_spad_size - ddr_off) {
        FARF(ERROR, "qwen4-hexagon: sparse kq_mask ddr_spad too small (need %zu + %zu, have %zu)",
             ddr_off, kvp_bytes, ctx->ddr_spad_size);
        return HTP_STATUS_INTERNAL_ERR;
    }

    const size_t row_b      = (size_t) n_kv_padded * sizeof(__fp16);
    const size_t row_stride = hex_align_up(row_b, 128u);
    const size_t avail_ddr  = ctx->ddr_spad_size - (ddr_off + kvp_bytes);
    if (row_stride > avail_ddr || row_stride > ctx->vtcm_size) {
        FARF(ERROR, "qwen4-hexagon: sparse kq_mask row (%zu B) exceeds ddr_spad (%zu B) or vtcm (%zu B)",
             row_stride, avail_ddr, ctx->vtcm_size);
        return (row_stride > ctx->vtcm_size) ? HTP_STATUS_VTCM_TOO_SMALL : HTP_STATUS_INTERNAL_ERR;
    }

    const uint32_t max_nth_ddr  = (uint32_t) (avail_ddr / row_stride);
    const uint32_t max_nth_vtcm = (uint32_t) (ctx->vtcm_size / row_stride);
    const uint32_t nth          = hex_smin(hex_smin(Q4_N_WORKERS, n_q_padded), hex_smin(max_nth_ddr, max_nth_vtcm));
    if (nth == 0u) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const size_t avail_per_w = ctx->vtcm_size / nth;
    uint32_t     rows_chunk  = (uint32_t) (avail_per_w / row_b);
    if (rows_chunk > 16u) {
        rows_chunk = 16u;
    }
    while (rows_chunk > 1u && hex_align_up((size_t) rows_chunk * row_b, 128u) > avail_per_w) {
        --rows_chunk;
    }
    if (rows_chunk == 0u) {
        rows_chunk = 1u;
    }
    const size_t w_stride = hex_align_up((size_t) rows_chunk * row_b, 128u);
    if ((size_t) nth * w_stride > ctx->vtcm_size || (size_t) nth * row_stride > avail_ddr) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    int32_t * ddr_kvp = (int32_t *) (ctx->ddr_spad_base + ddr_off);
    for (uint32_t c = 0u; c < n_kv_padded; ++c) {
        ddr_kvp[c] = (c < kv_len && kv_pos_host != NULL) ? kv_pos_host[c] : -1;
    }
    ddr_off += kvp_bytes;
    uint8_t * ddr_row_w = ctx->ddr_spad_base + ddr_off;

    q4_sparse_kq_mask_ctx st = {
        .vtcm_pos       = pos_host,
        .vtcm_kv_pos    = ddr_kvp,
        .top_pools_ddr  = top_pools_ddr,
        .vtcm_work      = ctx->vtcm_base,
        .ddr_row_work   = ddr_row_w,
        .kq_mask_addr   = kq_mask_addr,
        .T              = T,
        .n_q_padded     = n_q_padded,
        .kv_len         = kv_len,
        .n_kv_padded    = n_kv_padded,
        .rows_per_chunk = rows_chunk,
        .w_stride       = w_stride,
        .row_stride     = row_stride,
    };
    q4_spmd_dispatch(ctx->spmd, q4_build_sparse_kq_mask_worker, &st, nth);
    return HTP_STATUS_OK;
}

static inline void q4_idx_heap_push(float * hv, uint32_t * hi, uint32_t * n_kept, float sc, uint32_t idx) {
    uint32_t n = *n_kept;
    if (n < Q4_IDX_TOP_POOLS) {
        uint32_t i = n++;
        while (i > 0u) {
            const uint32_t p = (i - 1u) >> 1;
            if (hv[p] <= sc) {
                break;
            }
            hv[i] = hv[p];
            hi[i] = hi[p];
            i     = p;
        }
        hv[i]   = sc;
        hi[i]   = idx;
        *n_kept = n;
    } else if (sc > hv[0]) {
        uint32_t i = 0u;
        for (;;) {
            const uint32_t l = (i << 1) + 1u;
            if (l >= Q4_IDX_TOP_POOLS) {
                break;
            }
            const uint32_t r = l + 1u;
            const uint32_t c = (r < Q4_IDX_TOP_POOLS && hv[r] < hv[l]) ? r : l;
            if (sc <= hv[c]) {
                break;
            }
            hv[i] = hv[c];
            hi[i] = hi[c];
            i     = c;
        }
        hv[i] = sc;
        hi[i] = idx;
    }
}

static __attribute__((noinline)) void q4_idx_prep_q_hvx(
        const __fp16 *     iq_raw,
        const HVX_Vector * v_qnorm,
        int32_t            pos,
        float *            sq_out) {
    HVX_Vector v_cos, v_sin;
    q4_rope_compute_cs_hvx(pos, &v_cos, &v_sin);
    const HVX_Vector v_inv_id = hvx_vec_splat_f32(1.0f / (float) Q4_IDX_HEAD_DIM);
    const HVX_Vector v_eps    = hvx_vec_splat_f32(Q4_RMS_EPS);

    #pragma clang loop unroll(disable)
    for (uint32_t h = 0u; h < Q4_IDX_N_HEAD; ++h) {
        const HVX_Vector * vq = (const HVX_Vector *) (iq_raw + (size_t) h * Q4_IDX_HEAD_DIM);
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vq[0]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(vq[1]);
        const HVX_Vector x0 = Q6_V_lo_W(p0), x1 = Q6_V_hi_W(p0);
        const HVX_Vector x2 = Q6_V_lo_W(p1), x3 = Q6_V_hi_W(p1);

        const HVX_Vector vs2 = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x0, x0), hvx_vec_mul_f32_f32(x1, x1)),
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x2, x2), hvx_vec_mul_f32_f32(x3, x3)));
        const HVX_Vector v_inv = hvx_vec_rsqrt_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32(vs2), v_inv_id), v_eps));

        const HVX_Vector r0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x0, v_inv), v_qnorm[0]);
        const HVX_Vector r1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x1, v_inv), v_qnorm[1]);
        HVX_Vector * vd     = (HVX_Vector *) (sq_out + (size_t) h * Q4_IDX_HEAD_DIM);
        vd[0] = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(r0, v_cos), hvx_vec_mul_f32_f32(r1, v_sin));
        vd[1] = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r0, v_sin), hvx_vec_mul_f32_f32(r1, v_cos));
        vd[2] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x2, v_inv), v_qnorm[2]);
        vd[3] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(x3, v_inv), v_qnorm[3]);
    }
}

static __attribute__((noinline)) float q4_idx_score_pool_hvx(const HVX_Vector * vsq, HVX_Vector kv0, HVX_Vector kv1, HVX_Vector kv2, HVX_Vector kv3) {
    HVX_Vector_x4 acc4;
    #pragma unroll
    for (uint32_t h = 0u; h < Q4_IDX_N_HEAD; ++h) {
        const HVX_Vector * qh = vsq + h * 4u;
        acc4.v[h] = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(qh[0], kv0), hvx_vec_mul_f32_f32(qh[1], kv1)),
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(qh[2], kv2), hvx_vec_mul_f32_f32(qh[3], kv3)));
    }
    HVX_Vector d4 = Q6_Vsf_vmax_VsfVsf(hvx_vec_reduce_sum_f32x4(acc4), Q6_V_vzero());
    d4 = hvx_vec_add_f32_f32(d4, Q6_V_vror_VR(d4, 8));
    d4 = hvx_vec_add_f32_f32(d4, Q6_V_vror_VR(d4, 4));
    return hvx_vec_get_f32(d4) * Q4_IDX_SCALE;
}

#define Q4_IDX_TOK_BLK   8u
#define Q4_IDX_POOL_BLK  128u

typedef struct {
    const float *   vtcm_q_norm;
    const int32_t * vtcm_pos;
    uint8_t *       vtcm_work;
    uint8_t *       ddr_heap_work;
    uint64_t        scratch_q_addr;
    uint64_t        idx_pool_base;
    uint32_t *      out_top_pools;
    uint32_t        T;
    uint32_t        n_pools_avail;
} q4_idx_select_ctx;

// Prefill worker (T >= 8): each worker handles a slice of tokens in blocks of 8 to amortize idx_pool DMA
static void q4_idx_select_tok_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_idx_select_ctx * st = (const q4_idx_select_ctx *) data;
    dma_queue *               dq = th->dma_q;

    const uint32_t t_per_w = (st->T + nth - 1u) / nth;
    const uint32_t t_start = ith * t_per_w;
    const uint32_t t_end   = hex_smin(t_start + t_per_w, st->T);
    if (t_start >= t_end) {
        return;
    }

    // Per-worker VTCM (88 KB -> 8 * 88 KB = 704 KB, fits 4 MB v81):
    //   iq_raw (8 KB) + sq (16 KB) + kp_buf (32 KB) + heap_v (16 KB) + heap_i (16 KB)
    const size_t iq_b     = (size_t) Q4_IDX_TOK_BLK * Q4_IDX_Q_DIM * sizeof(__fp16);
    const size_t sq_b     = (size_t) Q4_IDX_TOK_BLK * Q4_IDX_Q_DIM * sizeof(float);
    const size_t kp_b     = (size_t) Q4_IDX_POOL_BLK * Q4_IDX_HEAD_DIM * sizeof(__fp16);
    const size_t hv_b     = (size_t) Q4_IDX_TOK_BLK * Q4_IDX_TOP_POOLS * sizeof(float);
    const size_t hi_b     = (size_t) Q4_IDX_TOK_BLK * Q4_IDX_TOP_POOLS * sizeof(uint32_t);
    const size_t w_stride = iq_b + sq_b + kp_b;

    uint8_t *  base      = st->vtcm_work + (size_t) ith * w_stride;
    __fp16 *   iq_raw    = (__fp16 *) base;
    float *    sq_blk    = (float *) (base + iq_b);
    __fp16 *   kp_buf    = (__fp16 *) (base + iq_b + sq_b);
    uint8_t *  heap_base = st->ddr_heap_work + (size_t) ith * (hv_b + hi_b);
    float *    hv_blk    = (float *) heap_base;
    uint32_t * hi_blk    = (uint32_t *) (heap_base + hv_b);

    const HVX_Vector * v_qnorm = (const HVX_Vector *) st->vtcm_q_norm;

    for (uint32_t t0 = t_start; t0 < t_end; t0 += Q4_IDX_TOK_BLK) {
        const uint32_t nt = hex_smin(Q4_IDX_TOK_BLK, t_end - t0);

        uint32_t n_vis[Q4_IDX_TOK_BLK];
        uint32_t n_kept[Q4_IDX_TOK_BLK];
        uint32_t max_vis    = 0u;
        bool     any_sparse = false;

        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t t = t0 + i;
            n_vis[i]  = (st->vtcm_pos[t] >= 0)
                ? hex_smin(st->n_pools_avail, ((uint32_t) st->vtcm_pos[t] + 1u) / Q4_IDX_KPOOL)
                : 0u;
            n_kept[i] = 0u;
            if (n_vis[i] <= Q4_IDX_TOP_POOLS) {
                uint32_t * dst_p = st->out_top_pools + (size_t) t * Q4_IDX_TOP_POOLS;
                for (uint32_t k = 0u; k < Q4_IDX_TOP_POOLS; ++k) {
                    dst_p[k] = (k < n_vis[i]) ? k : 0u;
                }
            } else {
                any_sparse = true;
                if (n_vis[i] > max_vis) {
                    max_vis = n_vis[i];
                }
            }
        }
        if (!any_sparse) {
            continue;
        }

        dma_sync_read(dq, iq_raw, st->scratch_q_addr + (uint64_t) t0 * Q4_IDX_Q_DIM * sizeof(__fp16),
                      (size_t) nt * Q4_IDX_Q_DIM * sizeof(__fp16));
        for (uint32_t i = 0u; i < nt; ++i) {
            if (n_vis[i] > Q4_IDX_TOP_POOLS) {
                q4_idx_prep_q_hvx(iq_raw + (size_t) i * Q4_IDX_Q_DIM, v_qnorm,
                                  st->vtcm_pos[t0 + i], sq_blk + (size_t) i * Q4_IDX_Q_DIM);
            }
        }

        for (uint32_t b0 = 0u; b0 < max_vis; b0 += Q4_IDX_POOL_BLK) {
            const uint32_t nb = hex_smin(Q4_IDX_POOL_BLK, max_vis - b0);
            dma_sync_read(dq, kp_buf, st->idx_pool_base + (uint64_t) b0 * Q4_IDX_HEAD_DIM * sizeof(__fp16),
                          (size_t) nb * Q4_IDX_HEAD_DIM * sizeof(__fp16));

            for (uint32_t j = 0u; j < nb; ++j) {
                const uint32_t     b   = b0 + j;
                const HVX_Vector * vkp = (const HVX_Vector *) (kp_buf + (size_t) j * Q4_IDX_HEAD_DIM);
                const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vkp[0]);
                const HVX_VectorPair p1 = hvx_vec_f16_to_f32(vkp[1]);
                const HVX_Vector kv0 = Q6_V_lo_W(p0), kv1 = Q6_V_hi_W(p0);
                const HVX_Vector kv2 = Q6_V_lo_W(p1), kv3 = Q6_V_hi_W(p1);

                for (uint32_t i = 0u; i < nt; ++i) {
                    if (n_vis[i] <= Q4_IDX_TOP_POOLS || b >= n_vis[i]) {
                        continue;
                    }
                    const float sc = q4_idx_score_pool_hvx(
                        (const HVX_Vector *) (sq_blk + (size_t) i * Q4_IDX_Q_DIM), kv0, kv1, kv2, kv3);
                    q4_idx_heap_push(hv_blk + (size_t) i * Q4_IDX_TOP_POOLS,
                                     hi_blk + (size_t) i * Q4_IDX_TOP_POOLS,
                                     &n_kept[i], sc, b);
                }
            }
        }

        for (uint32_t i = 0u; i < nt; ++i) {
            if (n_vis[i] > Q4_IDX_TOP_POOLS) {
                memcpy(st->out_top_pools + (size_t) (t0 + i) * Q4_IDX_TOP_POOLS,
                       hi_blk + (size_t) i * Q4_IDX_TOP_POOLS,
                       Q4_IDX_TOP_POOLS * sizeof(uint32_t));
            }
        }
    }
}

typedef struct {
    const float * vtcm_sq;
    float *       vtcm_scores;
    uint8_t *     vtcm_work;
    uint64_t      idx_pool_base;
    uint32_t      n_vis;
} q4_idx_score_pools_ctx;

#if __HVX_ARCH__ >= 79
static __attribute__((noinline)) float q4_idx_score_pool_f16_hvx(const HVX_Vector * vsq_f16, HVX_Vector k0, HVX_Vector k1) {
    HVX_Vector_x4 acc4;
    #pragma unroll
    for (uint32_t h = 0u; h < Q4_IDX_N_HEAD; ++h) {
        HVX_VectorPair wp = Q6_Wsf_vmpy_VhfVhf(vsq_f16[2u * h + 0u], k0);
        wp                = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vsq_f16[2u * h + 1u], k1);
        acc4.v[h]         = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wp), Q6_V_hi_W(wp));
    }
    HVX_Vector d4 = Q6_Vsf_vmax_VsfVsf(hvx_vec_reduce_sum_f32x4(acc4), Q6_V_vzero());
    d4 = hvx_vec_add_f32_f32(d4, Q6_V_vror_VR(d4, 8));
    d4 = hvx_vec_add_f32_f32(d4, Q6_V_vror_VR(d4, 4));
    return hvx_vec_get_f32(d4) * Q4_IDX_SCALE;
}
#endif

// Decode worker (T < 8): split visible pools across all 8 HVX workers
static void q4_idx_score_pools_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_idx_score_pools_ctx * st = (const q4_idx_score_pools_ctx *) data;
    dma_queue *                    dq = th->dma_q;

    const uint32_t p_per_w = (st->n_vis + nth - 1u) / nth;
    const uint32_t b_start = ith * p_per_w;
    const uint32_t b_end   = hex_smin(b_start + p_per_w, st->n_vis);
    if (b_start >= b_end) {
        return;
    }

    const size_t       kp_b      = (size_t) Q4_IDX_POOL_BLK * Q4_IDX_HEAD_DIM * sizeof(__fp16);
    __fp16 *           kp_buf[2] = {
        (__fp16 *) (st->vtcm_work + (size_t) ith * 2u * kp_b),
        (__fp16 *) (st->vtcm_work + (size_t) ith * 2u * kp_b + kp_b),
    };
    const HVX_Vector * vsq = (const HVX_Vector *) st->vtcm_sq;
#if __HVX_ARCH__ >= 79
    HVX_Vector sq_f16[2u * Q4_IDX_N_HEAD] __attribute__((aligned(128)));
    for (uint32_t v = 0u; v < 2u * Q4_IDX_N_HEAD; ++v) {
        sq_f16[v] = hvx_vec_f32_to_f16(vsq[2u * v + 0u], vsq[2u * v + 1u]);
    }
#endif

    const uint32_t nb0 = hex_smin(Q4_IDX_POOL_BLK, b_end - b_start);
    const size_t   b0_bytes = (size_t) nb0 * Q4_IDX_HEAD_DIM * sizeof(__fp16);
    dma_queue_push(dq, dma_make_data(kp_buf[0], st->idx_pool_base + (uint64_t) b_start * Q4_IDX_HEAD_DIM * sizeof(__fp16)),
                   b0_bytes, b0_bytes, b0_bytes, 1u);

    for (uint32_t b0 = b_start, cur = 0u; b0 < b_end; b0 += Q4_IDX_POOL_BLK, cur ^= 1u) {
        const uint32_t nb = hex_smin(Q4_IDX_POOL_BLK, b_end - b0);
        dma_queue_pop(dq);

        const uint32_t nxt_b0 = b0 + Q4_IDX_POOL_BLK;
        if (nxt_b0 < b_end) {
            const uint32_t nxt    = cur ^ 1u;
            const uint32_t nxt_nb = hex_smin(Q4_IDX_POOL_BLK, b_end - nxt_b0);
            const size_t   nxt_b  = (size_t) nxt_nb * Q4_IDX_HEAD_DIM * sizeof(__fp16);
            dma_queue_push(dq, dma_make_data(kp_buf[nxt], st->idx_pool_base + (uint64_t) nxt_b0 * Q4_IDX_HEAD_DIM * sizeof(__fp16)),
                           nxt_b, nxt_b, nxt_b, 1u);
        }

        for (uint32_t j = 0u; j < nb; ++j) {
            const HVX_Vector * vkp = (const HVX_Vector *) (kp_buf[cur] + (size_t) j * Q4_IDX_HEAD_DIM);
#if __HVX_ARCH__ >= 79
            st->vtcm_scores[b0 + j] = q4_idx_score_pool_f16_hvx(sq_f16, vkp[0], vkp[1]);
#else
            const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vkp[0]);
            const HVX_VectorPair p1 = hvx_vec_f16_to_f32(vkp[1]);
            st->vtcm_scores[b0 + j] = q4_idx_score_pool_hvx(
                vsq, Q6_V_lo_W(p0), Q6_V_hi_W(p0), Q6_V_lo_W(p1), Q6_V_hi_W(p1));
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// HMX FP16 Lightning Indexer + 2-pass radix Top-512 selection
// ---------------------------------------------------------------------------

#define Q4_IDX_HMX_MAX_BR    64u
#define Q4_IDX_HMX_BC        256u
#define Q4_IDX_HMX_NDOT      (Q4_IDX_HEAD_DIM / HMX_FP16_TILE_N_COLS)
#define Q4_IDX_HMX_NTILES_BC (Q4_IDX_HMX_BC / HMX_FP16_TILE_N_COLS)

typedef struct {
    const __fp16 *  vtcm_q_raw;
    const float *   vtcm_q_norm;
    const int32_t * vtcm_pos;
    __fp16 *        vtcm_q_tiles;
    uint32_t        t0;
    uint32_t        nt;
    uint32_t        n_tok_padded;
} q4_idx_hmx_qprep_ctx;

static __attribute__((noinline)) void q4_idx_hmx_qprep_tok(
        const __fp16 * restrict     iq_tok,
        const HVX_Vector * restrict v_qnorm,
        int32_t                     pos,
        __fp16 * restrict           out_r0,
        uint32_t                    r1_base) {
    HVX_Vector v_cos, v_sin;
    q4_rope_compute_cs_hvx(pos, &v_cos, &v_sin);

    // Compute RMSNorm inv-rms for all 4 indexer heads in one reduce_sum_f32x4 + rsqrt
    HVX_Vector_x4 s2;
    #pragma unroll
    for (uint32_t h = 0u; h < Q4_IDX_N_HEAD; ++h) {
        const HVX_Vector * vq = (const HVX_Vector *) (iq_tok + (size_t) h * Q4_IDX_HEAD_DIM);
#if __HVX_ARCH__ >= 79
        HVX_VectorPair wp = Q6_Wsf_vmpy_VhfVhf(vq[0], vq[0]);
        wp                = Q6_Wsf_vmpyacc_WsfVhfVhf(wp, vq[1], vq[1]);
        s2.v[h]           = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wp), Q6_V_hi_W(wp));
#else
        const HVX_VectorPair p0 = hvx_vec_f16_to_f32(vq[0]);
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(vq[1]);
        s2.v[h] = hvx_vec_add_f32_f32(
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p0), Q6_V_lo_W(p0)),
                                hvx_vec_mul_f32_f32(Q6_V_hi_W(p0), Q6_V_hi_W(p0))),
            hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p1), Q6_V_lo_W(p1)),
                                hvx_vec_mul_f32_f32(Q6_V_hi_W(p1), Q6_V_hi_W(p1))));
#endif
    }
    const HVX_Vector v_inv4 = hvx_vec_rsqrt_f32(
        hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_reduce_sum_f32x4(s2),
                                                hvx_vec_splat_f32(1.0f / (float) Q4_IDX_HEAD_DIM)),
                            hvx_vec_splat_f32(Q4_RMS_EPS)));
    float inv_arr[4] __attribute__((aligned(16)));
    hvx_vec_store_u(inv_arr, 4u * sizeof(float), v_inv4);

    #pragma clang loop unroll(disable)
    for (uint32_t p = 0u; p < 2u; ++p) {
        HVX_Vector qh0[2], qh1[2];
        #pragma clang loop unroll(disable)
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t       h     = p * 2u + sub;
            const HVX_Vector     v_inv = hvx_vec_splat_f32(inv_arr[h]);
            const HVX_Vector *   vq    = (const HVX_Vector *) (iq_tok + (size_t) h * Q4_IDX_HEAD_DIM);
            const HVX_VectorPair p0    = hvx_vec_f16_to_f32(vq[0]);
            const HVX_VectorPair p1    = hvx_vec_f16_to_f32(vq[1]);
            const HVX_Vector r_0 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p0), v_inv), v_qnorm[0]);
            const HVX_Vector r_1 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(p0), v_inv), v_qnorm[1]);
            const HVX_Vector y0  = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(r_0, v_cos), hvx_vec_mul_f32_f32(r_1, v_sin));
            const HVX_Vector y1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(r_0, v_sin), hvx_vec_mul_f32_f32(r_1, v_cos));
            const HVX_Vector y2  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p1), v_inv), v_qnorm[2]);
            const HVX_Vector y3  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(p1), v_inv), v_qnorm[3]);

            if (sub == 0u) {
                qh0[0] = hvx_vec_f32_to_f16(y0, y1);
                qh0[1] = hvx_vec_f32_to_f16(y2, y3);
            } else {
                qh1[0] = hvx_vec_f32_to_f16(y0, y1);
                qh1[1] = hvx_vec_f32_to_f16(y2, y3);
            }
        }

        const uint32_t r1 = r1_base + p;
        for (uint32_t d = 0u; d < 2u; ++d) {
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(qh1[d], qh0[d], -2);
            HVX_Vector *         pv = ((HVX_Vector *) (out_r0 + (size_t) (d * 2u) * HMX_FP16_TILE_N_ELMS)) + r1;
            pv[0]                   = Q6_V_lo_W(vp);
            pv[16]                  = Q6_V_hi_W(vp);
        }
    }
}

static void q4_idx_hmx_qprep_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_idx_hmx_qprep_ctx * st = (const q4_idx_hmx_qprep_ctx *) data;

    const uint32_t per_w   = (st->n_tok_padded + nth - 1u) / nth;
    const uint32_t i_start = ith * per_w;
    const uint32_t i_end   = hex_smin(i_start + per_w, st->n_tok_padded);
    if (i_start >= i_end) {
        return;
    }

    const HVX_Vector * v_qnorm = (const HVX_Vector *) st->vtcm_q_norm;
    const HVX_Vector   v_zero  = Q6_V_vzero();

    for (uint32_t i = i_start; i < i_end; ++i) {
        const uint32_t r0      = i >> 3;
        const uint32_t r1_base = (i & 7u) * 2u;
        __fp16 *       out_r0  = st->vtcm_q_tiles + (size_t) r0 * Q4_IDX_HMX_NDOT * HMX_FP16_TILE_N_ELMS;

        if (i >= st->nt) {
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t r1 = r1_base + p;
                for (uint32_t d = 0u; d < 2u; ++d) {
                    HVX_Vector * pv = ((HVX_Vector *) (out_r0 + (size_t) (d * 2u) * HMX_FP16_TILE_N_ELMS)) + r1;
                    pv[0]  = v_zero;
                    pv[16] = v_zero;
                }
            }
            continue;
        }

        q4_idx_hmx_qprep_tok(st->vtcm_q_raw + (size_t) i * Q4_IDX_Q_DIM,
                             v_qnorm, st->vtcm_pos[st->t0 + i], out_r0, r1_base);
    }
}

typedef struct {
    const __fp16 * k_raw;
    __fp16 *       k_tiles;
    uint32_t       nb;
    uint32_t       nb_padded;
} q4_idx_hmx_kprep_ctx;

static void q4_idx_hmx_kprep_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_idx_hmx_kprep_ctx * st = (const q4_idx_hmx_kprep_ctx *) data;

    const uint32_t per_w   = hex_align_up((st->nb_padded + nth - 1u) / nth, 2u);
    const uint32_t r_start = ith * per_w;
    const uint32_t r_end   = hex_smin(r_start + per_w, st->nb_padded);
    if (r_start >= r_end) {
        return;
    }

    hmx_interleave_rows_to_tiles(st->k_tiles, st->k_raw, st->nb, Q4_IDX_HEAD_DIM, Q4_IDX_HEAD_DIM, r_start, r_end);
}

typedef struct {
    const __fp16 * s_tiles;
    __fp16 *       vtcm_scores;
    uint32_t       nt;
    uint32_t       b0;
    uint32_t       n_dtiles;
    uint32_t       n_pools_padded;
} q4_idx_hmx_unpack_ctx;

static void q4_idx_hmx_unpack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    const q4_idx_hmx_unpack_ctx * st = (const q4_idx_hmx_unpack_ctx *) data;

    const uint32_t per_w   = (st->nt + nth - 1u) / nth;
    const uint32_t i_start = ith * per_w;
    const uint32_t i_end   = hex_smin(i_start + per_w, st->nt);
    if (i_start >= i_end) {
        return;
    }

    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_abs_msk = Q6_Vh_vsplat_R(0x7FFF);
    const size_t     r_stride  = (size_t) Q4_IDX_HMX_NTILES_BC * HMX_FP16_TILE_N_ELMS;

    for (uint32_t i = i_start; i < i_end; ++i) {
        const uint32_t r0      = i >> 3;
        const uint32_t r1_half = (i & 7u) * 2u;
        const __fp16 * s_row   = st->s_tiles + (size_t) r0 * r_stride;
        __fp16 *       dst_row = st->vtcm_scores + (size_t) i * st->n_pools_padded + st->b0;

        for (uint32_t ci = 0u; ci < st->n_dtiles; ++ci) {
            const __fp16 *     in_dtile = s_row + (size_t) ci * (2u * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1_half;
            const HVX_Vector * pv_in1   = pv_in0 + 16;

            const HVX_VectorPair vp01 = Q6_W_vdeal_VVR(pv_in1[0], pv_in0[0], -2);
            const HVX_VectorPair vp23 = Q6_W_vdeal_VVR(pv_in1[1], pv_in0[1], -2);

            const HVX_Vector h0  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(vp01), v_zero);
            const HVX_Vector h1  = Q6_Vhf_vmax_VhfVhf(Q6_V_hi_W(vp01), v_zero);
            const HVX_Vector h2  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(vp23), v_zero);
            const HVX_Vector h3  = Q6_Vhf_vmax_VhfVhf(Q6_V_hi_W(vp23), v_zero);
            const HVX_Vector s01 = Q6_Vqf16_vadd_VhfVhf(h0, h1);
            const HVX_Vector s23 = Q6_Vqf16_vadd_VhfVhf(h2, h3);
            const HVX_Vector sum = Q6_V_vand_VV(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(s01, s23)), v_abs_msk);

            hvx_vmem(dst_row + (size_t) ci * 64u) = sum;
        }
    }
}

typedef struct {
    const uint16_t * vtcm_scores;
    const int32_t *  vtcm_pos;
    const int32_t *  vtcm_kv_pos;
    const uint32_t * n_vis;
    uint8_t *        vtcm_row_work;
    uint8_t *        ddr_row_work;
    uint64_t         kq_mask_addr;
    size_t           row_stride;
    uint32_t         t0;
    uint32_t         nt;
    uint32_t         kv_len;
    uint32_t         n_kv_padded;
    uint32_t         n_pools_padded;
    bool             kv_pos_seq;
} q4_idx_hmx_topk_mask_ctx;

// Fused 2-pass radix top-512 on non-negative FP16 scores + direct sparse kq_mask row emission
static void q4_idx_hmx_topk_mask_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const q4_idx_hmx_topk_mask_ctx * st = (const q4_idx_hmx_topk_mask_ctx *) data;
    dma_queue *                      dq = th->dma_q;

    const uint32_t per_w   = (st->nt + nth - 1u) / nth;
    const uint32_t i_start = ith * per_w;
    const uint32_t i_end   = hex_smin(i_start + per_w, st->nt);
    if (i_start >= i_end) {
        return;
    }

    const uint32_t   n_kv      = st->n_kv_padded;
    const size_t     row_b     = (size_t) n_kv * sizeof(__fp16);
    const uint32_t   n_vecs    = n_kv / 64u;
    const uint32_t   c_tail    = n_vecs * 64u;
    const HVX_Vector v_ninf    = Q6_Vh_vsplat_R(0xFC00); // (__fp16) -inf
    const HVX_Vector v_zero    = Q6_V_vzero();
    const __fp16     neg_inf   = (__fp16) -INFINITY;
    const __fp16     zero_h    = (__fp16) 0.0f;
    const uint32_t   tail_base = st->kv_len & ~3u;
    const uint32_t   tail_len  = st->kv_len & 3u;

    __fp16 * row_buf[2];
    row_buf[0]       = (__fp16 *) (st->vtcm_row_work + (size_t) (ith * 2u + 0u) * st->row_stride);
    row_buf[1]       = (__fp16 *) (st->vtcm_row_work + (size_t) (ith * 2u + 1u) * st->row_stride);
    __fp16 * row_ddr = (__fp16 *) (st->ddr_row_work + (size_t) ith * st->row_stride);

    uint16_t   cnt_hi[128];
    uint16_t   cnt_lo[256];
    uint16_t   sc_l1_buf[64] __attribute__((aligned(128)));
    uint16_t * sc_l1 = sc_l1_buf;
    asm("" : "+r"(sc_l1));

    dma_queue_push(dq, dma_make_data(0, row_buf[0]), 0u, 0u, 0u, 0u);
    dma_queue_push(dq, dma_make_data(0, row_buf[1]), 0u, 0u, 0u, 0u);

    for (uint32_t i = i_start; i < i_end; ++i) {
        const uint32_t r     = st->t0 + i;
        const int32_t  q_pos = st->vtcm_pos[r];
        const uint32_t nv    = st->n_vis[i];
        __fp16 *       row   = row_ddr;
        HVX_UVector *  dv    = (HVX_UVector *) row;

        if (nv <= Q4_IDX_TOP_POOLS) {
            for (uint32_t b = 0u; b < n_vecs; ++b) {
                dv[b] = v_ninf;
            }
            for (uint32_t c = c_tail; c < n_kv; ++c) {
                row[c] = neg_inf;
            }
            if (q_pos >= 0) {
                if (st->kv_pos_seq) {
                    const uint32_t n_unmask = hex_smin(st->kv_len, (uint32_t) q_pos + 1u);
                    const uint32_t uv       = n_unmask / 64u;
                    for (uint32_t b = 0u; b < uv; ++b) {
                        dv[b] = v_zero;
                    }
                    for (uint32_t c = uv * 64u; c < n_unmask; ++c) {
                        row[c] = zero_h;
                    }
                } else {
                    for (uint32_t c = 0u; c < st->kv_len; ++c) {
                        const int32_t kp = st->vtcm_kv_pos[c];
                        if (kp >= 0 && kp <= q_pos) {
                            row[c] = zero_h;
                        }
                    }
                }
            }
        } else {
            const uint16_t * sc = st->vtcm_scores + (size_t) i * st->n_pools_padded;

            // Pass 1: stage 64-element chunks from VTCM into L1D-cached sc_l1 via HVX
            memset(cnt_hi, 0, sizeof(cnt_hi));
            uint32_t b = 0u;
            for (; b + 64u <= nv; b += 64u) {
                *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                for (uint32_t j = 0u; j < 64u; ++j) {
                    cnt_hi[sc_l1[j] >> 8]++;
                }
            }
            if (b < nv) {
                *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                const uint32_t rem = nv - b;
                for (uint32_t j = 0u; j < rem; ++j) {
                    cnt_hi[sc_l1[j] >> 8]++;
                }
            }

            uint32_t acc    = 0u;
            uint32_t hi_thr = 0u;
            for (int k = 127; k >= 0; --k) {
                if (acc + cnt_hi[k] >= Q4_IDX_TOP_POOLS) {
                    hi_thr = (uint32_t) k;
                    break;
                }
                acc += cnt_hi[k];
            }

            const uint32_t need_in_hi = Q4_IDX_TOP_POOLS - acc;
            uint32_t       thr16      = hi_thr << 8;
            uint32_t       tie_budget = need_in_hi;

            if (need_in_hi < cnt_hi[hi_thr]) {
                memset(cnt_lo, 0, sizeof(cnt_lo));
                for (b = 0u; b + 64u <= nv; b += 64u) {
                    *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        const uint32_t v = sc_l1[j];
                        if ((v >> 8) == hi_thr) {
                            cnt_lo[v & 0xFFu]++;
                        }
                    }
                }
                if (b < nv) {
                    *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                    const uint32_t rem = nv - b;
                    for (uint32_t j = 0u; j < rem; ++j) {
                        const uint32_t v = sc_l1[j];
                        if ((v >> 8) == hi_thr) {
                            cnt_lo[v & 0xFFu]++;
                        }
                    }
                }
                uint32_t acc_lo = 0u;
                uint32_t lo_thr = 0u;
                for (int k = 255; k >= 0; --k) {
                    if (acc_lo + cnt_lo[k] >= need_in_hi) {
                        lo_thr = (uint32_t) k;
                        break;
                    }
                    acc_lo += cnt_lo[k];
                }
                thr16      = (hi_thr << 8) | lo_thr;
                tie_budget = need_in_hi - acc_lo;
            } else {
                tie_budget = cnt_hi[hi_thr];
            }

            if (st->kv_pos_seq) {
                // HVX Pass 3: compare 64 pools at once and expand each pool mask 4x to 256 FP16 slots
                const HVX_Vector v_thr16 = Q6_Vh_vsplat_R((int32_t) thr16);
                uint32_t         nv_full = nv & ~63u;
                for (b = 0u; b < nv_full; b += 64u) {
                    const HVX_Vector     v_sc = hvx_vmem(sc + b);
                    const HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VuhVuh(v_sc, v_thr16);
                    const HVX_Vector     m64  = Q6_V_vmux_QVV(q_gt, v_zero, v_ninf);
                    const HVX_VectorPair p1   = Q6_W_vshuff_VVR(m64, m64, -2);
                    const HVX_VectorPair p2a  = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p1), -4);
                    const HVX_VectorPair p2b  = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p1), -4);
                    const uint32_t       v0   = b >> 4; // b * 4 / 64
                    dv[v0 + 0u]               = Q6_V_lo_W(p2a);
                    dv[v0 + 1u]               = Q6_V_hi_W(p2a);
                    dv[v0 + 2u]               = Q6_V_lo_W(p2b);
                    dv[v0 + 3u]               = Q6_V_hi_W(p2b);
                }
                // Fill remaining tail [nv_full * 4, n_kv) with -inf
                for (uint32_t v0 = nv_full >> 4; v0 < n_vecs; ++v0) {
                    dv[v0] = v_ninf;
                }
                for (uint32_t c = c_tail; c < n_kv; ++c) {
                    row[c] = neg_inf;
                }
                // Handle tail pools [nv_full, nv) and exact ties (v == thr16)
                uint64_t * row_u64 = (uint64_t *) row;
                if (nv_full < nv) {
                    *(HVX_Vector *) sc_l1 = hvx_vmem(sc + nv_full);
                    const uint32_t rem = nv - nv_full;
                    for (uint32_t j = 0u; j < rem; ++j) {
                        const uint32_t v = sc_l1[j];
                        if (v > thr16) {
                            row_u64[nv_full + j] = 0ULL;
                        } else if (v == thr16 && tie_budget > 0u) {
                            row_u64[nv_full + j] = 0ULL;
                            tie_budget--;
                        }
                    }
                }
                if (tie_budget > 0u) {
                    for (b = 0u; b < nv_full && tie_budget > 0u; b += 64u) {
                        *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            if (sc_l1[j] == thr16) {
                                row_u64[b + j] = 0ULL;
                                if (--tie_budget == 0u) {
                                    break;
                                }
                            }
                        }
                    }
                }
                if (q_pos >= 0) {
                    const uint32_t self_p0 = ((uint32_t) q_pos) & ~3u;
                    const uint32_t self_hi = hex_smin(st->kv_len, (uint32_t) q_pos + 1u);
                    for (uint32_t slot = self_p0; slot < self_hi; ++slot) {
                        row[slot] = zero_h;
                    }
                    const uint32_t tail_hi = hex_smin(st->kv_len, (uint32_t) q_pos + 1u);
                    for (uint32_t slot = tail_base; slot < tail_hi; ++slot) {
                        row[slot] = zero_h;
                    }
                }
            } else {
                for (uint32_t v0 = 0u; v0 < n_vecs; ++v0) {
                    dv[v0] = v_ninf;
                }
                for (uint32_t c = c_tail; c < n_kv; ++c) {
                    row[c] = neg_inf;
                }
                for (b = 0u; b < nv; b += 64u) {
                    *(HVX_Vector *) sc_l1 = hvx_vmem(sc + b);
                    const uint32_t rem = hex_smin(64u, nv - b);
                    for (uint32_t j = 0u; j < rem; ++j) {
                        const uint32_t v    = sc_l1[j];
                        bool           take = false;
                        if (v > thr16) {
                            take = true;
                        } else if (v == thr16 && tie_budget > 0u) {
                            take = true;
                            tie_budget--;
                        }
                        if (take) {
                            const uint32_t p0 = (b + j) * Q4_IDX_KPOOL;
                            const uint32_t nb = (p0 < st->kv_len) ? hex_smin(Q4_IDX_KPOOL, st->kv_len - p0) : 0u;
                            for (uint32_t k = 0u; k < nb; ++k) {
                                const uint32_t slot = p0 + k;
                                const int32_t  kp   = st->vtcm_kv_pos[slot];
                                if (kp >= 0 && kp <= q_pos) {
                                    row[slot] = zero_h;
                                }
                            }
                        }
                    }
                }
                if (q_pos >= 0) {
                    const uint32_t self_p0 = ((uint32_t) q_pos) & ~3u;
                    const uint32_t self_nb = (self_p0 < st->kv_len) ? hex_smin(Q4_IDX_KPOOL, st->kv_len - self_p0) : 0u;
                    for (uint32_t k = 0u; k < self_nb; ++k) {
                        const uint32_t slot = self_p0 + k;
                        const int32_t  kp   = st->vtcm_kv_pos[slot];
                        if (kp >= 0 && kp <= q_pos) {
                            row[slot] = zero_h;
                        }
                    }
                }
                for (uint32_t k = 0u; k < tail_len; ++k) {
                    const uint32_t slot = tail_base + k;
                    const int32_t  kp   = st->vtcm_kv_pos[slot];
                    if (kp >= 0 && kp <= q_pos) {
                        row[slot] = zero_h;
                    }
                }
            }
        }

        // Pop free output slot and copy cached DDR mask row into VTCM DMA buffer via HVX vectors
        __fp16 *      vtcm_dst = (__fp16 *) (uintptr_t) dma_queue_pop(dq).src;
        HVX_UVector * vdst     = (HVX_UVector *) vtcm_dst;
        for (uint32_t b = 0u; b < n_vecs; ++b) {
            vdst[b] = dv[b];
        }
        if (c_tail < n_kv) {
            hvx_vec_store_u(vtcm_dst + c_tail, (size_t) (n_kv - c_tail) * sizeof(__fp16), hvx_vmemu(row + c_tail));
        }
        dma_queue_push(dq, dma_make_data(st->kq_mask_addr + (uint64_t) r * row_b, vtcm_dst), row_b, row_b, row_b, 1u);
    }

    dma_queue_flush(dq);
}

static bool q4_idx_build_sparse_kq_mask_hmx(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout *  sl,
        uint64_t                 state_addr,
        uint64_t                 x_in_addr,
        uint64_t                 scratch_q_addr,
        const int32_t *          pos_arr,
        const int32_t *          kv_pos_arr,
        uint64_t                 kq_mask_addr,
        uint32_t                 attn_idx,
        uint32_t                 T,
        uint32_t                 n_q_padded,
        uint32_t                 seq_id,
        uint32_t                 kv_len,
        uint32_t                 n_kv_padded,
        bool                     use_fp16_hmx) {
    if (T == 0u || n_kv_padded == 0u || !ctx->hmx_enabled) {
        return false;
    }

    const uint32_t n_pools_avail  = kv_len / Q4_IDX_KPOOL;
    const uint32_t n_pools_padded = (uint32_t) hex_align_up(n_pools_avail, 64u);
    const size_t   row_stride     = hex_align_up((size_t) n_kv_padded * sizeof(__fp16), 128u);

    bool kv_pos_seq = true;
    if (kv_pos_arr != NULL) {
        for (uint32_t s = 0u; s < kv_len; ++s) {
            if (kv_pos_arr[s] != (int32_t) s) {
                kv_pos_seq = false;
                break;
            }
        }
    }

    // Reserve fixed header in VTCM: q_norm_w
    size_t hdr_off = 0u;
    const size_t off_q_norm = hdr_off;
    hdr_off += hex_align_up(Q4_IDX_HEAD_DIM * sizeof(float), 128u);

    // Choose largest Br (multiple of 8 tokens = 1 HMX row-tile) that fits in remaining VTCM
    uint32_t Br = Q4_IDX_HMX_MAX_BR;
    size_t   off_scales, off_q_raw, off_q_tiles, off_k_raw[2], off_k_tiles[2], off_s_tiles[2], off_scores, total_end;
    const size_t mask_work_bytes = (size_t) Q4_N_WORKERS * 2u * row_stride;
    for (;;) {
        const uint32_t n_rt = Br >> 3;
        size_t         o    = hdr_off;

        o          = hex_align_up(o, 256u);
        off_scales = o;
        o         += 256u;

        o          = hex_align_up(o, 128u);
        off_q_raw  = o;
        o         += (size_t) Br * Q4_IDX_Q_DIM * sizeof(__fp16);

        o           = hex_align_up(o, HMX_FP16_TILE_SIZE);
        off_q_tiles = o;
        o          += (size_t) n_rt * Q4_IDX_HMX_NDOT * HMX_FP16_TILE_SIZE;

        for (uint32_t b = 0u; b < 2u; ++b) {
            o            = hex_align_up(o, 128u);
            off_k_raw[b] = o;
            o           += (size_t) Q4_IDX_HMX_BC * Q4_IDX_HEAD_DIM * sizeof(__fp16);

            o              = hex_align_up(o, HMX_FP16_TILE_SIZE);
            off_k_tiles[b] = o;
            o             += (size_t) Q4_IDX_HMX_NTILES_BC * Q4_IDX_HMX_NDOT * HMX_FP16_TILE_SIZE;

            o              = hex_align_up(o, HMX_FP16_TILE_SIZE);
            off_s_tiles[b] = o;
            o             += (size_t) n_rt * Q4_IDX_HMX_NTILES_BC * HMX_FP16_TILE_SIZE;
        }

        // During step 3 (topk + mask), off_k_raw[0]..off_scores is dead and reused for mask_work_bytes
        if (o < off_k_raw[0] + mask_work_bytes) {
            o = off_k_raw[0] + mask_work_bytes;
        }

        o          = hex_align_up(o, 128u);
        off_scores = o;
        o         += (size_t) Br * n_pools_padded * sizeof(__fp16);
        total_end  = o;

        if (total_end <= ctx->vtcm_size) {
            break;
        }
        if (Br <= 8u) {
            return false;
        }
        Br >>= 1;
    }

    if (q4_linear_desc(ctx, weights_addrs, &lw->idx_q_proj, x_in_addr, scratch_q_addr, T, false, use_fp16_hmx) != HTP_STATUS_OK) {
        return false;
    }

    const uint64_t idx_pool_base = state_addr + sl->idx_pool_base_off
                                 + ((uint64_t) attn_idx * sl->n_seq_max + seq_id) * sl->idx_pool_seq_bytes;

    uint8_t * base            = ctx->vtcm_base;
    float *   vtcm_q_norm     = (float *) (base + off_q_norm);
    const int32_t * ddr_pos   = pos_arr;
    size_t    ddr_off         = 0u;
    int32_t * ddr_kv_pos      = NULL;
    if (!kv_pos_seq) {
        ddr_kv_pos = (int32_t *) (ctx->ddr_spad_base + ddr_off);
        for (uint32_t c = 0u; c < n_kv_padded; ++c) {
            ddr_kv_pos[c] = (c < kv_len) ? kv_pos_arr[c] : -1;
        }
        ddr_off += hex_align_up((size_t) n_kv_padded * sizeof(int32_t), 128u);
    }
    uint8_t * ddr_row_work    = ctx->ddr_spad_base + ddr_off;
    uint8_t * vtcm_scales     = base + off_scales;
    __fp16 *  vtcm_q_raw      = (__fp16 *) (base + off_q_raw);
    __fp16 *  vtcm_q_tiles    = (__fp16 *) (base + off_q_tiles);
    __fp16 *  vtcm_k_raw[2]   = { (__fp16 *) (base + off_k_raw[0]), (__fp16 *) (base + off_k_raw[1]) };
    __fp16 *  vtcm_k_tiles[2] = { (__fp16 *) (base + off_k_tiles[0]), (__fp16 *) (base + off_k_tiles[1]) };
    __fp16 *  vtcm_s_tiles[2] = { (__fp16 *) (base + off_s_tiles[0]), (__fp16 *) (base + off_s_tiles[1]) };
    __fp16 *  vtcm_scores     = (__fp16 *) (base + off_scores);
    uint8_t * vtcm_row_work   = base + off_k_raw[0];

    dma_queue * dq    = ctx->dma[0];
    hmx_queue_t hmx_q = ctx->hmx_queue;

    dma_sync_read(dq, vtcm_q_norm, weights_addrs[lw->idx_q_norm.slab_idx] + lw->idx_q_norm.off, Q4_IDX_HEAD_DIM * sizeof(float));

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    uint32_t n_vis[Q4_IDX_HMX_MAX_BR];

    for (uint32_t t0 = 0u; t0 < T; t0 += Br) {
        const uint32_t nt = hex_smin(Br, T - t0);
        uint32_t max_vis    = 0u;
        bool     any_sparse = false;

        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t t = t0 + i;
            n_vis[i] = (ddr_pos[t] >= 0)
                ? hex_smin(n_pools_avail, ((uint32_t) ddr_pos[t] + 1u) / Q4_IDX_KPOOL)
                : 0u;
            if (n_vis[i] > Q4_IDX_TOP_POOLS) {
                any_sparse = true;
                if (n_vis[i] > max_vis) {
                    max_vis = n_vis[i];
                }
            }
        }

        if (any_sparse) {
            const uint32_t n_row_tiles  = (nt + 7u) >> 3;
            const uint32_t n_tok_padded = n_row_tiles << 3;

            // 1. DMA Q block + RMSNorm/RoPE/tile-pack into vtcm_q_tiles
            dma_sync_read(dq, vtcm_q_raw, scratch_q_addr + (uint64_t) t0 * Q4_IDX_Q_DIM * sizeof(__fp16),
                          (size_t) nt * Q4_IDX_Q_DIM * sizeof(__fp16));
            q4_idx_hmx_qprep_ctx qst = {
                .vtcm_q_raw   = vtcm_q_raw,
                .vtcm_q_norm  = vtcm_q_norm,
                .vtcm_pos     = ddr_pos,
                .vtcm_q_tiles = vtcm_q_tiles,
                .t0           = t0,
                .nt           = nt,
                .n_tok_padded = n_tok_padded,
            };
            q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_qprep_worker, &qst, hex_smin(Q4_N_WORKERS, n_tok_padded));

            // 2. Pipelined HMX Q*K^T + HVX ReLU/head-sum unpack over K pool blocks
            const uint32_t n_k_blks = (max_vis + Q4_IDX_HMX_BC - 1u) / Q4_IDX_HMX_BC;
            const uint32_t nb0      = hex_smin(Q4_IDX_HMX_BC, max_vis);
            dma_sync_read(dq, vtcm_k_raw[0], idx_pool_base, (size_t) nb0 * Q4_IDX_HEAD_DIM * sizeof(__fp16));
            {
                q4_idx_hmx_kprep_ctx kst = {
                    .k_raw     = vtcm_k_raw[0],
                    .k_tiles   = vtcm_k_tiles[0],
                    .nb        = nb0,
                    .nb_padded = (uint32_t) hex_align_up(nb0, HMX_FP16_TILE_N_ROWS),
                };
                q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_kprep_worker, &kst, Q4_N_WORKERS);
            }

            hmx_fa_qk_job_t qk_job;
            for (uint32_t blk = 0u; blk < n_k_blks; ++blk) {
                const uint32_t cur    = blk & 1u;
                const uint32_t nxt    = cur ^ 1u;
                const uint32_t b_cur  = blk * Q4_IDX_HMX_BC;
                const uint32_t nb_cur = hex_smin(Q4_IDX_HMX_BC, max_vis - b_cur);

                qk_job.n_row_tiles    = n_row_tiles;
                qk_job.n_col_tiles    = (nb_cur + 31u) >> 5;
                qk_job.n_dot_tiles    = Q4_IDX_HMX_NDOT;
                qk_job.n_tiles_per_bc = Q4_IDX_HMX_NTILES_BC;
                qk_job.q_tiles        = vtcm_q_tiles;
                qk_job.k_tiles        = vtcm_k_tiles[cur];
                qk_job.s_tiles        = vtcm_s_tiles[cur];
                qk_job.hmx_scales     = vtcm_scales;
                qk_job.tile_cmask     = NULL;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));

                const bool has_next = (blk + 1u < n_k_blks);
                uint32_t   b_next   = 0u;
                uint32_t   nb_next  = 0u;
                if (has_next) {
                    b_next  = (blk + 1u) * Q4_IDX_HMX_BC;
                    nb_next = hex_smin(Q4_IDX_HMX_BC, max_vis - b_next);
                    const size_t k_bytes = (size_t) nb_next * Q4_IDX_HEAD_DIM * sizeof(__fp16);
                    dma_queue_push(dq,
                                   dma_make_data(vtcm_k_raw[nxt],
                                                 idx_pool_base + (uint64_t) b_next * Q4_IDX_HEAD_DIM * sizeof(__fp16)),
                                   k_bytes, k_bytes, k_bytes, 1u);
                }

                if (blk > 0u) {
                    const uint32_t b_prev  = (blk - 1u) * Q4_IDX_HMX_BC;
                    const uint32_t nb_prev = hex_smin(Q4_IDX_HMX_BC, max_vis - b_prev);
                    q4_idx_hmx_unpack_ctx ust = {
                        .s_tiles        = vtcm_s_tiles[nxt],
                        .vtcm_scores    = vtcm_scores,
                        .nt             = nt,
                        .b0             = b_prev,
                        .n_dtiles       = (nb_prev + 63u) >> 6,
                        .n_pools_padded = n_pools_padded,
                    };
                    q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_unpack_worker, &ust, hex_smin(Q4_N_WORKERS, nt));
                }

                if (has_next) {
                    dma_queue_pop(dq);
                    q4_idx_hmx_kprep_ctx kst = {
                        .k_raw     = vtcm_k_raw[nxt],
                        .k_tiles   = vtcm_k_tiles[nxt],
                        .nb        = nb_next,
                        .nb_padded = (uint32_t) hex_align_up(nb_next, HMX_FP16_TILE_N_ROWS),
                    };
                    q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_kprep_worker, &kst, Q4_N_WORKERS);
                }

                hmx_queue_pop(hmx_q);
            }

            {
                const uint32_t last_blk = n_k_blks - 1u;
                const uint32_t b_last   = last_blk * Q4_IDX_HMX_BC;
                const uint32_t nb_last  = hex_smin(Q4_IDX_HMX_BC, max_vis - b_last);
                q4_idx_hmx_unpack_ctx ust = {
                    .s_tiles        = vtcm_s_tiles[last_blk & 1u],
                    .vtcm_scores    = vtcm_scores,
                    .nt             = nt,
                    .b0             = b_last,
                    .n_dtiles       = (nb_last + 63u) >> 6,
                    .n_pools_padded = n_pools_padded,
                };
                q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_unpack_worker, &ust, hex_smin(Q4_N_WORKERS, nt));
            }
        }

        // 3. Fused 2-pass radix top-512 + direct sparse kq_mask DMA write
        q4_idx_hmx_topk_mask_ctx tst = {
            .vtcm_scores    = (const uint16_t *) vtcm_scores,
            .vtcm_pos       = ddr_pos,
            .vtcm_kv_pos    = ddr_kv_pos,
            .n_vis          = n_vis,
            .vtcm_row_work  = vtcm_row_work,
            .ddr_row_work   = ddr_row_work,
            .kq_mask_addr   = kq_mask_addr,
            .row_stride     = row_stride,
            .t0             = t0,
            .nt             = nt,
            .kv_len         = kv_len,
            .n_kv_padded    = n_kv_padded,
            .n_pools_padded = n_pools_padded,
            .kv_pos_seq     = kv_pos_seq,
        };
        q4_spmd_dispatch(ctx->spmd, q4_idx_hmx_topk_mask_worker, &tst, hex_smin(Q4_N_WORKERS, nt));
    }

    // Fill trailing padded Q rows [T, n_q_padded) with -inf
    if (T < n_q_padded) {
        const size_t     row_b   = (size_t) n_kv_padded * sizeof(__fp16);
        const uint32_t   n_vecs  = n_kv_padded / 64u;
        const HVX_Vector v_ninf  = Q6_Vh_vsplat_R(0xFC00);
        const __fp16     neg_inf = (__fp16) -INFINITY;
        __fp16 *         pad_row = (__fp16 *) vtcm_row_work;
        HVX_UVector *    dv      = (HVX_UVector *) pad_row;
        for (uint32_t b = 0u; b < n_vecs; ++b) {
            dv[b] = v_ninf;
        }
        if (n_vecs * 64u < n_kv_padded) {
            hvx_vec_store_u(pad_row + n_vecs * 64u, (size_t) (n_kv_padded - n_vecs * 64u) * sizeof(__fp16), v_ninf);
        }
        for (uint32_t r = T; r < n_q_padded; ++r) {
            dma_sync_write(dq, kq_mask_addr + (uint64_t) r * row_b, pad_row, row_b);
        }
    }

    return true;
}

static int q4_idx_select_top_pools(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout *  sl,
        uint64_t                 state_addr,
        uint64_t                 x_in_addr,
        uint64_t                 scratch_q_addr,
        const int32_t *          pos_arr,
        uint32_t *               out_top_pools,
        uint32_t                 attn_idx,
        uint32_t                 T,
        uint32_t                 seq_id,
        uint32_t                 kv_len,
        bool                     use_fp16_hmx) {
    const int rc = q4_linear_desc(ctx, weights_addrs, &lw->idx_q_proj, x_in_addr, scratch_q_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    const uint64_t idx_pool_base = state_addr + sl->idx_pool_base_off
                                 + ((uint64_t) attn_idx * sl->n_seq_max + seq_id) * sl->idx_pool_seq_bytes;

    dma_queue * dq        = ctx->dma[0];
    size_t      off       = 0u;
    float *     q_norm_w  = (float *) (ctx->vtcm_base + off);
    dma_sync_read(dq, q_norm_w, weights_addrs[lw->idx_q_norm.slab_idx] + lw->idx_q_norm.off, Q4_IDX_HEAD_DIM * sizeof(float));
    off += hex_align_up(Q4_IDX_HEAD_DIM * sizeof(float), 128u);

    const uint32_t n_pools_avail = kv_len / Q4_IDX_KPOOL;
    const size_t   ddr_after_top = hex_align_up((size_t) T * Q4_IDX_TOP_POOLS * sizeof(uint32_t), 128u);

    if (T >= Q4_N_WORKERS) {
        q4_idx_select_ctx st = {
            .vtcm_q_norm    = q_norm_w,
            .vtcm_pos       = pos_arr,
            .vtcm_work      = ctx->vtcm_base + off,
            .ddr_heap_work  = ctx->ddr_spad_base + ddr_after_top,
            .scratch_q_addr = scratch_q_addr,
            .idx_pool_base  = idx_pool_base,
            .out_top_pools  = out_top_pools,
            .T              = T,
            .n_pools_avail  = n_pools_avail,
        };
        q4_spmd_dispatch(ctx->spmd, q4_idx_select_tok_worker, &st, Q4_N_WORKERS);
        return HTP_STATUS_OK;
    }

    // Small-T decode path: parallelize pool scoring across all 8 HVX workers per token
    __fp16 * iq_raw = (__fp16 *) (ctx->vtcm_base + off);
    off += hex_align_up(Q4_IDX_Q_DIM * sizeof(__fp16), 128u);
    float * sq_buf  = (float *) (ctx->vtcm_base + off);
    off += hex_align_up(Q4_IDX_Q_DIM * sizeof(float), 128u);
    uint8_t * work  = ctx->vtcm_base + off;

    size_t     ddr_off = ddr_after_top;
    float *    scores  = (float *) (ctx->ddr_spad_base + ddr_off);
    ddr_off += hex_align_up((size_t) n_pools_avail * sizeof(float), 128u);
    float *    hv      = (float *) (ctx->ddr_spad_base + ddr_off);
    ddr_off += hex_align_up(Q4_IDX_TOP_POOLS * sizeof(float), 128u);
    uint32_t * hi      = (uint32_t *) (ctx->ddr_spad_base + ddr_off);

    for (uint32_t t = 0u; t < T; ++t) {
        uint32_t *     dst_p = out_top_pools + (size_t) t * Q4_IDX_TOP_POOLS;
        const uint32_t n_vis = (pos_arr[t] >= 0)
            ? hex_smin(n_pools_avail, ((uint32_t) pos_arr[t] + 1u) / Q4_IDX_KPOOL)
            : 0u;

        if (n_vis <= Q4_IDX_TOP_POOLS) {
            for (uint32_t i = 0u; i < Q4_IDX_TOP_POOLS; ++i) {
                dst_p[i] = (i < n_vis) ? i : 0u;
            }
            continue;
        }

        dma_sync_read(dq, iq_raw, scratch_q_addr + (uint64_t) t * Q4_IDX_Q_DIM * sizeof(__fp16), Q4_IDX_Q_DIM * sizeof(__fp16));
        q4_idx_prep_q_hvx(iq_raw, (const HVX_Vector *) q_norm_w, pos_arr[t], sq_buf);

        q4_idx_score_pools_ctx sst = {
            .vtcm_sq       = sq_buf,
            .vtcm_scores   = scores,
            .vtcm_work     = work,
            .idx_pool_base = idx_pool_base,
            .n_vis         = n_vis,
        };
        q4_spmd_dispatch(ctx->spmd, q4_idx_score_pools_worker, &sst, Q4_N_WORKERS);

        uint32_t   n_kept = 0u;
        for (uint32_t b = 0u; b < n_vis; ++b) {
            q4_idx_heap_push(hv, hi, &n_kept, scores[b], b);
        }
        memcpy(dst_p, hi, Q4_IDX_TOP_POOLS * sizeof(uint32_t));
    }
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------
// Session-bound attention handler tables
// ---------------------------------------------------------------------------

static const q4_attn_ops k_q4_attn_ops_q8 = {
    .prep_full_worker       = q4_attn_prep_full_q8_worker,
    .prep_kv_only_worker    = q4_attn_prep_kv_only_q8_worker,
    .fa_dense_split_worker  = q4_attn_fa_q8_dense_split_worker,
    .fa_sparse_split_worker = q4_attn_fa_q8_sparse_split_worker,
    .kv_is_q8               = true,
};

static const q4_attn_ops k_q4_attn_ops_f16 = {
    .prep_full_worker       = q4_attn_prep_full_f16_worker,
    .prep_kv_only_worker    = q4_attn_prep_kv_only_f16_worker,
    .fa_dense_split_worker  = q4_attn_fa_f16_dense_split_worker,
    .fa_sparse_split_worker = q4_attn_fa_f16_sparse_split_worker,
    .kv_is_q8               = false,
};

const q4_attn_ops * q4_attn_get_ops(bool kv_is_q8) {
    return kv_is_q8 ? &k_q4_attn_ops_q8 : &k_q4_attn_ops_f16;
}

// ---------------------------------------------------------------------------
// Public Full-Attention + Sparse Indexer layer
// ---------------------------------------------------------------------------

int q4_attn_layer(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout *  sl,
        const q4_attn_ops *      ops,
        uint64_t                 state_addr,
        uint64_t                 x_in_addr,
        uint64_t                 inj_addr,
        uint64_t                 res_hc_addr,
        uint64_t                 buf_a_addr,
        uint64_t                 buf_b_addr,
        uint64_t                 buf_c_addr,
        uint64_t                 kq_mask_addr,
        const int32_t *          pos_arr,
        const int32_t *          kv_pos_arr,
        uint32_t                 attn_idx,
        uint32_t                 T,
        uint32_t                 seq_id,
        uint32_t                 kv_slot_base,
        uint32_t                 n_kv_padded,
        bool                     use_fp16_hmx,
        uint64_t                 comm_addr,
        uint64_t                 comm_slot_bytes,
        uint32_t                 n_npu,
        uint32_t                 rank,
        uint32_t *               comm_seq) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }

    const uint32_t kv_len = kv_slot_base + T;

    // 1. Update sparse indexer K cache (always kept in sync so transitions > 2048 are exact)
    int rc = q4_idx_update_k_cache(ctx, weights_addrs, lw, sl, state_addr, x_in_addr, buf_c_addr,
                                   attn_idx, T, seq_id, kv_slot_base, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    // 2. QG (2048 -> 8192) -> buf_a; K (2048 -> 512) -> buf_b; V (2048 -> 512) -> buf_b + T*512*2
    const uint64_t k_in_addr = buf_b_addr;
    const uint64_t v_in_addr = buf_b_addr + (uint64_t) T * Q4_ATTN_KV_DIM * sizeof(__fp16);

    rc = q4_linear_desc_sharded(ctx, weights_addrs, &lw->attn_wq, x_in_addr, buf_a_addr, T, false, use_fp16_hmx,
                                comm_addr, comm_slot_bytes, n_npu, rank, comm_seq);
    if (rc != HTP_STATUS_OK) return rc;
    rc = q4_linear_desc(ctx, weights_addrs, &lw->attn_wk, x_in_addr, k_in_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;
    rc = q4_linear_desc(ctx, weights_addrs, &lw->attn_wv, x_in_addr, v_in_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    // 3. Q/K RMSNorm + partial NeoX RoPE + Planar Q8_0 KV write + split Q (buf_c) & Gate (buf_a + T*8192*2)
    const uint64_t q_out_addr    = buf_c_addr;
    const uint64_t gate_out_addr = buf_a_addr + (uint64_t) T * Q4_ATTN_QG_DIM * sizeof(__fp16);

    const uint64_t k_cache_base  = state_addr + sl->k_base_off  + (uint64_t) attn_idx * sl->kv_layer_bytes  + (uint64_t) seq_id * sl->kv_seq_bytes;
    const uint64_t v_cache_base  = state_addr + sl->v_base_off  + (uint64_t) attn_idx * sl->kv_layer_bytes  + (uint64_t) seq_id * sl->kv_seq_bytes;
    const uint64_t kd_cache_base = state_addr + sl->kd_base_off + (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes;
    const uint64_t vd_cache_base = state_addr + sl->vd_base_off + (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes;

    dma_queue * dq = ctx->dma[0];
    float *     vtcm_qn = (float *) ctx->vtcm_base;
    float *     vtcm_kn = vtcm_qn + Q4_ATTN_HEAD_DIM;
    dma_sync_read(dq, vtcm_qn, weights_addrs[lw->attn_q_norm.slab_idx] + lw->attn_q_norm.off, Q4_ATTN_HEAD_DIM * sizeof(float));
    dma_sync_read(dq, vtcm_kn, weights_addrs[lw->attn_k_norm.slab_idx] + lw->attn_k_norm.off, Q4_ATTN_HEAD_DIM * sizeof(float));

    const size_t hdr_bytes = hex_align_up(2u * Q4_ATTN_HEAD_DIM * sizeof(float), 128u);
    q4_attn_prep_ctx pst = {
        .vtcm_q_norm   = vtcm_qn,
        .vtcm_k_norm   = vtcm_kn,
        .vtcm_pos      = pos_arr,
        .vtcm_work     = ctx->vtcm_base + hdr_bytes,
        .sl            = sl,
        .qg_addr       = buf_a_addr,
        .k_in_addr     = k_in_addr,
        .v_in_addr     = v_in_addr,
        .q_out_addr    = q_out_addr,
        .gate_out_addr = gate_out_addr,
        .k_cache_base  = k_cache_base,
        .v_cache_base  = v_cache_base,
        .kd_cache_base = kd_cache_base,
        .vd_cache_base = vd_cache_base,
        .T             = T,
        .kv_slot_base  = kv_slot_base,
    };
    q4_spmd_dispatch(ctx->spmd, ops->prep_full_worker, &pst, hex_smin(Q4_N_WORKERS, T));

    // 4. FlashAttention (output into buf_b_addr [T, 4096] FP16)
    const bool use_sparse = (kv_len > Q4_IDX_TOP_K) && (lw->idx_q_proj.size > 0u) && (sl->idx_pool_seq_bytes > 0u);

    if (T > 4u && kq_mask_addr != 0u && ctx->hmx_enabled) {
        if (use_sparse) {
            const uint32_t n_q_padded = (uint32_t) hex_align_up(T, Q4_KQ_MASK_PAD);
            if (!q4_idx_build_sparse_kq_mask_hmx(ctx, weights_addrs, lw, sl, state_addr, x_in_addr, buf_a_addr,
                                                 pos_arr, kv_pos_arr, kq_mask_addr,
                                                 attn_idx, T, n_q_padded, seq_id, kv_len, n_kv_padded, use_fp16_hmx)) {
                uint32_t * top_pools_ddr = (uint32_t *) ctx->ddr_spad_base;
                rc = q4_idx_select_top_pools(ctx, weights_addrs, lw, sl, state_addr, x_in_addr, buf_a_addr,
                                             pos_arr, top_pools_ddr, attn_idx, T, seq_id, kv_len, use_fp16_hmx);
                if (rc != HTP_STATUS_OK) return rc;
                rc = q4_build_sparse_kq_mask(ctx, pos_arr, kv_pos_arr, top_pools_ddr, kq_mask_addr,
                                             T, n_q_padded, kv_len, n_kv_padded);
                if (rc != HTP_STATUS_OK) return rc;
            }
        }

        // HMX FlashAttention fast-path (dense or sparse-masked, GQA=8)
        rc = q35_stage_attn_fa_prefill(
            ctx,
            q_out_addr,
            k_cache_base,
            v_cache_base,
            kd_cache_base,
            vd_cache_base,
            kq_mask_addr,
            buf_b_addr,
            T,
            n_kv_padded,
            (uint32_t) sl->kv_slot_bytes,
            (uint32_t) sl->kv_head_bytes,
            (uint32_t) sl->kvd_slot_bytes,
            (uint32_t) sl->kvd_head_bytes,
            ops->kv_is_q8,
            Q4_ATTN_SCALE);
        if (rc != HTP_STATUS_OK) {
            return rc;
        }

        // Apply fused output sigmoid gate
        q4_attn_gate_ctx gst = {
            .fa_out_addr = buf_b_addr,
            .gate_addr   = gate_out_addr,
            .vtcm_work   = ctx->vtcm_base,
            .T           = T,
        };
        q4_spmd_dispatch(ctx->spmd, q4_attn_gate_worker, &gst, hex_smin(Q4_N_WORKERS, T));
    } else {
        // Decode dense path (T <= 4) OR Sparse Top-2048 path (kv_len > 2048)
        uint32_t * top_pools_ddr = NULL;
        if (use_sparse) {
            top_pools_ddr = (uint32_t *) ctx->ddr_spad_base;
            rc = q4_idx_select_top_pools(ctx, weights_addrs, lw, sl, state_addr, x_in_addr, buf_a_addr,
                                         pos_arr, top_pools_ddr, attn_idx, T, seq_id, kv_len, use_fp16_hmx);
            if (rc != HTP_STATUS_OK) return rc;
        }

        size_t ddr_off = use_sparse ? hex_align_up((size_t) T * Q4_IDX_TOP_POOLS * sizeof(uint32_t), 128u) : 0u;
        const int32_t * ddr_kvp = kv_pos_arr;
        if (ddr_kvp == NULL) {
            int32_t * seq_kvp = (int32_t *) (ctx->ddr_spad_base + ddr_off);
            for (uint32_t s = 0u; s < kv_len; ++s) {
                seq_kvp[s] = (int32_t) s;
            }
            ddr_kvp  = seq_kvp;
            ddr_off += hex_align_up((size_t) kv_len * sizeof(int32_t), 128u);
        }

        uint32_t * ddr_sorted_pools = (uint32_t *) (ctx->ddr_spad_base + ddr_off);
        ddr_off += hex_align_up((size_t) Q4_FA_MAX_POOLS_BATCH * sizeof(uint32_t), 128u);

        uint8_t * ddr_sorted_masks = ctx->ddr_spad_base + ddr_off;
        ddr_off += hex_align_up((size_t) Q4_FA_MAX_POOLS_BATCH * sizeof(uint8_t), 128u);

        const uint32_t n_pools_avail = kv_len / Q4_IDX_KPOOL;
        uint8_t *      ddr_mask_work = ctx->ddr_spad_base + ddr_off;

        size_t                off           = 0u;
        q4_fa_split_partial * vtcm_partials = (q4_fa_split_partial *) (ctx->vtcm_base + off);
        const uint32_t        max_tb        = hex_smin(T, Q4_FA_MAX_BATCH);
        off += hex_align_up((size_t) max_tb * Q4_ATTN_N_HEAD_KV * Q4_FA_SPLIT_K * sizeof(q4_fa_split_partial), 128u);
        uint8_t *             vtcm_work     = ctx->vtcm_base + off;

        for (uint32_t t0 = 0u; t0 < T; t0 += Q4_FA_MAX_BATCH) {
            const uint32_t tb       = hex_smin(Q4_FA_MAX_BATCH, T - t0);
            uint32_t       n_sorted = 0u;
            if (use_sparse && top_pools_ddr != NULL) {
                n_sorted = q4_sort_dedup_pools_batch(
                    top_pools_ddr + (size_t) t0 * Q4_IDX_TOP_POOLS,
                    tb, n_pools_avail, pos_arr + t0, ddr_mask_work,
                    ddr_sorted_pools, ddr_sorted_masks);
            }

            q4_attn_fa_q8_split_ctx fst = {
                .sl                = sl,
                .vtcm_kv_pos       = ddr_kvp,
                .vtcm_sorted_pools = use_sparse ? ddr_sorted_pools : NULL,
                .vtcm_sorted_masks = use_sparse ? ddr_sorted_masks : NULL,
                .vtcm_partials     = vtcm_partials,
                .vtcm_work         = vtcm_work,
                .q_addr            = q_out_addr,
                .gate_addr         = gate_out_addr,
                .dst_addr          = buf_b_addr,
                .k_cache_base      = k_cache_base,
                .v_cache_base      = v_cache_base,
                .kd_cache_base     = kd_cache_base,
                .vd_cache_base     = vd_cache_base,
                .tok_base          = t0,
                .T_batch           = tb,
                .kv_len            = kv_len,
                .n_sorted_pools    = n_sorted,
                .is_sparse         = use_sparse,
            };
            for (uint32_t i = 0u; i < tb; ++i) {
                fst.q_pos[i] = pos_arr[t0 + i];
            }
            q4_spmd_dispatch(ctx->spmd,
                             use_sparse ? ops->fa_sparse_split_worker : ops->fa_dense_split_worker,
                             &fst, Q4_ATTN_N_HEAD_KV * Q4_FA_SPLIT_K);
            q4_spmd_dispatch(ctx->spmd, q4_attn_fa_q8_merge_worker, &fst, Q4_N_WORKERS);
        }
    }

    // 5. attn_wo (4096 -> 2048) -> x_in_addr, then hc_combine into res_hc
    rc = q4_linear_desc_sharded(ctx, weights_addrs, &lw->attn_wo, buf_b_addr, x_in_addr, T, false, use_fp16_hmx,
                                comm_addr, comm_slot_bytes, n_npu, rank, comm_seq);
    if (rc != HTP_STATUS_OK) {
        return rc;
    }

    return q4_hc_combine(ctx, x_in_addr, inj_addr, res_hc_addr, T);
}

int q4_attn_kv_only(
        struct htp_context *     ctx,
        const uint64_t *         weights_addrs,
        const q4_layer_weights * lw,
        const q4_state_layout *  sl,
        const q4_attn_ops *      ops,
        uint64_t                 state_addr,
        uint64_t                 x_in_addr,
        uint64_t                 buf_b_addr,
        uint64_t                 buf_c_addr,
        const int32_t *          pos_arr,
        uint32_t                 attn_idx,
        uint32_t                 T,
        uint32_t                 seq_id,
        uint32_t                 kv_slot_base,
        bool                     use_fp16_hmx) {
    if (T == 0u) {
        return HTP_STATUS_OK;
    }

    int rc = q4_idx_update_k_cache(ctx, weights_addrs, lw, sl, state_addr, x_in_addr, buf_c_addr,
                                   attn_idx, T, seq_id, kv_slot_base, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    const uint64_t k_in_addr = buf_b_addr;
    const uint64_t v_in_addr = buf_b_addr + (uint64_t) T * Q4_ATTN_KV_DIM * sizeof(__fp16);

    rc = q4_linear_desc(ctx, weights_addrs, &lw->attn_wk, x_in_addr, k_in_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;
    rc = q4_linear_desc(ctx, weights_addrs, &lw->attn_wv, x_in_addr, v_in_addr, T, false, use_fp16_hmx);
    if (rc != HTP_STATUS_OK) return rc;

    const uint64_t k_cache_base  = state_addr + sl->k_base_off  + (uint64_t) attn_idx * sl->kv_layer_bytes  + (uint64_t) seq_id * sl->kv_seq_bytes;
    const uint64_t v_cache_base  = state_addr + sl->v_base_off  + (uint64_t) attn_idx * sl->kv_layer_bytes  + (uint64_t) seq_id * sl->kv_seq_bytes;
    const uint64_t kd_cache_base = state_addr + sl->kd_base_off + (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes;
    const uint64_t vd_cache_base = state_addr + sl->vd_base_off + (uint64_t) attn_idx * sl->kvd_layer_bytes + (uint64_t) seq_id * sl->kvd_seq_bytes;

    dma_queue * dq      = ctx->dma[0];
    float *     vtcm_kn = (float *) ctx->vtcm_base;
    dma_sync_read(dq, vtcm_kn, weights_addrs[lw->attn_k_norm.slab_idx] + lw->attn_k_norm.off, Q4_ATTN_HEAD_DIM * sizeof(float));

    const size_t hdr_bytes = hex_align_up(Q4_ATTN_HEAD_DIM * sizeof(float), 128u);
    q4_attn_prep_ctx pst = {
        .vtcm_q_norm   = NULL,
        .vtcm_k_norm   = vtcm_kn,
        .vtcm_pos      = pos_arr,
        .vtcm_work     = ctx->vtcm_base + hdr_bytes,
        .sl            = sl,
        .qg_addr       = 0u,
        .k_in_addr     = k_in_addr,
        .v_in_addr     = v_in_addr,
        .q_out_addr    = 0u,
        .gate_out_addr = 0u,
        .k_cache_base  = k_cache_base,
        .v_cache_base  = v_cache_base,
        .kd_cache_base = kd_cache_base,
        .vd_cache_base = vd_cache_base,
        .T             = T,
        .kv_slot_base  = kv_slot_base,
    };
    q4_spmd_dispatch(ctx->spmd, ops->prep_kv_only_worker, &pst, hex_smin(Q4_N_WORKERS, T));
    return HTP_STATUS_OK;
}

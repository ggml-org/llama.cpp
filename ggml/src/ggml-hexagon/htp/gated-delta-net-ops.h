#ifndef HTP_GATED_DELTA_NET_OPS_H
#define HTP_GATED_DELTA_NET_OPS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#define HTP_GDN_MAX_SV     128
#define HTP_GDN_CHUNK_SIZE 64
#define HTP_GDN_MIN_TOKENS 8
#define HTP_GDN_TOKEN_TILE 16

#ifndef HMX_FP16_TILE_SIZE
#define HMX_FP16_TILE_SIZE 2048
#endif

enum htp_gdn_kernel_type {
    HTP_GDN_KERNEL_HVX_RECURRENT = 0,
    HTP_GDN_KERNEL_HMX_CHUNKED   = 1,
};

#define HTP_GDN_HMX_FLAG_PAD_BANKS      (1u << 0)
#define HTP_GDN_HMX_FLAG_SEPARATE_ALIAS (1u << 1)

struct htp_gdn_kernel_params {
    uint8_t  kernel_type;
    uint8_t  hmx_flags;
    uint16_t chunk_size;
    uint16_t n_chunks;
    uint8_t  n_heads_group;
    uint8_t  n_groups;

    uint32_t n_hvx;
    uint32_t S_v;
    uint32_t H;
    uint32_t n_tokens;
    uint32_t n_seqs;
    uint32_t K;

    uint32_t total_rows;
    uint32_t kda;
    uint32_t vtcm_size;
    uint32_t state_seq_stride;
    uint32_t state_size_per_snap;

    float    scale;

    struct fastdiv_values div_H;
    struct fastdiv_values div_q1;
    struct fastdiv_values div_k1;
    struct fastdiv_values div_rq3;
    struct fastdiv_values div_rk3;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_gdn_kernel_params) <= 128, "htp_gdn_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_gdn_kernel_params) <= 128, "htp_gdn_kernel_params is too large for kernel_params blob");
#endif

struct htp_gdn_vtcm_layout {
    size_t state_aligned;
    size_t scratch_bytes;
    size_t tile_vec_bytes;
    size_t tile_scalar_bytes;
    size_t spad_stride;
    size_t off_scratch;
    size_t off_spad;
    size_t bytes_per_hvx;
    size_t off_state;
    size_t total_bytes;
};

static inline void htp_gdn_vtcm_layout_build(
    struct htp_gdn_vtcm_layout * L,
    uint32_t S_v,
    uint32_t n_hvx
) {
    const size_t state_bytes  = (size_t) S_v * S_v * sizeof(float);
    const size_t vec_aligned  = hex_round_up((size_t) S_v * sizeof(float), 128);
    L->state_aligned          = hex_round_up(state_bytes, 128);
    L->scratch_bytes          = 24 * 128;
    L->tile_vec_bytes         = HTP_GDN_TOKEN_TILE * vec_aligned;
    L->tile_scalar_bytes      = hex_round_up(HTP_GDN_TOKEN_TILE * sizeof(float), 128);
    L->spad_stride            = 5 * L->tile_vec_bytes + L->tile_scalar_bytes;
    L->off_scratch            = 2 * L->state_aligned;
    L->off_spad               = L->off_scratch + L->scratch_bytes;
    L->bytes_per_hvx          = L->off_spad + 2 * L->spad_stride + 128;
    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_state, L->bytes_per_hvx * n_hvx);
    L->total_bytes = off;
}

struct htp_gdn_hmx_vtcm_layout {
    size_t off_s_state;
    size_t off_s_col_tiles;
    size_t off_s_update_tiles;

    size_t off_q_buf[2];
    size_t off_k_buf[2];
    size_t off_v_buf[2];
    size_t off_o_buf[2];
    size_t off_k_f16;
    size_t off_g_f32;
    size_t off_b_f32;
    size_t off_g_raw[2][2];
    size_t off_b_raw[2][2];

    size_t off_k_row_tiles;
    size_t off_k_prime_row_tiles;
    size_t off_k_col_tiles;
    size_t off_k_col_tiles_64x128[2];
    size_t off_q_row_tiles;
    size_t off_q_prime_row_tiles;
    size_t off_v_inter_tiles;
    size_t off_o_inter_tiles;
    size_t off_o_intra_tiles;
    size_t off_d_row_tiles;

    size_t off_kk_tiles;
    size_t off_qk_tiles;
    size_t off_inv_row_tiles;
    size_t off_a_row_tiles;

    size_t off_gamma;
    size_t off_lambda_init[2];
    size_t off_decay_a;

    size_t off_hvx_scratch;
    size_t off_scales_1;

    size_t state_f32_bytes;
    size_t state_tiles_bytes;
    size_t q_buf_bytes;
    size_t k_buf_bytes;
    size_t v_buf_bytes;
    size_t o_buf_bytes;
    size_t act_f16_bytes;
    size_t dma_scalar_bytes;
    size_t tile_64xSv_bytes;
    size_t tile_64x64_bytes;
    size_t decay_bytes;
    size_t hvx_scratch_bytes;
    size_t hmx_group_pad;
    size_t total_bytes;
    bool   need_k_f16;
    bool   separate_aliases;
};

static inline void htp_gdn_hmx_vtcm_layout_build(
    struct htp_gdn_hmx_vtcm_layout * L,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t n_group_heads,
    uint32_t n_groups,
    size_t   q_elem_sz,
    size_t   k_elem_sz,
    size_t   v_elem_sz,
    size_t   o_elem_sz,
    bool     pad_hmx_banks,
    bool     separate_aliases
) {
    memset(L, 0, sizeof(*L));
    L->need_k_f16       = (k_elem_sz == sizeof(float));
    L->separate_aliases = separate_aliases;

    const size_t total_h        = (size_t) n_group_heads * n_groups;
    const size_t n_sv_tiles     = S_v >> 5;
    // Odd vector strides for HVX buffers and odd tile strides for HMX buffers eliminate VTCM bank aliasing
    const size_t hmx_pad        = pad_hmx_banks ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t hmx_group_pad  = (pad_hmx_banks && n_groups >= 2u) ? (size_t) HMX_FP16_TILE_SIZE : 0u;
    const size_t state_f32_sz   = hex_round_up(S_v * S_v * sizeof(float), 128) + 128u;
    const size_t state_tiles_sz = n_sv_tiles * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t q_buf_sz       = hex_round_up(chunk_size * S_v * q_elem_sz, 128) + 128u;
    const size_t k_buf_sz       = hex_round_up(chunk_size * S_v * k_elem_sz, 128) + 128u;
    const size_t v_buf_sz       = hex_round_up(chunk_size * S_v * v_elem_sz, 128) + 128u;
    const size_t o_buf_sz       = hex_round_up(chunk_size * S_v * o_elem_sz, 128) + 128u;
    const size_t act_f16_sz     = hex_round_up(chunk_size * S_v * sizeof(uint16_t), 128) + 128u;
    const size_t dma_scalar_sz  = hex_round_up(chunk_size * sizeof(float), 128) + 128u;
    const size_t tile_64xSv_sz  = 2u * n_sv_tiles * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t tile_64x64_sz  = 4u * HMX_FP16_TILE_SIZE + hmx_pad;
    const size_t decay_sz       = 64u * 64u * sizeof(uint16_t) + 128u;
    const size_t hvx_scratch_sz = 64u * 128u + hmx_pad;
    const size_t raw_gb_sz      = hex_round_up((size_t) (n_group_heads + 1u) * chunk_size * sizeof(float), 128);

    L->state_f32_bytes   = state_f32_sz;
    L->state_tiles_bytes = state_tiles_sz;
    L->q_buf_bytes       = q_buf_sz;
    L->k_buf_bytes       = k_buf_sz;
    L->v_buf_bytes       = v_buf_sz;
    L->o_buf_bytes       = o_buf_sz;
    L->act_f16_bytes     = act_f16_sz;
    L->dma_scalar_bytes  = dma_scalar_sz;
    L->tile_64xSv_bytes  = tile_64xSv_sz;
    L->tile_64x64_bytes  = tile_64x64_sz;
    L->decay_bytes       = decay_sz;
    L->hvx_scratch_bytes = hvx_scratch_sz;
    L->hmx_group_pad     = hmx_group_pad;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_s_state,        total_h * state_f32_sz);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_col_tiles,    total_h * state_tiles_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_update_tiles, total_h * state_tiles_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_q_buf[0], total_h * q_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_q_buf[1], total_h * q_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_buf[0], total_h * k_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_buf[1], total_h * k_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_buf[0], total_h * v_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_buf[1], total_h * v_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_buf[0], total_h * o_buf_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_buf[1], total_h * o_buf_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_f16, total_h * act_f16_sz, L->need_k_f16);
    VTCM_LAYOUT_ALLOC(off, off_g_f32,    total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_f32,    total_h * dma_scalar_sz);

    for (uint32_t g = 0u; g < 2u; ++g) {
        const bool alloc_g = (g < n_groups);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_g_raw[g][1], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][0], raw_gb_sz, alloc_g);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_b_raw[g][1], raw_gb_sz, alloc_g);
    }

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_k_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[0], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[1], total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_q_prime_row_tiles,     total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_v_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_o_inter_tiles,         total_h * tile_64xSv_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_o_intra_tiles, total_h * tile_64xSv_sz + hmx_group_pad, separate_aliases);
    VTCM_LAYOUT_ALLOC(off, off_d_row_tiles,           total_h * tile_64xSv_sz + hmx_group_pad);

    VTCM_LAYOUT_ALLOC(off, off_kk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_qk_tiles,      total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC(off, off_inv_row_tiles, total_h * tile_64x64_sz + hmx_group_pad);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_a_row_tiles, total_h * tile_64x64_sz + hmx_group_pad, separate_aliases);

    VTCM_LAYOUT_ALLOC(off, off_gamma,          total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[0], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[1], total_h * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_decay_a,        total_h * decay_sz);

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_hvx_scratch, total_h * hvx_scratch_sz + hmx_group_pad);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_scales_1, HMX_FP16_TILE_SIZE);

    L->total_bytes = off;
}

static inline bool htp_gdn_hmx_solve_layout(
    struct htp_gdn_hmx_vtcm_layout * layout_out,
    uint32_t   S_v,
    uint32_t   chunk_size,
    uint32_t   max_heads_in_batch,
    size_t     q_elem_sz,
    size_t     k_elem_sz,
    size_t     v_elem_sz,
    size_t     o_elem_sz,
    size_t     vtcm_budget,
    uint32_t   n_hvx,
    uint32_t * group_size_out,
    uint32_t * n_groups_out,
    uint8_t *  hmx_flags_out
) {
    static const uint32_t candidates[] = { 8u, 6u, 4u, 2u, 1u };

    // Prefer 2-group ping-pong when at least 2 heads exist, with HMX bank padding when it fits
    for (uint32_t ng = (max_heads_in_batch >= 2u) ? 2u : 1u; ng >= 1u; --ng) {
        uint32_t max_g = 8u;
        if (max_g > n_hvx) {
            max_g = n_hvx;
        }
        if (max_g > max_heads_in_batch / ng) {
            max_g = max_heads_in_batch / ng;
        }
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
            const uint32_t gs = candidates[i];
            if (gs > max_g) {
                continue;
            }
            const bool want_sep = (n_hvx >= 2u * gs);
            for (int sep = want_sep ? 1 : 0; sep >= 0; --sep) {
                for (int pad = 1; pad >= 0; --pad) {
                    struct htp_gdn_hmx_vtcm_layout L;
                    htp_gdn_hmx_vtcm_layout_build(&L, S_v, chunk_size, gs, ng,
                                                  q_elem_sz, k_elem_sz, v_elem_sz, o_elem_sz,
                                                  pad != 0, sep != 0);
                    if (L.total_bytes <= vtcm_budget) {
                        *layout_out     = L;
                        *group_size_out = gs;
                        *n_groups_out   = ng;
                        *hmx_flags_out  = (uint8_t) ((pad ? HTP_GDN_HMX_FLAG_PAD_BANKS : 0u) |
                                                     (sep ? HTP_GDN_HMX_FLAG_SEPARATE_ALIAS : 0u));
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

#endif // HTP_GATED_DELTA_NET_OPS_H

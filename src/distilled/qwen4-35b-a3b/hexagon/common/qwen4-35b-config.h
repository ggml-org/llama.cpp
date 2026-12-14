#ifndef QWEN4_35B_CONFIG_H
#define QWEN4_35B_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Qwen4-35B-A3B (arch=qwen4exp) architecture constants
#define Q4_MAX_LAYER            40u
#define Q4_MAX_EXP_LAYER        (Q4_MAX_LAYER + 1u) // blk.0..39 + optional blk.40 MTP
#define Q4_N_LAYER              40u
#define Q4_N_EMBD               2048u
#define Q4_N_VOCAB              248320u

#define Q4_N_WORKERS            8u
#define Q4_N_HVX                8u
#define Q4_VTCM_SIZE            (8u * 1024u * 1024u)

#define Q4_FULL_ATTN_INTERVAL   4u
#define Q4_N_ATTN_LAYERS        10u
#define Q4_N_GDN_LAYERS         30u

#define Q4_RMS_EPS              1e-6f
#define Q4_ROPE_FREQ_BASE       10000000.0f

// Hyper-Connections (HC)
#define Q4_HC_MULT              4u
#define Q4_HC_DIM               8192u
#define Q4_HC_LR                256u
#define Q4_HC_DOWN_INJ_DIM      260u

// MoE (256 experts, top-8 active, ff=512 + 1 shared expert ff=512)
#define Q4_N_EXPERT             256u
#define Q4_N_EXPERT_USED        8u
#define Q4_N_FF_EXP             512u
#define Q4_N_FF_SHEXP           512u
#define Q4_MAX_UNIQUE_EXPS      64u

// Full Attention (every 4th layer: 3, 7, ..., 39)
#define Q4_ATTN_N_HEAD          16u
#define Q4_ATTN_N_HEAD_KV       2u
#define Q4_ATTN_HEAD_DIM        256u
#define Q4_ATTN_GQA_RATIO       8u
#define Q4_ATTN_N_ROT           64u
#define Q4_ATTN_Q_DIM           4096u
#define Q4_ATTN_QG_DIM          8192u
#define Q4_ATTN_KV_DIM          512u
#define Q4_ATTN_SCALE           0.0625f
#define Q4_KQ_MASK_PAD          64u

// Sparse Indexer (QSA)
#define Q4_IDX_N_HEAD           4u
#define Q4_IDX_HEAD_DIM         128u
#define Q4_IDX_Q_DIM            512u
#define Q4_IDX_TOP_K            2048u
#define Q4_IDX_KPOOL            4u
#define Q4_IDX_TOP_POOLS        512u
#define Q4_IDX_SCALE            0.08838834764831845f

// Gated DeltaNet (30 layers)
#define Q4_GDN_K_HEADS          16u
#define Q4_GDN_V_HEADS          32u
#define Q4_GDN_HEAD_DIM         128u
#define Q4_GDN_D_CONV           4u
#define Q4_GDN_CONV_HIST        3u
#define Q4_GDN_K_DIM            2048u
#define Q4_GDN_D_INNER          4096u
#define Q4_GDN_CONV_CH          8192u
#define Q4_GDN_QKVZ_DIM         12288u
#define Q4_GDN_BA_DIM           64u
#define Q4_GDN_SCALE            0.08838834764831845f
#define Q4_GDN_SNAP_SLOTS       4u

// PLE (blk.1)
#define Q4_PLE_LAYER            1u
#define Q4_PLE_N_HEADS          16u
#define Q4_PLE_HEAD_DIM         128u
#define Q4_PLE_EMB_DIM          2048u
#define Q4_PLE_NGRAM_SIZE       3u
#define Q4_PLE_CONV_KERNEL      4u
#define Q4_PLE_CONV_HIST        9u

#define Q4_MAX_UBATCH           2048u
#define Q4_MAX_SEQS             16u
#define Q4_ARENA_ALIGN_2MB      (2u * 1024u * 1024u)
#define Q4_ODIRECT_ALIGN        4096u
#define Q4_LAYOUT_TAG           "htp-v1"

static inline uint64_t q4_align_up64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline size_t q4_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline bool q4_is_gdn_layer(uint32_t il) {
    return ((il + 1u) % Q4_FULL_ATTN_INTERVAL) != 0u;
}

static inline uint32_t q4_attn_ord(uint32_t il) {
    return il / Q4_FULL_ATTN_INTERVAL;
}

static inline uint32_t q4_gdn_ord(uint32_t il) {
    return il - (il / Q4_FULL_ATTN_INTERVAL);
}

enum htp_status {
    HTP_STATUS_OK             = 1,
    HTP_STATUS_INTERNAL_ERR   = 2,
    HTP_STATUS_NO_SUPPORT     = 3,
    HTP_STATUS_INVAL_PARAMS   = 4,
    HTP_STATUS_VTCM_TOO_SMALL = 5,
};

enum htp_data_type {
    HTP_TYPE_F32    = 0,
    HTP_TYPE_F16    = 1,
    HTP_TYPE_Q4_0   = 2,
    HTP_TYPE_Q8_0   = 8,
    HTP_TYPE_Q6_K   = 14,
    HTP_TYPE_IQ4_NL = 20,
    HTP_TYPE_I32    = 26,
    HTP_TYPE_I64    = 27,
    HTP_TYPE_BF16   = 30,

    HTP_TYPE_INVALID
};

#define HTP_MAX_NTHREADS       10
#define HTP_MAX_NHVX           8

enum q4_buf_flags {
    Q4_BUF_WEIGHT = (1u << 0),
    Q4_BUF_TILED  = (1u << 1),
};

enum htp_power_mode {
    HTP_POWER_MODE_LOW_POWER_SAVER            = 0,
    HTP_POWER_MODE_POWER_SAVER                = 1,
    HTP_POWER_MODE_HIGH_POWER_SAVER           = 2,
    HTP_POWER_MODE_LOW_BALANCED               = 3,
    HTP_POWER_MODE_BALANCED                   = 4,
    HTP_POWER_MODE_HIGH_PERFORMANCE           = 5,
    HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE = 6,
    HTP_POWER_MODE_BURST                      = 7,
    HTP_POWER_MODE_COUNT
};

// 32x32 tiled weight sizes (128B padded for DMA)
#define Q4_TILE_N_COLS       32u
#define Q4_TILE_N_ROWS       32u
#define Q4_TILE_SIZE_F16     2048u
#define Q4_TILE_SIZE_Q4_0    576u
#define Q4_TILE_SIZE_IQ4_NL  576u
#define Q4_TILE_SIZE_Q8_0    1088u
#define Q4_TILE_SIZE_Q6_K    896u

static inline uint32_t q4_type_get_tile_size(int type) {
    switch (type) {
        case HTP_TYPE_Q4_0:   return Q4_TILE_SIZE_Q4_0;
        case HTP_TYPE_IQ4_NL: return Q4_TILE_SIZE_IQ4_NL;
        case HTP_TYPE_Q8_0:   return Q4_TILE_SIZE_Q8_0;
        case HTP_TYPE_Q6_K:   return Q4_TILE_SIZE_Q6_K;
        case HTP_TYPE_F16:    return Q4_TILE_SIZE_F16;
        default:              return 0u;
    }
}

static inline uint32_t q4_type_get_tile_k(int type) {
    (void) type;
    return 32u;
}

static inline uint32_t q4_type_get_tile_k_shift(int type) {
    (void) type;
    return 5u;
}

static inline uint32_t q4_type_get_tile_padded_size(int type) {
    return (q4_type_get_tile_size(type) + 127u) & ~127u;
}

static inline uint32_t q4_type_tiled_matrix_bytes(int type, uint32_t ne0, uint32_t ne1) {
    const uint32_t tsz = q4_type_get_tile_size(type);
    if (tsz == 0u || (ne0 & 31u) != 0u) {
        return 0u;
    }
    const uint32_t n_k_tiles   = ne0 >> 5;
    const uint32_t n_row_tiles = (ne1 + 31u) >> 5;
    return n_row_tiles * n_k_tiles * tsz;
}

#ifdef __cplusplus
}
#endif

#endif

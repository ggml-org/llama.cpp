#ifndef QWEN35_4B_CONFIG_H
#define QWEN35_4B_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q35_N_LAYER             32u
#define Q35_N_EMBD              2560u
#define Q35_N_FF                9216u
#define Q35_N_VOCAB             248320u

#define Q35_N_WORKERS           8u
#define Q35_N_HVX               8u
#define Q35_VTCM_SIZE           (8u * 1024u * 1024u)

#define Q35_FULL_ATTN_INTERVAL  4u
#define Q35_N_ATTN_LAYERS       8u
#define Q35_N_GDN_LAYERS        24u

#define Q35_RMS_EPS             1e-6f
#define Q35_ROPE_FREQ_BASE      10000000.0f

#define Q35_ATTN_N_HEAD         16u
#define Q35_ATTN_N_HEAD_KV      4u
#define Q35_ATTN_HEAD_DIM       256u
#define Q35_ATTN_D_HEAD         256u
#define Q35_ATTN_GQA_RATIO      4u
#define Q35_ATTN_N_ROT          64u
#define Q35_ATTN_Q_DIM          4096u
#define Q35_ATTN_KV_DIM         1024u
#define Q35_ATTN_SCALE          0.0625f
#define Q35_KQ_MASK_PAD         64u

#define Q35_GDN_N_HEAD_K        16u
#define Q35_GDN_V_HEADS         32u
#define Q35_GDN_N_HEAD_V        32u
#define Q35_GDN_HEAD_DIM        128u
#define Q35_GDN_D_HEAD          128u
#define Q35_GDN_D_CONV          4u
#define Q35_GDN_CONV_KERNEL     4u
#define Q35_GDN_CONV_HIST       3u
#define Q35_GDN_CONV_CH         8192u
#define Q35_GDN_CONV_CHANNELS   8192u
#define Q35_GDN_D_INNER         4096u
#define Q35_GDN_SCALE           0.08838834764831845f

#define Q35_MAX_UBATCH          2048u
#define Q35_MAX_SEQS            16u
#define Q35_ARENA_ALIGN_2MB     (2u * 1024u * 1024u)

#define Q35_MAX_NPU               4u
#define Q35_COMM_FENCE_SLOT_BYTES 128u
#define Q35_COMM_DATA_OFF         4096u
#define Q35_COMM_SLOT_BYTES       32768u
#define Q35_COMM_ARENA_BYTES      (128u * 1024u)

static inline uint64_t q35_align_up64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline size_t q35_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline bool q35_is_gdn_layer(uint32_t il) {
    return ((il + 1u) % Q35_FULL_ATTN_INTERVAL) != 0u;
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
    HTP_TYPE_Q4_1   = 3,
    HTP_TYPE_Q8_0   = 8,
    HTP_TYPE_Q6_K   = 14,
    HTP_TYPE_I32    = 26,
    HTP_TYPE_I64    = 27,
    HTP_TYPE_BF16   = 30,

    HTP_TYPE_INVALID
};

#define HTP_MAX_NTHREADS       10
#define HTP_MAX_NHVX           8

enum q35_buf_flags {
    Q35_BUF_WEIGHT   = (1U << 0),
    Q35_BUF_TILED    = (1U << 1),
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

enum htp_trace_event_id {
    HTP_TRACE_EVT_DMA                 = 0,
    HTP_TRACE_EVT_L2FLUSH             = 1,
    HTP_TRACE_EVT_INIT                = 2,
    HTP_TRACE_EVT_BUFF                = 3,
    HTP_TRACE_EVT_FENCE               = 4,

    HTP_TRACE_EVT_HVX_COMP            = 20,
    HTP_TRACE_EVT_HVX_A_QUANT         = 21,
    HTP_TRACE_EVT_HVX_A_PREP          = 22,
    HTP_TRACE_EVT_HVX_W_DEQUANT       = 23,
    HTP_TRACE_EVT_HVX_W_PREP          = 24,
    HTP_TRACE_EVT_HVX_O_PROC          = 25,
    HTP_TRACE_EVT_HVX_FA_QK           = 26,
    HTP_TRACE_EVT_HVX_FA_SFM          = 27,
    HTP_TRACE_EVT_HVX_FA_Q_PREP       = 28,
    HTP_TRACE_EVT_HVX_FA_K_PREP       = 29,
    HTP_TRACE_EVT_HVX_FA_V_PREP       = 30,

    HTP_TRACE_EVT_HVX_GDN_PREP        = 31,
    HTP_TRACE_EVT_HVX_GDN_SOLVE       = 32,
    HTP_TRACE_EVT_HVX_GDN_V_PREP      = 33,
    HTP_TRACE_EVT_HVX_GDN_D_PREP      = 34,
    HTP_TRACE_EVT_HVX_GDN_OUT         = 35,
    HTP_TRACE_EVT_HVX_GDN_STATE       = 36,
    HTP_TRACE_EVT_HVX_GDN_REM         = 37,

    HTP_TRACE_EVT_HMX_COMP            = 40,
};

struct htp_trace_desc {
    uint32_t cycles;
    uint16_t id;
    uint16_t info;
};

#define Q35_TILE_N_COLS      32
#define Q35_TILE_N_ROWS      32
#define Q35_TILE_SIZE_F16    2048
#define Q35_TILE_SIZE_Q4_0   576
#define Q35_TILE_SIZE_Q4_1   640
#define Q35_TILE_SIZE_Q8_0   1088
#define Q35_TILE_SIZE_Q6_K   6720

static inline uint32_t q35_type_get_tile_size(int type) {
    switch (type) {
        case HTP_TYPE_Q4_0: return Q35_TILE_SIZE_Q4_0;
        case HTP_TYPE_Q4_1: return Q35_TILE_SIZE_Q4_1;
        case HTP_TYPE_Q8_0: return Q35_TILE_SIZE_Q8_0;
        case HTP_TYPE_Q6_K: return Q35_TILE_SIZE_Q6_K;
        case HTP_TYPE_F16:  return Q35_TILE_SIZE_F16;
        default:            return 0;
    }
}

static inline uint32_t q35_type_get_tile_k_shift(int type) {
    return (type == HTP_TYPE_Q6_K) ? 8u : 5u;
}

static inline uint32_t q35_type_get_tile_k(int type) {
    return (type == HTP_TYPE_Q6_K) ? 256u : 32u;
}

static inline uint32_t q35_type_get_tile_padded_size(int type) {
    return (q35_type_get_tile_size(type) + 127u) & ~127u;
}

#ifdef __cplusplus
}
#endif

#endif

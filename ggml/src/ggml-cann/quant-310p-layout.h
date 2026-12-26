#pragma once

#include <stdint.h>

constexpr int32_t cann_quant_group_size = 32;
constexpr int32_t cann_quant_tile_k = 1024;
constexpr int32_t cann_quant_tile_rows = 32;
constexpr int32_t cann_quant_tile_tokens = 4;
constexpr int32_t cann_quant_wo_cols = 64;
constexpr int32_t cann_quant_wo_q8_cols = 128;
constexpr int32_t cann_quant_wo_q8_wide_cols = 256;
constexpr int32_t cann_quant_wo_q8_rows = 128;
// L0B can hold 64 KiB of FP16 weights.
constexpr int32_t cann_quant_wo_weight_tile_elements = 32768;
constexpr int32_t cann_quant_wo_rows = 256;
constexpr int32_t cann_quant_wo_k = 256;
constexpr int32_t cann_quant_wo_decode_cache_k = 14336;
constexpr float cann_quant_wo_nz_scale = 4096.0f;
constexpr float cann_quant_cube_scale = 4096.0f;
constexpr int64_t cann_quant_cube_max_cols = 65504;
// The FP32 output DMA stride uses 16-bit counts of 32-byte blocks.
constexpr int64_t cann_quant_max_cols = 524288;

// Each device row holds packed quants followed by FP16 block scales.
struct cann_quant_row_layout {
    int64_t scale_offset;
    int64_t stride;
};

static inline cann_quant_row_layout cann_quant_layout(int64_t k, int32_t bits) {
    const int64_t scale_offset = ((bits == 4 ? k / 2 : k) + 31) & ~int64_t(31);
    const int64_t scale_bytes = k / cann_quant_group_size * 2;
    return { scale_offset, scale_offset + ((scale_bytes + 31) & ~int64_t(31)) };
}

static inline int64_t cann_quant_cube_cols(int64_t n) {
    // Large odd multiples of 256 can select a slow INT8 Cube tiling on 310P.
    return n >= 8192 && n <= cann_quant_cube_max_cols - 256 && n % 512 == 256 ? n + 256 : n;
}

static inline int64_t cann_quant_cube_tile_cols(int64_t n) {
    return n > cann_quant_cube_max_cols ? 32768 : n;
}

static inline int64_t cann_quant_cube_packed_cols(int64_t n) {
    const int64_t tail = (n - 1) % cann_quant_cube_tile_cols(n) + 1;
    return n - tail + cann_quant_cube_cols(tail);
}

struct cann_quant_tiling {
    int64_t k;
    int64_t n;
    int64_t batches;
    int64_t tokens;
    union {
        int64_t input_rows;
        int64_t output_row_stride;
    };
    int64_t weight_batches_2;
    int64_t input_batches_2;
    int64_t broadcast_2;
    int64_t broadcast_3;
    int64_t index_stride_1;
    int64_t index_stride_2;
    int64_t weight_stride;
    int64_t scale_offset;
    union {
        int32_t bits;
        int32_t rope_neox;
    };
    int32_t op;
    int32_t input_half;
    int32_t cube_cols;
    int32_t weight_only_channel;
    int32_t weight_tile;
};

static_assert(sizeof(cann_quant_tiling) <= 128, "tiling slot size");

enum {
    CANN_QUANT_GET_ROWS,
    CANN_QUANT_MUL_MAT,
    CANN_QUANT_MUL_MAT_ID,
    CANN_QUANT_CUBE_ACTIVATE,
    CANN_QUANT_CUBE_RESCALE,
    CANN_QUANT_WEIGHT_ONLY,
    CANN_QUANT_WEIGHT_ONLY_ACTIVATE,
    CANN_QUANT_WEIGHT_ONLY_DEQUANTIZE,
    CANN_QUANT_ROPE,
};

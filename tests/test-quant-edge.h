#pragma once

#include "ggml.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "../ggml/src/ggml-common.h"

#include <cstdint>
#include <cstring>

static const ggml_type k_quant_test_types[] = {
    GGML_TYPE_Q4_0,    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,    GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q4_1,    GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1,
    GGML_TYPE_Q6_K,    GGML_TYPE_Q3_K,    GGML_TYPE_IQ3_S,
    GGML_TYPE_Q2_K,    GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
};

static inline void set_scale_min_k4(int j, uint8_t sc, uint8_t m, uint8_t * scales) {
    if (j < 4) {
        scales[j]     = (scales[j]     & ~63) | (sc & 63);
        scales[j + 4] = (scales[j + 4] & ~63) | (m  & 63);
    } else {
        scales[j + 4] = (sc & 0xF) | ((m & 0xF) << 4);
        scales[j - 4] = (scales[j - 4] & 63) | ((sc >> 4) << 6);
        scales[j]     = (scales[j]     & 63) | ((m  >> 4) << 6);
    }
}

static inline void fill_kquant_edge_scales(
        int64_t row_or_block, bool include_extreme_const,
        uint8_t * scales, ggml_half * d, ggml_half * dmin) {
    const int64_t n_regimes = include_extreme_const ? 5 : 4;
    const int64_t regime    = row_or_block % n_regimes;
    if (regime == 0) {
        *d    = ggml_fp32_to_fp16(0.25f);
        *dmin = ggml_fp32_to_fp16(0.125f);
        for (int j = 0; j < 8; j++) {
            if (j % 2 == 0) {
                set_scale_min_k4(j, 0, 0, scales);
            } else {
                set_scale_min_k4(j, (uint8_t) (3 + j), (uint8_t) (2 + j), scales);
            }
        }
    } else if (regime == 1) {
        *d    = ggml_fp32_to_fp16(0.5f);
        *dmin = ggml_fp32_to_fp16(0.25f);
        for (int j = 0; j < 8; j++) {
            if (j % 2 == 0) {
                set_scale_min_k4(j, 0, 20, scales);
            } else {
                set_scale_min_k4(j, 5, 2, scales);
            }
        }
    } else if (regime == 2) {
        // FP16 offset overflow using normal FP16 scale: dm/scale = 81920 > 65504
        *d    = ggml_fp32_to_fp16(6.103515625e-5f);
        *dmin = ggml_fp32_to_fp16(0.5f);
        for (int j = 0; j < 8; j++) {
            set_scale_min_k4(j, 1, 10, scales);
        }
    } else if (regime == 3 && !include_extreme_const) {
        *d    = ggml_fp32_to_fp16(0.5f);
        *dmin = ggml_fp32_to_fp16(0.0f);
        for (int j = 0; j < 8; j++) {
            set_scale_min_k4(j, 6, 0, scales);
        }
    } else if (regime == 3) {
        *d    = ggml_fp32_to_fp16(0.0f);
        *dmin = ggml_fp32_to_fp16(2000.0f);
        for (int j = 0; j < 8; j++) {
            set_scale_min_k4(j, 0, 60, scales);
        }
    } else {
        *d    = ggml_fp32_to_fp16(0.0f);
        *dmin = ggml_fp32_to_fp16(1e-5f);
        for (int j = 0; j < 8; j++) {
            set_scale_min_k4(j, 0, 2, scales);
        }
    }
}

static inline void init_q4_k_edge_blocks(
        block_q4_K * blocks, int64_t n_blocks, int64_t blocks_per_row, bool include_extreme_const) {
    for (int64_t b = 0; b < n_blocks; b++) {
        memset(&blocks[b], 0, sizeof(block_q4_K));
        for (int l = 0; l < QK_K / 2; l++) {
            const uint8_t lo = (uint8_t) ((l * 3 + b) & 0xF);
            const uint8_t hi = (uint8_t) ((l * 5 + b + 1) & 0xF);
            blocks[b].qs[l] = (uint8_t) (lo | (hi << 4));
        }
        fill_kquant_edge_scales(b / blocks_per_row, include_extreme_const,
                                blocks[b].scales, &blocks[b].d, &blocks[b].dmin);
    }
}

static inline void init_q5_k_edge_blocks(
        block_q5_K * blocks, int64_t n_blocks, int64_t blocks_per_row, bool include_extreme_const) {
    for (int64_t b = 0; b < n_blocks; b++) {
        memset(&blocks[b], 0, sizeof(block_q5_K));
        for (int l = 0; l < QK_K / 2; l++) {
            const uint8_t lo = (uint8_t) ((l * 3 + b) & 0xF);
            const uint8_t hi = (uint8_t) ((l * 5 + b + 1) & 0xF);
            blocks[b].qs[l] = (uint8_t) (lo | (hi << 4));
        }
        for (int l = 0; l < QK_K / 8; l++) {
            blocks[b].qh[l] = (uint8_t) ((l * 17 + b) & 0xFF);
        }
        fill_kquant_edge_scales(b / blocks_per_row, include_extreme_const,
                                blocks[b].scales, &blocks[b].d, &blocks[b].dmin);
    }
}

static inline void fill_affine32_edge_dm(
        int64_t row_or_block, bool include_extreme_const, ggml_half * d, ggml_half * m) {
    const int64_t n_regimes = include_extreme_const ? 5 : 4;
    const int64_t regime    = row_or_block % n_regimes;
    if (regime == 0) {
        *d = ggml_fp32_to_fp16(0.0f);
        *m = ggml_fp32_to_fp16(0.0f);
    } else if (regime == 1) {
        *d = ggml_fp32_to_fp16(0.0f);
        *m = ggml_fp32_to_fp16(5.0f);
    } else if (regime == 2) {
        // FP16 offset overflow using normal FP16 scale: m/d = 81920 > 65504
        *d = ggml_fp32_to_fp16(6.103515625e-5f);
        *m = ggml_fp32_to_fp16(5.0f);
    } else if (regime == 3) {
        *d = ggml_fp32_to_fp16(0.25f);
        *m = ggml_fp32_to_fp16(-1.5f);
    } else {
        *d = ggml_fp32_to_fp16(0.0f);
        *m = ggml_fp32_to_fp16(1e-5f);
    }
}

static inline void init_q4_1_edge_blocks(
        block_q4_1 * blocks, int64_t n_blocks, int64_t blocks_per_row, bool include_extreme_const) {
    for (int64_t b = 0; b < n_blocks; b++) {
        memset(&blocks[b], 0, sizeof(block_q4_1));
        for (int l = 0; l < QK4_1 / 2; l++) {
            const uint8_t lo = (uint8_t) ((l * 3 + b) & 0xF);
            const uint8_t hi = (uint8_t) ((l * 5 + b + 1) & 0xF);
            blocks[b].qs[l] = (uint8_t) (lo | (hi << 4));
        }
        fill_affine32_edge_dm(b / blocks_per_row, include_extreme_const, &blocks[b].d, &blocks[b].m);
    }
}

static inline void init_q5_1_edge_blocks(
        block_q5_1 * blocks, int64_t n_blocks, int64_t blocks_per_row, bool include_extreme_const) {
    for (int64_t b = 0; b < n_blocks; b++) {
        memset(&blocks[b], 0, sizeof(block_q5_1));
        for (int l = 0; l < QK5_1 / 2; l++) {
            const uint8_t lo = (uint8_t) ((l * 3 + b) & 0xF);
            const uint8_t hi = (uint8_t) ((l * 5 + b + 1) & 0xF);
            blocks[b].qs[l] = (uint8_t) (lo | (hi << 4));
        }
        uint32_t qh = (uint32_t) (0xA5C3965Au ^ ((uint32_t) b * 0x01010101u));
        memcpy(blocks[b].qh, &qh, sizeof(qh));
        fill_affine32_edge_dm(b / blocks_per_row, include_extreme_const, &blocks[b].d, &blocks[b].m);
    }
}

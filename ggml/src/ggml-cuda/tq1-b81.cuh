#pragma once

#include "common.cuh"

// Internal shadow type: 64 seven-bit base-81 codes (4 trits each) plus fp16 scale.
#define GGML_CUDA_TYPE_TQ1_B81 ((ggml_type) 200)

struct block_tq1_b81 {
    uint8_t qs[56];
    ggml_half d;
};
static_assert(sizeof(block_tq1_b81) == 58, "wrong block_tq1_b81 size");

static __device__ uint32_t k_tq1_b81_lut[81] = {
    0xFFFFFFFFu, 0xFFFFFF00u, 0xFFFFFF01u, 0xFFFF00FFu, 0xFFFF0000u, 0xFFFF0001u,
    0xFFFF01FFu, 0xFFFF0100u, 0xFFFF0101u, 0xFF00FFFFu, 0xFF00FF00u, 0xFF00FF01u,
    0xFF0000FFu, 0xFF000000u, 0xFF000001u, 0xFF0001FFu, 0xFF000100u, 0xFF000101u,
    0xFF01FFFFu, 0xFF01FF00u, 0xFF01FF01u, 0xFF0100FFu, 0xFF010000u, 0xFF010001u,
    0xFF0101FFu, 0xFF010100u, 0xFF010101u, 0x00FFFFFFu, 0x00FFFF00u, 0x00FFFF01u,
    0x00FF00FFu, 0x00FF0000u, 0x00FF0001u, 0x00FF01FFu, 0x00FF0100u, 0x00FF0101u,
    0x0000FFFFu, 0x0000FF00u, 0x0000FF01u, 0x000000FFu, 0x00000000u, 0x00000001u,
    0x000001FFu, 0x00000100u, 0x00000101u, 0x0001FFFFu, 0x0001FF00u, 0x0001FF01u,
    0x000100FFu, 0x00010000u, 0x00010001u, 0x000101FFu, 0x00010100u, 0x00010101u,
    0x01FFFFFFu, 0x01FFFF00u, 0x01FFFF01u, 0x01FF00FFu, 0x01FF0000u, 0x01FF0001u,
    0x01FF01FFu, 0x01FF0100u, 0x01FF0101u, 0x0100FFFFu, 0x0100FF00u, 0x0100FF01u,
    0x010000FFu, 0x01000000u, 0x01000001u, 0x010001FFu, 0x01000100u, 0x01000101u,
    0x0101FFFFu, 0x0101FF00u, 0x0101FF01u, 0x010100FFu, 0x01010000u, 0x01010001u,
    0x010101FFu, 0x01010100u, 0x01010101u,
};

static __device__ __forceinline__ uint32_t tq1_b81_lut_value(uint32_t code) {
    uint32_t c0 = code % 3u; code /= 3u;
    uint32_t c1 = code % 3u; code /= 3u;
    uint32_t c2 = code % 3u; code /= 3u;
    uint32_t c3 = code % 3u;
    return ((c0 - 1u) & 0xFFu) | (((c1 - 1u) & 0xFFu) << 8) |
           (((c2 - 1u) & 0xFFu) << 16) | (((c3 - 1u) & 0xFFu) << 24);
}

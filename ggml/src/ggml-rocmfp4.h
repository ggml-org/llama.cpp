#pragma once

// ROCmFP4 / ROCmFPX tensor types (ggml types 100 and 101), engine#3873 row G6.
//
// The format is published by the ROCmFPX fork of llama.cpp (MIT). Both variants pack 32
// weights into 16 bytes of 4-bit codes and carry unsigned E4M3 scale bytes:
//
//   100 GGML_TYPE_Q4_0_ROCMFP4      16 B codes + 2 scale bytes; one scale per 16-value half
//   101 GGML_TYPE_Q4_0_ROCMFP4_FAST 16 B codes + 1 scale byte; one scale for the whole block
//
// The codebook is E2M1-derived with the largest magnitude retuned from 12 to 10:
//   0, +-1, +-2, +-3, +-4, +-6, +-8, +-10  (index 0..7 magnitude, bit 3 = sign)
// The low nibble of code byte j is value j of the block, the high nibble is value j + 16.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define QK_ROCMFP4 32

typedef struct {
    uint8_t qs[QK_ROCMFP4/2];
    uint8_t e[2];
} block_rocmfp4;

typedef struct {
    uint8_t qs[QK_ROCMFP4/2];
    uint8_t e;
} block_rocmfp4_fast;

GGML_API void dequantize_row_q4_0_rocmfp4     (const block_rocmfp4 *      GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API void dequantize_row_q4_0_rocmfp4_fast(const block_rocmfp4_fast * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);

// Whole-tensor conversion to F16 (load-time materialisation): dequantise each row, cast once.
GGML_API void ggml_rocmfp4_dequant_f16(const void * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t row_dim, int src_type);

#ifdef __cplusplus
}
#endif

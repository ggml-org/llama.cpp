// CPU reference dequant for ggml types 100 and 101 (ROCmFP4 / ROCmFPX), engine#3873 row G6.
//
// Written from the published format: the ROCmFPX fork's ggml/rocmfp4/rocmfp4.c (MIT) defines the
// block layouts, the E2M1-derived Codebook10 and the unsigned E4M3 scale decode. The arithmetic
// here is the same in the same order, so a row decoded by this function is bit-identical to the
// same row decoded by that reference - tests/test-rocmfp4 compares against values produced by it
// from a real tensor of a public checkpoint.
//
// This is a dequantiser, not a compute path: it exists so a ROCmFP4 GGUF can be read and its
// weights inspected/converted on CPU, and it is what the unit test pins. Kernels come later.

#include "ggml-rocmfp4.h"

#include <math.h>
#include <stdint.h>

// ROCmFP4 stores a signed integer FP4-like codebook at half scale. E2M1-derived, with the largest
// magnitude retuned from 12 to 10 after sampling Qwen3 dense tensors (publisher's own note).
static inline int8_t rocmfp4_decode(uint8_t q) {
    q &= 0x0f;
    const int mag3 = q & 0x07;
    const int mag  = mag3 <= 4 ? mag3 : 2*mag3 - 4;
    return (q & 0x08) ? (int8_t) -mag : (int8_t) mag;
}

// Unsigned E4M3 scale byte -> the half-scale float. 0x7f, and anything above it, is zero
// ("half_finite" in the reference): the exponent field is 4 bits with bias 7 and group g = e>>3
// carries 2^(g-11); the eight subnormal codes are e * 2^-10.
static inline float rocmfp4_scale_ue4m3_half(uint8_t e) {
    if (e > 0x7e) {
        return 0.0f;
    }
    if (e < 8) {
        return (float) e * 0x1p-10f;
    }
    return (float) (8 + (e & 7)) * ldexpf(1.0f, (int) (e >> 3) - 11);
}

void dequantize_row_q4_0_rocmfp4(const block_rocmfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    const int64_t nb = k / QK_ROCMFP4;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d0 = rocmfp4_scale_ue4m3_half(x[ib].e[0]);
        const float d1 = rocmfp4_scale_ue4m3_half(x[ib].e[1]);

        for (int j = 0; j < QK_ROCMFP4/2; ++j) {
            y[ib*QK_ROCMFP4 + j]                  = (float) rocmfp4_decode(x[ib].qs[j] & 0x0f) * d0;
            y[ib*QK_ROCMFP4 + j + QK_ROCMFP4/2]   = (float) rocmfp4_decode(x[ib].qs[j] >> 4)   * d1;
        }
    }
}

void dequantize_row_q4_0_rocmfp4_fast(const block_rocmfp4_fast * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    const int64_t nb = k / QK_ROCMFP4;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float d = rocmfp4_scale_ue4m3_half(x[ib].e);

        for (int j = 0; j < QK_ROCMFP4/2; ++j) {
            y[ib*QK_ROCMFP4 + j]                  = (float) rocmfp4_decode(x[ib].qs[j] & 0x0f) * d;
            y[ib*QK_ROCMFP4 + j + QK_ROCMFP4/2]   = (float) rocmfp4_decode(x[ib].qs[j] >> 4)   * d;
        }
    }
}

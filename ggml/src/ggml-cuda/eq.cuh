#pragma once

#include "common.cuh"
#include "ggml-eq.h"

// Max. number of src1 columns for which the EQ kernel is used instead of MMQ.
#define EQ_MAX_NCOLS_OVER_MMQ 16

// MUL_MAT for EQ1..EQ8 weights and few src1 columns, applies the scale of dst (src[2]) if there is one.
void ggml_cuda_mul_mat_eq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

#if defined(__CUDACC__) || defined(__HIPCC__)

static const __device__ uint32_t ggml_cuda_eq_codebook[GGML_EQ_N_STATES] = GGML_EQ_CODEBOOK;

// UE4M3, the top bit is ignored
static __device__ __forceinline__ float ggml_cuda_eq_scale(const uint32_t x) {
    const uint32_t e = (x >> 3) & 15;
    const uint32_t m = x & 7;
    return e != 0 ? __uint_as_float(((e + 120) << 23) | (m << 20)) : (float) m * (1.0f/512.0f);
}

// little endian 32 bit value at any address, does not read words without a byte of the value
static __device__ __forceinline__ uint32_t ggml_cuda_eq_read_u32(const uint8_t * p) {
    const uintptr_t a  = (uintptr_t) p;
    const uint32_t  lo = *(const uint32_t *) (a       & ~(uintptr_t) 3);
    const uint32_t  hi = *(const uint32_t *) ((a + 3) & ~(uintptr_t) 3);
    return __funnelshift_r(lo, hi, 8*(uint32_t) (a & 3));
}

// apply the 4 sign bits to 4 codebook values, input and output have an offset of 8 per byte
static __device__ __forceinline__ uint32_t ggml_cuda_eq_apply_signs(const uint32_t points, const uint32_t signs) {
    const uint32_t neg = (signs * 0x00204081u) & 0x01010101u; // 1 for each byte to negate
    // (b ^ 31) - 15 = 16 - b, there is no borrow between the bytes
    return (points ^ (neg * 31)) - neg * 15;
}

// Decode symbol s of word g of a bank to 4 signed bytes.
template <int planes>
static __device__ __forceinline__ uint32_t ggml_cuda_eq_decode_symbol(const uint8_t * bank, const int g, const int s) {
    const uint8_t * words = bank + 1 + GGML_EQ_INIT_SIZE(planes);

    uint32_t acc = 0;
#pragma unroll
    for (int k = 0; k < planes; ++k) {
        const uint8_t * cur  = words + 32*k + 4*g;
        const uint32_t  word = ggml_cuda_eq_read_u32(cur);
        // for the first word the state comes from the header, its 10 bits are always within the 32 bits from this byte on
        const uint32_t  prev = g != 0 ? ggml_cuda_eq_read_u32(cur - 4) : ggml_cuda_eq_read_u32(bank + 1 + (10*k)/8) >> ((10*k) % 8);
        const uint64_t  stream = ((uint64_t) (prev & 0x3ff) << 32) | word;
        const uint32_t  window = (uint32_t) (stream >> (28 - 4*s));
        acc = 2*acc + ggml_cuda_eq_apply_signs(ggml_cuda_eq_codebook[window & 0x3ff], (window >> 10) & 0xf);
    }

    // remove the offset of 8*(2^planes - 1), modulo 256 per byte
    constexpr uint32_t neg = (256 - 8*((1 << planes) - 1)) * 0x00010001u;
    const uint32_t even = (( acc       & 0x00ff00ffu) + neg) & 0x00ff00ffu;
    const uint32_t odd  = (((acc >> 8) & 0x00ff00ffu) + neg) & 0x00ff00ffu;
    return even | (odd << 8);
}

#endif // defined(__CUDACC__) || defined(__HIPCC__)

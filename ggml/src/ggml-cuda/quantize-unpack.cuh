#pragma once

#include "common-math.cuh"

#include <cstdint>

static __device__ __forceinline__ int get_int_b1(const void * x, const int & i32) {
    const uint8_t * x8 = (const uint8_t *) x;

    int x32  = x8[4*i32 + 0] <<  0;
    x32     |= x8[4*i32 + 1] <<  8;
    x32     |= x8[4*i32 + 2] << 16;
    x32     |= x8[4*i32 + 3] << 24;

    return x32;
}

static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment

    int x32  = x16[2*i32 + 0] <<  0;
    x32     |= x16[2*i32 + 1] << 16;

    return x32;
}

static __device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ((const int *) x)[i32]; // assume at least 4 byte alignment
}

// q4 contains 8 indices with 4 bit each.
// This function selects those bytes from table that are at those indices and returns them as int2.
// The first int contains the bytes with even indices in q4, the second int contains the bytes with odd indices in q4.
static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {
#if defined(GGML_USE_HIP)
    // Load the 16-byte table into four 32-bit unsigned integers.
    const uint32_t *values = (const uint32_t *)table;

    const uint32_t q_even = q4;
    const uint32_t q_odd  = (q4 >> 4);

    // Perform lookups in the lower half of the table (indices 0-7).
    uint32_t v_even_low = ggml_hip_perm(values[1], values[0], q_even & 0x07070707);
    uint32_t v_odd_low  = ggml_hip_perm(values[1], values[0], q_odd & 0x07070707);

    // Perform lookups in the upper half of the table (indices 8-15).
    uint32_t v_even_high = ggml_hip_perm(values[3], values[2], q_even & 0x07070707);
    uint32_t v_odd_high  = ggml_hip_perm(values[3], values[2], q_odd & 0x07070707);

    // Select between the low and high results based on the MSB of each index nibble.
    uint32_t mask_even = 0x03020100 | ((q_even & 0x08080808) >> 1);
    uint32_t res_x     = ggml_hip_perm(v_even_high, v_even_low, mask_even);
    uint32_t mask_odd = 0x03020100 | ((q_odd & 0x08080808) >> 1);
    uint32_t res_y     = ggml_hip_perm(v_odd_high, v_odd_low, mask_odd);

    return make_int2(res_x, res_y);
#elif !defined(GGML_USE_MUSA)
    // CUDA does not have an instruction for selecting bytes with 4 bit indices.
    // However, __byte_perm is an instruction that selects bytes with 3 bit indices that can be used instead.
    const uint32_t * table32 = (const uint32_t *) table;

    // __byte_perm selects bytes based on the lower 16 bits in its third argument.
    // Therefore, do 2 iterations over the 32 bits in q4 with 0 and 16 shift.
    // To handle the fourth bit, first call _byte_perm both for the low and the high 64 bit of table, using the low 3 bits.
    // Then, call __byte_perm again to select from the low and high bytes based on the fourth bit.
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;

        const uint32_t low  = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }

    // tmp contains the bytes from tyble in the same order as the 4 bit indices in q4.
    // However, for the result we need ints with all even/odd 4 bit indices in q4.
    // Therefore, 2 more calls to __byte_perm to put the bytes in the correct order.
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#else
    // Generic implementation.
    const int      q0_32  = (q4 >> 0) & 0x0F0F0F0F;
    const int8_t * q0_8   = (const int8_t *) &q0_32;
    const char4    val0_8 = make_char4(
        table[q0_8[0]], table[q0_8[1]], table[q0_8[2]], table[q0_8[3]]);

    const int      q1_32  = (q4 >> 4) & 0x0F0F0F0F;
    const int8_t * q1_8   = (const int8_t *) &q1_32;
    const char4    val1_8 = make_char4(
        table[q1_8[0]], table[q1_8[1]], table[q1_8[2]], table[q1_8[3]]);

    return make_int2(*((const int *) &val0_8), *((const int *) &val1_8));
#endif
}

// 0xFF in the bytes of x with bit 7 set, 0x00 in the other bytes
static __device__ __forceinline__ uint32_t ggml_cuda_byte_msb_mask(const uint32_t x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    uint32_t r;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(r) : "r"(x)); // byte i = sign of byte i
    return r;
#else
    return ((x >> 7) & 0x01010101u) * 0xFFu;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
}

// MXFP6 E2M3: converts the 4 codes in the low 24 bits of p (code i in bits [6i, 6i + 6), as in block_mxfp6_e2m3) to int8 values times 8.
// The values are exact (in [-60, 60]) and code i goes to byte i.
static __device__ __forceinline__ int ggml_cuda_mxfp6_e2m3_to_i8x4(const uint32_t p) {
    uint32_t c = p & 0x0000003Fu;
    c |= (p << 2) & 0x00003F00u;
    c |= (p << 4) & 0x003F0000u;
    c |= (p << 6) & 0x3F000000u;
    // magnitude from the low 5 bits u (exponent and mantissa): u below 16, 2u - 16 from 16, 4u - 64 from 24
    const uint32_t ge16 = ggml_cuda_byte_msb_mask(c << 3);              // bit 4
    const uint32_t ge24 = ggml_cuda_byte_msb_mask((c << 3) & (c << 4)); // bits 4 and 3
    const uint32_t neg  = ggml_cuda_byte_msb_mask(c << 2);              // bit 5, the sign
    const uint32_t mag  = (c & 0x1F1F1F1Fu) + (c & ge16 & 0x0F0F0F0Fu) + 2u*(c & ge24 & 0x07070707u);
    return __vsub4(mag ^ neg, neg); // -mag in the bytes with the sign set
}

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    // v is a 7 bit int, with the 8th sign being encodable as popcnt
    // with xor we can "correct" the bit instead of having to mask
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    // broadcast over uint to allow for 0x08040201 / 0x80402010 as selectors
    return s * 0x01010101;
}

static __device__ __forceinline__ int ggml_cuda_tq1_0_pack_digits4(const int dlo, const int dhi) {
#if defined(GGML_USE_HIP)
    return ggml_hip_perm(dhi, dlo, 0x07030501);
#elif defined(GGML_USE_MUSA)
    return (((uint32_t) dlo >> 8) & 0x00FF00FF) | ((uint32_t) dhi & 0xFF00FF00);
#else
    return __byte_perm(dlo, dhi, 0x7351);
#endif // defined(GGML_USE_HIP)
}

// Extract four TQ1_0 base-3 digits (0..2) as packed bytes.
static __device__ __forceinline__ int ggml_cuda_tq1_0_digits4(const int b4, const int p3n) {
    const int wlo = ((b4     ) & 0x00FF00FF) * p3n;
    const int whi = ((b4 >> 8) & 0x00FF00FF) * p3n;

    const int dlo = (wlo & 0x00FF00FF) * 3;
    const int dhi = (whi & 0x00FF00FF) * 3;

    return ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
}

static __device__ __forceinline__ int ggml_cuda_tq_funnelshift_r(
    const uint32_t lo, const uint32_t hi, const int odd) {
#if defined(GGML_USE_MUSA)
    return odd ? (int) ((lo >> 16) | (hi << 16)) : (int) lo;
#else
    return (int) __funnelshift_r(lo, hi, 16 * odd);
#endif // defined(GGML_USE_MUSA)
}

// Load 4 bytes from a 2-byte-aligned TQ block via 4-byte-aligned reads.
static __device__ __forceinline__ int ggml_cuda_tq_load_u32(
    const uint32_t * p, const int idx, const int odd) {
    const uint32_t p0 = p[idx];
    const uint32_t p1 = odd ? p[idx + 1] : 0u;
    return ggml_cuda_tq_funnelshift_r(p0, p1, odd);
}

// Load a 17-byte MXFP4 block (1-byte E8M0 scale + 16-byte qs) via five 4-byte-aligned reads.
static __device__ __forceinline__ void ggml_cuda_load_mxfp4_block(
    const block_mxfp4 * bq4, int (&qs)[4], uint8_t & e) {
    const uint8_t  * b   = (const uint8_t *) bq4;
    const uint32_t   rem = (uintptr_t) b & 3;
    const uint32_t * pw  = (const uint32_t *) (b - rem);
    // pw[0] contains b[0] and pw[4] contains b[16]; ggml CUDA buffers are 128-byte aligned and 4-byte padded, so all 5 reads stay in bounds.
    const uint32_t   w0  = __ldg(pw + 0);
    const uint32_t   w1  = __ldg(pw + 1);
    const uint32_t   w2  = __ldg(pw + 2);
    const uint32_t   w3  = __ldg(pw + 3);
    const uint32_t   w4  = __ldg(pw + 4);
    e = (w0 >> (8 * rem)) & 0xFF;
    const uint32_t shift = 8 * (rem + 1);
#if defined(GGML_USE_MUSA)
    qs[0] = (int) (shift == 32 ? w1 : ((w0 >> shift) | (w1 << (32 - shift))));
    qs[1] = (int) (shift == 32 ? w2 : ((w1 >> shift) | (w2 << (32 - shift))));
    qs[2] = (int) (shift == 32 ? w3 : ((w2 >> shift) | (w3 << (32 - shift))));
    qs[3] = (int) (shift == 32 ? w4 : ((w3 >> shift) | (w4 << (32 - shift))));
#else
    qs[0] = (int) __funnelshift_rc(w0, w1, shift);
    qs[1] = (int) __funnelshift_rc(w1, w2, shift);
    qs[2] = (int) __funnelshift_rc(w2, w3, shift);
    qs[3] = (int) __funnelshift_rc(w3, w4, shift);
#endif // defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ int ggml_cuda_tq2_0_unpack4(const uint32_t q, const int shift) {
    const uint32_t indices = (q >> shift) & 0x03030303;
#ifdef GGML_USE_HIP
    return ggml_hip_perm(0x020100FF, 0x020100FF, indices);
#else
    return __vsub4(indices, 0x01010101);
#endif // GGML_USE_HIP
}

// The 6-bit scales 4*ksc .. 4*ksc + 3 of a q3_K block, minus 32, as int8.
static __device__ __forceinline__ int unpack_scales_q3_K(const uint8_t * scales, const int ksc) {
    const int sc_low  = (get_int_b2(scales, ksc % 2) >> (4 * (ksc / 2))) & 0x0F0F0F0F;
    const int sc_high = ((get_int_b2(scales, 2) >> (2 * ksc)) << 4) & 0x30303030;
    return __vsub4(sc_low | sc_high, 0x20202020);
}

static __device__ __forceinline__ int unpack_scales_q45_K(const int * scales, const int ksc) {
    // scale arrangement after the following two lines:
    //   - ksc == 0: sc0, sc1, sc2, sc3
    //   - ksc == 1: sc4, sc5, sc6, sc7
    //   - ksc == 2:  m0,  m1,  m2,  m3
    //   - ksc == 3:  m4,  m5,  m6,  m7
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) | // lower 4 bits
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);  // upper 2 bits
}

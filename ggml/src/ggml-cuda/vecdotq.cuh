#pragma once

#include "common-float.cuh"
#include "common-math.cuh"
#include "quantize-unpack.cuh"

#include <cstdint>

// VDR = vec dot ratio, how many contiguous integers each thread processes when the vec dot kernel is called
// MMVQ = mul_mat_vec_q

#define VDR_Q1_0_Q8_1_MMVQ 1  // Process one 32-element chunk at a time for parallelism

#define VDR_Q2_0_Q8_1_MMVQ 1  // Process one 32-element chunk at a time for parallelism

#define VDR_TQ1_0_Q8_1_MMVQ 1

#define VDR_TQ2_0_Q8_1_MMVQ 1

#define VDR_TQ1_58_Q8_1_MMVQ 1

#define VDR_Q4_0_Q8_1_MMVQ 2

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_0_q8_1_impl(
    const int * v, const int * u, const float & d4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 8 from each quant value
    return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
}

#if defined(RDNA3_5)
#define VDR_Q4_1_Q8_1_MMVQ 4
#else
#define VDR_Q4_1_Q8_1_MMVQ 2
#endif

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm4, ds8));
    const float d4d8 = tmp.x;
    const float m4s8 = tmp.y;
#else
    const float2 dm4f = __half22float2(dm4);
    const float2 ds8f = __half22float2(ds8);
    const float d4d8 = dm4f.x * ds8f.x;
    const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI8_1/(vdr * QR4_1) to compensate for multiple threads adding it
    return sumi * d4d8 + m4s8 / (QI8_1 / (vdr * QR4_1));
}

#define VDR_Q5_0_Q8_1_MMVQ 2

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_0_q8_1_impl(
    const int * vl, const int * vh, const int * u, const float & d5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 16 from each quant value
    return d5 * (sumi * ds8f.x - (16*vdr/QI5_0) * ds8f.y);
}

#define VDR_Q5_1_Q8_1_MMVQ 2

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_1_q8_1_impl(
    const int * vl, const int * vh, const int * u, const half2 & dm5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm5, ds8));
    const float d5d8 = tmp.x;
    const float m5s8 = tmp.y;
#else
    const float2 dm5f = __half22float2(dm5);
    const float2 ds8f = __half22float2(ds8);
    const float d5d8 = dm5f.x * ds8f.x;
    const float m5s8 = dm5f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI5_1 / vdr to compensate for multiple threads adding it
    return sumi*d5d8 + m5s8 / (QI5_1 / vdr);
}

#define VDR_Q8_0_Q8_1_MMVQ 2

template <typename T, int vdr> static __device__ __forceinline__ T vec_dot_q8_0_q8_1_impl(
    const int * v, const int * u, const T & d8_0, const T & d8_1) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

    return d8_0*d8_1 * ((T) sumi);
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm8, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm8, ds8));
    const float d8d8 = tmp.x;
    const float m8s8 = tmp.y;
#else
    const float2 dm8f = __half22float2(dm8);
    const float2 ds8f = __half22float2(ds8);
    const float d8d8 = dm8f.x * ds8f.x;
    const float m8s8 = dm8f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI8_1/ vdr to compensate for multiple threads adding it
    return sumi*d8d8 + m8s8 / (QI8_1 / vdr);
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_0_16_q8_1_impl(
    const int * v, const int * u, const float * d8_0, const float & d8_1) {

    float sumf = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < vdr; i0 += QI8_0/2) {
        int sumi = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_0/2; ++i) {
            // SIMD dot product of quantized values
            sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
        }

        sumf += d8_0[i0/(QI8_0/2)]*sumi;
    }

    return d8_1*sumf;
}

#define VDR_MXFP4_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_mxfp4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}

#define VDR_NVFP4_Q8_1_MMVQ 4

static __device__ __forceinline__ float vec_dot_nvfp4_q8_1(
                                        const void * __restrict__ vbq,
                                        const block_q8_1 * __restrict__ bq8_1,
                                        const int32_t & kbx,
                                        const int32_t & iqs) {

    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; i++) {
        const int32_t iqs0 = iqs + 2*i;
        const int32_t iqs1 = iqs0 + 1;
        const int32_t is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_mxfp4);
        const block_q8_1 * bq8 = bq8_1 + (is >> 1);
        const int32_t i8 = ((is & 1) << 2);

        int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);

        const float d = ggml_cuda_ue4m3_to_fp32(bq4->d[is]) * __low2float(bq8->ds);
        sum += d * float(sumi);
    }

    return sum;
}
#define VDR_Q2_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmvq(
    const int * __restrict__ v, const int * __restrict__ u, const int * __restrict__ scales,
    const half2 & dm2, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[i/2] >> (16*(i%2));

        int sumi_d = 0;
        int sumi_m = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
            const int vi = (v[j] >> (2*i)) & 0x03030303;

            sumi_d = ggml_cuda_dp4a(vi,         u[VDR_Q2_K_Q8_1_MMVQ*i + j], sumi_d); // SIMD dot product
            sumi_m = ggml_cuda_dp4a(0x01010101, u[VDR_Q2_K_Q8_1_MMVQ*i + j], sumi_m); // sum of q8_1 values
        }

        sumf_d += d8[i] * (sumi_d * (sc & 0xF));
        sumf_m += d8[i] * (sumi_m * ((sc >> 4) & 0xF)); // multiply constant q2_K part with sum of q8_1 values
    }

    const float2 dm2f = __half22float2(dm2);

    return dm2f.x*sumf_d - dm2f.y*sumf_m;
}

#define VDR_Q3_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const int * __restrict__ scales,
    const float & d3, const float * __restrict__ d8) {

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        // 4 low bits from scales[0..7], 2 high bits from scales[8..11]
        const int sc_low  = (scales[i/2] >> (16*(i%2))) & 0x0F;
        const int sc_high = (scales[2] >> (16*(i%2) + 2*(i/2))) & 0x03;
        const int sc = (sc_low | (sc_high << 4)) - 32;

        int sumi = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (2*i)) & 0x03030303;
            const int vih = ((vh[j] >> i) << 2) & 0x04040404;

            // (vil | vih) - 4 for each byte, the - 4 is done by the second dp4a
            sumi = ggml_cuda_dp4a(vil | vih,  u[VDR_Q3_K_Q8_1_MMVQ*i + j], sumi); // SIMD dot product
            sumi = ggml_cuda_dp4a(0xFCFCFCFC, u[VDR_Q3_K_Q8_1_MMVQ*i + j], sumi);
        }

        sumf += d8[i] * (sumi * sc);
    }

    return d3 * sumf;
}

#define VDR_Q4_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+1], ggml_cuda_dp4a(0x01010101, u[2*i+0], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);  // multiply constant part of q4_K with sum of q8_1 values
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

#define VDR_Q5_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm5, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;

        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;

        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;

        const int dot1 = ggml_cuda_dp4a(v0i, u[2*i+0], ggml_cuda_dp4a(v1i, u[2*i+1], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);

    }

    const float2 dm5f = __half22float2(dm5);

    return dm5f.x*sumf_d - dm5f.y*sumf_m;
}

#define VDR_Q6_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d, const float * __restrict__ d8) {

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4*i];

        int sumi = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (4*i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4*i)) << 4) & 0x30303030;

            // (vil | vih) - 32 for each byte, the - 32 is done by the second dp4a
            sumi = ggml_cuda_dp4a(vil | vih,  u[VDR_Q6_K_Q8_1_MMVQ*i + j], sumi); // SIMD dot product
            sumi = ggml_cuda_dp4a(0xE0E0E0E0, u[VDR_Q6_K_Q8_1_MMVQ*i + j], sumi);
        }

        sumf += d8[i] * (sumi * sc);
    }

    return d*sumf;
}

static __device__ __forceinline__ float vec_dot_q1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q1_0 * bq1_0 = (const block_q1_0 *) vbq + kbx;

    // Q1_0: 128 elements with ONE scale
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 4 chunks of 32 elements to process (0-3)

    const float     d1 = bq1_0->d;
    const int16_t * qs = (const int16_t *) bq1_0->qs + iqs * 2;

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q  = qs[j];

        const int u0 = get_int_b4(bq8_1_chunk->qs, j*4+0);
        const int u1 = get_int_b4(bq8_1_chunk->qs, j*4+1);
        const int u2 = get_int_b4(bq8_1_chunk->qs, j*4+2);
        const int u3 = get_int_b4(bq8_1_chunk->qs, j*4+3);

#if defined(GGML_USE_HIP)
        const uint32_t q_bits = (uint16_t) q;

        // Expand each group of four Q1_0 bits into byte selectors for v_perm_b32.
        const uint32_t q0_bits = q_bits >>  0;
        const uint32_t q1_bits = q_bits >>  4;
        const uint32_t q2_bits = q_bits >>  8;
        const uint32_t q3_bits = q_bits >> 12;

        const uint32_t q0_indices = (q0_bits & 0x01) | ((q0_bits & 0x02) << 7) | ((q0_bits & 0x04) << 14) | ((q0_bits & 0x08) << 21);
        const uint32_t q1_indices = (q1_bits & 0x01) | ((q1_bits & 0x02) << 7) | ((q1_bits & 0x04) << 14) | ((q1_bits & 0x08) << 21);
        const uint32_t q2_indices = (q2_bits & 0x01) | ((q2_bits & 0x02) << 7) | ((q2_bits & 0x04) << 14) | ((q2_bits & 0x08) << 21);
        const uint32_t q3_indices = (q3_bits & 0x01) | ((q3_bits & 0x02) << 7) | ((q3_bits & 0x04) << 14) | ((q3_bits & 0x08) << 21);

        const int v0 = ggml_hip_perm(0x000001FF, 0x000001FF, q0_indices);
        const int v1 = ggml_hip_perm(0x000001FF, 0x000001FF, q1_indices);
        const int v2 = ggml_hip_perm(0x000001FF, 0x000001FF, q2_indices);
        const int v3 = ggml_hip_perm(0x000001FF, 0x000001FF, q3_indices);
#else
        // unpack crumbs into nibble indices
        const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
        const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
        // unpack nibbles into byte values
        const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
        const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
        const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
        const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
        // unshuffle values
        const int v0 = __byte_perm(s0, s1, 0x5410);
        const int v1 = __byte_perm(s0, s1, 0x7632);
        const int v2 = __byte_perm(s2, s3, 0x5410);
        const int v3 = __byte_perm(s2, s3, 0x7632);
#endif // defined(GGML_USE_HIP)

        sumi = ggml_cuda_dp4a(v0, u0, sumi);
        sumi = ggml_cuda_dp4a(v1, u1, sumi);
        sumi = ggml_cuda_dp4a(v2, u2, sumi);
        sumi = ggml_cuda_dp4a(v3, u3, sumi);
    }

    // Apply Q1_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d1 * d8 * sumi;
}

static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q2_0 * bq2_0 = (const block_q2_0 *) vbq + kbx;

    // Q2_0 (group 64): 64 elements with ONE scale, 2 bits per element (4 elements per byte)
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 2 chunks of 32 elements to process (0-1)

    const float     d2 = bq2_0->d;
    const int16_t * qs = (const int16_t *) bq2_0->qs + iqs * 4;

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = get_int_b4(bq8_1_chunk->qs, j*2+0);
        const int v  = get_int_b4(bq8_1_chunk->qs, j*2+1);

#if defined(GGML_USE_HIP)
        const uint32_t qx_indices = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
        const uint32_t qy_bits    = q >> 8;
        const uint32_t qy_indices = (qy_bits & 0x03) | ((qy_bits & 0x0C) << 6) | ((qy_bits & 0x30) << 12) | ((qy_bits & 0xC0) << 18);
        const int      qx         = ggml_hip_perm(0x020100FF, 0x020100FF, qx_indices);
        const int      qy         = ggml_hip_perm(0x020100FF, 0x020100FF, qy_indices);
#else
        // unpack even and odd crumbs into byte values
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        // unshuffle values
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
#endif // defined(GGML_USE_HIP)

        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }

    // Apply Q2_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

static __device__ __forceinline__ float vec_dot_tq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_tq1_0 * bq = (const block_tq1_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const int w_04 = ggml_cuda_tq_load_u32(p, iqs, odd);
    const int w_56 = ggml_cuda_tq_load_u32(p, 8 + (iqs & 3), odd);
    const int w_7  = (iqs < 4) ? w_56 : ggml_cuda_tq_load_u32(p, 12, odd);

    int v_lo = w_04 & 0x00FF00FF;
    int v_hi = (w_04 >> 8) & 0x00FF00FF;

    float sumf = 0.0f;
    float sumy = 0.0f;

#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int u = get_int_b4(bq8_1[k].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[k].ds);
        sumy += ds8f.y;

        const int dlo = v_lo * 3;
        const int dhi = v_hi * 3;
        if (k < 4) {
            v_lo = dlo & 0x00FF00FF;
            v_hi = dhi & 0x00FF00FF;
        }
        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
        const int sumi = ggml_cuda_dp4a(s4, u, 0);
        sumf += ds8f.x * sumi;
    }

    {
        const int p3_5 = (iqs < 4) ? 1 : 3;
        const int u5 = get_int_b4(bq8_1[5].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[5].ds);
        sumy += ds8f.y;

        const int wlo5 = (w_56 & 0x00FF00FF) * p3_5;
        const int whi5 = ((w_56 >> 8) & 0x00FF00FF) * p3_5;
        const int dlo5 = (wlo5 & 0x00FF00FF) * 3;
        const int dhi5 = (whi5 & 0x00FF00FF) * 3;
        v_lo = dlo5 & 0x00FF00FF;
        v_hi = dhi5 & 0x00FF00FF;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo5, dhi5);
        const int sumi = ggml_cuda_dp4a(s4, u5, 0);
        sumf += ds8f.x * sumi;
    }

    {
        const int u6 = get_int_b4(bq8_1[6].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[6].ds);
        sumy += ds8f.y;

        const int v_lo6 = v_lo * 3;
        const int v_hi6 = v_hi * 3;
        const int dlo6 = (v_lo6 & 0x00FF00FF) * 3;
        const int dhi6 = (v_hi6 & 0x00FF00FF) * 3;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo6, dhi6);
        const int sumi = ggml_cuda_dp4a(s4, u6, 0);
        sumf += ds8f.x * sumi;
    }

    {
        static constexpr int p3_7_table[8] = {81, 81, 81, 81, 1, 3, 9, 27};
        const int u7 = get_int_b4(bq8_1[7].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[7].ds);
        sumy += ds8f.y;

        const int s4 = ggml_cuda_tq1_0_digits4(w_7, p3_7_table[iqs]);
        const int sumi = ggml_cuda_dp4a(s4, u7, 0);
        sumf += ds8f.x * sumi;
    }

    // Divide y bias by 8 (shared by 8 threads).
    return (float) bq->d * (sumf - 0.125f * sumy);
}

struct tq1_0_act8 {
    int    u[8];
    float2 ds[8];
};

static __device__ __forceinline__ void tq1_0_load_act8(
        const block_q8_1 * __restrict__ bq8_1, const int iqs, tq1_0_act8 & act) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        act.u[k]  = get_int_b4(bq8_1[k].qs, iqs);
        act.ds[k] = __half22float2(bq8_1[k].ds);
    }
}

static __device__ __forceinline__ float tq1_0_weight_dot8(
        const block_tq1_0 * __restrict__ bq, const int iqs, const tq1_0_act8 & act) {
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const int w_04 = ggml_cuda_tq_load_u32(p, iqs, odd);
    const int w_56 = ggml_cuda_tq_load_u32(p, 8 + (iqs & 3), odd);
    const int w_7  = (iqs < 4) ? w_56 : ggml_cuda_tq_load_u32(p, 12, odd);

    int v_lo = w_04 & 0x00FF00FF;
    int v_hi = (w_04 >> 8) & 0x00FF00FF;

    float sumf = 0.0f;

#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int dlo = v_lo * 3;
        const int dhi = v_hi * 3;
        if (k < 4) {
            v_lo = dlo & 0x00FF00FF;
            v_hi = dhi & 0x00FF00FF;
        }
        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
        const int sumi = ggml_cuda_dp4a(s4, act.u[k], 0);
        sumf += act.ds[k].x * sumi;
    }

    {
        const int p3_5 = (iqs < 4) ? 1 : 3;
        const int wlo5 = (w_56 & 0x00FF00FF) * p3_5;
        const int whi5 = ((w_56 >> 8) & 0x00FF00FF) * p3_5;
        const int dlo5 = (wlo5 & 0x00FF00FF) * 3;
        const int dhi5 = (whi5 & 0x00FF00FF) * 3;
        v_lo = dlo5 & 0x00FF00FF;
        v_hi = dhi5 & 0x00FF00FF;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo5, dhi5);
        const int sumi = ggml_cuda_dp4a(s4, act.u[5], 0);
        sumf += act.ds[5].x * sumi;
    }

    {
        const int v_lo6 = v_lo * 3;
        const int v_hi6 = v_hi * 3;
        const int dlo6 = (v_lo6 & 0x00FF00FF) * 3;
        const int dhi6 = (v_hi6 & 0x00FF00FF) * 3;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo6, dhi6);
        const int sumi = ggml_cuda_dp4a(s4, act.u[6], 0);
        sumf += act.ds[6].x * sumi;
    }

    {
        static constexpr int p3_7_table[8] = {81, 81, 81, 81, 1, 3, 9, 27};
        const int s4 = ggml_cuda_tq1_0_digits4(w_7, p3_7_table[iqs]);
        const int sumi = ggml_cuda_dp4a(s4, act.u[7], 0);
        sumf += act.ds[7].x * sumi;
    }

    return sumf;
}

static __device__ __forceinline__ void vec_dot_tq1_0_q8_1_2rows(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0, float & out1) {
    const block_tq1_0 * bq0 = (const block_tq1_0 *) vbq0 + kbx0;
    const block_tq1_0 * bq1 = (const block_tq1_0 *) vbq1 + kbx1;

    tq1_0_act8 act;
    tq1_0_load_act8(bq8_1, iqs, act);

    float sumy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sumy += act.ds[k].y;
    }

    const float sumf0 = tq1_0_weight_dot8(bq0, iqs, act);
    const float sumf1 = tq1_0_weight_dot8(bq1, iqs, act);
    const float y_bias = 0.125f * sumy;
    out0 = (float) bq0->d * (sumf0 - y_bias);
    out1 = (float) bq1->d * (sumf1 - y_bias);
}

static __device__ __forceinline__ void vec_dot_tq1_0_q8_1_2rows_2weights(
        const void * __restrict__ vbq0a, const void * __restrict__ vbq1a,
        const void * __restrict__ vbq0b, const void * __restrict__ vbq1b,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0a, float & out1a, float & out0b, float & out1b) {
    const block_tq1_0 * bq0a = (const block_tq1_0 *) vbq0a + kbx0;
    const block_tq1_0 * bq1a = (const block_tq1_0 *) vbq1a + kbx1;
    const block_tq1_0 * bq0b = (const block_tq1_0 *) vbq0b + kbx0;
    const block_tq1_0 * bq1b = (const block_tq1_0 *) vbq1b + kbx1;

    tq1_0_act8 act;
    tq1_0_load_act8(bq8_1, iqs, act);

    float sumy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sumy += act.ds[k].y;
    }
    const float y_bias = 0.125f * sumy;

    out0a = (float) bq0a->d * (tq1_0_weight_dot8(bq0a, iqs, act) - y_bias);
    out1a = (float) bq1a->d * (tq1_0_weight_dot8(bq1a, iqs, act) - y_bias);
    out0b = (float) bq0b->d * (tq1_0_weight_dot8(bq0b, iqs, act) - y_bias);
    out1b = (float) bq1b->d * (tq1_0_weight_dot8(bq1b, iqs, act) - y_bias);
}

// TQ1_58: 256 trits packed as a 51-byte little-endian base-3 integer plus a fp16 scale; decode one 53-byte block into 256 signed trits in {-1, 0, +1}.
static __device__ __forceinline__ void tq1_58_decode_block_dev(const block_tq1_58 * GGML_CUDA_RESTRICT blk, int8_t * GGML_CUDA_RESTRICT out) {
    uint32_t limbs[13];
#pragma unroll
    for (int k = 0; k < 13; ++k) {
        const uint8_t * p = blk->qs + 4*k;
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
        if (k < 12) {
            v |= (uint32_t)p[3] << 24;
        }
        limbs[k] = v;
    }

    const uint32_t M = 43046721u;             // 3^16
    const unsigned long long R = 428528437130ULL; // floor(2^64 / 3^16)
    const int limb_count[16] = {13, 12, 12, 11, 10, 9, 8, 8, 7, 6, 5, 4, 4, 3, 2, 1};

    for (int j = 0; j < 16; ++j) {
        uint32_t rem = 0;
        for (int k = limb_count[j] - 1; k >= 0; --k) {
            const unsigned long long cur = ((unsigned long long)rem << 32) | limbs[k];
            unsigned long long q = __umul64hi(cur, R);
            unsigned long long r = cur - q * (unsigned long long)M;
            if (r >= M) {
                r -= M;
                ++q;
            }
            limbs[k] = (uint32_t)q;
            rem = (uint32_t)r;
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t c = rem % 3u;
            rem /= 3u;
            out[16*j + i] = (int8_t)(c - 1);
        }
    }
}

static __device__ __forceinline__ float vec_dot_tq1_58_q8_1(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    (void) iqs;
    const block_tq1_58 * bq = (const block_tq1_58 *) vbq + kbx;

    uint32_t limbs[13];
#pragma unroll
    for (int k = 0; k < 13; ++k) {
        const uint8_t * p = bq->qs + 4*k;
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
        if (k < 12) {
            v |= (uint32_t)p[3] << 24;
        }
        limbs[k] = v;
    }

    const uint32_t M = 43046721u;             // 3^16
    const unsigned long long R = 428528437130ULL; // floor(2^64 / 3^16)
    static constexpr int limb_count[16] = {13, 12, 12, 11, 10, 9, 8, 8, 7, 6, 5, 4, 4, 3, 2, 1};

    float sumf = 0.0f;

    // One lane owns the whole 256-weight block (qi = 1): decode 16 base-3 chunks, pack each group of four trits into a signed int8x4 word, and accumulate the eight Q8_1 sub-block dot products with dp4a.
#pragma unroll
    for (int k8 = 0; k8 < QK_TQ1_58 / QK8_1; ++k8) {
        int sumi = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = 2*k8 + half;
            uint32_t rem = 0;
            for (int k = limb_count[j] - 1; k >= 0; --k) {
                const unsigned long long cur = ((unsigned long long)rem << 32) | limbs[k];
                unsigned long long q = __umul64hi(cur, R);
                unsigned long long r = cur - q * (unsigned long long)M;
                if (r >= M) {
                    r -= M;
                    ++q;
                }
                limbs[k] = (uint32_t)q;
                rem = (uint32_t)r;
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t g = rem % 81u;
                rem /= 81u;
                uint32_t s4 = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t c = g % 3u;
                    g /= 3u;
                    s4 |= (uint32_t)((uint8_t)(int8_t)((int)c - 1)) << (8*q);
                }
                const int u = get_int_b4(bq8_1[k8].qs, 4*half + t);
                sumi = ggml_cuda_dp4a((int)s4, u, sumi);
            }
        }
        sumf += __low2float(bq8_1[k8].ds) * (float)sumi;
    }

    return (float) bq->d * sumf;
}

static __device__ __forceinline__ float vec_dot_tq2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq = (const block_tq2_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const uint32_t p0 = p[j + 0];
    const uint32_t p1 = p[j + 1];
    const uint32_t p2 = odd ? p[j + 2] : 0u;

    const int my_w0 = ggml_cuda_tq_funnelshift_r(p0, p1, odd);
    const int my_w1 = ggml_cuda_tq_funnelshift_r(p1, p2, odd);

    float sumf = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float d8 = __low2float(bq8_half[l].ds);

        const int d4_a = ggml_cuda_tq2_0_unpack4(my_w0, 2 * l);
        const int d4_b = ggml_cuda_tq2_0_unpack4(my_w1, 2 * l);
        int sumi = ggml_cuda_dp4a(d4_a, u0, 0);
        sumi     = ggml_cuda_dp4a(d4_b, u1, sumi);
        sumf    += d8 * sumi;
    }

    return (float) bq->d * sumf;
}

static __device__ __forceinline__ void vec_dot_tq2_0_q8_1_2weights(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0, float & out1) {
    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq0 = (const block_tq2_0 *) vbq0 + kbx0;
    const block_tq2_0 * bq1 = (const block_tq2_0 *) vbq1 + kbx1;

    const int odd0 = ((uintptr_t) bq0->qs >> 1) & 1;
    const int odd1 = ((uintptr_t) bq1->qs >> 1) & 1;
    const uint32_t * p0 = (const uint32_t *)((const char *) bq0->qs - 2 * odd0);
    const uint32_t * p1 = (const uint32_t *)((const char *) bq1->qs - 2 * odd1);

    const int w00 = ggml_cuda_tq_funnelshift_r(p0[j + 0], p0[j + 1], odd0);
    const int w01 = ggml_cuda_tq_funnelshift_r(p0[j + 1], odd0 ? p0[j + 2] : 0u, odd0);
    const int w10 = ggml_cuda_tq_funnelshift_r(p1[j + 0], p1[j + 1], odd1);
    const int w11 = ggml_cuda_tq_funnelshift_r(p1[j + 1], odd1 ? p1[j + 2] : 0u, odd1);

    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float d8 = __low2float(bq8_half[l].ds);

        int sumi0 = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w00, 2 * l), u0, 0);
        sumi0     = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w01, 2 * l), u1, sumi0);
        sumf0    += d8 * sumi0;

        int sumi1 = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w10, 2 * l), u0, 0);
        sumi1     = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w11, 2 * l), u1, sumi1);
        sumf1    += d8 * sumi1;
    }

    out0 = (float) bq0->d * sumf0;
    out1 = (float) bq1->d * sumf1;
}

static __device__ __forceinline__ void vec_dot_tq2_0_q8_1_2rows(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0, float & out1) {
    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq0 = (const block_tq2_0 *) vbq0 + kbx0;
    const block_tq2_0 * bq1 = (const block_tq2_0 *) vbq1 + kbx1;

    const int odd0 = ((uintptr_t) bq0->qs >> 1) & 1;
    const int odd1 = ((uintptr_t) bq1->qs >> 1) & 1;
    const uint32_t * p0 = (const uint32_t *)((const char *) bq0->qs - 2 * odd0);
    const uint32_t * p1 = (const uint32_t *)((const char *) bq1->qs - 2 * odd1);

    const int w00 = ggml_cuda_tq_funnelshift_r(p0[j + 0], p0[j + 1], odd0);
    const int w01 = ggml_cuda_tq_funnelshift_r(p0[j + 1], odd0 ? p0[j + 2] : 0u, odd0);
    const int w10 = ggml_cuda_tq_funnelshift_r(p1[j + 0], p1[j + 1], odd1);
    const int w11 = ggml_cuda_tq_funnelshift_r(p1[j + 1], odd1 ? p1[j + 2] : 0u, odd1);

    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float d8 = __low2float(bq8_half[l].ds);

        int sumi0 = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w00, 2 * l), u0, 0);
        sumi0     = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w01, 2 * l), u1, sumi0);
        sumf0    += d8 * sumi0;

        int sumi1 = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w10, 2 * l), u0, 0);
        sumi1     = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w11, 2 * l), u1, sumi1);
        sumf1    += d8 * sumi1;
    }

    out0 = (float) bq0->d * sumf0;
    out1 = (float) bq1->d * sumf1;
}

static __device__ __forceinline__ void vec_dot_tq2_0_q8_1_2rows_2weights(
        const void * __restrict__ vbq0a, const void * __restrict__ vbq1a,
        const void * __restrict__ vbq0b, const void * __restrict__ vbq1b,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0a, float & out1a, float & out0b, float & out1b) {
    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq0a = (const block_tq2_0 *) vbq0a + kbx0;
    const block_tq2_0 * bq1a = (const block_tq2_0 *) vbq1a + kbx1;
    const block_tq2_0 * bq0b = (const block_tq2_0 *) vbq0b + kbx0;
    const block_tq2_0 * bq1b = (const block_tq2_0 *) vbq1b + kbx1;

    const int odd0a = ((uintptr_t) bq0a->qs >> 1) & 1;
    const int odd1a = ((uintptr_t) bq1a->qs >> 1) & 1;
    const int odd0b = ((uintptr_t) bq0b->qs >> 1) & 1;
    const int odd1b = ((uintptr_t) bq1b->qs >> 1) & 1;
    const uint32_t * p0a = (const uint32_t *)((const char *) bq0a->qs - 2 * odd0a);
    const uint32_t * p1a = (const uint32_t *)((const char *) bq1a->qs - 2 * odd1a);
    const uint32_t * p0b = (const uint32_t *)((const char *) bq0b->qs - 2 * odd0b);
    const uint32_t * p1b = (const uint32_t *)((const char *) bq1b->qs - 2 * odd1b);

    const int w00a = ggml_cuda_tq_funnelshift_r(p0a[j + 0], p0a[j + 1], odd0a);
    const int w01a = ggml_cuda_tq_funnelshift_r(p0a[j + 1], odd0a ? p0a[j + 2] : 0u, odd0a);
    const int w10a = ggml_cuda_tq_funnelshift_r(p1a[j + 0], p1a[j + 1], odd1a);
    const int w11a = ggml_cuda_tq_funnelshift_r(p1a[j + 1], odd1a ? p1a[j + 2] : 0u, odd1a);
    const int w00b = ggml_cuda_tq_funnelshift_r(p0b[j + 0], p0b[j + 1], odd0b);
    const int w01b = ggml_cuda_tq_funnelshift_r(p0b[j + 1], odd0b ? p0b[j + 2] : 0u, odd0b);
    const int w10b = ggml_cuda_tq_funnelshift_r(p1b[j + 0], p1b[j + 1], odd1b);
    const int w11b = ggml_cuda_tq_funnelshift_r(p1b[j + 1], odd1b ? p1b[j + 2] : 0u, odd1b);

    float sumf0a = 0.0f, sumf1a = 0.0f, sumf0b = 0.0f, sumf1b = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float d8 = __low2float(bq8_half[l].ds);

        int s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w00a, 2 * l), u0, 0);
        s     = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w01a, 2 * l), u1, s);
        sumf0a += d8 * s;
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w10a, 2 * l), u0, 0);
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w11a, 2 * l), u1, s);
        sumf1a += d8 * s;
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w00b, 2 * l), u0, 0);
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w01b, 2 * l), u1, s);
        sumf0b += d8 * s;
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w10b, 2 * l), u0, 0);
        s = ggml_cuda_dp4a(ggml_cuda_tq2_0_unpack4(w11b, 2 * l), u1, s);
        sumf1b += d8 * s;
    }

    out0a = (float) bq0a->d * sumf0a;
    out1a = (float) bq1a->d * sumf1a;
    out0b = (float) bq0b->d * sumf0b;
    out1b = (float) bq1b->d * sumf1b;
}

static __device__ __forceinline__ float vec_dot_q4_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;

    int v[VDR_Q4_0_Q8_1_MMVQ];
    int u[2*VDR_Q4_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b2(bq4_0->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_0);
    }

    return vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, bq4_0->d, bq8_1->ds);
}


static __device__ __forceinline__ float vec_dot_q4_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_1 * bq4_1 = (const block_q4_1 *) vbq + kbx;

    int v[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b4(bq4_1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
    }

    return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, bq4_1->dm, bq8_1->ds);
}

static __device__ __forceinline__ void vec_dot_q4_1_q8_1_2rows(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx0, const int & kbx1, const int & iqs,
        float & out0, float & out1) {
    const block_q4_1 * bq0 = (const block_q4_1 *) vbq0 + kbx0;
    const block_q4_1 * bq1 = (const block_q4_1 *) vbq1 + kbx1;

    int v0[VDR_Q4_1_Q8_1_MMVQ];
    int v1[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v0[i]    = get_int_b4(bq0->qs, iqs + i);
        v1[i]    = get_int_b4(bq1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
    }

    out0 = vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v0, u, bq0->dm, bq8_1->ds);
    out1 = vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v1, u, bq1->dm, bq8_1->ds);
}

static __device__ __forceinline__ void vec_dot_q4_1_q8_1_2weights(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1,
        const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
        float & out0, float & out1) {
    const block_q4_1 * bq0 = (const block_q4_1 *) vbq0 + kbx;
    const block_q4_1 * bq1 = (const block_q4_1 *) vbq1 + kbx;

    int v0[VDR_Q4_1_Q8_1_MMVQ];
    int v1[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v0[i]    = get_int_b4(bq0->qs, iqs + i);
        v1[i]    = get_int_b4(bq1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
    }

    out0 = vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v0, u, bq0->dm, bq8_1->ds);
    out1 = vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v1, u, bq1->dm, bq8_1->ds);
}


static __device__ __forceinline__ float vec_dot_q5_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq + kbx;

    int vl[VDR_Q5_0_Q8_1_MMVQ];
    int vh[VDR_Q5_0_Q8_1_MMVQ];
    int  u[2*VDR_Q5_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b2(bq5_0->qs, iqs + i);
        vh[i]    = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
    }

    return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, bq5_0->d, bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_q5_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_1 * bq5_1 = (const block_q5_1 *) vbq + kbx;

    int vl[VDR_Q5_1_Q8_1_MMVQ];
    int vh[VDR_Q5_1_Q8_1_MMVQ];
    int  u[2*VDR_Q5_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b4(bq5_1->qs, iqs + i);
        vh[i]    = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
    }

    return vec_dot_q5_1_q8_1_impl<VDR_Q5_1_Q8_1_MMVQ>(vl, vh, u, bq5_1->dm, bq8_1->ds);
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;

    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));
}

static __device__ __forceinline__ float vec_dot_q2_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q2_K * bq2_K = (const block_q2_K *) vbq + kbx;

    // iqs is in 0,2..14, each 32 bytes of qs hold 4 q8_1 blocks (one per 2 bit shift)
    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int iqs8 = iqs % QI8_1;

    int v[VDR_Q2_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
        v[j] = get_int_b4(bq2_K->qs, iqs + j);
    }

    // scale of shift i is byte 2*i + (iqs8 >= QI8_1/2) of the 8 bytes for this half
    const int sc_shift = 8 * (iqs8 / (QI8_1/2));
    int scales[2];
    scales[0] = get_int_b4(bq2_K->scales, 2*(iqs / QI8_1) + 0) >> sc_shift;
    scales[1] = get_int_b4(bq2_K->scales, 2*(iqs / QI8_1) + 1) >> sc_shift;

    int    u[VDR_Q2_K_Q8_1_MMVQ*QR2_K];
    float d8[QR2_K];

#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
            u[VDR_Q2_K_Q8_1_MMVQ*i + j] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + j);
        }
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q3_K * bq3_K = (const block_q3_K *) vbq + kbx;

    // iqs is in 0,2..14, each 32 bytes of qs hold 4 q8_1 blocks (one per 2 bit shift)
    const int bq8_offset = QR3_K * (iqs / (QI3_K/2));
    const int iqs8 = iqs % QI8_1;

    const float d = bq3_K->d;

    int vl[VDR_Q3_K_Q8_1_MMVQ];
    int vh[VDR_Q3_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq3_K->qs, iqs + j);
        vh[j] = get_int_b2(bq3_K->hmask, iqs8 + j) >> bq8_offset;
    }

    // sub-block 8*(iqs/8) + 2*i + (iqs8 >= QI8_1/2) for shift i:
    // 4 low bits in nibble iqs/8 of bytes, 2 high bits at bit 4*(iqs/8) + 2*(i/2) of bytes 8..11
    const int sc_shift = 8 * (iqs8 / (QI8_1/2)) + 4 * (iqs / (QI3_K/2));
    int scales[3];
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        scales[l] = get_int_b2(bq3_K->scales, l) >> sc_shift;
    }

    int    u[VDR_Q3_K_Q8_1_MMVQ*QR3_K];
    float d8[QR3_K];

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
            u[VDR_Q3_K_Q8_1_MMVQ*i + j] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs8 + j);
        }
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q3_K_q8_1_impl_mmvq(vl, vh, u, scales, d, d8);
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int    v[2];
    int    u[2*QR4_K];
    float d8[QR4_K];

    // iqs is in 0,2..30. bq8_offset = iqs/4 -> bq8_offset = 0, 2, 4, 6
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    // iqs = 0....3 -> bq8_offset = 0, want q4_offset = 0, 4, 8, 12
    // iqs = 4....7 -> bq8_offset = 2, want q4_offset = 32, 36, 40, 44
    // iqs = 8...11 -> bq8_offset = 4, want q4_offset = 64, 68, 72, 76
    // iqs = 12..15 -> bq8_offset = 6, want q4_offset = 96, 100, 104, 108

    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];

    // branchless so nvcc can hoist this out of the ncols_dst loop
    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    const int j  = bq8_offset/2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;

    int   vl[2];
    int   vh[2];
    int    u[2*QR5_K];
    float d8[QR5_K];

    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    // same as q4_K
    const uint16_t * scales = (const uint16_t *)bq5_K->scales;
    const int j  = bq8_offset/2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));

    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4) + j) >> vh_shift;
    }

    const int8_t * scales = bq6_K->scales + scale_offset;

    int    u[VDR_Q6_K_Q8_1_MMVQ*QR6_K];
    float d8[QR6_K];

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            u[VDR_Q6_K_Q8_1_MMVQ*i + j] = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1 + j);
        }
        d8[i] = __low2float(bq8_1[bq8_offset + 2*i].ds);
    }

    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
}

#define VDR_IQ2_XXS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0/2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    sumi = sumi * ls / 8;           // (sumi * scale + sumi / 2) / 4
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_XS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0/2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_S_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_XXS_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_S_Q8_1_MMVQ 2

// TODO: don't use lookup table for signs
static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ1_S_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const float  d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
}

#define VDR_IQ1_M_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;

    const int       qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    int   sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2*iqs + l0/4] >> (4 * ((l0/2) % 2));

        const int grid = iq1s_grid_gpu[qs[l0/2] | ((qhl & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi[l0/4] = ggml_cuda_dp4a(grid0, u0, sumi[l0/4]);
        sumi[l0/4] = ggml_cuda_dp4a(grid1, u1, sumi[l0/4]);

        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0/4] += delta*sumy;
    }

    const uint16_t * sc = (const uint16_t *) bq1->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);

    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

#define VDR_IQ4_NL_Q8_1_MMVQ 2

static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

#define VDR_IQ4_XS_Q8_1_MMVQ 4

static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        const int u0 = get_int_b4(bq8_1[iqs/4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs/4].qs, j + 4);

        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }

    const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
    sumi *= ls - 32;

    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs/4].ds);
    return d * sumi;
}


#pragma once

#include "common.cuh"

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12050
}

static __device__ __forceinline__ uint32_t ggml_cuda_byte_perm(const uint32_t lo, const uint32_t hi, const uint32_t sel) {
#ifdef GGML_USE_HIP
    const uint32_t s = (sel & 0x0Fu) | ((sel & 0xF0u) << 4) | ((sel & 0xF00u) << 8) | ((sel & 0xF000u) << 12);
    return ggml_hip_perm(hi, lo, s);
#else
    return __byte_perm(lo, hi, sel);
#endif
}

static __device__ __forceinline__ float ggml_cuda_ue4m4_to_fp32(const uint8_t b) {
    const uint32_t e4 = b >> 4;
    const uint32_t m4 = b & 0x0Fu;
    if (e4 == 0u) {
        return (float) m4 * (1.0f / 65536.0f);
    }
    return __uint_as_float(((e4 + 114u) << 23) | (m4 << 19));
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE)
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf).
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf);
#else
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#elif defined(GGML_USE_HIP) && (defined(GCN) || defined(CDNA))
    // Prefer v_ldexp_f32 over 32-bit literals in VGPRs to preserve occupancy; RDNA uses bit-construct because v_ldexp_f32 is quarter-rate.
    // Zero decodes naturally. Remap only 0x7F so the unrolled columns can share the weight decode.
    x = x == 0x7Fu ? 0u : x;
    const uint32_t exp = (x >> 3) & 0xFu;
    const float man = (float) ((x & 7u) | (exp ? 8u : 0u));
    return ldexpf(man, max((int) exp - 11, -10));
#elif defined(GGML_USE_HIP)
    const uint32_t mag = x & 0x7Fu;
    const uint32_t normal_bits = (mag << 20) + (119u << 23);
    float normal;
    memcpy(&normal, &normal_bits, sizeof(float));
    const float res = (mag < 8u) ? (float) mag * (1.0f / 1024.0f) : normal;
    return (x == 0x7Fu) ? 0.0f : res;
#else
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
#endif // defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
}

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#elif defined(__HIP_DEVICE_COMPILE__)
    // Use v_ldexp_f32 and inline constant -1 (0xFFFFFFFFu quiet NaN) to avoid holding 32-bit literals in VGPRs.
    const uint32_t exp = (x >> 3) & 0xFu;
    const float man = (float) ((x & 7u) | (exp ? 8u : 0u));
    float out = ldexpf(man, max((int) exp - 10, -9));
    uint32_t out_bits;
    memcpy(&out_bits, &out, sizeof(float));
    out_bits |= uint32_t(x & 0x80u) << 24;
    out_bits = ((x & 0x7Fu) == 0x7Fu) ? 0xFFFFFFFFu : out_bits;
    memcpy(&out, &out_bits, sizeof(float));
    return out;
#elif defined(GGML_USE_HIP)
    // Host side of a HIP build.
    return ggml_f8_e4m3_to_fp32(x);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
     return 0;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}

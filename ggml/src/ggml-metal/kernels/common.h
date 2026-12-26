#pragma once

#include "ggml-metal-impl.h"

#include <metal_stdlib>

#ifdef GGML_METAL_HAS_TENSOR
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define SWAP(x, y) { auto tmp = (x); (x) = (y); (y) = tmp; }

#define PAD2(x, n) (((x) + (n) - 1) & ~((n) - 1))

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

#define N_SIMDWIDTH 32 // assuming SIMD group size is 32

// ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
//
// cmd:
//   .../usr/bin/metal -dM -E -c                             ggml/src/ggml-metal/kernels/<src>.metal
//   .../usr/bin/metal -dM -E -c -target air64-apple-ios14.0 ggml/src/ggml-metal/kernels/<src>.metal
//
#if __METAL_VERSION__ < 310 && defined(GGML_METAL_HAS_BF16)
#undef GGML_METAL_HAS_BF16
#endif

#if defined(GGML_METAL_HAS_BF16)
typedef matrix<bfloat, 4, 4> bfloat4x4;
typedef matrix<bfloat, 2, 4> bfloat2x4;
#endif

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// E2M1 values, shared by MXFP4 and NVFP4
constexpr constant static float kvalues_mxfp4_f[16] = {
    0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

constexpr constant static float kvalues_jq2k_f[4] = {
    -18.f, -4.f, 8.f, 24.f
};

constexpr constant static float kvalues_jq3k_f[8] = {
    -51.f, -30.f, -16.f, -4.f, 7.f, 20.f, 36.f, 58.f
};

constexpr constant static float kvalues_jq4k_f[16] = {
    -127.f, -96.f, -78.f, -62.f, -47.f, -34.f, -22.f, -11.f, -1.f, 11.f, 23.f, 36.f, 51.f, 67.f, 85.f, 104.f
};

constexpr constant static float kvalues_jq5k_f[32] = {
    -117.f, -107.f, -96.f, -85.f, -75.f, -66.f, -59.f, -52.f, -46.f, -39.f, -33.f, -28.f, -22.f, -17.f, -12.f,  -7.f,
      -2.f,    3.f,   9.f,  14.f,  20.f,  26.f,  32.f,  39.f,  46.f,  53.f,  61.f,  69.f,  78.f,  87.f, 106.f, 114.f
};

constexpr constant static float kvalues_jq6k_f[64] = {
    -127.f, -122.f, -114.f, -109.f, -105.f, -99.f, -93.f, -88.f, -84.f, -80.f, -74.f, -70.f, -66.f, -62.f, -58.f, -54.f,
     -51.f,  -47.f,  -44.f,  -40.f,  -37.f, -34.f, -31.f, -28.f, -25.f, -22.f, -19.f, -16.f, -14.f, -11.f,  -8.f,  -5.f,
      -2.f,    0.f,    3.f,    6.f,    9.f,  12.f,  14.f,  17.f,  20.f,  23.f,  26.f,  30.f,  33.f,  36.f,  40.f,  43.f,
      47.f,   51.f,   55.f,   59.f,   64.f,  68.f,  72.f,  77.f,  81.f,  86.f,  91.f,  98.f, 102.f, 110.f, 116.f, 121.f
};

constexpr constant static float JQ2K_PHASE_F =  7.f;
constexpr constant static float JQ3K_PHASE_F =  5.f;
constexpr constant static float JQ4K_PHASE_F = 15.f;
constexpr constant static float JQ5K_PHASE_F = 12.f;
constexpr constant static float JQ6K_PHASE_F =  4.f;

static inline int best_index_int8(int n, constant float * val, float x) {
    // val is sorted, so x picks level i once it reaches the midpoint of val[i-1] and val[i].
    // n must be a power of 2
    const float x2 = x + x;
    int idx = 0;
    for (int step = n >> 1; step > 0; step >>= 1) {
        const int j = idx + step;
        idx = (x2 >= val[j-1] + val[j]) ? j : idx;
    }
    return idx;
}

static inline float e8m0_to_fp32(uint8_t x) {
    uint32_t bits;

    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    return as_type<float>(bits);
}

// UE4M3: unsigned, 4 exponent bits with bias 7, 3 mantissa bits - the NVFP4 sub-block scale
static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0x7F) {
        return 0.0f;
    }

    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;

    return e == 0 ? m*(1.0f/512.0f) : as_type<float>((uint32_t) (((e + 120) << 23) | (m << 20)));
}

// OCP FP8 E4M3 -> IEEE 754 half bit patterns (all 256 encodings are exact in fp16)
constexpr constant static uint16_t kvalues_f8_e4m3_h[256] = {
    0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300, 0x2400, 0x2480, 0x2500, 0x2580, 0x2600, 0x2680, 0x2700, 0x2780,
    0x2800, 0x2880, 0x2900, 0x2980, 0x2A00, 0x2A80, 0x2B00, 0x2B80, 0x2C00, 0x2C80, 0x2D00, 0x2D80, 0x2E00, 0x2E80, 0x2F00, 0x2F80,
    0x3000, 0x3080, 0x3100, 0x3180, 0x3200, 0x3280, 0x3300, 0x3380, 0x3400, 0x3480, 0x3500, 0x3580, 0x3600, 0x3680, 0x3700, 0x3780,
    0x3800, 0x3880, 0x3900, 0x3980, 0x3A00, 0x3A80, 0x3B00, 0x3B80, 0x3C00, 0x3C80, 0x3D00, 0x3D80, 0x3E00, 0x3E80, 0x3F00, 0x3F80,
    0x4000, 0x4080, 0x4100, 0x4180, 0x4200, 0x4280, 0x4300, 0x4380, 0x4400, 0x4480, 0x4500, 0x4580, 0x4600, 0x4680, 0x4700, 0x4780,
    0x4800, 0x4880, 0x4900, 0x4980, 0x4A00, 0x4A80, 0x4B00, 0x4B80, 0x4C00, 0x4C80, 0x4D00, 0x4D80, 0x4E00, 0x4E80, 0x4F00, 0x4F80,
    0x5000, 0x5080, 0x5100, 0x5180, 0x5200, 0x5280, 0x5300, 0x5380, 0x5400, 0x5480, 0x5500, 0x5580, 0x5600, 0x5680, 0x5700, 0x5780,
    0x5800, 0x5880, 0x5900, 0x5980, 0x5A00, 0x5A80, 0x5B00, 0x5B80, 0x5C00, 0x5C80, 0x5D00, 0x5D80, 0x5E00, 0x5E80, 0x5F00, 0x7E00,
    0x8000, 0x9800, 0x9C00, 0x9E00, 0xA000, 0xA100, 0xA200, 0xA300, 0xA400, 0xA480, 0xA500, 0xA580, 0xA600, 0xA680, 0xA700, 0xA780,
    0xA800, 0xA880, 0xA900, 0xA980, 0xAA00, 0xAA80, 0xAB00, 0xAB80, 0xAC00, 0xAC80, 0xAD00, 0xAD80, 0xAE00, 0xAE80, 0xAF00, 0xAF80,
    0xB000, 0xB080, 0xB100, 0xB180, 0xB200, 0xB280, 0xB300, 0xB380, 0xB400, 0xB480, 0xB500, 0xB580, 0xB600, 0xB680, 0xB700, 0xB780,
    0xB800, 0xB880, 0xB900, 0xB980, 0xBA00, 0xBA80, 0xBB00, 0xBB80, 0xBC00, 0xBC80, 0xBD00, 0xBD80, 0xBE00, 0xBE80, 0xBF00, 0xBF80,
    0xC000, 0xC080, 0xC100, 0xC180, 0xC200, 0xC280, 0xC300, 0xC380, 0xC400, 0xC480, 0xC500, 0xC580, 0xC600, 0xC680, 0xC700, 0xC780,
    0xC800, 0xC880, 0xC900, 0xC980, 0xCA00, 0xCA80, 0xCB00, 0xCB80, 0xCC00, 0xCC80, 0xCD00, 0xCD80, 0xCE00, 0xCE80, 0xCF00, 0xCF80,
    0xD000, 0xD080, 0xD100, 0xD180, 0xD200, 0xD280, 0xD300, 0xD380, 0xD400, 0xD480, 0xD500, 0xD580, 0xD600, 0xD680, 0xD700, 0xD780,
    0xD800, 0xD880, 0xD900, 0xD980, 0xDA00, 0xDA80, 0xDB00, 0xDB80, 0xDC00, 0xDC80, 0xDD00, 0xDD80, 0xDE00, 0xDE80, 0xDF00, 0x7E00,
};

static inline half f8_e4m3_to_fp16(uint8_t x) {
    return as_type<half>(kvalues_f8_e4m3_h[x]);
}

static inline float f8_e4m3_to_fp32(uint8_t x) {
    return (float) f8_e4m3_to_fp16(x);
}

static inline int f8_e4m3_round_to_nearest_even(float x) {
    return (int) rint(x);
}

// saturating conversion only; infinities and overflow clamp to +/-448
static inline uint8_t fp32_to_f8_e4m3(float x) {
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabs(x);

    if (isnan(x)) {
        return 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) f8_e4m3_round_to_nearest_even(x * 512.0f);
    }

    int exp;
    const float mantissa = frexp(x, exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = f8_e4m3_round_to_nearest_even((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
}

static inline float dot(float x, float y) {
    return x*y;
}

static inline float sum(float x) {
    return x;
}

static inline float sum(float4 x) {
    return x[0] + x[1] + x[2] + x[3];
}

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

constant float GELU_COEF_A     = 0.044715f;
constant float GELU_QUICK_COEF = -1.702f;
constant float SQRT_2_OVER_PI  = 0.79788456080286535587989211986876f;
constant float SQRT_2_INV      = 0.70710678118654752440084436210484f;

// based on Abramowitz and Stegun formula 7.1.26 or similar Hastings' approximation
// ref: https://www.johndcook.com/blog/python_erf/
constant float p_erf  = 0.3275911f;
constant float a1_erf = 0.254829592f;
constant float a2_erf = -0.284496736f;
constant float a3_erf = 1.421413741f;
constant float a4_erf = -1.453152027f;
constant float a5_erf = 1.061405429f;

template<typename T>
inline T erf_approx(T x) {
    T sign_x = sign(x);
    x = fabs(x);
    T t = 1.0f / (1.0f + p_erf * x);
    T y = 1.0f - (((((a5_erf * t + a4_erf) * t) + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x);
    return sign_x * y;
}

template <typename T> struct value_type;
template <> struct value_type<float4x4> { typedef float type; };
template <> struct value_type<half4x4>  { typedef half  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type<bfloat4x4> { typedef bfloat type; };
#endif

template <typename T> struct value_type_4x4;
template <> struct value_type_4x4<float>  { typedef float4x4 type; };
template <> struct value_type_4x4<half>   { typedef half4x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4x4<bfloat> { typedef bfloat4x4 type; };
#endif

template <typename T> struct value_type_2x4;
template <> struct value_type_2x4<float>  { typedef float2x4 type; };
template <> struct value_type_2x4<half>   { typedef half2x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2x4<bfloat> { typedef bfloat2x4 type; };
#endif

template <typename T> struct value_type_8x8;
template <> struct value_type_8x8<float>  { typedef simdgroup_float8x8 type; };
template <> struct value_type_8x8<half>   { typedef simdgroup_half8x8  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_8x8<bfloat> { typedef simdgroup_bfloat8x8 type; };
#endif

template <typename T> struct value_type_4;
template <> struct value_type_4<float>  { typedef float4 type; };
template <> struct value_type_4<half>   { typedef half4  type; };
template <> struct value_type_4<int32_t> { typedef int4 type; };
template <> struct value_type_4<uint8_t> { typedef uchar4 type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4<bfloat> { typedef bfloat4 type; };
#endif

template <typename T> struct value_type_2;
template <> struct value_type_2<float>  { typedef float2 type; };
template <> struct value_type_2<half>   { typedef half2  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2<bfloat> { typedef bfloat2 type; };
#endif

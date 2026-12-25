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

constexpr constant static float kvalues_tq1_g_gain[4] = {0.62f, 0.86f, 1.12f, 1.48f};
constexpr constant static float kvalues_tq1_g_scale[256] = {
    0.0248031411f, 0.0255299285f, 0.0262780134f, 0.0270480178f, 0.0278405845f, 0.0286563765f, 0.0294960719f, 0.0303603727f,
    0.03125f, 0.032165695f, 0.0331082232f, 0.0340783671f, 0.0350769386f, 0.0361047722f, 0.0371627212f, 0.0382516719f,
    0.0393725336f, 0.0405262373f, 0.0417137444f, 0.0429360531f, 0.0441941731f, 0.0454891622f, 0.0468220972f, 0.048194088f,
    0.0496062823f, 0.051059857f, 0.0525560267f, 0.0540960357f, 0.055681169f, 0.0573127531f, 0.0589921437f, 0.0607207455f,
    0.0625f, 0.06433139f, 0.0662164465f, 0.0681567341f, 0.0701538771f, 0.0722095445f, 0.0743254423f, 0.0765033439f,
    0.0787450671f, 0.0810524747f, 0.0834274888f, 0.0858721063f, 0.0883883461f, 0.0909783244f, 0.0936441943f, 0.0963881761f,
    0.0992125645f, 0.102119714f, 0.105112053f, 0.108192071f, 0.111362338f, 0.114625506f, 0.117984287f, 0.121441491f,
    0.125f, 0.12866278f, 0.132432893f, 0.136313468f, 0.140307754f, 0.144419089f, 0.148650885f, 0.153006688f,
    0.157490134f, 0.162104949f, 0.166854978f, 0.171744213f, 0.176776692f, 0.181956649f, 0.187288389f, 0.192776352f,
    0.198425129f, 0.204239428f, 0.210224107f, 0.216384143f, 0.222724676f, 0.229251012f, 0.235968575f, 0.242882982f,
    0.25f, 0.25732556f, 0.264865786f, 0.272626936f, 0.280615509f, 0.288838178f, 0.297301769f, 0.306013376f,
    0.314980268f, 0.324209899f, 0.333709955f, 0.343488425f, 0.353553385f, 0.363913298f, 0.374576777f, 0.385552704f,
    0.396850258f, 0.408478856f, 0.420448214f, 0.432768285f, 0.445449352f, 0.458502024f, 0.47193715f, 0.485765964f,
    0.5f, 0.51465112f, 0.529731572f, 0.545253873f, 0.561231017f, 0.577676356f, 0.594603539f, 0.612026751f,
    0.629960537f, 0.648419797f, 0.66741991f, 0.68697685f, 0.707106769f, 0.727826595f, 0.749153554f, 0.771105409f,
    0.793700516f, 0.816957712f, 0.840896428f, 0.865536571f, 0.890898705f, 0.917004049f, 0.9438743f, 0.971531928f,
    1.0f, 1.02930224f, 1.05946314f, 1.09050775f, 1.12246203f, 1.15535271f, 1.18920708f, 1.2240535f,
    1.25992107f, 1.29683959f, 1.33483982f, 1.3739537f, 1.41421354f, 1.45565319f, 1.49830711f, 1.54221082f,
    1.58740103f, 1.63391542f, 1.68179286f, 1.73107314f, 1.78179741f, 1.8340081f, 1.8877486f, 1.94306386f,
    2.0f, 2.05860448f, 2.11892629f, 2.18101549f, 2.24492407f, 2.31070542f, 2.37841415f, 2.448107f,
    2.51984215f, 2.59367919f, 2.66967964f, 2.7479074f, 2.82842708f, 2.91130638f, 2.99661422f, 3.08442163f,
    3.17480206f, 3.26783085f, 3.36358571f, 3.46214628f, 3.56359482f, 3.6680162f, 3.7754972f, 3.88612771f,
    4.0f, 4.11720896f, 4.23785257f, 4.36203098f, 4.48984814f, 4.62141085f, 4.75682831f, 4.89621401f,
    5.0396843f, 5.18735838f, 5.33935928f, 5.4958148f, 5.65685415f, 5.82261276f, 5.99322844f, 6.16884327f,
    6.34960413f, 6.5356617f, 6.72717142f, 6.92429256f, 7.12718964f, 7.33603239f, 7.5509944f, 7.77225542f,
    8.0f, 8.23441792f, 8.47570515f, 8.72406197f, 8.97969627f, 9.24282169f, 9.51365662f, 9.79242802f,
    10.0793686f, 10.3747168f, 10.6787186f, 10.9916296f, 11.3137083f, 11.6452255f, 11.9864569f, 12.3376865f,
    12.6992083f, 13.0713234f, 13.4543428f, 13.8485851f, 14.2543793f, 14.6720648f, 15.1019888f, 15.5445108f,
    16.0f, 16.4688358f, 16.9514103f, 17.4481239f, 17.9593925f, 18.4856434f, 19.0273132f, 19.584856f,
    20.1587372f, 20.7494335f, 21.3574371f, 21.9832592f, 22.6274166f, 23.290451f, 23.9729137f, 24.6753731f,
    25.3984165f, 26.1426468f, 26.9086857f, 27.6971703f, 28.5087585f, 29.3441296f, 30.2039776f, 31.0890217f,
    32.0f, 32.9376717f, 33.9028206f, 34.8962479f, 35.9187851f, 36.9712868f, 38.0546265f, 39.1697121f
};
constexpr constant static uchar kvalues_tq1_g_pow3[5] = {1, 3, 9, 27, 81};

constexpr constant static float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

// E2M1 values, shared by MXFP4 and NVFP4
constexpr constant static float kvalues_mxfp4_f[16] = {
    0, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

static inline int best_index_int8(int n, constant float * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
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

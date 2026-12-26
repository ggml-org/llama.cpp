#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64

// GQA-grouped split-KV decode: KV rows per tile, max query heads per KV head
#define GGML_FA_GRP_T    32
#define GGML_FA_GRP_GMAX 16
#if !defined(__ARM_FEATURE_SVE) && (defined(__AVX512F__) || (defined(__AVX__) && defined(__FMA__)) || (defined(__ARM_NEON) && defined(__aarch64__) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE)))
#define GGML_FA_GRP_SIMD
#endif

static inline bool ggml_fa_split_kv(const struct ggml_tensor * dst) {
    return !dst->src[5] && dst->src[0]->ne[1] == 1 && dst->src[0]->type == GGML_TYPE_F32 &&
           dst->src[1]->type == dst->src[2]->type && dst->src[1]->ne[1] >= 512;
}

// Scores for up to eight heads at a time, plus one accumulator per head.
static inline size_t ggml_fa_group_scratch(const struct ggml_tensor * dst) {
#ifdef GGML_FA_GRP_SIMD
    const struct ggml_tensor * q = dst->src[0];
    const struct ggml_tensor * k = dst->src[1];
    const struct ggml_tensor * v = dst->src[2];
    if (ggml_fa_split_kv(dst) && k->type == GGML_TYPE_F16 && k->ne[2] == v->ne[2] &&
        q->ne[2] > k->ne[2] && k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 && !dst->src[6]) {
        const int64_t group = q->ne[2]/k->ne[2];
        float max_bias, logit_softcap;
        memcpy(&max_bias,      dst->op_params + 1, sizeof(float));
        memcpy(&logit_softcap, dst->op_params + 2, sizeof(float));
        if (group <= GGML_FA_GRP_GMAX && max_bias == 0.0f && logit_softcap == 0.0f) {
            return MIN(group, 8)*GGML_FA_GRP_T + group*v->ne[0];
        }
    }
#else
    GGML_UNUSED(dst);
#endif
    return 0;
}

#ifdef __cplusplus

#include <utility>

// convenience functions/macros for use in template calls
// note: these won't be required after the 'traits' lookup table is used.
static inline ggml_fp16_t f32_to_f16(float x) {
    return GGML_CPU_FP32_TO_FP16(x);
}

static inline float f16_to_f32(ggml_fp16_t x) {
    return GGML_CPU_FP16_TO_FP32(x);
}

static inline ggml_bf16_t f32_to_bf16(float x) {
    return GGML_FP32_TO_BF16(x);
}

static inline float bf16_to_f32(ggml_bf16_t x) {
    return GGML_BF16_TO_FP32(x);
}

static inline float i32_to_f32(int32_t x) {
    return x;
}

static inline int32_t f32_to_i32(float x) {
    return x;
}

static inline float f32_to_f32(float x) {
    return x;
}

static inline float f8_e4m3_to_f32(ggml_fp8_e4m3_t x) {
    return ggml_f8_e4m3_to_fp32(x.bits);
}

static inline ggml_fp8_e4m3_t f32_to_f8_e4m3(float x) {
    return { ggml_fp32_to_f8_e4m3(x) };
}

// TODO - merge this into the traits table, after using row-based conversions
template <class T>
struct type_conversion_table;

template <>
struct type_conversion_table<ggml_fp16_t> {
    static constexpr float (*to_f32)(ggml_fp16_t) = f16_to_f32;
    static constexpr ggml_fp16_t (*from_f32)(float) = f32_to_f16;
};

template <>
struct type_conversion_table<float> {
    static constexpr float (*to_f32)(float) = f32_to_f32;
    static constexpr float (*from_f32)(float) = f32_to_f32;
};

template <>
struct type_conversion_table<ggml_bf16_t> {
    static constexpr float (*to_f32)(ggml_bf16_t) = bf16_to_f32;
    static constexpr ggml_bf16_t (*from_f32)(float) = f32_to_bf16;
};

template <>
struct type_conversion_table<ggml_fp8_e4m3_t> {
    static constexpr float (*to_f32)(ggml_fp8_e4m3_t) = f8_e4m3_to_f32;
    static constexpr ggml_fp8_e4m3_t (*from_f32)(float) = f32_to_f8_e4m3;
};

template <>
struct type_conversion_table<int32_t> {
    static constexpr float (*to_f32)(int32_t) = i32_to_f32;
    static constexpr int32_t (*from_f32)(float) = f32_to_i32;
};

static std::pair<int64_t, int64_t> get_thread_range(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nr  = ggml_nrows(src0);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    return {ir0, ir1};
}

struct ggml_fa_tile_config {
    static constexpr size_t Q  = GGML_FA_TILE_Q;
    static constexpr size_t KV = GGML_FA_TILE_KV;
};

#endif

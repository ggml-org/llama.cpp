#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ops.h"
#include "simd-mappings.h"

#include <limits.h>

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64

#define GGML_LI_TILE_Q      64
#define GGML_LI_TILE_KV     32
#define GGML_LI_MIN_KV_TILE 16
#define GGML_LI_MIN_TILE_M   8

static inline bool ggml_li_can_tile(int64_t n_embd, int64_t n_head, int64_t n_tokens, int64_t n_kv) {
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE)
    // RVV simd_gemm indexes the K tile with int arithmetic.
    return n_embd > 0 && n_embd <= INT_MAX / GGML_LI_TILE_KV
        && n_head > 0 && n_head <= GGML_LI_TILE_Q
        && n_tokens > 0 && n_kv >= GGML_LI_MIN_KV_TILE
        && (n_tokens >= GGML_LI_MIN_TILE_M || n_tokens * n_head >= GGML_LI_MIN_TILE_M);
#else
    GGML_UNUSED(n_embd);
    GGML_UNUSED(n_head);
    GGML_UNUSED(n_tokens);
    GGML_UNUSED(n_kv);
    return false;
#endif // defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE)
}

static inline uint64_t ggml_li_tiled_work_floats(int64_t n_embd) {
    return (uint64_t) (GGML_LI_TILE_KV + GGML_LI_TILE_Q + 1) * (uint64_t) n_embd +
           (uint64_t) GGML_LI_TILE_Q * (uint64_t) GGML_LI_TILE_KV;
}

static inline bool ggml_li_tiled_work_bytes(int64_t n_embd, int n_tasks, size_t * out_bytes) {
    if (n_embd <= 0 || n_embd > INT_MAX / GGML_LI_TILE_KV || n_tasks <= 0) {
        return false;
    }

    const uint64_t floats = ggml_li_tiled_work_floats(n_embd);
    const uint64_t padded_floats = floats + CACHE_LINE_SIZE_F32;
    if (padded_floats > (uint64_t) (SIZE_MAX / sizeof(float)) / (uint64_t) n_tasks) {
        return false;
    }

    *out_bytes = (size_t) floats * sizeof(float) * (size_t) n_tasks;
    return true;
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

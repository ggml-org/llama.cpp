#include "types.glsl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8
// weight scale in data_fuse0; _VEC: per-output (dense) / per-expert (id), else scalar;
// _2D (id only): per-channel-per-expert [n_out, n_expert]
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE 0x10
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC 0x20
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D 0x40

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
#if defined(A_TYPEV4)
layout (binding = 0) readonly buffer AV4 {A_TYPEV4 data_a_v4[];};
#endif
#if defined(A_TYPE_PACKED16)
layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32[];};
#endif

layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
#ifdef B_TYPEV2
layout (binding = 1) readonly buffer BV2 {B_TYPEV2 data_b_v2[];};
#endif
#ifdef B_TYPEV4
layout (binding = 1) readonly buffer BV4 {B_TYPEV4 data_b_v4[];};
#endif

#ifdef MAT_VEC_BF16_INPUT
layout (constant_id = 3) const bool B_IS_BF16 = false;
#ifdef USE_NATIVE_BF16
layout (binding = 1) readonly buffer B_BF16 {bfloat16_t data_b_bf16[];};
layout (binding = 1) readonly buffer BV2_BF16 {bf16vec2 data_b_bf16_v2[];};
layout (binding = 1) readonly buffer BV4_BF16 {bf16vec4 data_b_bf16_v4[];};
#else
layout (binding = 1) readonly buffer B_BF16 {uint16_t data_b_bf16[];};
layout (binding = 1) readonly buffer BV2_BF16 {u16vec2 data_b_bf16_v2[];};
layout (binding = 1) readonly buffer BV4_BF16 {u16vec4 data_b_bf16_v4[];};
#endif
#endif

#ifndef MMQ
float load_b_scalar(uint idx) {
#ifdef MAT_VEC_BF16_INPUT
    if (B_IS_BF16) {
#ifdef USE_NATIVE_BF16
        return float(data_b_bf16[idx]);
#else
        return bf16_to_fp32(uint32_t(data_b_bf16[idx]));
#endif
    }
#endif
    return float(data_b[idx]);
}

#ifdef B_TYPEV2
vec2 load_b_vec2(uint idx) {
#ifdef MAT_VEC_BF16_INPUT
    if (B_IS_BF16) {
#ifdef USE_NATIVE_BF16
        return vec2(data_b_bf16_v2[idx]);
#else
        return uintBitsToFloat(uvec2(data_b_bf16_v2[idx]) << 16);
#endif
    }
#endif
    return vec2(data_b_v2[idx]);
}
#endif

#ifdef B_TYPEV4
vec4 load_b_vec4(uint idx) {
#ifdef MAT_VEC_BF16_INPUT
    if (B_IS_BF16) {
#ifdef USE_NATIVE_BF16
        return vec4(data_b_bf16_v4[idx]);
#else
        return uintBitsToFloat(uvec4(data_b_bf16_v4[idx]) << 16);
#endif
    }
#endif
    return vec4(data_b_v4[idx]);
}
#endif
#endif

layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};

#if defined(DATA_D_BF16)
// bf16 dst: D and any fused bias/scale operands carry bf16, the f32 weight scale needs its own view
layout (binding = 3) readonly buffer Fuse0f { float data_fuse0f[]; };
#ifdef USE_NATIVE_BF16
#define FUSE_READ(x) float(x)
#else
#define FUSE_READ(x) bf16_to_fp32(uint32_t(x))
#endif
#define WEIGHT_SCALE_READ(idx) data_fuse0f[idx]
#else
#define FUSE_READ(x) float(x)
#define WEIGHT_SCALE_READ(idx) data_fuse0[idx]
#endif

layout (binding = 3) readonly buffer Fuse0 {D_TYPE data_fuse0[];};
layout (binding = 4) readonly buffer Fuse1 {D_TYPE data_fuse1[];};

#ifdef MUL_MAT_ID
layout (binding = 5) readonly buffer IDS {int data_ids[];};
#endif


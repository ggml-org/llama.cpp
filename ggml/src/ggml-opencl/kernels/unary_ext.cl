#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// Extended elementwise unary ops, same variant shape as abs.cl:
//   f32, f32_4 (vec4), f16, f16_4 (vec4), f32_nc, f16_nc (stride-addressed).
//
//   sgn, step, elu, hardswish, hardsigmoid, floor, ceil, round, trunc.
//
// Semantics match the ggml CPU reference (ggml.c). Values are computed in float
// (the f16 variants read/write half and convert), so the conditional ops match
// the CPU bit-for-bit within tolerance. SEXPR is the scalar form, VEXPR the
// float4 form (vector ternaries need select()).
//------------------------------------------------------------------------------

// exp(x) - 1, accurate as x -> 0. The builtin expm1 loses its relative precision
// near 0 on Adreno (ELU of inputs around -1e-5 failed at 1.2-1.4e-5 NMSE on the
// X2-90, 840 and 850), so use the Taylor series up to x^8 for |x| <= 0.5, as the
// Metal backend does.
inline float expm1_acc(float x) {
    float p = 1.0f / 40320.0f;
    p = p * x + 1.0f / 5040.0f;
    p = p * x + 1.0f / 720.0f;
    p = p * x + 1.0f / 120.0f;
    p = p * x + 1.0f / 24.0f;
    p = p * x + 1.0f / 6.0f;
    p = p * x + 1.0f / 2.0f;
    p = p * x + 1.0f;
    return fabs(x) <= 0.5f ? x * p : expm1(x);
}

inline float4 expm1_acc4(float4 x) {
    float4 p = (float4)(1.0f / 40320.0f);
    p = p * x + 1.0f / 5040.0f;
    p = p * x + 1.0f / 720.0f;
    p = p * x + 1.0f / 120.0f;
    p = p * x + 1.0f / 24.0f;
    p = p * x + 1.0f / 6.0f;
    p = p * x + 1.0f / 2.0f;
    p = p * x + 1.0f;
    return select(expm1(x), x * p, fabs(x) <= 0.5f);
}

#define UNARY_EXT(NAME, SEXPR, VEXPR)                                           \
kernel void kernel_##NAME##_f32(                                               \
        global const float * src0, ulong offset0,                             \
        global       float * dst,  ulong offsetd) {                           \
    src0 = (global float*)((global char*)src0 + offset0);                     \
    dst  = (global float*)((global char*)dst  + offsetd);                     \
    float x = src0[get_global_id(0)];                                         \
    dst[get_global_id(0)] = (SEXPR);                                          \
}                                                                             \
kernel void kernel_##NAME##_f32_4(                                            \
        global const float4 * src0, ulong offset0,                           \
        global       float4 * dst,  ulong offsetd) {                         \
    src0 = (global float4*)((global char*)src0 + offset0);                   \
    dst  = (global float4*)((global char*)dst  + offsetd);                   \
    float4 x = src0[get_global_id(0)];                                       \
    dst[get_global_id(0)] = (VEXPR);                                         \
}                                                                             \
kernel void kernel_##NAME##_f16(                                             \
        global const half * src0, ulong offset0,                            \
        global       half * dst,  ulong offsetd) {                          \
    src0 = (global half*)((global char*)src0 + offset0);                    \
    dst  = (global half*)((global char*)dst  + offsetd);                    \
    float x = src0[get_global_id(0)];                                       \
    dst[get_global_id(0)] = (SEXPR);                                        \
}                                                                            \
kernel void kernel_##NAME##_f16_4(                                          \
        global const half4 * src0, ulong offset0,                          \
        global       half4 * dst,  ulong offsetd) {                        \
    src0 = (global half4*)((global char*)src0 + offset0);                  \
    dst  = (global half4*)((global char*)dst  + offsetd);                  \
    float4 x = convert_float4(src0[get_global_id(0)]);                     \
    dst[get_global_id(0)] = convert_half4(VEXPR);                          \
}                                                                           \
kernel void kernel_##NAME##_f32_nc(                                         \
        global const char * src0, ulong offset0,                          \
        global       char * dst,  ulong offsetd,                          \
        int ne00, ulong nb00, ulong nb01, ulong nb02, ulong nb03,         \
        ulong nb0, ulong nb1, ulong nb2, ulong nb3) {                     \
    src0 = src0 + offset0; dst = dst + offsetd;                            \
    const int i3 = get_group_id(2);                                       \
    const int i2 = get_group_id(1);                                       \
    const int i1 = get_group_id(0);                                       \
    for (int i0 = get_local_id(0); i0 < ne00; i0 += get_local_size(0)) {  \
        float x = *(global const float *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00); \
        *(global float *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0) = (SEXPR);            \
    }                                                                     \
}                                                                         \
kernel void kernel_##NAME##_f16_nc(                                       \
        global const char * src0, ulong offset0,                        \
        global       char * dst,  ulong offsetd,                        \
        int ne00, ulong nb00, ulong nb01, ulong nb02, ulong nb03,       \
        ulong nb0, ulong nb1, ulong nb2, ulong nb3) {                   \
    src0 = src0 + offset0; dst = dst + offsetd;                          \
    const int i3 = get_group_id(2);                                     \
    const int i2 = get_group_id(1);                                     \
    const int i1 = get_group_id(0);                                     \
    for (int i0 = get_local_id(0); i0 < ne00; i0 += get_local_size(0)) {\
        float x = *(global const half *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00); \
        *(global half *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0) = (SEXPR);            \
    }                                                                   \
}

UNARY_EXT(log,          log(x),                                            log(x))
UNARY_EXT(sgn,          sign(x),                                           sign(x))
UNARY_EXT(step,         x > 0.0f ? 1.0f : 0.0f,                            select((float4)0.0f, (float4)1.0f, x > 0.0f))
UNARY_EXT(elu,          x > 0.0f ? x : expm1_acc(x),                       select(expm1_acc4(x), x, x > 0.0f))
UNARY_EXT(hardswish,    x * fmin(1.0f, fmax(0.0f, (x + 3.0f) / 6.0f)),     x * fmin((float4)1.0f, fmax((float4)0.0f, (x + 3.0f) / 6.0f)))
UNARY_EXT(hardsigmoid,  fmin(1.0f, fmax(0.0f, (x + 3.0f) / 6.0f)),         fmin((float4)1.0f, fmax((float4)0.0f, (x + 3.0f) / 6.0f)))
UNARY_EXT(floor,        floor(x),                                          floor(x))
UNARY_EXT(ceil,         ceil(x),                                           ceil(x))
UNARY_EXT(round,        round(x),                                          round(x))
UNARY_EXT(trunc,        trunc(x),                                          trunc(x))

// xielu has more args, cannot fit in UNARY_EXT
inline float xielu(float x, float alpha_n, float alpha_p, float beta, float eps) {
    return x > 0.0f ? alpha_p*x*x + beta*x : (expm1(fmin(x, eps)) - x)*alpha_n + beta*x;
}

#define XIELU_KERNEL(NAME, TYPE)                                                      \
kernel void kernel_xielu_##NAME(                                                      \
        global const char * src0, ulong offset0,                                      \
        global       char * dst,  ulong offsetd,                                      \
        int ne00, ulong nb00, ulong nb01, ulong nb02, ulong nb03,                     \
        ulong nb0, ulong nb1, ulong nb2, ulong nb3,                                   \
        float alpha_n, float alpha_p, float beta, float eps) {                        \
    const size_t i3 = get_group_id(2);                                                \
    const size_t i2 = get_group_id(1);                                                \
    const size_t i1 = get_group_id(0);                                                \
    src0 += offset0 + i3*nb03 + i2*nb02 + i1*nb01;                                    \
    dst  += offsetd + i3*nb3  + i2*nb2  + i1*nb1;                                     \
    for (size_t i0 = get_local_id(0); i0 < (size_t) ne00; i0 += get_local_size(0)) {  \
        const float x = *(global const TYPE *)(src0 + i0*nb00);                       \
        *(global TYPE *)(dst + i0*nb0) = xielu(x, alpha_n, alpha_p, beta, eps);       \
    }                                                                                 \
}

XIELU_KERNEL(f32, float)
XIELU_KERNEL(f16, half)

#include "matmul-internal.h"
#include "matmul-hmx-w8a8.h"
#include "matmul-hmx-f16.h"
#include "matmul-hvx.h"

// --- Shared LUTs ---

// vdelta control to expand first 32 e8m0 values into 32 uint32 elements
const uint8_t __attribute__((aligned(128))) expand_x32_e8m0[128] = {
    0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00, 0x00,
    0x00, 0x11, 0x10, 0x10, 0x10, 0x02, 0x00, 0x04, 0x00, 0x01, 0x02, 0x08, 0x08, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04,
    0x00, 0x00, 0x22, 0x20, 0x20, 0x20, 0x21, 0x22, 0x20, 0x24, 0x04, 0x00, 0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x02,
    0x00, 0x04, 0x00, 0x11, 0x12, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08,
    0x01, 0x02, 0x00, 0x04, 0x44, 0x40, 0x40, 0x40, 0x41, 0x40, 0x40, 0x40, 0x42, 0x40, 0x44, 0x40, 0x41, 0x42, 0x48,
    0x48, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x12, 0x10, 0x10, 0x10, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00,
    0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x22, 0x20, 0x24, 0x20, 0x21, 0x22, 0x20, 0x20,
};

// IQ4_NL dequantization LUT: maps 4-bit index (0-15) to int8 kvalue
// kvalues: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0, 0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0,
    0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
};

const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_lut[] = {
    0,    0, 1,    0, 2,    0, 3, 0, 4, 0, 6, 0, 8, 0, 12, 0, 0, 0, 0xff, 0, 0xfe, 0, 0xfd, 0, 0xfc, 0,
    0xfa, 0, 0xf8, 0, 0xf4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0,
};

#include "iq2xxs-tables.h"

const uint8_t * iq2xxs_vtcm_lut;

_Static_assert((HTP_IQ2XXS_GRID_COPIES & (HTP_IQ2XXS_GRID_COPIES - 1)) == 0, "grid copies must be a power of 2");

// VTCM layout: nibble table, per-lane grid copy offsets, then HTP_IQ2XXS_GRID_COPIES skewed grid copies
void iq2xxs_lut_copy(uint8_t * restrict lut) {
    uint16_t __attribute__((aligned(VLEN))) lane_off[HTP_IQ2XXS_LANE_OFF_BYTES / sizeof(uint16_t)];
    for (uint32_t h = 0; h < HTP_IQ2XXS_LANE_OFF_BYTES / sizeof(uint16_t); h++) {
        lane_off[h] = (h & (HTP_IQ2XXS_GRID_COPIES - 1)) * HTP_IQ2XXS_GRID_STRIDE;
    }

    for (uint32_t i = 0; i < HTP_IQ2XXS_NIBBLE_BYTES / VLEN; i++) {
        hvx_vmem(lut + i * VLEN) = hvx_vmem(htp_iq2xxs_lut + i * VLEN);
    }
    hvx_vmem(lut + HTP_IQ2XXS_NIBBLE_BYTES) = hvx_vmem(lane_off);

    HVX_Vector v_grid[HTP_IQ2XXS_GRID_BYTES / VLEN];
    for (uint32_t i = 0; i < HTP_IQ2XXS_GRID_BYTES / VLEN; i++) {
        v_grid[i] = hvx_vmem(htp_iq2xxs_lut + HTP_IQ2XXS_NIBBLE_BYTES + i * VLEN);
    }
    for (uint32_t c = 0; c < HTP_IQ2XXS_GRID_COPIES; c++) {
        for (uint32_t i = 0; i < HTP_IQ2XXS_GRID_BYTES / VLEN; i++) {
            hvx_vmemu(lut + HTP_IQ2XXS_GRID_OFF + c * HTP_IQ2XXS_GRID_STRIDE + i * VLEN) = v_grid[i];
        }
    }

    iq2xxs_vtcm_lut = lut;
}

// --- Shared Fused RMSNorm Helpers ---

__attribute__((noinline)) void hvx_rms_norm_mul_rows_f32(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_valid,
        const float * restrict vtcm_norm,
        float norm_eps) {
    const HVX_Vector * restrict v_w = (const HVX_Vector *) vtcm_norm;
    const int nvec = (int) (k_valid / VLEN_FP32);
    const int nloe = (int) (k_valid % VLEN_FP32);
    const HVX_Vector denom_v   = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (int32_t) k_valid));
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(norm_eps);

    for (uint32_t rr = 0; rr < valid_rows; ++rr) {
        HVX_Vector * restrict v_row = (HVX_Vector *) (curr_buf + rr * row_bytes);

        HVX_Vector sum_v = Q6_V_vzero();
        #pragma unroll(4)
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector v1 = v_row[i];
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP32);
            HVX_Vector v1 = Q6_V_vand_QV(bmask, v_row[nvec]);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        }

        sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));

        #pragma unroll(4)
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_row[i], scale_v));
            v_row[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, v_w[i]));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP32);
            HVX_Vector v1 = Q6_V_vand_QV(bmask, v_row[nvec]);
            HVX_Vector s  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            hvx_vec_store_a(&v_row[nvec], nloe * SIZEOF_FP32, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, v_w[nvec])));
        }
    }
}

__attribute__((noinline)) void hvx_rms_norm_mul_rows_f16(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_valid,
        const float * restrict vtcm_norm,
        float norm_eps) {
    const HVX_Vector * restrict v_w = (const HVX_Vector *) vtcm_norm;
    const int nvec = (int) (k_valid / VLEN_FP16);
    const int nloe = (int) (k_valid % VLEN_FP16);
    const HVX_Vector denom_v   = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (int32_t) k_valid));
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(norm_eps);

    for (uint32_t rr = 0; rr < valid_rows; ++rr) {
        HVX_Vector * restrict v_row = (HVX_Vector *) (curr_buf + rr * row_bytes);

#if __HVX_ARCH__ >= 79
        HVX_VectorPair sum_p = Q6_W_vzero();
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector v = v_row[i];
            sum_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v, v);
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
            HVX_Vector v = Q6_V_vand_QV(bmask, v_row[nvec]);
            sum_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v, v);
        }
        HVX_Vector sum_v = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p));
#else
        HVX_Vector sum0 = Q6_V_vzero();
        HVX_Vector sum1 = Q6_V_vzero();
        for (int i = 0; i < nvec; ++i) {
            HVX_Vector v = v_row[i];
            HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
            HVX_Vector v = Q6_V_vand_QV(bmask, v_row[nvec]);
            HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
            sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
            sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
        }
        HVX_Vector sum_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1));
#endif
        sum_v = hvx_vec_reduce_sum_f32(sum_v);
        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));

        for (int i = 0; i < nvec; ++i) {
            HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v_row[i]);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v));
            HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_w[2 * i]));
            HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_w[2 * i + 1]));
            v_row[i] = hvx_vec_f32_to_f16_shuff(r0, r1);
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
            HVX_Vector v1 = Q6_V_vand_QV(bmask, v_row[nvec]);
            HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v1);
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v));
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v));
            HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_w[2 * nvec]));
            HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_w[2 * nvec + 1]));
            hvx_vec_store_a(&v_row[nvec], nloe * SIZEOF_FP16, hvx_vec_f32_to_f16_shuff(r0, r1));
        }
    }
}

// --- Shared HMX GLU Store & Dispatch Helpers ---

static inline HVX_Vector hmx_glu_geglu_arg_f16(HVX_Vector x) {
    // 0.5 * x * (1 + tanh(inner)) = x * sigmoid(2 * inner)
    const HVX_Vector v_c0 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f);
    const HVX_Vector x2   = hvx_vec_mul_f16_f16(x, x);
    const HVX_Vector poly = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(x2, v_c0), v_c1);
    return hvx_vec_mul_f16_f16(x, poly);
}

static inline HVX_Vector hmx_glu_geglu_arg_f32(HVX_Vector x) {
    const HVX_Vector v_c0 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f);
    const HVX_Vector x2   = hvx_vec_mul_f32_f32(x, x);
    const HVX_Vector poly = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x2, v_c0), v_c1);
    return hvx_vec_mul_f32_f32(x, poly);
}

#define HMX_GLU_ARG_SWIGLU_F16(x)       (x)
#define HMX_GLU_ARG_SWIGLU_F32(x)       (x)
#define HMX_GLU_ARG_GEGLU_F16(x)        hmx_glu_geglu_arg_f16(x)
#define HMX_GLU_ARG_GEGLU_F32(x)        hmx_glu_geglu_arg_f32(x)
#define HMX_GLU_ARG_GEGLU_QUICK_F16(x)  hvx_vec_mul_f16_f16((x), hvx_vec_splat_f16(1.702f))
#define HMX_GLU_ARG_GEGLU_QUICK_F32(x)  hvx_vec_mul_f32_f32((x), hvx_vec_splat_f32(1.702f))

// Sigmoid-based GLU stores: out = g * sigmoid(ARG(g)) * u (vtcm_res_out is always 128B aligned).
#define DEFINE_HMX_SIG_GLU_STORE(NAME, ARG_F16, ARG_F32)                                                         \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_tail_f16(                                           \
        void * restrict dst_ptr,                                                                                 \
        size_t dst_stride,                                                                                       \
        const HVX_Vector * restrict g_hf,                                                                        \
        const HVX_Vector * restrict u_hf,                                                                        \
        uint32_t rows_and_bytes) {                                                                               \
    __fp16 * restrict dst         = (__fp16 *) dst_ptr;                                                          \
    const uint32_t    valid_rows  = rows_and_bytes >> 16;                                                        \
    const size_t      valid_bytes = rows_and_bytes & 0xffffu;                                                    \
    _Pragma("clang loop pipeline(disable) unroll(disable)")                                                      \
    for (uint32_t k = 0; k < valid_rows; ++k) {                                                                  \
        const HVX_Vector g   = g_hf[k];                                                                          \
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(ARG_F16(g));                                             \
        const HVX_Vector out = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g, sig), u_hf[k]);                        \
        hvx_vec_store_u(dst + k * dst_stride, valid_bytes, out);                                                 \
    }                                                                                                            \
}                                                                                                                \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_quad_f16(                                           \
        void * restrict dst_ptr,                                                                                 \
        size_t dst_stride,                                                                                       \
        const HVX_Vector * restrict g_hf,                                                                        \
        const HVX_Vector * restrict u_hf,                                                                        \
        uint32_t valid_rows) {                                                                                   \
    __fp16 * restrict dst = (__fp16 *) dst_ptr;                                                                  \
    if (valid_rows == 4u) {                                                                                      \
        const HVX_Vector     g0  = g_hf[0];                                                                      \
        const HVX_Vector     g1  = g_hf[1];                                                                      \
        const HVX_VectorPair s01 = hvx_vec_fast_sigmoid_f16_pair(ARG_F16(g0), ARG_F16(g1));                      \
        hvx_vmem(dst + 0 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g0, Q6_V_lo_W(s01)), u_hf[0]);  \
        hvx_vmem(dst + 1 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g1, Q6_V_hi_W(s01)), u_hf[1]);  \
        const HVX_Vector     g2  = g_hf[2];                                                                      \
        const HVX_Vector     g3  = g_hf[3];                                                                      \
        const HVX_VectorPair s23 = hvx_vec_fast_sigmoid_f16_pair(ARG_F16(g2), ARG_F16(g3));                      \
        hvx_vmem(dst + 2 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g2, Q6_V_lo_W(s23)), u_hf[2]);  \
        hvx_vmem(dst + 3 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g3, Q6_V_hi_W(s23)), u_hf[3]);  \
        return;                                                                                                  \
    }                                                                                                            \
    hmx_glu_##NAME##_store_tail_f16(dst, dst_stride, g_hf, u_hf, (valid_rows << 16) | 128u);                     \
}                                                                                                                \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_tail_f32(                                           \
        void * restrict dst_ptr,                                                                                 \
        size_t dst_stride,                                                                                       \
        const HVX_Vector * restrict g_q,                                                                         \
        const HVX_Vector * restrict u_q,                                                                         \
        uint32_t rows_and_bytes) {                                                                               \
    float * restrict dst         = (float *) dst_ptr;                                                            \
    const uint32_t   valid_rows  = rows_and_bytes >> 16;                                                         \
    const size_t     valid_bytes = rows_and_bytes & 0xffffu;                                                     \
    const HVX_Vector v_one       = hvx_vec_splat_f32(1.0f);                                                      \
    const HVX_Vector v_max_exp   = hvx_vec_splat_f32(87.0f);                                                     \
    const HVX_Vector v_min_exp   = hvx_vec_splat_f32(-87.0f);                                                    \
    _Pragma("clang loop unroll(disable)")                                                                        \
    for (uint32_t k = 0; k < valid_rows; ++k) {                                                                  \
        const HVX_Vector g   = g_q[k];                                                                           \
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard(ARG_F32(g), v_one, v_max_exp, v_min_exp);          \
        const HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g, sig), u_q[k]);                         \
        hvx_vec_store_u(dst + k * dst_stride, valid_bytes, out);                                                 \
    }                                                                                                            \
}                                                                                                                \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_quad_f32(                                           \
        void * restrict dst_ptr,                                                                                 \
        size_t dst_stride,                                                                                       \
        const HVX_Vector * restrict g_q,                                                                         \
        const HVX_Vector * restrict u_q,                                                                         \
        uint32_t valid_rows) {                                                                                   \
    float * restrict dst       = (float *) dst_ptr;                                                              \
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);                                                        \
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);                                                       \
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);                                                      \
    if (valid_rows == 4u) {                                                                                      \
        const HVX_Vector     g0  = g_q[0];                                                                       \
        const HVX_Vector     g1  = g_q[1];                                                                       \
        const HVX_VectorPair s01 = hvx_vec_fast_sigmoid_f32_guard_pair(ARG_F32(g0), ARG_F32(g1),                 \
                                                                       v_one, v_max_exp, v_min_exp);             \
        hvx_vmem(dst + 0 * dst_stride) = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g0, Q6_V_lo_W(s01)), u_q[0]);   \
        hvx_vmem(dst + 1 * dst_stride) = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g1, Q6_V_hi_W(s01)), u_q[1]);   \
        const HVX_Vector     g2  = g_q[2];                                                                       \
        const HVX_Vector     g3  = g_q[3];                                                                       \
        const HVX_VectorPair s23 = hvx_vec_fast_sigmoid_f32_guard_pair(ARG_F32(g2), ARG_F32(g3),                 \
                                                                       v_one, v_max_exp, v_min_exp);             \
        hvx_vmem(dst + 2 * dst_stride) = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g2, Q6_V_lo_W(s23)), u_q[2]);   \
        hvx_vmem(dst + 3 * dst_stride) = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(g3, Q6_V_hi_W(s23)), u_q[3]);   \
        return;                                                                                                  \
    }                                                                                                            \
    hmx_glu_##NAME##_store_tail_f32(dst, dst_stride, g_q, u_q, (valid_rows << 16) | 128u);                       \
}

DEFINE_HMX_SIG_GLU_STORE(swiglu,      HMX_GLU_ARG_SWIGLU_F16,      HMX_GLU_ARG_SWIGLU_F32)
DEFINE_HMX_SIG_GLU_STORE(geglu,       HMX_GLU_ARG_GEGLU_F16,       HMX_GLU_ARG_GEGLU_F32)
DEFINE_HMX_SIG_GLU_STORE(geglu_quick, HMX_GLU_ARG_GEGLU_QUICK_F16, HMX_GLU_ARG_GEGLU_QUICK_F32)

#define DEFINE_HMX_SIG_GLU_STRIP_F16(NAME, ARG_F16)                                                  \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_strip_f16(                              \
        void * restrict dst_ptr,                                                                     \
        size_t dst_stride,                                                                           \
        const __fp16 * restrict u_buf,                                                               \
        size_t u_stride,                                                                             \
        size_t n_pairs) {                                                                            \
    __fp16 * restrict dst = (__fp16 *) dst_ptr;                                                      \
    _Pragma("clang loop unroll(disable)")                                                            \
    for (size_t p = 0; p < n_pairs; ++p) {                                                           \
        __fp16 *       d0        = dst + (p << 6);                                                   \
        const __fp16 * u0        = u_buf + (p << 6);                                                 \
        const HVX_Vector     g0  = hvx_vmem(d0 + 0 * dst_stride);                                    \
        const HVX_Vector     g1  = hvx_vmem(d0 + 1 * dst_stride);                                    \
        const HVX_VectorPair s01 = hvx_vec_fast_sigmoid_f16_pair(ARG_F16(g0), ARG_F16(g1));          \
        hvx_vmem(d0 + 0 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g0, Q6_V_lo_W(s01)), \
                                                            hvx_vmem(u0 + 0 * u_stride));            \
        hvx_vmem(d0 + 1 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g1, Q6_V_hi_W(s01)), \
                                                            hvx_vmem(u0 + 1 * u_stride));            \
        const HVX_Vector     g2  = hvx_vmem(d0 + 2 * dst_stride);                                    \
        const HVX_Vector     g3  = hvx_vmem(d0 + 3 * dst_stride);                                    \
        const HVX_VectorPair s23 = hvx_vec_fast_sigmoid_f16_pair(ARG_F16(g2), ARG_F16(g3));          \
        hvx_vmem(d0 + 2 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g2, Q6_V_lo_W(s23)), \
                                                            hvx_vmem(u0 + 2 * u_stride));            \
        hvx_vmem(d0 + 3 * dst_stride) = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(g3, Q6_V_hi_W(s23)), \
                                                            hvx_vmem(u0 + 3 * u_stride));            \
    }                                                                                                \
}

DEFINE_HMX_SIG_GLU_STRIP_F16(swiglu,      HMX_GLU_ARG_SWIGLU_F16)
DEFINE_HMX_SIG_GLU_STRIP_F16(geglu,       HMX_GLU_ARG_GEGLU_F16)
DEFINE_HMX_SIG_GLU_STRIP_F16(geglu_quick, HMX_GLU_ARG_GEGLU_QUICK_F16)

static __attribute__((noinline)) void hmx_glu_reglu_store_tail_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_hf,
        const HVX_Vector * restrict u_hf,
        uint32_t rows_and_bytes) {
    __fp16 * restrict dst         = (__fp16 *) dst_ptr;
    const uint32_t    valid_rows  = rows_and_bytes >> 16;
    const size_t      valid_bytes = rows_and_bytes & 0xffffu;
    const HVX_Vector  v_zero      = Q6_V_vzero();
    for (uint32_t k = 0; k < valid_rows; ++k) {
        const HVX_Vector out = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(g_hf[k], v_zero), u_hf[k]);
        hvx_vec_store_u(dst + k * dst_stride, valid_bytes, out);
    }
}

static __attribute__((noinline)) void hmx_glu_reglu_store_quad_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_hf,
        const HVX_Vector * restrict u_hf,
        uint32_t valid_rows) {
    __fp16 * restrict dst    = (__fp16 *) dst_ptr;
    const HVX_Vector  v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < valid_rows; ++k) {
        hvx_vmem(dst + k * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(g_hf[k], v_zero), u_hf[k]);
    }
}

static __attribute__((noinline)) void hmx_glu_reglu_store_strip_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const __fp16 * restrict u_buf,
        size_t u_stride,
        size_t n_pairs) {
    __fp16 * restrict dst    = (__fp16 *) dst_ptr;
    const HVX_Vector  v_zero = Q6_V_vzero();
    _Pragma("clang loop unroll(disable)")
    for (size_t p = 0; p < n_pairs; ++p) {
        __fp16 *       d0 = dst + (p << 6);
        const __fp16 * u0 = u_buf + (p << 6);
        hvx_vmem(d0 + 0 * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(hvx_vmem(d0 + 0 * dst_stride), v_zero), hvx_vmem(u0 + 0 * u_stride));
        hvx_vmem(d0 + 1 * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(hvx_vmem(d0 + 1 * dst_stride), v_zero), hvx_vmem(u0 + 1 * u_stride));
        hvx_vmem(d0 + 2 * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(hvx_vmem(d0 + 2 * dst_stride), v_zero), hvx_vmem(u0 + 2 * u_stride));
        hvx_vmem(d0 + 3 * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(hvx_vmem(d0 + 3 * dst_stride), v_zero), hvx_vmem(u0 + 3 * u_stride));
    }
}

static __attribute__((noinline)) void hmx_glu_reglu_store_tail_f32(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_q,
        const HVX_Vector * restrict u_q,
        uint32_t rows_and_bytes) {
    float * restrict dst         = (float *) dst_ptr;
    const uint32_t   valid_rows  = rows_and_bytes >> 16;
    const size_t     valid_bytes = rows_and_bytes & 0xffffu;
    const HVX_Vector v_zero      = Q6_V_vzero();
    for (uint32_t k = 0; k < valid_rows; ++k) {
        const HVX_Vector out = hvx_vec_mul_f32_f32(Q6_Vsf_vmax_VsfVsf(g_q[k], v_zero), u_q[k]);
        hvx_vec_store_u(dst + k * dst_stride, valid_bytes, out);
    }
}

static __attribute__((noinline)) void hmx_glu_reglu_store_quad_f32(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_q,
        const HVX_Vector * restrict u_q,
        uint32_t valid_rows) {
    float * restrict dst    = (float *) dst_ptr;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < valid_rows; ++k) {
        hvx_vmem(dst + k * dst_stride) = hvx_vec_mul_f32_f32(Q6_Vsf_vmax_VsfVsf(g_q[k], v_zero), u_q[k]);
    }
}

bool resolve_hmx_glu_store_fns(
        uint8_t glu_op,
        size_t dst_elem_size,
        hmx_glu_store_quad_fn_t * store_quad_fn,
        hmx_glu_store_tail_fn_t * store_tail_fn,
        hmx_glu_store_strip_fn_t * store_strip_fn) {
    if (dst_elem_size == sizeof(__fp16)) {
        switch (glu_op) {
            case HTP_OP_GLU_SWIGLU:
                *store_quad_fn  = hmx_glu_swiglu_store_quad_f16;
                *store_tail_fn  = hmx_glu_swiglu_store_tail_f16;
                *store_strip_fn = hmx_glu_swiglu_store_strip_f16;
                return true;
            case HTP_OP_GLU_GEGLU:
                *store_quad_fn  = hmx_glu_geglu_store_quad_f16;
                *store_tail_fn  = hmx_glu_geglu_store_tail_f16;
                *store_strip_fn = hmx_glu_geglu_store_strip_f16;
                return true;
            case HTP_OP_GLU_GEGLU_QUICK:
                *store_quad_fn  = hmx_glu_geglu_quick_store_quad_f16;
                *store_tail_fn  = hmx_glu_geglu_quick_store_tail_f16;
                *store_strip_fn = hmx_glu_geglu_quick_store_strip_f16;
                return true;
            case HTP_OP_GLU_REGLU:
                *store_quad_fn  = hmx_glu_reglu_store_quad_f16;
                *store_tail_fn  = hmx_glu_reglu_store_tail_f16;
                *store_strip_fn = hmx_glu_reglu_store_strip_f16;
                return true;
            default:
                return false;
        }
    }
    *store_strip_fn = NULL;
    switch (glu_op) {
        case HTP_OP_GLU_SWIGLU:
            *store_quad_fn = hmx_glu_swiglu_store_quad_f32;
            *store_tail_fn = hmx_glu_swiglu_store_tail_f32;
            return true;
        case HTP_OP_GLU_GEGLU:
            *store_quad_fn = hmx_glu_geglu_store_quad_f32;
            *store_tail_fn = hmx_glu_geglu_store_tail_f32;
            return true;
        case HTP_OP_GLU_GEGLU_QUICK:
            *store_quad_fn = hmx_glu_geglu_quick_store_quad_f32;
            *store_tail_fn = hmx_glu_geglu_quick_store_tail_f32;
            return true;
        case HTP_OP_GLU_REGLU:
            *store_quad_fn = hmx_glu_reglu_store_quad_f32;
            *store_tail_fn = hmx_glu_reglu_store_tail_f32;
            return true;
        default:
            return false;
    }
}

static void hmx_transfer_output_glu_col_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    hmx_output_glu_state_t * st = (hmx_output_glu_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    uint32_t b_first;
    uint32_t b_last;
    if (st->dst_elem_size == sizeof(__fp16)) {
        const uint32_t n_pairs = hmx_ceil_div(n_blocks, 2);
        b_first = fastdiv(n_pairs * i, &st->n_hvx_div) * 2;
        b_last  = MIN(n_blocks, fastdiv(n_pairs * (i + 1), &st->n_hvx_div) * 2);
    } else {
        b_first = fastdiv(n_blocks * i, &st->n_hvx_div);
        b_last  = fastdiv(n_blocks * (i + 1), &st->n_hvx_div);
    }
    if (b_first >= b_last) {
        return;
    }
    const uint32_t c_first        = b_first * 32;
    const uint32_t c_len          = (b_last - b_first) * 32;
    const int      chunk_dst_cols = (int) st->dst_cols - (int) c_first;
    if (chunk_dst_cols <= 0) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
    void * dst = (uint8_t *) st->dst + (size_t) c_first * st->dst_elem_size;
    const uint32_t eff_dst_cols = (uint32_t) hex_smin((size_t) c_len, (size_t) chunk_dst_cols);
    st->col_chunk_fn(st, dst, 0, st->n_rows, c_first, (c_len << 16) | eff_dst_cols);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void hmx_transfer_output_glu_row_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    hmx_output_glu_state_t * st = (hmx_output_glu_state_t *) data;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_quads   = (st->n_rows + 3u) >> 2;
    const uint32_t q_first   = (n_quads <= n) ? i : fastdiv(n_quads * i, &st->n_hvx_div);
    const uint32_t q_last    = (n_quads <= n) ? (i + 1u) : fastdiv(n_quads * (i + 1u), &st->n_hvx_div);
    const uint32_t row_start = q_first << 2;
    const uint32_t row_end   = hex_smin(st->n_rows, q_last << 2);
    if (row_start >= row_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
    const uint32_t eff_dst_cols = (uint32_t) hex_smin((size_t) st->n_cols, (size_t) st->dst_cols);
    const uint32_t c_packed     = (st->n_cols << 16) | eff_dst_cols;
    const uint32_t chunk_size   = row_end - row_start;
    void *         dst          = (uint8_t *) st->dst + (size_t) row_start * st->dst_stride * st->dst_elem_size;
    st->col_chunk_fn(st, dst, row_start, chunk_size, 0, c_packed);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, row_start);
}

void hmx_transfer_output_glu(
        struct htp_ops_context * octx,
        hmx_output_glu_state_t * state,
        void * dst,
        const void * vtcm_gate,
        const void * vtcm_up,
        const float * vtcm_wt_scales_gate,
        const float * vtcm_wt_scales_up,
        int n_rows,
        int n_cols,
        int dst_cols) {
    if (n_rows <= 0 || dst_cols <= 0) {
        return;
    }

    const int n_hvx            = (int) octx->n_hvx;
    state->dst                 = dst;
    state->vtcm_gate           = (const uint8_t *) vtcm_gate;
    state->vtcm_up             = (const uint8_t *) vtcm_up;
    state->vtcm_wt_scales_gate = vtcm_wt_scales_gate;
    state->vtcm_wt_scales_up   = vtcm_wt_scales_up;
    state->n_rows              = (uint32_t) n_rows;
    state->mc_pad              = hex_align_up((uint32_t) n_rows, 64u);
    state->n_cols              = (uint32_t) n_cols;
    state->dst_cols            = (uint32_t) dst_cols;
    state->n_hvx_div           = octx->n_hvx_div;

    const uint32_t n_blocks         = hmx_ceil_div((uint32_t) n_cols, 32);
    const uint32_t n_units          = (state->dst_elem_size == sizeof(__fp16)) ? hmx_ceil_div(n_blocks, 2) : n_blocks;
    const bool     prefer_row_chunk = ((uint32_t) n_rows >= (uint32_t) n_hvx * 64u);
    if (n_hvx > 1 && !prefer_row_chunk && n_units >= (uint32_t) n_hvx) {
        work_queue_run(octx->ctx->hvx_queue, hmx_transfer_output_glu_col_worker, state, n_hvx);
        return;
    }

    const int actual_hvx = hex_smin(n_hvx, (n_rows + 3) >> 2);
    work_queue_run(octx->ctx->hvx_queue, hmx_transfer_output_glu_row_worker, state, actual_hvx);
}

// --- Context Init & MMID Expert Mapping ---

static int htp_mm_init_context(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams) {
    if (!htp_ops_context_set_n_hvx(octx, (uint32_t) kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->n_hmx) {
        if (kparams->n_act_hvx <= 0 || kparams->n_act_hvx > (int32_t) octx->n_hvx) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    return HTP_STATUS_OK;
}

static __attribute__((noinline)) uint32_t scan_expert_ids_n(
        const int32_t * ids_data,
        uint32_t ids_ne1,
        const uint32_t n_ids,
        uint32_t n_as,
        uint32_t * counts,
        struct mmid_row_mapping * matrix_rows,
        uint32_t mapping_stride) {
    uint32_t n_skipped = 0;

    for (uint32_t iid1 = 0; iid1 < ids_ne1; ++iid1) {
        const int32_t * row_ptr = ids_data + (size_t) iid1 * n_ids;
        for (uint32_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = row_ptr[id];
            if (i02 < 0) {
                n_skipped++;
                continue;
            }
            assert(i02 >= 0 && i02 < (int32_t) n_as);

            if (matrix_rows) {
                matrix_rows[i02 * mapping_stride + counts[i02]] = (struct mmid_row_mapping) { id, iid1 };
            }
            counts[i02] += 1;
        }
    }
    return n_skipped;
}

static __attribute__((noinline)) uint32_t scan_expert_ids(
        const int32_t * ids_data,
        uint32_t ids_ne1,
        uint32_t n_ids,
        uint32_t n_as,
        uint32_t * counts,
        struct mmid_row_mapping * matrix_rows,
        uint32_t mapping_stride) {
    switch (n_ids) {
        case 8:  return scan_expert_ids_n(ids_data, ids_ne1, 8,     n_as, counts, matrix_rows, mapping_stride);
        case 4:  return scan_expert_ids_n(ids_data, ids_ne1, 4,     n_as, counts, matrix_rows, mapping_stride);
        case 2:  return scan_expert_ids_n(ids_data, ids_ne1, 2,     n_as, counts, matrix_rows, mapping_stride);
        default: return scan_expert_ids_n(ids_data, ids_ne1, n_ids, n_as, counts, matrix_rows, mapping_stride);
    }
}

static __attribute__((noinline)) uint32_t count_skipped_ids_single(const int32_t * ids_data, uint32_t n_ids) {
    uint32_t n_skipped = 0;
    for (uint32_t id = 0; id < n_ids; ++id) {
        if (ids_data[id] < 0) {
            n_skipped++;
        }
    }
    return n_skipped;
}

// Zero rows for skipped slots (ids < 0). Matmuls only write rows that an expert owns.
static void zero_skipped_dst_rows(
        struct htp_ops_context * octx,
        const int32_t * ids_data,
        uint32_t ids_ne1,
        uint32_t n_ids,
        const struct htp_tensor * dst) {
    const uint32_t elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    uint32_t col_start = 0;
    uint32_t col_count = dst->ne[0];

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            dst->ne[0], 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        col_start = range.start;
        col_count = range.count;
    }

    if (col_count == 0) {
        return;
    }

    const size_t dst_nb1          = dst->nb[1];
    const size_t dst_nb2          = dst->nb[2];
    const size_t col_offset_bytes = (size_t) col_start * elem_size;
    const size_t row_bytes        = (size_t) col_count * elem_size;

    // Zero one row in VTCM and copy to skipped dst rows via bypass DMA.
    dma_queue * const dma_q       = octx->ctx->dma[0];
    uint8_t * const   vtcm_zero   = octx->ctx->vtcm_base;
    const size_t      chunk_bytes = MIN(row_bytes, octx->ctx->vtcm_size);
    hvx_splat_u8_a(vtcm_zero, 0, (uint32_t) hex_round_up(chunk_bytes, 128));

    uint32_t pending = 0;
    for (uint32_t iid1 = 0; iid1 < ids_ne1; ++iid1) {
        const int32_t *  ids_row       = ids_data + (size_t) iid1 * n_ids;
        const dma_addr_t dst_row_group = dst->data + (dma_addr_t) iid1 * dst_nb2 + col_offset_bytes;
        for (uint32_t id = 0; id < n_ids; ++id) {
            if (ids_row[id] < 0) {
                const dma_addr_t row_base = dst_row_group + (dma_addr_t) id * dst_nb1;
                for (size_t off = 0; off < row_bytes; off += chunk_bytes) {
                    const size_t n = MIN(chunk_bytes, row_bytes - off);
                    dma_queue_push(dma_q, dma_make_data(row_base + off, vtcm_zero), n, n, n, 1);
                    if (++pending >= 128) {
                        dma_queue_flush(dma_q);
                        pending = 0;
                    }
                }
            }
        }
    }
    if (pending > 0) {
        dma_queue_flush(dma_q);
    }
}

static int htp_mmid_prepare_mapping(
        struct htp_ops_context * octx,
        const struct htp_tensor * ids,
        uint8_t * ids_stack,
        size_t ids_stack_size,
        uint32_t n_ids,
        uint32_t n_as,
        uint32_t act_nrows,
        struct htp_mmid_mapping * map,
        void ** out_ids_alloc,
        void ** out_map_alloc) {
    const size_t ids_bytes  = hex_round_up(htp_tensor_nbytes(ids), 128);
    uint8_t *    ids_buf    = NULL;
    void *       ids_alloc  = NULL;
    uint8_t *    spad_base  = (uint8_t *) octx->ctx->ddr_spad_base;
    size_t       spad_avail = octx->ctx->ddr_spad_size;

    if (ids_bytes <= ids_stack_size) {
        ids_buf = ids_stack;
    } else if (ids_bytes <= spad_avail) {
        ids_buf     = spad_base;
        spad_base  += ids_bytes;
        spad_avail -= ids_bytes;
    } else {
        ids_alloc = memalign(128, ids_bytes);
        if (!ids_alloc) {
            return HTP_STATUS_INTERNAL_ERR;
        }
        ids_buf = (uint8_t *) ids_alloc;
    }

    if (htp_tensor_read(&octx->ctx->main_th, ids_buf, ids_bytes, ids) == 0) {
        free(ids_alloc);
        return HTP_STATUS_INTERNAL_ERR;
    }

    const int32_t * ids_data = (const int32_t *) ids_buf;

    void *                    map_alloc         = NULL;
    uint8_t *                 mapping_buf       = spad_base;
    uint32_t                  mapping_stride    = 1;
    uint32_t *                matrix_row_counts = NULL;
    struct mmid_row_mapping * matrix_rows       = NULL;
    uint32_t                  n_skipped         = 0;

    if (act_nrows > 1) {
        const size_t matrix_row_counts_size = n_as * sizeof(uint32_t);
        if (matrix_row_counts_size > spad_avail) {
            map_alloc = memalign(128, matrix_row_counts_size);
            if (!map_alloc) {
                free(ids_alloc);
                return HTP_STATUS_INTERNAL_ERR;
            }
            mapping_buf = (uint8_t *) map_alloc;
        }
        matrix_row_counts = (uint32_t *) mapping_buf;

        hvx_splat_u(matrix_row_counts, Q6_V_vzero(), n_as, sizeof(uint32_t));
        n_skipped = scan_expert_ids(ids_data, ids->ne[1], n_ids, n_as, matrix_row_counts, NULL, 0);

        uint32_t max_count = hvx_reduce_max_i32((const uint8_t *) matrix_row_counts, n_as);
        mapping_stride     = max_count > 0 ? max_count : 1;

        size_t       matrix_row_map_size = n_as * mapping_stride * sizeof(struct mmid_row_mapping);
        const size_t total_map_size      = matrix_row_counts_size + matrix_row_map_size;

        if (total_map_size > spad_avail) {
            free(map_alloc);
            map_alloc = memalign(128, total_map_size);
            if (!map_alloc) {
                free(ids_alloc);
                return HTP_STATUS_INTERNAL_ERR;
            }
            mapping_buf = (uint8_t *) map_alloc;
        }

        matrix_row_counts = (uint32_t *) mapping_buf;
        matrix_rows       = (struct mmid_row_mapping *) (mapping_buf + matrix_row_counts_size);

        hvx_splat_u(matrix_row_counts, Q6_V_vzero(), n_as, sizeof(uint32_t));
        scan_expert_ids(ids_data, ids->ne[1], n_ids, n_as, matrix_row_counts, matrix_rows, mapping_stride);
    } else {
        n_skipped = count_skipped_ids_single(ids_data, n_ids);
    }

    map->ids_data          = ids_data;
    map->matrix_row_counts = matrix_row_counts;
    map->matrix_rows       = matrix_rows;
    map->mapping_stride    = mapping_stride;
    map->n_skipped         = n_skipped;
    *out_ids_alloc         = ids_alloc;
    *out_map_alloc         = map_alloc;

    return HTP_STATUS_OK;
}

// --- Top-Level Op Dispatchers ---

static int hmx_mm_op_matmul(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    htp_matmul_tensors_preamble;

    const int      k              = (int) src0->ne[0];
    const int      n              = (int) src0->ne[1];
    const int      m_total        = (int) act->ne[1];
    const uint32_t act_elem_size  = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int      act_stride     = (int) (act->nb[1] / act_elem_size);

    int m_start = 0;
    int m_rows  = m_total;
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            (uint32_t) m_total, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    dma_addr_t bias_addr   = 0;
    size_t     bias_bytes  = 0;
    uint32_t   bias_stride = 0;
    size_t     bias_nb2    = 0;
    size_t     bias_nb3    = 0;
    if (bias) {
        bias_stride              = (bias->ne[1] == 1) ? 0 : (uint32_t) (bias->nb[1] / bias_elem_size);
        bias_addr                = bias->data + (size_t) m_start * bias_stride * bias_elem_size;
        const size_t slice_bytes = (bias->ne[1] == 1) ? bias->nb[1] : (size_t) m_rows * bias->nb[1];
        bias_bytes               = MIN((size_t) kparams->vtcm_bias_size, slice_bytes);
        bias_nb2                 = (bias->ne[2] == 1) ? 0 : bias->nb[2];
        bias_nb3                 = (bias->ne[3] == 1) ? 0 : bias->nb[3];
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0)
        ? ((octx->op == HTP_OP_MUL_MAT_ADD) ? octx->src[3] : octx->src[2])
        : NULL;
    dma_addr_t scale_addr        = 0;
    size_t     scale_bytes       = 0;
    bool       scale_per_channel = false;
    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        scale_per_channel    = htp_mm_scale_is_per_channel(smode);
        scale_addr           = scale->data;
        scale_bytes          = scale_per_channel ? ((size_t) n * sizeof(float)) : sizeof(float);
    }

    const int        dst_stride = (int) (dst->nb[1] / dst_elem_size);
    const dma_addr_t dst_addr   = dst->data + (size_t) m_start * dst_stride * dst_elem_size;
    const dma_addr_t act_addr   = act->data + (size_t) m_start * act_stride * act_elem_size;
    const bool       is_w8a8    = htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type);

    int ret = -1;
    if (htp_mm_kernel_is_hmx_batched(kparams->kernel_type)) {
        hmx_mm_batched_params_t batch_params = {
            .dst_dma_addr      = dst_addr,
            .bias_addr         = bias_addr,
            .bias_bytes        = bias_bytes,
            .scale_addr        = scale_addr,
            .scale_bytes       = scale_bytes,
            .scale_per_channel = scale_per_channel ? 1 : 0,
            .act_dma_addr      = act_addr,
            .weight            = src0->data,
            .weight_dma        = octx->ctx->dma[0],
            .m                 = m_rows,
            .k                 = k,
            .n                 = n,
            .act_stride        = act_stride,
            .act_elem_size     = act_elem_size,
            .dst_elem_size     = dst_elem_size,
            .bias_elem_size    = bias_elem_size,
            .weight_stride     = (int) src0->nb[1],
            .weight_type       = (int) src0->type,
            .dst_stride        = dst_stride,
            .dst_cols          = (int) dst->ne[0],
            .bias_stride       = bias_stride,
            .ne02              = ne02,
            .ne03              = ne03,
            .ne12              = ne12,
            .ne13              = ne13,
            .src0_nb2          = src0->nb[2],
            .src0_nb3          = src0->nb[3],
            .act_nb2           = act->nb[2],
            .act_nb3           = act->nb[3],
            .dst_nb2           = dst->nb[2],
            .dst_nb3           = dst->nb[3],
            .bias_nb2          = bias_nb2,
            .bias_nb3          = bias_nb3,
            .r2                = (ne02 > 0) ? (ne12 / ne02) : 1,
            .r3                = (ne03 > 0) ? (ne13 / ne03) : 1,
            .div_r2            = kparams->div_r2,
            .div_r3            = kparams->div_r3,
        };
        ret = is_w8a8 ? hmx_w8a8_mm_batched(octx, kparams, &batch_params)
                      : hmx_f16_mm_batched(octx, kparams, &batch_params);
    } else {
        const hmx_mm_2d_params_t p = {
            .weight_dma        = octx->ctx->dma[0],
            .dst_dma_addr      = dst_addr,
            .bias_addr         = bias_addr,
            .bias_bytes        = bias_bytes,
            .scale_addr        = scale_addr,
            .scale_bytes       = scale_bytes,
            .scale_per_channel = scale_per_channel,
            .act_dma_addr      = act_addr,
            .weight            = src0->data,
            .m                 = m_rows,
            .k                 = k,
            .n                 = n,
            .act_stride        = act_stride,
            .act_elem_size     = act_elem_size,
            .weight_stride     = (int) src0->nb[1],
            .weight_type       = (int) src0->type,
            .k_valid           = (int) act->ne[0],
            .dst_stride        = dst_stride,
            .bias_stride       = bias_stride,
            .dst_cols          = (int) dst->ne[0],
            .dst_elem_size     = dst_elem_size,
            .bias_elem_size    = bias_elem_size,
        };
        ret = is_w8a8 ? hmx_w8a8_mm_2d(octx, kparams, &p)
                      : hmx_f16_mm_2d(octx, kparams, &p);
    }

    if (ret != 0) {
        FARF(ERROR, "HMX matmul failed (ret=%d)\n", ret);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

int op_matmul(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (kparams->n_hmx) {
        return hmx_mm_op_matmul(octx, kparams);
    }

    return hvx_mm_matmul(octx);
}

static int hmx_mm_op_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const int n_as = ne02;

    const size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const bool mdev_split = (octx->ctx->mdev.count > 1);
    uint32_t   n_active   = 0;
    if (mdev_split) {
        for (uint32_t a = 0; a < (uint32_t) n_as; ++a) {
            if (map->matrix_row_counts[a] > 0) n_active++;
        }
    }
    const bool expert_split = mdev_split && (n_active >= octx->ctx->mdev.count);

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0) ? octx->src[3] : NULL;
    const uint32_t smode            = scale ? htp_mm_scale_mode_get(kparams->scale_mode, 0) : 0;
    const bool     scale_per_ch     = scale && htp_mm_scale_is_per_channel(smode);
    const size_t   scale_bytes      = scale ? (scale_per_ch ? ((size_t) ne01 * sizeof(float)) : sizeof(float)) : 0;
    const bool     is_w8a8          = htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type);

    const dma_addr_t dsts[1]         = { dst->data };
    const size_t     scale_bytesa[1] = { scale_bytes };
    const uint8_t    scale_per_c[1]  = { scale_per_ch ? 1 : 0 };
    dma_addr_t       weights[1]      = { 0 };
    dma_addr_t       scale_addrs[1]  = { 0 };
    hmx_mm_id_2d_params_t id_p = {
        .weight_dma       = octx->ctx->dma[0],
        .dsts             = dsts,
        .activation       = act->data,
        .act_elem_size    = act_elem_size,
        .dst_elem_size    = dst_elem_size,
        .weights          = weights,
        .n_weights        = 1,
        .k                = ne00,
        .n                = ne01,
        .k_valid          = ne10,
        .ne11             = ne11,
        .act_nb1          = nb11,
        .act_nb2          = nb12,
        .dst_nb1          = nb1,
        .dst_nb2          = nb2,
        .weight_stride    = (int) src0->nb[1],
        .weight_type      = (int) src0->type,
        .matrix_rows      = map->matrix_rows,
        .mapping_stride   = map->mapping_stride,
        .scale_addrs      = scale_addrs,
        .scale_bytes_arr  = scale_bytesa,
        .scale_per_ch_arr = scale_per_c,
    };

    uint32_t target_dev = 0;
    for (uint32_t cur_a = 0; cur_a < (uint32_t) n_as; ++cur_a) {
        const int32_t cne1 = map->matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        const int m_padded = hex_align_up(cne1, 32);
        int m_start = 0, m_end = m_padded;
        if (expert_split) {
            const bool my_expert = (target_dev == octx->ctx->mdev.idx);
            if (++target_dev == octx->ctx->mdev.count) {
                target_dev = 0;
            }
            if (!my_expert) continue;
        } else if (mdev_split) {
            const bool can_split = (uint32_t) cne1 >= octx->ctx->mdev.count;
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
                (uint32_t) m_padded, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            m_start = (int) range.start;
            m_end   = (int) (range.start + range.count);
        }
        if (m_start >= m_end || m_start >= cne1) continue;

        dma_addr_t cur_scale_addr = 0;
        if (scale) {
            if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT) {
                cur_scale_addr = scale->data + (dma_addr_t) cur_a * scale->nb[1];
            } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                cur_scale_addr = scale->data + (dma_addr_t) cur_a * sizeof(float);
            } else {
                cur_scale_addr = scale->data;
            }
        }

        weights[0]     = src0->data + (dma_addr_t) cur_a * nb02;
        scale_addrs[0] = cur_scale_addr;
        id_p.m         = cne1;
        id_p.cur_a     = (int) cur_a;
        id_p.m_start   = m_start;
        id_p.m_end     = m_end;

        int ret = is_w8a8 ? hmx_w8a8_mm_id_2d(octx, kparams, &id_p)
                          : hmx_f16_mm_id_2d(octx, kparams, &id_p);
        if (ret != 0) {
            FARF(ERROR, "HMX matmul failed for expert %u, error %d\n", cur_a, ret);
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    return HTP_STATUS_OK;
}

static int hmx_mm_op_matmul_id_nx(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const int    n_as          = src0->ne[2];
    const size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const bool   is_w8a8       = htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type);

    const bool mdev_split = (octx->ctx->mdev.count > 1);
    uint32_t   n_active   = 0;
    if (mdev_split) {
        for (uint32_t a = 0; a < (uint32_t) n_as; ++a) {
            if (map->matrix_row_counts[a] > 0) n_active++;
        }
    }
    const bool expert_split = mdev_split && (n_active >= octx->ctx->mdev.count);

    uint32_t target_dev = 0;
    for (uint32_t cur_a = 0; cur_a < (uint32_t) n_as; ++cur_a) {
        const int32_t cne1 = map->matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        const int m_padded = hex_align_up(cne1, 32);
        int m_start = 0, m_end = m_padded;
        if (expert_split) {
            const bool my_expert = (target_dev == octx->ctx->mdev.idx);
            if (++target_dev == octx->ctx->mdev.count) {
                target_dev = 0;
            }
            if (!my_expert) continue;
        } else if (mdev_split) {
            const bool can_split = (uint32_t) cne1 >= octx->ctx->mdev.count;
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
                (uint32_t) m_padded, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            m_start = (int) range.start;
            m_end   = (int) (range.start + range.count);
        }
        if (m_start >= m_end || m_start >= cne1) continue;

        if (is_w8a8) {
            const struct htp_tensor * restrict dst0 = octx->dsts[0];
            bool       same_shape = true;
            dma_addr_t dst_addrs[HTP_OP_MAX_OUTPUTS];
            dma_addr_t weight_addrs[HTP_OP_MAX_OUTPUTS];
            dma_addr_t scale_addrs[HTP_OP_MAX_OUTPUTS];
            size_t     scale_bytesa[HTP_OP_MAX_OUTPUTS];
            uint8_t    scale_per_ch[HTP_OP_MAX_OUTPUTS];
            for (uint32_t p = 0; p < n_weights && same_shape; ++p) {
                const struct htp_tensor * restrict sw = octx->src[p];
                const struct htp_tensor * restrict d  = octx->dsts[p];
                if (sw->ne[0] != src0->ne[0] || sw->ne[1] != src0->ne[1] ||
                    sw->nb[1] != src0->nb[1] || sw->type != src0->type ||
                    d->type != dst0->type || d->nb[1] != dst0->nb[1] || d->nb[2] != dst0->nb[2]) {
                    same_shape = false;
                    break;
                }
                dst_addrs[p]    = d->data;
                weight_addrs[p] = sw->data + (dma_addr_t) cur_a * sw->nb[2];
                const struct htp_tensor * sc = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 2 + p] : NULL;
                if (sc) {
                    const uint32_t sm  = htp_mm_scale_mode_get(kparams->scale_mode, p);
                    const bool     pch = htp_mm_scale_is_per_channel(sm);
                    scale_per_ch[p] = pch ? 1 : 0;
                    scale_bytesa[p] = pch ? ((size_t) sw->ne[1] * sizeof(float)) : sizeof(float);
                    if (sm == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT) {
                        scale_addrs[p] = sc->data + (dma_addr_t) cur_a * sc->nb[1];
                    } else if (sm == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                        scale_addrs[p] = sc->data + (dma_addr_t) cur_a * sizeof(float);
                    } else {
                        scale_addrs[p] = sc->data;
                    }
                } else {
                    scale_addrs[p]  = 0;
                    scale_bytesa[p] = 0;
                    scale_per_ch[p] = 0;
                }
            }
            if (same_shape) {
                const size_t dst0_elem_size = (dst0->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
                const hmx_mm_id_2d_params_t id_p = {
                    .weight_dma       = octx->ctx->dma[0],
                    .dsts             = dst_addrs,
                    .activation       = act->data,
                    .act_elem_size    = act_elem_size,
                    .dst_elem_size    = dst0_elem_size,
                    .weights          = weight_addrs,
                    .n_weights        = n_weights,
                    .m                = cne1,
                    .k                = src0->ne[0],
                    .n                = src0->ne[1],
                    .k_valid          = act->ne[0],
                    .ne11             = act->ne[1],
                    .act_nb1          = act->nb[1],
                    .act_nb2          = act->nb[2],
                    .dst_nb1          = dst0->nb[1],
                    .dst_nb2          = dst0->nb[2],
                    .weight_stride    = (int) src0->nb[1],
                    .weight_type      = (int) src0->type,
                    .matrix_rows      = map->matrix_rows,
                    .cur_a            = (int) cur_a,
                    .mapping_stride   = map->mapping_stride,
                    .m_start          = m_start,
                    .m_end            = m_end,
                    .scale_addrs      = kparams->scale_mask ? scale_addrs : NULL,
                    .scale_bytes_arr  = kparams->scale_mask ? scale_bytesa : NULL,
                    .scale_per_ch_arr = kparams->scale_mask ? scale_per_ch : NULL,
                };
                int ret = hmx_w8a8_mm_id_2d(octx, kparams, &id_p);
                if (ret != 0) {
                    FARF(ERROR, "HMX matmul ID NX failed for expert %u, error %d\n", cur_a, ret);
                    return HTP_STATUS_NO_SUPPORT;
                }
                continue;
            }
        }

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            const size_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

            const struct htp_tensor * sc = (((kparams->scale_mask >> p) & 1u) != 0) ? octx->src[n_weights + 2 + p] : NULL;
            dma_addr_t cur_scale_addr    = 0;
            size_t     cur_scale_bytes   = 0;
            bool       cur_scale_per_ch  = false;
            if (sc) {
                const uint32_t sm = htp_mm_scale_mode_get(kparams->scale_mode, p);
                cur_scale_per_ch  = htp_mm_scale_is_per_channel(sm);
                cur_scale_bytes   = cur_scale_per_ch ? ((size_t) src_w->ne[1] * sizeof(float)) : sizeof(float);
                if (sm == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT) {
                    cur_scale_addr = sc->data + (dma_addr_t) cur_a * sc->nb[1];
                } else if (sm == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                    cur_scale_addr = sc->data + (dma_addr_t) cur_a * sizeof(float);
                } else {
                    cur_scale_addr = sc->data;
                }
            }

            const dma_addr_t dsts[1]         = { dst->data };
            const dma_addr_t weights[1]      = { src_w->data + (dma_addr_t) cur_a * src_w->nb[2] };
            const dma_addr_t scale_addrs[1]  = { cur_scale_addr };
            const size_t     scale_bytesa[1] = { cur_scale_bytes };
            const uint8_t    scale_per_c[1]  = { cur_scale_per_ch ? 1 : 0 };
            const hmx_mm_id_2d_params_t id_p = {
                .weight_dma       = octx->ctx->dma[0],
                .dsts             = dsts,
                .activation       = act->data,
                .act_elem_size    = act_elem_size,
                .dst_elem_size    = dst_elem_size,
                .weights          = weights,
                .n_weights        = 1,
                .m                = cne1,
                .k                = src_w->ne[0],
                .n                = src_w->ne[1],
                .k_valid          = act->ne[0],
                .ne11             = act->ne[1],
                .act_nb1          = act->nb[1],
                .act_nb2          = act->nb[2],
                .dst_nb1          = dst->nb[1],
                .dst_nb2          = dst->nb[2],
                .weight_stride    = (int) src_w->nb[1],
                .weight_type      = (int) src_w->type,
                .matrix_rows      = map->matrix_rows,
                .cur_a            = (int) cur_a,
                .mapping_stride   = map->mapping_stride,
                .m_start          = m_start,
                .m_end            = m_end,
                .scale_addrs      = scale_addrs,
                .scale_bytes_arr  = scale_bytesa,
                .scale_per_ch_arr = scale_per_c,
            };
            int ret = is_w8a8 ? hmx_w8a8_mm_id_2d(octx, kparams, &id_p)
                              : hmx_f16_mm_id_2d(octx, kparams, &id_p);
            if (ret != 0) {
                FARF(ERROR, "HMX matmul ID NX failed for expert %u weight %u, error %d\n", cur_a, p, ret);
                return HTP_STATUS_NO_SUPPORT;
            }
        }
    }

    return HTP_STATUS_OK;
}

int op_matmul_id(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_tensor * restrict ids = octx->src[2];
    const uint32_t act_nrows = ne11 * ne12 * ne13;
    const int      n_ids     = ids->ne[0];
    const int      n_as      = ne02;

    uint8_t __attribute__((aligned(128))) ids_stack[256];
    struct htp_mmid_mapping map       = {0};
    void *                  ids_alloc = NULL;
    void *                  map_alloc = NULL;

    int map_status = htp_mmid_prepare_mapping(octx, ids, ids_stack, sizeof(ids_stack), n_ids, n_as, act_nrows,
                                              &map, &ids_alloc, &map_alloc);
    if (map_status != HTP_STATUS_OK) {
        return map_status;
    }

    if (map.n_skipped > 0) {
        zero_skipped_dst_rows(octx, map.ids_data, ids->ne[1], n_ids, dst);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (kparams->n_hmx) {
        s = hmx_mm_op_matmul_id(octx, &map);
    } else {
        s = hvx_mm_matmul_id(octx, &map);
    }

    free(map_alloc);
    free(ids_alloc);

    return s;
}

int op_matmul_id_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const int      n_ids     = ids->ne[0];
    const int      n_as      = src0->ne[2];

    uint8_t __attribute__((aligned(128))) ids_stack[256];
    struct htp_mmid_mapping map       = {0};
    void *                  ids_alloc = NULL;
    void *                  map_alloc = NULL;

    int map_status = htp_mmid_prepare_mapping(octx, ids, ids_stack, sizeof(ids_stack), n_ids, n_as, act_nrows,
                                              &map, &ids_alloc, &map_alloc);
    if (map_status != HTP_STATUS_OK) {
        return map_status;
    }

    if (map.n_skipped > 0) {
        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict d = octx->dsts[p];
            if (d) {
                zero_skipped_dst_rows(octx, map.ids_data, ids->ne[1], n_ids, d);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (kparams->n_hmx) {
        s = hmx_mm_op_matmul_id_nx(octx, &map);
    } else {
        s = hvx_mm_matmul_id_nx(octx, &map);
    }

    free(map_alloc);
    free(ids_alloc);

    return s;
}

int op_matmul_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (octx->op == HTP_OP_MUL_MAT_NX_GLU) {
        return htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type)
            ? hmx_w8a8_mm_nx_glu_2d(octx, kparams)
            : hmx_f16_mm_nx_glu_2d(octx, kparams);
    }

    if (kparams->n_hmx) {
        return htp_mm_kernel_is_hmx_w8a8(kparams->kernel_type)
            ? hmx_w8a8_mm_nx_2d(octx, kparams)
            : hmx_f16_mm_nx_2d(octx, kparams);
    }

    return hvx_mm_matmul_nx(octx);
}

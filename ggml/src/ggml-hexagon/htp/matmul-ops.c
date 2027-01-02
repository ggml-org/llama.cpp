#include "matmul-internal.h"
#include "matmul-hmx-w8a8.h"
#include "matmul-hmx-f16.h"
#include "matmul-hvx.h"
#include "hvx-glu.h"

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

// IQ3_S dequantization LUT: maps 4-bit index (0-15) to signed odd int8 weight (-15..+15)
const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3s_lut[128] = {
    0xF1, 0, 0xF3, 0, 0xF5, 0, 0xF7, 0, 0xF9, 0, 0xFB, 0, 0xFD, 0, 0xFF, 0,
    0x01, 0, 0x03, 0, 0x05, 0, 0x07, 0, 0x09, 0, 0x0B, 0, 0x0D, 0, 0x0F, 0,
};

// IQ3_XXS dequantization LUT: maps 4-bit index (0-15) to signed int8 weight (-62..+62)
const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3xxs_lut[128] = {
    0xC2, 0, 0xCC, 0, 0xD4, 0, 0xDC, 0, 0xE4, 0, 0xEC, 0, 0xF4, 0, 0xFC, 0,
    0x04, 0, 0x0C, 0, 0x14, 0, 0x1C, 0, 0x24, 0, 0x2C, 0, 0x34, 0, 0x3E, 0,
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

static __attribute__((noinline)) void hvx_rms_norm_mul_rows_f32(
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

static __attribute__((noinline)) void hvx_rms_norm_mul_rows_f16(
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

        const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
        #pragma unroll(2)
        for (int i = 0; i < nvec; ++i) {
            HVX_VectorPair p   = Q6_Wqf32_vmpy_VhfVhf(v_row[i], v_one_f16);
            HVX_Vector     ws0 = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * i],     scale_v);
            HVX_Vector     ws1 = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * i + 1], scale_v);
            HVX_Vector     r0  = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p), ws0);
            HVX_Vector     r1  = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p), ws1);
            v_row[i]           = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
        }
        if (nloe > 0) {
            HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
            HVX_Vector     v1    = Q6_V_vand_QV(bmask, v_row[nvec]);
            HVX_VectorPair p     = Q6_Wqf32_vmpy_VhfVhf(v1, v_one_f16);
            HVX_Vector     ws0   = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * nvec],     scale_v);
            HVX_Vector     ws1   = Q6_Vqf32_vmpy_VsfVsf(v_w[2 * nvec + 1], scale_v);
            HVX_Vector     r0    = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p), ws0);
            HVX_Vector     r1    = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p), ws1);
            hvx_vec_store_a(&v_row[nvec], nloe * SIZEOF_FP16, Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0)));
        }
    }
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector hvx_head128_sumsq_f32(const HVX_Vector * restrict hp) {
    const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hp[0], hp[0]);
    const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hp[1], hp[1]);
    const HVX_Vector     s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    const HVX_Vector     s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1));
}

static inline void hvx_norm128_scale4_f16(
        HVX_Vector * restrict hp,
        HVX_Vector            scale4,
        HVX_Vector            wh0,
        HVX_Vector            wh1) {
    // scale4 lanes repeat [sc0, sc1, sc2, sc3]; broadcast each to a full FP16 vector without vextract
    const HVX_Vector     scale_h   = hvx_vec_f32_to_f16_clamped(scale4, scale4);
    const HVX_Vector     v02       = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
    const HVX_Vector     v13       = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
    const HVX_VectorPair p02       = Q6_W_vdeal_VVR(v02, v02, -4);
    const HVX_VectorPair p13       = Q6_W_vdeal_VVR(v13, v13, -4);
    const HVX_Vector     sh0       = Q6_V_lo_W(p02);
    const HVX_Vector     sh2       = Q6_V_hi_W(p02);
    const HVX_Vector     sh1       = Q6_V_lo_W(p13);
    const HVX_Vector     sh3       = Q6_V_hi_W(p13);
    const HVX_Vector     v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector     v_min_f16 = Q6_Vh_vsplat_R(0xfbff);

    hp[0] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[0], sh0), wh0)), v_max_f16), v_min_f16);
    hp[1] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[1], sh0), wh1)), v_max_f16), v_min_f16);
    hp[2] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[2], sh1), wh0)), v_max_f16), v_min_f16);
    hp[3] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[3], sh1), wh1)), v_max_f16), v_min_f16);
    hp[4] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[4], sh2), wh0)), v_max_f16), v_min_f16);
    hp[5] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[5], sh2), wh1)), v_max_f16), v_min_f16);
    hp[6] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[6], sh3), wh0)), v_max_f16), v_min_f16);
    hp[7] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[7], sh3), wh1)), v_max_f16), v_min_f16);
}
#endif

static __attribute__((noinline)) void hvx_rms_norm_128_mul_f16_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vw,
        uint32_t                    n_heads,
        float                       norm_eps) {
    const HVX_Vector v_inv_128 = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(norm_eps);

#if __HVX_ARCH__ >= 81
    const HVX_Vector wh0       = hvx_vec_f32_to_f16_clamped(vw[0], vw[1]);
    const HVX_Vector wh1       = hvx_vec_f32_to_f16_clamped(vw[2], vw[3]);
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);

    uint32_t h = 0u;
    #pragma clang loop unroll(disable)
    for (; h + 8u <= n_heads; h += 8u) {
        HVX_Vector * hp = vg + h * 2u;

        HVX_Vector_x4 sums_a = {
            .v = {
                hvx_head128_sumsq_f32(hp + 0u),
                hvx_head128_sumsq_f32(hp + 2u),
                hvx_head128_sumsq_f32(hp + 4u),
                hvx_head128_sumsq_f32(hp + 6u),
            }
        };
        HVX_Vector sum4_a = hvx_vec_reduce_sum_f32x4(sums_a);

        HVX_Vector_x4 sums_b = {
            .v = {
                hvx_head128_sumsq_f32(hp + 8u),
                hvx_head128_sumsq_f32(hp + 10u),
                hvx_head128_sumsq_f32(hp + 12u),
                hvx_head128_sumsq_f32(hp + 14u),
            }
        };
        HVX_Vector sum4_b = hvx_vec_reduce_sum_f32x4(sums_b);

        HVX_Vector mean4_a  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_a, v_inv_128), v_eps));
        HVX_Vector mean4_b  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4_b, v_inv_128), v_eps));
        HVX_Vector scale4_a = hvx_vec_rsqrt_f32(mean4_a);
        HVX_Vector scale4_b = hvx_vec_rsqrt_f32(mean4_b);

        HVX_Vector * hp_w = hp;
        __asm__ volatile("" : "+r"(hp_w));
        hvx_norm128_scale4_f16(hp_w + 0u, scale4_a, wh0, wh1);
        hvx_norm128_scale4_f16(hp_w + 8u, scale4_b, wh0, wh1);
    }

    for (; h < n_heads; ++h) {
        HVX_Vector *     hp  = vg + h * 2u;
        const HVX_Vector sum = hvx_vec_reduce_sum_f32(hvx_head128_sumsq_f32(hp));
        const HVX_Vector sc  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum, v_inv_128), v_eps)));
        const HVX_Vector sh  = hvx_vec_f32_to_f16_clamped(sc, sc);
        hp[0] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[0], sh), wh0)), v_max_f16), v_min_f16);
        hp[1] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hp[1], sh), wh1)), v_max_f16), v_min_f16);
    }
#else
    const HVX_Vector w0 = vw[0];
    const HVX_Vector w1 = vw[1];
    const HVX_Vector w2 = vw[2];
    const HVX_Vector w3 = vw[3];

    #pragma clang loop unroll(disable)
    for (uint32_t h = 0u; h < n_heads; ++h) {
        HVX_Vector *         hp  = vg + h * 2u;
        const HVX_VectorPair pg0 = hvx_vec_f16_to_f32(hp[0]);
        const HVX_VectorPair pg1 = hvx_vec_f16_to_f32(hp[1]);
        const HVX_Vector     s01 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg0), Q6_V_lo_W(pg0)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg0), Q6_V_hi_W(pg0)));
        const HVX_Vector     s23 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg1), Q6_V_lo_W(pg1)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg1), Q6_V_hi_W(pg1)));
        const HVX_Vector     sum = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23)));
        const HVX_Vector     sc  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum, v_inv_128), v_eps)));

        const HVX_Vector n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg0), sc)), w0));
        const HVX_Vector n1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg0), sc)), w1));
        const HVX_Vector n2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pg1), sc)), w2));
        const HVX_Vector n3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pg1), sc)), w3));
        hp[0]               = hvx_vec_f32_to_f16_clamped(n0, n1);
        hp[1]               = hvx_vec_f32_to_f16_clamped(n2, n3);
    }
#endif
}

static __attribute__((noinline)) void hvx_glu_swiglu_f16_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz,
        uint32_t                    nvec) {
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);

#if __HVX_ARCH__ >= 81
    // 1-vec loop allows LLVM software pipelining on v81+
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec; ++i) {
        const HVX_Vector z   = vz[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(z);
        const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(z, sig), vg[i]));
        vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
    }
#else
    uint32_t i = 0u;
    #pragma clang loop unroll(disable) pipeline(disable)
    for (; i + 2u <= nvec; i += 2u) {
        const HVX_Vector     z0  = vz[i + 0u];
        const HVX_Vector     z1  = vz[i + 1u];
        const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(z0, z1);
        const HVX_Vector     r0  = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(z0, Q6_V_lo_W(sig)), vg[i + 0u]);
        const HVX_Vector     r1  = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(z1, Q6_V_hi_W(sig)), vg[i + 1u]);
        vg[i + 0u] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r0, v_max_f16), v_min_f16);
        vg[i + 1u] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r1, v_max_f16), v_min_f16);
    }
    if (i < nvec) {
        const HVX_Vector z   = vz[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(z);
        const HVX_Vector r   = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(z, sig), vg[i]);
        vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r, v_max_f16), v_min_f16);
    }
#endif
}

static __attribute__((noinline)) void hvx_glu_other_f16_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz,
        uint32_t                    nvec,
        uint8_t                     glu_op) {
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_zero    = Q6_V_vzero();

    if (glu_op == HTP_OP_GLU_REGLU) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < nvec; ++i) {
            const HVX_Vector act = Q6_Vhf_vmax_VhfVhf(vz[i], v_zero);
            const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(act, vg[i]));
            vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
        }
        return;
    }
    if (glu_op == HTP_OP_GLU_SIGMOID) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < nvec; ++i) {
            const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(vz[i]);
            const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sig, vg[i]));
            vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
        }
        return;
    }
    if (glu_op == HTP_OP_GLU_GEGLU) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < nvec; ++i) {
            const HVX_Vector z   = vz[i];
            const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(hvx_glu_geglu_arg_f16(z));
            const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(z, sig), vg[i]));
            vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
        }
        return;
    }
    // HTP_OP_GLU_GEGLU_QUICK
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec; ++i) {
        const HVX_Vector z   = vz[i];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(HVX_GLU_ARG_GEGLU_QUICK_F16(z));
        const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(z, sig), vg[i]));
        vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
    }
}

static inline HVX_Vector hvx_glu_eval_f32(HVX_Vector z, uint8_t glu_op) {
    switch (glu_op) {
        case HTP_OP_GLU_SIGMOID:
            return hvx_vec_fast_sigmoid_f32(z);
        case HTP_OP_GLU_GEGLU:
            return hvx_vec_mul_f32_f32(z, hvx_vec_fast_sigmoid_f32(hvx_glu_geglu_arg_f32(z)));
        case HTP_OP_GLU_GEGLU_QUICK:
            return hvx_vec_mul_f32_f32(z, hvx_vec_fast_sigmoid_f32(HVX_GLU_ARG_GEGLU_QUICK_F32(z)));
        case HTP_OP_GLU_REGLU:
            return Q6_Vsf_vmax_VsfVsf(z, Q6_V_vzero());
        default:
            return hvx_vec_mul_f32_f32(z, hvx_vec_fast_sigmoid_f32(z));
    }
}

static __attribute__((noinline)) void hvx_glu_f32z_f16d_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz,
        uint32_t                    nvec_f16,
        uint8_t                     glu_op) {
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec_f16; ++i) {
        const HVX_Vector a0  = hvx_glu_eval_f32(vz[2u * i + 0u], glu_op);
        const HVX_Vector a1  = hvx_glu_eval_f32(vz[2u * i + 1u], glu_op);
        const HVX_Vector ah  = hvx_vec_f32_to_f16_clamped(a0, a1);
        const HVX_Vector raw = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ah, vg[i]));
        vg[i]                = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(raw, v_max_f16), v_min_f16);
    }
}

static __attribute__((noinline)) void hvx_glu_f32_f32_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz,
        uint32_t                    nvec,
        uint8_t                     glu_op) {
    if (glu_op == HTP_OP_GLU_SWIGLU) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < nvec; ++i) {
            const HVX_Vector z = vz[i];
            vg[i] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(z, hvx_vec_fast_sigmoid_f32(z)), vg[i]);
        }
        return;
    }
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec; ++i) {
        vg[i] = hvx_vec_mul_f32_f32(hvx_glu_eval_f32(vz[i], glu_op), vg[i]);
    }
}

static __attribute__((noinline)) void hvx_glu_f16z_f32d_inplace(
        HVX_Vector * restrict       vg,
        const HVX_Vector * restrict vz,
        uint32_t                    nvec_f16,
        uint8_t                     glu_op) {
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < nvec_f16; ++i) {
        const HVX_VectorPair zp = hvx_vec_f16_to_f32(vz[i]);
        const HVX_Vector     z0 = Q6_V_lo_W(zp);
        const HVX_Vector     z1 = Q6_V_hi_W(zp);
        vg[2u * i + 0u] = hvx_vec_mul_f32_f32(hvx_glu_eval_f32(z0, glu_op), vg[2u * i + 0u]);
        vg[2u * i + 1u] = hvx_vec_mul_f32_f32(hvx_glu_eval_f32(z1, glu_op), vg[2u * i + 1u]);
    }
}

static void hvx_rms_norm_mul_glu_rows_f16(
        uint8_t * restrict       curr_buf,
        size_t                   row_bytes,
        const uint8_t * restrict gate_buf,
        size_t                   gate_row_bytes,
        uint32_t                 valid_rows,
        uint32_t                 k_valid,
        uint32_t                 norm_group_size,
        const float * restrict   vtcm_norm,
        float                    norm_eps,
        uint8_t                  glu_op,
        bool                     gate_is_f16) {
    const size_t valid_row_bytes = (size_t) k_valid * sizeof(__fp16);
    const bool   act_contiguous  = (row_bytes == valid_row_bytes);

    if (norm_group_size == 128u) {
        const uint32_t heads_per_row = k_valid >> 7;
        if (act_contiguous) {
            hvx_rms_norm_128_mul_f16_inplace((HVX_Vector *) curr_buf, (const HVX_Vector *) vtcm_norm,
                                             valid_rows * heads_per_row, norm_eps);
        } else {
            for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
                hvx_rms_norm_128_mul_f16_inplace((HVX_Vector *) (curr_buf + rr * row_bytes),
                                                 (const HVX_Vector *) vtcm_norm, heads_per_row, norm_eps);
            }
        }
    } else if (norm_group_size == k_valid) {
        hvx_rms_norm_mul_rows_f16(curr_buf, row_bytes, valid_rows, k_valid, vtcm_norm, norm_eps);
    } else {
        const size_t group_bytes = (size_t) norm_group_size * sizeof(__fp16);
        for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
            uint8_t * row_ptr = curr_buf + rr * row_bytes;
            for (uint32_t off = 0u; off < k_valid; off += norm_group_size) {
                hvx_rms_norm_mul_rows_f16(row_ptr + (size_t) off * sizeof(__fp16), group_bytes, 1u, norm_group_size,
                                          vtcm_norm, norm_eps);
            }
        }
    }

    const uint32_t nvec_row = k_valid >> 6;
    if (gate_is_f16) {
        if (act_contiguous && gate_row_bytes == valid_row_bytes) {
            if (glu_op == HTP_OP_GLU_SWIGLU) {
                hvx_glu_swiglu_f16_inplace((HVX_Vector *) curr_buf, (const HVX_Vector *) gate_buf,
                                           valid_rows * nvec_row);
            } else {
                hvx_glu_other_f16_inplace((HVX_Vector *) curr_buf, (const HVX_Vector *) gate_buf,
                                          valid_rows * nvec_row, glu_op);
            }
        } else {
            for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
                HVX_Vector *       vg = (HVX_Vector *) (curr_buf + rr * row_bytes);
                const HVX_Vector * vz = (const HVX_Vector *) (gate_buf + rr * gate_row_bytes);
                if (glu_op == HTP_OP_GLU_SWIGLU) {
                    hvx_glu_swiglu_f16_inplace(vg, vz, nvec_row);
                } else {
                    hvx_glu_other_f16_inplace(vg, vz, nvec_row, glu_op);
                }
            }
        }
    } else {
        for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
            hvx_glu_f32z_f16d_inplace((HVX_Vector *) (curr_buf + rr * row_bytes),
                                      (const HVX_Vector *) (gate_buf + rr * gate_row_bytes), nvec_row, glu_op);
        }
    }
}

static void hvx_rms_norm_mul_glu_rows_f32(
        uint8_t * restrict       curr_buf,
        size_t                   row_bytes,
        const uint8_t * restrict gate_buf,
        size_t                   gate_row_bytes,
        uint32_t                 valid_rows,
        uint32_t                 k_valid,
        uint32_t                 norm_group_size,
        const float * restrict   vtcm_norm,
        float                    norm_eps,
        uint8_t                  glu_op,
        bool                     gate_is_f16) {
    if (norm_group_size == k_valid) {
        hvx_rms_norm_mul_rows_f32(curr_buf, row_bytes, valid_rows, k_valid, vtcm_norm, norm_eps);
    } else {
        const size_t group_bytes = (size_t) norm_group_size * sizeof(float);
        for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
            uint8_t * row_ptr = curr_buf + rr * row_bytes;
            for (uint32_t off = 0u; off < k_valid; off += norm_group_size) {
                hvx_rms_norm_mul_rows_f32(row_ptr + (size_t) off * sizeof(float), group_bytes, 1u, norm_group_size,
                                          vtcm_norm, norm_eps);
            }
        }
    }

    const uint32_t nvec_f32 = k_valid >> 5;
    if (!gate_is_f16) {
        const size_t valid_row_bytes = (size_t) k_valid * sizeof(float);
        if (row_bytes == valid_row_bytes && gate_row_bytes == valid_row_bytes) {
            hvx_glu_f32_f32_inplace((HVX_Vector *) curr_buf, (const HVX_Vector *) gate_buf,
                                    valid_rows * nvec_f32, glu_op);
        } else {
            for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
                hvx_glu_f32_f32_inplace((HVX_Vector *) (curr_buf + rr * row_bytes),
                                        (const HVX_Vector *) (gate_buf + rr * gate_row_bytes), nvec_f32, glu_op);
            }
        }
    } else {
        const uint32_t nvec_f16 = k_valid >> 6;
        for (uint32_t rr = 0u; rr < valid_rows; ++rr) {
            hvx_glu_f16z_f32d_inplace((HVX_Vector *) (curr_buf + rr * row_bytes),
                                      (const HVX_Vector *) (gate_buf + rr * gate_row_bytes), nvec_f16, glu_op);
        }
    }
}

static void pre_stage_rms_norm_f16(
        const void * pre_ctx,
        uint8_t *    stream_bufs[],
        const size_t stream_strides[],
        uint32_t     valid_rows,
        uint32_t     k_valid) {
    const htp_mm_act_preop_t * pre = (const htp_mm_act_preop_t *) pre_ctx;
    hvx_rms_norm_mul_rows_f16(
        stream_bufs[0], stream_strides[0], valid_rows, k_valid, pre->vtcm_norm, pre->norm_eps);
}

static void pre_stage_rms_norm_f32(
        const void * pre_ctx,
        uint8_t *    stream_bufs[],
        const size_t stream_strides[],
        uint32_t     valid_rows,
        uint32_t     k_valid) {
    const htp_mm_act_preop_t * pre = (const htp_mm_act_preop_t *) pre_ctx;
    hvx_rms_norm_mul_rows_f32(
        stream_bufs[0], stream_strides[0], valid_rows, k_valid, pre->vtcm_norm, pre->norm_eps);
}

static void pre_stage_rms_norm_glu_f16(
        const void * pre_ctx,
        uint8_t *    stream_bufs[],
        const size_t stream_strides[],
        uint32_t     valid_rows,
        uint32_t     k_valid) {
    const htp_mm_act_preop_t * pre = (const htp_mm_act_preop_t *) pre_ctx;
    hvx_rms_norm_mul_glu_rows_f16(
        stream_bufs[0], stream_strides[0], stream_bufs[1], stream_strides[1],
        valid_rows, k_valid, pre->norm_group_size,
        pre->vtcm_norm, pre->norm_eps, pre->norm_glu_op, pre->aux_is_f16);
}

static void pre_stage_rms_norm_glu_f32(
        const void * pre_ctx,
        uint8_t *    stream_bufs[],
        const size_t stream_strides[],
        uint32_t     valid_rows,
        uint32_t     k_valid) {
    const htp_mm_act_preop_t * pre = (const htp_mm_act_preop_t *) pre_ctx;
    hvx_rms_norm_mul_glu_rows_f32(
        stream_bufs[0], stream_strides[0], stream_bufs[1], stream_strides[1],
        valid_rows, k_valid, pre->norm_group_size,
        pre->vtcm_norm, pre->norm_eps, pre->norm_glu_op, pre->aux_is_f16);
}

void htp_mm_act_preop_init(
        htp_mm_act_preop_t *                pre,
        const struct htp_ops_context *      octx,
        const struct htp_mm_kernel_params * kparams,
        uint32_t                            act_elem_size,
        uint32_t                            k_block,
        uint32_t                            k_valid,
        uint32_t                            m_start) {
    memset(pre, 0, sizeof(*pre));
    const struct htp_tensor * norm_w = (kparams->norm_w_idx != 0) ? octx->src[kparams->norm_w_idx] : NULL;
    if (!norm_w) {
        return;
    }

    const struct htp_tensor * norm_gate = (kparams->norm_glu_op != 0) ? octx->src[kparams->norm_w_idx + 1] : NULL;
    const uint32_t norm_group_size      = (uint32_t) norm_w->ne[0];
    const uint32_t norm_len_vtcm        = (norm_group_size < k_valid) ? norm_group_size : k_block;
    const bool     act_is_f16           = (act_elem_size == sizeof(__fp16));

    pre->norm_w            = norm_w;
    pre->norm_gate         = norm_gate;
    pre->vtcm_norm_bytes   = htp_mm_fused_norm_vtcm_bytes(norm_len_vtcm);
    pre->norm_group_size   = norm_group_size;
    pre->norm_eps          = kparams->norm_eps;
    pre->norm_glu_op       = kparams->norm_glu_op;
    pre->deinterleave_norm = act_is_f16 && !(norm_gate != NULL && norm_group_size == 128u);

    if (norm_gate) {
        pre->aux_elem_size = (norm_gate->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        pre->aux_row_bytes = norm_gate->nb[1];
        pre->aux_dma_addr  = norm_gate->data + (size_t) m_start * pre->aux_row_bytes;
        pre->aux_is_f16    = (pre->aux_elem_size == sizeof(__fp16));
        pre->pre_fn        = act_is_f16 ? pre_stage_rms_norm_glu_f16 : pre_stage_rms_norm_glu_f32;
    } else {
        pre->pre_fn        = act_is_f16 ? pre_stage_rms_norm_f16 : pre_stage_rms_norm_f32;
    }
}

void htp_mm_act_preop_load(
        htp_mm_act_preop_t * pre,
        dma_queue *          dma_q,
        float *              vtcm_norm,
        void *               vtcm_tmp) {
    if (!pre->norm_w) {
        return;
    }
    pre->vtcm_norm = vtcm_norm;
    htp_mm_load_norm(dma_q, vtcm_norm, vtcm_tmp, pre->norm_w, pre->norm_group_size, pre->deinterleave_norm);
}

// --- Generic N-Stream Activation DMA Pipeline ---

static inline void htp_act_pipe_push_streams(
        dma_queue *              dma_q,
        const htp_act_stream_t * streams,
        uint32_t                 n_streams,
        uint8_t * const          bufs[],
        uint32_t                 r,
        uint32_t                 nf) {
    dma_queue_push(
        dma_q,
        dma_make_data(bufs[0], streams[0].src_addr + (size_t) r * streams[0].src_row_bytes),
        streams[0].vtcm_row_bytes,
        streams[0].src_row_bytes,
        streams[0].width_bytes,
        nf);
    if (n_streams > 1u) {
        dma_queue_push(
            dma_q,
            dma_make_data(bufs[1], streams[1].src_addr + (size_t) r * streams[1].src_row_bytes),
            streams[1].vtcm_row_bytes,
            streams[1].src_row_bytes,
            streams[1].width_bytes,
            nf);
    }
}

static void htp_act_pipe_run_range(
        dma_queue *               dma_q,
        const htp_act_pipe_t *    pipe,
        uint32_t                  row_start,
        uint32_t                  row_end,
        uint8_t *                 spad,
        struct htp_thread_trace * tr) {
    const uint32_t n_streams = pipe->n_streams;
    const uint32_t n_rows    = pipe->n_rows;
    const uint32_t step_rows = pipe->step_rows;
    const uint32_t k_valid   = pipe->k_valid;
    const uint16_t trace_evt = pipe->trace_evt;

    assert(n_streams >= 1u && n_streams <= HTP_ACT_PIPE_MAX_STREAMS && step_rows > 0u);

    const size_t s0_bytes = hex_align_up((size_t) step_rows * pipe->streams[0].vtcm_row_bytes, 128);
    size_t strides[HTP_ACT_PIPE_MAX_STREAMS] = { pipe->streams[0].vtcm_row_bytes, 0u };
    size_t slot_bytes = s0_bytes;
    if (n_streams > 1u) {
        strides[1]  = pipe->streams[1].vtcm_row_bytes;
        slot_bytes += hex_align_up((size_t) step_rows * strides[1], 128);
    }
    assert(pipe->scratch_per_hvx >= slot_bytes);

    uint8_t * slot0[HTP_ACT_PIPE_MAX_STREAMS] = { spad, spad + s0_bytes };
    uint8_t * slot1[HTP_ACT_PIPE_MAX_STREAMS] = { spad + slot_bytes, spad + slot_bytes + s0_bytes };

    const bool     double_buf = (pipe->scratch_per_hvx >= 2u * slot_bytes);
    const uint32_t valid_end  = hex_smin(row_end, n_rows);
    uint32_t       r          = row_start;

    if (double_buf) {
        // prologue: prime up to 2 steps into DMA FIFO
        if (row_start < valid_end) {
            const uint32_t nf0 = hex_smin(valid_end - row_start, step_rows);
            htp_act_pipe_push_streams(dma_q, pipe->streams, n_streams, slot0, row_start, nf0);
        }
        const uint32_t r1 = row_start + step_rows;
        if (r1 < valid_end) {
            const uint32_t nf1 = hex_smin(valid_end - r1, step_rows);
            htp_act_pipe_push_streams(dma_q, pipe->streams, n_streams, slot1, r1, nf1);
        }

        for (; r < valid_end; r += step_rows) {
            uint8_t * curr[HTP_ACT_PIPE_MAX_STREAMS] = { NULL, NULL };
            curr[0] = (uint8_t *) dma_queue_pop(dma_q).dst;
            if (n_streams > 1u) {
                curr[1] = (uint8_t *) dma_queue_pop(dma_q).dst;
            }
            const uint32_t valid_rows = hex_smin(valid_end - r, step_rows);
            htp_trace_event_start(tr, trace_evt, (uint16_t) r);
            if (pipe->pre_fn) {
                pipe->pre_fn(pipe->pre_ctx, curr, strides, valid_rows, k_valid);
            }
            pipe->pack_fn(pipe->pack_ctx, curr[0], strides[0], r, valid_rows);
            htp_trace_event_stop(tr, trace_evt, (uint16_t) r);

            const uint32_t next_r = r + 2u * step_rows;
            if (next_r < valid_end) {
                const uint32_t nf = hex_smin(valid_end - next_r, step_rows);
                htp_act_pipe_push_streams(dma_q, pipe->streams, n_streams, curr, next_r, nf);
            }
        }
    } else {
        for (; r < valid_end; r += step_rows) {
            const uint32_t valid_rows = hex_smin(valid_end - r, step_rows);
            htp_act_pipe_push_streams(dma_q, pipe->streams, n_streams, slot0, r, valid_rows);
            uint8_t * curr[HTP_ACT_PIPE_MAX_STREAMS] = { NULL, NULL };
            curr[0] = (uint8_t *) dma_queue_pop(dma_q).dst;
            if (n_streams > 1u) {
                curr[1] = (uint8_t *) dma_queue_pop(dma_q).dst;
            }
            htp_trace_event_start(tr, trace_evt, (uint16_t) r);
            if (pipe->pre_fn) {
                pipe->pre_fn(pipe->pre_ctx, curr, strides, valid_rows, k_valid);
            }
            pipe->pack_fn(pipe->pack_ctx, curr[0], strides[0], r, valid_rows);
            htp_trace_event_stop(tr, trace_evt, (uint16_t) r);
        }
    }

    // tail tile zero-padding (DMA queue is empty)
    for (; r < row_end; r += step_rows) {
        htp_trace_event_start(tr, trace_evt, (uint16_t) r);
        pipe->pack_fn(pipe->pack_ctx, slot0[0], strides[0], r, 0u);
        htp_trace_event_stop(tr, trace_evt, (uint16_t) r);
    }
}

void htp_act_pipe_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    const htp_act_pipe_t * pipe = (const htp_act_pipe_t *) data;
    uint8_t *              spad = pipe->vtcm_scratch + (size_t) i * pipe->scratch_per_hvx;

    for (unsigned int task_id = i; task_id < pipe->n_tasks; task_id += n) {
        const uint32_t row_start = task_id * pipe->rows_per_task;
        if (row_start >= pipe->n_rows_padded) {
            break;
        }
        const uint32_t row_end = hex_smin(row_start + pipe->rows_per_task, pipe->n_rows_padded);
        htp_act_pipe_run_range(th->dma_q, pipe, row_start, row_end, spad, th->trace);
    }
}

// --- Shared HMX GLU Store & Dispatch Helpers ---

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

DEFINE_HMX_SIG_GLU_STORE(swiglu,      HVX_GLU_ARG_SWIGLU_F16,      HVX_GLU_ARG_SWIGLU_F32)
DEFINE_HMX_SIG_GLU_STORE(geglu,       HVX_GLU_ARG_GEGLU_F16,       HVX_GLU_ARG_GEGLU_F32)
DEFINE_HMX_SIG_GLU_STORE(geglu_quick, HVX_GLU_ARG_GEGLU_QUICK_F16, HVX_GLU_ARG_GEGLU_QUICK_F32)

static __attribute__((noinline)) void hmx_glu_sig_apply_strip_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict arg_f16,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        uint32_t n_rows) {
    __fp16 * restrict dst = (__fp16 *) dst_ptr;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < n_rows; ++k) {
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(arg_f16[k]);
        const HVX_Vector out = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(g_f16[k], sig), u_f16[k]));
        hvx_vmem(dst + (size_t) k * dst_stride) = out;
    }
}

static __attribute__((noinline)) void hmx_glu_swiglu_store_strip_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        HVX_Vector * restrict scratch,
        uint32_t n_rows) {
    (void) scratch;
    __fp16 * restrict dst = (__fp16 *) dst_ptr;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < n_rows; ++k) {
        const HVX_Vector g   = g_f16[k];
        const HVX_Vector sig = hvx_vec_fast_sigmoid_f16(g);
        const HVX_Vector out = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(g, sig), u_f16[k]));
        hvx_vmem(dst + (size_t) k * dst_stride) = out;
    }
}

// Compute arg into caller scratch so the sigmoid loop stays below the 32-reg SW-pipeline limit
#define DEFINE_HMX_SIG_GLU_STRIP_F16(NAME, ARG_F16)                                                 \
static __attribute__((noinline)) void hmx_glu_##NAME##_store_strip_f16(                             \
        void * restrict dst_ptr,                                                                    \
        size_t dst_stride,                                                                          \
        const HVX_Vector * restrict g_f16,                                                          \
        const HVX_Vector * restrict u_f16,                                                          \
        HVX_Vector * restrict scratch,                                                              \
        uint32_t n_rows) {                                                                          \
    _Pragma("clang loop unroll(disable)")                                                           \
    for (uint32_t k = 0; k < n_rows; ++k) {                                                         \
        scratch[k] = ARG_F16(g_f16[k]);                                                             \
    }                                                                                               \
    hmx_glu_sig_apply_strip_f16(dst_ptr, dst_stride, scratch, g_f16, u_f16, n_rows);                \
}

DEFINE_HMX_SIG_GLU_STRIP_F16(geglu,       HVX_GLU_ARG_GEGLU_F16)
DEFINE_HMX_SIG_GLU_STRIP_F16(geglu_quick, HVX_GLU_ARG_GEGLU_QUICK_F16)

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

static __attribute__((noinline)) void hmx_glu_reglu_store_strip_f16(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        HVX_Vector * restrict scratch,
        uint32_t n_rows) {
    (void) scratch;
    __fp16 * restrict dst    = (__fp16 *) dst_ptr;
    const HVX_Vector  v_zero = Q6_V_vzero();
    _Pragma("clang loop unroll(disable)")
    for (uint32_t k = 0; k < n_rows; ++k) {
        hvx_vmem(dst + (size_t) k * dst_stride) = hvx_vec_mul_f16_f16(Q6_Vhf_vmax_VhfVhf(g_f16[k], v_zero), u_f16[k]);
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
        *store_quad_fn = NULL;
        switch (glu_op) {
            case HTP_OP_GLU_SWIGLU:
                *store_tail_fn  = hmx_glu_swiglu_store_tail_f16;
                *store_strip_fn = hmx_glu_swiglu_store_strip_f16;
                return true;
            case HTP_OP_GLU_GEGLU:
                *store_tail_fn  = hmx_glu_geglu_store_tail_f16;
                *store_strip_fn = hmx_glu_geglu_store_strip_f16;
                return true;
            case HTP_OP_GLU_GEGLU_QUICK:
                *store_tail_fn  = hmx_glu_geglu_quick_store_tail_f16;
                *store_strip_fn = hmx_glu_geglu_quick_store_strip_f16;
                return true;
            case HTP_OP_GLU_REGLU:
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
    HVX_Vector *   spad         = st->ddr_spad + (size_t) i * (3u * 32u);
    st->col_chunk_fn(st, dst, 0, st->n_rows, c_first, (c_len << 16) | eff_dst_cols, spad);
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
    HVX_Vector *   spad         = st->ddr_spad + (size_t) i * (3u * 32u);
    st->col_chunk_fn(st, dst, row_start, chunk_size, 0, c_packed, spad);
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
    state->ddr_spad            = (HVX_Vector *) octx->ctx->ddr_spad_base;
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
    const size_t ids_bytes = hex_round_up(htp_tensor_nbytes(ids), 128);
    uint8_t *    ids_buf   = NULL;
    void *       ids_alloc = NULL;

    if (ids_bytes <= ids_stack_size) {
        ids_buf = ids_stack;
    } else {
        ids_buf = (uint8_t *) htp_ddr_spad_alloc(octx, ids_bytes);
        if (!ids_buf) {
            ids_alloc = memalign(128, ids_bytes);
            if (!ids_alloc) {
                return HTP_STATUS_INTERNAL_ERR;
            }
            ids_buf = (uint8_t *) ids_alloc;
        }
    }

    if (htp_tensor_read(&octx->ctx->main_th, ids_buf, ids_bytes, ids) == 0) {
        free(ids_alloc);
        return HTP_STATUS_INTERNAL_ERR;
    }

    const int32_t * ids_data = (const int32_t *) ids_buf;

    void *                    map_alloc         = NULL;
    uint8_t *                 mapping_buf       = NULL;
    uint32_t                  mapping_stride    = 1;
    uint32_t *                matrix_row_counts = NULL;
    struct mmid_row_mapping * matrix_rows       = NULL;
    uint32_t                  n_skipped         = 0;

    if (act_nrows > 1) {
        const size_t map_mark               = octx->ddr_spad_used;
        const size_t matrix_row_counts_size = n_as * sizeof(uint32_t);
        mapping_buf = (uint8_t *) htp_ddr_spad_alloc(octx, matrix_row_counts_size);
        if (!mapping_buf) {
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

        htp_ddr_spad_restore(octx, map_mark);
        mapping_buf = (uint8_t *) htp_ddr_spad_alloc(octx, total_map_size);
        if (mapping_buf) {
            free(map_alloc);
            map_alloc = NULL;
        } else {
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

    const int      weight_k_valid = (int) src0->ne[0];
    const int      k              = (kparams->flags & HTP_MM_FLAG_PAD_K) ? (int) hex_round_up((uint32_t) weight_k_valid, 32) : weight_k_valid;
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
            .m_start           = (uint32_t) m_start,
            .weight            = src0->data,
            .m                 = m_rows,
            .k                 = k,
            .n                 = n,
            .act_stride        = act_stride,
            .act_elem_size     = act_elem_size,
            .weight_stride     = (int) src0->nb[1],
            .weight_type       = (int) src0->type,
            .k_valid           = (int) act->ne[0],
            .weight_k_valid    = weight_k_valid,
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

    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_SMALLK) {
        return hvx_mm_smallk_matmul(octx);
    }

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

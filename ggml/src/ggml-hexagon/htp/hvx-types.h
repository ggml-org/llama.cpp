#ifndef HVX_TYPES_H
#define HVX_TYPES_H

#include <stdbool.h>
#include <stdint.h>

#include <hexagon_types.h>
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 73)
#include <hvx_hexagon_protos.h>

// Hexagon v69 HVX polyfills for v73+ float/int conversion intrinsics:
// Q6_Vsf_equals_Vw, Q6_Vw_equals_Vsf, Q6_Vhf_equals_Vh, Q6_Vh_equals_Vhf.

static inline HVX_Vector ggml_htp_v69_vsf_equals_vw(HVX_Vector v_i32) {
    // Bit-exact IEEE-754 int32 -> float32 (round-to-nearest-even, full int32 range).
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector v1     = Q6_V_vsplat_R(1);
    const HVX_Vector v80    = Q6_V_vsplat_R(0x80);
    const HVX_Vector vff    = Q6_V_vsplat_R(0xFF);
    const HVX_Vector v157   = Q6_V_vsplat_R(157); // 158 - 1 (implicit bit in mant24 adds +1)
    const HVX_Vector sign_b = Q6_V_vsplat_R(0x80000000);

    HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(v_i32, zero);

    HVX_Vector abs_v  = Q6_Vw_vabs_Vw(v_i32); // abs(INT32_MIN) = 0x80000000 unsigned
    HVX_Vector lz     = Q6_Vuw_vcl0_Vuw(abs_v);
    HVX_Vector norm   = Q6_Vw_vasl_VwVw(abs_v, lz);

    HVX_Vector mant24 = Q6_Vuw_vlsr_VuwR(norm, 8);
    HVX_Vector rem    = Q6_V_vand_VV(norm, vff);
    HVX_Vector lsb    = Q6_V_vand_VV(mant24, v1);

    HVX_VectorPred r_gt  = Q6_Q_vcmp_gt_VuwVuw(rem, v80);
    HVX_VectorPred r_tie = Q6_Q_and_QQ(Q6_Q_vcmp_eq_VwVw(rem, v80), Q6_Q_vcmp_eq_VwVw(lsb, v1));
    HVX_Vector r_inc     = Q6_V_vmux_QVV(Q6_Q_or_QQ(r_gt, r_tie), v1, zero);

    HVX_Vector exp = Q6_Vw_vsub_VwVw(v157, lz);
    HVX_Vector res = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exp, 23), mant24), r_inc);
    res = Q6_V_vor_VV(res, Q6_V_vand_VV(v_i32, sign_b));
    return Q6_V_vmux_QVV(q_zero, zero, res);
}

static inline HVX_Vector ggml_htp_v69_vsf_equals_vw_s24(HVX_Vector v_i32) {
    // Fast bit-exact int32 -> float32 for |v_i32| <= 16,777,216 (no rounding bits needed).
    const HVX_Vector zero     = Q6_V_vzero();
    const HVX_Vector v157_s23 = Q6_V_vsplat_R(157 << 23);
    const HVX_Vector sign_b   = Q6_V_vsplat_R(0x80000000);

    HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(v_i32, zero);
    HVX_Vector     base   = Q6_V_vor_VV(v157_s23, Q6_V_vand_VV(v_i32, sign_b));
    HVX_Vector     abs_v  = Q6_Vw_vabs_Vw(v_i32);
    HVX_Vector     lz     = Q6_Vuw_vcl0_Vuw(abs_v);
    HVX_Vector     mant24 = Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(abs_v, lz), 8);
    HVX_Vector     exp_s  = Q6_Vw_vsub_VwVw(base, Q6_Vw_vasl_VwR(lz, 23));
    HVX_Vector     res    = Q6_Vw_vadd_VwVw(exp_s, mant24);
    return Q6_V_vmux_QVV(q_zero, zero, res);
}

static inline HVX_Vector ggml_htp_v69_vhf_equals_vh_s11(HVX_Vector v_i16) {
    // Fast 64-lane bit-exact int16 -> float16 for |v_i16| <= 2048 (no rounding bits needed).
    const HVX_Vector zero    = Q6_V_vzero();
    const HVX_Vector v29_s10 = Q6_Vh_vsplat_R(29 << 10);
    const HVX_Vector sign_b  = Q6_Vh_vsplat_R((int16_t) 0x8000);

    HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VhVh(v_i16, zero);
    HVX_Vector     base   = Q6_V_vor_VV(v29_s10, Q6_V_vand_VV(v_i16, sign_b));
    HVX_Vector     abs_v  = Q6_Vh_vabs_Vh(v_i16);
    HVX_Vector     lz     = Q6_Vuh_vcl0_Vuh(abs_v);
    HVX_Vector     mant11 = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhVh(abs_v, lz), 5);
    HVX_Vector     exp_s  = Q6_Vh_vsub_VhVh(base, Q6_Vh_vasl_VhR(lz, 10));
    HVX_Vector     res    = Q6_Vh_vadd_VhVh(exp_s, mant11);
    return Q6_V_vmux_QVV(q_zero, zero, res);
}

static inline HVX_Vector ggml_htp_v69_vw_equals_vsf(HVX_Vector v_f32) {
    // Bit-exact float32 -> int32 (truncate toward zero, saturating).
    const HVX_Vector zero     = Q6_V_vzero();
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector mant_msk = Q6_V_vsplat_R(0x007FFFFF);
    const HVX_Vector mant_imp = Q6_V_vsplat_R(0x00800000);
    const HVX_Vector v127     = Q6_V_vsplat_R(127);
    const HVX_Vector v23      = Q6_V_vsplat_R(23);
    const HVX_Vector v30      = Q6_V_vsplat_R(30);
    const HVX_Vector v31      = Q6_V_vsplat_R(31);
    const HVX_Vector v7       = Q6_V_vsplat_R(7);

    HVX_Vector abs_v = Q6_V_vand_VV(v_f32, abs_mask);
    HVX_Vector exp   = Q6_Vw_vsub_VwVw(Q6_Vw_vasr_VwR(abs_v, 23), v127);
    HVX_Vector mant  = Q6_V_vor_VV(Q6_V_vand_VV(abs_v, mant_msk), mant_imp);

    HVX_Vector sh_r  = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(v23, exp), zero), v31);
    HVX_Vector sh_l  = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(exp, v23), zero), v7);

    HVX_Vector mag_r = Q6_Vw_vasr_VwVw(mant, sh_r);
    HVX_Vector mag_l = Q6_Vw_vasl_VwVw(mant, sh_l);

    HVX_VectorPred q_gt23 = Q6_Q_vcmp_gt_VwVw(exp, v23);
    HVX_Vector mag = Q6_V_vmux_QVV(q_gt23, mag_l, mag_r);

    HVX_VectorPred q_lt0 = Q6_Q_vcmp_gt_VwVw(zero, exp);
    mag = Q6_V_vmux_QVV(q_lt0, zero, mag);

    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VwVw(zero, v_f32);
    HVX_Vector res = Q6_V_vmux_QVV(q_neg, Q6_Vw_vsub_VwVw(zero, mag), mag);

    HVX_VectorPred q_ovf = Q6_Q_vcmp_gt_VwVw(exp, v30);
    HVX_Vector sat = Q6_V_vmux_QVV(q_neg, Q6_V_vsplat_R(0x80000000), Q6_V_vsplat_R(0x7FFFFFFF));
    return Q6_V_vmux_QVV(q_ovf, sat, res);
}

static inline HVX_Vector ggml_htp_v69_vhf_equals_vh(HVX_Vector v_i16) {
    // Direct 64-lane bit-exact IEEE-754 int16 -> float16 (round-to-nearest-even).
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector v1     = Q6_Vh_vsplat_R(1);
    const HVX_Vector v10    = Q6_Vh_vsplat_R(0x10);
    const HVX_Vector v1f    = Q6_Vh_vsplat_R(0x1F);
    const HVX_Vector v29    = Q6_Vh_vsplat_R(29); // 30 - 1 (implicit bit in mant11 adds +1)
    const HVX_Vector sign_b = Q6_Vh_vsplat_R((int16_t) 0x8000);

    HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VhVh(v_i16, zero);
    HVX_Vector abs_v      = Q6_Vh_vabs_Vh(v_i16); // abs(-32768) = 0x8000 unsigned
    HVX_Vector lz         = Q6_Vuh_vcl0_Vuh(abs_v);
    HVX_Vector norm       = Q6_Vh_vasl_VhVh(abs_v, lz);
    HVX_Vector mant11     = Q6_Vuh_vlsr_VuhR(norm, 5);
    HVX_Vector rem        = Q6_V_vand_VV(norm, v1f);
    HVX_Vector lsb        = Q6_V_vand_VV(mant11, v1);

    HVX_VectorPred r_gt   = Q6_Q_vcmp_gt_VuhVuh(rem, v10);
    HVX_VectorPred r_tie  = Q6_Q_and_QQ(Q6_Q_vcmp_eq_VhVh(rem, v10), Q6_Q_vcmp_eq_VhVh(lsb, v1));
    HVX_Vector r_inc      = Q6_V_vmux_QVV(Q6_Q_or_QQ(r_gt, r_tie), v1, zero);

    HVX_Vector exp        = Q6_Vh_vsub_VhVh(v29, lz);
    HVX_Vector res        = Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(exp, 10), mant11), r_inc);
    res                   = Q6_V_vor_VV(res, Q6_V_vand_VV(v_i16, sign_b));
    return Q6_V_vmux_QVV(q_zero, zero, res);
}

static inline HVX_Vector ggml_htp_v69_vh_equals_vhf(HVX_Vector v_f16) {
    // Direct 64-lane bit-exact float16 -> int16 (truncate toward zero, saturating).
    const HVX_Vector zero     = Q6_V_vzero();
    const HVX_Vector abs_mask = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector mant_msk = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector mant_imp = Q6_Vh_vsplat_R(0x0400);
    const HVX_Vector v15      = Q6_Vh_vsplat_R(15);
    const HVX_Vector v10      = Q6_Vh_vsplat_R(10);
    const HVX_Vector v14      = Q6_Vh_vsplat_R(14);
    const HVX_Vector v5       = Q6_Vh_vsplat_R(5);

    HVX_Vector abs_v = Q6_V_vand_VV(v_f16, abs_mask);
    HVX_Vector exp   = Q6_Vh_vsub_VhVh(Q6_Vuh_vlsr_VuhR(abs_v, 10), v15);
    HVX_Vector mant  = Q6_V_vor_VV(Q6_V_vand_VV(abs_v, mant_msk), mant_imp);

    HVX_Vector sh_r  = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vsub_VhVh(v10, exp), zero), v15);
    HVX_Vector sh_l  = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vsub_VhVh(exp, v10), zero), v5);

    HVX_Vector mag_r = Q6_Vh_vasr_VhVh(mant, sh_r);
    HVX_Vector mag_l = Q6_Vh_vasl_VhVh(mant, sh_l);

    HVX_VectorPred q_gt10 = Q6_Q_vcmp_gt_VhVh(exp, v10);
    HVX_Vector mag = Q6_V_vmux_QVV(q_gt10, mag_l, mag_r);

    HVX_VectorPred q_lt0 = Q6_Q_vcmp_gt_VhVh(zero, exp);
    mag = Q6_V_vmux_QVV(q_lt0, zero, mag);

    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VhVh(zero, v_f16);
    HVX_Vector res = Q6_V_vmux_QVV(q_neg, Q6_Vh_vsub_VhVh(zero, mag), mag);

    HVX_VectorPred q_ovf = Q6_Q_vcmp_gt_VhVh(exp, v14);
    HVX_Vector sat = Q6_V_vmux_QVV(q_neg, Q6_Vh_vsplat_R((int16_t) 0x8000), Q6_Vh_vsplat_R(0x7FFF));
    return Q6_V_vmux_QVV(q_ovf, sat, res);
}

#define Q6_Vsf_equals_Vw(v)       ggml_htp_v69_vsf_equals_vw(v)
#define Q6_Vw_equals_Vsf(v)       ggml_htp_v69_vw_equals_vsf(v)
#define Q6_Vhf_equals_Vh(v)       ggml_htp_v69_vhf_equals_vh(v)
#define Q6_Vh_equals_Vhf(v)       ggml_htp_v69_vh_equals_vhf(v)
#define hvx_vec_i32_to_f32_s24(v) ggml_htp_v69_vsf_equals_vw_s24(v)
#define hvx_vec_i16_to_f16_s11(v) ggml_htp_v69_vhf_equals_vh_s11(v)
#else
#define hvx_vec_i32_to_f32_s24(v) Q6_Vsf_equals_Vw(v)
#define hvx_vec_i16_to_f16_s11(v) Q6_Vhf_equals_Vh(v)
#endif

#define SIZEOF_FP32 (4)
#define SIZEOF_FP16 (2)
#define VLEN        (128)
#define VLEN_FP32   (VLEN / SIZEOF_FP32)
#define VLEN_FP16   (VLEN / SIZEOF_FP16)

typedef union {
    HVX_Vector v;
    uint8_t    b[VLEN];
    uint16_t   h[VLEN_FP16];
    uint32_t   w[VLEN_FP32];
    __fp16     fp16[VLEN_FP16];
    float      fp32[VLEN_FP32];
} __attribute__((aligned(VLEN), packed)) HVX_VectorAlias;

typedef struct {
    HVX_Vector v[2];
} HVX_Vector_x2;

typedef struct {
    HVX_Vector v[4];
} HVX_Vector_x4;

typedef struct {
    HVX_Vector v[8];
} HVX_Vector_x8;

#endif /* HVX_TYPES_H */

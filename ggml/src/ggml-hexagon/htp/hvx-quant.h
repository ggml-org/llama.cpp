#ifndef HVX_QUANT_H
#define HVX_QUANT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "htp-tensor.h"
#include "hvx-arith.h"
#include "hvx-base.h"
#include "hvx-reduce.h"
#include "hvx-repl.h"
#include "hvx-utils.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"

static inline HVX_Vector hvx_vec_reduce_max_32_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    HVX_Vector pair = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), v, Q6_V_vror_VR(v, 62));
    return hvx_vec_repl_2x_f16(pair);
}

static inline void hvx_quantize_row_q8_0_f32(void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
    const HVX_Vector zero      = Q6_V_vzero();

    int i = 0;
    for (; i + 3 < nb; i += 4) {
        HVX_Vector * vx = (HVX_Vector *) (src_ptr + i * QK8_0);

        HVX_Vector vmax0_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
        HVX_Vector vmax1_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
        HVX_Vector vmax2_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
        HVX_Vector vmax3_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));

        HVX_Vector vmax01_hf = hvx_vec_f32_to_f16(vmax0_sf, vmax1_sf);
        HVX_Vector vmax23_hf = hvx_vec_f32_to_f16(vmax2_sf, vmax3_sf);

        HVX_Vector vx01_hf = hvx_vec_f32_to_f16(vx[0], vx[1]);
        HVX_Vector vx23_hf = hvx_vec_f32_to_f16(vx[2], vx[3]);

        HVX_Vector vd01_hf = hvx_vec_mul_f16_f16(vmax01_hf, inv127_hf);
        HVX_Vector vd23_hf = hvx_vec_mul_f16_f16(vmax23_hf, inv127_hf);

        HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
        HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
        vx01_hf                = hvx_vec_mul_f16_f16(vx01_hf, vd01_inv_hf);
        vx23_hf                = hvx_vec_mul_f16_f16(vx23_hf, vd23_inv_hf);

        HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
        HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
        HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

        hvx_vec_store_u(&dst[i + 0].d, 2, vd01_hf);
        hvx_vec_store_u(dst[i + 0].qs, 32, vx_i8);

        hvx_vec_store_u(&dst[i + 1].d, 2, Q6_V_vror_VR(vd01_hf, 64));
        hvx_vec_store_u(dst[i + 1].qs, 32, Q6_V_vror_VR(vx_i8, 32));

        hvx_vec_store_u(&dst[i + 2].d, 2, vd23_hf);
        hvx_vec_store_u(dst[i + 2].qs, 32, Q6_V_vror_VR(vx_i8, 64));

        hvx_vec_store_u(&dst[i + 3].d, 2, Q6_V_vror_VR(vd23_hf, 64));
        hvx_vec_store_u(dst[i + 3].qs, 32, Q6_V_vror_VR(vx_i8, 96));
    }

    for (; i < nb; i++) {
        const float * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx      = *(const HVX_UVector *) block_src;
        HVX_Vector vmax_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx));

        HVX_Vector vmax_hf = hvx_vec_f32_to_f16(vmax_sf, zero);
        HVX_Vector vx_hf   = hvx_vec_f32_to_f16(vx, zero);

        HVX_Vector vd_hf     = hvx_vec_mul_f16_f16(vmax_hf, inv127_hf);
        HVX_Vector vd_inv_hf = hvx_vec_inverse_f16(vd_hf);
        vx_hf                = hvx_vec_mul_f16_f16(vx_hf, vd_inv_hf);

        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(vx_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(&dst[i].d, 2, vd_hf);
        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

static inline void hvx_quantize_row_q8_0_f16(void * restrict dst_ptr, const __fp16 * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0

    int i = 0;
    for (; i + 3 < nb; i += 4) {
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK8_0);
        HVX_Vector vx01_hf = vsrc[0];
        HVX_Vector vx23_hf = vsrc[1];

        HVX_Vector vmax01_hf = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx01_hf));
        HVX_Vector vmax23_hf = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx23_hf));

        HVX_Vector vd01_hf = hvx_vec_mul_f16_f16(vmax01_hf, inv127_hf);
        HVX_Vector vd23_hf = hvx_vec_mul_f16_f16(vmax23_hf, inv127_hf);

        HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
        HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
        vx01_hf                = hvx_vec_mul_f16_f16(vx01_hf, vd01_inv_hf);
        vx23_hf                = hvx_vec_mul_f16_f16(vx23_hf, vd23_inv_hf);

        HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
        HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
        HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

        hvx_vec_store_u(&dst[i + 0].d, 2, vd01_hf);
        hvx_vec_store_u(dst[i + 0].qs, 32, vx_i8);

        hvx_vec_store_u(&dst[i + 1].d, 2, Q6_V_vror_VR(vd01_hf, 64));
        hvx_vec_store_u(dst[i + 1].qs, 32, Q6_V_vror_VR(vx_i8, 32));

        hvx_vec_store_u(&dst[i + 2].d, 2, vd23_hf);
        hvx_vec_store_u(dst[i + 2].qs, 32, Q6_V_vror_VR(vx_i8, 64));

        hvx_vec_store_u(&dst[i + 3].d, 2, Q6_V_vror_VR(vd23_hf, 64));
        hvx_vec_store_u(dst[i + 3].qs, 32, Q6_V_vror_VR(vx_i8, 96));
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; i < nb; i++) {
        const __fp16 * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx_hf   = *(const HVX_UVector *) block_src;
        HVX_Vector vmax_hf = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx_hf));

        HVX_Vector vd_hf     = hvx_vec_mul_f16_f16(vmax_hf, inv127_hf);
        HVX_Vector vd_inv_hf = hvx_vec_inverse_f16(vd_hf);
        vx_hf                = hvx_vec_mul_f16_f16(vx_hf, vd_inv_hf);

        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(vx_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(&dst[i].d, 2, vd_hf);
        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

static inline void hvx_dequantize_row_flat_q8_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK8_0;
    const block_q8_0 * src = (const block_q8_0 *) src_ptr;

    for (int i = 0; i < nb; i++) {
        const HVX_Vector     raw    = *(const HVX_UVector *) &src[i];
        const HVX_Vector     vd_f16 = hvx_vec_repl_f16(raw);
        const HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
        const HVX_Vector     vd     = Q6_V_lo_W(vp_f32);

        const HVX_Vector vq_i8 = Q6_V_vror_VR(raw, SIZEOF_FP16);

        HVX_VectorPair p16   = Q6_Wh_vunpack_Vb(vq_i8);
        HVX_Vector     v_i16 = Q6_V_lo_W(p16);
        HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(v_i16);
        HVX_Vector     v_i32 = Q6_V_lo_W(p32);

        HVX_Vector v_f32 = hvx_vec_i32_to_f32_s24(v_i32);
        HVX_Vector res   = hvx_vec_mul_f32_f32(v_f32, vd);

        float * block_dst = dst_ptr + i * QK8_0;
        hvx_vmem(block_dst) = res;
    }
}

static inline HVX_VectorPair hvx_dequant_q8_0_x4_f16(HVX_Vector v0, HVX_Vector v1,
                                                     HVX_VectorPred q32, HVX_VectorPred q64, HVX_VectorPred q96) {
    HVX_Vector qs = Q6_V_vmux_QVV(q96, Q6_V_valign_VVR(v1, v0, 6), Q6_V_valign_VVR(v1, v0, 8));
    qs            = Q6_V_vmux_QVV(q64, Q6_V_valign_VVR(v1, v0, 4), qs);
    qs            = Q6_V_vmux_QVV(q32, Q6_V_valign_VVR(v1, v0, 2), qs);

    const HVX_Vector s01 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f16(v0), hvx_vec_repl_f16(Q6_V_valign_VVR(v1, v0, 34)));
    const HVX_Vector s23 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f16(Q6_V_valign_VVR(v1, v0, 68)), hvx_vec_repl_f16(Q6_V_valign_VVR(v1, v0, 102)));

    const HVX_VectorPair qh = Q6_Wh_vunpack_Vb(qs);
    const HVX_Vector res01  = hvx_vec_mul_f16_f16(hvx_vec_i16_to_f16_s11(Q6_V_lo_W(qh)), s01);
    const HVX_Vector res23  = hvx_vec_mul_f16_f16(hvx_vec_i16_to_f16_s11(Q6_V_hi_W(qh)), s23);
    return Q6_W_vcombine_VV(res23, res01);
}

static __attribute__((noinline)) void hvx_dequantize_row_flat_q8_0_f16_u(__fp16 * dst_ptr, const void * src_ptr, int32_t nb) {
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);

    const int32_t n_full = nb / 4;
    const int32_t rem    = nb & 3;

    if (rem > 0) {
        const uint8_t * s   = src_base + n_full * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + n_full * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, Q6_V_vzero(), q32, q64, q96);
        if (rem == 3) {
            hvx_vec_store_u(d + 64, 64, Q6_V_hi_W(res));
            hvx_vmemu(d + 0) = Q6_V_lo_W(res);
        } else if (rem == 2) {
            hvx_vmemu(d + 0) = Q6_V_lo_W(res);
        } else {
            hvx_vec_store_u(d + 0, 64, Q6_V_lo_W(res));
        }
    }

    for (int32_t g = n_full - 1; g >= 0; --g) {
        const uint8_t * s   = src_base + g * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + g * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, v1, q32, q64, q96);
        hvx_vmemu(d + 64) = Q6_V_hi_W(res);
        hvx_vmemu(d + 0)  = Q6_V_lo_W(res);
    }
}

// Q8_0 row to f16 (supports in-place dst_ptr == src_ptr), 4 blocks (128 values) per step backwards.
static inline void hvx_dequantize_row_flat_q8_0_f16(__fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int32_t nb = (int32_t) (n / QK8_0);
    if (nb <= 0) {
        return;
    }

    if (!hex_is_aligned(dst_ptr, 128)) {
        hvx_dequantize_row_flat_q8_0_f16_u(dst_ptr, src_ptr, nb);
        return;
    }

    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);

    const int32_t n_full = nb / 4;
    const int32_t rem    = nb & 3;

    if (rem > 0) {
        const uint8_t * s   = src_base + n_full * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + n_full * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, Q6_V_vzero(), q32, q64, q96);
        if (rem == 3) {
            Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 64), Q6_V_hi_W(res));
            hvx_vmem(d + 0) = Q6_V_lo_W(res);
        } else if (rem == 2) {
            hvx_vmem(d + 0) = Q6_V_lo_W(res);
        } else {
            Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 0), Q6_V_lo_W(res));
        }
    }

    for (int32_t g = n_full - 1; g >= 0; --g) {
        const uint8_t * s   = src_base + g * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + g * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, v1, q32, q64, q96);
        hvx_vmem(d + 64) = Q6_V_hi_W(res);
        hvx_vmem(d + 0)  = Q6_V_lo_W(res);
    }
}

static inline void hvx_dequantize_row_flat_f16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;
    const _Float16 * src = (const _Float16 *) src_ptr;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v_f16 = *(const HVX_UVector *) (src + i * VLEN_FP32);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(v_f16);
        HVX_Vector res = Q6_V_lo_W(vp_f32);

        hvx_vmem(dst_ptr + i * VLEN_FP32) = res;
    }

    if (nloe) {
        HVX_Vector v_f16 = *(const HVX_UVector *) (src + nvec * VLEN_FP32);
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(v_f16);
        HVX_Vector res = Q6_V_lo_W(vp_f32);

        hvx_vec_store_a(dst_ptr + nvec * VLEN_FP32, nloe * sizeof(float), res);
    }
}

static inline void hvx_dequantize_row_flat_bf16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;
    const uint16_t * src = (const uint16_t *) src_ptr;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v_bf16 = *(const HVX_UVector *) (src + i * VLEN_FP32);
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(v_bf16);
        HVX_Vector res = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);

        hvx_vmem(dst_ptr + i * VLEN_FP32) = res;
    }

    if (nloe) {
        HVX_Vector v_bf16 = *(const HVX_UVector *) (src + nvec * VLEN_FP32);
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(v_bf16);
        HVX_Vector res = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);

        hvx_vec_store_a(dst_ptr + nvec * VLEN_FP32, nloe * sizeof(float), res);
    }
}

static inline void hvx_dequantize_row_flat_q1_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
        1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
        1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
        1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
    };
    const int nb = n / QK1_0;
    const block_q1_0 * src = (const block_q1_0 *) src_ptr;
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    for (int i = 0; i < nb; i++) {
        const HVX_Vector raw    = *(const HVX_UVector *) &src[i];
        const HVX_Vector vd_f16 = hvx_vec_repl_f16(raw);
        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
        const HVX_Vector neg_vd = Q6_V_vxor_VV(vd, v_sign_bit);
        const HVX_Vector v_qs   = Q6_V_vror_VR(raw, SIZEOF_FP16);

        float * block_dst = dst_ptr + i * QK1_0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            HVX_Vector v_bits = hvx_vec_repl_u32(q == 0 ? v_qs : Q6_V_vror_VR(v_qs, 4 * q));
            HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(block_dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_flat_q2_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK2_0;
    const block_q2_0 * src = (const block_q2_0 *) src_ptr;
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    for (int i = 0; i < nb; i++) {
        const HVX_Vector raw    = *(const HVX_UVector *) &src[i];
        const HVX_Vector vd_f16 = hvx_vec_repl_f16(raw);
        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));

        const HVX_Vector vq  = Q6_V_vror_VR(raw, SIZEOF_FP16);
        HVX_Vector v0  = Q6_V_vand_VV(vq, mask_03);
        HVX_Vector v1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 2), mask_03);
        HVX_Vector v2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 4), mask_03);
        HVX_Vector v3  = Q6_Vub_vlsr_VubR(vq, 6);

        HVX_Vector v01 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -1));
        HVX_Vector v23 = Q6_V_lo_W(Q6_W_vshuff_VVR(v3, v2, -1));
        HVX_Vector v64 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(v23, v01, -2)), v_one);

        HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v64);
        HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));

        float * block_dst = dst_ptr + i * QK2_0;
        hvx_vmem(block_dst + 0)  = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), vd);
        hvx_vmem(block_dst + 32) = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_hi_W(p32)), vd);
    }
}

static inline void hvx_dequantize_row_flat_q4_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK4_0;
    const block_q4_0 * src = (const block_q4_0 *) src_ptr;

    const HVX_VectorPred q16 = Q6_Q_vsetq_R(16);
    const HVX_Vector v_eight = Q6_Vb_vsplat_R(8);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_zero  = Q6_V_vzero();

    for (int i = 0; i < nb; i++) {
        const HVX_Vector     raw    = *(const HVX_UVector *) &src[i];
        const HVX_Vector     vd_f16 = hvx_vec_repl_f16(raw);
        const HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(vd_f16);
        const HVX_Vector     vd     = Q6_V_lo_W(vp_f32);

        const HVX_Vector vq   = Q6_V_vror_VR(raw, SIZEOF_FP16);
        const HVX_Vector v_lo = Q6_V_vand_VV(vq, mask_0f);
        HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);

        HVX_Vector v_lo_s8 = Q6_Vb_vsub_VbVb(v_lo, v_eight);
        HVX_Vector v_hi_s8 = Q6_Vb_vsub_VbVb(v_hi, v_eight);

        HVX_Vector v32 = Q6_V_vmux_QVV(q16, v_lo_s8, Q6_V_vlalign_VVR(v_hi_s8, v_zero, 16));

        HVX_VectorPair p16   = Q6_Wh_vunpack_Vb(v32);
        HVX_Vector     v_i16 = Q6_V_lo_W(p16);
        HVX_VectorPair p32   = Q6_Ww_vunpack_Vh(v_i16);
        HVX_Vector     v_i32 = Q6_V_lo_W(p32);

        HVX_Vector v_f32 = hvx_vec_i32_to_f32_s24(v_i32);
        HVX_Vector res   = hvx_vec_mul_f32_f32(v_f32, vd);

        hvx_vmem(dst_ptr + i * QK4_0) = res;
    }
}

static inline void hvx_unpack_q4_k_q5_k_scales(HVX_Vector raw, HVX_Vector * vd_all, HVX_Vector * vm_all) {
    const HVX_VectorPred q4      = Q6_Q_vsetq_R(4);
    const HVX_Vector     mask_3f = Q6_Vb_vsplat_R(0x3F);
    const HVX_Vector     mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     mask_c0 = Q6_Vb_vsplat_R(0xC0);

    const HVX_Vector v_dm = Q6_V_lo_W(hvx_vec_f16_to_f32(raw));
    const HVX_Vector vd   = hvx_vec_repl_f32(v_dm);
    const HVX_Vector vmin = hvx_vec_repl_f32(Q6_V_vror_VR(v_dm, SIZEOF_FP32));

    const HVX_Vector v_sc0 = Q6_V_vror_VR(raw, 4);
    const HVX_Vector v_sc4 = Q6_V_vror_VR(v_sc0, 4);
    const HVX_Vector v_sc8 = Q6_V_vror_VR(v_sc0, 8);

    const HVX_Vector v_sc_lo = Q6_V_vand_VV(v_sc0, mask_3f);
    const HVX_Vector v_m_lo  = Q6_V_vand_VV(v_sc4, mask_3f);
    const HVX_Vector v_sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(v_sc8, mask_0f), Q6_Vub_vlsr_VubR(Q6_V_vand_VV(v_sc0, mask_c0), 2));
    const HVX_Vector v_m_hi  = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(v_sc8, 4), Q6_Vub_vlsr_VubR(Q6_V_vand_VV(v_sc4, mask_c0), 2));

    const HVX_Vector v_sc_b = Q6_V_vmux_QVV(q4, v_sc_lo, Q6_V_vror_VR(v_sc_hi, VLEN - 4));
    const HVX_Vector v_m_b  = Q6_V_vmux_QVV(q4, v_m_lo,  Q6_V_vror_VR(v_m_hi,  VLEN - 4));

    const HVX_Vector v_sc_f32 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_sc_b)))));
    const HVX_Vector v_m_f32  = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_m_b)))));

    *vd_all = hvx_vec_mul_f32_f32(v_sc_f32, vd);
    *vm_all = hvx_vec_mul_f32_f32(v_m_f32, vmin);
}

static inline void hvx_dequantize_row_flat_q4_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q4_K * src = (const block_q4_K *) src_ptr;
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);

    for (int i = 0; i < nb; i++) {
        const HVX_Vector raw = *(const HVX_UVector *) &src[i];
        HVX_Vector vd_all, vm_all;
        hvx_unpack_q4_k_q5_k_scales(raw, &vd_all, &vm_all);

        float * y = dst_ptr + i * QK_K;

        for (int step = 0; step < 4; ++step) {
            HVX_Vector vq   = *(const HVX_UVector *) (src[i].qs + step * 32);
            HVX_Vector v_lo = Q6_V_vand_VV(vq, mask_0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);

            HVX_VectorPair p16_lo = Q6_Wuh_vunpack_Vub(v_lo);
            HVX_VectorPair p32_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_lo));
            HVX_Vector     v_i32_lo = Q6_V_lo_W(p32_lo);
            HVX_Vector     v_f32_lo = hvx_vec_i32_to_f32_s24(v_i32_lo);

            HVX_Vector vd1 = hvx_vec_repl_f32(Q6_V_vror_VR(vd_all, (2 * step + 0) * SIZEOF_FP32));
            HVX_Vector vm1 = hvx_vec_repl_f32(Q6_V_vror_VR(vm_all, (2 * step + 0) * SIZEOF_FP32));
            HVX_Vector v_out1 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_lo, vd1), vm1);
            hvx_vmem(y + 0) = v_out1;

            HVX_VectorPair p16_hi = Q6_Wuh_vunpack_Vub(v_hi);
            HVX_VectorPair p32_hi = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_hi));
            HVX_Vector     v_i32_hi = Q6_V_lo_W(p32_hi);
            HVX_Vector     v_f32_hi = hvx_vec_i32_to_f32_s24(v_i32_hi);

            HVX_Vector vd2 = hvx_vec_repl_f32(Q6_V_vror_VR(vd_all, (2 * step + 1) * SIZEOF_FP32));
            HVX_Vector vm2 = hvx_vec_repl_f32(Q6_V_vror_VR(vm_all, (2 * step + 1) * SIZEOF_FP32));
            HVX_Vector v_out2 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_hi, vd2), vm2);
            hvx_vmem(y + 32) = v_out2;

            y += 64;
        }
    }
}

static inline void hvx_dequantize_row_flat_q5_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q5_K * src = (const block_q5_K *) src_ptr;
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_01 = Q6_Vb_vsplat_R(1);

    for (int i = 0; i < nb; i++) {
        const HVX_Vector raw = *(const HVX_UVector *) &src[i];
        HVX_Vector vd_all, vm_all;
        hvx_unpack_q4_k_q5_k_scales(raw, &vd_all, &vm_all);

        HVX_Vector v_qh = Q6_V_vror_VR(raw, 16);
        float * y = dst_ptr + i * QK_K;

        for (int step = 0; step < 4; ++step) {
            HVX_Vector v_ql = *(const HVX_UVector *) (src[i].qs + step * 32);
            HVX_Vector v_lo = Q6_V_vand_VV(v_ql, mask_0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(v_ql, 4);

            HVX_Vector v_h1 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2 * step), mask_01), 4);
            HVX_Vector v_val1 = Q6_V_vor_VV(v_lo, v_h1);

            HVX_VectorPair p16_1 = Q6_Wuh_vunpack_Vub(v_val1);
            HVX_VectorPair p32_1 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_1));
            HVX_Vector     v_i32_1 = Q6_V_lo_W(p32_1);
            HVX_Vector     v_f32_1 = hvx_vec_i32_to_f32_s24(v_i32_1);

            HVX_Vector vd1 = hvx_vec_repl_f32(Q6_V_vror_VR(vd_all, (2 * step + 0) * SIZEOF_FP32));
            HVX_Vector vm1 = hvx_vec_repl_f32(Q6_V_vror_VR(vm_all, (2 * step + 0) * SIZEOF_FP32));
            HVX_Vector v_out1 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_1, vd1), vm1);
            hvx_vmem(y + 0) = v_out1;

            HVX_Vector v_h2 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2 * step + 1), mask_01), 4);
            HVX_Vector v_val2 = Q6_V_vor_VV(v_hi, v_h2);

            HVX_VectorPair p16_2 = Q6_Wuh_vunpack_Vub(v_val2);
            HVX_VectorPair p32_2 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_2));
            HVX_Vector     v_i32_2 = Q6_V_lo_W(p32_2);
            HVX_Vector     v_f32_2 = hvx_vec_i32_to_f32_s24(v_i32_2);

            HVX_Vector vd2 = hvx_vec_repl_f32(Q6_V_vror_VR(vd_all, (2 * step + 1) * SIZEOF_FP32));
            HVX_Vector vm2 = hvx_vec_repl_f32(Q6_V_vror_VR(vm_all, (2 * step + 1) * SIZEOF_FP32));
            HVX_Vector v_out2 = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(v_f32_2, vd2), vm2);
            hvx_vmem(y + 32) = v_out2;

            y += 64;
        }
    }
}

static inline void hvx_dequantize_row_flat_q6_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int nb = n / QK_K;
    const block_q6_K * src = (const block_q6_K *) src_ptr;

    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_Vector v32_b   = Q6_Vb_vsplat_R(32);
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    for (int i = 0; i < nb; i++) {
        // load the last 128 bytes of the 210-byte block (scales at +110, d at +126)
        const HVX_Vector raw_tail = *(const HVX_UVector *) ((const uint8_t *) &src[i] + sizeof(block_q6_K) - VLEN);
        const HVX_Vector vd_f16   = hvx_vec_repl_f16(Q6_V_vror_VR(raw_tail, VLEN - SIZEOF_FP16));
        const HVX_Vector vd       = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));

        const HVX_Vector v_sc_b   = Q6_V_vror_VR(raw_tail, VLEN - SIZEOF_FP16 - QK_K / 16);
        const HVX_Vector v_sc_f32 = Q6_Vsf_equals_Vw(Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_sc_b)))));
        const HVX_Vector v_s_all  = hvx_vec_mul_f32_f32(v_sc_f32, vd);

        const uint8_t * restrict ql = src[i].ql;
        const uint8_t * restrict qh = src[i].qh;

        float * y = dst_ptr + i * QK_K;

        for (int half = 0; half < 2; ++half) {
            const HVX_Vector v_s = (half == 0) ? v_s_all : Q6_V_vror_VR(v_s_all, 8 * SIZEOF_FP32);

            HVX_Vector vscale1 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f32(v_s),
                                                    hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 1 * SIZEOF_FP32)));
            HVX_Vector vscale2 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 2 * SIZEOF_FP32)),
                                                    hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 3 * SIZEOF_FP32)));
            HVX_Vector vscale3 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 4 * SIZEOF_FP32)),
                                                    hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 5 * SIZEOF_FP32)));
            HVX_Vector vscale4 = Q6_V_vmux_QVV(q64, hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 6 * SIZEOF_FP32)),
                                                    hvx_vec_repl_f32(Q6_V_vror_VR(v_s, 7 * SIZEOF_FP32)));

            HVX_Vector v_ql0 = *(const HVX_UVector *) (ql);
            HVX_Vector v_ql1 = *(const HVX_UVector *) (ql + 32);
            HVX_Vector v_qh  = *(const HVX_UVector *) (qh);

            HVX_Vector ql0_lo = Q6_V_vand_VV(v_ql0, mask_0f);
            HVX_Vector qh_0   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_qh, mask_03), 4);
            HVX_Vector v_q1   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql0_lo, qh_0), v32_b);

            HVX_Vector ql1_lo = Q6_V_vand_VV(v_ql1, mask_0f);
            HVX_Vector qh_1   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 2), mask_03), 4);
            HVX_Vector v_q2   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql1_lo, qh_1), v32_b);

            HVX_Vector ql0_hi = Q6_Vub_vlsr_VubR(v_ql0, 4);
            HVX_Vector qh_2   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 4), mask_03), 4);
            HVX_Vector v_q3   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql0_hi, qh_2), v32_b);

            HVX_Vector ql1_hi = Q6_Vub_vlsr_VubR(v_ql1, 4);
            HVX_Vector qh_3   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh, 6), mask_03), 4);
            HVX_Vector v_q4   = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(ql1_hi, qh_3), v32_b);

            HVX_VectorPair p16_1 = Q6_Wh_vunpack_Vb(v_q1);
            HVX_VectorPair p32_1 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_1));
            HVX_Vector     v_f32_1 = hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32_1));
            hvx_vmem(y + 0) = hvx_vec_mul_f32_f32(v_f32_1, vscale1);

            HVX_VectorPair p16_2 = Q6_Wh_vunpack_Vb(v_q2);
            HVX_VectorPair p32_2 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_2));
            HVX_Vector     v_f32_2 = hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32_2));
            hvx_vmem(y + 32) = hvx_vec_mul_f32_f32(v_f32_2, vscale2);

            HVX_VectorPair p16_3 = Q6_Wh_vunpack_Vb(v_q3);
            HVX_VectorPair p32_3 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_3));
            HVX_Vector     v_f32_3 = hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32_3));
            hvx_vmem(y + 64) = hvx_vec_mul_f32_f32(v_f32_3, vscale3);

            HVX_VectorPair p16_4 = Q6_Wh_vunpack_Vb(v_q4);
            HVX_VectorPair p32_4 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16_4));
            HVX_Vector     v_f32_4 = hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32_4));
            hvx_vmem(y + 96) = hvx_vec_mul_f32_f32(v_f32_4, vscale4);

            y  += 128;
            ql += 64;
            qh += 32;
        }
    }
}

// bytes row, row + 32, row + 64 and row + 96 of v, to bytes 0..3
static inline void hvx_dequantize_row_tiled_q8_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int group = 7; group >= 0; --group) {
            const HVX_Vector v = Q6_V_vror_VR(hvx_vmem(tile + group * VLEN), 4 * row);
            vq = Q6_V_vmux_QVV(first4, v, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 1024);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline void hvx_dequantize_row_tiled_q4_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4  = Q6_Q_vsetq_R(4);
    const HVX_Vector     mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     i8      = Q6_Vb_vsplat_R(8);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int i = 3; i >= 0; --i) {
            const HVX_Vector plane = Q6_V_vror_VR(hvx_vmem(tile + i * VLEN), 4 * row);
            const HVX_Vector hi    = Q6_Vub_vlsr_VubR(plane, 4);
            const HVX_Vector lo    = Q6_V_vand_VV(plane, mask_0f);
            vq = Q6_V_vmux_QVV(first4, hi, Q6_V_vror_VR(vq, VLEN - 4));
            vq = Q6_V_vmux_QVV(first4, lo, Q6_V_vror_VR(vq, VLEN - 4));
        }
        vq = Q6_Vb_vsub_VbVb(vq, i8);

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline void hvx_dequantize_row_tiled_q4_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4  = Q6_Q_vsetq_R(4);
    const HVX_Vector     mask_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int i = 3; i >= 0; --i) {
            const HVX_Vector plane = Q6_V_vror_VR(hvx_vmem(tile + i * VLEN), 4 * row);
            const HVX_Vector hi    = Q6_Vub_vlsr_VubR(plane, 4);
            const HVX_Vector lo    = Q6_V_vand_VV(plane, mask_0f);
            vq = Q6_V_vmux_QVV(first4, hi, Q6_V_vror_VR(vq, VLEN - 4));
            vq = Q6_V_vmux_QVV(first4, lo, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q5_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4  = Q6_Q_vsetq_R(4);
    const HVX_Vector     mask_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector p5 = Q6_V_vror_VR(hvx_vmem(tile + 640), 4 * row);
        HVX_Vector vq = Q6_V_vzero();
        for (int i = 3; i >= 0; --i) {
            const HVX_Vector plane = Q6_V_vror_VR(hvx_vmem(tile + i * VLEN), 4 * row);
            const HVX_Vector hi    = Q6_V_vandor_VQR(Q6_Vub_vlsr_VubR(plane, 4), Q6_Q_vand_VR(p5, 0x01010101u << (2 * i + 1)), 0x10101010);
            const HVX_Vector lo    = Q6_V_vandor_VQR(Q6_V_vand_VV(plane, mask_0f), Q6_Q_vand_VR(p5, 0x01010101u << (2 * i + 0)), 0x10101010);
            vq = Q6_V_vmux_QVV(first4, hi, Q6_V_vror_VR(vq, VLEN - 4));
            vq = Q6_V_vmux_QVV(first4, lo, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q6_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first4 = Q6_Q_vsetq_R(4);
    const HVX_VectorPred first16 = Q6_Q_vsetq_R(16 * sizeof(float));
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector vq = Q6_V_vzero();
        for (int group = 7; group >= 0; --group) {
            const HVX_Vector lo_plane = Q6_V_vror_VR(hvx_vmem(tile + (group >> 1) * VLEN), 4 * row);
            const HVX_Vector hi_plane = Q6_V_vror_VR(hvx_vmem(tile + 512 + (group >> 2) * VLEN), 4 * row);
            const HVX_Vector lo = (group & 1) ? Q6_Vub_vlsr_VubR(lo_plane, 4) : Q6_V_vand_VV(lo_plane, mask_0f);
            const HVX_Vector hi = Q6_Vub_vlsr_VubR(hi_plane, 2 * (group & 3));
            const HVX_Vector packed = Q6_V_vor_VV(lo, Q6_Vw_vasl_VwR(Q6_V_vand_VV(hi, mask_03), 4));
            vq = Q6_V_vmux_QVV(first4, packed, Q6_V_vror_VR(vq, VLEN - 4));
        }

        const HVX_Vector scales = hvx_vmem(tile + 768);
        const HVX_Vector scale_lo_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale_hi_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 64 + 2 * row));
        const HVX_Vector scale_lo = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_lo_hf));
        const HVX_Vector scale_hi = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hi_hf));
        const HVX_Vector scale = Q6_V_vmux_QVV(first16, scale_lo, scale_hi);
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(vq, Q6_Vb_vsplat_R(32)));
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        *(HVX_Vector *) dst = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
    }
}

static inline HVX_Vector hvx_dequantize_tiled_f16_gather4(const uint8_t * p, uint32_t r_byte) {
    HVX_Vector w0  = Q6_V_vror_VR(hvx_vmem(p + 0 * VLEN), r_byte);
    HVX_Vector w1  = Q6_V_vror_VR(hvx_vmem(p + 1 * VLEN), r_byte);
    HVX_Vector w01 = Q6_V_lo_W(Q6_W_vshuff_VVR(w1, w0, 4));
    HVX_Vector w2  = Q6_V_vror_VR(hvx_vmem(p + 2 * VLEN), r_byte);
    HVX_Vector w3  = Q6_V_vror_VR(hvx_vmem(p + 3 * VLEN), r_byte);
    HVX_Vector w23 = Q6_V_lo_W(Q6_W_vshuff_VVR(w3, w2, 4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(w23, w01, 8));
}

static inline HVX_Vector hvx_gather_tiled_f16_row_k(const uint8_t * tile, uint32_t r_byte) {
    HVX_Vector g0  = hvx_dequantize_tiled_f16_gather4(tile +  0 * VLEN, r_byte);
    HVX_Vector g1  = hvx_dequantize_tiled_f16_gather4(tile +  4 * VLEN, r_byte);
    HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, 16));
    asm volatile("" : "+v"(g01));

    HVX_Vector g2  = hvx_dequantize_tiled_f16_gather4(tile +  8 * VLEN, r_byte);
    HVX_Vector g3  = hvx_dequantize_tiled_f16_gather4(tile + 12 * VLEN, r_byte);
    HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, 16));

    return Q6_V_lo_W(Q6_W_vshuff_VVR(g23, g01, 32));
}

static inline void hvx_dequantize_row_tiled_f16_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t r_byte = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector g = hvx_gather_tiled_f16_row_k(tile, r_byte);
        *(HVX_Vector *) dst = Q6_V_lo_W(hvx_vec_f16_to_f32(g));
    }
}

static inline void hvx_dequantize_row_tiled_f16_f16(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    HVX_Vector * vdst = (HVX_Vector *) dst_spad;
    const uint32_t r_byte = 4 * row;
    const uint32_t n_pairs = n_k_tiles / 2;

    for (uint32_t pair = 0; pair < n_pairs; ++pair) {
        const uint8_t * tile0 = src_spad + (2 * pair + 0) * tile_stride;
        const uint8_t * tile1 = src_spad + (2 * pair + 1) * tile_stride;
        HVX_Vector g0 = hvx_gather_tiled_f16_row_k(tile0, r_byte);
        asm volatile("" : "+v"(g0));
        HVX_Vector g1 = hvx_gather_tiled_f16_row_k(tile1, r_byte);
        vdst[pair] = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, 64));
    }

    if (n_k_tiles & 1) {
        const uint8_t * tile = src_spad + (2 * n_pairs) * tile_stride;
        HVX_Vector g = hvx_gather_tiled_f16_row_k(tile, r_byte);
        hvx_vec_store_a(&vdst[n_pairs], HTP_TENSOR_TILE_N_COLS * sizeof(__fp16), g);
    }
}

static inline void hvx_dequantize_row_tiled_q1_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  8, 1u << 16, 1u << 24,
        1u <<  1, 1u <<  9, 1u << 17, 1u << 25,
        1u <<  2, 1u << 10, 1u << 18, 1u << 26,
        1u <<  3, 1u << 11, 1u << 19, 1u << 27,
        1u <<  4, 1u << 12, 1u << 20, 1u << 28,
        1u <<  5, 1u << 13, 1u << 21, 1u << 29,
        1u <<  6, 1u << 14, 1u << 22, 1u << 30,
        1u <<  7, 1u << 15, 1u << 23, 1u << 31,
    };
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_K_Q1_0;

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector vd       = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector neg_vd   = Q6_V_vxor_VV(vd, v_sign_bit);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const HVX_Vector v_bits = hvx_vec_repl_u32(Q6_V_vror_VR(hvx_vmem(tile + q * VLEN), 4 * row));
            const HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_tiled_q2_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_K_Q2_0;

        const HVX_Vector v_packed = hvx_dequantize_tiled_f16_gather4(tile, 4 * row);
        const HVX_Vector p0 = Q6_V_vand_VV(v_packed, mask_03);
        const HVX_Vector p1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 2), mask_03);
        const HVX_Vector p2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 4), mask_03);
        const HVX_Vector p3 = Q6_Vub_vlsr_VubR(v_packed, 6);

        const HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -4));
        const HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -4));
        const HVX_Vector vq  = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8)), v_one);

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale    = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + 0)  = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_lo_W(p32)), scale);
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(hvx_vec_i32_to_f32_s24(Q6_V_hi_W(p32)), scale);
    }
}

#endif // HVX_QUANT_H

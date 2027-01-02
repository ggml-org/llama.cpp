#ifndef HTP_MATMUL_INTERNAL_H
#define HTP_MATMUL_INTERNAL_H

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>

#include <math.h>
#include <string.h>
#include <stdatomic.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"
#include "hvx-copy.h"
#include "hvx-norm.h"
#include "hmx-utils.h"
#include "hmx-queue.h"

#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "htp-vtcm.h"

#define htp_matmul_tensors_preamble                                                 \
    const struct htp_tensor * restrict __attribute__((unused)) src0 = octx->src[0]; \
    const struct htp_tensor * restrict __attribute__((unused)) src1 = octx->src[1]; \
    const struct htp_tensor * restrict __attribute__((unused)) bias =               \
        (octx->op == HTP_OP_MUL_MAT_ADD) ? octx->src[2] : NULL;                     \
    const struct htp_tensor * restrict __attribute__((unused))  dst = octx->dst;    \
    const struct htp_tensor * restrict __attribute__((unused))  act = src1;         \
                                                                                    \
    const uint32_t __attribute__((unused)) ne00 = src0->ne[0];                      \
    const uint32_t __attribute__((unused)) ne01 = src0->ne[1];                      \
    const uint32_t __attribute__((unused)) ne02 = src0->ne[2];                      \
    const uint32_t __attribute__((unused)) ne03 = src0->ne[3];                      \
                                                                                    \
    const uint32_t __attribute__((unused)) ne10 = src1->ne[0];                      \
    const uint32_t __attribute__((unused)) ne11 = src1->ne[1];                      \
    const uint32_t __attribute__((unused)) ne12 = src1->ne[2];                      \
    const uint32_t __attribute__((unused)) ne13 = src1->ne[3];                      \
                                                                                    \
    const uint32_t __attribute__((unused)) ne0 = dst->ne[0];                        \
    const uint32_t __attribute__((unused)) ne1 = dst->ne[1];                        \
    const uint32_t __attribute__((unused)) ne2 = dst->ne[2];                        \
    const uint32_t __attribute__((unused)) ne3 = dst->ne[3];                        \
                                                                                    \
    const uint32_t __attribute__((unused)) nb00 = src0->nb[0];                      \
    const uint32_t __attribute__((unused)) nb01 = src0->nb[1];                      \
    const uint32_t __attribute__((unused)) nb02 = src0->nb[2];                      \
    const uint32_t __attribute__((unused)) nb03 = src0->nb[3];                      \
                                                                                    \
    const uint32_t __attribute__((unused)) nb10 = src1->nb[0];                      \
    const uint32_t __attribute__((unused)) nb11 = src1->nb[1];                      \
    const uint32_t __attribute__((unused)) nb12 = src1->nb[2];                      \
    const uint32_t __attribute__((unused)) nb13 = src1->nb[3];                      \
                                                                                    \
    const uint32_t __attribute__((unused)) nb0 = dst->nb[0];                        \
    const uint32_t __attribute__((unused)) nb1 = dst->nb[1];                        \
    const uint32_t __attribute__((unused)) nb2 = dst->nb[2];                        \
    const uint32_t __attribute__((unused)) nb3 = dst->nb[3];

// --- Shared LUTs (defined in matmul-ops.c) ---

extern const uint8_t expand_x32_e8m0[128];
extern const uint8_t kvalues_iq4nl_lut[];
extern const uint8_t kvalues_iq3s_lut[128];
extern const uint8_t kvalues_iq3xxs_lut[128];
extern const uint8_t kvalues_mxfp4_lut[];
extern const uint8_t * iq2xxs_vtcm_lut;

void iq2xxs_lut_copy(uint8_t * restrict lut);

static inline void hvx_mm_iq2xxs_lut_init(uint8_t * restrict base, const struct htp_mm_hvx_vtcm_layout * restrict L) {
    if (L->lut_bytes == 0) {
        return;
    }
    iq2xxs_lut_copy(base + L->off_lut);
}

// --- Shared Quant Unpack Helpers ---

static inline HVX_Vector unpack_q1_0_group(
    HVX_Vector v_plane,
    int g,
    HVX_Vector v_neg_one,
    HVX_Vector v_pos_one
) {
    HVX_VectorPred q = Q6_Q_vand_VR(v_plane, 0x01010101u << g);
    return Q6_V_vmux_QVV(q, v_pos_one, v_neg_one);
}

// Q5_K: OR 0x10 into every lane of v whose flag j is set in the plane (see HTP_TENSOR_TILE_SIZE_Q5_K)
static inline HVX_Vector hvx_q5k_or_hibit(HVX_Vector v, HVX_Vector v_plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(v_plane, 0x01010101u << j);
    return Q6_V_vandor_VQR(v, q, 0x10101010);
}

// OR 0xF0 into every lane of v whose flag j is set in the plane, i.e. 4-bit value | 0xF0 = q - 16 where the 5th bit is clear (Q5_0)
static inline HVX_Vector hvx_q5_0_or_neg(HVX_Vector v, HVX_Vector v_plane, int j) {
    HVX_VectorPred q = Q6_Q_vand_VR(v_plane, 0x01010101u << j);
    return Q6_V_vandor_VQR(v, q, 0xF0F0F0F0);
}

// Q6_K weights are stored unsigned (0..63), see HTP_TENSOR_TILE_SIZE_Q6_K. Unpack k-group g of a tile to signed bytes (q - 32)
static inline HVX_Vector unpack_q6_k_group(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_0f, HVX_Vector mask_03, HVX_Vector i32) {
    HVX_Vector v_lo = (g & 1) ? Q6_Vub_vlsr_VubR(vptr[g >> 1], 4) : Q6_V_vand_VV(vptr[g >> 1], mask_0f);
    HVX_Vector v_hi = (g & 3) ? Q6_Vub_vlsr_VubR(vptr[4 + (g >> 2)], 2 * (g & 3)) : vptr[4 + (g >> 2)];
    HVX_Vector v_q  = Q6_V_vor_VV(v_lo, Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_hi, mask_03), 4));
    return Q6_Vb_vsub_VbVb(v_q, i32);
}

// Q3_K / Q2_K: low 2 bits of k-group g, see HTP_TENSOR_TILE_SIZE_Q3_K
static inline HVX_Vector unpack_q3_k_low2(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_03) {
    HVX_Vector v = vptr[g >> 2];
    if ((g & 3) == 3) {
        return Q6_Vub_vlsr_VubR(v, 6);
    }
    if (g & 3) {
        v = Q6_Vub_vlsr_VubR(v, 2 * (g & 3));
    }
    return Q6_V_vand_VV(v, mask_03);
}

// Q3_K k-group g as signed bytes: low2 | 0xFC (= low2 - 4) where bit g of vector 2 is set
static inline HVX_Vector unpack_q3_k_group(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_03) {
    HVX_VectorPred q_neg = Q6_Q_vand_VR(vptr[2], 0x01010101u << g);
    return Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, g, mask_03), q_neg, 0xFCFCFCFC);
}

// Q2_K: fp16 d (*v_d) and -dmin (*v_m) of the 32 rows of a super-block (8 tiles, VTCM stride 384), each in both vector halves
static inline void q2_k_load_dmin(const uint8_t * restrict sb, HVX_Vector * restrict v_d, HVX_Vector * restrict v_m) {
    HVX_Vector v_dd = Q6_V_vzero();  // lanes 0..31: d, lanes 32..63: -dmin

    #pragma unroll
    for (int j = 0; j < 8; j++) {
        HVX_Vector v = hvx_vmem(sb + j * 384 + 256);  // the slice is at bytes 64..79
        v_dd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16 * j), v_dd, Q6_V_vror_VR(v, (64 - 16 * j) & 127));
    }

    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    HVX_Vector     v_r  = Q6_V_vror_VR(v_dd, 64);
    *v_d = Q6_V_vmux_QVV(q_lo, v_dd, v_r);
    *v_m = Q6_V_vmux_QVV(q_lo, v_r, v_dd);
}

// Q2_K: fp16 D = d * scale and M = -dmin * min of a tile from its scale bytes, in the lanes of the Q6_K scales
static inline void q2_k_unpack_scales(const uint8_t * restrict tile, HVX_Vector v_d, HVX_Vector v_m,
                                      HVX_Vector * restrict v_D, HVX_Vector * restrict v_M) {
    HVX_Vector v_sc = hvx_vmem(tile + 256);
    HVX_Vector v_l  = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(v_sc, Q6_Vb_vsplat_R(0x0F))));
    HVX_Vector v_mn = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(v_sc, 4)));
    // qf32 product: rounds like GGML_FP32_TO_FP16(d * scale) (qf16 is off by 1 ulp for many values on v73)
    *v_D = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_l), v_d));
    *v_M = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_mn), v_m));
}

#define IQ2XXS_GROUPS          4           // 8-element grid entries per tile row
#define IQ2XXS_TILES_PER_SB    8           // 256 / 32
#define IQ2XXS_CODE_SHIFT      1           // log2(2 B per grid code)
#define IQ2XXS_WORD_BYTES      4
#define IQ2XXS_IDX_BITS        8
#define IQ2XXS_IDX_MASK        0xFF
#define IQ2XXS_SIGN_BITS       7
#define IQ2XXS_SIGN_MASK       0x7F
#define IQ2XXS_PARITY_SHIFT    7
#define IQ2XXS_SCALE_SHIFT     28
#define IQ2XXS_D_SLICE_OFF     256         // 4 fp16 d of the tile, after the 32 rows x 8 B
#define IQ2XXS_D_SCALE         0.125f      // db = d * (2 * scale + 1) / 8
#define IQ2XXS_D_SLICE_BYTES   8
#define IQ2XXS_SIGN_PRED_LO    0x08040201  // sign bit of bytes 0..3 of an 8-element group
#define IQ2XXS_SIGN_PRED_HI    0x80402010  // sign bit of bytes 4..7
#define IQ2XXS_IDX_LO_MASK     0x1FE       // index byte << 1, halfword 0 of a lane
#define IQ2XXS_IDX_HI_MASK     0x1FE0000   // index byte << 1, halfword 1 of a lane
#define IQ2XXS_NIB_LO_MASK     0x00000F0F  // nibbles of the code bytes, lane bytes 0..1
#define IQ2XXS_NIB_HI_MASK     0x0F0F0000  // nibbles of the code bytes, lane bytes 2..3

static inline HVX_Vector * iq2xxs_tile_scratch(const uint8_t * tile) {
    return (HVX_Vector *) (tile + htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS) - HTP_TENSOR_TILE_SCRATCH_IQ2_XXS);
}

// IQ2_XXS: start the 2 halfword grid-code gathers of a tile into its scratch, returns the sign/scale words
static inline HVX_Vector iq2xxs_gather_issue(const uint8_t * restrict tile) {
    HVX_Vector * restrict v_scr = iq2xxs_tile_scratch(tile);
    const uint8_t *  grid   = iq2xxs_vtcm_lut + HTP_IQ2XXS_GRID_OFF;
    const HVX_Vector v_lane = hvx_vmem(iq2xxs_vtcm_lut + HTP_IQ2XXS_NIBBLE_BYTES);

    // lo: 4 grid indices per row, hi: 4 sign indices + scale per row
    HVX_VectorPair p     = Q6_W_vdeal_VVR(hvx_vmem(tile + VLEN), hvx_vmem(tile), -IQ2XXS_WORD_BYTES);
    HVX_Vector     v_idx = Q6_V_lo_W(p);

    // one halfword gather per 2 groups: lane i gets the codes of groups 2h and 2h+1 in halfwords 0 and 1
    HVX_Vector v_off0 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vasl_VwR(v_idx, IQ2XXS_CODE_SHIFT), Q6_V_vsplat_R(IQ2XXS_IDX_LO_MASK)),
                                    Q6_V_vand_VV(Q6_Vw_vasl_VwR(v_idx, IQ2XXS_CODE_SHIFT + IQ2XXS_IDX_BITS), Q6_V_vsplat_R(IQ2XXS_IDX_HI_MASK)));
    HVX_Vector v_off1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_idx, 2 * IQ2XXS_IDX_BITS - IQ2XXS_CODE_SHIFT), Q6_V_vsplat_R(IQ2XXS_IDX_LO_MASK)),
                                    Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_idx, IQ2XXS_IDX_BITS - IQ2XXS_CODE_SHIFT), Q6_V_vsplat_R(IQ2XXS_IDX_HI_MASK)));
    v_off0 = Q6_Vh_vadd_VhVh(v_off0, v_lane);
    v_off1 = Q6_Vh_vadd_VhVh(v_off1, v_lane);
    Q6_vgather_ARMVh(&v_scr[0], (size_t) grid, HTP_IQ2XXS_GRID_REGION - 1, v_off0);
    Q6_vgather_ARMVh(&v_scr[1], (size_t) grid, HTP_IQ2XXS_GRID_REGION - 1, v_off1);

    return Q6_V_hi_W(p);
}

// IQ2_XXS: wait for the gathers of iq2xxs_gather_issue and read the grid codes
static inline void iq2xxs_gather_wait(const uint8_t * restrict tile, HVX_Vector * restrict v_c) {
    HVX_Vector * restrict v_scr = iq2xxs_tile_scratch(tile);
    hvx_gather_sync(&v_scr[1]);
    v_c[0] = v_scr[0];
    v_c[1] = v_scr[1];
}

// IQ2_XXS: 8 int8 weight words (k = 4g..4g+3 per row lane) and the odd group scale (2 * scale + 1) of a 32x32 tile
static inline void iq2xxs_decode_expand(const HVX_Vector * restrict v_c, HVX_Vector v_sgn, HVX_Vector * restrict v_w, HVX_Vector * restrict v_ls) {
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_one      = Q6_V_vsplat_R(1);
    const HVX_Vector v_sgn_mask = Q6_V_vsplat_R(IQ2XXS_SIGN_MASK);
    const HVX_Vector v_nib_lut  = hvx_vmem(iq2xxs_vtcm_lut);

    #pragma unroll
    for (int l = 0; l < IQ2XXS_GROUPS; l++) {
        // 7 stored sign bits + even-parity bit
        HVX_Vector v_s7 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_sgn, IQ2XXS_SIGN_BITS * l), v_sgn_mask);
        HVX_Vector v_t  = Q6_Vh_vpopcount_Vh(v_s7);
        HVX_Vector v_s   = Q6_V_vor_VV(v_s7, Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_t, v_one), IQ2XXS_PARITY_SHIFT));
        HVX_Vector v_s16 = Q6_V_vor_VV(v_s, Q6_Vw_vasl_VwR(v_s, 8));
        HVX_Vector v_rep = Q6_V_vor_VV(v_s16, Q6_Vw_vasl_VwR(v_s16, 16));
        HVX_VectorPred q_lo = Q6_Q_vand_VR(v_rep, IQ2XXS_SIGN_PRED_LO);
        HVX_VectorPred q_hi = Q6_Q_vand_VR(v_rep, IQ2XXS_SIGN_PRED_HI);

        HVX_Vector v_c2 = v_c[l >> 1];
        // code halfword duplicated in both halves of each lane
        HVX_Vector v_d = (l & 1) ? Q6_Vh_vshuffo_VhVh(v_c2, v_c2) : Q6_Vh_vshuffe_VhVh(v_c2, v_c2);
        // lane bytes: nibbles 0, 2, 1, 3 of the code, so vlut16 returns elements 0..3 / 4..7 as words
        HVX_Vector v_n = Q6_V_vor_VV(Q6_V_vand_VV(v_d, Q6_V_vsplat_R(IQ2XXS_NIB_LO_MASK)),
                                     Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_d, 4), Q6_V_vsplat_R(IQ2XXS_NIB_HI_MASK)));
        HVX_VectorPair p_g  = Q6_Wh_vlut16_VbVhR(v_n, v_nib_lut, 0);
        HVX_Vector     v_g0 = Q6_V_lo_W(p_g);
        HVX_Vector     v_g1 = Q6_V_hi_W(p_g);

        v_w[2 * l + 0] = Q6_V_vmux_QVV(q_lo, Q6_Vb_vsub_VbVb(v_zero, v_g0), v_g0);
        v_w[2 * l + 1] = Q6_V_vmux_QVV(q_hi, Q6_Vb_vsub_VbVb(v_zero, v_g1), v_g1);
    }

    *v_ls = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(v_sgn, IQ2XXS_SCALE_SHIFT), 1), v_one);
}

// IQ2_XXS: fp16 d of the 32 rows of a super-block (8 tiles) in halfword lanes 0..31
static inline HVX_Vector iq2xxs_gather_d(const uint8_t * restrict sb) {
    const uint32_t padded = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);
    HVX_Vector v_dd = Q6_V_vzero();

    #pragma unroll
    for (int j = 0; j < IQ2XXS_TILES_PER_SB; j++) {
        HVX_Vector v = hvx_vmem(sb + j * padded + IQ2XXS_D_SLICE_OFF);
        v_dd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(IQ2XXS_D_SLICE_BYTES * j), v_dd,
                             Q6_V_vror_VR(v, (VLEN - IQ2XXS_D_SLICE_BYTES * j) & (VLEN - 1)));
    }

    return v_dd;
}

#define NVFP4_SCALE_OFF           512         // UE4M3 scales after the 32 rows x 16 B of quants
#define NVFP4_UE4M3_MASK          0x7F        // code bits; 0x7F is the NaN code, decoded as 0
#define NVFP4_UE4M3_MIN_NORMAL    0x08        // exponent field 1
#define NVFP4_UE4M3_MAN_SHIFT     20          // 23 - 3 mantissa bits
#define NVFP4_UE4M3_REBIAS        0x3C000000  // (127 - 7) << 23
#define NVFP4_UE4M3_SUB_SCALE     0x1p-9f     // subnormal: mantissa * 2^-9
#define NVFP4_VECS_PER_GROUP      2           // quant vectors per scale group
#define NVFP4_ACT_PER_GROUP       4           // activation vectors per scale group
#define NVFP4_UE4M3_F16_MAN_SHIFT 7           // 10 - 3 mantissa bits
#define NVFP4_UE4M3_F16_REBIAS    0x2000      // (15 - 7) << 10
#define NVFP4_UE4M3_F16_SUB_SCALE 0x1800      // 2^-9 as fp16 bits

// UE4M3 codes in the low byte of each word -> fp32 (without the 0.5 of kvalues_mxfp4)
static inline HVX_Vector nvfp4_ue4m3_to_f32(HVX_Vector v_code) {
    HVX_Vector v_mask = Q6_V_vsplat_R(NVFP4_UE4M3_MASK);
    HVX_Vector v_x    = Q6_V_vand_VV(v_code, v_mask);

    HVX_Vector v_norm = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_x, NVFP4_UE4M3_MAN_SHIFT), Q6_V_vsplat_R(NVFP4_UE4M3_REBIAS));
    HVX_Vector v_sub  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_x), hvx_vec_splat_f32(NVFP4_UE4M3_SUB_SCALE));

    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(NVFP4_UE4M3_MIN_NORMAL), v_x);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VwVw(v_x, v_mask);

    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vmux_QVV(q_sub, v_sub, v_norm));
}

// UE4M3 codes in the low byte of each halfword -> fp16
static inline HVX_Vector nvfp4_ue4m3_to_f16(HVX_Vector v_code) {
    HVX_Vector v_mask = Q6_Vh_vsplat_R(NVFP4_UE4M3_MASK);
    HVX_Vector v_x    = Q6_V_vand_VV(v_code, v_mask);

    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_x, NVFP4_UE4M3_F16_MAN_SHIFT), Q6_Vh_vsplat_R(NVFP4_UE4M3_F16_REBIAS));
    HVX_Vector v_sub  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_x), Q6_Vh_vsplat_R(NVFP4_UE4M3_F16_SUB_SCALE)));

    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(NVFP4_UE4M3_MIN_NORMAL), v_x);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_x, v_mask);

    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vmux_QVV(q_sub, v_sub, v_norm));
}

#define F8_E4M3_SIGN_MASK     0x80    // sign bit in FP8 E4M3
#define F8_E4M3_F16_MAN_SHIFT 7       // 10 - 3 mantissa bits
#define F8_E4M3_F16_REBIAS    0x2000  // (15 - 7) << 10
#define F8_E4M3_F16_SUB_SCALE 0x1800  // 2^-9 as fp16 bits

// Signed F8_E4M3 codes in the low byte of each halfword -> fp16 (0x7F/0xFF NaN -> 0)
static inline HVX_Vector f8_e4m3_to_f16(HVX_Vector v_code) {
    HVX_Vector v_mask = Q6_Vh_vsplat_R(NVFP4_UE4M3_MASK);
    HVX_Vector v_abs  = Q6_V_vand_VV(v_code, v_mask);
    HVX_Vector v_sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_code, Q6_Vh_vsplat_R(F8_E4M3_SIGN_MASK)), 8);

    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_abs, F8_E4M3_F16_MAN_SHIFT), Q6_Vh_vsplat_R(F8_E4M3_F16_REBIAS));
    HVX_Vector v_sub  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_abs), Q6_Vh_vsplat_R(F8_E4M3_F16_SUB_SCALE)));

    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(NVFP4_UE4M3_MIN_NORMAL), v_abs);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_abs, v_mask);

    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, v_sub, v_norm), v_sign));
}

// --- Shared HMX Bias / Packing Helpers ---

static inline HVX_Vector hmx_load_bias_f32_32_f16(const void * bias_row_base, size_t c) {
    const __fp16 * p = (const __fp16 *) bias_row_base + c;
    return Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(p)));
}

static inline HVX_Vector hmx_load_bias_f32_32_f32(const void * bias_row_base, size_t c) {
    const float * p = (const float *) bias_row_base + c;
    return hvx_vmemu(p);
}

static inline HVX_VectorPair hmx_load_bias_f32_64_f16(const void * bias_row_base, size_t c) {
    const __fp16 * p = (const __fp16 *) bias_row_base + c;
    return hvx_vec_f16_to_f32(hvx_vmemu(p));
}

static inline HVX_VectorPair hmx_load_bias_f32_64_f32(const void * bias_row_base, size_t c) {
    const float * p = (const float *) bias_row_base + c;
    return Q6_W_vcombine_VV(hvx_vmemu(p + 32), hvx_vmemu(p));
}

// --- Shared HMX Scale / Norm / GLU / Batched / MMID Helpers ---

static inline void htp_mm_load_scale(
        dma_queue * dma_q,
        float * vtcm_scale,
        dma_addr_t scale_addr,
        size_t scale_bytes,
        bool splat_scalar) {
    dma_queue_push(dma_q, dma_make_data(vtcm_scale, scale_addr), hex_align_up(scale_bytes, 128), 0, scale_bytes, 1);
    dma_queue_pop(dma_q);
    if (splat_scalar) {
        hvx_vmem(vtcm_scale) = hvx_vec_repl4(hvx_vmem(vtcm_scale));
    }
}

static inline void htp_mm_load_norm(
        dma_queue * dma_q,
        float * vtcm_norm,
        void * vtcm_tmp,
        const struct htp_tensor * norm_w,
        uint32_t k_valid,
        bool deinterleave_f16) {
    if (norm_w->type == HTP_TYPE_F16) {
        const size_t nbytes = (size_t) k_valid * sizeof(__fp16);
        dma_queue_push(dma_q, dma_make_data(vtcm_tmp, norm_w->data), hex_align_up(nbytes, 128), 0, nbytes, 1);
        dma_queue_pop(dma_q);
        hvx_copy_f32_f16_aa((uint8_t *) vtcm_norm, (const uint8_t *) vtcm_tmp, k_valid);
    } else {
        const size_t nbytes = (size_t) k_valid * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(vtcm_norm, norm_w->data), hex_align_up(nbytes, 128), 0, nbytes, 1);
        dma_queue_pop(dma_q);
    }
    if (deinterleave_f16) {
        const uint32_t k_pad = hex_align_up(k_valid, 64u);
        if (k_pad > k_valid) {
            memset(vtcm_norm + k_valid, 0, (size_t) (k_pad - k_valid) * sizeof(float));
        }
        HVX_Vector * vw = (HVX_Vector *) vtcm_norm;
        const uint32_t npairs = k_pad >> 6;
        for (uint32_t i = 0; i < npairs; ++i) {
            HVX_VectorPair wp = Q6_W_vdeal_VVR(vw[2 * i + 1], vw[2 * i], -4);
            vw[2 * i]     = Q6_V_lo_W(wp);
            vw[2 * i + 1] = Q6_V_hi_W(wp);
        }
    }
}

#define HTP_ACT_PIPE_MAX_STREAMS 2u

typedef struct {
    dma_addr_t src_addr;
    size_t     src_row_bytes;
    size_t     vtcm_row_bytes;
    size_t     width_bytes;
} htp_act_stream_t;

typedef void (*htp_act_pre_stage_fn_t)(
        const void * pre_ctx,
        uint8_t *    stream_bufs[],
        const size_t stream_strides[],
        uint32_t     valid_rows,
        uint32_t     k_valid);

typedef void (*htp_act_pack_stage_fn_t)(
        const void * pack_ctx,
        uint8_t *    act_buf,
        size_t       act_row_bytes,
        uint32_t     r,
        uint32_t     valid_rows);

typedef struct {
    htp_act_stream_t        streams[HTP_ACT_PIPE_MAX_STREAMS];
    uint32_t                n_streams;
    uint32_t                n_rows;
    uint32_t                n_rows_padded;
    uint32_t                step_rows;
    uint32_t                k_valid;
    uint32_t                n_tasks;
    uint32_t                rows_per_task;
    uint8_t *               vtcm_scratch;
    size_t                  scratch_per_hvx;
    htp_act_pre_stage_fn_t  pre_fn;
    const void *            pre_ctx;
    htp_act_pack_stage_fn_t pack_fn;
    const void *            pack_ctx;
    uint16_t                trace_evt;
} htp_act_pipe_t;

void htp_act_pipe_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data);

typedef struct {
    dma_addr_t                aux_dma_addr;
    size_t                    aux_row_bytes;
    uint32_t                  aux_elem_size;
    const struct htp_tensor * norm_w;
    const struct htp_tensor * norm_gate;
    float *                   vtcm_norm;
    size_t                    vtcm_norm_bytes;
    uint32_t                  norm_group_size;
    float                     norm_eps;
    uint8_t                   norm_glu_op;
    bool                      deinterleave_norm;
    bool                      aux_is_f16;
    htp_act_pre_stage_fn_t    pre_fn;
} htp_mm_act_preop_t;

void htp_mm_act_preop_init(
        htp_mm_act_preop_t *                pre,
        const struct htp_ops_context *      octx,
        const struct htp_mm_kernel_params * kparams,
        uint32_t                            act_elem_size,
        uint32_t                            k_block,
        uint32_t                            k_valid,
        uint32_t                            m_start);

void htp_mm_act_preop_load(
        htp_mm_act_preop_t * pre,
        dma_queue *          dma_q,
        float *              vtcm_norm,
        void *               vtcm_tmp);

static inline dma_addr_t htp_mm_act_preop_aux_addr(const htp_mm_act_preop_t * pre, size_t m_row) {
    return (pre && pre->aux_dma_addr != 0) ? (pre->aux_dma_addr + m_row * pre->aux_row_bytes) : 0;
}

typedef void (*hmx_glu_store_quad_fn_t)(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_vec,
        const HVX_Vector * restrict u_vec,
        uint32_t valid_rows);

typedef void (*hmx_glu_store_tail_fn_t)(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_vec,
        const HVX_Vector * restrict u_vec,
        uint32_t rows_and_bytes);

typedef void (*hmx_glu_store_strip_fn_t)(
        void * restrict dst_ptr,
        size_t dst_stride,
        const HVX_Vector * restrict g_f16,
        const HVX_Vector * restrict u_f16,
        HVX_Vector * restrict scratch,
        uint32_t n_rows);

typedef void (*hmx_output_glu_col_chunk_fn_t)(
        const void * st_void,
        void * restrict dst_ptr,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t c_first,
        uint32_t c_len_and_dst_cols,
        HVX_Vector * restrict spad);

typedef struct {
    void *                        dst;
    HVX_Vector *                  ddr_spad;
    const uint8_t *               vtcm_gate;
    const uint8_t *               vtcm_up;
    const float *                 vtcm_act_scales;
    const float *                 vtcm_wt_scales_gate;
    const float *                 vtcm_wt_scales_up;
    uint32_t                      w_scale_gate_c_mask;
    uint32_t                      w_scale_up_c_mask;
    uint32_t                      n_rows;
    uint32_t                      mc_pad;
    uint32_t                      n_cols;
    uint32_t                      n_groups;
    uint32_t                      dst_stride;
    uint32_t                      dst_cols;
    size_t                        dst_elem_size;
    uint32_t                      n_tasks;
    uint32_t                      n_chunks_per_task;
    struct fastdiv_values         n_hvx_div;
    hmx_output_glu_col_chunk_fn_t col_chunk_fn;
    hmx_glu_store_quad_fn_t       store_quad_fn;
    hmx_glu_store_tail_fn_t       store_tail_fn;
    hmx_glu_store_strip_fn_t      store_strip_fn;
} hmx_output_glu_state_t;

bool resolve_hmx_glu_store_fns(
        uint8_t glu_op,
        size_t dst_elem_size,
        hmx_glu_store_quad_fn_t * store_quad_fn,
        hmx_glu_store_tail_fn_t * store_tail_fn,
        hmx_glu_store_strip_fn_t * store_strip_fn);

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
        int dst_cols);

typedef struct {
    dma_queue * weight_dma;
    dma_addr_t  dst_dma_addr;
    dma_addr_t  bias_addr;
    size_t      bias_bytes;
    dma_addr_t  scale_addr;
    size_t      scale_bytes;
    bool        scale_per_channel;
    dma_addr_t  act_dma_addr;
    uint32_t    m_start;
    dma_addr_t  weight;
    int         m;
    int         k;
    int         n;
    int         act_stride;
    uint32_t    act_elem_size;   // 4=F32 src1, 2=F16 src1
    int         weight_stride;
    int         weight_type;
    int         k_valid;
    int         weight_k_valid;  // flat weight rows hold only this many valid K (0 or >= k: no zero-padding)
    int         dst_stride;
    uint32_t    bias_stride;
    int         dst_cols;
    uint32_t    dst_elem_size;   // 4=F32 dst, 2=F16 dst
    uint32_t    bias_elem_size;  // 4=F32 bias, 2=F16 bias
} hmx_mm_2d_params_t;

typedef struct {
    dma_queue *                     weight_dma;
    const dma_addr_t *              dsts;
    dma_addr_t                      activation;
    size_t                          act_elem_size;
    size_t                          dst_elem_size;
    const dma_addr_t *              weights;
    uint32_t                        n_weights;
    int                             m;
    int                             k;
    int                             n;
    int                             k_valid;
    int                             ne11;
    size_t                          act_nb1;
    size_t                          act_nb2;
    size_t                          dst_nb1;
    size_t                          dst_nb2;
    int                             weight_stride;
    int                             weight_type;
    const struct mmid_row_mapping * matrix_rows;
    int                             cur_a;
    int                             mapping_stride;
    int                             m_start;
    int                             m_end;
    const dma_addr_t *              scale_addrs;
    const size_t *                  scale_bytes_arr;
    const uint8_t *                 scale_per_ch_arr;
} hmx_mm_id_2d_params_t;

typedef struct {
    dma_addr_t    dst_dma_addr;
    dma_addr_t    bias_addr;
    size_t        bias_bytes;
    dma_addr_t    scale_addr;
    size_t        scale_bytes;
    uint8_t       scale_per_channel;
    dma_addr_t    act_dma_addr;
    dma_addr_t    weight;
    dma_queue *   weight_dma;
    int           m;
    int           k;
    int           n;
    int           act_stride;
    uint32_t      act_elem_size;   // 4=F32 src1, 2=F16 src1
    uint32_t      dst_elem_size;   // 4=F32 dst, 2=F16 dst
    uint32_t      bias_elem_size;  // 4=F32 bias, 2=F16 bias
    int           weight_stride;
    int           weight_type;
    int           dst_stride;
    int           dst_cols;
    uint32_t      bias_stride;
    int           ne02;
    int           ne03;
    int           ne12;
    int           ne13;
    size_t        src0_nb2;
    size_t        src0_nb3;
    size_t        act_nb2;
    size_t        act_nb3;
    size_t        bias_nb2;
    size_t        bias_nb3;
    size_t        dst_nb2;
    size_t        dst_nb3;
    int           r2;
    int           r3;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
} hmx_mm_batched_params_t;

static inline dma_addr_t hmx_mm_weight_batch_data(const hmx_mm_batched_params_t * params, int dst_b2, int dst_b3) {
    const size_t b2_idx = (params->r2 <= 1) ? (size_t) dst_b2 : (size_t) fastdiv((uint32_t) dst_b2, &params->div_r2);
    const size_t b3_idx = (params->r3 <= 1) ? (size_t) dst_b3 : (size_t) fastdiv((uint32_t) dst_b3, &params->div_r3);
    return params->weight + b2_idx * params->src0_nb2 + b3_idx * params->src0_nb3;
}

static inline dma_addr_t hmx_mm_act_batch_addr(const hmx_mm_batched_params_t * params, int dst_b2, int dst_b3) {
    return params->act_dma_addr + dst_b2 * params->act_nb2 + dst_b3 * params->act_nb3;
}

static inline dma_addr_t hmx_mm_dst_batch_addr(const hmx_mm_batched_params_t * params, int dst_b2, int dst_b3) {
    return params->dst_dma_addr + (size_t) dst_b2 * params->dst_nb2 + (size_t) dst_b3 * params->dst_nb3;
}

static inline void push_gathered_act_rows(
        dma_queue * dma_q,
        uint8_t * slot_buf,
        dma_addr_t act_dma_addr,
        uint32_t valid_rows,
        uint32_t start_row,
        uint32_t r,
        size_t row_bytes,
        size_t valid_bytes,
        const struct mmid_row_mapping * matrix_rows,
        uint32_t cur_a,
        uint32_t mapping_stride,
        uint32_t ne11,
        const struct fastdiv_values * ne11_div,
        size_t nb11,
        size_t nb12) {
    const size_t base_idx = (size_t) cur_a * mapping_stride + start_row + r;
    if (ne11 == 1) {
        for (uint32_t s = 0; s < valid_rows; ++s) {
            const struct mmid_row_mapping mapping = matrix_rows[base_idx + s];
            const dma_addr_t src_row = act_dma_addr + (size_t) mapping.i2 * nb12;
            dma_queue_push(dma_q, dma_make_data(slot_buf + (size_t) s * row_bytes, src_row),
                           valid_bytes, valid_bytes, valid_bytes, 1);
        }
    } else {
        for (uint32_t s = 0; s < valid_rows; ++s) {
            const struct mmid_row_mapping mapping = matrix_rows[base_idx + s];
            const uint32_t i11 = fastmodulo(mapping.i1, ne11, ne11_div);
            const dma_addr_t src_row = act_dma_addr + (size_t) i11 * nb11 + (size_t) mapping.i2 * nb12;
            dma_queue_push(dma_q, dma_make_data(slot_buf + (size_t) s * row_bytes, src_row),
                           valid_bytes, valid_bytes, valid_bytes, 1);
        }
    }
}

static inline void push_scattered_dst_rows(
        dma_queue * dma_q,
        dma_addr_t dst_dma_addr,
        const uint8_t * vtcm_src,
        uint32_t start_row,
        uint32_t n_rows,
        size_t vtcm_row_bytes,
        size_t copy_bytes,
        const struct mmid_row_mapping * matrix_rows,
        uint32_t cur_a,
        uint32_t mapping_stride,
        size_t dst_nb1,
        size_t dst_nb2) {
    const size_t base_idx = (size_t) cur_a * mapping_stride + start_row;
    for (uint32_t r = 0; r < n_rows; ++r) {
        const struct mmid_row_mapping mapping = matrix_rows[base_idx + r];
        const dma_addr_t dst_row = dst_dma_addr + (size_t) mapping.i1 * dst_nb1 + (size_t) mapping.i2 * dst_nb2;
        dma_queue_push(dma_q, dma_make_data(dst_row, vtcm_src + (size_t) r * vtcm_row_bytes),
                       copy_bytes, copy_bytes, copy_bytes, 1);
    }
}

static inline void sync_scattered_dst_rows(
        dma_queue * dma_q,
        dma_addr_t dst_dma_addr,
        const uint8_t * vtcm_src,
        uint32_t start_row,
        uint32_t n_rows,
        size_t vtcm_row_bytes,
        size_t copy_bytes,
        const struct mmid_row_mapping * matrix_rows,
        uint32_t cur_a,
        uint32_t mapping_stride,
        size_t dst_nb1,
        size_t dst_nb2) {
    for (uint32_t r = 0; r < n_rows; r += 128u) {
        const uint32_t batch = hex_smin(n_rows - r, 128u);
        push_scattered_dst_rows(dma_q, dst_dma_addr, vtcm_src + (size_t) r * vtcm_row_bytes,
                                start_row + r, batch, vtcm_row_bytes, copy_bytes,
                                matrix_rows, cur_a, mapping_stride, dst_nb1, dst_nb2);
        for (uint32_t s = 0; s < batch; ++s) {
            dma_queue_pop(dma_q);
        }
    }
}

struct htp_mmid_mapping {
    const int32_t *           ids_data;
    uint32_t *                matrix_row_counts;
    struct mmid_row_mapping * matrix_rows;
    uint32_t                  mapping_stride;
    uint32_t                  n_skipped;
};

#endif // HTP_MATMUL_INTERNAL_H

#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen35-npu.h"
#include "qwen35-prefill-common.h"

#include <HAP_farf.h>
#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef q35_w8a8_wt_plan_t            q35_attn_w8a8_wt_plan_t;
typedef q35_w8a8_norm_pack_state_t    q35_attn_w8a8_norm_state_t;
typedef q35_w8a8_handoff_norm_state_t q35_attn_w8a8_handoff_norm_state_t;
typedef q35_fp16_wt_plan_t            q35_attn_fp16_wt_plan_t;
typedef q35_fp16_epilogue_state_t     q35_attn_fp16_out_epilogue_state_t;
#define q35_attn_w8a8_init_wt_plan          q35_w8a8_init_wt_plan
#define q35_attn_pack_qf32_to_f16_clamped   q35_pack_qf32_to_f16_clamped
#define q35_attn_stage_act_scales_to_l1d    q35_stage_act_scales_to_l1d
#define q35_attn_w8a8_quant_quad_f16_sb_vmax q35_w8a8_quant_quad_f16_sb_vmax
#define q35_attn_w8a8_zero_quad_tiles       q35_w8a8_zero_quad_tiles
#define q35_attn_w8a8_norm_pack_worker      q35_w8a8_norm_pack_worker
#define q35_attn_w8a8_handoff_norm_worker   q35_w8a8_handoff_norm_worker
#define q35_attn_fp16_init_wt_plan          q35_fp16_init_wt_plan
#define q35_attn_fp16_out_epilogue_worker   q35_fp16_epilogue_worker

#define Q35_ATTN_K_EMBD             2560u
#define Q35_ATTN_K_QDIM             4096u
#define Q35_ATTN_K_TILES_EMBD       80u
#define Q35_ATTN_K_TILES_QDIM       128u
#define Q35_ATTN_PROJ_STEP_COLS     256u
#define Q35_ATTN_PROJ_STEP_CT       8u
#define Q35_ATTN_KV_STEPS           4u
#define Q35_ATTN_QG_STEPS           16u
#define Q35_ATTN_OUT_STEPS          20u
#define Q35_ATTN_OUT_COLS           128u
#define Q35_ATTN_OUT_CT             4u
#define Q35_ATTN_FP16_OUT_STEPS     40u
#define Q35_ATTN_FP16_OUT_COLS      64u
#define Q35_ATTN_FP16_OUT_CT        2u
#define Q35_ATTN_EMBD_ROW_BYTES     (Q35_ATTN_K_EMBD * sizeof(__fp16))
#define Q35_ATTN_EMBD_PAIR_BYTES    (2u * Q35_ATTN_EMBD_ROW_BYTES)
#define Q35_ATTN_EMBD_QUAD_BYTES    (4u * Q35_ATTN_EMBD_ROW_BYTES)
#define Q35_ATTN_QDIM_ROW_BYTES     (Q35_ATTN_K_QDIM * sizeof(__fp16))
#define Q35_ATTN_QDIM_PAIR_BYTES    (2u * Q35_ATTN_QDIM_ROW_BYTES)
#define Q35_ATTN_QDIM_QUAD_BYTES    (4u * Q35_ATTN_QDIM_ROW_BYTES)
#define Q35_ATTN_HEAD_BYTES         (Q35_ATTN_D_HEAD * sizeof(__fp16))
#define Q35_ATTN_ANORM_BYTES        (Q35_ATTN_K_EMBD * sizeof(float))
#define Q35_ATTN_QKNORM_BYTES       (Q35_ATTN_D_HEAD * sizeof(float))
#define Q35_ATTN_SB_COLS            HTP_MM_HMX_W8A8_KGROUP
#define Q35_ATTN_NGROUPS            2u

static inline uint32_t * q35_attn_stage_pos_f32_to_l1d(
        uint32_t * restrict      dst_bits,
        const int32_t * restrict vtcm_pos) {
    asm("" : "+r"(dst_bits));
    *(HVX_Vector *) dst_bits = Q6_Vsf_equals_Vw(hvx_vmem(vtcm_pos));
    return dst_bits;
}

static __attribute__((noinline)) void q35_attn_w8a8_eval_2g_tile_qf32(
        const uint8_t * restrict  p0,
        const uint8_t * restrict  p1,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     out_qf,
        uint32_t                  n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        out_qf[0] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        out_qf[1] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        out_qf[2] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        out_qf[3] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        p0     += 128u;
        p1     += 128u;
        da0    += 4u;
        da1    += 4u;
        out_qf += 4u;
    }
}

static __attribute__((noinline)) void q35_attn_w8a8_eval_2g_tile_pack_f16(
        const uint8_t * restrict    p0,
        const uint8_t * restrict    p1,
        const float * restrict      dwp,
        const uint32_t * restrict   da0,
        const uint32_t * restrict   da1,
        const HVX_Vector * restrict lo_qf,
        HVX_Vector * restrict       dst_f16,
        uint32_t                    dst_vec_stride,
        uint32_t                    n_rows_blk) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));
    const uint32_t   n_full  = n_rows_blk >> 2;
    const uint32_t   tail    = n_rows_blk & 3u;

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_full; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        dst_f16[0u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[0], hi0);
        dst_f16[1u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[1], hi1);
        dst_f16[2u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[2], hi2);
        dst_f16[3u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[3], hi3);

        p0      += 128u;
        p1      += 128u;
        da0     += 4u;
        da1     += 4u;
        lo_qf   += 4u;
        dst_f16 += 4u * dst_vec_stride;
    }

    if (tail > 0u) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        dst_f16[0u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[0], hi0);
        if (tail > 1u) {
            const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
            dst_f16[1u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[1], hi1);
        }
        if (tail > 2u) {
            const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
            dst_f16[2u * dst_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(lo_qf[2], hi2);
        }
    }
}

static __attribute__((noinline)) void q35_attn_w8a8_eval_2g_tile_add_pack_f16(
        const uint8_t * restrict    p0,
        const uint8_t * restrict    p1,
        const float * restrict      dwp,
        const uint32_t * restrict   da0,
        const uint32_t * restrict   da1,
        const HVX_Vector * restrict lo_qf,
        const HVX_Vector * restrict res_in,
        HVX_Vector * restrict       res_out,
        uint32_t                    in_vec_stride,
        uint32_t                    out_vec_stride,
        uint32_t                    n_rows_blk) {
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_dw0     = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1     = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));
    const uint32_t   n_full    = n_rows_blk >> 2;
    const uint32_t   tail      = n_rows_blk & 3u;

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_full; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_VectorPair r0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[0u * in_vec_stride]), v_one_f16);
        res_out[0u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[0], Q6_V_lo_W(r0)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi0,      Q6_V_hi_W(r0)));

        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        const HVX_VectorPair r1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[1u * in_vec_stride]), v_one_f16);
        res_out[1u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[1], Q6_V_lo_W(r1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi1,      Q6_V_hi_W(r1)));

        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        const HVX_VectorPair r2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[2u * in_vec_stride]), v_one_f16);
        res_out[2u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[2], Q6_V_lo_W(r2)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi2,      Q6_V_hi_W(r2)));

        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));
        const HVX_VectorPair r3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[3u * in_vec_stride]), v_one_f16);
        res_out[3u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[3], Q6_V_lo_W(r3)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi3,      Q6_V_hi_W(r3)));

        p0      += 128u;
        p1      += 128u;
        da0     += 4u;
        da1     += 4u;
        lo_qf   += 4u;
        res_in  += 4u * in_vec_stride;
        res_out += 4u * out_vec_stride;
    }

    if (tail > 0u) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_VectorPair r0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[0u * in_vec_stride]), v_one_f16);
        res_out[0u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[0], Q6_V_lo_W(r0)),
            Q6_Vqf32_vadd_Vqf32Vqf32(hi0,      Q6_V_hi_W(r0)));

        if (tail > 1u) {
            const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
            const HVX_VectorPair r1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[1u * in_vec_stride]), v_one_f16);
            res_out[1u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
                Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[1], Q6_V_lo_W(r1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(hi1,      Q6_V_hi_W(r1)));
        }
        if (tail > 2u) {
            const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
            const HVX_VectorPair r2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(res_in[2u * in_vec_stride]), v_one_f16);
            res_out[2u * out_vec_stride] = q35_attn_pack_qf32_to_f16_clamped(
                Q6_Vqf32_vadd_Vqf32Vqf32(lo_qf[2], Q6_V_lo_W(r2)),
                Q6_Vqf32_vadd_Vqf32Vqf32(hi2,      Q6_V_hi_W(r2)));
        }
    }
}

static inline void q35_attn_w8a8_eval_pack_blk_2g(
        const uint8_t * restrict  base_tp0,
        size_t                    group_stride,
        size_t                    row_tile_stride,
        const float * restrict    dw0,
        const float * restrict    dw1,
        const uint32_t * restrict da0_blk,
        const uint32_t * restrict da1_blk,
        HVX_Vector * restrict     lo_qf_buf,
        HVX_Vector * restrict     dst_f16,
        uint32_t                  dst_vec_stride,
        uint32_t                  r_base,
        uint32_t                  r_end) {
    const uint32_t  n_rows_blk = r_end - r_base;
    const uint32_t  n_quads    = (n_rows_blk + 3u) >> 2;
    const size_t    r0         = r_base >> 6;
    const size_t    rg0        = (r_base & 63u) >> 2;
    const size_t    lane0      = r_base & 31u;
    const uint8_t * p0_lo      = base_tp0 + r0 * row_tile_stride + rg0 * 128u;
    const uint8_t * p1_lo      = p0_lo + group_stride;

    q35_attn_w8a8_eval_2g_tile_qf32(
        p0_lo, p1_lo, dw0, &da0_blk[lane0], &da1_blk[lane0], lo_qf_buf, n_quads);
    q35_attn_w8a8_eval_2g_tile_pack_f16(
        p0_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        p1_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        dw1, &da0_blk[lane0], &da1_blk[lane0], lo_qf_buf, dst_f16, dst_vec_stride, n_rows_blk);
}

static inline void q35_attn_w8a8_eval_add_pack_blk_2g(
        const uint8_t * restrict    base_tp0,
        size_t                      group_stride,
        size_t                      row_tile_stride,
        const float * restrict      dw0,
        const float * restrict      dw1,
        const uint32_t * restrict   da0_blk,
        const uint32_t * restrict   da1_blk,
        HVX_Vector * restrict       lo_qf_buf,
        const HVX_Vector * restrict res_in,
        HVX_Vector * restrict       res_out,
        uint32_t                    in_vec_stride,
        uint32_t                    out_vec_stride,
        uint32_t                    r_base,
        uint32_t                    r_end) {
    const uint32_t  n_rows_blk = r_end - r_base;
    const uint32_t  n_quads    = (n_rows_blk + 3u) >> 2;
    const size_t    r0         = r_base >> 6;
    const size_t    rg0        = (r_base & 63u) >> 2;
    const size_t    lane0      = r_base & 31u;
    const uint8_t * p0_lo      = base_tp0 + r0 * row_tile_stride + rg0 * 128u;
    const uint8_t * p1_lo      = p0_lo + group_stride;

    q35_attn_w8a8_eval_2g_tile_qf32(
        p0_lo, p1_lo, dw0, &da0_blk[lane0], &da1_blk[lane0], lo_qf_buf, n_quads);
    q35_attn_w8a8_eval_2g_tile_add_pack_f16(
        p0_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        p1_lo + 2u * HTP_MM_HMX_TILE_SIZE,
        dw1, &da0_blk[lane0], &da1_blk[lane0], lo_qf_buf,
        res_in, res_out, in_vec_stride, out_vec_stride, n_rows_blk);
}

typedef struct {
    const int32_t * vtcm_pos;
    float *         vtcm_rope_cs;
    float           theta_powers[32] __attribute__((aligned(128)));
    uint32_t        n_rows;
} q35_attn_w8a8_rope_cs_state_t;

static __attribute__((noinline)) void q35_attn_rope_sincos_row(
        HVX_Vector * restrict cs_dst,
        uint32_t              pos_f32_bits,
        HVX_Vector            v_theta_powers) {
    const HVX_Vector v_pos   = Q6_V_vsplat_R((int32_t) pos_f32_bits);
    const HVX_Vector v_theta = hvx_vec_mul_f32_f32(v_pos, v_theta_powers);
    HVX_Vector       vcos;
    HVX_Vector       vsin;
    hvx_vec_sincos_f32(v_theta, &vcos, &vsin);
    cs_dst[0] = vcos;
    cs_dst[1] = vsin;
}

static void q35_attn_w8a8_rope_cs_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_attn_w8a8_rope_cs_state_t * st = (const q35_attn_w8a8_rope_cs_state_t *) data;
    struct htp_thread_trace *             tr = th->trace;

    const uint32_t   n_rows         = st->n_rows;
    const uint32_t   n_rblk         = (n_rows + 31u) >> 5;
    const HVX_Vector v_theta_powers = hvx_vmemu(st->theta_powers);

    uint32_t pos_bits[32] __attribute__((aligned(128)));

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, ith);

    for (uint32_t r_blk = ith; r_blk < n_rblk; r_blk += Q35_N_HVX) {
        const uint32_t r_base = r_blk << 5;
        const uint32_t r_end  = (r_base + 32u < n_rows) ? (r_base + 32u) : n_rows;
        uint32_t *     p_ptr  = q35_attn_stage_pos_f32_to_l1d(pos_bits, st->vtcm_pos + r_base);

        #pragma clang loop unroll(disable) pipeline(disable)
        for (uint32_t r = r_base; r < r_end; ++r) {
            HVX_Vector * cs_dst = (HVX_Vector *) (st->vtcm_rope_cs + (size_t) r * 64u);
            q35_attn_rope_sincos_row(cs_dst, p_ptr[r - r_base], v_theta_powers);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, ith);
}

static inline HVX_Vector q35_attn_head256_sumsq_f32(const HVX_Vector * restrict hp) {
    const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(hp[0], hp[0]);
    const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(hp[1], hp[1]);
    const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(hp[2], hp[2]);
    const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(hp[3], hp[3]);
    const HVX_Vector     s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));
    const HVX_Vector     s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1));
    const HVX_Vector     s2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2));
    const HVX_Vector     s3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_V_hi_W(p3));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1), Q6_Vqf32_vadd_Vqf32Vqf32(s2, s3)));
}

static __attribute__((noinline)) void q35_attn_norm256_rope64_row_inplace(
        HVX_Vector * restrict       row_f16,
        const HVX_Vector * restrict vw,
        const HVX_Vector * restrict v_cs) {
    const HVX_Vector v0 = row_f16[0];
    const HVX_Vector v1 = row_f16[1];
    const HVX_Vector v2 = row_f16[2];
    const HVX_Vector v3 = row_f16[3];

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p = Q6_Wsf_vmpy_VhfVhf(v0, v0);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v1, v1);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v2, v2);
    sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v3, v3);
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum_qf    = Q6_V_vzero();
    for (uint32_t i = 0u; i < 4u; ++i) {
        const HVX_VectorPair p  = Q6_Wsf_vmpy_VhfVhf(row_f16[i], v_one_f16);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif

    const HVX_Vector mean_v  = Q6_Vqf32_vmpy_VsfVsf(sum_v, hvx_vec_splat_f32(1.0f / (float) Q35_ATTN_D_HEAD));
    const HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS))));

    // Elements 0..63: RMSNorm + NeoX RoPE (n_rot = 64)
    {
        const HVX_VectorPair p0    = hvx_vec_f16_to_f32(v0);
        const HVX_Vector     n0    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), scale_v), hvx_vec_f32_to_qf32(vw[0])));
        const HVX_Vector     n1    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), scale_v), hvx_vec_f32_to_qf32(vw[1])));
        const HVX_Vector     vcos  = v_cs[0];
        const HVX_Vector     vsin  = v_cs[1];
        const HVX_Vector     o0_qf = Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(n0, vcos), Q6_Vqf32_vmpy_VsfVsf(n1, vsin));
        const HVX_Vector     o1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(n0, vsin), Q6_Vqf32_vmpy_VsfVsf(n1, vcos));
        row_f16[0]                 = q35_attn_pack_qf32_to_f16_clamped(o0_qf, o1_qf);
    }

    // Elements 64..255: RMSNorm only
    {
        const HVX_VectorPair p1 = hvx_vec_f16_to_f32(v1);
        const HVX_Vector     n2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), scale_v), hvx_vec_f32_to_qf32(vw[2]));
        const HVX_Vector     n3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), scale_v), hvx_vec_f32_to_qf32(vw[3]));
        row_f16[1]              = q35_attn_pack_qf32_to_f16_clamped(n2, n3);
    }
    {
        const HVX_VectorPair p2 = hvx_vec_f16_to_f32(v2);
        const HVX_Vector     n4 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), scale_v), hvx_vec_f32_to_qf32(vw[4]));
        const HVX_Vector     n5 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), scale_v), hvx_vec_f32_to_qf32(vw[5]));
        row_f16[2]              = q35_attn_pack_qf32_to_f16_clamped(n4, n5);
    }
    {
        const HVX_VectorPair p3 = hvx_vec_f16_to_f32(v3);
        const HVX_Vector     n6 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), scale_v), hvx_vec_f32_to_qf32(vw[6]));
        const HVX_Vector     n7 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), scale_v), hvx_vec_f32_to_qf32(vw[7]));
        row_f16[3]              = q35_attn_pack_qf32_to_f16_clamped(n6, n7);
    }
}

#if __HVX_ARCH__ >= 81
static __attribute__((noinline)) void q35_attn_norm256_pass1_scales(
        const HVX_Vector * restrict chunk_f16,
        HVX_Vector * restrict       sh_buf,
        uint32_t                    n_quads) {
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_Vector * hp = chunk_f16 + (size_t) q * 16u;

        HVX_Vector_x4 sums = {
            .v = {
                q35_attn_head256_sumsq_f32(hp + 0u),
                q35_attn_head256_sumsq_f32(hp + 4u),
                q35_attn_head256_sumsq_f32(hp + 8u),
                q35_attn_head256_sumsq_f32(hp + 12u),
            }
        };
        const HVX_Vector sum4   = hvx_vec_reduce_sum_f32x4(sums);
        const HVX_Vector mean4  = Q6_Vqf32_vmpy_VsfVsf(sum4, hvx_vec_splat_f32(1.0f / (float) Q35_ATTN_D_HEAD));
        const HVX_Vector scale4 = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(mean4, hvx_vec_splat_f32(Q35_RMS_EPS))));

        const HVX_Vector     scale_h = hvx_vec_f32_to_f16(scale4, scale4);
        const HVX_Vector     v02     = Q6_Vh_vshuffe_VhVh(scale_h, scale_h);
        const HVX_Vector     v13     = Q6_Vh_vshuffo_VhVh(scale_h, scale_h);
        const HVX_VectorPair p02     = Q6_W_vdeal_VVR(v02, v02, -4);
        const HVX_VectorPair p13     = Q6_W_vdeal_VVR(v13, v13, -4);

        sh_buf[4u * q + 0u] = Q6_V_lo_W(p02);
        sh_buf[4u * q + 1u] = Q6_V_lo_W(p13);
        sh_buf[4u * q + 2u] = Q6_V_hi_W(p02);
        sh_buf[4u * q + 3u] = Q6_V_hi_W(p13);
    }
}

static __attribute__((noinline)) void q35_attn_norm256_rope64_pass2(
        HVX_Vector * restrict       chunk_f16,
        const HVX_Vector * restrict vw,
        const HVX_Vector * restrict cs_base,
        const HVX_Vector * restrict sh_buf,
        uint32_t                    chunk) {
    const HVX_Vector wh0_shuff = hvx_vec_f32_to_f16_shuff(vw[0], vw[1]);
    const HVX_Vector wh1       = hvx_vec_f32_to_f16(vw[2], vw[3]);
    const HVX_Vector wh2       = hvx_vec_f32_to_f16(vw[4], vw[5]);
    const HVX_Vector wh3       = hvx_vec_f32_to_f16(vw[6], vw[7]);
    const HVX_Vector v_max_f16 = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector v_min_f16 = Q6_Vh_vsplat_R(0xfbff);

    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < chunk; ++k) {
        HVX_Vector *       rp    = chunk_f16 + (size_t) k * 4u;
        const HVX_Vector * cs    = cs_base + (size_t) k * 2u;
        const HVX_Vector   shk   = sh_buf[k];

        const HVX_Vector     x0_n  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rp[0], shk));
        const HVX_VectorPair np    = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(x0_n), wh0_shuff);
        const HVX_Vector     n0    = Q6_V_lo_W(np);
        const HVX_Vector     n1    = Q6_V_hi_W(np);
        const HVX_Vector     vcos  = cs[0];
        const HVX_Vector     vsin  = cs[1];
        const HVX_Vector     o0_qf = Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(n0, vcos), Q6_Vqf32_vmpy_VsfVsf(n1, vsin));
        const HVX_Vector     o1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(n0, vsin), Q6_Vqf32_vmpy_VsfVsf(n1, vcos));
        rp[0] = q35_attn_pack_qf32_to_f16_clamped(o0_qf, o1_qf);

        rp[1] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(rp[1], shk), wh1)), v_max_f16), v_min_f16);
        rp[2] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(rp[2], shk), wh2)), v_max_f16), v_min_f16);
        rp[3] = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(rp[3], shk), wh3)), v_max_f16), v_min_f16);
    }
}
#endif

static __attribute__((noinline)) void q35_attn_norm256_rope64_blk_inplace(
        HVX_Vector * restrict       rows_f16,
        const HVX_Vector * restrict vw,
        const HVX_Vector * restrict v_cs,
        HVX_Vector * restrict       sh_buf,
        uint32_t                    n_rows) {
#if __HVX_ARCH__ >= 81
    uint32_t r_done = 0u;
    while (r_done + 4u <= n_rows) {
        const uint32_t rem       = n_rows - r_done;
        const uint32_t chunk     = (rem < 32u) ? (rem & ~3u) : 32u;
        const uint32_t n_quads   = chunk >> 2;
        HVX_Vector *   chunk_f16 = rows_f16 + (size_t) r_done * 4u;

        q35_attn_norm256_pass1_scales(chunk_f16, sh_buf, n_quads);
        q35_attn_norm256_rope64_pass2(chunk_f16, vw, v_cs + (size_t) r_done * 2u, sh_buf, chunk);

        r_done += chunk;
    }

    for (uint32_t r = r_done; r < n_rows; ++r) {
        q35_attn_norm256_rope64_row_inplace(rows_f16 + (size_t) r * 4u, vw, v_cs + (size_t) r * 2u);
    }
#else
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < n_rows; ++r) {
        q35_attn_norm256_rope64_row_inplace(rows_f16 + (size_t) r * 4u, vw, v_cs + (size_t) r * 2u);
    }
#endif
}

__attribute__((noinline)) void q35_quant_f16_to_planar_q8_256(
        const HVX_Vector * restrict src_f16,
        HVX_Vector * restrict       dst_qs,
        __fp16 * restrict           dst_d) {
    const HVX_Vector     inv127_hf = Q6_Vh_vsplat_R(0x2008);
    const HVX_VectorPred q2        = Q6_Q_vsetq_R(2);
    const HVX_VectorPred q4        = Q6_Q_vsetq_R(4);
    const HVX_VectorPred q8        = Q6_Q_vsetq_R(8);

    HVX_Vector s03, s47;
    {
        const HVX_Vector vx01      = src_f16[0];
        const HVX_Vector vx23      = src_f16[1];
        const HVX_Vector vmax01    = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx01));
        const HVX_Vector vmax23    = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx23));
        const HVX_Vector vd01      = hvx_vec_mul_f16_f16(vmax01, inv127_hf);
        const HVX_Vector vd23      = hvx_vec_mul_f16_f16(vmax23, inv127_hf);
        const HVX_Vector q01_i16   = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, hvx_vec_inverse_f16(vd01)));
        const HVX_Vector q23_i16   = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, hvx_vec_inverse_f16(vd23)));
        dst_qs[0]                  = Q6_Vb_vpack_VhVh_sat(q23_i16, q01_i16);
        const HVX_Vector s01       = Q6_V_vmux_QVV(q2, vd01, Q6_V_vror_VR(vd01, 62));
        const HVX_Vector s23       = Q6_V_vmux_QVV(q2, vd23, Q6_V_vror_VR(vd23, 62));
        s03                        = Q6_V_vmux_QVV(q4, s01, Q6_V_vror_VR(s23, 124));
    }
    {
        const HVX_Vector vx45      = src_f16[2];
        const HVX_Vector vx67      = src_f16[3];
        const HVX_Vector vmax45    = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx45));
        const HVX_Vector vmax67    = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx67));
        const HVX_Vector vd45      = hvx_vec_mul_f16_f16(vmax45, inv127_hf);
        const HVX_Vector vd67      = hvx_vec_mul_f16_f16(vmax67, inv127_hf);
        const HVX_Vector q45_i16   = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx45, hvx_vec_inverse_f16(vd45)));
        const HVX_Vector q67_i16   = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx67, hvx_vec_inverse_f16(vd67)));
        dst_qs[1]                  = Q6_Vb_vpack_VhVh_sat(q67_i16, q45_i16);
        const HVX_Vector s45       = Q6_V_vmux_QVV(q2, vd45, Q6_V_vror_VR(vd45, 62));
        const HVX_Vector s67       = Q6_V_vmux_QVV(q2, vd67, Q6_V_vror_VR(vd67, 62));
        s47                        = Q6_V_vmux_QVV(q4, s45, Q6_V_vror_VR(s67, 124));
    }
    const HVX_Vector s07 = Q6_V_vmux_QVV(q8, s03, Q6_V_vror_VR(s47, 120));
    hvx_vec_store_u(dst_d, 16u, s07);
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    const float *   vtcm_head_norm;
    const float *   vtcm_rope_cs;
    __fp16 *        vtcm_flat_out;
    uint8_t *       vtcm_q8_qs_out;
    __fp16 *        vtcm_q8_d_out;
    HVX_Vector *    ddr_spad;
    uint32_t        n_rows;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
} q35_attn_w8a8_proj256_ep_state_t;

static inline __attribute__((always_inline)) void q35_attn_w8a8_proj256_epilogue_worker_impl(
        const htp_thread_t * th,
        unsigned int         nth,
        unsigned int         ith,
        void *               data,
        const bool           write_q8,
        const bool           do_norm) {
    (void) nth;
    const q35_attn_w8a8_proj256_ep_state_t * st = (const q35_attn_w8a8_proj256_ep_state_t *) data;
    struct htp_thread_trace *                tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = (n_rows + 3u) >> 2;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const size_t row_tile_stride = (size_t) Q35_ATTN_PROJ_STEP_CT * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t group_stride    = (size_t) st->n_rt64 * row_tile_stride;

    const HVX_Vector * vw_norm  = (const HVX_Vector *) st->vtcm_head_norm;
    __fp16 * const     q8_tmp   = write_q8 ? (st->vtcm_flat_out + (size_t) ith * 4u * Q35_ATTN_PROJ_STEP_COLS) : NULL;

    uint32_t     da_buf[2][32] __attribute__((aligned(128)));
    HVX_Vector * lo_qf_buf = st->ddr_spad + (size_t) ith * 32u;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);

    const uint32_t r_start_all = q_start << 2;
    const uint32_t r_end_all   = ((q_end << 2) < n_rows) ? (q_end << 2) : n_rows;

    if (!write_q8) {
        for (uint32_t r_base = r_start_all; r_base < r_end_all; ) {
            const uint32_t r_blk_base = r_base & ~31u;
            const uint32_t next_blk   = r_blk_base + 32u;
            const uint32_t r_end      = (next_blk < r_end_all) ? next_blk : r_end_all;

            uint32_t (*da_ptr)[32] = q35_attn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + r_blk_base, st->mc_pad, 2u);
            HVX_Vector * dst_blk   = (HVX_Vector *) (st->vtcm_flat_out + (size_t) r_base * Q35_ATTN_PROJ_STEP_COLS);

            #pragma clang loop unroll(disable)
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                const uint32_t ct0 = cp << 1;
                const float *  dw0 = st->vtcm_wt_scales + (size_t) ct0 * 64u;
                const float *  dw1 = dw0 + 64u;
                const size_t   off = (size_t) ct0 * 2u * HTP_MM_HMX_TILE_SIZE;

                q35_attn_w8a8_eval_pack_blk_2g(
                    st->vtcm_hmx_out + off, group_stride, row_tile_stride,
                    dw0, dw1, da_ptr[0], da_ptr[1], lo_qf_buf,
                    dst_blk + cp, 4u, r_base, r_end);
            }

            if (do_norm) {
                const HVX_Vector * v_cs = (const HVX_Vector *) (st->vtcm_rope_cs + (size_t) r_base * 64u);
                q35_attn_norm256_rope64_blk_inplace(dst_blk, vw_norm, v_cs, lo_qf_buf, r_end - r_base);
            }

            r_base = r_end;
        }
    } else {
        uint32_t (*da_ptr)[32] = da_buf;
        uint32_t   cur_rblk    = 0xffffffffu;

        for (uint32_t q = q_start; q < q_end; ++q) {
            const uint32_t r     = q << 2;
            const uint32_t r_blk = r >> 5;
            if (r_blk != cur_rblk) {
                da_ptr   = q35_attn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, 2u);
                cur_rblk = r_blk;
            }

            const uint32_t valid_rows = (r + 4u <= n_rows) ? 4u : (n_rows - r);
            HVX_Vector *   dst_quad   = (HVX_Vector *) q8_tmp;

            #pragma clang loop unroll(disable)
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                const uint32_t ct0 = cp << 1;
                const float *  dw0 = st->vtcm_wt_scales + (size_t) ct0 * 64u;
                const float *  dw1 = dw0 + 64u;
                const size_t   off = (size_t) ct0 * 2u * HTP_MM_HMX_TILE_SIZE;

                q35_attn_w8a8_eval_pack_blk_2g(
                    st->vtcm_hmx_out + off, group_stride, row_tile_stride,
                    dw0, dw1, da_ptr[0], da_ptr[1], lo_qf_buf,
                    dst_quad + cp, 4u, r, r + valid_rows);
            }

            if (do_norm) {
                const HVX_Vector * v_cs = (const HVX_Vector *) (st->vtcm_rope_cs + (size_t) r * 64u);
                q35_attn_norm256_rope64_blk_inplace(dst_quad, vw_norm, v_cs, lo_qf_buf, valid_rows);
            }

            #pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < valid_rows; ++k) {
                const HVX_Vector * row_f16 = (const HVX_Vector *) (q8_tmp + (size_t) k * Q35_ATTN_PROJ_STEP_COLS);
                HVX_Vector *       dst_qs  = (HVX_Vector *) (st->vtcm_q8_qs_out + (size_t) (r + k) * 256u);
                __fp16 *           dst_d   = st->vtcm_q8_d_out + (size_t) (r + k) * 8u;
                q35_quant_f16_to_planar_q8_256(row_f16, dst_qs, dst_d);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);
}

static void q35_attn_w8a8_proj256_ep_f16_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_attn_w8a8_proj256_epilogue_worker_impl(th, nth, ith, data, false, true);
}

static void q35_attn_w8a8_proj256_ep_f16_raw_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_attn_w8a8_proj256_epilogue_worker_impl(th, nth, ith, data, false, false);
}

static void q35_attn_w8a8_proj256_ep_q8_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_attn_w8a8_proj256_epilogue_worker_impl(th, nth, ith, data, true, true);
}

static void q35_attn_w8a8_proj256_ep_q8_raw_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    q35_attn_w8a8_proj256_epilogue_worker_impl(th, nth, ith, data, true, false);
}

static const q35_attn_ops k_q35_attn_ops_q8 = {
    .proj_epi_f16_norm = q35_attn_w8a8_proj256_ep_f16_norm_worker,
    .proj_epi_f16_raw  = q35_attn_w8a8_proj256_ep_f16_raw_worker,
    .proj_epi_k        = q35_attn_w8a8_proj256_ep_q8_norm_worker,
    .proj_epi_v        = q35_attn_w8a8_proj256_ep_q8_raw_worker,
    .kv_is_q8          = true,
};

static const q35_attn_ops k_q35_attn_ops_f16 = {
    .proj_epi_f16_norm = q35_attn_w8a8_proj256_ep_f16_norm_worker,
    .proj_epi_f16_raw  = q35_attn_w8a8_proj256_ep_f16_raw_worker,
    .proj_epi_k        = q35_attn_w8a8_proj256_ep_f16_norm_worker,
    .proj_epi_v        = q35_attn_w8a8_proj256_ep_f16_raw_worker,
    .kv_is_q8          = false,
};

const q35_attn_ops * q35_attn_get_ops(bool kv_is_q8) {
    return kv_is_q8 ? &k_q35_attn_ops_q8 : &k_q35_attn_ops_f16;
}

static void q35_attn_w8a8_run_proj256_chunk(
        struct htp_context *            ctx,
        dma_addr_t                      w_addr,
        const q35_attn_w8a8_wt_plan_t * pw,
        dma_addr_t                      dst_chunk_addr,
        uint64_t                        head_dst_stride,
        dma_addr_t                      dst_d_chunk_addr,
        uint64_t                        head_dst_d_stride,
        bool                            is_head_major,
        bool                            write_q8,
        q35_spmd_fn_t                   epilogue_worker,
        uint32_t                        n_steps,
        uint32_t                        n_rows,
        uint32_t                        n_rt64,
        const uint8_t *                 vtcm_act_u8,
        const float *                   vtcm_act_scales,
        const float *                   vtcm_head_norm,
        const float *                   vtcm_rope_cs,
        uint8_t *                       vtcm_work_base) {
    dma_queue *    dma            = ctx->dma[0];
    const uint32_t mc_pad         = n_rt64 << 6;
    const size_t   step_col_bytes = Q35_ATTN_HEAD_BYTES;
    const size_t   hmx_out_bytes  = (size_t) Q35_ATTN_NGROUPS * n_rt64 * Q35_ATTN_PROJ_STEP_CT * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   q8_qs_bytes    = hex_align_up((size_t) mc_pad * 256u, 128u);
    const size_t   q8_d_bytes     = hex_align_up((size_t) mc_pad * 16u, 128u);
    const size_t   q8_tmp_bytes   = (size_t) Q35_N_HVX * 4u * step_col_bytes;
    const size_t   flat_out_bytes = hex_align_up(
        hex_smax((size_t) mc_pad * step_col_bytes, q8_qs_bytes + q8_d_bytes + q8_tmp_bytes),
        HTP_MM_HMX_TILE_SIZE);
    const size_t   kv_out_bytes   = write_q8 ? ((size_t) n_rows * 256u) : ((size_t) n_rows * step_col_bytes);
    const size_t   kvd_out_bytes  = (size_t) n_rows * 16u;

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    uint8_t * vtcm_out_buf[2];
    uint8_t * w_rescaled[2];
    void *    w_raw[2];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = vtcm_work_base + off; off += hmx_out_bytes;
        vtcm_out_buf[b] = vtcm_work_base + off; off += flat_out_bytes;
        w_rescaled[b]   = vtcm_work_base + off; off += pw->rescaled_buf_bytes;
        w_raw[b]        = (void *) (vtcm_work_base + off); off += pw->raw_buf_bytes;
    }

    q35_hmx_job_t hmx_job;

    dma_queue_push(dma,
                   dma_make_data(w_raw[0], w_addr),
                   pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
    if (1u < n_steps) {
        dma_queue_push(dma,
                       dma_make_data(w_raw[1], w_addr + pw->step_src_bytes),
                       pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_w = (void *) dma_queue_pop(dma).dst;
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_rescaled[cur], pw->weight_bias_offset, pw->weight_scales_offset,
            raw_w, Q35_ATTN_PROJ_STEP_COLS, Q35_ATTN_K_EMBD, Q35_ATTN_NGROUPS,
            &pw->div_n_groups, pw->aligned_tile_size, pw->type);

        if (s == 0u) {
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_u8, w_rescaled[0],
                pw->weight_bias_offset, n_rt64, Q35_ATTN_PROJ_STEP_CT, Q35_ATTN_K_TILES_EMBD, Q35_ATTN_NGROUPS);
            if (2u < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_raw[0], w_addr + 2u * pw->step_src_bytes),
                               pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_rescaled[cur],
                pw->weight_bias_offset, n_rt64, Q35_ATTN_PROJ_STEP_CT, Q35_ATTN_K_TILES_EMBD, Q35_ATTN_NGROUPS);

            if (s >= 2u) {
                dma_queue_pop(dma);
                if (write_q8) {
                    dma_queue_pop(dma);
                }
            }

            uint8_t * const out_b   = vtcm_out_buf[prev];
            uint8_t * const q8_qs_p = write_q8 ? out_b : NULL;
            __fp16 * const  q8_d_p  = write_q8 ? (__fp16 *) (out_b + q8_qs_bytes) : NULL;
            __fp16 * const  flat_p  = write_q8 ? (__fp16 *) (out_b + q8_qs_bytes + q8_d_bytes) : (__fp16 *) out_b;

            q35_attn_w8a8_proj256_ep_state_t ep_st = {
                .vtcm_hmx_out    = vtcm_hmx_out[prev],
                .vtcm_act_scales = vtcm_act_scales,
                .vtcm_wt_scales  = (const float *) (w_rescaled[prev] + pw->weight_scales_offset),
                .vtcm_head_norm  = vtcm_head_norm,
                .vtcm_rope_cs    = vtcm_rope_cs,
                .vtcm_flat_out   = flat_p,
                .vtcm_q8_qs_out  = q8_qs_p,
                .vtcm_q8_d_out   = q8_d_p,
                .ddr_spad        = (HVX_Vector *) ctx->ddr_spad_base,
                .n_rows          = n_rows,
                .n_rt64          = n_rt64,
                .mc_pad          = mc_pad,
            };
            q35_spmd_run(ctx, epilogue_worker, &ep_st, Q35_N_HVX);

            if (is_head_major) {
                const uint64_t dst_ddr = dst_chunk_addr + (uint64_t) (s - 1u) * head_dst_stride;
                dma_queue_push(dma, dma_make_data(dst_ddr, out_b),
                               kv_out_bytes, kv_out_bytes, kv_out_bytes, 1u);
                if (write_q8) {
                    const uint64_t dst_d_ddr = dst_d_chunk_addr + (uint64_t) (s - 1u) * head_dst_d_stride;
                    dma_queue_push(dma, dma_make_data(dst_d_ddr, q8_d_p),
                                   kvd_out_bytes, kvd_out_bytes, kvd_out_bytes, 1u);
                }
            } else {
                const uint64_t dst_ddr = dst_chunk_addr + (uint64_t) (s - 1u) * step_col_bytes;
                dma_queue_push(dma, dma_make_data(dst_ddr, out_b),
                               (size_t) head_dst_stride, step_col_bytes, step_col_bytes, n_rows);
            }

            const uint32_t next_w = s + 2u;
            if (next_w < n_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_raw[cur], w_addr + (uint64_t) next_w * pw->step_src_bytes),
                               pw->aligned_tile_size, pw->tile_size, pw->tile_size, pw->dma_height);
            }
        }
    }

    {
        const uint32_t last = (n_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        if (write_q8) {
            dma_queue_pop(dma);
        }

        uint8_t * const out_b   = vtcm_out_buf[last];
        uint8_t * const q8_qs_p = write_q8 ? out_b : NULL;
        __fp16 * const  q8_d_p  = write_q8 ? (__fp16 *) (out_b + q8_qs_bytes) : NULL;
        __fp16 * const  flat_p  = write_q8 ? (__fp16 *) (out_b + q8_qs_bytes + q8_d_bytes) : (__fp16 *) out_b;

        q35_attn_w8a8_proj256_ep_state_t ep_st = {
            .vtcm_hmx_out    = vtcm_hmx_out[last],
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_wt_scales  = (const float *) (w_rescaled[last] + pw->weight_scales_offset),
            .vtcm_head_norm  = vtcm_head_norm,
            .vtcm_rope_cs    = vtcm_rope_cs,
            .vtcm_flat_out   = flat_p,
            .vtcm_q8_qs_out  = q8_qs_p,
            .vtcm_q8_d_out   = q8_d_p,
            .ddr_spad        = (HVX_Vector *) ctx->ddr_spad_base,
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
        };
        q35_spmd_run(ctx, epilogue_worker, &ep_st, Q35_N_HVX);

        if (is_head_major) {
            const uint64_t dst_ddr = dst_chunk_addr + (uint64_t) (n_steps - 1u) * head_dst_stride;
            dma_queue_push(dma, dma_make_data(dst_ddr, out_b),
                           kv_out_bytes, kv_out_bytes, kv_out_bytes, 1u);
            if (write_q8) {
                const uint64_t dst_d_ddr = dst_d_chunk_addr + (uint64_t) (n_steps - 1u) * head_dst_d_stride;
                dma_queue_push(dma, dma_make_data(dst_d_ddr, q8_d_p),
                               kvd_out_bytes, kvd_out_bytes, kvd_out_bytes, 1u);
            }
        } else {
            const uint64_t dst_ddr = dst_chunk_addr + (uint64_t) (n_steps - 1u) * step_col_bytes;
            dma_queue_push(dma, dma_make_data(dst_ddr, out_b),
                           (size_t) head_dst_stride, step_col_bytes, step_col_bytes, n_rows);
        }
        dma_queue_pop(dma);
        if (write_q8) {
            dma_queue_pop(dma);
        }
    }
}

static inline size_t q35_attn_w8a8_proj_vtcm_req(
        uint32_t                        r64,
        const q35_attn_w8a8_wt_plan_t * pk,
        const q35_attn_w8a8_wt_plan_t * pv,
        const q35_attn_w8a8_wt_plan_t * pq,
        const q35_attn_w8a8_wt_plan_t * pg,
        bool                            compute_qg) {
    const uint32_t mc_pad        = r64 << 6;
    const size_t   anorm_bytes   = hex_align_up(Q35_ATTN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   knorm_bytes   = hex_align_up(Q35_ATTN_QKNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   qnorm_bytes   = compute_qg ? hex_align_up(Q35_ATTN_QKNORM_BYTES, HTP_MM_HMX_TILE_SIZE) : 0u;
    const size_t   pos_bytes     = hex_align_up((size_t) mc_pad * sizeof(int32_t), HTP_MM_HMX_TILE_SIZE);
    const size_t   rope_cs_bytes = hex_align_up((size_t) mc_pad * 64u * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   act_u8_bytes  = (size_t) r64 * Q35_ATTN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes  = hex_align_up((size_t) Q35_ATTN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   norm_scratch  = (size_t) Q35_N_HVX * 2u * Q35_ATTN_EMBD_QUAD_BYTES;

    const size_t hmx_out    = 2u * (size_t) Q35_ATTN_NGROUPS * r64 * Q35_ATTN_PROJ_STEP_CT * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t q8_buf_req = hex_align_up((size_t) mc_pad * 256u, 128u) + hex_align_up((size_t) mc_pad * 16u, 128u) +
                              (size_t) Q35_N_HVX * 4u * Q35_ATTN_HEAD_BYTES;
    const size_t flat_out   = 2u * hex_align_up(hex_smax((size_t) mc_pad * Q35_ATTN_HEAD_BYTES, q8_buf_req), HTP_MM_HMX_TILE_SIZE);
    size_t       wt_max   = hex_smax(2u * (pk->rescaled_buf_bytes + pk->raw_buf_bytes),
                                     2u * (pv->rescaled_buf_bytes + pv->raw_buf_bytes));
    if (compute_qg) {
        wt_max = hex_smax(wt_max, 2u * (pq->rescaled_buf_bytes + pq->raw_buf_bytes));
        wt_max = hex_smax(wt_max, 2u * (pg->rescaled_buf_bytes + pg->raw_buf_bytes));
    }
    const size_t proj_wrk = hmx_out + flat_out + wt_max;

    return anorm_bytes + knorm_bytes + qnorm_bytes + pos_bytes + rope_cs_bytes +
           act_u8_bytes + act_sc_bytes + hex_smax(norm_scratch, proj_wrk);
}

uint32_t q35_stage_attn_proj_prefill_w8a8(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint64_t                  cur_h_addr,
        uint64_t                  pos_addr,
        uint64_t                  k_cache_addr,
        uint64_t                  v_cache_addr,
        uint64_t                  kd_cache_addr,
        uint64_t                  vd_cache_addr,
        uint64_t                  kv_head_bytes,
        uint64_t                  kvd_head_bytes,
        uint32_t                  kv_slot_base,
        bool                      kv_is_q8,
        uint64_t                  buf_q_addr,
        uint64_t                  buf_g_addr,
        bool                      compute_qg) {
    if (m_rows == 0u) {
        return Q35_STATUS_OK;
    }
    if (!htp_is_int_hmx_weight_type((int) lw->attn_wk.type) ||
        !htp_is_int_hmx_weight_type((int) lw->attn_wv.type) ||
        (compute_qg && (!htp_is_int_hmx_weight_type((int) lw->attn_wq.type) ||
                        !htp_is_int_hmx_weight_type((int) lw->attn_wg.type)))) {
        return Q35_STATUS_COMPUTE_ERR;
    }
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;

    const dma_addr_t w_anorm_addr = weights_addrs[lw->attn_norm.slab_idx]   + lw->attn_norm.off;
    const dma_addr_t w_knorm_addr = weights_addrs[lw->attn_k_norm.slab_idx] + lw->attn_k_norm.off;
    const dma_addr_t w_qnorm_addr = weights_addrs[lw->attn_q_norm.slab_idx] + lw->attn_q_norm.off;
    const dma_addr_t w_k_addr     = weights_addrs[lw->attn_wk.slab_idx]     + lw->attn_wk.off;
    const dma_addr_t w_v_addr     = weights_addrs[lw->attn_wv.slab_idx]     + lw->attn_wv.off;
    const dma_addr_t w_q_addr     = weights_addrs[lw->attn_wq.slab_idx]     + lw->attn_wq.off;
    const dma_addr_t w_g_addr     = weights_addrs[lw->attn_wg.slab_idx]     + lw->attn_wg.off;

    const struct fastdiv_values div_g2 = { 1u, 1u };

    q35_attn_w8a8_wt_plan_t pk, pv, pq, pg;
    q35_attn_w8a8_init_wt_plan(&pk, (int) lw->attn_wk.type, Q35_ATTN_K_EMBD, Q35_ATTN_PROJ_STEP_COLS, Q35_ATTN_NGROUPS, div_g2);
    q35_attn_w8a8_init_wt_plan(&pv, (int) lw->attn_wv.type, Q35_ATTN_K_EMBD, Q35_ATTN_PROJ_STEP_COLS, Q35_ATTN_NGROUPS, div_g2);
    if (compute_qg) {
        q35_attn_w8a8_init_wt_plan(&pq, (int) lw->attn_wq.type, Q35_ATTN_K_EMBD, Q35_ATTN_PROJ_STEP_COLS, Q35_ATTN_NGROUPS, div_g2);
        q35_attn_w8a8_init_wt_plan(&pg, (int) lw->attn_wg.type, Q35_ATTN_K_EMBD, Q35_ATTN_PROJ_STEP_COLS, Q35_ATTN_NGROUPS, div_g2);
    } else {
        pq = pk;
        pg = pv;
    }

    const uint32_t r64_total   = (m_rows + 63u) >> 6;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    uint32_t r64_proj = r64_total;
    while (r64_proj > 1u && q35_attn_w8a8_proj_vtcm_req(r64_proj, &pk, &pv, &pq, &pg, compute_qg) > vtcm_budget) {
        --r64_proj;
    }
    if (q35_attn_w8a8_proj_vtcm_req(r64_proj, &pk, &pv, &pq, &pg, compute_qg) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_proj       = r64_proj << 6;
    const size_t   anorm_bytes   = hex_align_up(Q35_ATTN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   knorm_bytes   = hex_align_up(Q35_ATTN_QKNORM_BYTES, HTP_MM_HMX_TILE_SIZE);
    const size_t   qnorm_bytes   = compute_qg ? hex_align_up(Q35_ATTN_QKNORM_BYTES, HTP_MM_HMX_TILE_SIZE) : 0u;
    const size_t   pos_bytes     = hex_align_up((size_t) mc_proj * sizeof(int32_t), HTP_MM_HMX_TILE_SIZE);
    const size_t   rope_cs_bytes = hex_align_up((size_t) mc_proj * 64u * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   act_u8_bytes  = (size_t) r64_proj * Q35_ATTN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes  = hex_align_up((size_t) Q35_ATTN_NGROUPS * mc_proj * sizeof(float), HTP_MM_HMX_TILE_SIZE);

    size_t    off             = 0u;
    float *   vtcm_anorm      = (float *) (vtcm_base + off); off += anorm_bytes;
    float *   vtcm_knorm      = (float *) (vtcm_base + off); off += knorm_bytes;
    float *   vtcm_qnorm      = compute_qg ? (float *) (vtcm_base + off) : NULL; off += qnorm_bytes;
    int32_t * vtcm_pos        = (int32_t *) (vtcm_base + off); off += pos_bytes;
    float *   vtcm_rope_cs    = (float *) (vtcm_base + off); off += rope_cs_bytes;
    uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
    float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
    uint8_t * vtcm_work       = vtcm_base + off;

    dma_sync_read(ctx->dma[0], vtcm_anorm, w_anorm_addr, Q35_ATTN_ANORM_BYTES);
    dma_sync_read(ctx->dma[0], vtcm_knorm, w_knorm_addr, Q35_ATTN_QKNORM_BYTES);
    if (compute_qg) {
        dma_sync_read(ctx->dma[0], vtcm_qnorm, w_qnorm_addr, Q35_ATTN_QKNORM_BYTES);
    }

    q35_attn_w8a8_rope_cs_state_t rope_st;
    {
        memcpy(rope_st.theta_powers, env->step_ops->theta_powers, sizeof(rope_st.theta_powers));
        rope_st.vtcm_pos     = vtcm_pos;
        rope_st.vtcm_rope_cs = vtcm_rope_cs;
    }

    const q35_attn_ops * aops = env->attn_ops;

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_proj) {
        const uint32_t n_rows = (m0 + mc_proj <= m_rows) ? mc_proj : (m_rows - m0);
        const uint32_t n_rt64 = (n_rows + 63u) >> 6;
        const uint32_t mc_pad = n_rt64 << 6;

        dma_sync_read(ctx->dma[0], vtcm_pos, (dma_addr_t) (pos_addr + (uint64_t) m0 * sizeof(int32_t)),
                      (size_t) n_rows * sizeof(int32_t));

        rope_st.n_rows = n_rows;
        q35_spmd_run(ctx, q35_attn_w8a8_rope_cs_worker, &rope_st, Q35_N_HVX);

        q35_attn_w8a8_norm_state_t norm_st = {
            .cur_h_addr      = cur_h_addr + (uint64_t) m0 * Q35_ATTN_EMBD_ROW_BYTES,
            .vtcm_norm       = vtcm_anorm,
            .vtcm_act_u8     = vtcm_act_u8,
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_scratch    = vtcm_work,
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
        };
        q35_spmd_run(ctx, q35_attn_w8a8_norm_pack_worker, &norm_st, Q35_N_HVX);

        const uint64_t kv_slot_off  = (uint64_t) (kv_slot_base + m0) * (kv_is_q8 ? 256u : Q35_ATTN_HEAD_BYTES);
        const uint64_t kvd_slot_off = (uint64_t) (kv_slot_base + m0) * 16u;

        // K projection + K_norm + RoPE -> contiguous head-major K_cache (F16 or planar Q8_0)
        q35_attn_w8a8_run_proj256_chunk(
            ctx,
            w_k_addr,
            &pk,
            (dma_addr_t) (k_cache_addr + kv_slot_off),
            kv_head_bytes,
            (dma_addr_t) (kd_cache_addr + kvd_slot_off),
            kvd_head_bytes,
            true,
            kv_is_q8,
            aops->proj_epi_k,
            Q35_ATTN_KV_STEPS,
            n_rows,
            n_rt64,
            vtcm_act_u8,
            vtcm_act_scales,
            vtcm_knorm,
            vtcm_rope_cs,
            vtcm_work);

        // V projection -> contiguous head-major V_cache (F16 or planar Q8_0)
        q35_attn_w8a8_run_proj256_chunk(
            ctx,
            w_v_addr,
            &pv,
            (dma_addr_t) (v_cache_addr + kv_slot_off),
            kv_head_bytes,
            (dma_addr_t) (vd_cache_addr + kvd_slot_off),
            kvd_head_bytes,
            true,
            kv_is_q8,
            aops->proj_epi_v,
            Q35_ATTN_KV_STEPS,
            n_rows,
            n_rt64,
            vtcm_act_u8,
            vtcm_act_scales,
            NULL,
            NULL,
            vtcm_work);

        if (compute_qg) {
            // Q projection + Q_norm + RoPE -> buf_q [4096, m_rows]
            q35_attn_w8a8_run_proj256_chunk(
                ctx,
                w_q_addr,
                &pq,
                (dma_addr_t) (buf_q_addr + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES),
                Q35_ATTN_QDIM_ROW_BYTES,
                0u,
                0u,
                false,
                false,
                aops->proj_epi_f16_norm,
                Q35_ATTN_QG_STEPS,
                n_rows,
                n_rt64,
                vtcm_act_u8,
                vtcm_act_scales,
                vtcm_qnorm,
                vtcm_rope_cs,
                vtcm_work);

            // G projection -> buf_g [4096, m_rows]
            q35_attn_w8a8_run_proj256_chunk(
                ctx,
                w_g_addr,
                &pg,
                (dma_addr_t) (buf_g_addr + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES),
                Q35_ATTN_QDIM_ROW_BYTES,
                0u,
                0u,
                false,
                false,
                aops->proj_epi_f16_raw,
                Q35_ATTN_QG_STEPS,
                n_rows,
                n_rt64,
                vtcm_act_u8,
                vtcm_act_scales,
                NULL,
                NULL,
                vtcm_work);
        }
    }

    return Q35_STATUS_OK;
}

static __attribute__((noinline)) HVX_Vector q35_attn_out_w8a8_sigglu_half_2048_inplace(
        HVX_Vector * restrict       vfa,
        const HVX_Vector * restrict vg) {
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector       vmax_hf   = Q6_V_vzero();

#if __HVX_ARCH__ >= 81
    // 1-vec loop allows LLVM software pipelining on v81+
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 32u; ++i) {
        const HVX_Vector sig_f16 = hvx_vec_fast_sigmoid_f16(vg[i]);
        const HVX_Vector vh      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(sig_f16, vfa[i]));
        vfa[i]                   = vh;
        vmax_hf                  = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(vh, v_abs_f16));
    }
#else
    #pragma clang loop unroll(disable) pipeline(disable)
    for (uint32_t i = 0u; i < 32u; ++i) {
        const HVX_Vector sig_f16 = hvx_vec_fast_sigmoid_f16(vg[i]);
        const HVX_Vector vh      = hvx_vec_mul_f16_f16(sig_f16, vfa[i]);
        vfa[i]                   = vh;
        vmax_hf                  = Q6_Vhf_vmax_VhfVhf(vmax_hf, Q6_V_vand_VV(vh, v_abs_f16));
    }
#endif

    return vmax_hf;
}

typedef struct {
    dma_addr_t fa_out_addr;
    dma_addr_t g_addr;
    uint8_t *  vtcm_act_u8;
    float *    vtcm_act_scales;
    uint8_t *  vtcm_scratch;
    uint32_t   n_rows;
    uint32_t   n_rt64;
    uint32_t   mc_pad;
} q35_attn_out_w8a8_prep_state_t;

static void q35_attn_out_w8a8_prep_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_attn_out_w8a8_prep_state_t * st = (const q35_attn_out_w8a8_prep_state_t *) data;
    struct htp_thread_trace *              tr = th->trace;
    dma_queue *                            dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = st->n_rt64 << 4;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t n_steps     = q_end - q_start;
    uint8_t *      worker_base = st->vtcm_scratch + (size_t) ith * (4u * Q35_ATTN_QDIM_QUAD_BYTES);
    uint8_t *      fa_slot[2]  = {
        worker_base + 0u * Q35_ATTN_QDIM_QUAD_BYTES,
        worker_base + 1u * Q35_ATTN_QDIM_QUAD_BYTES,
    };
    uint8_t *      g_slot[2]   = {
        worker_base + 2u * Q35_ATTN_QDIM_QUAD_BYTES,
        worker_base + 3u * Q35_ATTN_QDIM_QUAD_BYTES,
    };

    for (uint32_t p = 0u; p < 2u && p < n_steps; ++p) {
        const uint32_t r0 = (q_start + p) << 2;
        if (r0 < n_rows) {
            const uint32_t vr    = (n_rows - r0 < 4u) ? (n_rows - r0) : 4u;
            const size_t   bytes = (size_t) vr * Q35_ATTN_QDIM_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(fa_slot[p], st->fa_out_addr + (uint64_t) r0 * Q35_ATTN_QDIM_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
            dma_queue_push(dq, dma_make_data(g_slot[p], st->g_addr + (uint64_t) r0 * Q35_ATTN_QDIM_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t q          = q_start + s;
        const uint32_t row0       = q << 2;
        const uint32_t valid_rows = (row0 < n_rows) ? ((n_rows - row0 < 4u) ? (n_rows - row0) : 4u) : 0u;

        uint8_t * cur_fa = fa_slot[s & 1u];
        uint8_t * cur_g  = g_slot[s & 1u];
        if (valid_rows > 0u) {
            cur_fa = (uint8_t *) dma_queue_pop(dq).dst;
            cur_g  = (uint8_t *) dma_queue_pop(dq).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t r0            = q >> 4;
        const uint32_t rg            = q & 15u;
        uint8_t *      tile_row_base = st->vtcm_act_u8 + (size_t) r0 * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_SIZE;

        if (valid_rows == 0u) {
            q35_attn_w8a8_zero_quad_tiles(tile_row_base, st->vtcm_act_scales + row0,
                                          st->mc_pad, Q35_ATTN_NGROUPS, Q35_ATTN_K_TILES_QDIM, rg);
        } else {
            HVX_Vector vmax_g0[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            HVX_Vector vmax_g1[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (uint32_t k = 0u; k < valid_rows; ++k) {
                HVX_Vector *       vfa_row = (HVX_Vector *) (cur_fa + (size_t) k * Q35_ATTN_QDIM_ROW_BYTES);
                const HVX_Vector * vg_row  = (const HVX_Vector *) (cur_g + (size_t) k * Q35_ATTN_QDIM_ROW_BYTES);
                vmax_g0[k] = q35_attn_out_w8a8_sigglu_half_2048_inplace(vfa_row,       vg_row);
                vmax_g1[k] = q35_attn_out_w8a8_sigglu_half_2048_inplace(vfa_row + 32u, vg_row + 32u);
            }

            const __fp16 * p0 = (const __fp16 *) cur_fa;
            const __fp16 * p1 = (valid_rows > 1u) ? (const __fp16 *) (cur_fa + 1u * Q35_ATTN_QDIM_ROW_BYTES) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (const __fp16 *) (cur_fa + 2u * Q35_ATTN_QDIM_ROW_BYTES) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (const __fp16 *) (cur_fa + 3u * Q35_ATTN_QDIM_ROW_BYTES) : p0;

            q35_attn_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base,
                st->vtcm_act_scales + row0,
                p0, p1, p2, p3,
                vmax_g0[0], vmax_g0[1], vmax_g0[2], vmax_g0[3],
                rg, 32u, valid_rows);

            q35_attn_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base + (size_t) HTP_MM_HMX_W8A8_KGROUP_TILES * HTP_MM_HMX_TILE_SIZE,
                st->vtcm_act_scales + st->mc_pad + row0,
                p0 + Q35_ATTN_SB_COLS, p1 + Q35_ATTN_SB_COLS, p2 + Q35_ATTN_SB_COLS, p3 + Q35_ATTN_SB_COLS,
                vmax_g1[0], vmax_g1[1], vmax_g1[2], vmax_g1[3],
                rg, 32u, valid_rows);
        }

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_r0 = (q_start + next_s) << 2;
            if (next_r0 < n_rows) {
                const uint32_t vr_n    = (n_rows - next_r0 < 4u) ? (n_rows - next_r0) : 4u;
                const size_t   bytes_n = (size_t) vr_n * Q35_ATTN_QDIM_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_fa, st->fa_out_addr + (uint64_t) next_r0 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
                dma_queue_push(dq, dma_make_data(cur_g, st->g_addr + (uint64_t) next_r0 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
            }
        }
    }
}

typedef struct {
    const uint8_t * vtcm_hmx_out;
    const float *   vtcm_act_scales;
    const float *   vtcm_wt_scales;
    const __fp16 *  vtcm_res_in;
    __fp16 *        vtcm_res_out;
    HVX_Vector *    ddr_spad;
    uint32_t        res_out_vec_stride;
    uint32_t        out_ct;
    uint32_t        n_rows;
    uint32_t        n_rt64;
    uint32_t        mc_pad;
} q35_attn_w8a8_out_ep_state_t;

static void q35_attn_w8a8_out_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_attn_w8a8_out_ep_state_t * st = (const q35_attn_w8a8_out_ep_state_t *) data;
    struct htp_thread_trace *            tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = (n_rows + 3u) >> 2;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t out_ct             = st->out_ct;
    const uint32_t n_cp               = out_ct >> 1;
    const size_t   row_tile_stride    = (size_t) out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   group_stride       = (size_t) st->n_rt64 * row_tile_stride;
    const uint32_t res_out_vec_stride = st->res_out_vec_stride;

    const HVX_Vector * restrict res_in  = (const HVX_Vector *) st->vtcm_res_in;
    HVX_Vector * restrict       res_out = (HVX_Vector *) st->vtcm_res_out;

    uint32_t     da_buf[2][32] __attribute__((aligned(128)));
    HVX_Vector * lo_qf_buf = st->ddr_spad + (size_t) ith * 32u;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);

    const uint32_t r_start_all = q_start << 2;
    const uint32_t r_end_all   = ((q_end << 2) < n_rows) ? (q_end << 2) : n_rows;

    for (uint32_t r_base = r_start_all; r_base < r_end_all; ) {
        const uint32_t r_blk_base = r_base & ~31u;
        const uint32_t next_blk   = r_blk_base + 32u;
        const uint32_t r_end      = (next_blk < r_end_all) ? next_blk : r_end_all;

        uint32_t (*da_ptr)[32] = q35_attn_stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + r_blk_base, st->mc_pad, 2u);
        const HVX_Vector * src_blk = res_in  + (size_t) r_base * n_cp;
        HVX_Vector *       dst_blk = res_out + (size_t) r_base * res_out_vec_stride;

        #pragma clang loop unroll(disable)
        for (uint32_t cp = 0u; cp < n_cp; ++cp) {
            const uint32_t ct0 = cp << 1;
            const float *  dw0 = st->vtcm_wt_scales + (size_t) ct0 * 64u;
            const float *  dw1 = dw0 + 64u;
            const size_t   off = (size_t) ct0 * 2u * HTP_MM_HMX_TILE_SIZE;

            q35_attn_w8a8_eval_add_pack_blk_2g(
                st->vtcm_hmx_out + off, group_stride, row_tile_stride,
                dw0, dw1, da_ptr[0], da_ptr[1], lo_qf_buf,
                src_blk + cp, dst_blk + cp, n_cp, res_out_vec_stride, r_base, r_end);
        }

        r_base = r_end;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, q_start << 2);
}

static void q35_attn_w8a8_run_out_chunk(
        struct htp_context *            ctx,
        dma_addr_t                      w_out_addr,
        const q35_attn_w8a8_wt_plan_t * po,
        uint32_t                        out_cols,
        dma_addr_t                      cur_h_chunk_addr,
        dma_addr_t                      alt_h_chunk_addr,
        uint32_t                        n_rows,
        uint32_t                        n_rt64,
        const uint8_t *                 vtcm_act_u8,
        const float *                   vtcm_act_scales,
        uint8_t *                       vtcm_work_base,
        bool                            vtcm_handoff,
        uint8_t *                       vtcm_next_u8,
        float *                         vtcm_next_scales,
        dma_addr_t                      next_norm_addr) {
    dma_queue *    dma           = ctx->dma[0];
    const uint32_t out_ct        = out_cols >> 5;
    const uint32_t out_steps     = (out_cols == 128u) ? 20u : 40u;
    const uint32_t out_vecs      = out_cols >> 6;
    const uint32_t mc_pad        = n_rt64 << 6;
    const size_t   hmx_out_bytes = (size_t) Q35_ATTN_NGROUPS * n_rt64 * out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t   res_buf_bytes = hex_align_up((size_t) mc_pad * out_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t    off = 0u;
    uint8_t * vtcm_hmx_out[2];
    __fp16 *  vtcm_res_in[2];
    __fp16 *  vtcm_res_out[2];
    uint8_t * w_out_rescaled[2];
    void *    w_out_raw[2];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = vtcm_work_base + off; off += hmx_out_bytes;
        vtcm_res_in[b]  = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        if (!vtcm_handoff) {
            vtcm_res_out[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        } else {
            vtcm_res_out[b] = NULL;
        }
        w_out_rescaled[b] = vtcm_work_base + off; off += po->rescaled_buf_bytes;
        w_out_raw[b]      = (void *) (vtcm_work_base + off); off += po->raw_buf_bytes;
    }

    __fp16 * vtcm_alt_h = NULL;
    float *  vtcm_pnorm = NULL;
    if (vtcm_handoff) {
        const size_t alt_h_bytes = hex_align_up((size_t) mc_pad * Q35_ATTN_EMBD_ROW_BYTES, HTP_MM_HMX_TILE_SIZE);
        vtcm_alt_h               = (__fp16 *) (vtcm_work_base + off); off += alt_h_bytes;
        vtcm_pnorm               = (float *) (vtcm_work_base + off);
        dma_sync_read(dma, vtcm_pnorm, next_norm_addr, Q35_ATTN_ANORM_BYTES);
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = (size_t) out_cols * sizeof(__fp16);

    dma_queue_push(dma,
                   dma_make_data(w_out_raw[0], w_out_addr),
                   po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    if (1u < out_steps) {
        dma_queue_push(dma,
                       dma_make_data(w_out_raw[1], w_out_addr + po->step_src_bytes),
                       po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_in[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);

    for (uint32_t s = 0u; s < out_steps; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_o = (void *) dma_queue_pop(dma).dst;
        q35_hmx_rescale_int_weight_chunk(
            ctx, w_out_rescaled[cur], po->weight_bias_offset, po->weight_scales_offset,
            raw_o, out_cols, Q35_ATTN_K_QDIM, Q35_ATTN_NGROUPS,
            &po->div_n_groups, po->aligned_tile_size, po->type);

        if (s == 0u) {
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[0], vtcm_act_u8, w_out_rescaled[0],
                po->weight_bias_offset, n_rt64, out_ct, Q35_ATTN_K_TILES_QDIM, Q35_ATTN_NGROUPS);
            if (2u < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[0], w_out_addr + 2u * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }
            if (1u < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul_w8a8(
                ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_act_u8, w_out_rescaled[cur],
                po->weight_bias_offset, n_rt64, out_ct, Q35_ATTN_K_TILES_QDIM, Q35_ATTN_NGROUPS);

            dma_queue_pop(dma);
            if (!vtcm_handoff && s >= 2u) {
                dma_queue_pop(dma);
            }

            q35_attn_w8a8_out_ep_state_t ep_st = {
                .vtcm_hmx_out       = vtcm_hmx_out[prev],
                .vtcm_act_scales    = vtcm_act_scales,
                .vtcm_wt_scales     = (const float *) (w_out_rescaled[prev] + po->weight_scales_offset),
                .vtcm_res_in        = vtcm_res_in[prev],
                .vtcm_res_out       = vtcm_handoff ? (vtcm_alt_h + (size_t) (s - 1u) * out_cols) : vtcm_res_out[prev],
                .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
                .res_out_vec_stride = vtcm_handoff ? 40u : out_vecs,
                .out_ct             = out_ct,
                .n_rows             = n_rows,
                .n_rt64             = n_rt64,
                .mc_pad             = mc_pad,
            };
            q35_spmd_run(ctx, q35_attn_w8a8_out_epilogue_worker, &ep_st, Q35_N_HVX);

            if (!vtcm_handoff) {
                dma_queue_push(dma,
                               dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_out[prev]),
                               Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
            }

            const uint32_t next_w = s + 2u;
            if (next_w < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[cur], w_out_addr + (uint64_t) next_w * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }

            const uint32_t next_r = s + 1u;
            if (next_r < out_steps) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[prev], cur_h_chunk_addr + (uint64_t) next_r * res_col_bytes),
                               res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        }
    }

    {
        const uint32_t last = (out_steps - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        if (!vtcm_handoff) {
            dma_queue_pop(dma);
        }

        q35_attn_w8a8_out_ep_state_t ep_st = {
            .vtcm_hmx_out       = vtcm_hmx_out[last],
            .vtcm_act_scales    = vtcm_act_scales,
            .vtcm_wt_scales     = (const float *) (w_out_rescaled[last] + po->weight_scales_offset),
            .vtcm_res_in        = vtcm_res_in[last],
            .vtcm_res_out       = vtcm_handoff ? (vtcm_alt_h + (size_t) (out_steps - 1u) * out_cols) : vtcm_res_out[last],
            .ddr_spad           = (HVX_Vector *) ctx->ddr_spad_base,
            .res_out_vec_stride = vtcm_handoff ? 40u : out_vecs,
            .out_ct             = out_ct,
            .n_rows             = n_rows,
            .n_rt64             = n_rt64,
            .mc_pad             = mc_pad,
        };
        q35_spmd_run(ctx, q35_attn_w8a8_out_epilogue_worker, &ep_st, Q35_N_HVX);

        if (vtcm_handoff) {
            // Overlap contiguous alt_h DDR write with next-sublayer norm + U8 SM quant from VTCM
            dma_queue_push(dma,
                           dma_make_data(alt_h_chunk_addr, vtcm_alt_h),
                           Q35_ATTN_EMBD_ROW_BYTES, Q35_ATTN_EMBD_ROW_BYTES, Q35_ATTN_EMBD_ROW_BYTES, n_rows);

            q35_attn_w8a8_handoff_norm_state_t hst = {
                .vtcm_alt_h       = vtcm_alt_h,
                .vtcm_pnorm       = vtcm_pnorm,
                .vtcm_next_u8     = vtcm_next_u8,
                .vtcm_next_scales = vtcm_next_scales,
                .vtcm_scratch     = vtcm_work_base,
                .n_rows           = n_rows,
                .n_rt64           = n_rt64,
                .mc_pad           = mc_pad,
            };
            q35_spmd_run(ctx, q35_attn_w8a8_handoff_norm_worker, &hst, Q35_N_HVX);
            dma_queue_pop(dma);
        } else {
            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (out_steps - 1u) * res_col_bytes), vtcm_res_out[last]),
                           Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
            dma_queue_pop(dma);
        }
    }
}

static inline size_t q35_attn_w8a8_out_vtcm_req(
        uint32_t                        r64,
        uint32_t                        out_cols,
        const q35_attn_w8a8_wt_plan_t * po,
        bool                            vtcm_handoff) {
    const uint32_t out_ct       = out_cols >> 5;
    const uint32_t mc_pad       = r64 << 6;
    const size_t   act_u8_bytes = (size_t) r64 * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_ATTN_NGROUPS * mc_pad * sizeof(float), HTP_MM_HMX_TILE_SIZE);
    const size_t   prep_scratch = (size_t) Q35_N_HVX * 4u * Q35_ATTN_QDIM_QUAD_BYTES;

    const size_t hmx_out  = 2u * (size_t) Q35_ATTN_NGROUPS * r64 * out_ct * 2u * HTP_MM_HMX_TILE_SIZE;
    const size_t res_bufs = (vtcm_handoff ? 2u : 4u) * hex_align_up((size_t) mc_pad * out_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t wt_bytes = 2u * (po->rescaled_buf_bytes + po->raw_buf_bytes);
    const size_t handoff_extra = vtcm_handoff
                                     ? (hex_align_up((size_t) mc_pad * Q35_ATTN_EMBD_ROW_BYTES, HTP_MM_HMX_TILE_SIZE) +
                                        hex_align_up(Q35_ATTN_ANORM_BYTES, HTP_MM_HMX_TILE_SIZE))
                                     : 0u;
    const size_t out_work = hmx_out + res_bufs + wt_bytes + handoff_extra;

    return act_u8_bytes + act_sc_bytes + hex_smax(prep_scratch, out_work);
}

static uint32_t q35_stage_attn_out_prefill_w8a8(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint64_t                  fa_out_addr,
        uint64_t                  g_addr,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        const q35_wt_desc *       next_norm_desc,
        bool *                    preq_u8_in_vtcm_out) {
    if (m_rows == 0u) {
        return Q35_STATUS_OK;
    }
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    if (preq_u8_in_vtcm_out != NULL) {
        *preq_u8_in_vtcm_out = false;
    }

    const dma_addr_t w_out_addr = weights_addrs[lw->attn_wo.slab_idx] + lw->attn_wo.off;

    const struct fastdiv_values div_g2 = { 1u, 1u };

    const uint32_t r64_total   = (m_rows + 63u) >> 6;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    static const uint32_t out_cands[2] = { 128u, 64u };
    uint32_t              out_cols     = 64u;
    uint32_t              r64_out      = 0u;
    uint32_t              best_chunks  = UINT32_MAX;
    q35_attn_w8a8_wt_plan_t po;
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t          sc = out_cands[ci];
        q35_attn_w8a8_wt_plan_t cand;
        q35_attn_w8a8_init_wt_plan(&cand, (int) lw->attn_wo.type, Q35_ATTN_K_QDIM, sc, Q35_ATTN_NGROUPS, div_g2);
        uint32_t r = r64_total;
        while (r > 1u && q35_attn_w8a8_out_vtcm_req(r, sc, &cand, false) > vtcm_budget) {
            --r;
        }
        if (q35_attn_w8a8_out_vtcm_req(r, sc, &cand, false) <= vtcm_budget) {
            const uint32_t n_chunks = (r64_total + r - 1u) / r;
            if (n_chunks < best_chunks) {
                best_chunks = n_chunks;
                out_cols    = sc;
                r64_out     = r;
                po          = cand;
            }
        }
    }
    if (r64_out == 0u) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const bool vtcm_handoff = (next_norm_desc != NULL) && (preq_u8_in_vtcm_out != NULL) &&
                              (r64_out == r64_total) &&
                              (q35_attn_w8a8_out_vtcm_req(r64_total, out_cols, &po, true) <= vtcm_budget);

    const uint32_t mc_out       = r64_out << 6;
    const size_t   act_u8_bytes = (size_t) r64_out * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_SIZE;
    const size_t   act_sc_bytes = hex_align_up((size_t) Q35_ATTN_NGROUPS * mc_out * sizeof(float), HTP_MM_HMX_TILE_SIZE);

    size_t    off             = 0u;
    uint8_t * vtcm_act_u8     = vtcm_base + off; off += act_u8_bytes;
    float *   vtcm_act_scales = (float *) (vtcm_base + off); off += act_sc_bytes;
    uint8_t * vtcm_work       = vtcm_base + off;

    uint8_t *  vtcm_next_u8     = vtcm_base;
    float *    vtcm_next_scales = (float *) (vtcm_base + (size_t) r64_out * Q35_ATTN_K_TILES_EMBD * HTP_MM_HMX_TILE_SIZE);
    dma_addr_t next_norm_addr   = vtcm_handoff ? (weights_addrs[next_norm_desc->slab_idx] + next_norm_desc->off) : 0u;

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_out) {
        const uint32_t n_rows = (m0 + mc_out <= m_rows) ? mc_out : (m_rows - m0);
        const uint32_t n_rt64 = (n_rows + 63u) >> 6;
        const uint32_t mc_pad = n_rt64 << 6;

        q35_attn_out_w8a8_prep_state_t prep_st = {
            .fa_out_addr     = fa_out_addr + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES,
            .g_addr          = g_addr      + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES,
            .vtcm_act_u8     = vtcm_act_u8,
            .vtcm_act_scales = vtcm_act_scales,
            .vtcm_scratch    = vtcm_work,
            .n_rows          = n_rows,
            .n_rt64          = n_rt64,
            .mc_pad          = mc_pad,
        };
        q35_spmd_run(ctx, q35_attn_out_w8a8_prep_worker, &prep_st, Q35_N_HVX);

        q35_attn_w8a8_run_out_chunk(
            ctx,
            w_out_addr,
            &po,
            out_cols,
            cur_h_addr + (uint64_t) m0 * Q35_ATTN_EMBD_ROW_BYTES,
            alt_h_addr + (uint64_t) m0 * Q35_ATTN_EMBD_ROW_BYTES,
            n_rows,
            n_rt64,
            vtcm_act_u8,
            vtcm_act_scales,
            vtcm_work,
            vtcm_handoff,
            vtcm_next_u8,
            vtcm_next_scales,
            next_norm_addr);
    }

    if (vtcm_handoff) {
        *preq_u8_in_vtcm_out = true;
    }

    *cur_h_addr_io = alt_h_addr;
    *alt_h_addr_io = cur_h_addr;

    return Q35_STATUS_OK;
}

static __attribute__((noinline)) void q35_attn_fp16_zero_act_row_pair(
        __fp16 * restrict act_row_tiles,
        uint32_t          r1_idx) {
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t kt = 0u; kt < Q35_ATTN_K_TILES_QDIM; ++kt) {
        HVX_Vector * dst = (HVX_Vector *) (act_row_tiles + (size_t) kt * HTP_MM_HMX_TILE_N_ELMS);
        dst[r1_idx]      = v_zero;
    }
}

static __attribute__((noinline)) void q35_attn_fp16_sigglu_pack_row_pair(
        __fp16 * restrict           act_row_tiles,
        const HVX_Vector * restrict vfa0,
        const HVX_Vector * restrict vfa1,
        const HVX_Vector * restrict vg0,
        const HVX_Vector * restrict vg1,
        uint32_t                    r1_idx,
        bool                        r1_valid) {
    if (r1_valid) {
        #pragma clang loop unroll(disable) pipeline(disable)
        for (uint32_t i = 0u; i < 64u; ++i) {
            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);

            const HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(vg0[i], vg1[i]);
            const HVX_Vector o0_f16  = hvx_vec_mul_f16_f16(Q6_V_lo_W(sig), vfa0[i]);
            const HVX_Vector o1_f16  = hvx_vec_mul_f16_f16(Q6_V_hi_W(sig), vfa1[i]);
            const HVX_VectorPair vp  = Q6_W_vshuff_VVR(o1_f16, o0_f16, -2);

            dst0[r1_idx] = Q6_V_lo_W(vp);
            dst1[r1_idx] = Q6_V_hi_W(vp);
        }
    } else {
        const HVX_Vector v_zero = Q6_V_vzero();
        #pragma clang loop unroll(disable) pipeline(disable)
        for (uint32_t i = 0u; i < 64u; ++i) {
            HVX_Vector * dst0 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 0u) * HTP_MM_HMX_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (act_row_tiles + (size_t) (2u * i + 1u) * HTP_MM_HMX_TILE_N_ELMS);

            const HVX_Vector o0_f16 = hvx_vec_mul_f16_f16(hvx_vec_fast_sigmoid_f16(vg0[i]), vfa0[i]);
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, o0_f16, -2);

            dst0[r1_idx] = Q6_V_lo_W(vp);
            dst1[r1_idx] = Q6_V_hi_W(vp);
        }
    }
}

typedef struct {
    dma_addr_t fa_out_addr;
    dma_addr_t g_addr;
    __fp16 *   vtcm_act_in;
    uint8_t *  vtcm_scratch;
    uint32_t   n_rows;
    uint32_t   n_row_tiles;
} q35_attn_fp16_out_prep_state_t;

static void q35_attn_fp16_out_prep_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_attn_fp16_out_prep_state_t * st = (const q35_attn_fp16_out_prep_state_t *) data;
    struct htp_thread_trace *              tr = th->trace;
    dma_queue *                            dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t n_row_tiles = st->n_row_tiles;
    const uint32_t total_pairs = n_row_tiles << 4;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    const uint32_t n_steps     = pair_end - pair_start;
    uint8_t *      worker_base = st->vtcm_scratch + (size_t) ith * (4u * Q35_ATTN_QDIM_PAIR_BYTES);
    uint8_t *      fa_slot[2]  = {
        worker_base + 0u * Q35_ATTN_QDIM_PAIR_BYTES,
        worker_base + 1u * Q35_ATTN_QDIM_PAIR_BYTES,
    };
    uint8_t *      g_slot[2]   = {
        worker_base + 2u * Q35_ATTN_QDIM_PAIR_BYTES,
        worker_base + 3u * Q35_ATTN_QDIM_PAIR_BYTES,
    };

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);

    {
        const uint32_t r_p0 = pair_start << 1;
        if (r_p0 < n_rows) {
            const uint32_t fetch0 = (r_p0 + 1u < n_rows) ? 2u : 1u;
            const size_t   bytes0 = (size_t) fetch0 * Q35_ATTN_QDIM_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(fa_slot[0], st->fa_out_addr + (uint64_t) r_p0 * Q35_ATTN_QDIM_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
            dma_queue_push(dq, dma_make_data(g_slot[0], st->g_addr + (uint64_t) r_p0 * Q35_ATTN_QDIM_ROW_BYTES),
                           bytes0, bytes0, bytes0, 1u);
        }
        if (n_steps > 1u) {
            const uint32_t r_p1 = (pair_start + 1u) << 1;
            if (r_p1 < n_rows) {
                const uint32_t fetch1 = (r_p1 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes1 = (size_t) fetch1 * Q35_ATTN_QDIM_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(fa_slot[1], st->fa_out_addr + (uint64_t) r_p1 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes1, bytes1, bytes1, 1u);
                dma_queue_push(dq, dma_make_data(g_slot[1], st->g_addr + (uint64_t) r_p1 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes1, bytes1, bytes1, 1u);
            }
        }
    }

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t pair_idx = pair_start + s;
        const uint32_t row0     = pair_idx << 1;
        const uint32_t row1     = row0 + 1u;
        const bool     r0_valid = (row0 < n_rows);
        const bool     r1_valid = (row1 < n_rows);

        uint8_t * cur_fa = fa_slot[s & 1u];
        uint8_t * cur_g  = g_slot[s & 1u];
        if (r0_valid) {
            cur_fa = (uint8_t *) dma_queue_pop(dq).dst;
            cur_g  = (uint8_t *) dma_queue_pop(dq).dst;
        }

        const uint32_t rt      = pair_idx >> 4;
        const uint32_t r1_idx  = pair_idx & 15u;
        __fp16 *       act_row = st->vtcm_act_in + (size_t) rt * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_N_ELMS;

        if (!r0_valid) {
            q35_attn_fp16_zero_act_row_pair(act_row, r1_idx);
        } else {
            const HVX_Vector * vfa0 = (const HVX_Vector *) cur_fa;
            const HVX_Vector * vfa1 = (const HVX_Vector *) (cur_fa + Q35_ATTN_QDIM_ROW_BYTES);
            const HVX_Vector * vg0  = (const HVX_Vector *) cur_g;
            const HVX_Vector * vg1  = (const HVX_Vector *) (cur_g + Q35_ATTN_QDIM_ROW_BYTES);
            q35_attn_fp16_sigglu_pack_row_pair(act_row, vfa0, vfa1, vg0, vg1, r1_idx, r1_valid);
        }

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_row0 = (pair_start + next_s) << 1;
            if (next_row0 < n_rows) {
                const uint32_t fetch_next = (next_row0 + 1u < n_rows) ? 2u : 1u;
                const size_t   bytes_next = (size_t) fetch_next * Q35_ATTN_QDIM_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_fa, st->fa_out_addr + (uint64_t) next_row0 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
                dma_queue_push(dq, dma_make_data(cur_g, st->g_addr + (uint64_t) next_row0 * Q35_ATTN_QDIM_ROW_BYTES),
                               bytes_next, bytes_next, bytes_next, 1u);
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, pair_start << 1);
}

static void q35_attn_fp16_run_out_chunk(
        struct htp_context *            ctx,
        dma_addr_t                      w_out_addr,
        const q35_attn_fp16_wt_plan_t * po,
        dma_addr_t                      cur_h_chunk_addr,
        dma_addr_t                      alt_h_chunk_addr,
        uint32_t                        n_rows,
        uint32_t                        n_row_tiles,
        const __fp16 *                  vtcm_f16_act,
        __fp16 *                        vtcm_scales,
        uint8_t *                       vtcm_work_base) {
    dma_queue * dma = ctx->dma[0];

    const size_t hmx_out_bytes = (size_t) n_row_tiles * Q35_ATTN_FP16_OUT_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_buf_bytes = hex_align_up((size_t) (n_row_tiles << 5) * Q35_ATTN_FP16_OUT_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t   off = 0u;
    __fp16 * vtcm_hmx_out[2];
    __fp16 * vtcm_res_in[2];
    __fp16 * vtcm_res_out[2];
    __fp16 * w_out_f16[3];
    void *   w_out_raw[3];

    for (uint32_t b = 0u; b < 2u; ++b) {
        vtcm_hmx_out[b] = (__fp16 *) (vtcm_work_base + off); off += hmx_out_bytes;
        vtcm_res_in[b]  = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
        vtcm_res_out[b] = (__fp16 *) (vtcm_work_base + off); off += res_buf_bytes;
    }
    if (po->needs_dequant) {
        for (uint32_t b = 0u; b < 2u; ++b) {
            w_out_f16[b] = (__fp16 *) (vtcm_work_base + off); off += po->fp16_buf_bytes;
            w_out_raw[b] = (void *)   (vtcm_work_base + off); off += po->raw_buf_bytes;
        }
        w_out_f16[2] = w_out_f16[0];
        w_out_raw[2] = w_out_raw[0];
    } else {
        for (uint32_t b = 0u; b < 3u; ++b) {
            w_out_f16[b] = (__fp16 *) (vtcm_work_base + off); off += po->fp16_buf_bytes;
            w_out_raw[b] = (void *) w_out_f16[b];
        }
    }

    q35_hmx_job_t hmx_job;
    const size_t  res_col_bytes = Q35_ATTN_FP16_OUT_COLS * sizeof(__fp16);

    dma_queue_push(dma,
                   dma_make_data(w_out_raw[0], w_out_addr),
                   po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    if (1u < Q35_ATTN_FP16_OUT_STEPS) {
        dma_queue_push(dma,
                       dma_make_data(w_out_raw[1], w_out_addr + po->step_src_bytes),
                       po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
    }
    dma_queue_push(dma,
                   dma_make_data(vtcm_res_in[0], cur_h_chunk_addr),
                   res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);

    uint32_t o_slot      = 0u;
    uint32_t o_next_slot = po->needs_dequant ? 0u : 2u;

    for (uint32_t s = 0u; s < Q35_ATTN_FP16_OUT_STEPS; ++s) {
        const uint32_t cur = s & 1u;

        void * raw_o = (void *) dma_queue_pop(dma).dst;
        if (po->needs_dequant) {
            q35_hmx_dequant_tiled_weight_chunk(ctx, w_out_f16[o_slot], raw_o, Q35_ATTN_FP16_OUT_COLS, Q35_ATTN_K_QDIM, po->type, po->div_n_k_tiles);
        }

        if (s == 0u) {
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[0], vtcm_f16_act, w_out_f16[o_slot],
                                  vtcm_scales, n_row_tiles, Q35_ATTN_FP16_OUT_CT, Q35_ATTN_K_TILES_QDIM);
            if (2u < Q35_ATTN_FP16_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[o_next_slot], w_out_addr + 2u * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }
            if (1u < Q35_ATTN_FP16_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[1], cur_h_chunk_addr + res_col_bytes),
                               res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        } else {
            const uint32_t prev = (s - 1u) & 1u;

            hmx_queue_pop(ctx->hmx_queue);
            q35_hmx_submit_matmul(ctx, &hmx_job, vtcm_hmx_out[cur], vtcm_f16_act, w_out_f16[o_slot],
                                  vtcm_scales, n_row_tiles, Q35_ATTN_FP16_OUT_CT, Q35_ATTN_K_TILES_QDIM);

            dma_queue_pop(dma);
            if (s >= 2u) {
                dma_queue_pop(dma);
            }

            q35_attn_fp16_out_epilogue_state_t ep_st = {
                .vtcm_hmx_out = vtcm_hmx_out[prev],
                .vtcm_res_in  = vtcm_res_in[prev],
                .vtcm_res_out = vtcm_res_out[prev],
                .n_rows       = n_rows,
            };
            q35_spmd_run(ctx, q35_attn_fp16_out_epilogue_worker, &ep_st, Q35_N_HVX);

            dma_queue_push(dma,
                           dma_make_data((alt_h_chunk_addr + (uint64_t) (s - 1u) * res_col_bytes), vtcm_res_out[prev]),
                           Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);

            const uint32_t next_w = s + 2u;
            if (next_w < Q35_ATTN_FP16_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(w_out_raw[o_next_slot], w_out_addr + (uint64_t) next_w * po->step_src_bytes),
                               po->aligned_tile_size, po->tile_size, po->tile_size, po->dma_height);
            }

            const uint32_t next_r = s + 1u;
            if (next_r < Q35_ATTN_FP16_OUT_STEPS) {
                dma_queue_push(dma,
                               dma_make_data(vtcm_res_in[prev], cur_h_chunk_addr + (uint64_t) next_r * res_col_bytes),
                               res_col_bytes, Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, n_rows);
            }
        }

        o_slot      = po->needs_dequant ? (cur ^ 1u) : ((o_slot + 1u == 3u) ? 0u : (o_slot + 1u));
        o_next_slot = po->needs_dequant ? (cur ^ 1u) : ((o_next_slot + 1u == 3u) ? 0u : (o_next_slot + 1u));
    }

    {
        const uint32_t last = (Q35_ATTN_FP16_OUT_STEPS - 1u) & 1u;
        hmx_queue_pop(ctx->hmx_queue);
        dma_queue_pop(dma);
        dma_queue_pop(dma);

        q35_attn_fp16_out_epilogue_state_t ep_st = {
            .vtcm_hmx_out = vtcm_hmx_out[last],
            .vtcm_res_in  = vtcm_res_in[last],
            .vtcm_res_out = vtcm_res_out[last],
            .n_rows       = n_rows,
        };
        q35_spmd_run(ctx, q35_attn_fp16_out_epilogue_worker, &ep_st, Q35_N_HVX);

        dma_queue_push(dma,
                       dma_make_data((alt_h_chunk_addr + (uint64_t) (Q35_ATTN_FP16_OUT_STEPS - 1u) * res_col_bytes), vtcm_res_out[last]),
                       Q35_ATTN_EMBD_ROW_BYTES, res_col_bytes, res_col_bytes, n_rows);
        dma_queue_pop(dma);
    }
}

static inline size_t q35_attn_fp16_out_vtcm_req(
        uint32_t                        r_tiles,
        const q35_attn_fp16_wt_plan_t * po) {
    const size_t scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t act_in_bytes = (size_t) r_tiles * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_SIZE;
    const size_t prep_scratch = (size_t) Q35_N_HVX * 4u * Q35_ATTN_QDIM_PAIR_BYTES;

    const size_t hmx_out  = 2u * (size_t) r_tiles * Q35_ATTN_FP16_OUT_CT * HTP_MM_HMX_TILE_SIZE;
    const size_t res_bufs = 4u * hex_align_up((size_t) (r_tiles << 5) * Q35_ATTN_FP16_OUT_COLS * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t wt_bytes = 2u * (po->fp16_buf_bytes + po->raw_buf_bytes);
    const size_t out_work = hmx_out + res_bufs + wt_bytes;

    return scales_bytes + act_in_bytes + hex_smax(prep_scratch, out_work);
}

uint32_t q35_stage_attn_out_prefill_hmx(
        q35_step_env *           env,
        const q35_layer_weights * lw,
        uint32_t                  m_rows,
        uint64_t                  fa_out_addr,
        uint64_t                  g_addr,
        uint64_t *                cur_h_addr_io,
        uint64_t *                alt_h_addr_io,
        const q35_wt_desc *       next_norm_desc,
        bool *                    preq_u8_in_vtcm_out) {
    if (env->step_ops->use_w8a8 && htp_is_int_hmx_weight_type((int) lw->attn_wo.type)) {
        return q35_stage_attn_out_prefill_w8a8(
            env, lw, m_rows, fa_out_addr, g_addr, cur_h_addr_io, alt_h_addr_io,
            next_norm_desc, preq_u8_in_vtcm_out);
    }
    if (preq_u8_in_vtcm_out != NULL) {
        *preq_u8_in_vtcm_out = false;
    }

    if (m_rows == 0u) {
        return Q35_STATUS_OK;
    }
    struct htp_context * ctx           = env->ctx;
    const uint64_t *     weights_addrs = env->weights_addrs;
    const uint64_t       cur_h_addr    = *cur_h_addr_io;
    const uint64_t       alt_h_addr    = *alt_h_addr_io;

    const dma_addr_t w_out_addr = weights_addrs[lw->attn_wo.slab_idx] + lw->attn_wo.off;

    q35_attn_fp16_wt_plan_t po;
    q35_attn_fp16_init_wt_plan(&po, (int) lw->attn_wo.type, Q35_ATTN_K_QDIM, Q35_ATTN_FP16_OUT_COLS);

    const uint32_t r_total     = (m_rows + 31u) >> 5;
    const size_t   vtcm_budget = ctx->vtcm_size;
    uint8_t *      vtcm_base   = (uint8_t *) ctx->vtcm_base;

    uint32_t r_out = r_total;
    while (r_out > 1u && q35_attn_fp16_out_vtcm_req(r_out, &po) > vtcm_budget) {
        --r_out;
    }
    if (q35_attn_fp16_out_vtcm_req(r_out, &po) > vtcm_budget) {
        return Q35_STATUS_COMPUTE_ERR;
    }

    const uint32_t mc_out       = r_out << 5;
    const size_t   scales_bytes = HTP_MM_HMX_TILE_SIZE;
    const size_t   act_in_bytes = (size_t) r_out * Q35_ATTN_K_TILES_QDIM * HTP_MM_HMX_TILE_SIZE;

    __fp16 *  vtcm_scales = (__fp16 *) vtcm_base;
    __fp16 *  vtcm_act_in = (__fp16 *) (vtcm_base + scales_bytes);
    uint8_t * vtcm_work   = vtcm_base + scales_bytes + act_in_bytes;

    q35_hmx_init_unit_scales(vtcm_scales);

    for (uint32_t m0 = 0u; m0 < m_rows; m0 += mc_out) {
        const uint32_t n_rows = (m0 + mc_out <= m_rows) ? mc_out : (m_rows - m0);
        const uint32_t n_rt   = (n_rows + 31u) >> 5;

        q35_attn_fp16_out_prep_state_t prep_st = {
            .fa_out_addr  = fa_out_addr + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES,
            .g_addr       = g_addr      + (uint64_t) m0 * Q35_ATTN_QDIM_ROW_BYTES,
            .vtcm_act_in  = vtcm_act_in,
            .vtcm_scratch = vtcm_work,
            .n_rows       = n_rows,
            .n_row_tiles  = n_rt,
        };
        q35_spmd_run(ctx, q35_attn_fp16_out_prep_worker, &prep_st, Q35_N_HVX);

        q35_attn_fp16_run_out_chunk(
            ctx,
            w_out_addr,
            &po,
            cur_h_addr + (uint64_t) m0 * Q35_ATTN_EMBD_ROW_BYTES,
            alt_h_addr + (uint64_t) m0 * Q35_ATTN_EMBD_ROW_BYTES,
            n_rows,
            n_rt,
            vtcm_act_in,
            vtcm_scales,
            vtcm_work);
    }

    *cur_h_addr_io = alt_h_addr;
    *alt_h_addr_io = cur_h_addr;

    return Q35_STATUS_OK;
}

// -----------------------------------------------------------------------------
// Flash attention HMX ops (merged from flash-attn-ops.c)
// -----------------------------------------------------------------------------

struct hmx_fa_ddr_spad {
    uint16_t active_blocks[FA_MAX_KV_BLOCKS];
    uint32_t tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES];
};

struct hmx_fa_context {
    struct htp_context * ctx;
    bool         pipeline;
    bool         kv_is_q8;
    uint32_t     n_hvx;

    uint32_t     n_kv;
    uint32_t     n_kv_blocks;
    uint32_t     neq1;

    uint32_t     Br;
    uint32_t     Bc;
    uint32_t     g_br;

    uint64_t     dst_addr;

    __fp16 *     vtcm_q_dma;
    __fp16 *     vtcm_q_tiles;
    __fp16 *     vtcm_o_tiles[2];
    __fp16 *     vtcm_k_fp16[2];
    __fp16 *     vtcm_v_fp16[2];
    uint8_t *    vtcm_k_q8[2];
    uint8_t *    vtcm_v_q8[2];
    __fp16 *     vtcm_k_d[2];
    __fp16 *     vtcm_v_d[2];
    __fp16 *     vtcm_k_tiles[2];
    __fp16 *     vtcm_v_tiles[2];
    __fp16 *     vtcm_s_tiles[2];
    __fp16 *     vtcm_p_tiles[2];
    __fp16 *     vtcm_d_tiles[2];
    HVX_Vector * vtcm_m_vec;
    HVX_Vector * vtcm_l_vec;
    HVX_Vector * vtcm_row_bufs;
    uint8_t *    vtcm_hmx_scales_id;
    uint8_t *    vtcm_hmx_scales_qk;
    __fp16 *     vtcm_mask_buf;
    size_t       row_buf_stride;
    size_t       mask_buf_row_stride;
    size_t       q_tile_bytes;
    size_t       k_tile_bytes;
    size_t       o_tile_bytes;
    size_t       col_vec_bytes;
    size_t       d_tile_bytes;
    size_t       group_b_bytes;
    dma_cache_fa * m_cache;
    q35_spmd_fn_t  k_interleave_fn;
    q35_spmd_fn_t  v_interleave_fn;
};

static __attribute__((noinline)) int fa_select_tiling(
        uint32_t   n_q,
        uint32_t   n_kv_padded,
        uint32_t   sess_n_hvx,
        size_t     vtcm_budget,
        bool       kv_is_q8,
        uint32_t * br_out,
        uint32_t * bc_out,
        uint32_t * n_kv_blocks_out,
        uint32_t * n_hvx_out,
        bool *     pipeline_out) {
    const size_t G            = Q35_ATTN_GQA_RATIO;
    const size_t DK           = Q35_ATTN_D_HEAD;
    const size_t DV           = Q35_ATTN_D_HEAD;
    const size_t br_unit      = HMX_FP16_TILE_N_ROWS / G;
    const size_t bc_unit      = HMX_FP16_TILE_N_COLS * 2;
    const bool   can_pipeline = (n_kv_padded >= FA_MIN_KV_BLOCKS * bc_unit && sess_n_hvx >= 2);

    size_t Br_max       = n_q >= br_unit ? hex_align_down(n_q, br_unit) : br_unit;
    if (Br_max > FA_MAX_ROW_TILES * br_unit) {
        Br_max = FA_MAX_ROW_TILES * br_unit;
    }
    size_t Bc_limit     = can_pipeline ? hex_align_down(n_kv_padded / FA_MIN_KV_BLOCKS, bc_unit) :
                                         (n_kv_padded >= bc_unit ? hex_align_down(n_kv_padded, bc_unit) : bc_unit);
    // Cap Bc at 1024 (32 col tiles): fits single HMX_LOAD_MPY_DEEP_F16 (64 KB) and 32-bit tile_mask.
    if (Bc_limit > 1024 && n_kv_padded <= 1024u * FA_MAX_KV_BLOCKS) {
        Bc_limit = 1024;
    }

    const size_t c_q_fixed   = 800;
    const size_t c_iter_base = 200;
    const size_t c_softmax   = 150;

    size_t best_cost = SIZE_MAX, best_mn = 0;
    size_t best_Br = 0, best_Bc = 0;

    for (size_t Br = Br_max; Br >= br_unit; Br -= br_unit) {
        for (size_t Bc = Bc_limit; Bc >= bc_unit; Bc -= bc_unit) {
            struct hmx_fa_vtcm_layout L;
            hmx_fa_vtcm_layout_build(&L, G, DK, DV, Br, Bc, sess_n_hvx, can_pipeline, kv_is_q8);
            if (L.total_bytes <= vtcm_budget) {
                const size_t q_blocks     = (n_q + Br - 1) / Br;
                const size_t kv_blocks    = (n_kv_padded + Bc - 1) / Bc;
                const size_t actual_hvx   = (kv_blocks >= 3 && sess_n_hvx >= 2) ? sess_n_hvx : 1;
                const size_t n_rows_g     = Br * G;
                const size_t n_half_tiles = (n_rows_g + 15) / 16;
                const size_t n_use        = n_half_tiles < actual_hvx ? n_half_tiles : actual_hvx;
                const size_t halves_per_t = n_use > 0 ? (n_half_tiles + n_use - 1) / n_use : 1;

                const size_t c_iter_actual = c_iter_base + c_softmax * halves_per_t;
                const size_t cost          = q_blocks * (c_q_fixed + kv_blocks * c_iter_actual);
                const size_t mn            = Br * Bc;

                if (cost < best_cost || (cost == best_cost && mn > best_mn)) {
                    best_cost = cost;
                    best_mn   = mn;
                    best_Br   = Br;
                    best_Bc   = Bc;
                }
                break;
            }
        }
        if (Br == br_unit) {
            break;
        }
    }

    if (best_Br == 0 || best_Bc == 0) {
        return -1;
    }

    const uint32_t n_kv_blocks = (uint32_t) ((n_kv_padded + best_Bc - 1) / best_Bc);
    if (n_kv_blocks > FA_MAX_KV_BLOCKS) {
        return -1;
    }

    const bool pipe = (n_kv_blocks >= FA_MIN_KV_BLOCKS && sess_n_hvx >= 2);
    *br_out          = (uint32_t) best_Br;
    *bc_out          = (uint32_t) best_Bc;
    *n_kv_blocks_out = n_kv_blocks;
    *n_hvx_out       = pipe ? sess_n_hvx : 1u;
    *pipeline_out    = pipe;
    return 0;
}

static __attribute__((noinline)) void fa_scan_mask_strip_hvx(
        const uint8_t * m_buf,
        size_t          row_stride,
        uint32_t        r_base,
        uint32_t        strip_rows,
        uint32_t        nek1,
        uint32_t        Bc,
        uint32_t        b_base,
        uint32_t        b_start,
        uint32_t        b_end,
        uint32_t        tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES]) {
    const uint32_t   rows_per_rtile = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;
    const HVX_Vector v_ninf         = Q6_Vh_vsplat_R(0xFC00);

    for (uint32_t r_off = 0u; r_off < strip_rows; r_off += rows_per_rtile) {
        const uint32_t  rt    = (r_base + r_off) / rows_per_rtile;
        const uint32_t  n_rq  = MIN(rows_per_rtile, strip_rows - r_off);
        const uint8_t * r_ptr = m_buf + (size_t) r_off * row_stride;

        for (uint32_t b = b_start; b < b_end; ++b) {
            const uint32_t col0     = b * Bc;
            const uint32_t cols     = MIN(Bc, nek1 - col0);
            const uint32_t buf_col0 = (b - b_base) * Bc;
            uint32_t cmask = 0u;

            #pragma clang loop unroll(disable)
            for (uint32_t c = 0u; c < cols; c += 64u) {
                const uint32_t  col_off = buf_col0 + c;
                HVX_Vector      v_diff  = Q6_V_vzero();
                const uint8_t * rp      = r_ptr;
                #pragma clang loop unroll(disable)
                for (uint32_t rq = 0u; rq < n_rq; ++rq) {
                    v_diff = Q6_V_vor_VV(v_diff, Q6_V_vxor_VV(*(const HVX_Vector *) ((const __fp16 *) rp + col_off), v_ninf));
                    rp += row_stride;
                }

                const uint32_t rem = cols - c;
                if (rem < 64u) {
                    const HVX_VectorPred q_rem = Q6_Q_vsetq2_R(rem * sizeof(__fp16));
                    v_diff = Q6_V_vand_QV(q_rem, v_diff);
                }

                // Fold each 64-byte half (32 fp16 cols = 1 c_tile) independently into bytes [0..3] and [64..67].
                v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 32));
                v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 16));
                v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 8));
                v_diff = Q6_V_vor_VV(v_diff, Q6_V_vror_VR(v_diff, 4));

                const uint32_t ct = c >> 5;
                if (Q6_R_vextract_VR(v_diff, 0) != 0) {
                    cmask |= (1u << ct);
                }
                if (c + 32u < cols && Q6_R_vextract_VR(v_diff, 64) != 0) {
                    cmask |= (1u << (ct + 1u));
                }
            }

            tile_mask[b][rt] = cmask;
        }
    }
}

typedef struct {
    const uint8_t *       m_buf;
    size_t                row_stride;
    uint32_t              r_base;
    uint32_t              strip_rows;
    uint32_t              nek1;
    uint32_t              Bc;
    uint32_t              b_chunk0;
    uint32_t              b_chunk1;
    uint32_t              (*tile_mask)[FA_MAX_ROW_TILES];
    bool                  split_rows;
    struct fastdiv_values div_n;
} fa_scan_mask_args_t;

static void fa_scan_mask_strip_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) th;
    fa_scan_mask_args_t * args = (fa_scan_mask_args_t *) data;
    const uint32_t        rpr  = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;

    if (args->split_rows) {
        const uint32_t n_grp = (args->strip_rows + rpr - 1u) / rpr;
        const uint32_t per_t = fastdiv(n_grp + n - 1u, &args->div_n);
        const uint32_t g0    = i * per_t;
        if (g0 >= n_grp) {
            return;
        }
        const uint32_t r0 = g0 * rpr;
        const uint32_t r1 = MIN(args->strip_rows, (g0 + per_t) * rpr);
        fa_scan_mask_strip_hvx(args->m_buf + (size_t) r0 * args->row_stride, args->row_stride,
                               args->r_base + r0, r1 - r0, args->nek1, args->Bc,
                               args->b_chunk0, args->b_chunk0, args->b_chunk1,
                               args->tile_mask);
    } else {
        const uint32_t n_blk = args->b_chunk1 - args->b_chunk0;
        const uint32_t per_t = fastdiv(n_blk + n - 1u, &args->div_n);
        const uint32_t b0    = args->b_chunk0 + i * per_t;
        if (b0 >= args->b_chunk1) {
            return;
        }
        const uint32_t b1 = MIN(args->b_chunk1, b0 + per_t);
        fa_scan_mask_strip_hvx(args->m_buf, args->row_stride,
                               args->r_base, args->strip_rows, args->nek1, args->Bc,
                               args->b_chunk0, b0, b1,
                               args->tile_mask);
    }
}

static __attribute__((noinline)) uint32_t fa_scan_active_blocks(
        struct htp_context * ctx,
        dma_queue *          dma_q,
        uint32_t             n_hvx,
        uint64_t             mask_addr,
        uint32_t             mask_nb1,
        uint32_t             q_start,
        uint32_t             n_rows_q,
        uint32_t             n_row_tiles,
        uint32_t             nek1,
        uint32_t             Bc,
        uint32_t             n_kv_blocks,
        void *               vtcm_scratch,
        size_t               scratch_bytes,
        uint16_t *           active_blocks,
        uint32_t             tile_mask[FA_MAX_KV_BLOCKS][FA_MAX_ROW_TILES]) {
    const uint32_t rows_per_rtile = HMX_FP16_TILE_N_ROWS / Q35_ATTN_GQA_RATIO;
    const size_t   blk_bytes      = (size_t) Bc * sizeof(__fp16);
    const size_t   min_strip_b    = (size_t) rows_per_rtile * blk_bytes;

    if (n_kv_blocks == 0u || n_kv_blocks > FA_MAX_KV_BLOCKS ||
        Bc > 1024u || n_row_tiles > FA_MAX_ROW_TILES ||
        min_strip_b > scratch_bytes) {
        const uint32_t nb = MIN(n_kv_blocks, FA_MAX_KV_BLOCKS);
        const uint32_t nr = MIN(n_row_tiles, FA_MAX_ROW_TILES);
        #pragma clang loop vectorize(disable)
        for (uint32_t b = 0u; b < nb; ++b) {
            active_blocks[b] = (uint16_t) b;
            memset(tile_mask[b], 0xFF, nr * sizeof(uint32_t));
        }
        return nb;
    }

    const uint32_t max_blocks_per_strip = MIN(n_kv_blocks, (uint32_t) (scratch_bytes / min_strip_b));

    for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
        memset(tile_mask[b], 0, n_row_tiles * sizeof(uint32_t));
    }

    for (uint32_t b_chunk0 = 0u; b_chunk0 < n_kv_blocks; b_chunk0 += max_blocks_per_strip) {
        const uint32_t b_chunk_cnt  = MIN(max_blocks_per_strip, n_kv_blocks - b_chunk0);
        const uint32_t b_chunk1     = b_chunk0 + b_chunk_cnt;
        const uint32_t chunk_col0   = b_chunk0 * Bc;
        const uint32_t chunk_cols   = MIN(b_chunk_cnt * Bc, nek1 - chunk_col0);
        const size_t   chunk_bytes  = (size_t) chunk_cols * sizeof(__fp16);
        const size_t   chunk_stride = hex_round_up(chunk_bytes, 128);

        uint32_t max_strip_rows = hex_align_up(n_rows_q, rows_per_rtile);
        while (max_strip_rows > rows_per_rtile && (size_t) max_strip_rows * chunk_stride > scratch_bytes) {
            max_strip_rows = (max_strip_rows >> 1) & ~(rows_per_rtile - 1u);
            if (max_strip_rows < rows_per_rtile) {
                max_strip_rows = rows_per_rtile;
            }
        }

        for (uint32_t r_base = 0u; r_base < n_rows_q; r_base += max_strip_rows) {
            const uint32_t   strip_rows = MIN(max_strip_rows, n_rows_q - r_base);
            const dma_addr_t m_src      = mask_addr + (uint64_t) (q_start + r_base) * mask_nb1 +
                                          (uint64_t) chunk_col0 * sizeof(__fp16);
            dma_queue_push(dma_q, dma_make_data(vtcm_scratch, m_src), chunk_stride, mask_nb1, chunk_bytes, strip_rows);
            const uint8_t * m_buf = (const uint8_t *) dma_queue_pop(dma_q).dst;

            const uint32_t n_rgrp     = (strip_rows + rows_per_rtile - 1u) / rows_per_rtile;
            const bool     split_rows = (n_rgrp >= b_chunk_cnt);
            const uint32_t n_work     = split_rows ? n_rgrp : b_chunk_cnt;
            const uint32_t n_use      = (n_hvx > 1u && (size_t) strip_rows * chunk_cols >= 8192u) ? MIN(n_hvx, n_work) : 1u;

            if (n_use > 1u) {
                fa_scan_mask_args_t sargs = {
                    .m_buf      = m_buf,
                    .row_stride = chunk_stride,
                    .r_base     = r_base,
                    .strip_rows = strip_rows,
                    .nek1       = nek1,
                    .Bc         = Bc,
                    .b_chunk0   = b_chunk0,
                    .b_chunk1   = b_chunk1,
                    .tile_mask  = tile_mask,
                    .split_rows = split_rows,
                    .div_n      = ctx->n_hvx_divs[n_use],
                };
                q35_spmd_run(ctx, fa_scan_mask_strip_worker, &sargs, n_use);
            } else {
                fa_scan_mask_strip_hvx(m_buf, chunk_stride, r_base, strip_rows, nek1, Bc, b_chunk0, b_chunk0, b_chunk1, tile_mask);
            }
        }
    }

    uint32_t n_active = 0u;
    #pragma clang loop vectorize(disable)
    for (uint32_t b = 0u; b < n_kv_blocks; ++b) {
        uint32_t any = 0u;
        for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
            any |= tile_mask[b][rt];
        }
        if (any != 0u) {
            active_blocks[n_active++] = (uint16_t) b;
        }
    }

    if (n_active == 0u && n_kv_blocks > 0u) {
        active_blocks[0] = 0u;
        n_active = 1u;
    }
    return n_active;
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
}
#else
static inline HVX_Vector fa_mul_f16_f16(HVX_Vector a, HVX_Vector b) {
    return hvx_vec_mul_f16_f16(a, b);
}
#endif

static __attribute__((noinline)) void fa_k_dequant_interleave_q8(
        __fp16 * restrict        vtcm_dst,
        const uint8_t * restrict src_q8,
        const __fp16 * restrict  src_d,
        uint32_t                 n_cols,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const uint32_t   n_k_tiles   = Q35_ATTN_D_HEAD >> 5;
    const HVX_Vector v_scat_base = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t     pair_region = (size_t) (2u * HMX_FP16_TILE_SIZE - 1u);
    const size_t     dst_step    = 2u * (size_t) HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t   ct       = r >> 5;
        const uint32_t   local_r  = r & 31u;
        const bool       r1_valid = (r + 1u) < end_row && (r + 1u) < n_cols;
        const HVX_Vector v_off0   = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4u)));
        const HVX_Vector v_off1   = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        __fp16 *         tb       = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;

        const HVX_Vector     vd0  = hvx_vmemu(src_d + (size_t) r * 8u);
        const HVX_Vector *   vq0  = (const HVX_Vector *) (src_q8 + (size_t) r * 256u);
        const HVX_VectorPair qh00 = Q6_Wh_vunpack_Vb(vq0[0]);
        const HVX_VectorPair qh01 = Q6_Wh_vunpack_Vb(vq0[1]);

        const HVX_Vector a0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh00)), hvx_vec_repl_2x_f16(vd0));
        const HVX_Vector a1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh00)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 4)));
        const HVX_Vector a2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 8)));
        const HVX_Vector a3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 12)));

        HVX_Vector b0 = vzero, b1 = vzero, b2 = vzero, b3 = vzero;
        if (r1_valid) {
            const HVX_Vector     vd1  = Q6_V_vror_VR(vd0, 16);
            const HVX_Vector *   vq1  = (const HVX_Vector *) (src_q8 + (size_t) (r + 1u) * 256u);
            const HVX_VectorPair qh10 = Q6_Wh_vunpack_Vb(vq1[0]);
            const HVX_VectorPair qh11 = Q6_Wh_vunpack_Vb(vq1[1]);
            b0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh10)), hvx_vec_repl_2x_f16(vd1));
            b1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh10)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 4)));
            b2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 8)));
            b3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 12)));
        }

        Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off0, a0);
        Q6_vscatter_RMVwV((size_t) (tb + 0u * dst_step), pair_region, v_off1, b0);
        Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off0, a1);
        Q6_vscatter_RMVwV((size_t) (tb + 1u * dst_step), pair_region, v_off1, b1);
        Q6_vscatter_RMVwV((size_t) (tb + 2u * dst_step), pair_region, v_off0, a2);
        Q6_vscatter_RMVwV((size_t) (tb + 2u * dst_step), pair_region, v_off1, b2);
        Q6_vscatter_RMVwV((size_t) (tb + 3u * dst_step), pair_region, v_off0, a3);
        Q6_vscatter_RMVwV((size_t) (tb + 3u * dst_step), pair_region, v_off1, b3);
    }
    hvx_gather_sync(vtcm_dst);
}

static __attribute__((noinline)) void fa_v_dequant_interleave_q8(
        __fp16 * restrict        tiles_out,
        const uint8_t * restrict src_q8,
        const __fp16 * restrict  src_d,
        uint32_t                 n_rows,
        uint32_t                 n_row_tiles,
        uint32_t                 start_row,
        uint32_t                 end_row) {
    const size_t     tile_stride = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector vzero       = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const bool     r1_valid = (r + 1u) < end_row && (r + 1u) < n_rows;
        const uint32_t r0       = r >> 5;
        const uint32_t r1_half  = (r & 31u) >> 1;
        __fp16 *       tb       = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;

        const HVX_Vector     vd0  = hvx_vmemu(src_d + (size_t) r * 8u);
        const HVX_Vector *   vq0  = (const HVX_Vector *) (src_q8 + (size_t) r * 256u);
        const HVX_VectorPair qh00 = Q6_Wh_vunpack_Vb(vq0[0]);
        const HVX_VectorPair qh01 = Q6_Wh_vunpack_Vb(vq0[1]);

        const HVX_Vector a0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh00)), hvx_vec_repl_2x_f16(vd0));
        const HVX_Vector a1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh00)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 4)));
        const HVX_Vector a2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 8)));
        const HVX_Vector a3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh01)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd0, 12)));

        HVX_Vector b0 = vzero, b1 = vzero, b2 = vzero, b3 = vzero;
        if (r1_valid) {
            const HVX_Vector     vd1  = Q6_V_vror_VR(vd0, 16);
            const HVX_Vector *   vq1  = (const HVX_Vector *) (src_q8 + (size_t) (r + 1u) * 256u);
            const HVX_VectorPair qh10 = Q6_Wh_vunpack_Vb(vq1[0]);
            const HVX_VectorPair qh11 = Q6_Wh_vunpack_Vb(vq1[1]);
            b0 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh10)), hvx_vec_repl_2x_f16(vd1));
            b1 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh10)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 4)));
            b2 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 8)));
            b3 = fa_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh11)), hvx_vec_repl_2x_f16(Q6_V_vror_VR(vd1, 12)));
        }

        const HVX_VectorPair vp0 = Q6_W_vshuff_VVR(b0, a0, -2);
        ((HVX_Vector *) (tb + 0u * tile_stride))[r1_half] = Q6_V_lo_W(vp0);
        ((HVX_Vector *) (tb + 1u * tile_stride))[r1_half] = Q6_V_hi_W(vp0);

        const HVX_VectorPair vp1 = Q6_W_vshuff_VVR(b1, a1, -2);
        ((HVX_Vector *) (tb + 2u * tile_stride))[r1_half] = Q6_V_lo_W(vp1);
        ((HVX_Vector *) (tb + 3u * tile_stride))[r1_half] = Q6_V_hi_W(vp1);

        const HVX_VectorPair vp2 = Q6_W_vshuff_VVR(b2, a2, -2);
        ((HVX_Vector *) (tb + 4u * tile_stride))[r1_half] = Q6_V_lo_W(vp2);
        ((HVX_Vector *) (tb + 5u * tile_stride))[r1_half] = Q6_V_hi_W(vp2);

        const HVX_VectorPair vp3 = Q6_W_vshuff_VVR(b3, a3, -2);
        ((HVX_Vector *) (tb + 6u * tile_stride))[r1_half] = Q6_V_lo_W(vp3);
        ((HVX_Vector *) (tb + 7u * tile_stride))[r1_half] = Q6_V_hi_W(vp3);
    }
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  curr_k;
    const __fp16 *          curr_k_d;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_k_int_args_t;

static inline void fa_k_interleave_thread_impl(const htp_thread_t * th, unsigned int n, unsigned int i, void * data, const bool kv_is_q8) {
    (void) n;
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (kv_is_q8) {
        fa_k_dequant_interleave_q8(factx->vtcm_k_tiles[args->buf_idx],
                                   (const uint8_t *) args->curr_k, args->curr_k_d,
                                   total_rows, start, end);
    } else {
        hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k,
                                     total_rows, Q35_ATTN_D_HEAD, args->src_stride, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_k_interleave_thread_q8(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_interleave_thread_impl(th, n, i, data, true);
}

static void fa_k_interleave_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_k_interleave_thread_impl(th, n, i, data, false);
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, uint32_t kv_rows, size_t src_stride, void * curr_k, const __fp16 * curr_k_d, uint32_t kv_start, size_t buf_idx) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && kv_rows >= factx->n_hvx * 2) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up((n == 1) ? kv_rows : fastdiv(kv_rows + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    fa_k_int_args_t args = { factx, kv_rows, src_stride, curr_k, curr_k_d, kv_start, rows_per_t, buf_idx };
    q35_spmd_run(factx->ctx, factx->k_interleave_fn, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  v_src;
    const __fp16 *          v_d_src;
    void *                  v_tiles_dst;
    size_t                  n_col_tiles;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_v_int_args_t;

static inline void fa_v_interleave_thread_impl(const htp_thread_t * th, unsigned int n, unsigned int i, void * data, const bool kv_is_q8) {
    (void) n;
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    __fp16 * v_tiles_dst = (__fp16 *) args->v_tiles_dst;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
    if (kv_is_q8) {
        fa_v_dequant_interleave_q8(v_tiles_dst, (const uint8_t *) args->v_src, args->v_d_src,
                                   total_rows, (uint32_t) args->n_col_tiles, start, end);
    } else {
        hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, Q35_ATTN_D_HEAD,
                                     args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_v_interleave_thread_q8(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_interleave_thread_impl(th, n, i, data, true);
}

static void fa_v_interleave_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_v_interleave_thread_impl(th, n, i, data, false);
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  uint32_t                kv_rows,
                                  size_t                  src_stride,
                                  void *                  v_src,
                                  const __fp16 *          v_d_src,
                                  void *                  v_tiles_dst,
                                  size_t                  n_col_tiles,
                                  uint32_t                kv_start,
                                  size_t                  buf_idx) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && kv_rows >= factx->n_hvx * 2) {
        n = factx->n_hvx;
    }
    uint32_t rows_per_t = hex_align_up((n == 1) ? kv_rows : fastdiv(kv_rows + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    fa_v_int_args_t args = { factx, kv_rows, src_stride, v_src, v_d_src, v_tiles_dst, n_col_tiles, kv_start, rows_per_t, buf_idx };
    q35_spmd_run(factx->ctx, factx->v_interleave_fn, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                q_start;
    size_t                  n_rows_g;
    size_t                  rows_per_t;
    size_t                  n_rows_q;
} fa_q_load_args_t;

static void fa_q_load_thread(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = Q35_ATTN_GQA_RATIO;
    const size_t DK       = Q35_ATTN_D_HEAD;

    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    {
        const struct fastdiv_values * div_n = &factx->ctx->n_hvx_divs[n];

        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t d_tile_bytes  = factx->d_tile_bytes;

        const size_t l_bytes_per_t = hex_align_up(fastdiv(col_vec_bytes, div_n), 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        if (l_start < col_vec_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
            hvx_splat_f32_a((char *) factx->vtcm_m_vec + l_start, HTP_FA_M_INITIAL_VAL, (l_end - l_start) / sizeof(float));
        }

        const size_t d_bytes_per_t = hex_align_up(fastdiv(d_tile_bytes, div_n), 128);
        const size_t d_start       = i * d_bytes_per_t;
        const size_t d_end         = hex_smin(d_start + d_bytes_per_t, d_tile_bytes);
        if (d_start < d_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_d_tiles[0] + d_start, 0, d_end - d_start);
        }
    }

    if (start < factx->g_br) {
        const size_t       g_rows_end = hex_smin(end, n_rows_g);
        const HVX_Vector   vzero      = Q6_V_vzero();
        for (size_t r = start; r < end; r += 2u) {
            const size_t r0       = r >> 5;
            const size_t r1_half  = (r & 31u) >> 1;
            __fp16 *     out_base = factx->vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            if (r >= g_rows_end) {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    HVX_Vector * pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]           = vzero;
                    pv_out0[16]          = vzero;
                }
                continue;
            }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (factx->vtcm_q_dma + r * DK);
            if (r + 1u < g_rows_end) {
                const HVX_Vector * pv_in1 = pv_in0 + 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const HVX_VectorPair vp      = Q6_W_vshuff_VVR(pv_in1[d], pv_in0[d], -2);
                    HVX_Vector *         pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]                   = Q6_V_lo_W(vp);
                    pv_out0[16]                  = Q6_V_hi_W(vp);
                }
            } else {
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const HVX_VectorPair vp      = Q6_W_vshuff_VVR(vzero, pv_in0[d], -2);
                    HVX_Vector *         pv_out0 = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2u)) + r1_half;
                    pv_out0[0]                   = Q6_V_lo_W(vp);
                    pv_out0[16]                  = Q6_V_hi_W(vp);
                }
            }
        }
    }

    {
        const struct fastdiv_values * div_n = &factx->ctx->n_hvx_divs[n];
        const size_t o_tile_bytes  = factx->o_tile_bytes;
        const size_t o_bytes_per_t = hex_align_up(fastdiv(o_tile_bytes, div_n), 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_tile_bytes);
        if (o_start < o_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_tiles[0] + o_start, 0, o_end - o_start);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_q_load(struct hmx_fa_context * factx, uint32_t q_start, size_t n_rows_g) {
    uint32_t n = 1;
    if (factx->n_hvx > 1 && n_rows_g >= (size_t) (factx->n_hvx * 2)) {
        n = factx->n_hvx;
    }
    size_t rows_per_t = hex_align_up((n == 1) ? (size_t) factx->g_br : fastdiv(factx->g_br + n - 1, &factx->ctx->n_hvx_divs[n]), 2);
    const uint32_t n_rows_q = hex_smin(factx->Br, factx->neq1 - q_start);
    fa_q_load_args_t args;
    args.factx      = factx;
    args.q_start    = q_start;
    args.n_rows_g   = n_rows_g;
    args.rows_per_t = rows_per_t;
    args.n_rows_q   = n_rows_q;
    q35_spmd_run(factx->ctx, fa_q_load_thread, &args, n);
}

typedef struct {
    struct hmx_fa_context * factx;
    __fp16 *                vtcm_dst;
    const __fp16 *          o_tile_src;
    uint32_t                q_start;
    uint32_t                n_rows_q;
    uint32_t                toks_per_t;
    size_t                  o_stride;
} fa_o_store_args_t;

static __attribute__((noinline)) void fa_o_norm_unpack_tile_f16(
        __fp16 * restrict       vtcm_dst,
        const __fp16 * restrict tile_r0,
        const uint32_t *        inv_pairs,
        size_t                  o_stride,
        size_t                  r_begin,
        size_t                  r_end) {
    const size_t DV = Q35_ATTN_D_HEAD;

    #pragma clang loop unroll(disable)
    for (size_t r = r_begin; r < r_end; r += 2u) {
        const size_t     r1_half = (r & 31u) >> 1;
        const uint32_t   inv01   = inv_pairs[r1_half];
        const HVX_Vector v_inv0  = Q6_Vh_vsplat_R(inv01 & 0xFFFFu);
        const HVX_Vector v_inv1  = Q6_Vh_vsplat_R(inv01 >> 16);
        __fp16 *         out0    = vtcm_dst + r * DV;
        __fp16 *         out1    = out0 + DV;

        #pragma unroll(4)
        for (uint32_t d = 0u; d < DV / 32u; d += 2u) {
            const HVX_Vector *   in_tile0 = (const HVX_Vector *) (tile_r0 + (size_t) d * o_stride);
            const HVX_Vector *   in_tile1 = (const HVX_Vector *) (tile_r0 + (size_t) (d + 1u) * o_stride);
            const HVX_VectorPair vp       = Q6_W_vdeal_VVR(in_tile1[r1_half], in_tile0[r1_half], -2);
            hvx_vmem(out0 + d * 32u)      = fa_mul_f16_f16(Q6_V_lo_W(vp), v_inv0);
            hvx_vmem(out1 + d * 32u)      = fa_mul_f16_f16(Q6_V_hi_W(vp), v_inv1);
        }
    }
}

static void fa_o_store_thread_f16(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t   G           = Q35_ATTN_GQA_RATIO;
    const uint32_t q_tok_start = i * args->toks_per_t;
    const uint32_t q_tok_end   = (uint32_t) hex_smin(q_tok_start + args->toks_per_t, args->n_rows_q);

    if (q_tok_start >= q_tok_end) {
        return;
    }

    const size_t start = (size_t) q_tok_start * G;
    const size_t end   = (size_t) q_tok_end * G;

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    uint32_t inv_pairs[32] __attribute__((aligned(128)));
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    for (size_t r = start; r < end; ) {
        const size_t     r0      = r >> 5;
        const size_t     r_t_end = hex_smin((r0 + 1u) << 5, end);
        const HVX_Vector l_lo    = factx->vtcm_l_vec[2u * r0 + 0u];
        const HVX_Vector l_hi    = factx->vtcm_l_vec[2u * r0 + 1u];
        const HVX_Vector     l_32   = Q6_V_vmux_QVV(q_lo16, l_lo, Q6_V_vror_VR(l_hi, 64));
        const HVX_VectorPred q_pos  = Q6_Q_vcmp_gt_VsfVsf(l_32, Q6_V_vzero());
        const HVX_Vector     inv_sf = Q6_V_vmux_QVV(q_pos, hvx_vec_inverse_f32(l_32), Q6_V_vzero());
        *(HVX_Vector *) inv_pairs = hvx_vec_f32_to_f16(inv_sf, inv_sf);
        fa_o_norm_unpack_tile_f16(args->vtcm_dst, args->o_tile_src + r0 * HMX_FP16_TILE_N_ELMS,
                                  inv_pairs, args->o_stride, r, r_t_end);
        r = r_t_end;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_o_store(struct hmx_fa_context * factx,
                             dma_queue *             dma_q,
                             const __fp16 *          o_tile_src,
                             __fp16 *                vtcm_dst,
                             uint32_t                q_start,
                             uint32_t                kv_head,
                             uint32_t                n_rows_q,
                             size_t                  n_row_tiles_g_br) {
    uint32_t n = 1u;
    if (factx->n_hvx > 1u && n_rows_q >= 2u) {
        n = (uint32_t) hex_smin(factx->n_hvx, n_rows_q);
    }
    const uint32_t toks_per_t = (n == 1u) ? n_rows_q : fastdiv(n_rows_q + n - 1u, &factx->ctx->n_hvx_divs[n]);
    fa_o_store_args_t args = {
        factx, vtcm_dst, o_tile_src, q_start, n_rows_q, toks_per_t,
        n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS
    };
    q35_spmd_run(factx->ctx, fa_o_store_thread_f16, &args, n);

    const uint32_t   dst_nb1   = Q35_ATTN_D_HEAD * (uint32_t) sizeof(__fp16);
    const uint32_t   dst_nb2   = Q35_ATTN_Q_DIM * (uint32_t) sizeof(__fp16);
    const size_t     tok_bytes = Q35_ATTN_GQA_RATIO * dst_nb1;
    const dma_addr_t dst_tok   = factx->dst_addr + (uint64_t) (kv_head * Q35_ATTN_GQA_RATIO) * dst_nb1 +
                                 (uint64_t) q_start * dst_nb2;
    dma_queue_push(dma_q, dma_make_data(dst_tok, vtcm_dst), dst_nb2, tok_bytes, tok_bytes, n_rows_q);
}

typedef struct {
    struct hmx_fa_context * factx;
    size_t                  buf_idx;
    size_t                  kv_rows;
    size_t                  n_rows_g;
    size_t                  n_row_tiles;
    uint32_t                Bc;
    uint32_t                q_start;
    const __fp16 *          mask_vtcm;
    size_t                  mask_vtcm_row_stride;
    const uint32_t *        tile_cmask;
} fa_softmax_args_t;

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_s_max(
        const __fp16 * restrict s_ld_base,
        const __fp16 * restrict mask_row,
        HVX_Vector * restrict   rb0,
        HVX_Vector * restrict   rb1,
        HVX_Vector * restrict   rb2,
        HVX_Vector * restrict   rb3,
        uint32_t                r1_half,
        size_t                  kv_rows,
        uint32_t                cmask) {
    const HVX_Vector v_neg_inf   = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);
    HVX_Vector       vmax0       = v_neg_inf;
    HVX_Vector       vmax1       = v_neg_inf;
    HVX_Vector       vmax2       = v_neg_inf;
    HVX_Vector       vmax3       = v_neg_inf;

    #pragma clang loop unroll(disable)
    for (size_t c = 0u; c < kv_rows; c += 64u) {
        const size_t ci = c >> 6;
        if (((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1_half;
        const HVX_Vector * pv_in1   = pv_in0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vdeal_VVR(pv_in1[0], pv_in0[0], -2);
        const HVX_VectorPair vp23 = Q6_W_vdeal_VVR(pv_in1[1], pv_in0[1], -2);

        const uint32_t   rem_bytes = (uint32_t) hex_smin(kv_rows - c, 64u) * (uint32_t) sizeof(__fp16);
        const HVX_Vector v_mask    = *(const HVX_Vector *) (mask_row + c);
        HVX_VectorPred   q_keep    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask, v_threshold), Q6_Q_vsetq2_R(rem_bytes));

        const HVX_Vector s0 = Q6_V_vmux_QVV(q_keep, Q6_V_lo_W(vp01), v_neg_inf);
        const HVX_Vector s1 = Q6_V_vmux_QVV(q_keep, Q6_V_hi_W(vp01), v_neg_inf);
        const HVX_Vector s2 = Q6_V_vmux_QVV(q_keep, Q6_V_lo_W(vp23), v_neg_inf);
        const HVX_Vector s3 = Q6_V_vmux_QVV(q_keep, Q6_V_hi_W(vp23), v_neg_inf);

        rb0[ci] = s0;
        rb1[ci] = s1;
        rb2[ci] = s2;
        rb3[ci] = s3;

        vmax0 = Q6_Vhf_vmax_VhfVhf(vmax0, s0);
        vmax1 = Q6_Vhf_vmax_VhfVhf(vmax1, s1);
        vmax2 = Q6_Vhf_vmax_VhfVhf(vmax2, s2);
        vmax3 = Q6_Vhf_vmax_VhfVhf(vmax3, s3);
    }

    // 4-way FP16 max reduction: halfwords 0..3 hold row maxima 0..3.
    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vmax1, vmax0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vmax3, vmax2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));
    return m4;
}

static __attribute__((noinline)) HVX_Vector fa_softmax_quad_exp_sum(
        const HVX_Vector * restrict rb0,
        const HVX_Vector * restrict rb1,
        const HVX_Vector * restrict rb2,
        const HVX_Vector * restrict rb3,
        __fp16 * restrict           p_st_base,
        uint32_t                    r1_half,
        size_t                      kv_rows,
        uint32_t                    cmask,
        HVX_Vector                  m4_new_hf) {
    const HVX_Vector vm0 = hvx_vec_repl_f16(m4_new_hf);
    const HVX_Vector vm1 = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 2));
    const HVX_Vector vm2 = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 4));
    const HVX_Vector vm3 = hvx_vec_repl_f16(Q6_V_vror_VR(m4_new_hf, 6));

    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();
    HVX_Vector sum2 = Q6_V_vzero();
    HVX_Vector sum3 = Q6_V_vzero();

    #pragma clang loop unroll(disable)
    for (size_t c = 0u; c < kv_rows; c += 64u) {
        const size_t ci = c >> 6;
        if (((cmask >> (ci * 2u)) & 3u) == 0u) {
            continue;
        }
        const HVX_Vector p0 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb0[ci], vm0)));
        const HVX_Vector p1 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb1[ci], vm1)));
        const HVX_Vector p2 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb2[ci], vm2)));
        const HVX_Vector p3 = hvx_vec_exp2_neg_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(rb3[ci], vm3)));

        __fp16 *     out_dtile = p_st_base + ci * HMX_FP16_TILE_N_ELMS * 2u;
        HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1_half;
        HVX_Vector * pv_out1   = pv_out0 + 16;

        const HVX_VectorPair vp01 = Q6_W_vshuff_VVR(p1, p0, -2);
        const HVX_VectorPair vp23 = Q6_W_vshuff_VVR(p3, p2, -2);
        pv_out0[0]                = Q6_V_lo_W(vp01);
        pv_out1[0]                = Q6_V_hi_W(vp01);
        pv_out0[1]                = Q6_V_lo_W(vp23);
        pv_out1[1]                = Q6_V_hi_W(vp23);

        const HVX_Vector     v_one = Q6_Vh_vsplat_R(0x3c00);
        const HVX_VectorPair sp0   = Q6_Wqf32_vmpy_VhfVhf(p0, v_one);
        const HVX_VectorPair sp1   = Q6_Wqf32_vmpy_VhfVhf(p1, v_one);
        const HVX_VectorPair sp2   = Q6_Wqf32_vmpy_VhfVhf(p2, v_one);
        const HVX_VectorPair sp3   = Q6_Wqf32_vmpy_VhfVhf(p3, v_one);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)));
        sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)));
        sum3 = Q6_Vqf32_vadd_Vqf32Vqf32(sum3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)));
    }

    HVX_Vector_x4 sums = {
        .v = {
            Q6_Vsf_equals_Vqf32(sum0),
            Q6_Vsf_equals_Vqf32(sum1),
            Q6_Vsf_equals_Vqf32(sum2),
            Q6_Vsf_equals_Vqf32(sum3),
        }
    };
    return hvx_vec_reduce_sum_f32x4(sums);
}

static __attribute__((noinline)) void fa_softmax_write_d_identity_half(
        __fp16 * restrict d_tiles_out,
        size_t            h_idx,
        size_t            n_row_tiles) {
    const size_t r0 = h_idx >> 1;
    if (r0 >= n_row_tiles) {
        return;
    }
    const HVX_Vector     v_base    = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_Vector     v_offsets = (h_idx & 1u) ? Q6_V_vror_VR(v_base, 32) : v_base;
    const HVX_VectorPred q_16_m    = Q6_Q_vsetq_R(16 * sizeof(__fp16));
    const HVX_Vector     v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    Q6_vscatter_QRMVhV(q_16_m, (size_t) (d_tiles_out + r0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, v_one_f16);
}

static __attribute__((noinline)) void fa_softmax_update_mld_half(
        HVX_Vector * restrict       vtcm_m_vec,
        HVX_Vector * restrict       vtcm_l_vec,
        __fp16 * restrict           d_tiles_out,
        const uint16_t * restrict   m_new_l1,
        const float * restrict      rsum_l1,
        size_t                      h_idx,
        size_t                      n_row_tiles) {
    const size_t         r0              = h_idx >> 1;
    const HVX_Vector     m_prev_v        = vtcm_m_vec[h_idx];
    const HVX_Vector     rowmax_acc_v    = *(const HVX_Vector *) m_new_l1;
    const HVX_VectorPair rowmax_acc_pair = hvx_vec_f16_to_f32(rowmax_acc_v);
    const HVX_Vector     v_m_curr        = Q6_Vsf_vmax_VsfVsf(m_prev_v, Q6_V_lo_W(rowmax_acc_pair));
    const HVX_Vector     v_m_diff        = HVX_OP_SUB_F32(m_prev_v, v_m_curr);
    const HVX_Vector     exp_m_diff_f16  = hvx_vec_exp2_neg_f16(hvx_vec_f32_to_f16(v_m_diff, v_m_diff));
    const HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
    const HVX_Vector     l_prev_v        = vtcm_l_vec[h_idx];
    const HVX_Vector     v_l_curr        = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v, Q6_V_lo_W(exp_m_diff_pair)), *(const HVX_Vector *) rsum_l1);

    vtcm_m_vec[h_idx] = v_m_curr;
    vtcm_l_vec[h_idx] = v_l_curr;

    if (r0 < n_row_tiles) {
        const HVX_Vector     v_base    = *(const HVX_Vector *) d_tile_scatter_offsets;
        const HVX_Vector     v_offsets = (h_idx & 1u) ? Q6_V_vror_VR(v_base, 32) : v_base;
        const HVX_VectorPred q_16_m    = Q6_Q_vsetq_R(16 * sizeof(__fp16));
        Q6_vscatter_QRMVhV(q_16_m, (size_t) (d_tiles_out + r0 * HMX_FP16_TILE_N_ELMS), HMX_FP16_TILE_SIZE - 1, v_offsets, exp_m_diff_f16);
    }
}

static void fa_softmax_thread_mask_broadcast_gn(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g     = args->n_rows_g;
    const size_t kv_rows      = args->kv_rows;
    const size_t Bc           = args->Bc;
    const size_t G            = Q35_ATTN_GQA_RATIO;
    const size_t n_half_tiles = hmx_ceil_div(n_rows_g, 16);

    if (i >= n_half_tiles) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + i * 16));

    HVX_Vector   rb_l1[4][4] __attribute__((aligned(128)));
    const bool   use_l1    = (Bc <= 256u);
    const size_t rb_stride = factx->row_buf_stride;
    HVX_Vector * rb_vtcm   = factx->vtcm_row_bufs + (size_t) i * 4u * rb_stride;
    HVX_Vector * rb0       = use_l1 ? rb_l1[0] : (rb_vtcm + 0u * rb_stride);
    HVX_Vector * rb1       = use_l1 ? rb_l1[1] : (rb_vtcm + 1u * rb_stride);
    HVX_Vector * rb2       = use_l1 ? rb_l1[2] : (rb_vtcm + 2u * rb_stride);
    HVX_Vector * rb3       = use_l1 ? rb_l1[3] : (rb_vtcm + 3u * rb_stride);

    const uint32_t * tile_cmask  = args->tile_cmask;
    const size_t     n_col_tiles = (kv_rows + 31u) >> 5;
    const uint32_t   full_mask   = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    __fp16 * const   d_tiles_out = factx->vtcm_d_tiles[args->buf_idx];

    uint16_t m_new_l1[64] __attribute__((aligned(128)));
    float    rsum_l1[32]  __attribute__((aligned(128)));

    // Zig-zag 16-row half-tile assignment balances both tail remainder and causal triangle skew
    for (size_t g = 0u; g * n < n_half_tiles; ++g) {
        const size_t slot  = (g & 1u) ? (n - 1u - i) : i;
        const size_t h_idx = g * n + slot;
        if (h_idx >= n_half_tiles) {
            continue;
        }
        const size_t   r0    = h_idx >> 1;
        const uint32_t cmask = (tile_cmask && r0 < args->n_row_tiles) ? (tile_cmask[r0] & full_mask) : full_mask;

        if (cmask == 0u) {
            fa_softmax_write_d_identity_half(d_tiles_out, h_idx, args->n_row_tiles);
            continue;
        }

        const HVX_Vector v_m_prev = hvx_vec_f32_to_f16(factx->vtcm_m_vec[h_idx], factx->vtcm_m_vec[h_idx]);
        *(HVX_Vector *) m_new_l1  = Q6_Vh_vsplat_R(0xfbff);
        *(HVX_Vector *) rsum_l1   = Q6_V_vzero();

        const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
        __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

        for (uint32_t r_off = 0u; r_off < 16u; r_off += 4u) {
            const uint32_t r = (uint32_t) (h_idx * 16u) + r_off;
            if (r >= n_rows_g) {
                break;
            }

            const uint32_t r1_half  = (r & 31u) >> 1;
            const __fp16 * mask_row = args->mask_vtcm + (r >> 2) * args->mask_vtcm_row_stride;

            const HVX_Vector m4_s_hf   = fa_softmax_quad_s_max(s_ld_base, mask_row, rb0, rb1, rb2, rb3, r1_half, kv_rows, cmask);
            const HVX_Vector m4_prev   = Q6_V_vror_VR(v_m_prev, r_off * 2u);
            const HVX_Vector m4_new_hf = Q6_Vhf_vmax_VhfVhf(m4_prev, m4_s_hf);

            const uint32_t       m_off = r_off * (uint32_t) sizeof(uint16_t);
            const HVX_VectorPred q_m   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(m_off)), Q6_Q_vsetq2_R(m_off + 8u));
            Q6_vmem_QRIV(q_m, m_new_l1, Q6_V_vlalign_VVR(m4_new_hf, m4_new_hf, m_off));

            const HVX_Vector     rsum4_sf = fa_softmax_quad_exp_sum(rb0, rb1, rb2, rb3, p_st_base, r1_half, kv_rows, cmask, m4_new_hf);
            const uint32_t       rsum_off = r_off * (uint32_t) sizeof(float);
            const HVX_VectorPred q_rsum   = Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vsetq_R(rsum_off)), Q6_Q_vsetq2_R(rsum_off + 16u));
            Q6_vmem_QRIV(q_rsum, rsum_l1, Q6_V_vlalign_VVR(rsum4_sf, rsum4_sf, rsum_off));
        }

        fa_softmax_update_mld_half(factx->vtcm_m_vec, factx->vtcm_l_vec, d_tiles_out, m_new_l1, rsum_l1, h_idx, args->n_row_tiles);
    }
    hvx_gather_sync(d_tiles_out);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + i * 16));
}

static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx, fa_softmax_args_t * sargs) {
    const size_t n_half_tiles = hmx_ceil_div(sargs->n_rows_g, 16);

    uint32_t n_use = 1;
    if (factx->n_hvx > 1 && n_half_tiles >= 2) {
        n_use = (uint32_t) hex_smin((size_t) factx->n_hvx, n_half_tiles);
    }
    q35_spmd_run(factx->ctx, fa_softmax_thread_mask_broadcast_gn, sargs, n_use);
}

typedef struct {
    const __fp16 *   q_tiles;
    const __fp16 *   k_tiles;
    __fp16 *         s_tiles;
    const uint32_t * tile_cmask;
    size_t           n_row_tiles;
    size_t           n_col_tiles;
    size_t           n_dot_tiles;
    size_t           n_tiles_per_bc;
    uint8_t *        hmx_scales;
} hmx_fa_qk_job_t;

static void hmx_fa_qk_dot_worker(const htp_thread_t * th, void * data) {
    (void) th;
    hmx_fa_qk_job_t * job            = (hmx_fa_qk_job_t *) data;
    const size_t      n_row_tiles    = job->n_row_tiles;
    const size_t      n_col_tiles    = job->n_col_tiles;
    const size_t      n_dot_tiles    = job->n_dot_tiles;
    const size_t      n_tiles_per_bc = job->n_tiles_per_bc;
    const __fp16 * restrict q_tiles  = job->q_tiles;
    const __fp16 * restrict k_tiles  = job->k_tiles;
    __fp16 * restrict s_tiles        = job->s_tiles;
    const uint32_t *  tile_cmask     = job->tile_cmask;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t   dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t dot_range  = (uint32_t) (n_dot_tiles * HMX_FP16_TILE_SIZE - 1u);
    const uint32_t full_mask  = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const uint32_t cmask = tile_cmask ? (tile_cmask[r] & full_mask) : full_mask;
        if (cmask == 0u) {
            continue;
        }
        const __fp16 * row_tiles = q_tiles + r * dot_stride;
        const __fp16 * col_tiles = k_tiles;
        __fp16 *       out_tile  = s_tiles + r * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

        if (cmask == full_mask) {
            for (size_t c = 0; c < n_col_tiles; ++c) {
                asm volatile(
                    HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                    HMX_STORE_AFTER_F16("%3", "%4")
                    :
                    : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
                    : "memory"
                );
                col_tiles += dot_stride;
                out_tile  += HMX_FP16_TILE_N_ELMS;
            }
        } else {
            for (size_t c = 0; c < n_col_tiles; ++c) {
                if (cmask & (1u << c)) {
                    asm volatile(
                        HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
                        HMX_STORE_AFTER_F16("%3", "%4")
                        :
                        : "r"(dot_range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
                        : "memory"
                    );
                }
                col_tiles += dot_stride;
                out_tile  += HMX_FP16_TILE_N_ELMS;
            }
        }
    }
}

static inline void hmx_fa_o_update_tile_deep(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        HMX_LOAD_MPY_DEEP_F16("%4", "%5", "%3")
        HMX_STORE_AFTER_F16("%6", "%7")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc),
          "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
          "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_masked(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask
) {
    if ((cmask & (cmask + 1u)) == 0u) {
        const uint32_t n_prefix = 32u - (uint32_t) __builtin_clz(cmask);
        hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_prefix * HMX_FP16_TILE_SIZE - 1u);
        return;
    }
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

typedef struct {
    __fp16 *         o_curr;
    const __fp16 *   o_prev;
    const __fp16 *   p_tiles;
    const __fp16 *   v_tiles;
    const __fp16 *   d_tiles;
    uint8_t *        hmx_scales;
    const uint32_t * tile_cmask;
    size_t           n_row_tiles;
    size_t           n_col_tiles;
    size_t           n_row_tiles_g_br;
    size_t           n_tiles_per_bc;
} hmx_fa_o_update_job_t;

static void hmx_fa_o_update_worker(const htp_thread_t * th, void * data) {
    (void) th;
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = Q35_ATTN_D_HEAD >> 5;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    const uint32_t *        tile_cmask       = job->tile_cmask;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t   o_stride  = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    const size_t   v_stride  = n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    const uint32_t full_mask = (n_col_tiles < 32u) ? ((1u << n_col_tiles) - 1u) : ~0u;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const uint32_t cmask      = tile_cmask ? (tile_cmask[r] & full_mask) : full_mask;
        const __fp16 * d_diag     = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * p_tile_in  = p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc       = o_prev + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * v_tile_in  = v_tiles;
        __fp16 *       o_tile_out = o_curr + r * HMX_FP16_TILE_N_ELMS;

        if (cmask == full_mask) {
            const uint32_t pv_range = (uint32_t) (n_col_tiles * HMX_FP16_TILE_SIZE - 1u);
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, pv_range);
                o_rc       += o_stride;
                v_tile_in  += v_stride;
                o_tile_out += o_stride;
            }
        } else if (cmask == 0u) {
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_norm_tile(d_diag, o_rc, o_tile_out);
                o_rc       += o_stride;
                o_tile_out += o_stride;
            }
        } else {
            for (size_t c = 0; c < DV_tiles; ++c) {
                hmx_fa_o_update_tile_masked(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_col_tiles, cmask);
                o_rc       += o_stride;
                v_tile_in  += v_stride;
                o_tile_out += o_stride;
            }
        }
    }
}

static inline void fa_push_kv_block(
        dma_queue *             dma_q,
        uint64_t                k_addr,
        uint64_t                v_addr,
        uint64_t                kd_addr,
        uint64_t                vd_addr,
        uint32_t                kv_slot_nb,
        uint32_t                kv_head_nb,
        uint32_t                kvd_slot_nb,
        uint32_t                kvd_head_nb,
        uint32_t                start_row,
        uint32_t                n_rows,
        size_t                  kv_row_bytes,
        uint32_t                kv_head,
        size_t                  buf_idx,
        struct hmx_fa_context * factx) {
    const dma_addr_t k_src = k_addr + (uint64_t) start_row * kv_slot_nb + (uint64_t) kv_head * kv_head_nb;
    const dma_addr_t v_src = v_addr + (uint64_t) start_row * kv_slot_nb + (uint64_t) kv_head * kv_head_nb;
    if (factx->kv_is_q8) {
        const size_t     kvd_row_bytes = 8u * sizeof(__fp16);
        const dma_addr_t kd_src        = kd_addr + (uint64_t) start_row * kvd_slot_nb + (uint64_t) kv_head * kvd_head_nb;
        const dma_addr_t vd_src        = vd_addr + (uint64_t) start_row * kvd_slot_nb + (uint64_t) kv_head * kvd_head_nb;
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_q8[buf_idx], k_src),  kv_row_bytes,  kv_slot_nb,  kv_row_bytes,  n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_d[buf_idx],  kd_src), kvd_row_bytes, kvd_slot_nb, kvd_row_bytes, n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_q8[buf_idx], v_src),  kv_row_bytes,  kv_slot_nb,  kv_row_bytes,  n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_d[buf_idx],  vd_src), kvd_row_bytes, kvd_slot_nb, kvd_row_bytes, n_rows);
    } else {
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_k_fp16[buf_idx], k_src), kv_row_bytes, kv_slot_nb, kv_row_bytes, n_rows);
        dma_queue_push(dma_q, dma_make_data(factx->vtcm_v_fp16[buf_idx], v_src), kv_row_bytes, kv_slot_nb, kv_row_bytes, n_rows);
    }
}

static inline void fa_prefetch_block(
        dma_queue * dma_q,
        uint64_t    k_addr,
        uint64_t    v_addr,
        uint64_t    kd_addr,
        uint64_t    vd_addr,
        uint64_t    mask_addr,
        uint32_t    kv_slot_nb,
        uint32_t    kv_head_nb,
        uint32_t    kvd_slot_nb,
        uint32_t    kvd_head_nb,
        uint32_t    mask_nb1,
        uint32_t    b,
        size_t      Bc,
        size_t      row_bytes,
        uint32_t    kv_head,
        uint32_t    q_start,
        size_t      m_line_bytes,
        size_t      n_rows_q,
        size_t      nek1,
        size_t      prefetch_buf,
        struct hmx_fa_context * factx) {
    const uint32_t prefetch_start = b * Bc;
    const uint32_t prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                     prefetch_start, prefetch_rows, row_bytes, kv_head, prefetch_buf, factx);
    const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) prefetch_start * sizeof(__fp16);
    dma_cache_fa_push(dma_q, factx->m_cache, ms_src, m_line_bytes, mask_nb1, prefetch_rows * sizeof(__fp16), n_rows_q);
}

int q35_stage_attn_fa_prefill(
        struct htp_context * ctx,
        uint64_t             q_addr,
        uint64_t             k_addr,
        uint64_t             v_addr,
        uint64_t             kd_addr,
        uint64_t             vd_addr,
        uint64_t             mask_addr,
        uint64_t             dst_addr,
        uint32_t             n_q,
        uint32_t             n_kv_padded,
        uint32_t             kv_slot_nb,
        uint32_t             kv_head_nb,
        uint32_t             kvd_slot_nb,
        uint32_t             kvd_head_nb,
        bool                 kv_is_q8,
        float                scale) {
    if (!ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }
#if __HVX_ARCH__ <= 79
    if (((q_addr | k_addr | v_addr | kd_addr | vd_addr | mask_addr | dst_addr) >> 32) != 0u) {
        return HTP_STATUS_NO_SUPPORT;
    }
#endif
    if (n_q == 0u) {
        return HTP_STATUS_OK;
    }

    uint32_t Br = 0u, Bc = 0u, n_kv_blocks = 0u, n_hvx = 1u;
    bool pipeline = false;
    if (fa_select_tiling(n_q, n_kv_padded, ctx->n_hvx, ctx->vtcm_size, kv_is_q8,
                         &Br, &Bc, &n_kv_blocks, &n_hvx, &pipeline) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t DK   = Q35_ATTN_D_HEAD;
    const uint32_t DV   = Q35_ATTN_D_HEAD;
    const uint32_t G    = Q35_ATTN_GQA_RATIO;
    const uint32_t g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);

    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, G, DK, DV, Br, Bc, n_hvx, pipeline, kv_is_q8);
    if (L.total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (!ctx->ddr_spad_base || ctx->ddr_spad_size < sizeof(struct hmx_fa_ddr_spad)) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    struct hmx_fa_ddr_spad * ddr = (struct hmx_fa_ddr_spad *) ctx->ddr_spad_base;

    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.ctx                 = ctx;
    factx.pipeline            = pipeline;
    factx.kv_is_q8            = kv_is_q8;
    factx.n_hvx               = n_hvx;
    factx.n_kv                = n_kv_padded;
    factx.n_kv_blocks         = n_kv_blocks;
    factx.neq1                = n_q;
    factx.Br                  = Br;
    factx.Bc                  = Bc;
    factx.g_br                = g_br;
    factx.dst_addr            = dst_addr;

    uint8_t * const base      = ctx->vtcm_base;
    factx.vtcm_q_dma          = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_dma);
    factx.vtcm_q_tiles        = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_tiles);
    factx.vtcm_o_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[0]);
    factx.vtcm_o_tiles[1]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[1]);
    factx.vtcm_k_fp16[0]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_fp16[0], !kv_is_q8);
    factx.vtcm_k_fp16[1]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_fp16[1], !kv_is_q8);
    factx.vtcm_v_fp16[0]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_fp16[0], !kv_is_q8);
    factx.vtcm_v_fp16[1]      = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_fp16[1], !kv_is_q8);
    factx.vtcm_k_q8[0]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_q8[0], kv_is_q8);
    factx.vtcm_k_q8[1]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_k_q8[1], kv_is_q8);
    factx.vtcm_v_q8[0]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_q8[0], kv_is_q8);
    factx.vtcm_v_q8[1]        = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_v_q8[1], kv_is_q8);
    factx.vtcm_k_d[0]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_k_d[0],  kv_is_q8);
    factx.vtcm_k_d[1]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_k_d[1],  kv_is_q8);
    factx.vtcm_v_d[0]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_v_d[0],  kv_is_q8);
    factx.vtcm_v_d[1]         = VTCM_LAYOUT_PTR_OPTIONAL(__fp16,  base, L.off_v_d[1],  kv_is_q8);
    factx.vtcm_k_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_tiles[0]);
    factx.vtcm_k_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_tiles[1], pipeline);
    factx.vtcm_v_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_tiles[0]);
    factx.vtcm_v_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_tiles[1], pipeline);
    factx.vtcm_s_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_s_tiles[0]);
    factx.vtcm_s_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_s_tiles[1], pipeline);
    factx.vtcm_p_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_p_tiles[0]);
    factx.vtcm_p_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_p_tiles[1], pipeline);
    factx.vtcm_d_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_tiles[0]);
    factx.vtcm_d_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[1], pipeline);
    factx.vtcm_m_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_m_vec);
    factx.vtcm_l_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_l_vec);
    factx.vtcm_row_bufs       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_row_bufs);
    factx.row_buf_stride      = L.row_buf_stride;
    factx.vtcm_hmx_scales_id  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_id);
    factx.vtcm_hmx_scales_qk  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_qk);
    factx.vtcm_mask_buf       = VTCM_LAYOUT_PTR(__fp16, base, L.off_mask_buf);
    factx.mask_buf_row_stride = L.mask_buf_row_stride;
    factx.q_tile_bytes        = L.q_tile_bytes;
    factx.k_tile_bytes        = L.k_tile_bytes;
    factx.o_tile_bytes        = L.o_tile_bytes;
    factx.col_vec_bytes       = L.col_vec_bytes;
    factx.d_tile_bytes        = L.d_tile_bytes;
    factx.group_b_bytes       = L.group_b_bytes;
    factx.m_cache             = &ctx->dma_cache_fa[0];
    factx.k_interleave_fn     = kv_is_q8 ? fa_k_interleave_thread_q8 : fa_k_interleave_thread_f16;
    factx.v_interleave_fn     = kv_is_q8 ? fa_v_interleave_thread_q8 : fa_v_interleave_thread_f16;

    dma_cache_fa_init(factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);

    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00));
    {
        const HVX_Vector v_sc_f32 = hvx_vec_splat_f32(scale * 1.44269504088896340736f);
        const HVX_Vector v_sc_f16 = hvx_vec_f32_to_f16(v_sc_f32, v_sc_f32);
        hmx_init_column_scales(factx.vtcm_hmx_scales_qk, Q6_V_vand_VV(v_sc_f16, Q6_V_vsplat_R(0x0000FFFF)));
    }

    dma_queue * const dma_q          = ctx->dma[0];
    hmx_queue_t       hmx_q          = ctx->hmx_queue;

    const size_t   m_line_bytes     = L.m_line_bytes;
    const size_t   n_row_tiles_g_br = g_br >> 5;
    const size_t   n_tiles_per_bc   = Bc >> 5;
    const size_t   kv_row_bytes     = kv_is_q8 ? (size_t) DK : (DK * sizeof(__fp16));
    const size_t   q_head_nb        = DK * sizeof(__fp16);
    const size_t   q_tok_nb         = Q35_ATTN_Q_DIM * sizeof(__fp16);
    const size_t   q_row_bytes      = G * DK * sizeof(__fp16);
    const uint32_t mask_nb1         = n_kv_padded * (uint32_t) sizeof(__fp16);

    hmx_fa_qk_job_t       qk_job;
    hmx_fa_o_update_job_t ou_job;

    for (uint32_t q_start = 0u; q_start < n_q; q_start += Br) {
        const uint32_t n_rows_q    = hex_smin(Br, n_q - q_start);
        const size_t   n_rows_g    = n_rows_q * G;
        const size_t   g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
        const size_t   n_row_tiles = g_br_actual >> 5;

        uint16_t * active_blocks = ddr->active_blocks;
        uint32_t n_active_blocks = fa_scan_active_blocks(
            ctx, dma_q, factx.n_hvx, mask_addr, mask_nb1, q_start, n_rows_q, (uint32_t) n_row_tiles,
            n_kv_padded, Bc, n_kv_blocks, factx.vtcm_k_tiles[0], factx.group_b_bytes,
            active_blocks, ddr->tile_mask);
        const uint32_t b0       = (n_active_blocks > 0u) ? active_blocks[0] : 0u;
        const uint32_t b0_start = b0 * Bc;
        const uint32_t b0_rows  = hex_smin(Bc, n_kv_padded - b0_start);

        // Dummy O writeback so every kv_head iteration pops prev O then curr Q unconditionally.
        dma_queue_push(dma_q, dma_make_data(dst_addr, factx.vtcm_o_tiles[0]), 0, 0, 0, 0);

        for (uint32_t kv_head = 0u; kv_head < Q35_ATTN_N_HEAD_KV; ++kv_head) {
            if (kv_head == 0u) {
                const dma_addr_t q_ptr = q_addr + (uint64_t) q_start * q_tok_nb;
                dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, q_ptr), q_row_bytes, q_tok_nb, q_row_bytes, n_rows_q);

                if (n_active_blocks > 0u) {
                    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                     b0_start, b0_rows, kv_row_bytes, 0u, 0u, &factx);

                    if (pipeline) {
                        const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) b0_start * sizeof(__fp16);
                        dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, b0_rows * sizeof(__fp16), n_rows_q);
                    }
                }
            }

            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);

            fa_phase_q_load(&factx, q_start, n_rows_g);

            __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
            __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];
            size_t   buf_idx     = 0u;

            if (pipeline) {
                hmx_fa_qk_job_t       qk_job_p[2];
                hmx_fa_o_update_job_t ou_job_p[2];

                if (n_active_blocks > 1u) {
                    fa_prefetch_block(dma_q, k_addr, v_addr, kd_addr, vd_addr, mask_addr,
                                      kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb, mask_nb1,
                                      active_blocks[1], Bc, kv_row_bytes, kv_head, q_start, m_line_bytes,
                                      n_rows_q, n_kv_padded, 1u, &factx);
                }

                void *         curr_k0   = (void *) dma_queue_pop(dma_q).dst;
                const __fp16 * curr_k0_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                fa_phase_k_interleave(&factx, b0_rows, DK, curr_k0, curr_k0_d, b0_start, 0u);

                qk_job_p[0].q_tiles        = factx.vtcm_q_tiles;
                qk_job_p[0].k_tiles        = factx.vtcm_k_tiles[0];
                qk_job_p[0].s_tiles        = factx.vtcm_s_tiles[0];
                qk_job_p[0].tile_cmask     = ddr->tile_mask[b0];
                qk_job_p[0].n_row_tiles    = n_row_tiles;
                qk_job_p[0].n_col_tiles    = (b0_rows + 31u) >> 5;
                qk_job_p[0].n_dot_tiles    = DK >> 5;
                qk_job_p[0].n_tiles_per_bc = n_tiles_per_bc;
                qk_job_p[0].hmx_scales     = factx.vtcm_hmx_scales_qk;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job_p[0]));

                for (uint32_t step = 0u; step < n_active_blocks; ++step) {
                    const uint32_t kv_blk   = active_blocks[step];
                    const uint32_t kv_start = kv_blk * Bc;
                    const uint32_t kv_rows  = hex_smin(Bc, n_kv_padded - kv_start);

                    void *         curr_v   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_v_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_v_interleave(&factx, kv_rows, DV, curr_v, curr_v_d, factx.vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start, buf_idx);

                    __fp16 * current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;

                    if (step > 0u) {
                        const uint32_t prev_blk          = active_blocks[step - 1u];
                        const size_t   prev_buf          = 1u - buf_idx;
                        ou_job_p[prev_buf].o_curr        = o_tile_curr;
                        ou_job_p[prev_buf].o_prev        = o_tile_prev;
                        ou_job_p[prev_buf].p_tiles       = factx.vtcm_p_tiles[prev_buf];
                        ou_job_p[prev_buf].v_tiles       = factx.vtcm_v_tiles[prev_buf];
                        ou_job_p[prev_buf].d_tiles       = factx.vtcm_d_tiles[prev_buf];
                        ou_job_p[prev_buf].hmx_scales    = factx.vtcm_hmx_scales_id;
                        ou_job_p[prev_buf].tile_cmask    = ddr->tile_mask[prev_blk];
                        ou_job_p[prev_buf].n_row_tiles   = n_row_tiles;
                        ou_job_p[prev_buf].n_col_tiles   = (hex_smin(Bc, n_kv_padded - prev_blk * Bc) + 31u) >> 5;
                        ou_job_p[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                        ou_job_p[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job_p[prev_buf]));
                    }

                    if (step + 1u < n_active_blocks) {
                        const uint32_t next_blk   = active_blocks[step + 1u];
                        const uint32_t next_start = next_blk * Bc;
                        const uint32_t next_rows  = hex_smin(Bc, n_kv_padded - next_start);
                        const size_t   next_buf   = 1u - buf_idx;

                        void *         next_k   = (void *) dma_queue_pop(dma_q).dst;
                        const __fp16 * next_k_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                        fa_phase_k_interleave(&factx, next_rows, DK, next_k, next_k_d, next_start, next_buf);

                        qk_job_p[next_buf].q_tiles        = factx.vtcm_q_tiles;
                        qk_job_p[next_buf].k_tiles        = factx.vtcm_k_tiles[next_buf];
                        qk_job_p[next_buf].s_tiles        = factx.vtcm_s_tiles[next_buf];
                        qk_job_p[next_buf].tile_cmask     = ddr->tile_mask[next_blk];
                        qk_job_p[next_buf].n_row_tiles    = n_row_tiles;
                        qk_job_p[next_buf].n_col_tiles    = (next_rows + 31u) >> 5;
                        qk_job_p[next_buf].n_dot_tiles    = DK >> 5;
                        qk_job_p[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                        qk_job_p[next_buf].hmx_scales     = factx.vtcm_hmx_scales_qk;
                        hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job_p[next_buf]));
                    }

                    hmx_queue_pop(hmx_q);

                    fa_softmax_args_t sargs;
                    memset(&sargs, 0, sizeof(sargs));
                    sargs.factx                = &factx;
                    sargs.buf_idx              = buf_idx;
                    sargs.kv_rows              = kv_rows;
                    sargs.n_rows_g             = n_rows_g;
                    sargs.n_row_tiles          = n_row_tiles;
                    sargs.Bc                   = Bc;
                    sargs.q_start              = q_start;
                    sargs.mask_vtcm            = current_mask_vtcm;
                    sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                    sargs.tile_cmask           = ddr->tile_mask[kv_blk];
                    fa_phase_softmax_and_build_d(&factx, &sargs);

                    if (step > 0u) {
                        hmx_queue_pop(hmx_q);
                        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                    }

                    if (step + 2u < n_active_blocks) {
                        fa_prefetch_block(dma_q, k_addr, v_addr, kd_addr, vd_addr, mask_addr,
                                          kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb, mask_nb1,
                                          active_blocks[step + 2u], Bc, kv_row_bytes, kv_head, q_start,
                                          m_line_bytes, n_rows_q, n_kv_padded, buf_idx, &factx);
                    }

                    buf_idx = 1u - buf_idx;
                }

                if (n_active_blocks > 0u) {
                    const uint32_t last_blk    = active_blocks[n_active_blocks - 1u];
                    const size_t   last_cols   = (hex_smin(Bc, n_kv_padded - last_blk * Bc) + 31u) >> 5;
                    ou_job_p[0].o_curr           = o_tile_curr;
                    ou_job_p[0].o_prev           = o_tile_prev;
                    ou_job_p[0].p_tiles          = factx.vtcm_p_tiles[1u - buf_idx];
                    ou_job_p[0].v_tiles          = factx.vtcm_v_tiles[1u - buf_idx];
                    ou_job_p[0].d_tiles          = factx.vtcm_d_tiles[1u - buf_idx];
                    ou_job_p[0].hmx_scales       = factx.vtcm_hmx_scales_id;
                    ou_job_p[0].tile_cmask       = ddr->tile_mask[last_blk];
                    ou_job_p[0].n_row_tiles      = n_row_tiles;
                    ou_job_p[0].n_col_tiles      = last_cols;
                    ou_job_p[0].n_row_tiles_g_br = n_row_tiles_g_br;
                    ou_job_p[0].n_tiles_per_bc   = n_tiles_per_bc;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job_p[0]));
                    hmx_queue_pop(hmx_q);

                    hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                }
            } else {
                for (uint32_t step = 0u; step < n_active_blocks; ++step) {
                    const uint32_t kv_blk      = active_blocks[step];
                    const uint32_t kv_start    = kv_blk * Bc;
                    const uint32_t kv_rows     = hex_smin(Bc, n_kv_padded - kv_start);
                    const size_t   n_col_tiles = (kv_rows + 31u) >> 5;

                    const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) kv_start * sizeof(__fp16);
                    dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, kv_rows * sizeof(__fp16), n_rows_q);

                    if (step + 1u < n_active_blocks) {
                        const uint32_t prefetch_blk   = active_blocks[step + 1u];
                        const uint32_t prefetch_start = prefetch_blk * Bc;
                        const uint32_t prefetch_rows  = hex_smin(Bc, n_kv_padded - prefetch_start);
                        const size_t   prefetch_buf   = 1u - buf_idx;
                        fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                         kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                         prefetch_start, prefetch_rows, kv_row_bytes, kv_head, prefetch_buf, &factx);
                    }

                    void *         curr_k   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_k_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_k_interleave(&factx, kv_rows, DK, curr_k, curr_k_d, kv_start, 0u);

                    qk_job.q_tiles        = factx.vtcm_q_tiles;
                    qk_job.k_tiles        = factx.vtcm_k_tiles[0];
                    qk_job.s_tiles        = factx.vtcm_s_tiles[0];
                    qk_job.tile_cmask     = ddr->tile_mask[kv_blk];
                    qk_job.n_row_tiles    = n_row_tiles;
                    qk_job.n_col_tiles    = n_col_tiles;
                    qk_job.n_dot_tiles    = DK >> 5;
                    qk_job.n_tiles_per_bc = n_tiles_per_bc;
                    qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job));
                    hmx_queue_pop(hmx_q);

                    void *         curr_v   = (void *) dma_queue_pop(dma_q).dst;
                    const __fp16 * curr_v_d = kv_is_q8 ? (const __fp16 *) dma_queue_pop(dma_q).dst : NULL;
                    fa_phase_v_interleave(&factx, kv_rows, DV, curr_v, curr_v_d, factx.vtcm_v_tiles[0], n_tiles_per_bc, kv_start, 0u);

                    __fp16 * current_mask_vtcm = (__fp16 *) dma_queue_pop(dma_q).dst;

                    fa_softmax_args_t sargs;
                    memset(&sargs, 0, sizeof(sargs));
                    sargs.factx                = &factx;
                    sargs.kv_rows              = kv_rows;
                    sargs.n_rows_g             = n_rows_g;
                    sargs.n_row_tiles          = n_row_tiles;
                    sargs.Bc                   = Bc;
                    sargs.q_start              = q_start;
                    sargs.mask_vtcm            = current_mask_vtcm;
                    sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                    sargs.tile_cmask           = ddr->tile_mask[kv_blk];
                    fa_phase_softmax_and_build_d(&factx, &sargs);

                    ou_job.o_curr           = o_tile_curr;
                    ou_job.o_prev           = o_tile_prev;
                    ou_job.p_tiles          = factx.vtcm_p_tiles[0];
                    ou_job.v_tiles          = factx.vtcm_v_tiles[0];
                    ou_job.d_tiles          = factx.vtcm_d_tiles[0];
                    ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                    ou_job.tile_cmask       = ddr->tile_mask[kv_blk];
                    ou_job.n_row_tiles      = n_row_tiles;
                    ou_job.n_col_tiles      = n_col_tiles;
                    ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                    ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                    hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job));
                    hmx_queue_pop(hmx_q);
                    hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);

                    buf_idx = 1u - buf_idx;
                }
            }

            fa_phase_o_store(&factx, dma_q, o_tile_prev, o_tile_curr, q_start, kv_head, n_rows_q, n_row_tiles_g_br);

            const uint32_t next_kv_head = kv_head + 1u;
            if (next_kv_head < Q35_ATTN_N_HEAD_KV) {
                const dma_addr_t next_q_ptr = q_addr + (uint64_t) q_start * q_tok_nb + (uint64_t) (next_kv_head * G) * q_head_nb;
                dma_queue_push(dma_q, dma_make_data(factx.vtcm_q_dma, next_q_ptr), q_row_bytes, q_tok_nb, q_row_bytes, n_rows_q);

                if (n_active_blocks > 0u) {
                    fa_push_kv_block(dma_q, k_addr, v_addr, kd_addr, vd_addr,
                                     kv_slot_nb, kv_head_nb, kvd_slot_nb, kvd_head_nb,
                                     b0_start, b0_rows, kv_row_bytes, next_kv_head, 0u, &factx);

                    if (pipeline) {
                        const dma_addr_t ms_src = mask_addr + (uint64_t) q_start * mask_nb1 + (uint64_t) b0_start * sizeof(__fp16);
                        dma_cache_fa_push(dma_q, factx.m_cache, ms_src, m_line_bytes, mask_nb1, b0_rows * sizeof(__fp16), n_rows_q);
                    }
                }
            }
        }
        dma_queue_pop(dma_q);
    }

    return HTP_STATUS_OK;
}

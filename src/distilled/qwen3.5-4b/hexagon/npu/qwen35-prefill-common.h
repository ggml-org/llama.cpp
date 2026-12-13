#ifndef QWEN35_PREFILL_COMMON_H
#define QWEN35_PREFILL_COMMON_H

#include "qwen35-4b-config.h"
#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen35-npu.h"

#define Q35_EMBD_K_TILES    (Q35_N_EMBD >> 5)
#define Q35_EMBD_ROW_BYTES  (Q35_N_EMBD * sizeof(__fp16))
#define Q35_EMBD_QUAD_BYTES (4u * Q35_EMBD_ROW_BYTES)
#define Q35_EMBD_NGROUPS    2u

typedef struct {
    int                   type;
    uint32_t              tile_size;
    uint32_t              aligned_tile_size;
    uint32_t              n_weight_tiles;
    uint32_t              dma_height;
    uint32_t              n_groups;
    size_t                step_src_bytes;
    size_t                raw_buf_bytes;
    size_t                weight_bias_offset;
    size_t                weight_scales_offset;
    size_t                rescaled_buf_bytes;
    struct fastdiv_values div_n_groups;
} q35_w8a8_wt_plan_t;

static inline void q35_w8a8_init_wt_plan(
        q35_w8a8_wt_plan_t *  p,
        int                   wtype,
        uint32_t              k,
        uint32_t              step_cols,
        uint32_t              n_groups,
        struct fastdiv_values div_n_groups) {
    const uint32_t step_ct = step_cols >> 5;
    p->type                = wtype;
    p->tile_size           = q35_type_get_tile_size(wtype);
    p->aligned_tile_size   = q35_type_get_tile_padded_size(wtype);
    p->n_weight_tiles      = k >> q35_type_get_tile_k_shift(wtype);
    p->dma_height          = step_ct * p->n_weight_tiles;
    p->n_groups            = n_groups;
    p->step_src_bytes      = (size_t) p->dma_height * p->tile_size;
    p->raw_buf_bytes       = hex_align_up((size_t) p->dma_height * p->aligned_tile_size, HTP_MM_HMX_TILE_SIZE);

    const size_t w_tiles_bytes  = hex_align_up((size_t) step_cols * k * sizeof(uint8_t), 256u);
    const size_t w_bias_bytes   = hex_align_up((size_t) step_ct * n_groups * 512u, 256u);
    const size_t w_scales_bytes = hex_align_up((size_t) step_cols * n_groups * sizeof(float), 256u);
    p->weight_bias_offset       = w_tiles_bytes;
    p->weight_scales_offset     = w_tiles_bytes + w_bias_bytes;
    p->rescaled_buf_bytes       = hex_align_up(w_tiles_bytes + w_bias_bytes + w_scales_bytes, HTP_MM_HMX_TILE_SIZE);
    p->div_n_groups             = div_n_groups;
}

typedef struct {
    int                   type;
    bool                  needs_dequant;
    uint32_t              tile_size;
    uint32_t              aligned_tile_size;
    uint32_t              n_weight_tiles;
    uint32_t              dma_height;
    size_t                step_src_bytes;
    size_t                raw_buf_bytes;
    size_t                fp16_buf_bytes;
    struct fastdiv_values div_n_k_tiles;
} q35_fp16_wt_plan_t;

static inline void q35_fp16_init_wt_plan(
        q35_fp16_wt_plan_t * p,
        int                  wtype,
        uint32_t             k,
        uint32_t             step_cols) {
    const uint32_t step_ct = step_cols >> 5;
    p->type                = wtype;
    p->needs_dequant       = q35_hmx_weight_needs_dequant(wtype, true);
    p->tile_size           = q35_type_get_tile_size(wtype);
    p->aligned_tile_size   = q35_type_get_tile_padded_size(wtype);
    p->n_weight_tiles      = k >> q35_type_get_tile_k_shift(wtype);
    p->dma_height          = step_ct * p->n_weight_tiles;
    p->step_src_bytes      = (size_t) p->dma_height * p->tile_size;
    p->fp16_buf_bytes      = (size_t) step_cols * k * sizeof(__fp16);
    p->raw_buf_bytes       = p->needs_dequant
                                 ? hex_align_up((size_t) p->dma_height * p->aligned_tile_size, HTP_MM_HMX_TILE_SIZE)
                                 : (p->fp16_buf_bytes >> 1);
    p->div_n_k_tiles       = init_fastdiv_values(k >> 5);
}

static inline HVX_Vector q35_pack_qf32_to_f16_clamped(HVX_Vector q0, HVX_Vector q1) {
    const HVX_Vector max_hf = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector min_hf = Q6_Vh_vsplat_R(0xfbff);
    HVX_Vector       vh     = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    vh                      = Q6_Vhf_vmax_VhfVhf(min_hf, Q6_Vhf_vmin_VhfVhf(max_hf, vh));
    return Q6_Vh_vdeal_Vh(vh);
}

static inline uint32_t (*q35_stage_act_scales_to_l1d(
        uint32_t (* restrict dst)[32],
        const float * restrict vtcm_scales,
        size_t group_stride,
        uint32_t n_groups))[32] {
    asm("" : "+r"(dst));
    for (uint32_t g = 0u; g < n_groups; ++g) {
        *(HVX_Vector *) dst[g] = hvx_vmem(vtcm_scales + g * group_stride);
    }
    return dst;
}

static inline void q35_w8a8_quant_f16_quad_step(
        uint8_t * restrict tile_dst_base,
        uint32_t           kt,
        uint32_t           rg,
        HVX_Vector         vh0,
        HVX_Vector         vh1,
        HVX_Vector         vh2,
        HVX_Vector         vh3,
        HVX_Vector         v_inv0,
        HVX_Vector         v_inv1,
        HVX_Vector         v_inv2,
        HVX_Vector         v_inv3,
        HVX_Vector         v_one_f16,
        HVX_Vector         v_bias_u8,
        HVX_Vector         v_min_u8,
        HVX_Vector         v_max_u8) {
#if __HVX_ARCH__ >= 81
    (void) v_one_f16;
    (void) v_bias_u8;
    (void) v_min_u8;
    (void) v_max_u8;

    HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh0, v_inv0));
    HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh1, v_inv1));
    HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh2, v_inv2));
    HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh3, v_inv3));

    pack_hf_quad_to_u8_sm_pair(tile_dst_base, kt, rg, hf0, hf1, hf2, hf3);
#else
    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh0), v_one_f16);
    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh1), v_one_f16);
    HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh2), v_one_f16);
    HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh3), v_one_f16);

    {
        HVX_Vector y0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp0), v_inv0), v_bias_u8));
        HVX_Vector y1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp1), v_inv1), v_bias_u8));
        HVX_Vector y2   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp2), v_inv2), v_bias_u8));
        HVX_Vector y3   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp3), v_inv3), v_bias_u8));
        HVX_Vector vh02 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y2, y0), v_min_u8), v_max_u8);
        HVX_Vector vh13 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y3, y1), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_dst_base + (size_t) (kt + 0u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vshuffe_VbVb(vh13, vh02);
    }
    {
        HVX_Vector y0   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp0), v_inv0), v_bias_u8));
        HVX_Vector y1   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp1), v_inv1), v_bias_u8));
        HVX_Vector y2   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp2), v_inv2), v_bias_u8));
        HVX_Vector y3   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp3), v_inv3), v_bias_u8));
        HVX_Vector vh02 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y2, y0), v_min_u8), v_max_u8);
        HVX_Vector vh13 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vshuffe_VhVh(y3, y1), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_dst_base + (size_t) (kt + 1u) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vshuffe_VbVb(vh13, vh02);
    }
#endif
}

static __attribute__((noinline)) void q35_w8a8_quant_quad_f16_sb_vmax(
        uint8_t * restrict      tile_dst_base,
        float * restrict        d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        HVX_Vector              vmax_hf0,
        HVX_Vector              vmax_hf1,
        HVX_Vector              vmax_hf2,
        HVX_Vector              vmax_hf3,
        uint32_t                rg,
        uint32_t                n_steps_64,
        uint32_t                valid_rows) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    if (valid_rows <= 0u) { vmax_hf0 = Q6_V_vzero(); }
    if (valid_rows <= 1u) { vmax_hf1 = Q6_V_vzero(); }
    if (valid_rows <= 2u) { vmax_hf2 = Q6_V_vzero(); }
    if (valid_rows <= 3u) { vmax_hf3 = Q6_V_vzero(); }

    const HVX_VectorPair mp01   = Q6_W_vshuff_VVR(vmax_hf1, vmax_hf0, 2);
    const HVX_VectorPair mp23   = Q6_W_vshuff_VVR(vmax_hf3, vmax_hf2, 2);
    const HVX_Vector     m01    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp01), Q6_V_hi_W(mp01));
    const HVX_Vector     m23    = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp23), Q6_V_hi_W(mp23));
    const HVX_VectorPair mp0123 = Q6_W_vshuff_VVR(m23, m01, 4);
    HVX_Vector           m4     = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(mp0123), Q6_V_hi_W(mp0123));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 64));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 32));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 16));
    m4                          = Q6_Vhf_vmax_VhfVhf(m4, Q6_V_vror_VR(m4, 8));

    const HVX_Vector vmax4_sf  = Q6_V_lo_W(hvx_vec_f16_to_f32(m4));
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    const HVX_Vector vd4 = hvx_vec_mul_f32_f32(vmax4_sf, v_inv_127);
    hvx_vec_store_u(d_a_out, 4u * sizeof(float), vd4);

    const HVX_Vector v_inv4_sf = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(vmax4_sf, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(vmax4_sf), v_127),
        Q6_V_vzero());

#if __HVX_ARCH__ >= 81
    const HVX_Vector max_f16   = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector v_inv4_cl = Q6_Vsf_vmin_VsfVsf(v_inv4_sf, max_f16);
    const HVX_Vector v_inv4_hf = hvx_vec_f32_to_f16(v_inv4_cl, v_inv4_cl);
    const HVX_Vector v_inv0    = hvx_vec_repl_f16(v_inv4_hf);
    const HVX_Vector v_inv1    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 2));
    const HVX_Vector v_inv2    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 4));
    const HVX_Vector v_inv3    = hvx_vec_repl_f16(Q6_V_vror_VR(v_inv4_hf, 6));
#else
    const HVX_Vector v_inv0    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 0)));
    const HVX_Vector v_inv1    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 4)));
    const HVX_Vector v_inv2    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 8)));
    const HVX_Vector v_inv3    = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_inv4_sf, 12)));
#endif

    const HVX_Vector v_bias_u8 = Q6_V_vsplat_R(0x4B400080);
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t step = 0u; step < n_steps_64; ++step) {
        const uint32_t   off = step * 64u;
        const HVX_Vector vh0 = hvx_vmem(p0 + off);
        const HVX_Vector vh1 = hvx_vmem(p1 + off);
        const HVX_Vector vh2 = hvx_vmem(p2 + off);
        const HVX_Vector vh3 = hvx_vmem(p3 + off);
        q35_w8a8_quant_f16_quad_step(tile_dst_base, step * 2u, rg, vh0, vh1, vh2, vh3,
                                     v_inv0, v_inv1, v_inv2, v_inv3,
                                     v_one_f16, v_bias_u8, v_min_u8, v_max_u8);
    }
}

static __attribute__((noinline)) void q35_w8a8_zero_quad_tiles(
        uint8_t * restrict tile_row_base,
        float * restrict   act_scales_row0,
        uint32_t           mc_pad,
        uint32_t           n_groups,
        uint32_t           n_k_tiles,
        uint32_t           rg) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        hvx_vec_store_u(act_scales_row0 + (size_t) g * mc_pad, 4u * sizeof(float), v_zero);
    }
    for (uint32_t kt = 0u; kt < n_k_tiles; ++kt) {
        ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
    }
}

static __attribute__((noinline)) void q35_w8a8_norm_row_2560_copy(
        HVX_Vector * restrict       vdst,
        const HVX_Vector * restrict vsrc,
        const HVX_Vector * restrict vw,
        HVX_Vector * restrict       vmax0_out,
        HVX_Vector * restrict       vmax1_out) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p = Q6_W_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_Vector v = vsrc[i];
        sum_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, v, v);
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
    const HVX_Vector v_one_sum = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       sum_qf    = Q6_V_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0u; i < 40u; ++i) {
        const HVX_VectorPair p  = Q6_Wsf_vmpy_VhfVhf(vsrc[i], v_one_sum);
        const HVX_Vector     p0 = Q6_V_lo_W(p);
        const HVX_Vector     p1 = Q6_V_hi_W(p);
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p0, p0));
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(p1, p1));
    }
    const HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif

    const HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) Q35_N_EMBD);
    const HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    const HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, hvx_vec_splat_f32(Q35_RMS_EPS));
    const HVX_Vector scale_v        = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));

    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector       vmax_hf0  = Q6_V_vzero();

    #pragma unroll(2)
    for (uint32_t i = 0u; i < 32u; ++i) {
        const HVX_VectorPair p  = hvx_vec_f16_to_f32(vsrc[i]);
        const HVX_Vector     s0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        const HVX_Vector     s1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        const HVX_Vector     r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(s0, hvx_vec_f32_to_qf32(vw[2u * i + 0u]));
        const HVX_Vector     r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(s1, hvx_vec_f32_to_qf32(vw[2u * i + 1u]));
        const HVX_Vector     vh = q35_pack_qf32_to_f16_clamped(r0, r1);
        vdst[i]                 = vh;
        vmax_hf0                = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh, v_abs_f16));
    }

    HVX_Vector vmax_hf1 = Q6_V_vzero();
    #pragma unroll(2)
    for (uint32_t i = 32u; i < 40u; ++i) {
        const HVX_VectorPair p  = hvx_vec_f16_to_f32(vsrc[i]);
        const HVX_Vector     s0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        const HVX_Vector     s1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        const HVX_Vector     r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(s0, hvx_vec_f32_to_qf32(vw[2u * i + 0u]));
        const HVX_Vector     r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(s1, hvx_vec_f32_to_qf32(vw[2u * i + 1u]));
        const HVX_Vector     vh = q35_pack_qf32_to_f16_clamped(r0, r1);
        vdst[i]                 = vh;
        vmax_hf1                = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh, v_abs_f16));
    }

    *vmax0_out = vmax_hf0;
    *vmax1_out = vmax_hf1;
}

static __attribute__((noinline)) void q35_w8a8_norm_row_2560(
        HVX_Vector * restrict       vr,
        const HVX_Vector * restrict vw,
        HVX_Vector * restrict       vmax0_out,
        HVX_Vector * restrict       vmax1_out) {
    q35_w8a8_norm_row_2560_copy(vr, vr, vw, vmax0_out, vmax1_out);
}

typedef struct {
    dma_addr_t    cur_h_addr;
    const float * vtcm_norm;
    uint8_t *     vtcm_act_u8;
    float *       vtcm_act_scales;
    uint8_t *     vtcm_scratch;
    uint32_t      n_rows;
    uint32_t      n_rt64;
    uint32_t      mc_pad;
} q35_w8a8_norm_pack_state_t;

static void q35_w8a8_norm_pack_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_w8a8_norm_pack_state_t * st = (const q35_w8a8_norm_pack_state_t *) data;
    struct htp_thread_trace *          tr = th->trace;
    dma_queue *                        dq = th->dma_q;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = st->n_rt64 << 4;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const uint32_t n_steps     = q_end - q_start;
    uint8_t *      worker_base = st->vtcm_scratch + (size_t) ith * (2u * Q35_EMBD_QUAD_BYTES);
    uint8_t *      dma_slot[2] = { worker_base, worker_base + Q35_EMBD_QUAD_BYTES };

    for (uint32_t p = 0u; p < 2u && p < n_steps; ++p) {
        const uint32_t r0 = (q_start + p) << 2;
        if (r0 < n_rows) {
            const uint32_t vr    = (n_rows - r0 < 4u) ? (n_rows - r0) : 4u;
            const size_t   bytes = (size_t) vr * Q35_EMBD_ROW_BYTES;
            dma_queue_push(dq, dma_make_data(dma_slot[p], st->cur_h_addr + (uint64_t) r0 * Q35_EMBD_ROW_BYTES),
                           bytes, bytes, bytes, 1u);
        }
    }

    const HVX_Vector * restrict vw = (const HVX_Vector *) st->vtcm_norm;

    for (uint32_t s = 0u; s < n_steps; ++s) {
        const uint32_t q          = q_start + s;
        const uint32_t row0       = q << 2;
        const uint32_t valid_rows = (row0 < n_rows) ? ((n_rows - row0 < 4u) ? (n_rows - row0) : 4u) : 0u;

        uint8_t * cur_buf = dma_slot[s & 1u];
        if (valid_rows > 0u) {
            cur_buf = (uint8_t *) dma_queue_pop(dq).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t r0            = q >> 4;
        const uint32_t rg            = q & 15u;
        uint8_t *      tile_row_base = st->vtcm_act_u8 + (size_t) r0 * Q35_EMBD_K_TILES * HTP_MM_HMX_TILE_SIZE;

        if (valid_rows == 0u) {
            q35_w8a8_zero_quad_tiles(tile_row_base, st->vtcm_act_scales + row0,
                                     st->mc_pad, Q35_EMBD_NGROUPS, Q35_EMBD_K_TILES, rg);
        } else {
            HVX_Vector vmax_g0[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            HVX_Vector vmax_g1[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (uint32_t k = 0u; k < valid_rows; ++k) {
                q35_w8a8_norm_row_2560((HVX_Vector *) (cur_buf + (size_t) k * Q35_EMBD_ROW_BYTES), vw,
                                       &vmax_g0[k], &vmax_g1[k]);
            }

            const __fp16 * p0 = (const __fp16 *) cur_buf;
            const __fp16 * p1 = (valid_rows > 1u) ? (const __fp16 *) (cur_buf + 1u * Q35_EMBD_ROW_BYTES) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (const __fp16 *) (cur_buf + 2u * Q35_EMBD_ROW_BYTES) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (const __fp16 *) (cur_buf + 3u * Q35_EMBD_ROW_BYTES) : p0;

            q35_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base,
                st->vtcm_act_scales + row0,
                p0, p1, p2, p3,
                vmax_g0[0], vmax_g0[1], vmax_g0[2], vmax_g0[3],
                rg, 32u, valid_rows);

            q35_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base + (size_t) HTP_MM_HMX_W8A8_KGROUP_TILES * HTP_MM_HMX_TILE_SIZE,
                st->vtcm_act_scales + st->mc_pad + row0,
                p0 + HTP_MM_HMX_W8A8_KGROUP, p1 + HTP_MM_HMX_W8A8_KGROUP,
                p2 + HTP_MM_HMX_W8A8_KGROUP, p3 + HTP_MM_HMX_W8A8_KGROUP,
                vmax_g1[0], vmax_g1[1], vmax_g1[2], vmax_g1[3],
                rg, 8u, valid_rows);
        }

        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, row0);

        const uint32_t next_s = s + 2u;
        if (next_s < n_steps) {
            const uint32_t next_r0 = (q_start + next_s) << 2;
            if (next_r0 < n_rows) {
                const uint32_t vr_n    = (n_rows - next_r0 < 4u) ? (n_rows - next_r0) : 4u;
                const size_t   bytes_n = (size_t) vr_n * Q35_EMBD_ROW_BYTES;
                dma_queue_push(dq, dma_make_data(cur_buf, st->cur_h_addr + (uint64_t) next_r0 * Q35_EMBD_ROW_BYTES),
                               bytes_n, bytes_n, bytes_n, 1u);
            }
        }
    }
}

typedef struct {
    const __fp16 * vtcm_alt_h;
    const float *  vtcm_pnorm;
    uint8_t *      vtcm_next_u8;
    float *        vtcm_next_scales;
    uint8_t *      vtcm_scratch;
    uint32_t       n_rows;
    uint32_t       n_rt64;
    uint32_t       mc_pad;
} q35_w8a8_handoff_norm_state_t;

static void q35_w8a8_handoff_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_w8a8_handoff_norm_state_t * st = (const q35_w8a8_handoff_norm_state_t *) data;
    struct htp_thread_trace *             tr = th->trace;

    const uint32_t n_rows      = st->n_rows;
    const uint32_t total_quads = st->n_rt64 << 4;
    const uint32_t quads_per_w = (total_quads + 7u) >> 3;
    const uint32_t q_start     = ith * quads_per_w;
    const uint32_t q_end       = (q_start + quads_per_w < total_quads) ? (q_start + quads_per_w) : total_quads;

    if (q_start >= q_end) {
        return;
    }

    const HVX_Vector * restrict vw = (const HVX_Vector *) st->vtcm_pnorm;
    uint8_t *                   wb = st->vtcm_scratch + (size_t) ith * Q35_EMBD_QUAD_BYTES;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, q_start << 2);

    for (uint32_t q = q_start; q < q_end; ++q) {
        const uint32_t row0          = q << 2;
        const uint32_t valid_rows    = (row0 < n_rows) ? ((n_rows - row0 < 4u) ? (n_rows - row0) : 4u) : 0u;
        const uint32_t r0            = q >> 4;
        const uint32_t rg            = q & 15u;
        uint8_t *      tile_row_base = st->vtcm_next_u8 + (size_t) r0 * Q35_EMBD_K_TILES * HTP_MM_HMX_TILE_SIZE;

        if (valid_rows == 0u) {
            q35_w8a8_zero_quad_tiles(tile_row_base, st->vtcm_next_scales + row0,
                                     st->mc_pad, Q35_EMBD_NGROUPS, Q35_EMBD_K_TILES, rg);
        } else {
            HVX_Vector vmax_g0[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            HVX_Vector vmax_g1[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (uint32_t k = 0u; k < valid_rows; ++k) {
                const HVX_Vector * vsrc = (const HVX_Vector *) (st->vtcm_alt_h + (size_t) (row0 + k) * Q35_N_EMBD);
                HVX_Vector *       vdst = (HVX_Vector *) (wb + (size_t) k * Q35_EMBD_ROW_BYTES);
                q35_w8a8_norm_row_2560_copy(vdst, vsrc, vw, &vmax_g0[k], &vmax_g1[k]);
            }

            const __fp16 * p0 = (const __fp16 *) wb;
            const __fp16 * p1 = (valid_rows > 1u) ? (const __fp16 *) (wb + 1u * Q35_EMBD_ROW_BYTES) : p0;
            const __fp16 * p2 = (valid_rows > 2u) ? (const __fp16 *) (wb + 2u * Q35_EMBD_ROW_BYTES) : p0;
            const __fp16 * p3 = (valid_rows > 3u) ? (const __fp16 *) (wb + 3u * Q35_EMBD_ROW_BYTES) : p0;

            q35_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base,
                st->vtcm_next_scales + row0,
                p0, p1, p2, p3,
                vmax_g0[0], vmax_g0[1], vmax_g0[2], vmax_g0[3],
                rg, 32u, valid_rows);

            q35_w8a8_quant_quad_f16_sb_vmax(
                tile_row_base + (size_t) HTP_MM_HMX_W8A8_KGROUP_TILES * HTP_MM_HMX_TILE_SIZE,
                st->vtcm_next_scales + st->mc_pad + row0,
                p0 + HTP_MM_HMX_W8A8_KGROUP, p1 + HTP_MM_HMX_W8A8_KGROUP,
                p2 + HTP_MM_HMX_W8A8_KGROUP, p3 + HTP_MM_HMX_W8A8_KGROUP,
                vmax_g1[0], vmax_g1[1], vmax_g1[2], vmax_g1[3],
                rg, 8u, valid_rows);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, q_start << 2);
}

static __attribute__((noinline)) void q35_fp16_unpack_add_rows(
        __fp16 * restrict       vtcm_res_out,
        const __fp16 * restrict vtcm_res_in,
        const __fp16 * restrict vtcm_hmx_out,
        uint32_t                pair_start,
        uint32_t                pair_end) {
    const HVX_Vector   v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector * res_vec   = (const HVX_Vector *) vtcm_res_in;
    HVX_Vector *       out_vec   = (HVX_Vector *) vtcm_res_out;

    for (uint32_t pair_idx = pair_start; pair_idx < pair_end; ++pair_idx) {
        const uint32_t rt     = pair_idx >> 4;
        const uint32_t r1_idx = pair_idx & 15u;
        const uint32_t r0     = pair_idx << 1;
        const uint32_t r1     = r0 + 1u;

        const HVX_Vector * tile0 = (const HVX_Vector *) (vtcm_hmx_out + ((size_t) rt * 2u + 0u) * HTP_MM_HMX_TILE_N_ELMS);
        const HVX_Vector * tile1 = (const HVX_Vector *) (vtcm_hmx_out + ((size_t) rt * 2u + 1u) * HTP_MM_HMX_TILE_N_ELMS);

        const HVX_VectorPair dealt = Q6_W_vdeal_VVR(tile1[r1_idx], tile0[r1_idx], -2);

        const HVX_VectorPair d0_f32 = Q6_Wsf_vmpy_VhfVhf(Q6_V_lo_W(dealt), v_one_f16);
        const HVX_VectorPair s0_f32 = Q6_Wsf_vmpy_VhfVhf(res_vec[r0], v_one_f16);
        out_vec[r0] = hvx_vec_f32_to_f16_shuff(
            hvx_vec_add_f32_f32(Q6_V_lo_W(d0_f32), Q6_V_lo_W(s0_f32)),
            hvx_vec_add_f32_f32(Q6_V_hi_W(d0_f32), Q6_V_hi_W(s0_f32)));

        const HVX_VectorPair d1_f32 = Q6_Wsf_vmpy_VhfVhf(Q6_V_hi_W(dealt), v_one_f16);
        const HVX_VectorPair s1_f32 = Q6_Wsf_vmpy_VhfVhf(res_vec[r1], v_one_f16);
        out_vec[r1] = hvx_vec_f32_to_f16_shuff(
            hvx_vec_add_f32_f32(Q6_V_lo_W(d1_f32), Q6_V_lo_W(s1_f32)),
            hvx_vec_add_f32_f32(Q6_V_hi_W(d1_f32), Q6_V_hi_W(s1_f32)));
    }
}

typedef struct {
    const __fp16 * vtcm_hmx_out;
    const __fp16 * vtcm_res_in;
    __fp16 *       vtcm_res_out;
    uint32_t       n_rows;
} q35_fp16_epilogue_state_t;

static void q35_fp16_epilogue_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const q35_fp16_epilogue_state_t * st = (const q35_fp16_epilogue_state_t *) data;
    struct htp_thread_trace *         tr = th->trace;

    const uint32_t total_pairs = (st->n_rows + 1u) >> 1;
    const uint32_t pairs_per_w = (total_pairs + 7u) >> 3;
    const uint32_t pair_start  = ith * pairs_per_w;
    const uint32_t pair_end    = (pair_start + pairs_per_w < total_pairs) ? (pair_start + pairs_per_w) : total_pairs;

    if (pair_start >= pair_end) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
    q35_fp16_unpack_add_rows(st->vtcm_res_out, st->vtcm_res_in, st->vtcm_hmx_out, pair_start, pair_end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, pair_start << 1);
}

#endif /* QWEN35_PREFILL_COMMON_H */

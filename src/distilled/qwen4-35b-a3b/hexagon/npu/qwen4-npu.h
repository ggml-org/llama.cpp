#ifndef QWEN4_NPU_H
#define QWEN4_NPU_H

#include "htp-base.h"
#include "hvx-ops.h"
#include "hmx-ops.h"
#include "qwen4-protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline HVX_Vector q4_clamp_f16_vec(HVX_Vector v) {
    const HVX_Vector v_max = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector v_min = hvx_vec_splat_f32(-65504.0f);
    return Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v));
}

static inline HVX_Vector q4_clamp_vhf_finite(HVX_Vector v) {
    return Q6_Vhf_vmin_VhfVhf(Q6_Vh_vsplat_R(0x7BFF), Q6_Vhf_vmax_VhfVhf(Q6_Vh_vsplat_R(0xFBFF), v));
}

static inline void q4_db_flush_line(void * ptr, size_t len) {
    asm volatile("syncht" : : : "memory");
    hex_l2flush(ptr, len);
}

static inline void q4_db_inval_line(void * ptr, size_t len) {
    hex_l2flush(ptr, len);
    asm volatile("syncht" : : : "memory");
}

// --- qwen4-iq4nl.h ---

// 16-entry signed int8 IQ4_NL codebook
static const int8_t __attribute__((unused)) kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// 128-byte aligned LUT for Q6_Vb_vlut32_VbVbI (even bytes hold entries 0..15)
static const uint8_t __attribute__((aligned(128), unused)) kvalues_iq4nl_lut[128] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

#ifdef Q4_IQ4NL_WITH_HVX_TILED
static inline HVX_Vector accum_iq4_nl_32x1(
        const HVX_Vector * restrict vptr,
        const HVX_Vector * restrict v_act,
        HVX_Vector                  mask_h4,
        HVX_Vector                  lut) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
        HVX_Vector v_W1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, v_act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, v_act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static __attribute__((unused)) void tiled_vec_dot_iq4_nl_32x1(
        const uint32_t           n,
        void * restrict          s,
        const void * restrict    vx,
        const void * restrict    vy,
        uint32_t                 valid_rows,
        const void * restrict    sz,
        hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const uint8_t * restrict y_q      = (const uint8_t *) vy;

    HVX_Vector       v_sum_float = Q6_V_vzero();
    const HVX_Vector mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut         = *(const HVX_Vector *) kvalues_iq4nl_lut;

    const uint32_t n_k_tiles = n >> 5;
    for (uint32_t kt = 0u; kt < n_k_tiles; ++kt) {
        const HVX_Vector * restrict vptr  = (const HVX_Vector *) (tile_ptr + (size_t) kt * 640u);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + (size_t) kt * 1152u);

        HVX_Vector v_sum        = accum_iq4_nl_32x1(vptr, v_act, mask_h4, lut);
        HVX_Vector v_sum_sf     = Q6_Vsf_equals_Vw(v_sum);
        HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], v_act[8]);
        HVX_Vector v_sum_scaled = hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);

        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, v_sum_scaled);
    }

    store_row(s, valid_rows, v_sum_float, sz);
}

static __attribute__((unused)) void tiled_vec_dot_iq4_nl_32x1_packed(
        const uint32_t           n,
        void * restrict          s,
        const void * restrict    vx,
        const void * restrict    vy,
        uint32_t                 valid_rows,
        const void * restrict    sz,
        hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = (const uint8_t *) vx;
    const uint8_t * restrict y_q      = (const uint8_t *) vy;

    HVX_Vector       v_sum_float = Q6_V_vzero();
    const HVX_Vector mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut         = *(const HVX_Vector *) kvalues_iq4nl_lut;

    const uint32_t n_pairs = n >> 6;
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        // 2 packed IQ4_NL k-tiles = 2 * 576 = 1152 B = 9 aligned HVX vectors
        const HVX_Vector * restrict vp  = (const HVX_Vector *) (tile_ptr + (size_t) p * 1152u);
        const HVX_Vector * restrict ya0 = (const HVX_Vector *) (y_q + (size_t) (p * 2u + 0u) * 1152u);
        const HVX_Vector * restrict ya1 = (const HVX_Vector *) (y_q + (size_t) (p * 2u + 1u) * 1152u);

        const HVX_Vector v_sum0        = accum_iq4_nl_32x1(vp, ya0, mask_h4, lut);
        const HVX_Vector v4            = vp[4];
        const HVX_Vector v_scale_comb0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, ya0[8]);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum0), v_scale_comb0));

        HVX_Vector v_s0   = Q6_V_vzero();
        HVX_Vector v_s1   = Q6_V_vzero();
        HVX_Vector v_prev = v4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const HVX_Vector v_next = vp[5 + i];
            const HVX_Vector v_src  = Q6_V_valign_VVR(v_next, v_prev, 64);
            v_prev = v_next;
            const HVX_Vector v_W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
            const HVX_Vector v_W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
            v_s0 = Q6_Vw_vrmpyacc_VwVbVb(v_s0, v_W0, ya1[i * 2 + 0]);
            v_s1 = Q6_Vw_vrmpyacc_VwVbVb(v_s1, v_W1, ya1[i * 2 + 1]);
        }
        const HVX_Vector v_sum1        = Q6_Vw_vadd_VwVw(v_s0, v_s1);
        const HVX_Vector v_scale_w1    = Q6_V_vror_VR(v_prev, 64);
        const HVX_Vector v_scale_comb1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, ya1[8]);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum1), v_scale_comb1));
    }

    store_row(s, valid_rows, v_sum_float, sz);
}
#endif

#ifdef Q4_IQ4NL_WITH_HMX_FP
static inline void dequantize_iq4_nl_fp16_tile_step(
        const uint8_t * restrict tile_src,
        __fp16 * restrict        dst_ptr,
        HVX_Vector               v_scale,
        HVX_Vector               mask_h4,
        HVX_Vector               v_lut) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq    = hvx_vmem(tile_src + i * 128);
        HVX_Vector     v_lo  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq, mask_h4), v_lut, 0);
        HVX_Vector     v_hi  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq, 4), v_lut, 0);
        HVX_VectorPair vp_lo = Q6_Wh_vunpack_Vb(v_lo);
        HVX_VectorPair vp_k0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_lo), Q6_V_lo_W(vp_lo), -4);
        HVX_VectorPair vp_hi = Q6_Wh_vunpack_Vb(v_hi);
        HVX_VectorPair vp_k1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_hi), Q6_V_lo_W(vp_hi), -4);

        hvx_vmem(dst_ptr + (4 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k0)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k0)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k1)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k1)), v_scale));
    }
}

static __attribute__((unused)) void dequantize_tiled_weight_to_fp16_task_iq4_nl(
        const tiled_dequantize_state_t * state,
        uint32_t                         start_tile,
        uint32_t                         end_tile) {
    if (start_tile >= end_tile) {
        return;
    }

    const size_t             tile_stride = q4_type_get_tile_padded_size(HTP_TYPE_IQ4_NL);
    const HVX_Vector         mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector         v_lut       = *(const HVX_Vector *) kvalues_iq4nl_lut;
    const uint8_t * restrict tile_src    = state->src + (size_t) start_tile * tile_stride;
    __fp16 * restrict        dst_ptr     = state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS;

    HVX_Vector v_sc    = hvx_vmem(tile_src + 512);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t t = start_tile; t + 1u < end_tile; ++t) {
        HVX_Vector v_sc_next    = hvx_vmem(tile_src + tile_stride + 512);
        HVX_Vector v_scale_next = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_next, v_sc_next, -2));
        dequantize_iq4_nl_fp16_tile_step(tile_src, dst_ptr, v_scale, mask_h4, v_lut);
        v_scale   = v_scale_next;
        tile_src += tile_stride;
        dst_ptr  += HTP_MM_HMX_TILE_N_ELMS;
    }
    dequantize_iq4_nl_fp16_tile_step(tile_src, dst_ptr, v_scale, mask_h4, v_lut);
}
#endif

#ifdef Q4_IQ4NL_WITH_HMX_INT
static inline void rescale_iq4_nl_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict    tile_dst,
        HVX_Vector               v_m_b4,
        HVX_Vector               mask_0f,
        HVX_Vector               v_lut,
        HVX_Vector * restrict    v_sum_w,
        HVX_Vector * restrict    v_l1_w) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_q0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq, mask_0f), v_lut, 0);
        HVX_Vector v_q1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq, 4), v_lut, 0);
        int_hmx_rescale_pair_wb(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
    }
}

static __attribute__((always_inline)) inline void rescale_iq4_nl_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict       dst_wt,
        size_t                   dst_tile_stride,
        float * restrict         dst_scales,
        HVX_Vector * restrict    bias_out,
        uint32_t                 tiles_per_group) {
    assert(tiles_per_group >= 2u && (tiles_per_group & 1u) == 0u);

    const size_t     tile_stride = q4_type_get_tile_padded_size(HTP_TYPE_IQ4_NL);
    const size_t     dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut       = *(const HVX_Vector *) kvalues_iq4nl_lut;

    HVX_Vector v_max_sc = int_hmx_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector *    tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0u; kt + 1u < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_iq4_nl_tile_step(tile_src, tile_dst, v_m_b4, mask_0f, v_lut, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_iq4_nl_tile_step(tile_src, tile_dst, v_m_b4, mask_0f, v_lut, &v_sum_w, &v_l1_w);

    emit_int_hmx_scales_and_bias(v_max_sf, 128.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(iq4_nl)

static __attribute__((noinline, unused)) void rescale_iq4_nl_weight_subblock_range(
        const uint8_t * restrict src_base,
        uint8_t * restrict       dst_wt,
        size_t                   dst_tile_stride,
        uint32_t                 tiles_per_group,
        uint32_t                 kt_lo,
        uint32_t                 kt_hi,
        HVX_Vector * restrict    max_sf_out,
        HVX_Vector * restrict    sum_w_out,
        HVX_Vector * restrict    l1_w_out) {
    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride = q4_type_get_tile_padded_size(HTP_TYPE_IQ4_NL);
    const size_t     dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut       = *(const HVX_Vector *) kvalues_iq4nl_lut;

    HVX_Vector v_max_sc = int_hmx_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector *    tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_iq4_nl_tile_step(tile_src, tile_dst, v_m_b4, mask_0f, v_lut, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_iq4_nl_tile_step(tile_src, tile_dst, v_m_b4, mask_0f, v_lut, &v_sum_w, &v_l1_w);

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
#endif

// --- flash-attn-ops.h ---

#define HTP_FA_HMX_TILE_SIZE   2048
#define HMX_FP16_TILE_SIZE     2048
#define HMX_FP16_TILE_N_ROWS   32
#define HMX_FP16_TILE_N_COLS   32
#define HMX_FP16_TILE_N_ELMS   1024

#define HMX_FA_DMA_CACHE_SIZE  4
#define HTP_FA_M_INITIAL_VAL  -10000.0f
#define FA_MAX_KV_BLOCKS       2048
#define FA_MIN_KV_BLOCKS       3
#define FA_MAX_ROW_TILES       128

struct hmx_fa_vtcm_layout {
    size_t off_q_tiles;
    size_t off_q_dma;
    size_t off_o_tiles[2];
    size_t off_k_fp16[2];
    size_t off_v_fp16[2];
    size_t off_k_q8[2];
    size_t off_v_q8[2];
    size_t off_k_d[2];
    size_t off_v_d[2];
    size_t off_k_tiles[2];
    size_t off_v_tiles[2];
    size_t off_s_tiles[2];
    size_t off_p_tiles[2];
    size_t off_d_tiles[2];
    size_t off_m_vec;
    size_t off_l_vec;
    size_t off_row_bufs;
    size_t off_hmx_scales_id;
    size_t off_hmx_scales_qk;
    size_t off_mask_buf;

    size_t q_tile_bytes;
    size_t o_tile_bytes;
    size_t k_tile_bytes;
    size_t s_tile_bytes;
    size_t d_tile_bytes;
    size_t m_line_bytes;
    size_t m_buf_slot_bytes;
    size_t col_vec_bytes;
    size_t group_b_bytes;

    size_t row_buf_stride;
    size_t mask_buf_row_stride;

    bool   pipeline;
    size_t total_bytes;
};

static inline void hmx_fa_vtcm_layout_build(
        struct hmx_fa_vtcm_layout * L,
        size_t gqa_factor, size_t DK, size_t DV,
        size_t Br, size_t Bc, size_t n_hvx, bool pipeline, bool kv_is_q8) {
    const size_t g_br         = hex_align_up(gqa_factor * Br, HMX_FP16_TILE_N_ROWS);
    const size_t q_tile_size  = hex_align_up(g_br * DK * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t o_tile_size  = hex_align_up(g_br * DV * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t k_tile_size  = hex_align_up(Bc   * DK * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t v_tile_size  = hex_align_up(Bc   * DV * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t s_tile_size  = hex_align_up(g_br * Bc * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    const size_t d_tile_size  = (g_br / HMX_FP16_TILE_N_ROWS) * HTP_FA_HMX_TILE_SIZE;

    const size_t q_dma_size   = hex_align_up(g_br * hex_smax(DK, DV) * sizeof(__fp16), 128);
    const size_t k_dma_size   = hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 128);
    const size_t v_dma_size   = hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 128);
    const size_t k_q8_size    = hex_align_up(Bc * DK, 128);
    const size_t v_q8_size    = hex_align_up(Bc * DV, 128);
    const size_t kv_d_size    = hex_align_up(Bc * (DK / 32) * sizeof(__fp16) + 128u, 128);
    const size_t col_vec_size = hex_align_up((g_br >> 4) * 128u, 256);
    const size_t row_vec_size = hex_align_up(Bc   * sizeof(__fp16), 256);
    const size_t m_line_size  = hex_align_up(Bc   * sizeof(__fp16), 128);
    const size_t m_buf_slot   = hex_align_up(Br * m_line_size, 256);
    const size_t m_buf_size   = m_buf_slot * HMX_FA_DMA_CACHE_SIZE;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_q_tiles,       q_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[0],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_o_tiles[1],    o_tile_size);
    VTCM_LAYOUT_ALLOC(off, off_d_tiles[0],    d_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_d_tiles[1], d_tile_size, pipeline);

    size_t off_group_b_c = hex_align_up(off, HTP_FA_HMX_TILE_SIZE);

    size_t off_group_b = off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_b, off_k_tiles[0],    k_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_k_tiles[1], k_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_v_tiles[0],    v_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_v_tiles[1], v_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_s_tiles[0],    s_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_s_tiles[1], s_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_p_tiles[0],    s_tile_size);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_p_tiles[1], s_tile_size, pipeline);
    VTCM_LAYOUT_ALLOC(off_group_b, off_row_bufs,      row_vec_size * 4 * n_hvx);

    const size_t group_b_size = off_group_b - off_group_b_c;

    size_t off_group_c = off_group_b_c;
    VTCM_LAYOUT_ALLOC(off_group_c, off_q_dma,         q_dma_size);

    const size_t group_c_size = off_group_c - off_group_b_c;

    off = off_group_b_c + hex_smax(group_b_size, group_c_size);

    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_fp16[0], k_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_fp16[1], k_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_fp16[0], v_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_fp16[1], v_dma_size, !kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_q8[0], k_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_q8[1], k_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_q8[0], v_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_q8[1], v_q8_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_d[0],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_k_d[1],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_d[0],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off, off_v_d[1],  kv_d_size, kv_is_q8);
    VTCM_LAYOUT_ALLOC(off, off_m_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_l_vec,         col_vec_size);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_id, 256);
    VTCM_LAYOUT_ALLOC(off, off_hmx_scales_qk, 256);
    VTCM_LAYOUT_ALLOC(off, off_mask_buf,      m_buf_size);

    L->q_tile_bytes        = q_tile_size;
    L->o_tile_bytes        = o_tile_size;
    L->k_tile_bytes        = k_tile_size;
    L->col_vec_bytes       = col_vec_size;
    L->s_tile_bytes        = s_tile_size;
    L->d_tile_bytes        = (pipeline ? 2u : 1u) * d_tile_size;
    L->m_line_bytes        = m_line_size;
    L->m_buf_slot_bytes    = m_buf_slot;
    L->group_b_bytes       = group_b_size;
    L->row_buf_stride      = row_vec_size / 128;
    L->mask_buf_row_stride = m_line_size / sizeof(__fp16);
    L->pipeline            = pipeline;
    L->total_bytes         = off;
}

// --- gated-delta-net-ops.h ---

#define HTP_GDN_CHUNK_SIZE 64

// --- qwen4-hmx.h ---

static inline bool q4_is_int_hmx_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0 || wtype == HTP_TYPE_IQ4_NL ||
           wtype == HTP_TYPE_Q8_0 || wtype == HTP_TYPE_Q6_K;
}

#if defined(__hexagon__)
struct htp_context;

typedef struct {
    __fp16 *        output;
    const __fp16 *  activation;
    const __fp16 *  weight;
    const __fp16 *  scales;
    const uint8_t * weight_bias;
    uint32_t        n_row_tiles;
    uint32_t        n_col_tiles;
    uint32_t        n_dot_tiles;
    uint32_t        n_groups;
} q4_hmx_job_t;

void q4_hmx_submit_matmul(
    struct htp_context * ctx,
    q4_hmx_job_t *       job,
    __fp16 *             output,
    const __fp16 *       activation,
    const __fp16 *       weight,
    const __fp16 *       scales,
    uint32_t             n_row_tiles,
    uint32_t             n_col_tiles,
    uint32_t             n_dot_tiles
);

void q4_hmx_init_type_tables(void);

void q4_hmx_init_unit_scales(__fp16 * vtcm_scales);

bool q4_hmx_weight_needs_dequant(int weight_type, bool is_tiled);

void q4_hmx_dequant_tiled_weight_chunk(
    struct htp_context *  ctx,
    __fp16 *              vtcm_dst,
    const void *          weight_src_vtcm,
    uint32_t              n_cols,
    uint32_t              k_block,
    int                   weight_type,
    struct fastdiv_values n_k_tiles_div
);

void q4_hmx_submit_matmul_w8a8(
    struct htp_context * ctx,
    q4_hmx_job_t *       job,
    void *               output,
    const void *         activation,
    const void *         weight_buf,
    size_t               weight_bias_offset,
    uint32_t             n_row_tiles_64,
    uint32_t             n_col_tiles,
    uint32_t             n_dot_tiles,
    uint32_t             n_groups
);

void q4_hmx_rescale_int_weight_chunk(
    struct htp_context *          ctx,
    void *                        vtcm_weight_buf,
    size_t                        weight_bias_offset,
    size_t                        weight_scales_offset,
    const void *                  weight_src_raw,
    uint32_t                      n_cols,
    uint32_t                      k_block,
    uint32_t                      n_groups,
    const struct fastdiv_values * n_groups_div,
    uint32_t                      aligned_tile_size,
    int                           weight_type
);

// Quantize FP16 row [K] in VTCM to tiled Q8_0 activation in VTCM (K must be multiple of 128)
void q4_quant_act_q8_0_tiled(const __fp16 * src_f16, uint8_t * dst_q8_tiled, uint32_t K);

// Pre-resolved per-layer MoE expert dispatch plan (initialized once at session start)
typedef struct {
    const void * gate_dot;
    const void * up_dot;
    const void * down_dot;
    uint32_t     gate_ts;
    uint32_t     gate_ats;
    uint32_t     up_ts;
    uint32_t     up_ats;
    uint32_t     down_ts;
    uint32_t     down_ats;
    bool         hvx_q8_supported;
} q4_exp_plan;

void q4_resolve_exp_plan(const q4_exp_layout * el, q4_exp_plan * out);

// Check if weight type is supported by the VTCM-resident Q8_0-act HVX MoE expert fast path
bool q4_moe_type_supported_hvx_q8(uint32_t w_type);

// Check if weight type is supported by the W8A8 HMX path
bool q4_moe_type_supported_hmx_w8a8(uint32_t w_type);

// In-VTCM SwiGLU: g_buf[i] = silu(g_buf[i]) * u_buf[i] for M * ff elements
void q4_moe_swiglu_vtcm(struct htp_context * ctx, __fp16 * g_buf, const __fp16 * u_buf, uint32_t M, uint32_t ff);

// Accumulate weighted FP16 rows from VTCM into acc_f32_addr[tok_indices[m], 2048]
void q4_moe_accum_rows_vtcm(
    struct htp_context * ctx,
    uint64_t             acc_f32_addr,
    const __fp16 *       vtcm_out_f16,
    uint8_t *            vtcm_work,
    const uint32_t *     tok_indices,
    const float *        weights,
    uint32_t             M
);

// Pre-quantize x_in[T, 2048] FP16 once per MoE layer to W8A8 u8 rows + per-row scales (v81+)
void q4_moe_prequant_x_w8a8(
    struct htp_context * ctx,
    uint64_t             x_f16_addr,
    uint64_t             x_u8_addr,
    float *              x_da_out,
    uint32_t             T
);

// Fused VTCM-resident W8A8 HMX MoE expert (Gate + Up + SwiGLU + Down) for M > 4.
// If x_u8_addr != 0 && x_da != NULL, gathers pre-quantized u8 activations instead of FP16.
// Returns HTP_STATUS_OK on success, or -1 if VTCM is too small (caller falls back).
int q4_moe_expert_vtcm_hmx_w8a8(
    struct htp_context * ctx,
    uint64_t             gate_addr,
    uint64_t             up_addr,
    uint64_t             down_addr,
    uint32_t             gate_type,
    uint32_t             up_type,
    uint32_t             down_type,
    uint64_t             x_in_addr,
    uint64_t             x_u8_addr,
    const float *        x_da,
    uint64_t             acc_f32_addr,
    const uint32_t *     tok_indices,
    const float *        tok_weights,
    uint32_t             M
);

// Fused VTCM-resident MoE expert (Gate + Up + SwiGLU + Down) for M <= 4.
// vtcm_x_q8 holds tiled Q8_0 activations indexed by act_indices[m] * x_tok_stride.
// If vtcm_acc_f32 != NULL, accumulates (or overwrites if overwrite_acc) weighted output into vtcm_acc_f32[acc_indices[m], 2048].
// Otherwise writes FP16 down output [M, 2048] into vtcm_down_f16.
int q4_moe_expert_vtcm_hvx(
    struct htp_context * ctx,
    uint64_t             gate_addr,
    uint64_t             up_addr,
    uint64_t             down_addr,
    const q4_exp_plan *  ep,
    const uint8_t *      vtcm_x_q8,
    uint32_t             x_tok_stride,
    const uint32_t *     act_indices,
    const uint32_t *     acc_indices,
    const float *        tok_weights,
    uint32_t             M,
    float *              vtcm_acc_f32,
    bool                 overwrite_acc,
    __fp16 *             vtcm_down_f16,
    uint8_t *            vtcm_scratch,
    size_t               vtcm_scratch_size
);

// Unified linear projection Y[T, N] = X[T, K] * W[N, K]^T
// X is FP16 in DDR; Y is FP16 (dst_is_f32=false) or F32 (dst_is_f32=true) in DDR.
// Uses HVX tiled GEMV for T <= 4 and HMX tiled GEMM (W8A8 or FP16) for T > 4.
int q4_linear_f16(
    struct htp_context * ctx,
    uint64_t             x_ddr_f16,
    uint64_t             w_addr,
    uint32_t             w_type,
    uint32_t             w_flags,
    uint64_t             dst_ddr,
    uint32_t             T,
    uint32_t             K,
    uint32_t             N,
    bool                 dst_is_f32,
    bool                 use_fp16_hmx
);

static inline int q4_linear_desc(
    struct htp_context * ctx,
    const uint64_t *     weights_addrs,
    const q4_wt_desc *   w,
    uint64_t             x_ddr_f16,
    uint64_t             dst_ddr,
    uint32_t             T,
    bool                 dst_is_f32,
    bool                 use_fp16_hmx) {
    return q4_linear_f16(
        ctx,
        x_ddr_f16,
        weights_addrs[w->slab_idx] + w->off,
        w->type,
        w->flags,
        dst_ddr,
        T,
        w->ne0,
        w->ne1,
        dst_is_f32,
        use_fp16_hmx);
}

int q4_linear_f16_slice(
    struct htp_context * ctx,
    uint64_t             x_ddr_f16,
    uint64_t             w_addr,
    uint32_t             w_type,
    uint32_t             w_flags,
    uint64_t             dst_ddr,
    uint32_t             T,
    uint32_t             K,
    uint32_t             n_start,
    uint32_t             n_count,
    bool                 dst_is_f32,
    bool                 use_fp16_hmx
);

int q4_linear_desc_sharded(
    struct htp_context * ctx,
    const uint64_t *     weights_addrs,
    const q4_wt_desc *   desc,
    uint64_t             x_addr,
    uint64_t             dst_addr,
    uint32_t             T,
    bool                 dst_is_f32,
    bool                 use_fp16_hmx,
    uint64_t             comm_addr,
    uint64_t             comm_slot_bytes,
    uint32_t             n_npu,
    uint32_t             rank,
    uint32_t *           comm_seq
);

uint32_t q4_npu_barrier(
    uint64_t   comm_addr,
    uint32_t   n_npu,
    uint32_t   rank,
    uint32_t * seq
);

int q4_comm_allgather_rows(
    struct htp_context * ctx,
    uint64_t             comm_addr,
    uint64_t             comm_slot_bytes,
    uint32_t             n_npu,
    uint32_t             rank,
    uint32_t *           seq,
    uint64_t             dst_ddr,
    uint32_t             T,
    uint32_t             total_row_bytes,
    uint32_t             slice_byte_off,
    uint32_t             slice_bytes
);

int q4_comm_allreduce_f32(
    struct htp_context * ctx,
    uint64_t             comm_addr,
    uint64_t             comm_slot_bytes,
    uint32_t             n_npu,
    uint32_t             rank,
    uint32_t *           seq,
    uint64_t             ddr_addr,
    float *              vtcm_ptr,
    uint32_t             T,
    uint32_t             n_elems
);

#endif

// --- qwen4-hc.h ---

struct htp_context;

// Broadcast tok_embd[T, 2048] FP16 into 4 HC streams res_hc[T, 4, 2048] FP16
int q4_hc_init(
    struct htp_context * ctx,
    uint64_t             tok_embd_addr,
    uint64_t             res_hc_addr,
    uint32_t             T
);

// Hyper-Connections mix:
//   1. Grouped RMSNorm(4 x 2048) on res_hc -> scratch_xn [T, 8192] FP16
//   2. down_inj (8192 -> 260 or 256) -> scale * 0.25 -> SiLU(lo[0..255]), inj[0..3]
//   3. up (256 -> 8192) -> g[T, 8192] FP16
//   4. x_out[t, d] = 0.25 * sum_s (xn[t, s, d] * sigmoid(g[t, s, d]))
// scratch_xn needs T * 8192 * 2 B; scratch_g needs T * 8192 * 2 B; scratch_lo needs T * 260 * 4 B.
int q4_hc_mix(
    struct htp_context * ctx,
    const uint64_t *     weights_addrs,
    const q4_wt_desc *   w_norm,
    const q4_wt_desc *   w_down_inj,
    const q4_wt_desc *   w_up,
    uint64_t             res_hc_addr,
    uint64_t             x_out_addr,
    uint64_t             inj_out_addr,
    uint64_t             scratch_xn_addr,
    uint64_t             scratch_lo_addr,
    uint64_t             scratch_g_addr,
    uint32_t             T,
    bool                 has_inject,
    bool                 use_fp16_hmx
);

// Residual update: res_hc[t, s, d] += block_out[t, d] * (2 * sigmoid(inj[t, s]))
int q4_hc_combine(
    struct htp_context * ctx,
    uint64_t             block_out_addr,
    uint64_t             inj_addr,
    uint64_t             res_hc_addr,
    uint32_t             T
);

// Final / MTP head mixer (no inject): res_hc[T, 8192] -> x_out[T, 2048]
int q4_hc_head(
    struct htp_context * ctx,
    const uint64_t *     weights_addrs,
    const q4_wt_desc *   w_norm,
    const q4_wt_desc *   w_down,
    const q4_wt_desc *   w_up,
    uint64_t             res_hc_addr,
    uint64_t             x_out_addr,
    uint64_t             scratch_xn_addr,
    uint64_t             scratch_lo_addr,
    uint64_t             scratch_g_addr,
    uint32_t             T,
    bool                 use_fp16_hmx
);

// --- qwen4-gdn.h ---

struct htp_context;

// Snapshot layout inside each rollback slot (snap_base_off + seq * snap_seq_bytes + slot * snap_slot_bytes):
//   [0 .. n_gdn * ssm_seq_bytes)                         : GDN SSM states (FP16)
//   [n_gdn * ssm_seq_bytes .. + n_gdn * conv_seq_bytes)  : GDN conv states (FP16)
//   [... .. + ple_conv_seq_bytes)                        : PLE conv state (FP16)
static inline uint64_t q4_snap_slot_addr(uint64_t state_addr, const q4_state_layout * sl, uint32_t seq_id, uint32_t slot) {
    return state_addr + sl->snap_base_off + (uint64_t) seq_id * sl->snap_seq_bytes + (uint64_t) slot * sl->snap_slot_bytes;
}

static inline uint64_t q4_snap_gdn_ssm_addr(uint64_t state_addr, const q4_state_layout * sl, uint32_t seq_id, uint32_t slot, uint32_t gdn_idx) {
    return q4_snap_slot_addr(state_addr, sl, seq_id, slot) + (uint64_t) gdn_idx * sl->ssm_seq_bytes;
}

static inline uint64_t q4_snap_gdn_conv_addr(uint64_t state_addr, const q4_state_layout * sl, uint32_t seq_id, uint32_t slot, uint32_t gdn_idx) {
    return q4_snap_slot_addr(state_addr, sl, seq_id, slot)
         + (uint64_t) sl->n_gdn_layers * sl->ssm_seq_bytes
         + (uint64_t) gdn_idx * sl->conv_seq_bytes;
}

static inline uint64_t q4_snap_ple_conv_addr(uint64_t state_addr, const q4_state_layout * sl, uint32_t seq_id, uint32_t slot) {
    return q4_snap_slot_addr(state_addr, sl, seq_id, slot)
         + (uint64_t) sl->n_gdn_layers * (sl->ssm_seq_bytes + sl->conv_seq_bytes);
}

// Execute blk.1 PLE (Per-Layer Embedding) gated dilated conv1d residual into res_hc
int q4_ple_execute(
    struct htp_context *    ctx,
    const uint64_t *        weights_addrs,
    const q4_layer_weights * lw,
    const q4_state_layout * sl,
    uint64_t                state_addr,
    uint64_t                ple_in_addr,
    uint64_t                res_hc_addr,
    uint64_t                x_in_addr,
    uint64_t                buf_a_addr,
    uint64_t                buf_b_addr,
    uint64_t                buf_c_addr,
    uint32_t                T,
    uint32_t                seq_id,
    bool                    snap_enable,
    uint32_t                snap_ring_idx,
    bool                    use_fp16_hmx
);

// Execute one GDN layer: qkv_gate + ba -> conv1d/L2 -> recurrence (with optional snapshots) -> gated norm (sigmoid) -> ssm_out -> hc_combine
int q4_gdn_layer(
    struct htp_context *    ctx,
    const uint64_t *        weights_addrs,
    const q4_layer_weights * lw,
    const q4_state_layout * sl,
    uint64_t                state_addr,
    uint64_t                x_in_addr,
    uint64_t                inj_addr,
    uint64_t                res_hc_addr,
    uint64_t                buf_a_addr,
    uint64_t                buf_b_addr,
    uint64_t                buf_c_addr,
    uint64_t                buf_s0_addr,
    uint32_t                gdn_idx,
    uint32_t                T,
    uint32_t                seq_id,
    bool                    snap_enable,
    uint32_t                snap_ring_idx,
    bool                    use_fp16_hmx,
    uint64_t                comm_addr,
    uint64_t                comm_slot_bytes,
    uint32_t                n_npu,
    uint32_t                rank,
    uint32_t *              comm_seq
);

// --- qwen4-attn.h ---

struct htp_context;

// Session-bound attention worker table (selected once at session start by KV format)
typedef struct {
    q4_spmd_fn_t prep_full_worker;
    q4_spmd_fn_t prep_kv_only_worker;
    q4_spmd_fn_t fa_dense_split_worker;
    q4_spmd_fn_t fa_sparse_split_worker;
    bool         kv_is_q8;
} q4_attn_ops;

const q4_attn_ops * q4_attn_get_ops(bool kv_is_q8);

// Build causal FP16 attention mask kq_mask[n_q_padded, n_kv_padded] for HMX FlashAttention prefill
int q4_build_kq_mask(
    struct htp_context * ctx,
    const int32_t *      pos_host,
    const int32_t *      kv_pos_host,
    uint64_t             kq_mask_addr,
    uint32_t             T,
    uint32_t             n_q_padded,
    uint32_t             kv_len,
    uint32_t             n_kv_padded
);

// Execute one Full-Attention + Sparse Indexer (QSA) layer (or MTP blk.40 attention)
int q4_attn_layer(
    struct htp_context *     ctx,
    const uint64_t *         weights_addrs,
    const q4_layer_weights * lw,
    const q4_state_layout *  sl,
    const q4_attn_ops *      ops,
    uint64_t                 state_addr,
    uint64_t                 x_in_addr,
    uint64_t                 inj_addr,
    uint64_t                 res_hc_addr,
    uint64_t                 buf_a_addr,
    uint64_t                 buf_b_addr,
    uint64_t                 buf_c_addr,
    uint64_t                 kq_mask_addr,
    const int32_t *          pos_arr,
    const int32_t *          kv_pos_arr,
    uint32_t                 attn_idx,
    uint32_t                 T,
    uint32_t                 seq_id,
    uint32_t                 kv_slot_base,
    uint32_t                 n_kv_padded,
    bool                     use_fp16_hmx,
    uint64_t                 comm_addr,
    uint64_t                 comm_slot_bytes,
    uint32_t                 n_npu,
    uint32_t                 rank,
    uint32_t *               comm_seq
);

// Update only KV cache + sparse indexer K cache (used for MTP blk.40 catch-up)
int q4_attn_kv_only(
    struct htp_context *     ctx,
    const uint64_t *         weights_addrs,
    const q4_layer_weights * lw,
    const q4_state_layout *  sl,
    const q4_attn_ops *      ops,
    uint64_t                 state_addr,
    uint64_t                 x_in_addr,
    uint64_t                 buf_b_addr,
    uint64_t                 buf_c_addr,
    const int32_t *          pos_arr,
    uint32_t                 attn_idx,
    uint32_t                 T,
    uint32_t                 seq_id,
    uint32_t                 kv_slot_base,
    bool                     use_fp16_hmx
);

// --- qwen4-moe.h ---

struct htp_context;

typedef struct {
    uint32_t req_seq;
    uint32_t ring_seq[2];
    uint32_t ring_uncached_idx;
} q4_moe_doorbell_state;

// Execute one MoE layer (Cache mode, Ring mode, or Pinned mode when pinned_exps_addr != 0)
int q4_moe_layer(
    struct htp_context *     ctx,
    const uint64_t *         weights_addrs,
    const q4_layer_weights * lw,
    const q4_exp_layout *    exp_layout,
    const q4_exp_plan *      exp_plan,
    q4_exp_doorbell *        doorbell,
    q4_moe_doorbell_state *  db_state,
    const uint64_t *         exp_slab_addrs,
    uint32_t                 exp_units_per_slab,
    const uint64_t           exp_ring_addrs[2],
    uint64_t                 pinned_exps_addr,
    uint32_t                 exp_mode,
    uint32_t                 exp_slot_stride,
    uint32_t                 exp_layer_unit_base,
    uint32_t                 exp_layer_unit_step,
    uint32_t *               prefill_hist,
    float                    expert_weights_scale,
    uint64_t                 x_in_addr,
    uint64_t                 inj_addr,
    uint64_t                 res_hc_addr,
    uint64_t                 buf_a_addr,
    uint64_t                 buf_b_addr,
    uint64_t                 buf_c_addr,
    uint64_t                 buf_moe_addr,
    uint32_t                 layer_idx,
    uint32_t                 T,
    bool                     use_fp16_hmx,
    uint64_t                 comm_addr,
    uint64_t                 comm_slot_bytes,
    uint32_t                 n_npu,
    uint32_t                 rank,
    uint32_t *               comm_seq,
    void *                   prof_env
);

// --- qwen4-step.h ---

struct htp_context;

typedef struct {
    struct htp_context *    ctx;
    const q4_weight_dir *   dir;
    const uint64_t *        weights_addrs;
    const uint64_t *        exp_slab_addrs;
    uint32_t                exp_n_slabs;
    uint32_t                exp_units_per_slab;
    const uint64_t *        exp_ring_addrs;
    bool                    exp_resident;
    const uint32_t *        exp_layer_unit_base;
    const uint32_t *        exp_layer_unit_step;
    uint64_t                state_addr;
    uint64_t                scratch_addr;
    uint8_t *               io_base;
    const q4_state_layout * state_layout;
    const q4_io_layout *    io;
    uint32_t                exp_slot_stride;
    bool                    use_fp16_hmx;
    const q4_attn_ops *     attn_ops;
    const q4_exp_plan *     exp_plans;
    const q4_exp_plan *     mtp_exp_plan;
    const q4_step_req *     req;
    q4_moe_doorbell_state * db_state;
    uint32_t                n_npu;
    uint32_t                rank;
    uint64_t                comm_addr;
    uint64_t                comm_slot_bytes;
    uint32_t *              comm_seq;
    uint32_t                n_drafted;
    uint32_t                prof_mode;
    q4_stage_prof *         stages;
    uint32_t                n_stages;
} q4_step_env;

typedef struct {
    uint64_t t_us;
    uint64_t cyc;
    uint32_t pmu[Q4_PMU_NCNT];
} q4_stage_snap;

#if defined(__hexagon__)
#include <HAP_perf.h>

static inline void q4_stage_begin(const q4_step_env * env, q4_stage_snap * s) {
    if (!env || env->prof_mode == Q4_PROF_NONE || !env->stages || env->n_stages >= Q4_MAX_STAGES_PER_STEP) {
        return;
    }
    s->t_us = HAP_perf_get_time_us();
    s->cyc  = q4_hex_cycles();
    if (env->prof_mode == Q4_PROF_PMU) {
        q4_hex_read_pmu(s->pmu);
    }
}

static inline void q4_stage_end(
        q4_step_env *         env,
        const q4_stage_snap * s,
        uint16_t              stage_id,
        int16_t               layer,
        uint32_t              aux0,
        uint32_t              aux1) {
    if (!env || env->prof_mode == Q4_PROF_NONE || !env->stages || env->n_stages >= Q4_MAX_STAGES_PER_STEP) {
        return;
    }
    q4_stage_prof * p = &env->stages[env->n_stages++];
    memset(p, 0, sizeof(*p));
    p->stage_id     = stage_id;
    p->layer        = layer;
    p->usecs        = (uint32_t) (HAP_perf_get_time_us() - s->t_us);
    p->cycles_start = s->cyc;
    p->cycles_stop  = q4_hex_cycles();
    p->aux0         = aux0;
    p->aux1         = aux1;
    if (env->prof_mode == Q4_PROF_PMU) {
        uint32_t end_pmu[Q4_PMU_NCNT];
        q4_hex_read_pmu(end_pmu);
        for (uint32_t i = 0u; i < Q4_PMU_NCNT; ++i) {
            p->pmu[i] = end_pmu[i] - s->pmu[i];
        }
    }
}
#endif

uint32_t q4_execute_step(q4_step_env * env);
uint32_t q4_execute_mem_op(q4_step_env * env);
uint32_t q4_execute_mtp_draft(q4_step_env * env);

// --- qwen4-mtp.h ---

// Populate blk.40 KV cache after a prefill chunk (called inside q4_spmd_begin_step/end_step)
int q4_mtp_prefill_catchup(q4_step_env * env, int32_t prev_h_slot);

// Fused greedy accept + blk.40 catch-up + MTP draft at end of q4_execute_step()
int q4_mtp_fused_predraft(q4_step_env * env);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_NPU_H */

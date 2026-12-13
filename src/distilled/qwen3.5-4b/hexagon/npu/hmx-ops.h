#ifndef HMX_OPS_H
#define HMX_OPS_H

#include "htp-base.h"
#include "hvx-ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// HMX tile constants
#define HTP_MM_HMX_TILE_N_COLS        32
#define HTP_MM_HMX_TILE_SIZE          (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS        1024
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE     256
#define HTP_MM_HMX_W8A8_KGROUP        2048u
#define HTP_MM_HMX_W8A8_KGROUP_TILES  64u

// === hmx-utils.h ===

// HMX tile-level inline helpers (FP16 32x32 tile operations).
// Ported from htp-ops-lib/include/dsp/hmx_utils.h. (https://github.com/haozixu/htp-ops-lib)




#define HMX_FP16_TILE_N_ROWS 32
#define HMX_FP16_TILE_N_COLS 32
#define HMX_FP16_TILE_N_ELMS 1024
#define HMX_FP16_TILE_SIZE   2048

// Initialise aligned 256-byte area with scale vector + zero padding.
static inline void hmx_init_column_scales(void *out_scales, HVX_Vector v_scale) {
    volatile HVX_Vector *pv = (HVX_Vector *) out_scales;
    pv[0] = v_scale;
    pv[1] = Q6_V_vzero();
}

// --- Shared scatter offsets and interleave helper ---

// vscatter offsets for fused dequant+transpose: write K-values directly to [K][N] tile.
// word[i] = i*128 maps K-row-pair i to byte offset i*128.
// Column offset (n*4) is added at runtime.  Entries 0..15 cover one tile (region 2047);
// entries 16..31 cover the next adjacent tile (region 4095) - pick region size at the
// call site to scatter into one tile (masked) or two contiguous tiles (unmasked).
static const int32_t hmx_transpose_scatter_offsets[32] __attribute__((aligned(VLEN), unused)) = {
    0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,  8 * 128,  9 * 128,  10 * 128,
    11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128, 16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128,
    22 * 128, 23 * 128, 24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

// Scatter row-major FP16 data (in VTCM scratch) into transposed [K][N] tiles.
// vtcm_src: [n_cols][src_stride] row-major fp16 (only first k elements per row are used)
// vtcm_dst: [n_col_tiles][n_k_tiles][HMX_FP16_TILE_N_ELMS] tile-major interleaved fp16
// Processes rows [start_row, end_row) for multi-thread slicing.
// Full range: start_row=0, end_row=n_cols.
static inline void hmx_interleave_rows_to_tiles(__fp16 * restrict vtcm_dst,
                                            const __fp16 * restrict vtcm_src,
                                            uint32_t n_cols,
                                            uint32_t k,
                                            size_t src_stride,
                                            uint32_t start_row,
                                            uint32_t end_row) {
    assert(k % HMX_FP16_TILE_N_COLS == 0);

    const uint32_t       n_k_tiles     = k / HMX_FP16_TILE_N_COLS;
    const HVX_Vector     v_scat_base   = hvx_vmem(hmx_transpose_scatter_offsets);
    const HVX_Vector     v_scat_step   = Q6_V_vsplat_R(4);
    const HVX_VectorPred q_mask64      = Q6_Q_vsetq_R(64);
    // Each hvx_vmemu load brings 64 fp16 = 128 bytes covering 2 adjacent K-tiles.
    // When n_k_tiles is even, scatter into 2 K-tiles per call (region 4095, no mask)
    // using the upper half of hmx_transpose_scatter_offsets.  Tail one K-tile (when
    // n_k_tiles is odd) falls back to single-tile masked scatter.
    const bool           pair_scatter  = (n_k_tiles & 1) == 0;
    const size_t         pair_region   = (size_t) (2 * HMX_FP16_TILE_SIZE - 1);
    const size_t         single_region = (size_t) (HMX_FP16_TILE_SIZE - 1);
    __builtin_assume(k > 0);
    __builtin_assume(end_row > start_row);

    if (pair_scatter) {
        // Step c by 64 fp16 (two K-tiles per scatter), advance dst by 2 tiles per iter.
        const uint32_t c_step      = 2 * HMX_FP16_TILE_N_COLS;
        const size_t   c_byte_step = (size_t) c_step * sizeof(__fp16);
        const size_t   dst_step    = 2 * (size_t) HMX_FP16_TILE_N_ELMS;
        const uint32_t n_c_iters   = k / c_step;

        for (uint32_t r = start_row; r < end_row; r += 2) {
            const uint32_t   ct             = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r        = r % HMX_FP16_TILE_N_ROWS;
            const bool       row0_valid     = r < n_cols;
            const bool       next_row_valid = (r + 1) < end_row && (r + 1) < n_cols;
            const HVX_Vector v_off0         = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            const HVX_Vector v_off1         = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);

            __fp16 * tile_base = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;
            const uint8_t * p0 = row0_valid ? (const uint8_t *) (vtcm_src + r * src_stride) : NULL;
            const uint8_t * p1 = next_row_valid ? (const uint8_t *) (vtcm_src + (r + 1) * src_stride) : NULL;

            assert(!p0 || hex_is_aligned(p0, 128));
            assert(!p1 || hex_is_aligned(p1, 128));
            assert(c_byte_step % 128 == 0);

            if (p0 && p1) {
                for (uint32_t i = 0; i < n_c_iters; ++i) {
                    HVX_Vector v0 = hvx_vmem(p0); p0 += c_byte_step;
                    HVX_Vector v1 = hvx_vmem(p1); p1 += c_byte_step;
                    Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, v0);
                    Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, v1);
                    tile_base += dst_step;
                }
            } else {
                const HVX_Vector vzero = Q6_V_vzero();
                for (uint32_t i = 0; i < n_c_iters; ++i) {
                    HVX_Vector v0 = p0 ? hvx_vmem(p0) : vzero;
                    if (p0) p0 += c_byte_step;
                    HVX_Vector v1 = p1 ? hvx_vmem(p1) : vzero;
                    if (p1) p1 += c_byte_step;
                    Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off0, v0);
                    Q6_vscatter_RMVwV((size_t) tile_base, pair_region, v_off1, v1);
                    tile_base += dst_step;
                }
            }
        }
    } else {
        // Fallback: scatter one K-tile per call (region 2047, masked).
        const uint32_t c_step      = HMX_FP16_TILE_N_COLS;
        const size_t   c_byte_step = (size_t) c_step * sizeof(__fp16);
        const size_t   dst_step    = (size_t) HMX_FP16_TILE_N_ELMS;
        const uint32_t n_c_iters   = k / c_step;

        for (uint32_t r = start_row; r < end_row; r += 2) {
            const uint32_t   ct             = r / HMX_FP16_TILE_N_ROWS;
            const uint32_t   local_r        = r % HMX_FP16_TILE_N_ROWS;
            const bool       row0_valid     = r < n_cols;
            const bool       next_row_valid = (r + 1) < end_row && (r + 1) < n_cols;
            const HVX_Vector v_off0         = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            const HVX_Vector v_off1         = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);

            __fp16 * tile_base = vtcm_dst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_N_ELMS;
            const uint8_t * p0 = row0_valid ? (const uint8_t *) (vtcm_src + r * src_stride) : NULL;
            const uint8_t * p1 = next_row_valid ? (const uint8_t *) (vtcm_src + (r + 1) * src_stride) : NULL;

            if (p0 && p1) {
                for (uint32_t i = 0; i < n_c_iters; ++i) {
                    HVX_Vector v0 = hvx_vmemu(p0); p0 += c_byte_step;
                    HVX_Vector v1 = hvx_vmemu(p1); p1 += c_byte_step;
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, single_region, v_off0, v0);
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, single_region, v_off1, v1);
                    tile_base += dst_step;
                }
            } else {
                const HVX_Vector vzero = Q6_V_vzero();
                for (uint32_t i = 0; i < n_c_iters; ++i) {
                    HVX_Vector v0 = p0 ? hvx_vmemu(p0) : vzero;
                    if (p0) p0 += c_byte_step;
                    HVX_Vector v1 = p1 ? hvx_vmemu(p1) : vzero;
                    if (p1) p1 += c_byte_step;
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, single_region, v_off0, v0);
                    Q6_vscatter_QRMVwV(q_mask64, (size_t) tile_base, single_region, v_off1, v1);
                    tile_base += dst_step;
                }
            }
        }
    }
    hvx_gather_sync(vtcm_dst);
}

// Interleave row-major FP16 data into column-major tile format.
// Input: [n_rows, head_dim] row-major.  Output: tile[dim_tile][row_tile].
// Processes rows [start_row, end_row) for multi-thread slicing.
// Full range: start_row=0, end_row=n_rows.
static inline void hmx_interleave_cols_to_tiles(__fp16 * restrict tiles_out,
                                            const __fp16 * restrict src,
                                            uint32_t n_rows,
                                            uint32_t head_dim,
                                            size_t src_stride,
                                            uint32_t n_row_tiles,
                                            uint32_t start_row,
                                            uint32_t end_row) {
    __builtin_assume(head_dim > 0);
    const size_t tile_stride_elms = (size_t) n_row_tiles * HMX_FP16_TILE_N_ELMS;

    for (uint32_t r = start_row; r < end_row; r += 2) {
        const bool next_row_valid = (r + 1) < end_row && (r + 1) < n_rows;

        const HVX_Vector * pv_in0 = (const HVX_Vector *) (src + r * src_stride);
        const HVX_Vector * pv_in1 = next_row_valid ? (const HVX_Vector *) (src + (r + 1) * src_stride) : NULL;

        // Row-pair invariants hoisted out of the c loop.
        const uint32_t r0      = r / HMX_FP16_TILE_N_ROWS;
        const uint32_t r1_half = (r % HMX_FP16_TILE_N_ROWS) / 2;

        // tb0 starts at tile (c0=0, r0); tb1 at the adjacent dim-tile (c0=1, r0).
        // Each c step (+= 64) advances both by 2 dim-tiles worth of fp16.
        __fp16 *     tb0     = tiles_out + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        __fp16 *     tb1     = tb0 + tile_stride_elms;
        const size_t tb_step = 2 * tile_stride_elms;

        if (pv_in1) {
            for (uint32_t c = 0; c < head_dim; c += 64) {
                HVX_Vector     v0             = *pv_in0++;
                HVX_Vector     v1             = *pv_in1++;
                HVX_VectorPair vp             = Q6_W_vshuff_VVR(v1, v0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp);
                tb0 += tb_step;
                tb1 += tb_step;
            }
        } else {
            const HVX_Vector vzero = Q6_V_vzero();
            for (uint32_t c = 0; c < head_dim; c += 64) {
                HVX_Vector     v0             = *pv_in0++;
                HVX_VectorPair vp             = Q6_W_vshuff_VVR(vzero, v0, -2);
                ((HVX_Vector *) tb0)[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *) tb1)[r1_half] = Q6_V_hi_W(vp);
                tb0 += tb_step;
                tb1 += tb_step;
            }
        }
    }
}

// --- HMX inline asm macros for load-store packetization ---
#define HMX_LOAD_MPY_F16(act, wt, range)              \
    "{\n"                                             \
    "    activation.hf = mxmem(" act ", " range ")\n" \
    "    weight.hf = mxmem(" wt ", " range ")\n"      \
    "}\n"

#define HMX_LOAD_MPY_DEEP_F16(act, wt, range)              \
    "{\n"                                                  \
    "    activation.hf = mxmem(" act ", " range "):deep\n" \
    "    weight.hf = mxmem(" wt ", " range ")\n"           \
    "}\n"

#define HMX_STORE_AFTER_F16(out, scale_reg) \
    "mxmem(" out ", " scale_reg "):after.hf = acc\n"

#define HMX_SET_BIAS(scales) \
    "bias = mxmem2(" scales ")\n"

#define HMX_CLRACC_F16() \
    "mxclracc.hf\n"

// --- Fixed-point INT HMX inline asm macros and helpers (v73+) ---

#define HMX_CLRACC_INT() \
    "mxclracc\n"

#define HMX_LOAD_MPY_DEEP_U8_S8_SM(act, act_rt, wt, wt_rt)  \
    "{\n"                                                   \
    "    activation.ub = mxmem(" act ", " act_rt "):deep\n" \
    "    weight.b = mxmem(" wt ", " wt_rt ")\n"             \
    "}\n"

#define HMX_LOAD_MPY_DEEP_U8_S8_SM_64C(act, act_rt, wt, wt_rt) \
    "{\n"                                                      \
    "    activation.ub = mxmem(" act ", " act_rt "):deep\n"    \
    "    weight.b = mxmem(" wt ", " wt_rt "):deep\n"           \
    "}\n"

#define HMX_LOAD_MPY_DEEP_U8_S8_CM(act, act_rt, wt, wt_rt)     \
    "{\n"                                                      \
    "    activation.ub = mxmem(" act ", " act_rt "):deep:cm\n" \
    "    weight.b = mxmem(" wt ", " wt_rt ")\n"                \
    "}\n"

#define HMX_LOAD_MPY_DEEP_U8_S8_CM_64C(act, act_rt, wt, wt_rt) \
    "{\n"                                                      \
    "    activation.ub = mxmem(" act ", " act_rt "):deep:cm\n" \
    "    weight.b = mxmem(" wt ", " wt_rt "):deep\n"           \
    "}\n"

#define HMX_CVT_UB_ACC(ctrl) \
    "cvt.ub = acc(" ctrl ")\n"

#define HMX_STORE_CVT_CM(out, range) \
    "mxmem(" out ", " range "):cm = cvt\n"

static inline uint32_t hmx_act_sm_range(uint32_t n_tiles) {
    return 2048u * n_tiles - 1u;
}

static inline uint32_t hmx_out_cm_range(void) {
    return 0x3Fu << 5;
}

static inline uint32_t hmx_wt_b_range(uint32_t n_bytes) {
    return ((n_bytes - 128u) & ~127u) | 0x7Fu;
}

static inline uint32_t hmx_cvt_ctrl(uint32_t bank, uint32_t frac_only, uint32_t sat_mode, uint32_t retain_acc) {
    return (1u << 15) | ((frac_only & 1u) << 14) | ((bank & 3u) << 12) | ((sat_mode & 1u) << 1) | (retain_acc & 1u);
}

static inline void hmx_load_bias_bank(const void * addr, uint32_t bank) {
    uint32_t rs = ((uint32_t) (uintptr_t) addr & ~255u) | (bank & 3u);
    asm volatile("bias = mxmem2(%0)\n" :: "r"(rs) : "memory");
}

// === hmx-int-utils.h ===

#ifndef HMX_W8A8_ACT_TILE_SIZE
#define HMX_W8A8_ACT_TILE_SIZE 2048
#endif

static inline HVX_Vector hvx_vec_f32_to_qf32(HVX_Vector v) {
#if __HVX_ARCH__ >= 81
    return Q6_Vqf32_equals_Vsf(v);
#else
    return Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero());
#endif
}

static inline HVX_Vector hvx_qf32_mul_sf_scalar(HVX_Vector v_sf, uint32_t scalar_sf_bits) {
#if __HVX_ARCH__ >= 79
    return Q6_Vqf32_vmpy_VsfRsf(v_sf, (int32_t) scalar_sf_bits);
#else
    return Q6_Vqf32_vmpy_VsfVsf(v_sf, Q6_V_vsplat_R((int32_t) scalar_sf_bits));
#endif
}

static inline HVX_Vector hmx_qf32_to_i32_zp128(HVX_Vector v_qf) {
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_qf, v_128p5)));
}

static inline void emit_int_hmx_scales_and_bias(
        HVX_Vector v_max_sf,
        float scale_const,
        HVX_Vector v_sum_w,
        HVX_Vector v_l1_w,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out) {

    // |sum_k (a - zp) * w_hat| < 128 * l1_w = (l1_w << 7) <= 32768 * 2^p
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    HVX_Vector v_p       = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_pow2    = Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p);
    HVX_Vector v_rnd     = Q6_Vuw_vlsr_VuwR(v_pow2, 1);
    HVX_Vector v_ib      = Q6_Vw_vadd_VwVw(
        Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), Q6_Vw_vasl_VwR(v_sum_w, 7)),
        v_rnd);

    HVX_Vector v_dw_base       = hvx_vec_mul_f32_f32(v_max_sf, hvx_vec_splat_f32(scale_const));
    HVX_Vector v_pow2_sf       = Q6_Vsf_equals_Vw(v_pow2);
    *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(v_dw_base, v_pow2_sf);

    HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

static inline HVX_Vector int_hmx_scale_qf_from_max_f32(HVX_Vector v_max_sf, float num) {
    HVX_VectorPred q_pos  = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_vec_splat_f32(1e-30f));
    HVX_Vector v_inv_raw  = hvx_vec_inverse_f32(v_max_sf);
    HVX_Vector v_scale_sf = Q6_V_vmux_QVV(q_pos, hvx_vec_mul_f32_f32(v_inv_raw, hvx_vec_splat_f32(num)), Q6_V_vzero());
    return hvx_vec_f32_to_qf32(v_scale_sf);
}

static inline HVX_Vector int_hmx_inv127_from_max_f32(HVX_Vector v_max_sf) {
    return int_hmx_scale_qf_from_max_f32(v_max_sf, 127.0f);
}

static inline void int_hmx_inv127_from_max_f16(
        HVX_Vector v_max_sc,
        HVX_Vector * restrict v_max_sf_out,
        HVX_Vector * restrict v_inv127_qf_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_max_sf        = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_max_sc), v_one_f16)));
    *v_max_sf_out              = v_max_sf;
    *v_inv127_qf_out           = int_hmx_inv127_from_max_f32(v_max_sf);
}

static inline HVX_Vector int_hmx_m_b2_from_sc_qf(HVX_Vector v_sc_qf, HVX_Vector v_inv127_qf) {
    HVX_Vector v_m_u8 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(v_sc_qf, v_inv127_qf));
    HVX_Vector v_m_h  = Q6_Vh_vpacke_VwVw(v_m_u8, v_m_u8);
    return Q6_V_vxor_VV(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(v_m_h, v_m_h)), Q6_Vb_vsplat_R(0x80));
}

static inline HVX_Vector int_hmx_m_b2_from_f16(HVX_Vector v_sc, HVX_Vector v_inv127_qf) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_sc_qf         = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16));
    return int_hmx_m_b2_from_sc_qf(v_sc_qf, v_inv127_qf);
}

static inline HVX_Vector int_hmx_m_b4_from_f16(HVX_Vector v_sc, HVX_Vector v_inv127_qf) {
    return Q6_Vh_vshuff_Vh(int_hmx_m_b2_from_f16(v_sc, v_inv127_qf));
}

static inline void int_hmx_m_b2_pair_from_f16(
        HVX_Vector v_sc,
        HVX_Vector v_inv127_qf,
        HVX_Vector * restrict v_m_b0_out,
        HVX_Vector * restrict v_m_b1_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_VectorPair vp_sc_qf    = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16);
    *v_m_b0_out                = int_hmx_m_b2_from_sc_qf(Q6_V_lo_W(vp_sc_qf), v_inv127_qf);
    *v_m_b1_out                = int_hmx_m_b2_from_sc_qf(Q6_V_hi_W(vp_sc_qf), v_inv127_qf);
}

static inline void int_hmx_m_b4_pair_from_f16(
        HVX_Vector v_sc,
        HVX_Vector v_inv127_qf,
        HVX_Vector * restrict v_m_b0_out,
        HVX_Vector * restrict v_m_b1_out) {
    HVX_Vector v_m0, v_m1;
    int_hmx_m_b2_pair_from_f16(v_sc, v_inv127_qf, &v_m0, &v_m1);
    *v_m_b0_out = Q6_Vh_vshuff_Vh(v_m0);
    *v_m_b1_out = Q6_Vh_vshuff_Vh(v_m1);
}

static inline void int_hmx_store_and_accum_pair(
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector v_W0,
        HVX_Vector v_W1,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    tile_dst[2 * pair_idx + 0] = v_W0;
    tile_dst[2 * pair_idx + 1] = v_W1;

    *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_W0, v_ones_s8), v_W1, v_ones_s8);
    *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_W0), v_ones_s8), Q6_Vb_vabs_Vb(v_W1), v_ones_s8);
}

static inline void int_hmx_rescale_pair_wb(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector     v_neg1_h   = Q6_Vh_vsplat_R(-1);
    HVX_VectorPair vp_tie_adj = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_VectorPair vp_p01     = Q6_Wh_vmpy_VbVb(v_q0, v_m_b4);
    HVX_VectorPair vp_p23     = Q6_Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4);

#if __HVX_ARCH__ >= 79
    HVX_Vector v_W0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p01), Q6_V_lo_W(vp_p01), 7);
    HVX_Vector v_W1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p23), Q6_V_lo_W(vp_p23), 7);
#else
    HVX_Vector v_W0 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p01), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p01), 1));
    HVX_Vector v_W1 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p23), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p23), 1));
#endif
    int_hmx_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}

#if __HVX_ARCH__ >= 81
static inline void pack_hf_quad_to_u8_sm_pair(
        uint8_t * restrict tile_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector hf0,
        HVX_Vector hf1,
        HVX_Vector hf2,
        HVX_Vector hf3) {
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
    HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
    HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);

    ((HVX_Vector *) (tile_base + (size_t) (kt + 0) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8b);
    ((HVX_Vector *) (tile_base + (size_t) (kt + 1) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8b);
}
#endif

// === hmx-fa-kernels.h ===

// HMX-specific parameters, offsets and inner kernels for Flash Attention

// Scatter offsets for diagonal tile: entry[2i] = i*136, entry[2i+1] = i*136+6
// 136 = 4 * 32 + 8 = byte offset to diagonal in a 32x32 fp16 interleaved tile
static const int16_t d_tile_scatter_offsets[64] __attribute__((aligned(128), unused)) = {
    0 * 136,  0 * 136 + 6,
    1 * 136,  1 * 136 + 6,
    2 * 136,  2 * 136 + 6,
    3 * 136,  3 * 136 + 6,
    4 * 136,  4 * 136 + 6,
    5 * 136,  5 * 136 + 6,
    6 * 136,  6 * 136 + 6,
    7 * 136,  7 * 136 + 6,
    8 * 136,  8 * 136 + 6,
    9 * 136,  9 * 136 + 6,
    10 * 136, 10 * 136 + 6,
    11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6,
    13 * 136, 13 * 136 + 6,
    14 * 136, 14 * 136 + 6,
    15 * 136, 15 * 136 + 6,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
};
// Inner HMX tile computation kernels

static inline void hmx_fa_qk_dot_tile(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    size_t         n_dot_tiles
) {
    if (n_dot_tiles == 2) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 4) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 3 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 3 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 8) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            HMX_LOAD_MPY_F16("%9", "%10", "%0")
            HMX_LOAD_MPY_F16("%11", "%12", "%0")
            HMX_LOAD_MPY_F16("%13", "%14", "%0")
            HMX_LOAD_MPY_F16("%15", "%16", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 1 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 3 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 3 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 4 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 4 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 5 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 5 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 6 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 6 * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 7 * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 7 * HMX_FP16_TILE_N_ELMS)
        );
    } else {
        for (size_t k = 0; k < n_dot_tiles; ++k) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(row_tiles), "r"(col_tiles)
            );
            row_tiles += HMX_FP16_TILE_N_ELMS;
            col_tiles += HMX_FP16_TILE_N_ELMS;
        }
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(out_tile), "r"(0)
        : "memory"
    );
}


static inline void hmx_fa_o_norm_tile(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    __fp16 *       o_out
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_out), "r"(0)
        : "memory"
    );
}

// === hmx-mm-kernels-tiled-fp.h ===

// MXFP4 dequantization LUT: maps 4-bit index to fp16 mantissa value
// --- tiled format dequantizers ---

typedef struct tiled_dequantize_state tiled_dequantize_state_t;
typedef void (*tiled_dequant_task_fn_t)(const tiled_dequantize_state_t * state, uint32_t start_tile, uint32_t end_tile);

struct tiled_dequantize_state {
    __fp16                  * dst;
    const uint8_t           * src;
    tiled_dequant_task_fn_t   task_fn;

    uint32_t                  n_tot_tiles;
    uint32_t                  n_tiles_per_task;
    uint32_t                  n_tasks;
};

static inline void dequantize_q4_0_fp16_tile_step(
        const uint8_t * restrict tile_src,
        __fp16 * restrict dst_ptr,
        HVX_Vector v_scale,
        HVX_Vector mask_h4,
        HVX_Vector i8) {

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq     = hvx_vmem(tile_src + i * 128);
        HVX_Vector     v_lo   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, mask_h4), i8);
        HVX_Vector     v_hi   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), i8);
        HVX_VectorPair vp_lo  = Q6_Wh_vunpack_Vb(v_lo);
        HVX_VectorPair vp_k0  = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_lo), Q6_V_lo_W(vp_lo), -4);
        HVX_VectorPair vp_hi  = Q6_Wh_vunpack_Vb(v_hi);
        HVX_VectorPair vp_k1  = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_hi), Q6_V_lo_W(vp_hi), -4);

        hvx_vmem(dst_ptr + (4 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k0)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k0)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k1)), v_scale));
        hvx_vmem(dst_ptr + (4 * i + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k1)), v_scale));
    }
}

// Dequantize a single tile from tiled weight data (already in VTCM) to tile-major FP16.
static __attribute__((unused)) void dequantize_tiled_weight_to_fp16_task_q4_0(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    if (start_tile >= end_tile) {
        return;
    }

    const size_t          tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q4_0);
    const HVX_Vector      mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector      i8          = Q6_Vb_vsplat_R(8);
    const uint8_t * restrict tile_src = state->src + (size_t) start_tile * tile_stride;
    __fp16 * restrict        dst_ptr  = state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS;

    HVX_Vector v_sc    = hvx_vmem(tile_src + 512);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t t = start_tile; t + 1 < end_tile; t++) {
        HVX_Vector v_sc_next    = hvx_vmem(tile_src + tile_stride + 512);
        HVX_Vector v_scale_next = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_next, v_sc_next, -2));
        dequantize_q4_0_fp16_tile_step(tile_src, dst_ptr, v_scale, mask_h4, i8);
        v_scale   = v_scale_next;
        tile_src += tile_stride;
        dst_ptr  += HTP_MM_HMX_TILE_N_ELMS;
    }
    dequantize_q4_0_fp16_tile_step(tile_src, dst_ptr, v_scale, mask_h4, i8);
}

static inline void dequantize_q4_1_wb_fp16_tile_step(
        const uint8_t * restrict tile_src,
        __fp16 * restrict dst_ptr,
        HVX_Vector v_scale,
        HVX_Vector v_offset,
        HVX_Vector mask_h4) {

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq    = hvx_vmem(tile_src + i * 128);
        HVX_Vector     v_lo  = Q6_V_vand_VV(vq, mask_h4);
        HVX_Vector     v_hi  = Q6_Vub_vlsr_VubR(vq, 4);
        HVX_VectorPair vp_lo = Q6_Wh_vunpack_Vb(v_lo);
        HVX_VectorPair vp_k0 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_lo), Q6_V_lo_W(vp_lo), -4);
        HVX_VectorPair vp_hi = Q6_Wh_vunpack_Vb(v_hi);
        HVX_VectorPair vp_k1 = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_hi), Q6_V_lo_W(vp_hi), -4);

        hvx_vmem(dst_ptr + (4 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k0)), v_scale), v_offset));
        hvx_vmem(dst_ptr + (4 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k0)), v_scale), v_offset));
        hvx_vmem(dst_ptr + (4 * i + 2) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k1)), v_scale), v_offset));
        hvx_vmem(dst_ptr + (4 * i + 3) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k1)), v_scale), v_offset));
    }
}

static __attribute__((unused)) void dequantize_tiled_weight_to_fp16_task_q4_1_wb(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    if (start_tile >= end_tile) {
        return;
    }

    const size_t          tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q4_1);
    const HVX_Vector      mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const uint8_t * restrict tile_src = state->src + (size_t) start_tile * tile_stride;
    __fp16 * restrict        dst_ptr  = state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS;

    HVX_Vector     v_dm     = hvx_vmem(tile_src + 512);
    HVX_VectorPair dm_deal  = Q6_W_vdeal_VVR(v_dm, v_dm, -2);
    HVX_Vector     v_scale  = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(dm_deal), Q6_V_lo_W(dm_deal), -2));
    HVX_Vector     v_offset = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(dm_deal), Q6_V_hi_W(dm_deal), -2));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t t = start_tile; t + 1 < end_tile; t++) {
        HVX_Vector     v_dm_next     = hvx_vmem(tile_src + tile_stride + 512);
        HVX_VectorPair dm_deal_next  = Q6_W_vdeal_VVR(v_dm_next, v_dm_next, -2);
        HVX_Vector     v_scale_next  = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(dm_deal_next), Q6_V_lo_W(dm_deal_next), -2));
        HVX_Vector     v_offset_next = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(dm_deal_next), Q6_V_hi_W(dm_deal_next), -2));
        dequantize_q4_1_wb_fp16_tile_step(tile_src, dst_ptr, v_scale, v_offset, mask_h4);
        v_scale   = v_scale_next;
        v_offset  = v_offset_next;
        tile_src += tile_stride;
        dst_ptr  += HTP_MM_HMX_TILE_N_ELMS;
    }
    dequantize_q4_1_wb_fp16_tile_step(tile_src, dst_ptr, v_scale, v_offset, mask_h4);
}

static inline void dequantize_q8_0_fp16_tile_step(
        const uint8_t * restrict tile_src,
        __fp16 * restrict dst_ptr,
        HVX_Vector v_scale) {

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        HVX_VectorPair vp16 = Q6_Wh_vunpack_Vb(hvx_vmem(tile_src + i * 128));
        HVX_VectorPair vp_k = Q6_W_vdeal_VVR(Q6_V_hi_W(vp16), Q6_V_lo_W(vp16), -4);
        hvx_vmem(dst_ptr + (2 * i + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k)), v_scale));
        hvx_vmem(dst_ptr + (2 * i + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k)), v_scale));
    }
}

static __attribute__((unused)) void dequantize_tiled_weight_to_fp16_task_q8_0(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    if (start_tile >= end_tile) {
        return;
    }

    const size_t          tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q8_0);
    const uint8_t * restrict tile_src = state->src + (size_t) start_tile * tile_stride;
    __fp16 * restrict        dst_ptr  = state->dst + (size_t) start_tile * HTP_MM_HMX_TILE_N_ELMS;

    HVX_Vector v_sc    = hvx_vmem(tile_src + 1024);
    HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t t = start_tile; t + 1 < end_tile; t++) {
        HVX_Vector v_sc_next    = hvx_vmem(tile_src + tile_stride + 1024);
        HVX_Vector v_scale_next = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_next, v_sc_next, -2));
        dequantize_q8_0_fp16_tile_step(tile_src, dst_ptr, v_scale);
        v_scale   = v_scale_next;
        tile_src += tile_stride;
        dst_ptr  += HTP_MM_HMX_TILE_N_ELMS;
    }
    dequantize_q8_0_fp16_tile_step(tile_src, dst_ptr, v_scale);
}

// Compact 32x256 Q6_K superblock (6720 B, padded 6784 B): 8 sub-tiles of 6-bit weights + int8 sub-scales + fp16 d.
// Each superblock produces 8 HMX FP16 tiles.
static __attribute__((unused)) void dequantize_tiled_weight_to_fp16_task_q6_k(
        const tiled_dequantize_state_t *state,
        uint32_t start_tile, uint32_t end_tile) {

    const size_t          tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q6_K);
    const HVX_Vector      mask_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector      mask_03     = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector      i32         = Q6_Vb_vsplat_R(32);
    const HVX_VectorPred  q64         = Q6_Q_vsetq_R(64);
    const uint8_t * restrict sb_src   = state->src + (size_t) start_tile * tile_stride;
    __fp16 * restrict        dst_ptr  = state->dst + (size_t) start_tile * 8u * HTP_MM_HMX_TILE_N_ELMS;

    for (uint32_t t = start_tile; t < end_tile; t++) {
        const HVX_Vector * vp     = (const HVX_Vector *) sb_src;
        const HVX_Vector   v_d    = vp[52];
        const HVX_Vector   v_dp   = Q6_V_vmux_QVV(q64, v_d, Q6_V_vror_VR(v_d, 64));

        for (uint32_t s = 0; s < 8; s++) {
            const HVX_Vector *   vptr  = vp + s * 6u;
            const HVX_VectorPair sc_p  = Q6_Wh_vunpack_Vb(vp[48 + (s >> 1)]);
            const HVX_Vector     sc_i  = (s & 1u) ? Q6_V_hi_W(sc_p) : Q6_V_lo_W(sc_p);
            const HVX_Vector     v_sc  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(sc_i), v_dp));

            HVX_Vector v_sc_k16  = Q6_V_vror_VR(v_sc, 64);
            HVX_Vector v_scale_k0  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));
            HVX_Vector v_scale_k16 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc_k16, v_sc_k16, -2));

            #pragma unroll
            for (int g = 0; g < 8; g++) {
                const HVX_Vector v_scale = (g < 4) ? v_scale_k0 : v_scale_k16;
                HVX_Vector       v_q     = unpack_q6_k_group(vptr, g, mask_0f, mask_03, i32);
                HVX_VectorPair   vp16    = Q6_Wh_vunpack_Vb(v_q);
                HVX_VectorPair   vp_k    = Q6_W_vdeal_VVR(Q6_V_hi_W(vp16), Q6_V_lo_W(vp16), -4);

                hvx_vmem(dst_ptr + (2 * g + 0) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_k)), v_scale));
                hvx_vmem(dst_ptr + (2 * g + 1) * 64) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_k)), v_scale));
            }
            dst_ptr += HTP_MM_HMX_TILE_N_ELMS;
        }
        sb_src += tile_stride;
    }
}

// Q2_0 stores codes 0..3 (value code - 1) and one fp16 scale per row, see HTP_MM_WEIGHT_TILE_SIZE_Q2_0.
// --- End tiled dequantizers ---

// dot-chunk functions require external HMX lock

static __attribute__((unused)) void core_dot_chunk_fp16_short(__fp16 *restrict output, const __fp16 *restrict activation,
                                const __fp16 *restrict weight, const __fp16 *restrict scales,
                                uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    __builtin_assume(n_dot_tiles <= 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;
    const uint32_t range = 2048u * n_dot_tiles - 1;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            asm volatile(HMX_CLRACC_F16());
            asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_base), "r"(col_base));
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");
            col_base += dot_stride;
            out_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

static __attribute__((unused)) void core_dot_chunk_fp16(__fp16 *restrict output, const __fp16 *restrict activation,
                          const __fp16 *restrict weight, const __fp16 *restrict scales,
                          uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
    if (n_dot_tiles <= 32) {
        core_dot_chunk_fp16_short(output, activation, weight, scales, n_row_tiles, n_col_tiles, n_dot_tiles);
        return;
    }
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 32);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)scales));

    const size_t dot_stride = n_dot_tiles * HTP_MM_HMX_TILE_N_ELMS;

    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 *row_base = activation + r * dot_stride;
        const __fp16 *col_base = weight;
        __fp16 *out_tile = output + r * n_col_tiles * HTP_MM_HMX_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            const __fp16 *row_tiles = row_base;
            const __fp16 *col_tiles = col_base;

            asm volatile(HMX_CLRACC_F16());

            const uint32_t n_loops = n_dot_tiles / 32;
            const uint32_t rem = n_dot_tiles % 32;

            for (uint32_t l = 0; l < n_loops; ++l) {
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(65535), "r"(row_tiles), "r"(col_tiles));
                row_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
                col_tiles += 32 * HTP_MM_HMX_TILE_N_ELMS;
            }

            if (rem > 0) {
                const uint32_t range = 2048u * rem - 1;
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(range), "r"(row_tiles), "r"(col_tiles));
            }

            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out_tile), "r"(0) : "memory");

            col_base += dot_stride;
            out_tile += HTP_MM_HMX_TILE_N_ELMS;
        }
    }
}

// === hmx-mm-kernels-tiled-int.h ===

// --- INT HMX W8A8 SM kernels ---


typedef void (*int_rescale_superblock_fn_t)(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group);

typedef void (*int_rescale_subblock_fn_t)(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out);

typedef struct __attribute__((aligned(128))) {
    HVX_Vector   max_sf;
    HVX_Vector   sum_w;
    HVX_Vector   l1_w;
    float *      dst_scales;
    HVX_Vector * bias_out;
    uint32_t     unit_idx;
} int_weight_rescale_partial_t;

typedef struct {
    int_rescale_superblock_fn_t    rescale_2k_fn;
    int_rescale_superblock_fn_t    rescale_tail_fn;
    int_rescale_subblock_fn_t      rescale_range_fn;
    float                          scale_mul;
    uint8_t *                      dst_wt_base;
    uint8_t *                      dst_bias_base;
    float *                        dst_scales_base;
    const uint8_t *                src_raw;
    int_weight_rescale_partial_t * partials;
    uint32_t *                     part_count;
    uint32_t                       n_col_tiles;
    uint32_t                       n_k_tiles;
    uint32_t                       n_groups;
    uint32_t                       tail_tiles;
    uint32_t                       aligned_tile_size;
    uint32_t                       raw_shift;
    uint32_t                       n_tot_units;
    uint32_t                       n_units_per_task;
    uint32_t                       n_tasks;
    struct fastdiv_values          n_groups_div;
} int_weight_rescale_state_t;

#define DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(NAME)                                                    \
static __attribute__((noinline, unused)) void rescale_##NAME##_weight_superblock_2k(                    \
        const uint8_t * restrict src_base,                                                              \
        uint8_t * restrict dst_wt,                                                                      \
        size_t dst_tile_stride,                                                                         \
        float * restrict dst_scales,                                                                    \
        HVX_Vector * restrict bias_out,                                                                 \
        uint32_t tiles_per_group) {                                                                     \
    (void) tiles_per_group;                                                                             \
    rescale_##NAME##_weight_superblock_impl(                                                            \
        src_base, dst_wt, dst_tile_stride, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES);         \
}                                                                                                       \
static __attribute__((noinline, unused)) void rescale_##NAME##_weight_superblock_tail(                  \
        const uint8_t * restrict src_base,                                                              \
        uint8_t * restrict dst_wt,                                                                      \
        size_t dst_tile_stride,                                                                         \
        float * restrict dst_scales,                                                                    \
        HVX_Vector * restrict bias_out,                                                                 \
        uint32_t tiles_per_group) {                                                                     \
    rescale_##NAME##_weight_superblock_impl(                                                            \
        src_base, dst_wt, dst_tile_stride, dst_scales, bias_out, tiles_per_group);                      \
}

static inline HVX_Vector int_hmx_scan_max_f16_scales(
        const uint8_t * restrict src_base,
        size_t tile_stride,
        size_t scale_offset,
        uint32_t tiles_per_group) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max0 = Q6_V_vzero();
    HVX_Vector v_max1 = Q6_V_vzero();
    const uint8_t * sc_ptr = src_base + scale_offset;
    for (uint32_t kt = 0; kt < tiles_per_group; kt += 2) {
        HVX_Vector v_sc0 = Q6_V_vand_VV(hvx_vmem(sc_ptr), v_abs_mask);
        HVX_Vector v_sc1 = Q6_V_vand_VV(hvx_vmem(sc_ptr + tile_stride), v_abs_mask);
        v_max0 = Q6_Vhf_vmax_VhfVhf(v_max0, v_sc0);
        v_max1 = Q6_Vhf_vmax_VhfVhf(v_max1, v_sc1);
        sc_ptr += 2 * tile_stride;
    }
    return Q6_Vhf_vmax_VhfVhf(v_max0, v_max1);
}

static inline void rescale_q4_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_f0,
        HVX_Vector sign_88,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector vq0 = Q6_V_vxor_VV(hvx_vmem(tile_src + 0 * 128), sign_88);
    HVX_Vector vq1 = Q6_V_vxor_VV(hvx_vmem(tile_src + 1 * 128), sign_88);
    HVX_Vector vq2 = Q6_V_vxor_VV(hvx_vmem(tile_src + 2 * 128), sign_88);
    HVX_Vector vq3 = Q6_V_vxor_VV(hvx_vmem(tile_src + 3 * 128), sign_88);

    int_hmx_rescale_pair_wb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq0, 4), mask_f0), Q6_V_vand_VV(vq0, mask_f0), v_m_b4, tile_dst, 0, v_sum_w, v_l1_w);
    int_hmx_rescale_pair_wb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq1, 4), mask_f0), Q6_V_vand_VV(vq1, mask_f0), v_m_b4, tile_dst, 1, v_sum_w, v_l1_w);
    int_hmx_rescale_pair_wb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq2, 4), mask_f0), Q6_V_vand_VV(vq2, mask_f0), v_m_b4, tile_dst, 2, v_sum_w, v_l1_w);
    int_hmx_rescale_pair_wb(Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq3, 4), mask_f0), Q6_V_vand_VV(vq3, mask_f0), v_m_b4, tile_dst, 3, v_sum_w, v_l1_w);
}

// Rescale one (ct, g) superblock of Q4_0 tiles into int8 weight.b tiles,
// compute sum_w and exact l1_w per output channel, and write the Bias Register bank(s) and D_w_eff.
static __attribute__((always_inline)) inline void rescale_q4_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_f0     = Q6_Vb_vsplat_R(0xF0);
    const HVX_Vector sign_88     = Q6_Vb_vsplat_R(0x88);

    HVX_Vector v_max_sc = int_hmx_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);

    emit_int_hmx_scales_and_bias(v_max_sf, 8.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_0)

static __attribute__((noinline, unused)) void rescale_q4_0_weight_subblock_range(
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

    const size_t     tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_f0     = Q6_Vb_vsplat_R(0xF0);
    const HVX_Vector sign_88     = Q6_Vb_vsplat_R(0x88);

    HVX_Vector v_max_sc = int_hmx_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}

static inline void rescale_q8_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq0 = hvx_vmem(tile_src + (2 * i + 0) * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + (2 * i + 1) * 128);
        int_hmx_rescale_pair_wb(vq0, vq1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
    }
}

static __attribute__((always_inline)) inline void rescale_q8_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q8_0);
    const size_t dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    HVX_Vector   v_max_sc    = int_hmx_scan_max_f16_scales(src_base, tile_stride, 1024, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 1024), v_inv127_qf);
        rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w);

    emit_int_hmx_scales_and_bias(v_max_sf, 128.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q8_0)

static __attribute__((noinline, unused)) void rescale_q8_0_weight_subblock_range(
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

    const size_t tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q8_0);
    const size_t dst_vstep   = dst_tile_stride / sizeof(HVX_Vector);
    HVX_Vector   v_max_sc    = int_hmx_scan_max_f16_scales(src_base, tile_stride, 1024, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    HVX_Vector      v_m_b4   = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
        HVX_Vector v_m_next = int_hmx_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 1024), v_inv127_qf);
        rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_vstep;
    }
    rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w);

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}

static inline void rescale_q6_k_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group) {

    const size_t         tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q6_K);
    const HVX_Vector     mask_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     mask_03     = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector     sign_80     = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector     v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    const HVX_VectorPred q64         = Q6_Q_vsetq_R(64);
    const uint32_t       n_sb        = tiles_per_group >> 3;

    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const HVX_Vector * vp   = (const HVX_Vector *) (src_base + (size_t) sb * tile_stride);
        const HVX_Vector   v_d  = vp[52];
        const HVX_Vector   v_dp = Q6_V_vmux_QVV(q64, v_d, Q6_V_vror_VR(v_d, 64));
        for (uint32_t p = 0; p < 4; ++p) {
            const HVX_VectorPair sc_p = Q6_Wh_vunpack_Vb(vp[48 + p]);
            const HVX_Vector     sc0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(sc_p)), v_dp));
            const HVX_Vector     sc1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(sc_p)), v_dp));
            v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(sc0, v_abs_mask));
            v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(sc1, v_abs_mask));
        }
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_max_sf, v_inv127_qf;
    int_hmx_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const HVX_Vector * vp   = (const HVX_Vector *) (src_base + (size_t) sb * tile_stride);
        const HVX_Vector   v_d  = vp[52];
        const HVX_Vector   v_dp = Q6_V_vmux_QVV(q64, v_d, Q6_V_vror_VR(v_d, 64));

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t s = 0; s < 8; ++s) {
            const HVX_Vector *   vptr     = vp + s * 6u;
            HVX_Vector *         tile_dst = (HVX_Vector *) (dst_wt + (size_t) (sb * 8u + s) * dst_tile_stride);
            const HVX_VectorPair sc_p     = Q6_Wh_vunpack_Vb(vp[48 + (s >> 1)]);
            const HVX_Vector     sc_i     = (s & 1u) ? Q6_V_hi_W(sc_p) : Q6_V_lo_W(sc_p);
            const HVX_Vector     v_sc     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(sc_i), v_dp));
            HVX_Vector           v_m_b0, v_m_b1;
            int_hmx_m_b4_pair_from_f16(v_sc, v_inv127_qf, &v_m_b0, &v_m_b1);

            #pragma clang loop pipeline(disable) unroll(disable)
            for (int i = 0; i < 4; ++i) {
                HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
                HVX_Vector v_q0   = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(unpack_q6_k_group(vptr, 2 * i + 0, mask_0f, mask_03, Q6_V_vzero()), 2), sign_80);
                HVX_Vector v_q1   = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(unpack_q6_k_group(vptr, 2 * i + 1, mask_0f, mask_03, Q6_V_vzero()), 2), sign_80);
                int_hmx_rescale_pair_wb(v_q0, v_q1, v_m_b4, tile_dst, i, &v_sum_w, &v_l1_w);
            }
        }
    }

    emit_int_hmx_scales_and_bias(v_max_sf, 32.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q6_k)

static inline void int_hmx_pack_q6_pair(
        HVX_Vector v_hi0,
        HVX_Vector v_lo0,
        HVX_Vector v_hi1,
        HVX_Vector v_lo1,
        HVX_Vector * restrict v_W0_out,
        HVX_Vector * restrict v_W1_out) {
#if __HVX_ARCH__ >= 79
    *v_W0_out = Q6_Vb_vasr_VhVhR_rnd_sat(v_hi0, v_lo0, 6);
    *v_W1_out = Q6_Vb_vasr_VhVhR_rnd_sat(v_hi1, v_lo1, 6);
#else
    *v_W0_out = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(v_hi0, 2), Q6_Vh_vasl_VhR(v_lo0, 2));
    *v_W1_out = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(v_hi1, 2), Q6_Vh_vasl_VhR(v_lo1, 2));
#endif
}

static inline HVX_Vector int_hmx_asym_update_wmax_qf(
        HVX_Vector v_wmax_sf,
        HVX_Vector vd_qf,
        HVX_Vector vm_qf,
        HVX_Vector v_qmax_qf) {

    const HVX_Vector v_abs_mask_sf = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vm_sf               = Q6_Vsf_equals_Vqf32(vm_qf);
    HVX_Vector v_end               = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_qmax_qf), vm_qf));
    HVX_Vector v_ext0              = Q6_V_vand_VV(vm_sf, v_abs_mask_sf);
    HVX_Vector v_ext1              = Q6_V_vand_VV(v_end, v_abs_mask_sf);
    return Q6_Vsf_vmax_VsfVsf(v_wmax_sf, Q6_Vsf_vmax_VsfVsf(v_ext0, v_ext1));
}

static inline void int_hmx_asym_alpha_beta_wb(
        HVX_Vector vd_qf,
        HVX_Vector vm_qf,
        HVX_Vector v_scale_q6_qf,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {

    HVX_Vector v_a_bias      = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_scale_q6_qf));
    HVX_Vector v_b_bias      = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(vm_qf, v_scale_q6_qf));
    *v_alpha_h_out           = Q6_Vh_vshuffe_VhVh(v_a_bias, v_a_bias);
    *v_beta_h_out            = Q6_Vh_vshuffe_VhVh(v_b_bias, v_b_bias);
}

static inline void int_hmx_rescale_asym_pair_wb(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_alpha_h,
        HVX_Vector v_beta_h,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    HVX_VectorPair vp0        = Q6_Wh_vmpy_VbVb(v_q0, v_one_s8);
    HVX_VectorPair vp1        = Q6_Wh_vmpy_VbVb(v_q1, v_one_s8);
    HVX_Vector v_p0_e         = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_lo_W(vp0), v_alpha_h);
    HVX_Vector v_p0_o         = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_hi_W(vp0), v_alpha_h);
    HVX_Vector v_p1_e         = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_lo_W(vp1), v_alpha_h);
    HVX_Vector v_p1_o         = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_hi_W(vp1), v_alpha_h);
    HVX_Vector v_W0, v_W1;
    int_hmx_pack_q6_pair(v_p0_o, v_p0_e, v_p1_o, v_p1_e, &v_W0, &v_W1);
    int_hmx_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}

static inline void rescale_q4_1_wb_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group) {

    const size_t     tile_stride = q35_type_get_tile_padded_size(HTP_TYPE_Q4_1);
    const HVX_Vector mask_0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_qmax_qf   = hvx_vec_f32_to_qf32(hvx_vec_splat_f32(15.0f));

    HVX_Vector v_wmax_sf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_VectorPair vp_dm_qf  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(tile_src + 512), v_one_f16);
        v_wmax_sf                = int_hmx_asym_update_wmax_qf(v_wmax_sf, Q6_V_lo_W(vp_dm_qf), Q6_V_hi_W(vp_dm_qf), v_qmax_qf);
    }

    HVX_Vector v_scale_q6_qf = int_hmx_scale_qf_from_max_f32(v_wmax_sf, 8128.0f);
    HVX_Vector v_sum_w       = Q6_V_vzero();
    HVX_Vector v_l1_w        = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_VectorPair vp_dm_qf  = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(tile_src + 512), v_one_f16);
        HVX_Vector v_alpha_h, v_beta_h;
        int_hmx_asym_alpha_beta_wb(Q6_V_lo_W(vp_dm_qf), Q6_V_hi_W(vp_dm_qf), v_scale_q6_qf, &v_alpha_h, &v_beta_h);

        #pragma clang loop pipeline(disable) unroll_count(2)
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
            HVX_Vector v_lo = Q6_V_vand_VV(vq, mask_0f);
            HVX_Vector v_hi = Q6_Vub_vlsr_VubR(vq, 4);
            int_hmx_rescale_asym_pair_wb(v_lo, v_hi, v_alpha_h, v_beta_h, tile_dst, i, &v_sum_w, &v_l1_w);
        }
    }

    emit_int_hmx_scales_and_bias(v_wmax_sf, 1.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_1_wb)

static inline void resolve_int_weight_rescale_fns(
        int32_t weight_type,
        int_rescale_superblock_fn_t * restrict fn_2k,
        int_rescale_superblock_fn_t * restrict fn_tail) {
    switch (weight_type) {
        case HTP_TYPE_Q4_0:    *fn_2k = rescale_q4_0_weight_superblock_2k;    *fn_tail = rescale_q4_0_weight_superblock_tail;    break;
        case HTP_TYPE_Q8_0:    *fn_2k = rescale_q8_0_weight_superblock_2k;    *fn_tail = rescale_q8_0_weight_superblock_tail;    break;
        case HTP_TYPE_Q6_K:    *fn_2k = rescale_q6_k_weight_superblock_2k;    *fn_tail = rescale_q6_k_weight_superblock_tail;    break;
        case HTP_TYPE_Q4_1:    *fn_2k = rescale_q4_1_wb_weight_superblock_2k; *fn_tail = rescale_q4_1_wb_weight_superblock_tail; break;
        default:               *fn_2k = NULL;                                 *fn_tail = NULL;                                   break;
    }
}

static __attribute__((unused)) void rescale_int_weight_to_int8_task(
        const int_weight_rescale_state_t * state,
        uint32_t start_unit,
        uint32_t end_unit) {

    const uint32_t                    n_k_tiles         = state->n_k_tiles;
    const uint32_t                    n_groups          = state->n_groups;
    const uint32_t                    tail_tiles        = state->tail_tiles;
    const uint32_t                    aligned_tile_size = state->aligned_tile_size;
    const uint32_t                    raw_shift         = state->raw_shift;
    const int_rescale_superblock_fn_t rescale_2k_fn     = state->rescale_2k_fn;
    const int_rescale_superblock_fn_t tail_fn           = (tail_tiles == HTP_MM_HMX_W8A8_KGROUP_TILES)
                                                        ? rescale_2k_fn
                                                        : state->rescale_tail_fn;

    const uint32_t paired_col_tiles =
#if __HVX_ARCH__ >= 79
        state->n_col_tiles & ~1u;
#else
        0u;
#endif

    uint32_t ct = fastdiv(start_unit, &state->n_groups_div);
    uint32_t g  = start_unit - ct * n_groups;

    for (uint32_t u = start_unit; u < end_unit; ++u) {
        const bool                        is_full_group  = (g + 1u < n_groups);
        const size_t                      kt_group_base  = (size_t) g << 6;
        const size_t                      kt_start       = (size_t) ct * n_k_tiles + kt_group_base;
        const uint32_t                    tiles_in_group = is_full_group ? HTP_MM_HMX_W8A8_KGROUP_TILES : tail_tiles;
        const int_rescale_superblock_fn_t fn             = is_full_group ? rescale_2k_fn : tail_fn;
        const uint8_t *                   src_base       = state->src_raw + (kt_start >> raw_shift) * aligned_tile_size;
        uint8_t *                         dst_wt;
        size_t                            dst_tile_stride;
        if (ct < paired_col_tiles) {
            const uint32_t jp   = ct >> 1;
            const uint32_t half = ct & 1u;
            dst_tile_stride = 2u * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
            dst_wt          = state->dst_wt_base + ((size_t) jp * n_k_tiles + kt_group_base) * dst_tile_stride
                            + (size_t) half * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        } else {
            dst_tile_stride = HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
            dst_wt          = state->dst_wt_base + kt_start * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        }
        float *                           dst_scales     = state->dst_scales_base + (size_t) u * 32;
        HVX_Vector *                      bias_out       = (HVX_Vector *) (state->dst_bias_base + (size_t) u * (2 * HTP_MM_HMX_BIAS_BANK_SIZE));

        fn(src_base, dst_wt, dst_tile_stride, dst_scales, bias_out, tiles_in_group);

        if (++g == n_groups) {
            g = 0;
            ++ct;
        }
    }
}

// Core HMX W8A8 SM dot-product kernel over all superblocks g = 0..n_groups-1.
static __attribute__((unused)) void core_dot_chunk_w8a8_sm(
        uint8_t * restrict vtcm_out,
        const uint8_t * restrict vtcm_act,
        const uint8_t * restrict vtcm_weight_tiles,
        const uint8_t * restrict vtcm_weight_bias,
        uint32_t n_row_tiles_64,
        uint32_t n_col_tiles,
        uint32_t n_k_tiles,
        uint32_t n_groups) {

    assert(hex_is_aligned(vtcm_out, HTP_MM_HMX_TILE_SIZE));
    const uint32_t cvt_ctrl_hi = hmx_cvt_ctrl(0, 0, 0, 1);
#if __HVX_ARCH__ >= 79
    const uint32_t cvt_ctrl_lo = hmx_cvt_ctrl(1, 0, 1, 0);
    // Clearing convert (retain_acc = 0) clears the active accumulator and implicitly swaps primary/secondary.
    const uint32_t cvt_p_hi    = hmx_cvt_ctrl(0, 0, 0, 1);
    const uint32_t cvt_p_lo    = hmx_cvt_ctrl(1, 0, 1, 0);
    const uint32_t cvt_s_hi    = hmx_cvt_ctrl(2, 0, 0, 1);
    const uint32_t cvt_s_lo    = hmx_cvt_ctrl(3, 0, 1, 0);
#else
    const uint32_t cvt_ctrl_lo = hmx_cvt_ctrl(0, 0, 1, 0);
#endif
    const uint32_t out_cm_rng  = hmx_out_cm_range();
    const uint32_t tail_tiles  = n_k_tiles - ((n_groups - 1u) << 6);

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_base        = g << 6;
        const bool     is_tail        = (g + 1u == n_groups && tail_tiles < HTP_MM_HMX_W8A8_KGROUP_TILES);
        const uint32_t tiles_in_group = is_tail ? tail_tiles : HTP_MM_HMX_W8A8_KGROUP_TILES;
        const uint32_t a_rng          = hmx_act_sm_range(tiles_in_group);
        const uint32_t w_rng          = hmx_wt_b_range(tiles_in_group * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);

        uint32_t j = 0;
#if __HVX_ARCH__ >= 79
        for (; j + 1u < n_col_tiles; j += 2u) {
            const uint32_t  jp           = j >> 1;
            const uint8_t * wt_pair_base = vtcm_weight_tiles + ((size_t) jp * n_k_tiles + kt_base) * (2u * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
            const uint8_t * bias_p_hi    = vtcm_weight_bias  + (((size_t) (j + 0u) * n_groups + g) * 2u + 0u) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_p_lo    = vtcm_weight_bias  + (((size_t) (j + 0u) * n_groups + g) * 2u + 1u) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_hi    = vtcm_weight_bias  + (((size_t) (j + 1u) * n_groups + g) * 2u + 0u) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_lo    = vtcm_weight_bias  + (((size_t) (j + 1u) * n_groups + g) * 2u + 1u) * HTP_MM_HMX_BIAS_BANK_SIZE;

            hmx_load_bias_bank(bias_p_hi, 0);
            hmx_load_bias_bank(bias_p_lo, 1);
            hmx_load_bias_bank(bias_s_hi, 2);
            hmx_load_bias_bank(bias_s_lo, 3);

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2u;
                uint8_t * out_p_hi   = vtcm_out + (out_idx + 0u) * HTP_MM_HMX_TILE_SIZE;
                uint8_t * out_p_lo   = vtcm_out + (out_idx + 1u) * HTP_MM_HMX_TILE_SIZE;
                uint8_t * out_s_hi   = vtcm_out + (out_idx + 2u) * HTP_MM_HMX_TILE_SIZE;
                uint8_t * out_s_lo   = vtcm_out + (out_idx + 3u) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() ::: "memory");
                // weight.b:deep processes 2048B/tile; cap each single-packet range to 32 tiles (64KB).
                for (uint32_t kt = 0u; kt < tiles_in_group; kt += 32u) {
                    const uint32_t  n_kt  = hex_smin(tiles_in_group - kt, 32u);
                    const uint32_t  a_r   = hmx_act_sm_range(n_kt);
                    const uint32_t  w_r   = hmx_wt_b_range(n_kt * (2u * HTP_MM_HMX_WEIGHT_B_TILE_SIZE));
                    const uint8_t * a_ptr = act_base     + (size_t) kt * HTP_MM_HMX_TILE_SIZE;
                    const uint8_t * w_ptr = wt_pair_base + (size_t) kt * (2u * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
#if __HVX_ARCH__ >= 81
                    asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM_64C("%0", "%1", "%2", "%3")
                                 : : "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
#else
                    asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_SM_64C("%0", "%1", "%2", "%3")
                                 : : "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
#endif
                }
                asm volatile(
                    HMX_CVT_UB_ACC("%0")
                    HMX_STORE_CVT_CM("%4", "%8")
                    HMX_CVT_UB_ACC("%1")
                    HMX_STORE_CVT_CM("%5", "%8")
                    HMX_CVT_UB_ACC("%2")
                    HMX_STORE_CVT_CM("%6", "%8")
                    HMX_CVT_UB_ACC("%3")
                    HMX_STORE_CVT_CM("%7", "%8")
                    :
                    : "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                      "r"(out_p_hi), "r"(out_p_lo), "r"(out_s_hi), "r"(out_s_lo),
                      "r"(out_cm_rng)
                    : "memory");
            }
        }
#endif
        for (; j < n_col_tiles; ++j) {
            const uint8_t * wt_base = vtcm_weight_tiles + ((size_t) j * n_k_tiles + kt_base) * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
            const uint8_t * bias_hi = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2u + 0u) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_lo = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2u + 1u) * HTP_MM_HMX_BIAS_BANK_SIZE;
#if __HVX_ARCH__ >= 79
            hmx_load_bias_bank(bias_hi, 0);
            hmx_load_bias_bank(bias_lo, 1);
#endif

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2u;
                uint8_t * out_hi = vtcm_out + (out_idx + 0u) * HTP_MM_HMX_TILE_SIZE;
                uint8_t * out_lo = vtcm_out + (out_idx + 1u) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() ::: "memory");
#if __HVX_ARCH__ >= 81
                asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM("%0", "%1", "%2", "%3")
                             : : "r"(act_base), "r"(a_rng), "r"(wt_base), "r"(w_rng) : "memory");
#else
                asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_SM("%0", "%1", "%2", "%3")
                             : : "r"(act_base), "r"(a_rng), "r"(wt_base), "r"(w_rng) : "memory");
#endif

#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_hi, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_ctrl_hi) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_hi), "r"(out_cm_rng) : "memory");

#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_lo, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_ctrl_lo) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_lo), "r"(out_cm_rng) : "memory");
            }
        }
    }
    asm volatile("syncht\n" ::: "memory");
}

#ifdef __cplusplus
}
#endif

#endif /* HMX_OPS_H */

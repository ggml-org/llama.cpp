#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "rope-ops.h"

// Redefined the rope type constants as we can't include ggml.h
#define HTP_ROPE_TYPE_NORMAL 0
#define HTP_ROPE_TYPE_NEOX   2
#define HTP_ROPE_TYPE_MROPE  8
#define HTP_ROPE_TYPE_VISION 24
#define HTP_ROPE_TYPE_IMROPE 40

#define htp_rope_preamble              \
    const uint32_t ne1 = dst->ne[1];   \
    const uint32_t ne2 = dst->ne[2];   \
    const uint32_t ne3 = dst->ne[3];   \
                                       \
    const uint32_t nb01 = src0->nb[1]; \
    const uint32_t nb02 = src0->nb[2]; \
    const uint32_t nb03 = src0->nb[3]; \
                                       \
    const uint32_t nb1 = dst->nb[1];   \
    const uint32_t nb2 = dst->nb[2];   \
    const uint32_t nb3 = dst->nb[3];

struct htp_rope_context;

typedef void (*rope_compute_fn_t)(const struct htp_rope_context * rctx, uint8_t * src, uint32_t nr, const float * restrict theta_cache);

struct htp_rope_context {
    int32_t  n_dims;
    int32_t  n_offs;
    int32_t  mode;
    int32_t  sections[4];
    uint32_t ne_rot;

    rope_compute_fn_t compute_block;

    float freq_scale;
    float ext_factor;
    float attn_factor;
    float theta_scale;
    float theta_scale_32;
    float theta_powers[32];
    float corr_dims[2];

    uint32_t src0_nrows_per_hvx;

    struct htp_ops_context * octx;

    uint8_t * vtcm_base;
    size_t    spad_per_hvx;
    size_t    theta_cache_offset;

    uint8_t * cs_table;
    size_t    cs_stride;
    uint32_t  cs_i2_base;
    uint32_t  cs_i2_count;

    size_t   src0_row_size;
    size_t   src0_row_stride;
    size_t   dst_row_size;
    size_t   dst_row_stride;
    size_t   src0_row_size_aligned;
    uint32_t row_start;
    uint32_t nrows;

    struct fastdiv_values div_ne2_ne1;
    struct fastdiv_values div_ne1;

    const float *   freq_factors;
    const int32_t * pos_data;
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);

    return (1 - MIN(1, MAX(0, y)));
}

// Compute one (cos, sin) pair into cache[i0], cache[i0+1] applying YaRN scaling.
static inline void rope_yarn_one(float theta, float freq_scale, float * corr_dims,
                                 uint32_t i0, float ext_factor, float mscale,
                                 float * cache) {
    float theta_extrap = theta;

    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta_final  = theta_interp;
    float mscale_final = mscale;

    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta_final    = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale_final  *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const uint32_t b = i0 / 64;
    const uint32_t k = (i0 % 64) / 2;
    cache[b * 64 + k]      = cosf(theta_final) * mscale_final;
    cache[b * 64 + 32 + k] = sinf(theta_final) * mscale_final;
}

// 32 thetas -> 32 deinterleaved pairs [cos[32] | sin[32]] at cache[i0].
static __attribute__((noinline)) void rope_cache_hvx_32(float * cache, uint32_t i0,
                                     HVX_Vector v_theta,
                                     const float * freq_factors,
                                     HVX_Vector v_freq_scale,
                                     HVX_Vector v_mscale) {
    if (freq_factors) {
        HVX_Vector v_ff = hvx_vmemu(freq_factors + i0 / 2);
        v_theta = hvx_vec_mul_f32_f32(v_theta, hvx_vec_inverse_f32(v_ff));
    }

    HVX_Vector v_theta_final = hvx_vec_mul_f32_f32(v_theta, v_freq_scale);
    HVX_Vector vcos;
    HVX_Vector vsin;
    hvx_vec_sincos_f32(v_theta_final, &vcos, &vsin);
    vcos = hvx_vec_mul_f32_f32(vcos, v_mscale);
    vsin = hvx_vec_mul_f32_f32(vsin, v_mscale);

    assert(((uintptr_t) (cache + i0)) % 128 == 0);
    hvx_vmem(cache + i0 + 0)  = vcos;
    hvx_vmem(cache + i0 + 32) = vsin;
}

static __attribute__((noinline)) void rope_cache_init(const float    theta_base,
                            const float    freq_scale,
                            const float *  freq_factors,
                            float *        corr_dims,
                            const uint32_t n_cache,
                            const float    ext_factor,
                            const float    mscale,
                            float *        cache,
                            const float    theta_scale,
                            const float *  theta_powers,
                            const float    theta_scale_32) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    if (ext_factor == 0.0f) {
        // Fast path: fully vectorized
        // We process 32 pairs (64 elements) per iteration.
        const uint32_t n_blocks = n_cache / 64;

        HVX_Vector v_theta_powers = hvx_vmemu(theta_powers);
        HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
        HVX_Vector v_mscale = hvx_vec_splat_f32(mscale);

        float theta_block = theta_base;

        for (uint32_t b = 0; b < n_blocks; b++) {
            uint32_t i0 = b * 64;
            HVX_Vector v_theta_base = hvx_vec_splat_f32(theta_block);
            HVX_Vector v_theta = hvx_vec_mul_f32_f32(v_theta_base, v_theta_powers);
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
            theta_block *= theta_scale_32;
        }

        // Leftovers
        float theta = theta_block;
        for (uint32_t i0 = n_blocks * 64; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    } else {
        float theta = theta_base;
        for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    }
}

static inline float mrope_pick_theta(float theta_t, float theta_h, float theta_w, float theta_e,
                                     int sector, const int32_t sections[4], int sec_w, int sec_e,
                                     bool is_imrope) {
    if (is_imrope) {
        if      (sector % 3 == 0 && sector < 3 * sections[0]) { return theta_t; }
        else if (sector % 3 == 1 && sector < 3 * sections[1]) { return theta_h; }
        else if (sector % 3 == 2 && sector < 3 * sections[2]) { return theta_w; }
        else                                                   { return theta_e; }
    }
    if      (sector < sections[0]) { return theta_t; }
    else if (sector < sec_w)       { return theta_h; }
    else if (sector < sec_e)       { return theta_w; }
    else                           { return theta_e; }
}

// lane j is 1 when (j % 3) == rem
static const float __attribute__((aligned(128))) mrope_mod3_eq0[32] = {
    1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0
};
static const float __attribute__((aligned(128))) mrope_mod3_eq1[32] = {
    0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1
};
static const float __attribute__((aligned(128))) mrope_mod3_eq2[32] = {
    0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0
};

static const float __attribute__((aligned(128))) mrope_k_ramp[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};

static inline HVX_VectorPred mrope_mask_eq1(const float * m) {
    return Q6_Q_vcmp_gt_VsfVsf(hvx_vmemu(m), Q6_V_vzero());
}

// IMROPE without wrap: theta[k] = pos[k % 3] * scale^k
static inline HVX_Vector mrope_thetas_imrope_mod3(float pos_t, float pos_h, float pos_w,
                                                  uint32_t k0, HVX_Vector v_powers, float scale_block) {
    const int r = (int) (k0 % 3);
    const float * mt = (r == 0) ? mrope_mod3_eq0 : (r == 1) ? mrope_mod3_eq2 : mrope_mod3_eq1;
    const float * mh = (r == 0) ? mrope_mod3_eq1 : (r == 1) ? mrope_mod3_eq0 : mrope_mod3_eq2;

    HVX_Vector v = hvx_vec_splat_f32(pos_w);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mh), hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mt), hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// Contiguous MROPE without wrap: theta[k] = pos[section(k)] * scale^k
static inline HVX_Vector mrope_thetas_contig(float pos_t, float pos_h, float pos_w, float pos_e,
                                             uint32_t k0, int s0, int sec_w, int sec_e,
                                             HVX_Vector v_powers, float scale_block) {
    HVX_Vector v_k = hvx_vec_add_f32_f32(hvx_vec_splat_f32((float) k0), hvx_vmemu(mrope_k_ramp));
    HVX_VectorPred lt_s0 = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) s0), v_k);
    HVX_VectorPred lt_sw = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_w), v_k);
    HVX_VectorPred lt_se = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_e), v_k);

    HVX_Vector v = hvx_vec_splat_f32(pos_e);
    v = Q6_V_vmux_QVV(lt_se, hvx_vec_splat_f32(pos_w), v);
    v = Q6_V_vmux_QVV(lt_sw, hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(lt_s0, hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// pos_t/h/w/e: the four position ids for this sequence step (t=time, h=height, w=width, e=extra).
// sections[4]: number of head dims assigned to each position component.
static __attribute__((noinline)) void mrope_cache_init(const float    pos_t,
                             const float    pos_h,
                             const float    pos_w,
                             const float    pos_e,
                             const int32_t  sections[4],
                             const bool     is_imrope,
                             const bool     indep_sects,
                             const float    freq_scale,
                             const float *  freq_factors,
                             float *        corr_dims,
                             const uint32_t n_cache,
                             const float    ext_factor,
                             const float    mscale,
                             float *        cache,
                             const float    theta_scale,
                             const float *  theta_powers,
                             const float    theta_scale_32) {
    if (!indep_sects && pos_t == pos_h && pos_t == pos_w && pos_t == pos_e) {
        rope_cache_init(pos_t, freq_scale, freq_factors, corr_dims, n_cache, ext_factor, mscale, cache, theta_scale, theta_powers, theta_scale_32);
        return;
    }

    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[0] + sections[1];
    const int sec_e     = sec_w + sections[2];
    const uint32_t n_pairs = n_cache / 2;

    const bool no_wrap = (sect_dims > 0) && (n_pairs <= (uint32_t) sect_dims);
    const bool imrope_mod3 = is_imrope && !indep_sects && no_wrap
        && sections[0] > 0 && sections[1] > 0 && sections[2] > 0
        && n_pairs <= (uint32_t) (3 * sections[0])
        && n_pairs <= (uint32_t) (3 * sections[1] + 1)
        && n_pairs <= (uint32_t) (3 * sections[2] + 2);
    const bool contig = !is_imrope && !indep_sects && no_wrap;

    if (ext_factor == 0.0f && (imrope_mod3 || contig)) {
        HVX_Vector v_powers     = hvx_vmemu(theta_powers);
        HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
        HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);
        float scale_block = 1.0f;
        const uint32_t n_blocks = n_cache / 64;

        for (uint32_t b = 0; b < n_blocks; b++) {
            const uint32_t i0 = b * 64;
            const uint32_t k0 = b * 32;
            HVX_Vector v_theta = imrope_mod3
                ? mrope_thetas_imrope_mod3(pos_t, pos_h, pos_w, k0, v_powers, scale_block)
                : mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                      v_powers, scale_block);
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
            scale_block *= theta_scale_32;
        }

        float theta_k = scale_block;
        for (uint32_t k = n_blocks * 32; k < n_pairs; k++) {
            const uint32_t i0 = 2 * k;
            const float pos = mrope_pick_theta(pos_t, pos_h, pos_w, pos_e,
                                               (int) k, sections, sec_w, sec_e, is_imrope);
            const float ff = freq_factors ? freq_factors[k] : 1.0f;
            rope_yarn_one(pos * theta_k / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta_k *= theta_scale;
        }
        return;
    }

    float theta_t = pos_t;
    float theta_h = pos_h;
    float theta_w = pos_w;
    float theta_e = pos_e;

    const bool use_hvx = (ext_factor == 0.0f);
    float __attribute__((aligned(128))) thetas[32];
    uint32_t n_thetas = 0;
    uint32_t block_i0 = 0;

    HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
    HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);

    for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;

        if (indep_sects) {
            // Reset theta when crossing into a new section.
            if      (sector == 0)           { theta_t = pos_t; }
            else if (sector == sections[0]) { theta_h = pos_h; }
            else if (sector == sec_w)       { theta_w = pos_w; }
            else if (sector == sec_e)       { theta_e = pos_e; }
        }

        const float theta = mrope_pick_theta(theta_t, theta_h, theta_w, theta_e,
                                             sector, sections, sec_w, sec_e, is_imrope);

        if (use_hvx) {
            if (n_thetas == 0) {
                block_i0 = i0;
            }
            thetas[n_thetas++] = theta;
            if (n_thetas == 32) {
                rope_cache_hvx_32(cache, block_i0, hvx_vmemu(thetas), freq_factors, v_freq_scale, v_mscale);
                n_thetas = 0;
            }
        } else {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
        }

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }

    for (uint32_t k = 0; k < n_thetas; k++) {
        const uint32_t i0 = block_i0 + 2 * k;
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        rope_yarn_one(thetas[k] / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
    }
}

#define M_PI 3.1415926535897932384626433

static inline void hvx_rope_neox_mul(HVX_Vector v0, HVX_Vector v1, HVX_Vector vcos, HVX_Vector vsin,
                                     HVX_Vector * o0, HVX_Vector * o1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(v0, vcos);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(v0, vsin);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(v1, vcos);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(v1, vsin);
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c));
}

#if __HVX_ARCH__ < 79
static inline void hvx_rope_neox_mul_qf32(HVX_Vector v0_qf, HVX_Vector v1_qf, HVX_Vector vcos_qf, HVX_Vector vsin_qf,
                                          HVX_Vector * o0, HVX_Vector * o1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_Vqf32Vqf32(v0_qf, vcos_qf);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_Vqf32Vqf32(v0_qf, vsin_qf);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_Vqf32Vqf32(v1_qf, vcos_qf);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_Vqf32Vqf32(v1_qf, vsin_qf);
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c));
}
#endif

// theta_cache full 32-pair blocks are deinterleaved [cos | sin].
static inline void hvx_rope_neox_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he = ne / 2;
    const uint32_t nvec = he / 32;
    const uint32_t nloe = he % 32;

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        const HVX_Vector * vt = (const HVX_Vector *) theta_cache;
        HVX_Vector * vd = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector o0, o1;
            hvx_rope_neox_mul(vs[i], vs[nvec + i], vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
            vd[i] = o0;
            vd[nvec + i] = o1;
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(((const HVX_Vector *) src0)[i],
                          hvx_vmemu(src0 + he + i * 32),
                          ((const HVX_Vector *) theta_cache)[i * 2 + 0],
                          ((const HVX_Vector *) theta_cache)[i * 2 + 1],
                          &o0, &o1);
        ((HVX_Vector *) dst)[i] = o0;
        hvx_vmemu(dst + he + i * 32) = o1;
    }

    HVX_Vector v0 = hvx_vmemu(src0 + nvec * 32);
    HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 32);
    HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
    HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);
    HVX_Vector o0, o1;
    hvx_rope_neox_mul(v0, v1, vcos, vsin, &o0, &o1);
    hvx_vec_store_u(dst + nvec * 32, nloe * sizeof(float), o0);
    hvx_vec_store_u(dst + he + nvec * 32, nloe * sizeof(float), o1);
}

static inline void hvx_rope_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i * 2 + 0];
        HVX_Vector v1 = ((const HVX_Vector *) src0)[i * 2 + 1];

        HVX_Vector vcos = ((const HVX_Vector *) theta_cache)[i * 2 + 0];
        HVX_Vector vsin = ((const HVX_Vector *) theta_cache)[i * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        ((HVX_Vector *) dst)[i * 2 + 0] = Q6_V_lo_W(vstore);
        ((HVX_Vector *) dst)[i * 2 + 1] = Q6_V_hi_W(vstore);
    }

    if (nloe > 0) {
        if (nloe <= 32) {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(float), Q6_V_lo_W(vstore));
        } else {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector v1 = hvx_vmemu(src0 + nvec * 64 + 32);

            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            ((HVX_Vector *) dst)[nvec * 2 + 0] = Q6_V_lo_W(vstore);
            hvx_vec_store_u(dst + nvec * 64 + 32, (nloe - 32) * sizeof(float), Q6_V_hi_W(vstore));
        }
    }
}

static __attribute__((noinline)) void rope_basic_f32_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f32_aa(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f32_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f32_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static inline HVX_Vector hvx_vec_clamp_f16_f32_vec(HVX_Vector x, HVX_Vector f16_min, HVX_Vector f16_max) {
    return Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, f16_min), f16_max);
}

static __attribute__((noinline)) void hvx_rope_neox_f16_aa(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he   = ne / 2;
    const uint32_t nvec = he / 64;
    const uint32_t nloe = he % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector f16_min = hvx_vec_splat_f32(-65504.0f);
#if __HVX_ARCH__ < 79
    const HVX_Vector one_hf  = hvx_vec_splat_f16(1.0f);
    const HVX_Vector zero    = Q6_V_vzero();
#endif

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        HVX_Vector * vd       = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector v0 = vs[i];
            HVX_Vector v1 = vs[nvec + i];
#if __HVX_ARCH__ < 79
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
            HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

            HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 0], zero);
            HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 1], zero);
            HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 2], zero);
            HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 3], zero);

            HVX_Vector o0_lo, o1_lo, o0_hi, o1_hi;
            hvx_rope_neox_mul_qf32(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &o0_lo, &o1_lo);
            hvx_rope_neox_mul_qf32(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &o0_hi, &o1_hi);
#else
            HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
            HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

            HVX_Vector o0_lo, o1_lo, o0_hi, o1_hi;
            hvx_rope_neox_mul(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &o0_lo, &o1_lo);
            hvx_rope_neox_mul(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &o0_hi, &o1_hi);
#endif
            HVX_Vector vout0 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max),
                                                  hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max));
            HVX_Vector vout1 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max),
                                                  hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max));

            vd[i]        = vout0;
            vd[nvec + i] = vout1;
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i];
        HVX_Vector v1 = hvx_vmemu(src0 + he + i * 64);
#if __HVX_ARCH__ < 79
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

        HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 0], zero);
        HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 1], zero);
        HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 2], zero);
        HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 3], zero);

        HVX_Vector o0_lo, o1_lo, o0_hi, o1_hi;
        hvx_rope_neox_mul_qf32(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &o0_lo, &o1_lo);
        hvx_rope_neox_mul_qf32(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &o0_hi, &o1_hi);
#else
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

        HVX_Vector o0_lo, o1_lo, o0_hi, o1_hi;
        hvx_rope_neox_mul(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &o0_lo, &o1_lo);
        hvx_rope_neox_mul(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &o0_hi, &o1_hi);
#endif
        HVX_Vector vout0 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max),
                                              hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max));
        HVX_Vector vout1 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max),
                                              hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max));

        ((HVX_Vector *) dst)[i]      = vout0;
        hvx_vmemu(dst + he + i * 64) = vout1;
    }

    if (nloe > 0) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[nvec];
        HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 64);
#if __HVX_ARCH__ < 79
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

        HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 0], zero);
        HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 1], zero);

        HVX_Vector o0_lo, o1_lo;
        hvx_rope_neox_mul_qf32(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &o0_lo, &o1_lo);
        o0_lo = hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max);
        o1_lo = hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max);

        HVX_Vector o0_hi = o0_lo;
        HVX_Vector o1_hi = o1_lo;
        if (nloe > 32) {
            HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 2], zero);
            HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 3], zero);
            hvx_rope_neox_mul_qf32(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &o0_hi, &o1_hi);
            o0_hi = hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max);
            o1_hi = hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max);
        }
#else
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

        HVX_Vector o0_lo, o1_lo;
        hvx_rope_neox_mul(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[nvec * 4 + 0], vt[nvec * 4 + 1], &o0_lo, &o1_lo);
        o0_lo = hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max);
        o1_lo = hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max);

        HVX_Vector o0_hi = o0_lo;
        HVX_Vector o1_hi = o1_lo;
        if (nloe > 32) {
            hvx_rope_neox_mul(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[nvec * 4 + 2], vt[nvec * 4 + 3], &o0_hi, &o1_hi);
            o0_hi = hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max);
            o1_hi = hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max);
        }
#endif
        HVX_Vector vout0 = hvx_vec_f32_to_f16(o0_lo, o0_hi);
        HVX_Vector vout1 = hvx_vec_f32_to_f16(o1_lo, o1_hi);

        hvx_vec_store_a(dst + nvec * 64,      nloe * sizeof(_Float16), vout0);
        hvx_vec_store_u(dst + he + nvec * 64, nloe * sizeof(_Float16), vout1);
    }
}

static __attribute__((noinline)) void hvx_rope_f16_aa(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    const HVX_Vector * vs = (const HVX_Vector *) src0;
    HVX_Vector * vd       = (HVX_Vector *) dst;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector f16_min = hvx_vec_splat_f32(-65504.0f);
#if __HVX_ARCH__ < 79
    const HVX_Vector one_hf  = hvx_vec_splat_f16(1.0f);
    const HVX_Vector zero    = Q6_V_vzero();
#endif

    for (uint32_t i = 0; i < nvec; i++) {
#if __HVX_ARCH__ < 79
        HVX_VectorPair vx0_x1 = Q6_Wqf32_vmpy_VhfVhf(vs[i], one_hf);

        HVX_Vector vcos_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 2 + 0], zero);
        HVX_Vector vsin_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 2 + 1], zero);

        HVX_Vector o0, o1;
        hvx_rope_neox_mul_qf32(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vcos_qf, vsin_qf, &o0, &o1);
#else
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(vs[i]);

        HVX_Vector o0, o1;
        hvx_rope_neox_mul(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
#endif
        HVX_Vector vout = hvx_vec_f32_to_f16_shuff(hvx_vec_clamp_f16_f32_vec(o0, f16_min, f16_max),
                                                   hvx_vec_clamp_f16_f32_vec(o1, f16_min, f16_max));

        vd[i] = vout;
    }

    if (nloe > 0) {
#if __HVX_ARCH__ < 79
        HVX_VectorPair vx0_x1 = Q6_Wqf32_vmpy_VhfVhf(vs[nvec], one_hf);

        HVX_Vector vcos_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 2 + 0], zero);
        HVX_Vector vsin_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 2 + 1], zero);

        HVX_Vector o0, o1;
        hvx_rope_neox_mul_qf32(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vcos_qf, vsin_qf, &o0, &o1);
#else
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(vs[nvec]);

        HVX_Vector o0, o1;
        hvx_rope_neox_mul(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[nvec * 2 + 0], vt[nvec * 2 + 1], &o0, &o1);
#endif
        HVX_Vector vout = hvx_vec_f32_to_f16_shuff(hvx_vec_clamp_f16_f32_vec(o0, f16_min, f16_max),
                                                   hvx_vec_clamp_f16_f32_vec(o1, f16_min, f16_max));

        hvx_vec_store_a(dst + nvec * 64, nloe * sizeof(_Float16), vout);
    }
}

static __attribute__((noinline)) void hvx_rope_neox_f16(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he   = ne / 2;
    const uint32_t nvec = he / 64;
    const uint32_t nloe = he % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector f16_min = hvx_vec_splat_f32(-65504.0f);

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + i * 64));
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + he + i * 64));

        HVX_Vector o0_lo, o1_lo, o0_hi, o1_hi;
        hvx_rope_neox_mul(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &o0_lo, &o1_lo);
        hvx_rope_neox_mul(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &o0_hi, &o1_hi);

        HVX_Vector vout0 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max),
                                              hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max));
        HVX_Vector vout1 = hvx_vec_f32_to_f16(hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max),
                                              hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max));

        hvx_vmemu(dst + i * 64)      = vout0;
        hvx_vmemu(dst + he + i * 64) = vout1;
    }

    if (nloe > 0) {
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + nvec * 64));
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + he + nvec * 64));

        HVX_Vector o0_lo, o1_lo;
        hvx_rope_neox_mul(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[nvec * 4 + 0], vt[nvec * 4 + 1], &o0_lo, &o1_lo);
        o0_lo = hvx_vec_clamp_f16_f32_vec(o0_lo, f16_min, f16_max);
        o1_lo = hvx_vec_clamp_f16_f32_vec(o1_lo, f16_min, f16_max);

        HVX_Vector o0_hi = o0_lo;
        HVX_Vector o1_hi = o1_lo;
        if (nloe > 32) {
            hvx_rope_neox_mul(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[nvec * 4 + 2], vt[nvec * 4 + 3], &o0_hi, &o1_hi);
            o0_hi = hvx_vec_clamp_f16_f32_vec(o0_hi, f16_min, f16_max);
            o1_hi = hvx_vec_clamp_f16_f32_vec(o1_hi, f16_min, f16_max);
        }

        HVX_Vector vout0 = hvx_vec_f32_to_f16(o0_lo, o0_hi);
        HVX_Vector vout1 = hvx_vec_f32_to_f16(o1_lo, o1_hi);

        hvx_vec_store_u(dst + nvec * 64,      nloe * sizeof(_Float16), vout0);
        hvx_vec_store_u(dst + he + nvec * 64, nloe * sizeof(_Float16), vout1);
    }
}

static __attribute__((noinline)) void hvx_rope_f16(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector f16_max = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector f16_min = hvx_vec_splat_f32(-65504.0f);

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + i * 64));

        HVX_Vector o0, o1;
        hvx_rope_neox_mul(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);

        HVX_Vector vout = hvx_vec_f32_to_f16_shuff(hvx_vec_clamp_f16_f32_vec(o0, f16_min, f16_max),
                                                   hvx_vec_clamp_f16_f32_vec(o1, f16_min, f16_max));

        hvx_vmemu(dst + i * 64) = vout;
    }

    if (nloe > 0) {
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + nvec * 64));

        HVX_Vector o0, o1;
        hvx_rope_neox_mul(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[nvec * 2 + 0], vt[nvec * 2 + 1], &o0, &o1);

        HVX_Vector vout = hvx_vec_f32_to_f16_shuff(hvx_vec_clamp_f16_f32_vec(o0, f16_min, f16_max),
                                                   hvx_vec_clamp_f16_f32_vec(o1, f16_min, f16_max));

        hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(_Float16), vout);
    }
}

static __attribute__((noinline)) void rope_basic_f16_aa_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f16_aa(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static __attribute__((noinline)) void rope_basic_f16_ua_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f16(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f16_aa_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f16_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f16_ua_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f16(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static inline void rope_init_token_cache(const struct htp_rope_context * rctx, uint32_t i2, float * cache) {
    const struct htp_tensor * dst = rctx->octx->dst;
    const uint32_t  ne2           = dst->ne[2];
    const int32_t * pos           = rctx->pos_data;
    const bool      is_mrope      = (rctx->mode & HTP_ROPE_TYPE_MROPE) != 0;
    const bool      is_vision     = (rctx->mode == HTP_ROPE_TYPE_VISION);

    if (is_mrope) {
        // src1 holds four position arrays stacked along ne0: pos[i2 + k*ne2]
        const bool is_imrope = (rctx->mode == HTP_ROPE_TYPE_IMROPE);
        mrope_cache_init(
            (float) pos[i2],
            (float) pos[i2 + ne2],
            (float) pos[i2 + ne2 * 2],
            (float) pos[i2 + ne2 * 3],
            rctx->sections, is_imrope, is_vision,
            rctx->freq_scale, rctx->freq_factors, (float *) rctx->corr_dims,
            rctx->ne_rot, rctx->ext_factor, rctx->attn_factor,
            cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
    } else {
        rope_cache_init(
            (float) pos[i2], rctx->freq_scale, rctx->freq_factors, (float *) rctx->corr_dims,
            rctx->ne_rot, rctx->ext_factor, rctx->attn_factor,
            cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
    }
}

static void rope_cs_precomp_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_rope_context * rctx = (const struct htp_rope_context *) data;
    struct htp_thread_trace * tr         = th->trace;

    const uint32_t count   = rctx->cs_i2_count;
    const uint32_t per_hvx = (count + nth - 1) / nth;
    const uint32_t t0      = per_hvx * ith;
    const uint32_t t1      = MIN(t0 + per_hvx, count);

    if (t0 >= t1) {
        return;
    }

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, rctx->cs_i2_base + t0);
    for (uint32_t t = t0; t < t1; t++) {
        float * cache = (float *) (rctx->cs_table + (size_t) t * rctx->cs_stride);
        rope_init_token_cache(rctx, rctx->cs_i2_base + t, cache);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, rctx->cs_i2_base + t0);
}

static void rope_task_precomp(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_rope_context * rctx = (const struct htp_rope_context *) data;
    struct htp_ops_context * octx        = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne1  = dst->ne[1];
    const uint32_t ne2  = dst->ne[2];
    const uint32_t ne3  = dst->ne[3];
    const uint32_t nb01 = src0->nb[1];
    const uint32_t nb03 = src0->nb[3];
    const uint32_t nb1  = dst->nb[1];
    const uint32_t nb3  = dst->nb[3];

    const uint32_t src0_nrows         = rctx->nrows;
    const uint32_t src0_nrows_per_hvx = rctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, rctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    uint8_t * src0_spad_base = rctx->vtcm_base + (ith * rctx->spad_per_hvx) + rctx->theta_cache_offset;
    dma_queue * dma_q        = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint8_t * cs_table   = rctx->cs_table;
    const size_t    cs_stride  = rctx->cs_stride;
    const uint32_t  cs_i2_base = rctx->cs_i2_base;

    const uint32_t ne2_ne1  = ne2 * ne1;
    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2_ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir       = src0_start_row;
    uint32_t cur_slot = 0;

    for (uint32_t i3 = i3_start; i3 < ne3 && ir < src0_end_row; i3++) {
        uint32_t cur_i2       = (i3 == i3_start) ? i2_start : 0;
        uint32_t cur_i1       = (i3 == i3_start) ? i1_start : 0;
        const uint32_t b_row0 = cur_i2 * ne1 + cur_i1;
        const uint32_t nrows  = MIN(src0_end_row - ir, ne2_ne1 - b_row0);

        const dma_addr_t src0_b_base = src0->data + (size_t) i3 * nb03;
        const dma_addr_t dst_b_base  = dst->data  + (size_t) i3 * nb3;
        const uint32_t   dma_depth   = dma_queue_depth(dma_q);

        const uint32_t p_nrows = MIN(nrows, 2 * HTP_ROPE_SPAD_BLOCK);
        for (uint32_t pr = 0; pr < p_nrows; pr += HTP_ROPE_SPAD_BLOCK) {
            const uint32_t   pnr       = MIN(nrows - pr, HTP_ROPE_SPAD_BLOCK);
            const uint32_t   slot      = (cur_slot + pr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
            uint8_t *        spad_slot = rope_spad_slot(src0_spad_base, slot, rctx->src0_row_size_aligned);
            const dma_addr_t src0_data = src0_b_base + (size_t) (b_row0 + pr) * nb01;

            dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);
            dma_queue_push(dma_q, dma_make_data(spad_slot, src0_data),
                rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
        }

        for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

        for (uint32_t cnr = 0, cr = 0; cr < nrows; cr += cnr) {
            cnr = MIN(nrows - cr, HTP_ROPE_SPAD_BLOCK);

            dma_queue_pop(dma_q);
            uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir + cr);
            uint32_t  rem_c = cnr;
            uint8_t * p     = cur_spad;
            while (rem_c > 0) {
                const uint32_t run = MIN(rem_c, ne1 - cur_i1);
                const float *  cs  = (const float *) (cs_table + (size_t) (cur_i2 - cs_i2_base) * cs_stride);
                rctx->compute_block(rctx, p, run, cs);
                p      += run * rctx->src0_row_size_aligned;
                rem_c  -= run;
                cur_i1 += run;
                if (cur_i1 == ne1) {
                    cur_i1 = 0;
                    cur_i2++;
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir + cr);

            const dma_addr_t dst_data = dst_b_base + (size_t) (b_row0 + cr) * nb1;
            dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

            if ((cr + 2 * HTP_ROPE_SPAD_BLOCK) < nrows) {
                const uint32_t   p_cr        = cr + 2 * HTP_ROPE_SPAD_BLOCK;
                const uint32_t   pnr         = MIN(nrows - p_cr, HTP_ROPE_SPAD_BLOCK);
                const uint32_t   p_slot      = (cur_slot + p_cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                uint8_t *        p_spad      = rope_spad_slot(src0_spad_base, p_slot, rctx->src0_row_size_aligned);
                const dma_addr_t p_src0_data = src0_b_base + (size_t) (b_row0 + p_cr) * nb01;

                dma_queue_push(dma_q, dma_make_data(p_spad, p_src0_data),
                    rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
            }
        }

        const uint32_t n_chunks = (nrows + HTP_ROPE_SPAD_BLOCK - 1) / HTP_ROPE_SPAD_BLOCK;
        cur_slot = (cur_slot + n_chunks) % HTP_ROPE_SPAD_NSLOTS;
        ir += nrows;
    }

    dma_queue_flush(dma_q);

    FARF(HIGH, "rope-precomp: %d/%d: (%u:%u)\n", ith, nth, src0_start_row, src0_end_row);
}

static void rope_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    htp_rope_preamble;

    const uint32_t src0_nrows = rctx->nrows;
    const uint32_t src0_nrows_per_hvx = rctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, rctx->row_start + src0_nrows);

    // no work for this thread
    if (src0_start_row >= src0_end_row) {
        return;
    }

    // VTCM setup
    uint8_t * src0_spad_base = rctx->vtcm_base + (ith * rctx->spad_per_hvx);
    float *   theta_cache    = (float *) (src0_spad_base);
              src0_spad_base = src0_spad_base + rctx->theta_cache_offset;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2 * ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir = src0_start_row;
    uint32_t prev_i2 = (uint32_t) -1;
    uint32_t cur_slot = 0;

    for (uint32_t i3 = i3_start; i3 < ne3; i3++) { // batch
        const uint32_t i2_init = (i3 == i3_start) ? i2_start : 0;
        for (uint32_t i2 = i2_init; i2 < ne2; i2++) { // seq-len
            const uint32_t i1_init = (i3 == i3_start && i2 == i2_start) ? i1_start : 0;
            for (uint32_t i1 = i1_init; i1 < ne1; ) { // attn-heads
                if (ir >= src0_end_row) goto done;

                // Rows in this block
                const uint32_t nrows = MIN(src0_end_row - ir, ne1 - i1);

                // Depth before prefetch
                const uint32_t dma_depth = dma_queue_depth(dma_q);

                // Prefetch up to 2 blocks
                const uint32_t p_nrows = MIN(nrows, 2 * HTP_ROPE_SPAD_BLOCK);
                for (uint32_t pr = 0; pr < p_nrows; pr += HTP_ROPE_SPAD_BLOCK) {
                    const uint32_t pnr = MIN(nrows - pr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t slot = (cur_slot + pr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                    uint8_t * spad_slot = rope_spad_slot(src0_spad_base, slot, rctx->src0_row_size_aligned);
                    const dma_addr_t src0_data = src0->data + i3 * nb03 + i2 * nb02 + (i1 + pr) * nb01;

                    // Dummy DMA transaction for sequencing (interleaving wr, rd, wr, rd, ...)
                    dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);

                    dma_queue_push(dma_q, dma_make_data(spad_slot, src0_data),
                        rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                }

                if (i2 != prev_i2) {
                    prev_i2 = i2;
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                    rope_init_token_cache(rctx, i2, theta_cache);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                }

                // Skip output DMA transactions from prev block (if any)
                for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

                // Compute loop
                const uint32_t base_i1 = i1;
                const uint32_t base_ir = ir;

                for (uint32_t cnr = 0, cr = 0; cr < nrows; cr += cnr) {
                    cnr = MIN(nrows - cr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t cur_ir   = base_ir + cr;
                    const uint32_t cur_i1   = base_i1 + cr;

                    dma_queue_pop(dma_q);
                    uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);
                    rctx->compute_block(rctx, cur_spad, cnr, theta_cache);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);

                    const dma_addr_t dst_data = dst->data + i3 * nb3 + i2 * nb2 + cur_i1 * nb1;
                    dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                        rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

                    // Prefetch 2 blocks ahead into the slot just freed
                    if ((cr + 2 * HTP_ROPE_SPAD_BLOCK) < nrows) {
                        const uint32_t p_cr   = cr + 2 * HTP_ROPE_SPAD_BLOCK;
                        const uint32_t pnr    = MIN(nrows - p_cr, HTP_ROPE_SPAD_BLOCK);
                        const uint32_t p_slot = (cur_slot + p_cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                        uint8_t * p_spad      = rope_spad_slot(src0_spad_base, p_slot, rctx->src0_row_size_aligned);
                        const dma_addr_t p_src0_data = src0->data + i3 * nb03 + i2 * nb02 + (base_i1 + p_cr) * nb01;

                        dma_queue_push(dma_q, dma_make_data(p_spad, p_src0_data),
                            rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                    }
                }

                const uint32_t n_chunks = (nrows + HTP_ROPE_SPAD_BLOCK - 1) / HTP_ROPE_SPAD_BLOCK;
                cur_slot = (cur_slot + n_chunks) % HTP_ROPE_SPAD_NSLOTS;

                ir += nrows;
                i1 += nrows;
            }
        }
    }

done:
    dma_queue_flush(dma_q);

    FARF(HIGH, "rope: %d/%d: (%u:%u)\n", ith, nth, src0_start_row, src0_end_row);
}

// theta_powers[k] = theta_scale^k for k in [0, 32). Computed with scalar IEEE float multiplies, once per op.
// The previous HVX version squared qf32 values (Q6_Vqf32_vmpy_Vqf32Vqf32) and lost enough precision on
// v69 that thetas drifted by up to ~1e-2 relative for theta_scale close to 1 (e.g. n_dims = 768).
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ < 73)
static inline void hvx_rope_init_theta_powers(float * dst, float theta_scale) {
    float p = 1.0f;
    for (int k = 0; k < 32; ++k) {
        dst[k] = p;
        p *= theta_scale;
    }
}
#else
static inline void hvx_rope_init_theta_powers(float * dst, float theta_scale) {
    static const int32_t lane_idx[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    };
    const HVX_Vector v_idx = *(const HVX_Vector *) lane_idx;
    HVX_Vector v = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(1.0f), Q6_V_vzero());
    HVX_Vector p = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(theta_scale), Q6_V_vzero());

    #pragma clang loop unroll(full)
    for (int bit = 0; bit < 5; ++bit) {
        const HVX_Vector     mask = Q6_V_vsplat_R(1 << bit);
        const HVX_VectorPred q    = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_idx, mask), mask);
        v = Q6_V_vmux_QVV(q, Q6_Vqf32_vmpy_Vqf32Vqf32(v, p), v);
        if (bit < 4) {
            p = Q6_Vqf32_vmpy_Vqf32Vqf32(p, p);
        }
    }

    hvx_vmemu(dst) = Q6_Vsf_equals_Vqf32(v);
}
#endif

static int execute_op_rope(struct htp_ops_context * octx) {
    int err = HTP_STATUS_OK;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_rope_kernel_params * kparams = (const struct htp_rope_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    assert(octx->ctx->vtcm_size >= kparams->vtcm_size);

    const bool is_f16      = (src0->type == HTP_TYPE_F16);
    const size_t elem_size = is_f16 ? sizeof(_Float16) : sizeof(float);

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];

    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    const uint32_t ne0 = dst->ne[0];
    const size_t src0_row_size   = src0->ne[0] * elem_size;
    const size_t src0_row_stride = src0->nb[1];
    const size_t dst_row_size    = dst->ne[0] * elem_size;
    const size_t dst_row_stride  = dst->nb[1];

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], elem_size, kparams->n_hvx, src2 ? src2->ne[0] : 0);

    struct htp_rope_context rctx;
    memset(&rctx, 0, sizeof(struct htp_rope_context));

    const size_t pos_bytes = hex_round_up(htp_tensor_nbytes(src1), 128);
    void * pos_buf = (pos_bytes <= octx->ctx->ddr_spad_size) ? octx->ctx->ddr_spad_base : memalign(128, pos_bytes);
    if (!pos_buf) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    if (htp_tensor_read(&octx->ctx->main_th, pos_buf, pos_bytes, src1) == 0) {
        if (pos_buf != octx->ctx->ddr_spad_base) {
            free(pos_buf);
        }
        return HTP_STATUS_INTERNAL_ERR;
    }

    rctx.octx                  = octx;
    rctx.vtcm_base             = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, layout.off_spad);
    rctx.spad_per_hvx          = layout.bytes_per_hvx;
    rctx.theta_cache_offset    = layout.theta_cache_size_aligned;
    rctx.pos_data              = (const int32_t *) pos_buf;

    if (src2) {
        dma_queue * dma_q = octx->ctx->dma[0];
        const size_t ff_size = src2->ne[0] * sizeof(float);
        float * vtcm_freq_factors = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, layout.off_freq_factors);
        dma_queue_push(dma_q, dma_make_data(vtcm_freq_factors, src2->data),
                       layout.freq_factors_size_aligned, 0, ff_size, 1);
        dma_queue_pop(dma_q);
        rctx.freq_factors = vtcm_freq_factors;
    }

    const int32_t * op_params = &octx->op_params[0];
    rctx.n_dims = ((const int32_t *) op_params)[1];
    rctx.mode   = ((const int32_t *) op_params)[2];
    rctx.n_offs = ((const int32_t *) op_params)[15];

    memcpy(&rctx.freq_scale,  (int32_t *) op_params + 6,  sizeof(float));
    memcpy(&rctx.ext_factor,  (int32_t *) op_params + 7,  sizeof(float));
    memcpy(&rctx.attn_factor, (int32_t *) op_params + 8,  sizeof(float));
    memcpy(&rctx.sections,    (int32_t *) op_params + 11, sizeof(int) * 4);

    rctx.theta_scale    = kparams->theta_scale;
    rctx.theta_scale_32 = kparams->theta_scale_32;
    hvx_rope_init_theta_powers(rctx.theta_powers, rctx.theta_scale);
    rctx.corr_dims[0]   = kparams->corr_dims[0];
    rctx.corr_dims[1]   = kparams->corr_dims[1];

    rctx.src0_row_size         = src0_row_size;
    rctx.src0_row_stride       = src0_row_stride;
    rctx.dst_row_size          = dst_row_size;
    rctx.dst_row_stride        = dst_row_stride;
    rctx.src0_row_size_aligned = layout.src0_row_size_aligned;

    rctx.nrows                 = nrows;
    rctx.row_start             = row_start;
    rctx.src0_nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    rctx.div_ne2_ne1           = kparams->div_ne2_ne1;
    rctx.div_ne1               = kparams->div_ne1;

    // MROPE, IMROPE and VISION use NEOX-style pairing for the rotation; VISION rotates full ne0
    const bool is_neox   = (rctx.mode & HTP_ROPE_TYPE_NEOX) || (rctx.mode & HTP_ROPE_TYPE_MROPE);
    const bool is_vision = (rctx.mode == HTP_ROPE_TYPE_VISION);
    const bool f16_aa    = (rctx.n_offs & 63) == 0;

    rctx.ne_rot = is_vision ? ne0 : (uint32_t) rctx.n_dims;
    if (is_f16) {
        if (is_neox || is_vision) {
            rctx.compute_block = f16_aa ? rope_neox_f16_aa_inplace : rope_neox_f16_ua_inplace;
        } else {
            rctx.compute_block = f16_aa ? rope_basic_f16_aa_inplace : rope_basic_f16_ua_inplace;
        }
    } else {
        rctx.compute_block = (is_neox || is_vision) ? rope_neox_f32_inplace : rope_basic_f32_inplace;
    }

    const uint32_t ne1 = dst->ne[1];
    const uint32_t ne2 = dst->ne[2];
    const uint32_t ne3 = dst->ne[3];

    uint32_t cs_i2_base  = 0;
    uint32_t cs_i2_count = ne2;
    if (ne3 == 1) {
        const uint32_t i2_first = fastdiv(row_start, &rctx.div_ne1);
        const uint32_t i2_last  = fastdiv(row_start + nrows - 1, &rctx.div_ne1);
        cs_i2_base  = i2_first;
        cs_i2_count = i2_last - i2_first + 1;
    }

    // Precompute cos/sin and batch DMAs across tokens only when ne1 < HTP_ROPE_SPAD_BLOCK;
    // for larger ne1, rope_task already issues full DMA blocks and overlaps cos/sin with DMA.
    const bool want_precomp = (ne1 < HTP_ROPE_SPAD_BLOCK) && (cs_i2_count > 1) &&
                              (src0->nb[2] == ne1 * src0->nb[1]) &&
                              (dst->nb[2] == ne1 * dst->nb[1]);

    if (want_precomp && rctx.ne_rot > 0) {
        const size_t cs_stride = hex_round_up((uint32_t) (rctx.ne_rot * sizeof(float)), 256);
        const size_t cs_off    = hex_round_up(layout.total_bytes, 256);
        const size_t cs_bytes  = (size_t) cs_i2_count * cs_stride;
        if (cs_off + cs_bytes <= octx->ctx->vtcm_size) {
            rctx.cs_table    = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, cs_off);
            rctx.cs_stride   = cs_stride;
            rctx.cs_i2_base  = cs_i2_base;
            rctx.cs_i2_count = cs_i2_count;

            work_queue_run(octx->ctx->hvx_queue, rope_cs_precomp_task, &rctx, MIN(n_hvx, cs_i2_count));
        }
    }

    FARF(HIGH, "rope-%s n-rows %u n-dims %d ne0 %u ext-factor %.6f theta-scale %.6f attn-factor %.6f\n",
         is_f16 ? "f16" : "f32", rctx.nrows, rctx.n_dims, ne0,
         rctx.ext_factor, rctx.theta_scale, rctx.attn_factor);

    work_queue_run(octx->ctx->hvx_queue, rctx.cs_table ? rope_task_precomp : rope_task, &rctx, n_hvx);

    if (pos_buf != octx->ctx->ddr_spad_base) {
        free(pos_buf);
    }

    return err;
}

int op_rope(struct htp_ops_context * octx) {
    if (octx->src[0]->type != octx->dst->type) {
        return HTP_STATUS_NO_SUPPORT;
    }

    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
        case HTP_TYPE_F16:
            return execute_op_rope(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}

#pragma once

#include "qwen4-35b-config.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

namespace q4_hex {

constexpr uint32_t Q4_HTP_TILE_F16    = 2048u;
constexpr uint32_t Q4_HTP_TILE_Q4_0   = 576u;
constexpr uint32_t Q4_HTP_TILE_IQ4_NL = 576u;
constexpr uint32_t Q4_HTP_TILE_Q8_0   = 1088u;
constexpr uint32_t Q4_HTP_TILE_Q6_K   = 896u;
constexpr uint32_t Q4_EXP_SUB_ALIGN   = 128u;

static inline uint32_t htp_tile_size(uint32_t htp_type) {
    switch (htp_type) {
        case HTP_TYPE_Q4_0:   return Q4_HTP_TILE_Q4_0;
        case HTP_TYPE_IQ4_NL: return Q4_HTP_TILE_IQ4_NL;
        case HTP_TYPE_Q8_0:   return Q4_HTP_TILE_Q8_0;
        case HTP_TYPE_Q6_K:   return Q4_HTP_TILE_Q6_K;
        case HTP_TYPE_F16:    return Q4_HTP_TILE_F16;
        default:              return 0u;
    }
}

static inline uint32_t map_ggml_to_htp_type(uint32_t ggml_type) {
    switch (ggml_type) {
        case HTP_TYPE_F32:
        case HTP_TYPE_BF16:
        case HTP_TYPE_F16:
            return HTP_TYPE_F16;
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_Q8_0:
        case HTP_TYPE_Q6_K:
            return ggml_type;
        default:
            return HTP_TYPE_INVALID;
    }
}

static inline uint64_t htp_tiled_matrix_bytes(uint32_t htp_type, uint64_t ne0, uint64_t ne1) {
    const uint32_t tsz = htp_tile_size(htp_type);
    if (tsz == 0u || (ne0 & 31u) != 0u) {
        return 0u;
    }
    const uint64_t n_k_tiles   = ne0 >> 5;
    const uint64_t n_row_tiles = (ne1 + 31u) >> 5;
    return n_row_tiles * n_k_tiles * (uint64_t) tsz;
}

static inline float repack_fp16_to_f32(uint16_t h) {
    const uint32_t w    = (uint32_t) h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two  = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float    exp_scale  = 0x1.0p-112f;
    uint32_t       norm_bits  = (two >> 4) + exp_offset;
    float          norm_val;
    std::memcpy(&norm_val, &norm_bits, sizeof(float));
    norm_val *= exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    uint32_t       denorm_b   = (two >> 17) | magic_mask;
    float          denorm_val;
    std::memcpy(&denorm_val, &denorm_b, sizeof(float));
    denorm_val -= 0.5f;

    uint32_t res_bits;
    if (two < (UINT32_C(1) << 27)) {
        std::memcpy(&res_bits, &denorm_val, sizeof(uint32_t));
    } else {
        std::memcpy(&res_bits, &norm_val, sizeof(uint32_t));
    }
    res_bits |= sign;
    float out;
    std::memcpy(&out, &res_bits, sizeof(float));
    return out;
}

static inline uint16_t repack_f32_to_fp16(float f) {
#if (defined(__ARM_NEON) || defined(__aarch64__)) && (defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE))
    float16x4_t h = vcvt_f16_f32(vdupq_n_f32(f));
    return vget_lane_u16(vreinterpret_u16_f16(h), 0);
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t        exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        const uint32_t half  = 1u << (shift - 1);
        const uint32_t odd   = (mant >> shift) & 1u;
        return (uint16_t) (sign | ((mant + half - 1u + odd) >> shift));
    }
    if (exp == 0xFF - 127 + 15) {
        return mant ? (uint16_t) (sign | 0x7E00u) : (uint16_t) (sign | 0x7C00u);
    }
    const uint32_t odd = (mant >> 13) & 1u;
    mant += 0x00000FFFu + odd;
    if (mant & 0x00800000u) {
        mant = 0;
        ++exp;
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
#endif
}

static inline float repack_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    std::memcpy(dst, &v, sizeof(v));
}

static inline void repack_store_32b_nt(uint8_t * dst, uint32x4_t v0, uint32x4_t v1) {
#if defined(__aarch64__)
    __asm__ __volatile__("stnp %q0, %q1, [%2]" : : "w"(v0), "w"(v1), "r"(dst) : "memory");
#else
    vst1q_u8(dst + 0,  vreinterpretq_u8_u32(v0));
    vst1q_u8(dst + 16, vreinterpretq_u8_u32(v1));
#endif
}

static inline void repack_neon_q4_pack_row_pair(const uint8_t * qs, uint32x2_t & out_lo, uint32x2_t & out_hi) {
    const uint32x4_t   w    = vreinterpretq_u32_u8(vld1q_u8(qs));
    const uint32x2x2_t u    = vuzp_u32(vget_low_u32(w), vget_high_u32(w));
    const uint8x8_t    even = vreinterpret_u8_u32(u.val[0]);
    const uint8x8_t    odd  = vreinterpret_u8_u32(u.val[1]);
    out_lo = vreinterpret_u32_u8(vorr_u8(vand_u8(even, vdup_n_u8(0x0F)), vshl_n_u8(odd, 4)));
    out_hi = vreinterpret_u32_u8(vorr_u8(vshr_n_u8(even, 4), vand_u8(odd, vdup_n_u8(0xF0))));
}

static inline void repack_neon_q4_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
    uint32x2_t lo, hi;
    repack_neon_q4_pack_row_pair(qs, lo, hi);
    repack_store_u32(tile_dst + 0 * 128 + row * 4, vget_lane_u32(lo, 0));
    repack_store_u32(tile_dst + 1 * 128 + row * 4, vget_lane_u32(lo, 1));
    repack_store_u32(tile_dst + 2 * 128 + row * 4, vget_lane_u32(hi, 0));
    repack_store_u32(tile_dst + 3 * 128 + row * 4, vget_lane_u32(hi, 1));
}

static inline void repack_neon_q4_wb_8rows_nt(
        const uint8_t * r0, const uint8_t * r1, const uint8_t * r2, const uint8_t * r3,
        const uint8_t * r4, const uint8_t * r5, const uint8_t * r6, const uint8_t * r7,
        uint8_t * tile_dst, int row0) {
    uint32x2_t l0, h0, l1, h1, l2, h2, l3, h3;
    uint32x2_t l4, h4, l5, h5, l6, h6, l7, h7;
    repack_neon_q4_pack_row_pair(r0 + 2u, l0, h0);
    repack_neon_q4_pack_row_pair(r1 + 2u, l1, h1);
    repack_neon_q4_pack_row_pair(r2 + 2u, l2, h2);
    repack_neon_q4_pack_row_pair(r3 + 2u, l3, h3);
    repack_neon_q4_pack_row_pair(r4 + 2u, l4, h4);
    repack_neon_q4_pack_row_pair(r5 + 2u, l5, h5);
    repack_neon_q4_pack_row_pair(r6 + 2u, l6, h6);
    repack_neon_q4_pack_row_pair(r7 + 2u, l7, h7);

    const uint32x2x2_t tl0 = vtrn_u32(l0, l1);
    const uint32x2x2_t tl1 = vtrn_u32(l2, l3);
    const uint32x2x2_t tl2 = vtrn_u32(l4, l5);
    const uint32x2x2_t tl3 = vtrn_u32(l6, l7);
    const uint32x2x2_t th0 = vtrn_u32(h0, h1);
    const uint32x2x2_t th1 = vtrn_u32(h2, h3);
    const uint32x2x2_t th2 = vtrn_u32(h4, h5);
    const uint32x2x2_t th3 = vtrn_u32(h6, h7);

    const int off = row0 * 4;
    repack_store_32b_nt(tile_dst + 0 * 128 + off, vcombine_u32(tl0.val[0], tl1.val[0]), vcombine_u32(tl2.val[0], tl3.val[0]));
    repack_store_32b_nt(tile_dst + 1 * 128 + off, vcombine_u32(tl0.val[1], tl1.val[1]), vcombine_u32(tl2.val[1], tl3.val[1]));
    repack_store_32b_nt(tile_dst + 2 * 128 + off, vcombine_u32(th0.val[0], th1.val[0]), vcombine_u32(th2.val[0], th3.val[0]));
    repack_store_32b_nt(tile_dst + 3 * 128 + off, vcombine_u32(th0.val[1], th1.val[1]), vcombine_u32(th2.val[1], th3.val[1]));

    uint16_t * sc = (uint16_t *) (tile_dst + 512u) + row0;
    std::memcpy(&sc[0], r0, 2u);
    std::memcpy(&sc[1], r1, 2u);
    std::memcpy(&sc[2], r2, 2u);
    std::memcpy(&sc[3], r3, 2u);
    std::memcpy(&sc[4], r4, 2u);
    std::memcpy(&sc[5], r5, 2u);
    std::memcpy(&sc[6], r6, 2u);
    std::memcpy(&sc[7], r7, 2u);
}

static inline void repack_neon_pack_2bit(uint8x16_t v0, uint8x16_t v1, uint8_t * dst, int row) {
    const uint32x4x2_t z   = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
    const uint32x4_t   p01 = vorrq_u32(z.val[0], vshlq_n_u32(z.val[1], 2));
    const uint32x2x2_t u   = vuzp_u32(vget_low_u32(p01), vget_high_u32(p01));
    const uint32x2_t   out = vorr_u32(u.val[0], vshl_n_u32(u.val[1], 4));
    repack_store_u32(dst + 0 * 128 + row * 4, vget_lane_u32(out, 0));
    repack_store_u32(dst + 1 * 128 + row * 4, vget_lane_u32(out, 1));
}

static inline void repack_neon_q6_k(const uint8_t * blk, int kt_local, uint8_t * lo_pl, uint8_t * hi_pl, int row) {
    const int        c      = kt_local / 4;
    const int        g_sb   = kt_local % 4;
    const uint8_t *  ql     = blk + c * 64 + (g_sb & 1) * 32;
    const uint8_t *  qh     = blk + 128 + c * 32;
    const int8x16_t  lshift = vdupq_n_s8((g_sb >= 2) ? -4 : 0);
    const int8x16_t  hshift = vdupq_n_s8((int8_t) (-2 * g_sb));
    const uint8x16_t mask4  = vdupq_n_u8(0x0F);
    const uint8x16_t mask2  = vdupq_n_u8(0x03);

    const uint8x16_t   lo0  = vandq_u8(vshlq_u8(vld1q_u8(ql + 0), lshift), mask4);
    const uint8x16_t   lo1  = vandq_u8(vshlq_u8(vld1q_u8(ql + 16), lshift), mask4);
    const uint32x4x2_t lz   = vuzpq_u32(vreinterpretq_u32_u8(lo0), vreinterpretq_u32_u8(lo1));
    const uint32x4_t   lout = vorrq_u32(lz.val[0], vshlq_n_u32(lz.val[1], 4));
    repack_store_u32(lo_pl + 0 * 128 + row * 4, vgetq_lane_u32(lout, 0));
    repack_store_u32(lo_pl + 1 * 128 + row * 4, vgetq_lane_u32(lout, 1));
    repack_store_u32(lo_pl + 2 * 128 + row * 4, vgetq_lane_u32(lout, 2));
    repack_store_u32(lo_pl + 3 * 128 + row * 4, vgetq_lane_u32(lout, 3));

    const uint8x16_t hi0 = vandq_u8(vshlq_u8(vld1q_u8(qh + 0), hshift), mask2);
    const uint8x16_t hi1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hshift), mask2);
    repack_neon_pack_2bit(hi0, hi1, hi_pl, row);
}

static inline uint16x8_t repack_load_f16x8_from_f16(const uint16_t * src) {
    return vld1q_u16(src);
}

#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
static inline uint16x8_t repack_load_f16x8_from_f32(const float * src) {
    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src));
    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + 4));
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}

static inline uint16x8_t repack_load_f16x8_from_bf16(const uint16_t * src) {
    const uint16x8_t  bf   = vld1q_u16(src);
    const float32x4_t f_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bf), 16));
    const float32x4_t f_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bf), 16));
    const float16x4_t lo   = vcvt_f16_f32(f_lo);
    const float16x4_t hi   = vcvt_f16_f32(f_hi);
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}
#else
static inline uint16x8_t repack_load_f16x8_from_f32(const float * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = repack_f32_to_fp16(src[i]);
    }
    return vld1q_u16(tmp);
}

static inline uint16x8_t repack_load_f16x8_from_bf16(const uint16_t * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = repack_f32_to_fp16(repack_bf16_to_f32(src[i]));
    }
    return vld1q_u16(tmp);
}
#endif
#endif

static inline void repack_q4_like_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1, uint8_t pad_byte) {
    const uint8_t * sb          = (const uint8_t *) src;
    const int       n_col_tiles = (int) ((ne1 + 31) / 32);
    const int       n_k_tiles   = (int) (ne0 / 32);
    const size_t    row_bytes   = (size_t) n_k_tiles * 18u;

    for (int ct = 0; ct < n_col_tiles; ++ct) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if ((int64_t) ct * 32 + 32 <= ne1) {
            uint8_t * ct_dst = dst + (size_t) ct * (size_t) n_k_tiles * Q4_HTP_TILE_Q4_0;
            for (int row0 = 0; row0 < 32; row0 += 8) {
                const int64_t   base_r = (int64_t) ct * 32 + row0;
                const uint8_t * r0     = sb + (size_t) (base_r + 0) * row_bytes;
                const uint8_t * r1     = r0 + row_bytes;
                const uint8_t * r2     = r1 + row_bytes;
                const uint8_t * r3     = r2 + row_bytes;
                const uint8_t * r4     = r3 + row_bytes;
                const uint8_t * r5     = r4 + row_bytes;
                const uint8_t * r6     = r5 + row_bytes;
                const uint8_t * r7     = r6 + row_bytes;
                for (int kt = 0; kt < n_k_tiles; ++kt) {
                    repack_neon_q4_wb_8rows_nt(
                        r0, r1, r2, r3, r4, r5, r6, r7,
                        ct_dst + (size_t) kt * Q4_HTP_TILE_Q4_0, row0);
                    r0 += 18u; r1 += 18u; r2 += 18u; r3 += 18u;
                    r4 += 18u; r5 += 18u; r6 += 18u; r7 += 18u;
                }
            }
            continue;
        }
#endif
        for (int kt = 0; kt < n_k_tiles; ++kt) {
            uint8_t *  tile_dst  = dst + ((size_t) ct * (size_t) n_k_tiles + (size_t) kt) * Q4_HTP_TILE_Q4_0;
            uint16_t * scale_dst = (uint16_t *) (tile_dst + 512u);
            for (int row = 0; row < 32; ++row) {
                const int64_t r = (int64_t) ct * 32 + row;
                if (r < ne1) {
                    const uint8_t * blk = sb + (size_t) r * row_bytes + (size_t) kt * 18u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q4_wb_row(blk + 2u, tile_dst, row);
#else
                    const uint8_t * qs = blk + 2u;
                    for (int j = 0; j < 4; ++j) {
                        tile_dst[0 * 128 + row * 4 + j] = (uint8_t) (((qs[4 + j] & 0x0F) << 4) | (qs[0 + j] & 0x0F));
                        tile_dst[1 * 128 + row * 4 + j] = (uint8_t) (((qs[12 + j] & 0x0F) << 4) | (qs[8 + j] & 0x0F));
                        tile_dst[2 * 128 + row * 4 + j] = (uint8_t) ((qs[4 + j] & 0xF0) | (qs[0 + j] >> 4));
                        tile_dst[3 * 128 + row * 4 + j] = (uint8_t) ((qs[12 + j] & 0xF0) | (qs[8 + j] >> 4));
                    }
#endif
                    std::memcpy(&scale_dst[row], blk, 2u);
                } else {
                    for (int i = 0; i < 4; ++i) {
                        std::memset(tile_dst + i * 128 + row * 4, pad_byte, 4);
                    }
                    scale_dst[row] = 0u;
                }
            }
        }
    }
#if defined(__aarch64__)
    // Order non-temporal stnp writes before subsequent release stores
    __asm__ __volatile__("dmb oshst" ::: "memory");
#endif
}

static inline void repack_q8_0_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    const uint8_t * sb          = (const uint8_t *) src;
    const int       n_col_tiles = (int) ((ne1 + 31) / 32);
    const int       n_k_tiles   = (int) (ne0 / 32);
    const size_t    row_bytes   = (size_t) n_k_tiles * 34u;

    for (int ct = 0; ct < n_col_tiles; ++ct) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if ((int64_t) ct * 32 + 32 <= ne1) {
            uint8_t * ct_dst = dst + (size_t) ct * (size_t) n_k_tiles * Q4_HTP_TILE_Q8_0;
            for (int row0 = 0; row0 < 32; row0 += 8) {
                const int64_t   base_r = (int64_t) ct * 32 + row0;
                const uint8_t * rp[8];
                for (int k = 0; k < 8; ++k) {
                    rp[k] = sb + (size_t) (base_r + k) * row_bytes;
                }
                for (int kt = 0; kt < n_k_tiles; ++kt) {
                    uint8_t * tile_dst = ct_dst + (size_t) kt * Q4_HTP_TILE_Q8_0;
                    for (int half = 0; half < 2; ++half) {
                        const int off_in = 2 + half * 16;
                        uint32x4_t a0 = vreinterpretq_u32_u8(vld1q_u8(rp[0] + off_in));
                        uint32x4_t a1 = vreinterpretq_u32_u8(vld1q_u8(rp[1] + off_in));
                        uint32x4_t a2 = vreinterpretq_u32_u8(vld1q_u8(rp[2] + off_in));
                        uint32x4_t a3 = vreinterpretq_u32_u8(vld1q_u8(rp[3] + off_in));
                        uint32x4_t b0 = vreinterpretq_u32_u8(vld1q_u8(rp[4] + off_in));
                        uint32x4_t b1 = vreinterpretq_u32_u8(vld1q_u8(rp[5] + off_in));
                        uint32x4_t b2 = vreinterpretq_u32_u8(vld1q_u8(rp[6] + off_in));
                        uint32x4_t b3 = vreinterpretq_u32_u8(vld1q_u8(rp[7] + off_in));

                        const uint32x2x2_t ta0 = vtrn_u32(vget_low_u32(a0),  vget_low_u32(a1));
                        const uint32x2x2_t ta1 = vtrn_u32(vget_high_u32(a0), vget_high_u32(a1));
                        const uint32x2x2_t ta2 = vtrn_u32(vget_low_u32(a2),  vget_low_u32(a3));
                        const uint32x2x2_t ta3 = vtrn_u32(vget_high_u32(a2), vget_high_u32(a3));

                        const uint32x2x2_t tb0 = vtrn_u32(vget_low_u32(b0),  vget_low_u32(b1));
                        const uint32x2x2_t tb1 = vtrn_u32(vget_high_u32(b0), vget_high_u32(b1));
                        const uint32x2x2_t tb2 = vtrn_u32(vget_low_u32(b2),  vget_low_u32(b3));
                        const uint32x2x2_t tb3 = vtrn_u32(vget_high_u32(b2), vget_high_u32(b3));

                        const int p0  = half * 4;
                        const int off = row0 * 4;
                        repack_store_32b_nt(tile_dst + (p0 + 0) * 128 + off, vcombine_u32(ta0.val[0], ta2.val[0]), vcombine_u32(tb0.val[0], tb2.val[0]));
                        repack_store_32b_nt(tile_dst + (p0 + 1) * 128 + off, vcombine_u32(ta0.val[1], ta2.val[1]), vcombine_u32(tb0.val[1], tb2.val[1]));
                        repack_store_32b_nt(tile_dst + (p0 + 2) * 128 + off, vcombine_u32(ta1.val[0], ta3.val[0]), vcombine_u32(tb1.val[0], tb3.val[0]));
                        repack_store_32b_nt(tile_dst + (p0 + 3) * 128 + off, vcombine_u32(ta1.val[1], ta3.val[1]), vcombine_u32(tb1.val[1], tb3.val[1]));
                    }
                    uint16_t * sc = (uint16_t *) (tile_dst + 1024u) + row0;
                    for (int k = 0; k < 8; ++k) {
                        std::memcpy(&sc[k], rp[k], 2u);
                        rp[k] += 34u;
                    }
                }
            }
            continue;
        }
#endif
        for (int kt = 0; kt < n_k_tiles; ++kt) {
            uint8_t *  tile_dst  = dst + ((size_t) ct * (size_t) n_k_tiles + (size_t) kt) * Q4_HTP_TILE_Q8_0;
            uint16_t * scale_dst = (uint16_t *) (tile_dst + 1024u);
            for (int row = 0; row < 32; ++row) {
                const int64_t r = (int64_t) ct * 32 + row;
                if (r < ne1) {
                    const uint8_t * blk = sb + (size_t) r * row_bytes + (size_t) kt * 34u;
                    const uint8_t * qs  = blk + 2u;
                    for (int p = 0; p < 8; ++p) {
                        std::memcpy(tile_dst + p * 128 + row * 4, qs + p * 4, 4);
                    }
                    std::memcpy(&scale_dst[row], blk, 2u);
                } else {
                    for (int p = 0; p < 8; ++p) {
                        std::memset(tile_dst + p * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0u;
                }
            }
        }
    }
#if defined(__aarch64__)
    // Order non-temporal stnp writes before subsequent release stores
    __asm__ __volatile__("dmb oshst" ::: "memory");
#endif
}

static inline void repack_q6_K_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    const uint8_t * sb          = (const uint8_t *) src;
    const int       n_col_tiles = (int) ((ne1 + 31) / 32);
    const int       n_k_tiles   = (int) (ne0 / 32);
    const size_t    sb_per_row  = (size_t) (ne0 / 256);
    const size_t    total_bytes = (size_t) n_col_tiles * (size_t) n_k_tiles * Q4_HTP_TILE_Q6_K;
    std::memset(dst, 0, total_bytes);

    for (int64_t r = 0; r < ne1; ++r) {
        const int       ct      = (int) (r / 32);
        const int       row     = (int) (r % 32);
        const uint8_t * src_row = sb + (size_t) r * sb_per_row * 210u;
        for (int kt = 0; kt < n_k_tiles; ++kt) {
            uint8_t *       tile     = dst + ((size_t) ct * (size_t) n_k_tiles + (size_t) kt) * Q4_HTP_TILE_Q6_K;
            const uint8_t * blk      = src_row + (size_t) (kt / 8) * 210u;
            const int       kt_local = kt % 8;
            uint16_t        dh       = 0u;
            std::memcpy(&dh, blk + 208u, 2u);
            const float     d        = repack_fp16_to_f32(dh);
            const int8_t *  scales   = (const int8_t *) (blk + 192u);
            uint8_t *       lo_pl    = tile;
            uint8_t *       hi_pl    = tile + 512u;
            uint16_t *      sc_pl    = (uint16_t *) (tile + 768u);
#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q6_k(blk, kt_local, lo_pl, hi_pl, row);
#else
            const int       c  = kt_local / 4;
            const int       g0 = kt_local % 4;
            const uint8_t * ql = blk + c * 64;
            const uint8_t * qh = blk + 128 + c * 32;
            for (int lk = 0; lk < 32; ++lk) {
                uint8_t lo = 0, hi = 0;
                switch (g0) {
                    case 0:  lo = ql[lk]      & 0xF; hi = (qh[lk] >> 0) & 3; break;
                    case 1:  lo = ql[lk + 32] & 0xF; hi = (qh[lk] >> 2) & 3; break;
                    case 2:  lo = ql[lk]      >> 4;  hi = (qh[lk] >> 4) & 3; break;
                    default: lo = ql[lk + 32] >> 4;  hi = (qh[lk] >> 6) & 3; break;
                }
                const uint8_t q6  = (uint8_t) (lo | (hi << 4));
                const int     g   = lk >> 2;
                const int     pos = row * 4 + (lk & 3);
                lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4)  << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; ++sub) {
                sc_pl[sub * 32 + row] = repack_f32_to_fp16(d * (float) scales[kt_local * 2 + sub]);
            }
        }
    }
}

static inline void repack_float_to_f16_2d(uint8_t * dst, const void * src, uint32_t ggml_type, int64_t ne0, int64_t ne1) {
    const int n_col_tiles = (int) ((ne1 + 31) / 32);
    const int n_k_tiles   = (int) (ne0 / 32);

    for (int ct = 0; ct < n_col_tiles; ++ct) {
        for (int kt = 0; kt < n_k_tiles; ++kt) {
            uint16_t * tile_dst = (uint16_t *) (dst + ((size_t) ct * (size_t) n_k_tiles + (size_t) kt) * Q4_HTP_TILE_F16);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if ((int64_t) ct * 32 + 32 <= ne1 && (int64_t) kt * 32 + 32 <= ne0) {
                for (int row0 = 0; row0 < 32; row0 += 4) {
                    const int64_t r0 = (int64_t) ct * 32 + row0;
                    for (int cp = 0; cp < 16; cp += 4) {
                        uint32x4_t v0, v1, v2, v3;
                        if (ggml_type == HTP_TYPE_F16) {
                            const uint16_t * p = (const uint16_t *) src;
                            v0 = vreinterpretq_u32_u16(repack_load_f16x8_from_f16(p + (r0 + 0) * ne0 + kt * 32 + 2 * cp));
                            v1 = vreinterpretq_u32_u16(repack_load_f16x8_from_f16(p + (r0 + 1) * ne0 + kt * 32 + 2 * cp));
                            v2 = vreinterpretq_u32_u16(repack_load_f16x8_from_f16(p + (r0 + 2) * ne0 + kt * 32 + 2 * cp));
                            v3 = vreinterpretq_u32_u16(repack_load_f16x8_from_f16(p + (r0 + 3) * ne0 + kt * 32 + 2 * cp));
                        } else if (ggml_type == HTP_TYPE_F32) {
                            const float * p = (const float *) src;
                            v0 = vreinterpretq_u32_u16(repack_load_f16x8_from_f32(p + (r0 + 0) * ne0 + kt * 32 + 2 * cp));
                            v1 = vreinterpretq_u32_u16(repack_load_f16x8_from_f32(p + (r0 + 1) * ne0 + kt * 32 + 2 * cp));
                            v2 = vreinterpretq_u32_u16(repack_load_f16x8_from_f32(p + (r0 + 2) * ne0 + kt * 32 + 2 * cp));
                            v3 = vreinterpretq_u32_u16(repack_load_f16x8_from_f32(p + (r0 + 3) * ne0 + kt * 32 + 2 * cp));
                        } else {
                            const uint16_t * p = (const uint16_t *) src;
                            v0 = vreinterpretq_u32_u16(repack_load_f16x8_from_bf16(p + (r0 + 0) * ne0 + kt * 32 + 2 * cp));
                            v1 = vreinterpretq_u32_u16(repack_load_f16x8_from_bf16(p + (r0 + 1) * ne0 + kt * 32 + 2 * cp));
                            v2 = vreinterpretq_u32_u16(repack_load_f16x8_from_bf16(p + (r0 + 2) * ne0 + kt * 32 + 2 * cp));
                            v3 = vreinterpretq_u32_u16(repack_load_f16x8_from_bf16(p + (r0 + 3) * ne0 + kt * 32 + 2 * cp));
                        }
                        const uint32x2x2_t t0 = vtrn_u32(vget_low_u32(v0), vget_low_u32(v1));
                        const uint32x2x2_t t1 = vtrn_u32(vget_high_u32(v0), vget_high_u32(v1));
                        const uint32x2x2_t t2 = vtrn_u32(vget_low_u32(v2), vget_low_u32(v3));
                        const uint32x2x2_t t3 = vtrn_u32(vget_high_u32(v2), vget_high_u32(v3));
                        vst1q_u16(tile_dst + (cp + 0) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[0], t2.val[0])));
                        vst1q_u16(tile_dst + (cp + 1) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[1], t2.val[1])));
                        vst1q_u16(tile_dst + (cp + 2) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[0], t3.val[0])));
                        vst1q_u16(tile_dst + (cp + 3) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[1], t3.val[1])));
                    }
                }
                continue;
            }
#endif
            for (int cp = 0; cp < 16; ++cp) {
                const int64_t c0 = (int64_t) kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; ++row) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    uint16_t h0 = 0u, h1 = 0u;
                    if (r < ne1) {
                        if (ggml_type == HTP_TYPE_F16) {
                            const uint16_t * p = (const uint16_t *) src + r * ne0;
                            h0 = (c0 < ne0) ? p[c0] : 0u;
                            h1 = (c1 < ne0) ? p[c1] : 0u;
                        } else if (ggml_type == HTP_TYPE_F32) {
                            const float * p = (const float *) src + r * ne0;
                            h0 = (c0 < ne0) ? repack_f32_to_fp16(p[c0]) : 0u;
                            h1 = (c1 < ne0) ? repack_f32_to_fp16(p[c1]) : 0u;
                        } else {
                            const uint16_t * p = (const uint16_t *) src + r * ne0;
                            h0 = (c0 < ne0) ? repack_f32_to_fp16(repack_bf16_to_f32(p[c0])) : 0u;
                            h1 = (c1 < ne0) ? repack_f32_to_fp16(repack_bf16_to_f32(p[c1])) : 0u;
                        }
                    }
                    tile_dst[cp * 64 + row * 2 + 0] = h0;
                    tile_dst[cp * 64 + row * 2 + 1] = h1;
                }
            }
        }
    }
}

static inline bool repack_2d_to_htp(uint8_t * dst, const void * src, uint32_t ggml_type, int64_t ne0, int64_t ne1) {
    switch (ggml_type) {
        case HTP_TYPE_F16:
        case HTP_TYPE_F32:
        case HTP_TYPE_BF16:
            repack_float_to_f16_2d(dst, src, ggml_type, ne0, ne1);
            return true;
        case HTP_TYPE_Q4_0:
            repack_q4_like_2d(dst, src, ne0, ne1, 0x88u);
            return true;
        case HTP_TYPE_IQ4_NL:
            repack_q4_like_2d(dst, src, ne0, ne1, 0x00u);
            return true;
        case HTP_TYPE_Q8_0:
            repack_q8_0_2d(dst, src, ne0, ne1);
            return true;
        case HTP_TYPE_Q6_K:
            repack_q6_K_2d(dst, src, ne0, ne1);
            return true;
        default:
            return false;
    }
}

static inline bool dequant_1d_to_f32(float * dst, const void * src, uint32_t ggml_type, uint64_t n) {
    if (ggml_type == HTP_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return true;
    }
    if (ggml_type == HTP_TYPE_F16) {
        const uint16_t * h = (const uint16_t *) src;
        for (uint64_t i = 0; i < n; ++i) {
            dst[i] = repack_fp16_to_f32(h[i]);
        }
        return true;
    }
    if (ggml_type == HTP_TYPE_BF16) {
        const uint16_t * b = (const uint16_t *) src;
        for (uint64_t i = 0; i < n; ++i) {
            dst[i] = repack_bf16_to_f32(b[i]);
        }
        return true;
    }
    return false;
}

} // namespace q4_hex

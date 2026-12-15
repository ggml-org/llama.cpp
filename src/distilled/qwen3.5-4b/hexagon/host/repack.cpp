#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "repack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <thread>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

namespace q35_hex {
namespace {

static inline float fp16_to_fp32_bits(uint16_t h) {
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
    const float    magic_bias = 0.5f;
    uint32_t       denorm_b   = (two >> 17) | magic_mask;
    float          denorm_val;
    std::memcpy(&denorm_val, &denorm_b, sizeof(float));
    denorm_val -= magic_bias;

    const uint32_t denorm_cutoff = UINT32_C(1) << 27;
    uint32_t       res_bits;
    if (two < denorm_cutoff) {
        std::memcpy(&res_bits, &denorm_val, sizeof(uint32_t));
    } else {
        std::memcpy(&res_bits, &norm_val, sizeof(uint32_t));
    }
    res_bits |= sign;
    float out;
    std::memcpy(&out, &res_bits, sizeof(float));
    return out;
}

static inline uint16_t fp32_to_fp16_bits(float f) {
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
        if (exp < -10) {
            return (uint16_t) sign;
        }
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
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
#endif
}

static inline float bf16_to_fp32_bits(ggml_bf16_t b) {
    uint32_t u = (uint32_t) b.bits << 16;
    float    f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    std::memcpy(dst, &v, sizeof(v));
}

static inline void repack_neon_q4_0_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
    const uint32x4_t   w    = vreinterpretq_u32_u8(vld1q_u8(qs));
    const uint32x2x2_t u    = vuzp_u32(vget_low_u32(w), vget_high_u32(w));
    const uint8x8_t    even = vreinterpret_u8_u32(u.val[0]);
    const uint8x8_t    odd  = vreinterpret_u8_u32(u.val[1]);
    const uint32x2_t   lo   = vreinterpret_u32_u8(vorr_u8(vand_u8(even, vdup_n_u8(0x0F)), vshl_n_u8(odd, 4)));
    const uint32x2_t   hi   = vreinterpret_u32_u8(vorr_u8(vshr_n_u8(even, 4), vand_u8(odd, vdup_n_u8(0xF0))));
    repack_store_u32(tile_dst + 0 * 128 + row * 4, vget_lane_u32(lo, 0));
    repack_store_u32(tile_dst + 1 * 128 + row * 4, vget_lane_u32(lo, 1));
    repack_store_u32(tile_dst + 2 * 128 + row * 4, vget_lane_u32(hi, 0));
    repack_store_u32(tile_dst + 3 * 128 + row * 4, vget_lane_u32(hi, 1));
}

static inline void repack_neon_pack_2bit_plane(uint8x16_t v0, uint8x16_t v1, uint8_t * dst, int row) {
    const uint32x4x2_t z   = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
    const uint32x4_t   p01 = vorrq_u32(z.val[0], vshlq_n_u32(z.val[1], 2));
    const uint32x2x2_t u   = vuzp_u32(vget_low_u32(p01), vget_high_u32(p01));
    const uint32x2_t   out = vorr_u32(u.val[0], vshl_n_u32(u.val[1], 4));
    repack_store_u32(dst + 0 * 128 + row * 4, vget_lane_u32(out, 0));
    repack_store_u32(dst + 1 * 128 + row * 4, vget_lane_u32(out, 1));
}

static inline void repack_neon_q6_k(const block_q6_K * b, int kt_local, uint8_t * lo_pl, uint8_t * hi_pl, int row) {
    const int        c      = kt_local / 4;
    const int        g_sb   = kt_local % 4;
    const uint8_t *  ql     = b->ql + c * 64 + (g_sb & 1) * 32;
    const uint8_t *  qh     = b->qh + c * 32;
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
    repack_neon_pack_2bit_plane(hi0, hi1, hi_pl, row);
}

static inline uint16x8_t repack_neon_load_f16x8(const uint16_t * src) {
    return vld1q_u16(src);
}

#    if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src));
    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + 4));
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    const uint16x8_t  bf   = vld1q_u16((const uint16_t *) src);
    const float32x4_t f_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bf), 16));
    const float32x4_t f_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bf), 16));
    const float16x4_t lo   = vcvt_f16_f32(f_lo);
    const float16x4_t hi   = vcvt_f16_f32(f_hi);
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}
#    else
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = fp32_to_fp16_bits(src[i]);
    }
    return vld1q_u16(tmp);
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = fp32_to_fp16_bits(bf16_to_fp32_bits(src[i]));
    }
    return vld1q_u16(tmp);
}
#    endif

template <typename SrcT>
static void repack_neon_f16_tile(uint16_t * tile_dst, const SrcT * src_slice, int64_t row_stride, int ct, int kt) {
    for (int row0 = 0; row0 < 32; row0 += 4) {
        const SrcT * r0 = src_slice + (int64_t) (ct * 32 + row0 + 0) * row_stride + kt * 32;
        const SrcT * r1 = src_slice + (int64_t) (ct * 32 + row0 + 1) * row_stride + kt * 32;
        const SrcT * r2 = src_slice + (int64_t) (ct * 32 + row0 + 2) * row_stride + kt * 32;
        const SrcT * r3 = src_slice + (int64_t) (ct * 32 + row0 + 3) * row_stride + kt * 32;
        for (int cp = 0; cp < 16; cp += 4) {
            const uint32x4_t   v0 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r0 + 2 * cp));
            const uint32x4_t   v1 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r1 + 2 * cp));
            const uint32x4_t   v2 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r2 + 2 * cp));
            const uint32x4_t   v3 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r3 + 2 * cp));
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
}
#endif

template <typename Fn>
static void repack_parallel_for_ct(size_t matrix_bytes, int n_col_tiles, Fn && fn) {
    int n_threads = 1;
    if (matrix_bytes > 128 * 1024) {
        for (int nt : { 4, 3, 2 }) {
            if (n_col_tiles % nt == 0) {
                n_threads = nt;
                break;
            }
        }
    }

    if (n_threads <= 1) {
        fn(0, n_col_tiles);
        return;
    }

    const int   chunk = n_col_tiles / n_threads;
    std::thread workers[3];
    for (int i = 0; i < n_threads - 1; ++i) {
        workers[i] = std::thread([&fn, i, chunk]() {
            fn(i * chunk, (i + 1) * chunk);
        });
    }
    fn((n_threads - 1) * chunk, n_col_tiles);
    for (int i = 0; i < n_threads - 1; ++i) {
        workers[i].join();
    }
}

template <typename SrcElemT, int ELEMS_PER_KTILE, typename PackTileFn>
static void repack_grid_32(
        uint8_t *       matrix_dst,
        const void *    src_data,
        int64_t         ne0,
        int64_t         ne1,
        size_t          tile_size,
        PackTileFn &&   pack_tile) {
    const SrcElemT * src_slice   = (const SrcElemT *) src_data;
    const int        n_col_tiles = (int) ((ne1 + 31) / 32);
    const int        n_k_tiles   = (int) ((ne0 + 31) / 32);
    const size_t     matrix_size = (size_t) n_col_tiles * (size_t) n_k_tiles * tile_size;
    const int64_t    row_stride  = ne0 / (32 / ELEMS_PER_KTILE);

    repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
        for (int ct = ct0; ct < ct1; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                uint8_t * tile_dst = matrix_dst + ((size_t) ct * (size_t) n_k_tiles + (size_t) kt) * tile_size;
                pack_tile(tile_dst, src_slice, ne0, ne1, row_stride, ct, kt);
            }
        }
    });
}

static void repack_q4_0_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    repack_grid_32<block_q4_0, 1>(dst, src, ne0, ne1, Q35_TILE_SIZE_Q4_0,
        [](uint8_t * tile_dst, const block_q4_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_0 & b = src_slice[r * row_stride + kt];
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q4_0_wb_row(b.qs, tile_dst, row);
#else
                    for (int j = 0; j < 4; ++j) {
                        tile_dst[0 * 128 + row * 4 + j] = (uint8_t) (((b.qs[4 + j] & 0x0F) << 4) | (b.qs[0 + j] & 0x0F));
                        tile_dst[1 * 128 + row * 4 + j] = (uint8_t) (((b.qs[12 + j] & 0x0F) << 4) | (b.qs[8 + j] & 0x0F));
                        tile_dst[2 * 128 + row * 4 + j] = (uint8_t) ((b.qs[4 + j] & 0xF0) | (b.qs[0 + j] >> 4));
                        tile_dst[3 * 128 + row * 4 + j] = (uint8_t) ((b.qs[12 + j] & 0xF0) | (b.qs[8 + j] >> 4));
                    }
#endif
                    scale_dst[row] = b.d;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        std::memset(tile_dst + i * 128 + row * 4, 0x88, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_q4_1_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    repack_grid_32<block_q4_1, 1>(dst, src, ne0, ne1, Q35_TILE_SIZE_Q4_1,
        [](uint8_t * tile_dst, const block_q4_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_1 & b = src_slice[r * row_stride + kt];
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q4_0_wb_row(b.qs, tile_dst, row);
#else
                    for (int j = 0; j < 4; ++j) {
                        tile_dst[0 * 128 + row * 4 + j] = (uint8_t) (((b.qs[4 + j] & 0x0F) << 4) | (b.qs[0 + j] & 0x0F));
                        tile_dst[1 * 128 + row * 4 + j] = (uint8_t) (((b.qs[12 + j] & 0x0F) << 4) | (b.qs[8 + j] & 0x0F));
                        tile_dst[2 * 128 + row * 4 + j] = (uint8_t) ((b.qs[4 + j] & 0xF0) | (b.qs[0 + j] >> 4));
                        tile_dst[3 * 128 + row * 4 + j] = (uint8_t) ((b.qs[12 + j] & 0xF0) | (b.qs[8 + j] >> 4));
                    }
#endif
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        std::memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
        });
}

static void repack_q8_0_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    repack_grid_32<block_q8_0, 1>(dst, src, ne0, ne1, Q35_TILE_SIZE_Q8_0,
        [](uint8_t * tile_dst, const block_q8_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 1024);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q8_0 & b = src_slice[r * row_stride + kt];
                    for (int p = 0; p < 8; ++p) {
                        std::memcpy(tile_dst + p * 128 + row * 4, b.qs + p * 4, 4);
                    }
                    scale_dst[row] = b.d;
                } else {
                    for (int p = 0; p < 8; ++p) {
                        std::memset(tile_dst + p * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

template <typename SrcT, typename ToFp16Fn>
static void repack_float_to_f16_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1, ToFp16Fn && to_fp16) {
    repack_grid_32<SrcT, 32>(dst, src, ne0, ne1, Q35_TILE_SIZE_F16,
        [&](uint8_t * tile_bytes, const SrcT * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint16_t * tile_dst = (uint16_t *) tile_bytes;
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt * 32 + 32 <= ne0) {
                repack_neon_f16_tile(tile_dst, src_slice, row_stride, ct, kt);
                return;
            }
#endif
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r     = ct * 32 + row;
                    const SrcT *  r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    tile_dst[cp * 64 + row * 2 + 0] = (r_ptr && c0 < ne0) ? to_fp16(r_ptr[c0]) : 0;
                    tile_dst[cp * 64 + row * 2 + 1] = (r_ptr && c1 < ne0) ? to_fp16(r_ptr[c1]) : 0;
                }
            }
        });
}

#if !defined(__ARM_NEON) && !defined(__aarch64__)
static inline uint8_t q6_K_get_quant(const block_q6_K * b, int e) {
    const int       c  = e / 128;
    const int       w  = e % 128;
    const int       g  = w / 32;
    const int       l  = w % 32;
    const uint8_t * ql = b->ql + c * 64;
    const uint8_t * qh = b->qh + c * 32;
    uint8_t         lo = 0;
    uint8_t         hi = 0;
    switch (g) {
        case 0:  lo = ql[l]      & 0xF; hi = (qh[l] >> 0) & 3; break;
        case 1:  lo = ql[l + 32] & 0xF; hi = (qh[l] >> 2) & 3; break;
        case 2:  lo = ql[l]      >> 4;  hi = (qh[l] >> 4) & 3; break;
        default: lo = ql[l + 32] >> 4;  hi = (qh[l] >> 6) & 3; break;
    }
    return (uint8_t) (lo | (hi << 4));
}

#endif

// Compact 32x256 Q6_K superblock (6720 B):
//   [0..6144):    8 sub-tiles of 768 B (512 B lo_pl + 256 B hi_pl)
//   [6144..6656): 4 HVX vectors of int8 sub-scales (2 sub-tiles per vector)
//   [6656..6720): 32 fp16 super-scales d (1 per row)
static void repack_q6_K_2d(uint8_t * dst, const void * src, int64_t ne0, int64_t ne1) {
    const block_q6_K * src_slice   = (const block_q6_K *) src;
    const int          n_col_tiles = (int) ((ne1 + 31) / 32);
    const int64_t      sb_per_row  = ne0 / QK_K;
    const size_t       ct_bytes    = (size_t) sb_per_row * Q35_TILE_SIZE_Q6_K;
    const size_t       matrix_size = (size_t) n_col_tiles * ct_bytes;

    repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
        std::memset(dst + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
        const int64_t r0 = (int64_t) ct0 * 32;
        const int64_t r1 = (std::min)((int64_t) ct1 * 32, ne1);
        for (int64_t r = r0; r < r1; r++) {
            const int          ct      = (int) (r / 32);
            const int          row     = (int) (r % 32);
            const block_q6_K * src_row = src_slice + r * sb_per_row;
            for (int64_t sb = 0; sb < sb_per_row; sb++) {
                const block_q6_K * b       = &src_row[sb];
                uint8_t *          sb_dst  = dst + ((size_t) ct * (size_t) sb_per_row + (size_t) sb) * Q35_TILE_SIZE_Q6_K;
                int8_t *           sc_base = (int8_t *) (sb_dst + 6144);
                ggml_half *        d_base  = (ggml_half *) (sb_dst + 6656);
                d_base[row] = b->d;
                for (int kt_local = 0; kt_local < 8; kt_local++) {
                    uint8_t * lo_pl = sb_dst + (size_t) kt_local * 768;
                    uint8_t * hi_pl = lo_pl + 512;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q6_k(b, kt_local, lo_pl, hi_pl, row);
#else
                    for (int lk = 0; lk < 32; lk++) {
                        const uint8_t q6  = q6_K_get_quant(b, kt_local * 32 + lk);
                        const int     g   = lk >> 2;
                        const int     pos = row * 4 + (lk & 3);
                        lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                        hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4)  << ((g & 3) * 2));
                    }
#endif
                    const int p   = kt_local >> 1;
                    const int sub = kt_local & 1;
                    sc_base[p * 128 + sub * 64 + 0  + row] = b->scales[kt_local * 2 + 0];
                    sc_base[p * 128 + sub * 64 + 32 + row] = b->scales[kt_local * 2 + 1];
                }
            }
        }
    });
}

static bool gguf_type_block_info(uint32_t gguf_qtype, uint32_t & blck_size, uint32_t & type_size) {
    switch (gguf_qtype) {
        case GGML_TYPE_F32:    blck_size = 1;   type_size = sizeof(float);       return true;
        case GGML_TYPE_F16:    blck_size = 1;   type_size = sizeof(ggml_fp16_t); return true;
        case GGML_TYPE_BF16:   blck_size = 1;   type_size = sizeof(ggml_bf16_t); return true;
        case GGML_TYPE_Q4_0:   blck_size = 32;  type_size = sizeof(block_q4_0);  return true;
        case GGML_TYPE_Q4_1:   blck_size = 32;  type_size = sizeof(block_q4_1);  return true;
        case GGML_TYPE_Q8_0:   blck_size = 32;  type_size = sizeof(block_q8_0);  return true;
        case GGML_TYPE_Q6_K:   blck_size = 256; type_size = sizeof(block_q6_K);  return true;
        default:               return false;
    }
}

} // namespace

bool q35_is_supported_gguf_qtype(uint32_t gguf_qtype) {
    uint32_t blck = 0;
    uint32_t tsz  = 0;
    return gguf_type_block_info(gguf_qtype, blck, tsz);
}

size_t q35_gguf_row_bytes(uint32_t gguf_qtype, uint64_t ne0) {
    uint32_t blck = 0;
    uint32_t tsz  = 0;
    if (!gguf_type_block_info(gguf_qtype, blck, tsz) || ne0 % blck != 0) {
        return 0;
    }
    return (size_t) (ne0 / blck) * (size_t) tsz;
}

bool q35_plan_1d_f32(uint32_t ne0, uint32_t ne1, q35_wt_desc & out) {
    if (ne0 == 0 || ne1 == 0) {
        return false;
    }
    std::memset(&out, 0, sizeof(out));
    out.type  = HTP_TYPE_F32;
    out.flags = Q35_BUF_WEIGHT;
    out.ne0   = ne0;
    out.ne1   = ne1;
    out.size  = ne0 * (uint32_t) sizeof(float) * ne1;
    return true;
}

bool q35_plan_2d_tiled(uint32_t gguf_qtype, uint32_t ne0, uint32_t ne1, q35_wt_desc & out) {
    uint32_t blck = 0;
    uint32_t tsz  = 0;
    if (ne0 == 0 || ne1 == 0 || !gguf_type_block_info(gguf_qtype, blck, tsz)) {
        return false;
    }
    if (ne0 % blck != 0 || ne0 % 32 != 0) {
        return false;
    }

    uint32_t htp_type = gguf_qtype;
    if (gguf_qtype == GGML_TYPE_F32 || gguf_qtype == GGML_TYPE_BF16) {
        htp_type = HTP_TYPE_F16;
    }

    const uint32_t tile_k    = (uint32_t) q35_type_get_tile_k((int) htp_type);
    const uint32_t tile_size = (uint32_t) q35_type_get_tile_size((int) htp_type);
    if (tile_k == 0 || tile_size == 0 || ne0 % tile_k != 0) {
        return false;
    }

    const uint32_t n_k_tiles   = ne0 / tile_k;
    const uint32_t n_row_tiles = (ne1 + 31u) / 32u;
    const uint64_t total_bytes = (uint64_t) n_row_tiles * (uint64_t) n_k_tiles * (uint64_t) tile_size;
    if (total_bytes > UINT32_MAX) {
        return false;
    }

    std::memset(&out, 0, sizeof(out));
    out.type  = htp_type;
    out.flags = Q35_BUF_WEIGHT | Q35_BUF_TILED;
    out.ne0   = ne0;
    out.ne1   = ne1;
    out.size  = (uint32_t) total_bytes;
    return true;
}

bool q35_dequant_1d_f32(float * dst, const void * src, uint32_t gguf_qtype, uint32_t n) {
    switch (gguf_qtype) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return true;
        case GGML_TYPE_F16: {
            const uint16_t * h = (const uint16_t *) src;
            for (uint32_t i = 0; i < n; ++i) {
                dst[i] = fp16_to_fp32_bits(h[i]);
            }
            return true;
        }
        case GGML_TYPE_BF16: {
            const ggml_bf16_t * b = (const ggml_bf16_t *) src;
            for (uint32_t i = 0; i < n; ++i) {
                dst[i] = bf16_to_fp32_bits(b[i]);
            }
            return true;
        }
        case GGML_TYPE_Q8_0: {
            if (n % 32 != 0) {
                return false;
            }
            const block_q8_0 * blocks = (const block_q8_0 *) src;
            for (uint32_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32_bits(blocks[b].d);
                for (uint32_t i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = d * (float) blocks[b].qs[i];
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_0: {
            if (n % 32 != 0) {
                return false;
            }
            const block_q4_0 * blocks = (const block_q4_0 *) src;
            for (uint32_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32_bits(blocks[b].d);
                for (uint32_t i = 0; i < 16; ++i) {
                    dst[b * 32 + i + 0]  = d * (float) ((int) (blocks[b].qs[i] & 0x0Fu) - 8);
                    dst[b * 32 + i + 16] = d * (float) ((int) (blocks[b].qs[i] >> 4)    - 8);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool q35_repack_2d_rows(void * dst, const void * src, uint32_t gguf_qtype, uint32_t ne0, uint32_t ne1) {
    uint8_t * dst_bytes = (uint8_t *) dst;
    switch (gguf_qtype) {
        case GGML_TYPE_F16:
            repack_float_to_f16_2d<uint16_t>(dst_bytes, src, ne0, ne1, [](uint16_t v) { return v; });
            return true;
        case GGML_TYPE_F32:
            repack_float_to_f16_2d<float>(dst_bytes, src, ne0, ne1, [](float v) { return fp32_to_fp16_bits(v); });
            return true;
        case GGML_TYPE_BF16:
            repack_float_to_f16_2d<ggml_bf16_t>(dst_bytes, src, ne0, ne1,
                [](ggml_bf16_t v) { return fp32_to_fp16_bits(bf16_to_fp32_bits(v)); });
            return true;
        case GGML_TYPE_Q4_0:
            repack_q4_0_2d(dst_bytes, src, ne0, ne1);
            return true;
        case GGML_TYPE_Q4_1:
            repack_q4_1_2d(dst_bytes, src, ne0, ne1);
            return true;
        case GGML_TYPE_Q8_0:
            repack_q8_0_2d(dst_bytes, src, ne0, ne1);
            return true;
        case GGML_TYPE_Q6_K:
            repack_q6_K_2d(dst_bytes, src, ne0, ne1);
            return true;
        default:
            return false;
    }
}

size_t q35_tiled_slice_bytes(uint32_t htp_type, uint32_t ne0, uint32_t slice_rows) {
    const uint32_t tile_k    = (uint32_t) q35_type_get_tile_k((int) htp_type);
    const uint32_t tile_size = (uint32_t) q35_type_get_tile_size((int) htp_type);
    if (tile_k == 0 || tile_size == 0 || ne0 % tile_k != 0) {
        return 0;
    }
    const size_t n_row_tiles = (slice_rows + 31u) / 32u;
    const size_t n_k_tiles   = ne0 / tile_k;
    return n_row_tiles * n_k_tiles * (size_t) tile_size;
}

} // namespace q35_hex

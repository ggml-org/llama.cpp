#include "htp-repack.h"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <thread>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

// 5th-bit plane of one row (qh bit k = quant k), 4-K-grouped layout matching wb planes
static inline void pack_q5_plane(uint8_t * plane, int row, uint32_t qh) {
    for (int j = 0; j < 4; j++) {
        uint32_t v = 0;
        for (int g = 0; g < 8; g++) {
            v |= ((qh >> (4 * g + j)) & 1u) << g;
        }
        plane[row * 4 + j] = (uint8_t) v;
    }
}

static inline uint32_t unpack_q5_plane(const uint8_t * plane, int row) {
    uint32_t qh = 0;
    for (int j = 0; j < 4; j++) {
        const uint32_t v = plane[row * 4 + j];
        for (int g = 0; g < 8; g++) {
            qh |= ((v >> g) & 1u) << (4 * g + j);
        }
    }
    return qh;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    memcpy(dst, &v, sizeof(v));
}

static inline void repack_neon_4bit_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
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

static inline void repack_neon_k4_wb_row(const uint8_t * qs_sub, uint8_t * tile_dst, int row, bool high) {
    const uint32x4_t   w0    = vreinterpretq_u32_u8(vld1q_u8(qs_sub));
    const uint32x4_t   w1    = vreinterpretq_u32_u8(vld1q_u8(qs_sub + 16));
    const uint32x2x2_t u0    = vuzp_u32(vget_low_u32(w0), vget_high_u32(w0));
    const uint32x2x2_t u1    = vuzp_u32(vget_low_u32(w1), vget_high_u32(w1));
    const uint8x8_t    even0 = vreinterpret_u8_u32(u0.val[0]);
    const uint8x8_t    odd0  = vreinterpret_u8_u32(u0.val[1]);
    const uint8x8_t    even1 = vreinterpret_u8_u32(u1.val[0]);
    const uint8x8_t    odd1  = vreinterpret_u8_u32(u1.val[1]);
    const uint32x2_t   p01   = vreinterpret_u32_u8(high
        ? vorr_u8(vshr_n_u8(even0, 4), vand_u8(odd0, vdup_n_u8(0xF0)))
        : vorr_u8(vand_u8(even0, vdup_n_u8(0x0F)), vshl_n_u8(odd0, 4)));
    const uint32x2_t   p23   = vreinterpret_u32_u8(high
        ? vorr_u8(vshr_n_u8(even1, 4), vand_u8(odd1, vdup_n_u8(0xF0)))
        : vorr_u8(vand_u8(even1, vdup_n_u8(0x0F)), vshl_n_u8(odd1, 4)));
    repack_store_u32(tile_dst + 0 * 128 + row * 4, vget_lane_u32(p01, 0));
    repack_store_u32(tile_dst + 1 * 128 + row * 4, vget_lane_u32(p01, 1));
    repack_store_u32(tile_dst + 2 * 128 + row * 4, vget_lane_u32(p23, 0));
    repack_store_u32(tile_dst + 3 * 128 + row * 4, vget_lane_u32(p23, 1));
}

static inline uint32x4_t repack_neon_transpose_2bit_4x4(uint32x4_t w) {
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 6)), vdupq_n_u32(0x00CC00CCu));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 6)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 12)), vdupq_n_u32(0x0000F0F0u));
    return veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 12)));
}

static inline void repack_neon_q2_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    const uint32x4_t w = repack_neon_transpose_2bit_4x4(vreinterpretq_u32_u8(vld1q_u8(qs)));
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_q1_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    uint32x4_t w = vreinterpretq_u32_u8(vld1q_u8(qs));
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 1)), vdupq_n_u32(0x22222222u));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 1)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 3)), vdupq_n_u32(0x0A0A0A0Au));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 3)));
    w = repack_neon_transpose_2bit_4x4(w);
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_pack_2bit_plane(uint8x16_t v0, uint8x16_t v1, uint8_t * dst, int row) {
    const uint32x4x2_t z   = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
    const uint32x4_t   p01 = vorrq_u32(z.val[0], vshlq_n_u32(z.val[1], 2));
    const uint32x2x2_t u   = vuzp_u32(vget_low_u32(p01), vget_high_u32(p01));
    const uint32x2_t   out = vorr_u32(u.val[0], vshl_n_u32(u.val[1], 4));
    repack_store_u32(dst + 0 * 128 + row * 4, vget_lane_u32(out, 0));
    repack_store_u32(dst + 1 * 128 + row * 4, vget_lane_u32(out, 1));
}

static inline void repack_neon_q2_3_k_low2(const uint8_t * qs, int kt_local, uint8_t * lo_pl, int row) {
    const uint8_t *  qs_sub = qs + (kt_local / 4) * 32;
    const int8x16_t  shift  = vdupq_n_s8(-2 * (kt_local % 4));
    const uint8x16_t mask   = vdupq_n_u8(0x03);
    const uint8x16_t v0     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub +  0), shift), mask);
    const uint8x16_t v1     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub + 16), shift), mask);
    repack_neon_pack_2bit_plane(v0, v1, lo_pl, row);
}

static inline void repack_neon_q3_k_hmask(const uint8_t * hmask, int kt_local, uint8_t * neg_pl, int row) {
    static const uint32_t mask_words[4] = { 0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u };
    const uint8x16_t m0   = vreinterpretq_u8_u32(vld1q_u32(mask_words));
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t hbit = vdupq_n_u8((uint8_t) (1u << kt_local));
    const uint8x16_t b0   = vbicq_u8(m0, vtstq_u8(vld1q_u8(hmask +  0), hbit));
    const uint8x16_t b1   = vbicq_u8(m1, vtstq_u8(vld1q_u8(hmask + 16), hbit));
    const uint32x4_t b01  = vreinterpretq_u32_u8(vorrq_u8(b0, b1));
    const uint32x2_t f0   = vorr_u32(vget_low_u32(b01), vget_high_u32(b01));
    const uint32x2_t f1   = vpadd_u32(f0, f0);
    repack_store_u32(neg_pl + row * 4, vget_lane_u32(f1, 0));
}

static inline void repack_neon_q6_k(const block_q6_K * b, int kt_local, uint8_t * lo_pl, uint8_t * hi_pl, int row) {
    const int        c      = kt_local / 4;
    const int        g_sb   = kt_local % 4;
    const uint8_t *  ql     = b->ql + c * 64 + (g_sb & 1) * 32;
    const uint8_t *  qh     = b->qh + c * 32;
    const int8x16_t  lshift = vdupq_n_s8((g_sb >= 2) ? -4 : 0);
    const int8x16_t  hshift = vdupq_n_s8(-2 * g_sb);
    const uint8x16_t mask4  = vdupq_n_u8(0x0F);
    const uint8x16_t mask2  = vdupq_n_u8(0x03);

    const uint8x16_t lo0  = vandq_u8(vshlq_u8(vld1q_u8(ql +  0), lshift), mask4);
    const uint8x16_t lo1  = vandq_u8(vshlq_u8(vld1q_u8(ql + 16), lshift), mask4);
    const uint32x4x2_t lz = vuzpq_u32(vreinterpretq_u32_u8(lo0), vreinterpretq_u32_u8(lo1));
    const uint32x4_t lout = vorrq_u32(lz.val[0], vshlq_n_u32(lz.val[1], 4));
    repack_store_u32(lo_pl + 0 * 128 + row * 4, vgetq_lane_u32(lout, 0));
    repack_store_u32(lo_pl + 1 * 128 + row * 4, vgetq_lane_u32(lout, 1));
    repack_store_u32(lo_pl + 2 * 128 + row * 4, vgetq_lane_u32(lout, 2));
    repack_store_u32(lo_pl + 3 * 128 + row * 4, vgetq_lane_u32(lout, 3));

    const uint8x16_t hi0 = vandq_u8(vshlq_u8(vld1q_u8(qh +  0), hshift), mask2);
    const uint8x16_t hi1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hshift), mask2);
    repack_neon_pack_2bit_plane(hi0, hi1, hi_pl, row);
}

static inline void repack_neon_q5_k_qh(const uint8_t * qh, uint8_t hbit, uint8_t * plane, int row) {
    static const uint32_t mask_words[4] = { 0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u };
    const uint8x16_t m0   = vreinterpretq_u8_u32(vld1q_u32(mask_words));
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t vbit = vdupq_n_u8(hbit);
    const uint8x16_t b0   = vandq_u8(vtstq_u8(vld1q_u8(qh +  0), vbit), m0);
    const uint8x16_t b1   = vandq_u8(vtstq_u8(vld1q_u8(qh + 16), vbit), m1);
    const uint32x4_t b01  = vreinterpretq_u32_u8(vorrq_u8(b0, b1));
    const uint32x2_t f0   = vorr_u32(vget_low_u32(b01), vget_high_u32(b01));
    const uint32x2_t f1   = vpadd_u32(f0, f0);
    repack_store_u32(plane + row * 4, vget_lane_u32(f1, 0));
}

static inline uint16x8_t repack_neon_load_f16x8(const uint16_t * src) {
    return vld1q_u16(src);
}

#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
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
#else
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(src[i]);
    }
    return vld1q_u16(tmp);
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(src[i]));
    }
    return vld1q_u16(tmp);
}
#endif

template <typename SrcT>
static void repack_neon_f16_tile(uint16_t * tile_dst, const SrcT * src_slice, int64_t row_stride, int ct, int kt) {
    for (int row0 = 0; row0 < 32; row0 += 4) {
        const SrcT * r0 = src_slice + (int64_t) (ct * 32 + row0 + 0) * row_stride + kt * 32;
        const SrcT * r1 = src_slice + (int64_t) (ct * 32 + row0 + 1) * row_stride + kt * 32;
        const SrcT * r2 = src_slice + (int64_t) (ct * 32 + row0 + 2) * row_stride + kt * 32;
        const SrcT * r3 = src_slice + (int64_t) (ct * 32 + row0 + 3) * row_stride + kt * 32;
        for (int cp = 0; cp < 16; cp += 4) {
            const uint32x4_t v0 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r0 + 2 * cp));
            const uint32x4_t v1 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r1 + 2 * cp));
            const uint32x4_t v2 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r2 + 2 * cp));
            const uint32x4_t v3 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r3 + 2 * cp));

            const uint32x2x2_t t0 = vtrn_u32(vget_low_u32(v0),  vget_low_u32(v1));
            const uint32x2x2_t t1 = vtrn_u32(vget_high_u32(v0), vget_high_u32(v1));
            const uint32x2x2_t t2 = vtrn_u32(vget_low_u32(v2),  vget_low_u32(v3));
            const uint32x2x2_t t3 = vtrn_u32(vget_high_u32(v2), vget_high_u32(v3));

            vst1q_u16(tile_dst + (cp + 0) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[0], t2.val[0])));
            vst1q_u16(tile_dst + (cp + 1) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[1], t2.val[1])));
            vst1q_u16(tile_dst + (cp + 2) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[0], t3.val[0])));
            vst1q_u16(tile_dst + (cp + 3) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[1], t3.val[1])));
        }
    }
}
#endif

// --- Generic 32x32 tile grid walkers for block-32 and float types ---

template <typename Fn>
static void repack_parallel_for_ct(size_t slice_bytes, int n_col_tiles, Fn && fn) {
    int n_threads = 1;
    if (slice_bytes > 128 * 1024) {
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

    const int chunk = n_col_tiles / n_threads;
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
static void repack_to_tiled_grid_32(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                    size_t tile_size, PackTileFn && pack_tile) {
    const SrcElemT * src_matrix = (const SrcElemT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t slice_size = (size_t) ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const SrcElemT * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * row_stride);
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    pack_tile(tile_dst, src_slice, ne0, ne1, row_stride, ct, kt);
                }
            }
        });
    }
}

template <typename DstElemT, int ELEMS_PER_KTILE, typename UnpackTileFn>
static void unpack_from_tiled_grid_32(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                      size_t tile_size, UnpackTileFn && unpack_tile) {
    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size     = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice   = offset / slice_size;
    int64_t end_slice           = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        const int64_t start_row = slice_offset_start / row_size_bytes;
        const int64_t end_row   = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);

        const int start_ct = (int) (start_row / 32);
        const int end_ct   = (std::min)((int) ((end_row + 31) / 32), n_col_tiles);

        DstElemT * dst_slice = (DstElemT *) (dst_bytes + (cur_start_byte - offset));
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_ct; ct < end_ct; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                unpack_tile(dst_slice, tile_src, ne0, start_row, end_row, row_stride, ct, kt);
            }
        }
    }
}

// --- Block-32 Quantized Types (Q4_0, IQ4_NL, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4) ---

static inline void repack_4bit_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    repack_neon_4bit_wb_row(qs, tile_dst, row);
#else
    for (int j = 0; j < 4; ++j) {
        tile_dst[0 * 128 + row * 4 + j] = (uint8_t) (((qs[4 + j] & 0x0F) << 4) | (qs[0 + j] & 0x0F));
        tile_dst[1 * 128 + row * 4 + j] = (uint8_t) (((qs[12 + j] & 0x0F) << 4) | (qs[8 + j] & 0x0F));
        tile_dst[2 * 128 + row * 4 + j] = (uint8_t) ((qs[4 + j] & 0xF0) | (qs[0 + j] >> 4));
        tile_dst[3 * 128 + row * 4 + j] = (uint8_t) ((qs[12 + j] & 0xF0) | (qs[8 + j] >> 4));
    }
#endif
}

static inline void unpack_4bit_wb_row(uint8_t * qs, const uint8_t * tile_src, int row) {
    for (int j = 0; j < 4; ++j) {
        const uint8_t p0 = tile_src[0 * 128 + row * 4 + j];
        const uint8_t p1 = tile_src[1 * 128 + row * 4 + j];
        const uint8_t p2 = tile_src[2 * 128 + row * 4 + j];
        const uint8_t p3 = tile_src[3 * 128 + row * 4 + j];
        qs[0 + j]  = (uint8_t) ((p0 & 0x0F) | ((p2 & 0x0F) << 4));
        qs[4 + j]  = (uint8_t) ((p0 >> 4)   | (p2 & 0xF0));
        qs[8 + j]  = (uint8_t) ((p1 & 0x0F) | ((p3 & 0x0F) << 4));
        qs[12 + j] = (uint8_t) ((p1 >> 4)   | (p3 & 0xF0));
    }
}

static void repack_q4_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](uint8_t * tile_dst, const block_q4_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_0 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[row] = b.d;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0x88, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q4_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](block_q4_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q4_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.d = scale_src[row];
                }
            }
        });
}

static void repack_q4_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](uint8_t * tile_dst, const block_q4_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_1 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
        });
}

static void repack_tiled_q4_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](block_q4_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q4_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.d = scale_src[2 * row + 0];
                    b.m = scale_src[2 * row + 1];
                }
            }
        });
}

static void repack_q5_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](uint8_t * tile_dst, const block_q5_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t *   plane_dst = tile_dst + 512;
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 640);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q5_0 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    uint32_t qh;
                    memcpy(&qh, b.qh, sizeof(qh));
                    pack_q5_plane(plane_dst, row, ~qh);
                    scale_dst[row] = b.d;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    memset(plane_dst + row * 4, 0, 4);
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q5_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](block_q5_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint8_t *   plane_src = tile_src + 512;
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 640);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q5_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    const uint32_t qh = ~unpack_q5_plane(plane_src, row);
                    memcpy(b.qh, &qh, sizeof(qh));
                    b.d = scale_src[row];
                }
            }
        });
}

// Q5_1 uses the Q5_K tile layout
static void repack_q5_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](uint8_t * tile_dst, const block_q5_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            uint8_t *   plane_dst = tile_dst + 640;
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q5_1 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    uint32_t qh;
                    memcpy(&qh, b.qh, sizeof(qh));
                    pack_q5_plane(plane_dst, row, qh);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    memset(plane_dst + row * 4, 0, 4);
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
        });
}

static void repack_tiled_q5_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](block_q5_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            const uint8_t *   plane_src = tile_src + 640;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q5_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    const uint32_t qh = unpack_q5_plane(plane_src, row);
                    memcpy(b.qh, &qh, sizeof(qh));
                    b.d = scale_src[2 * row + 0];
                    b.m = scale_src[2 * row + 1];
                }
            }
        });
}

static void repack_mxfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_mxfp4, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](uint8_t * tile_dst, const block_mxfp4 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t *  scale_dst = tile_dst + 512;
            const bool valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_mxfp4 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[row] = b.e;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_mxfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_mxfp4, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](block_mxfp4 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint8_t * scale_src = tile_src + 512;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_mxfp4 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.e = scale_src[row];
                }
            }
        });
}

static void repack_q8_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q8_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](uint8_t * tile_dst, const block_q8_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 1024);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q8_0 & b = src_slice[r * row_stride + kt];
                    for (int p = 0; p < 8; ++p) {
                        memcpy(tile_dst + p * 128 + row * 4, b.qs + p * 4, 4);
                    }
                    scale_dst[row] = b.d;
                } else {
                    for (int p = 0; p < 8; ++p) {
                        memset(tile_dst + p * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q8_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q8_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](block_q8_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 1024);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q8_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    for (int p = 0; p < 8; ++p) {
                        memcpy(b.qs + p * 4, tile_src + p * 128 + row * 4, 4);
                    }
                    b.d = scale_src[row];
                }
            }
        });
}

// --- Float Types (F16, F32, BF16 -> f16_tiled HMX layout) ---

static void repack_q2_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_q2_0 * src = (const block_q2_0 *) data;
    const int64_t blocks_per_row = t->ne[0] / 64;
    const int64_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = blocks_per_row;
    const size_t matrix_size = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_q2_0 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);
            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t row_index = r0; row_index < r1; ++row_index) {
                const int64_t ct = row_index / 32;
                const int row = (int) (row_index % 32);
                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    const block_q2_0 * block = src_slice + row_index * blocks_per_row + kt;
                    uint8_t * tile = dst_slice + (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_Q2_0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    repack_neon_q2_0_block(block->qs, tile, row);
#else
                    for (int group = 0; group < 16; ++group) {
                        for (int byte = 0; byte < 4; ++byte) {
                            const int k = 4 * group + byte;
                            const uint8_t code = (block->qs[k / 4] >> (2 * (k % 4))) & 3;
                            tile[(group >> 2) * 128 + 4 * row + byte] |= code << (2 * (group & 3));
                        }
                    }
#endif
                    memcpy(tile + 512 + 2 * row, &block->d, sizeof(block->d));
                }
            }
        });
    }
}

static void repack_tiled_q2_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));

    const size_t first_block = offset / sizeof(block_q2_0);
    const size_t end_block = (offset + size + sizeof(block_q2_0) - 1) / sizeof(block_q2_0);
    const size_t blocks_per_row = t->ne[0] / 64;
    const size_t blocks_per_slice = t->ne[1] * blocks_per_row;
    const size_t n_weight_tiles = blocks_per_row;
    const size_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t row_index = in_slice / blocks_per_row;
        const size_t kt = in_slice % blocks_per_row;
        const size_t ct = row_index / 32;
        const size_t row = row_index % 32;
        const uint8_t * tile = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_Q2_0;

        block_q2_0 block = {};
        memcpy(&block.d, tile + 512 + 2 * row, sizeof(block.d));
        for (int group = 0; group < 16; ++group) {
            for (int byte = 0; byte < 4; ++byte) {
                const uint8_t packed = tile[(group >> 2) * 128 + 4 * row + byte];
                const uint8_t code = (packed >> (2 * (group & 3))) & 3;
                block.qs[group] |= code << (2 * byte);
            }
        }

        const size_t block_begin = block_index * sizeof(block_q2_0);
        const size_t copy_begin = (std::max)(block_begin, offset);
        const size_t copy_end = (std::min)(block_begin + sizeof(block_q2_0), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset, (const uint8_t *) &block + copy_begin - block_begin, copy_end - copy_begin);
    }
}

template <typename SrcT, typename ToFp16Fn>
static void repack_float_to_f16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size, ToFp16Fn && to_fp16) {
    repack_to_tiled_grid_32<SrcT, 32>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_F16,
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
                    const int64_t r = ct * 32 + row;
                    const SrcT * r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    tile_dst[cp * 64 + row * 2 + 0] = (r_ptr && c0 < ne0) ? to_fp16(r_ptr[c0]) : 0;
                    tile_dst[cp * 64 + row * 2 + 1] = (r_ptr && c1 < ne0) ? to_fp16(r_ptr[c1]) : 0;
                }
            }
        });
}

template <typename DstT, typename FromFp16Fn>
static void unpack_f16_tiled_to_float(void * data, const ggml_tensor * t, size_t offset, size_t size, FromFp16Fn && from_fp16) {
    unpack_from_tiled_grid_32<DstT, 32>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_F16,
        [&](DstT * dst_slice, const uint8_t * tile_bytes, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint16_t * tile_src = (const uint16_t *) tile_bytes;
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row) {
                        DstT * r_ptr = dst_slice + (r - start_row) * row_stride;
                        if (c0 < ne0) r_ptr[c0] = from_fp16(tile_src[cp * 64 + row * 2 + 0]);
                        if (c1 < ne0) r_ptr[c1] = from_fp16(tile_src[cp * 64 + row * 2 + 1]);
                    }
                }
            }
        });
}

// --- Generic K-Quant (super-block 256) grid walkers ---

template <typename BlockT, typename PackKtFn>
static void repack_kquant_to_tiled_grid(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                        size_t tile_size, PackKtFn && pack_kt) {
    GGML_ASSERT(offset == 0);
    GGML_UNUSED(size);

    const BlockT * src_matrix = (const BlockT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles    = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles      = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const int64_t sb_per_row = ne0 / QK_K;

    for (int64_t slice_idx = 0; slice_idx < ne2 * ne3; slice_idx++) {
        const BlockT * src_slice = src_matrix + slice_idx * (ne1 * sb_per_row);
        uint8_t * matrix_dst     = (uint8_t *) t->data + slice_idx * matrix_size;
        const size_t ct_bytes    = (size_t) n_k_tiles * tile_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            // Padding rows and OR-ed bit planes require zeroed tiles
            memset(matrix_dst + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);

            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, ne1);
            for (int64_t r = r0; r < r1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const BlockT * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    pack_kt(tile, &src_row[kt / 8], row, kt % 8);
                }
            }
        });
    }
}

template <typename BlockT, typename UnpackSbFn>
static void unpack_kquant_from_tiled_grid(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                          size_t tile_size, UnpackSbFn && unpack_sb) {
    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles    = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles      = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const int64_t sb_per_row = ne0 / QK_K;

    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size     = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice   = offset / slice_size;
    int64_t end_slice           = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        const int64_t start_row = slice_offset_start / row_size_bytes;
        const int64_t end_row   = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);

        BlockT * dst_slice         = (BlockT *) (dst_bytes + (cur_start_byte - offset));
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int64_t r = start_row; r < end_row; r++) {
            const int ct  = (int) (r / 32);
            const int row = (int) (r % 32);
            BlockT * dst_row = dst_slice + (r - start_row) * sb_per_row;

            for (int64_t sb = 0; sb < sb_per_row; sb++) {
                BlockT * b = &dst_row[sb];
                memset(b, 0, sizeof(BlockT));
                const uint8_t * sb_tiles = matrix_src + ((size_t) ct * n_k_tiles + sb * 8) * tile_size;
                unpack_sb(b, sb_tiles, tile_size, row);
            }
        }
    }
}

// --- K-Quant Helpers & Per-Type Implementations (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) ---

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// unsigned 6-bit value (0..63) of element e of a Q6_K block, same bit layout as dequantize_row_q6_K
static inline uint8_t q6_K_get_quant(const block_q6_K * b, int e) {
    const int c = e / 128;
    const int w = e % 128;
    const int g = w / 32;
    const int l = w % 32;
    const uint8_t * ql = b->ql + c * 64;
    const uint8_t * qh = b->qh + c * 32;
    uint8_t lo, hi;
    switch (g) {
        case 0:  lo = ql[l]      & 0xF; hi = (qh[l] >> 0) & 3; break;
        case 1:  lo = ql[l + 32] & 0xF; hi = (qh[l] >> 2) & 3; break;
        case 2:  lo = ql[l]      >> 4;  hi = (qh[l] >> 4) & 3; break;
        default: lo = ql[l + 32] >> 4;  hi = (qh[l] >> 6) & 3; break;
    }
    return (uint8_t) (lo | (hi << 4));
}
#endif

static void repack_q6_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q6_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](uint8_t * tile, const block_q6_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            uint8_t * lo_pl   = tile;
            uint8_t * hi_pl   = tile + 512;
            ggml_half * sc_pl = (ggml_half *) (tile + 768);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q6_k(b, kt_local, lo_pl, hi_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const uint8_t q6 = q6_K_get_quant(b, kt_local * 32 + lk);
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) b->scales[kt_local * 2 + sub]);
            }
        });
}

static void repack_tiled_q6_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q6_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](block_q6_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   hi_pl = tile + 512;
                const ggml_half * sc_pl = (const ggml_half *) (tile + 768);

                const int c  = kt_local / 4;
                const int g  = kt_local % 4;
                uint8_t * ql = b->ql + c * 64;
                uint8_t * qh = b->qh + c * 32;

                for (int lk = 0; lk < 32; lk++) {
                    const int g_tile = lk >> 2;
                    const int pos    = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g_tile >> 1) * 128 + pos] >> ((g_tile & 1) * 4)) & 0xF;
                    const uint8_t hi = (hi_pl[(g_tile >> 2) * 128 + pos] >> ((g_tile & 3) * 2)) & 3;

                    switch (g) {
                        case 0:  ql[lk]      |= lo;        qh[lk] |= (hi << 0); break;
                        case 1:  ql[lk + 32] |= lo;        qh[lk] |= (hi << 2); break;
                        case 2:  ql[lk]      |= (lo << 4); qh[lk] |= (hi << 4); break;
                        default: ql[lk + 32] |= (lo << 4); qh[lk] |= (hi << 6); break;
                    }
                }

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                }
            }

            float max_abs_scale = 0.0f;
            for (int s = 0; s < 16; s++) {
                max_abs_scale = (std::max)(max_abs_scale, fabsf(sub_scales[s]));
            }

            if (max_abs_scale == 0.0f) {
                b->d = GGML_FP32_TO_FP16(0.0f);
            } else {
                b->d = GGML_FP32_TO_FP16(max_abs_scale / 127.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    const int sc = (int) roundf(sub_scales[s] * inv_d);
                    b->scales[s] = (int8_t) (std::max)(-128, (std::min)(127, sc));
                }
            }
        });
}

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// low 2 bits (0..3) of element e of a Q2_K or Q3_K block, same bit layout as dequantize_row_q2_K / q3_K
static inline uint8_t q2_3_K_get_low2(const uint8_t * qs, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (qs[c * 32 + l] >> (2 * j)) & 3;
}

// hmask bit of element e of a Q3_K block, same bit layout as dequantize_row_q3_K
static inline bool q3_K_get_hbit(const block_q3_K * b, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (b->hmask[l] >> (c * 4 + j)) & 1;
}
#endif

// signed 6-bit scale j (-32..31) of a Q3_K block, same packing as quantize_row_q3_K_ref
static inline int q3_K_get_scale(const uint8_t * scales, int j) {
    const int lo = (j < 8) ? (scales[j] & 0xF) : (scales[j - 8] >> 4);
    const int hi = (scales[8 + j % 4] >> (2 * (j / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

// read-back: find fp16 d and l[j] in [lmin, lmax] with fp16(d * l[j]) == prod[j] for all j, false if none
static bool hexagon_recover_k_scales(const ggml_half * prod, int n, int lmin, int lmax, ggml_half * d_out, int * l_out) {
    int jmax = 0;
    for (int j = 1; j < n; j++) {
        if (fabsf(GGML_FP16_TO_FP32(prod[j])) > fabsf(GGML_FP16_TO_FP32(prod[jmax]))) {
            jmax = j;
        }
    }
    const float pmax = GGML_FP16_TO_FP32(prod[jmax]);
    if (pmax == 0.0f) {
        *d_out = GGML_FP32_TO_FP16(0.0f);
        for (int j = 0; j < n; j++) {
            l_out[j] = 0;
        }
        return true;
    }

    // the quantizers put the largest scale at or near the range end, so try large |l| first
    const int lext = (std::max)(-lmin, lmax);
    for (int a = lext; a >= 1; a--) {
        for (int sign : { 1, -1 }) {
            const int lj = sign * a;
            if (lj < lmin || lj > lmax) {
                continue;
            }
            const ggml_half d0 = GGML_FP32_TO_FP16(pmax / (float) lj);
            for (int ulp : { 0, -1, 1 }) {
                ggml_half d = d0;
                uint16_t bits;
                memcpy(&bits, &d, sizeof(bits));
                bits = (uint16_t) (bits + ulp);
                memcpy(&d, &bits, sizeof(bits));

                const float df = GGML_FP16_TO_FP32(d);
                if (!std::isfinite(df) || df == 0.0f) {
                    continue;
                }
                bool ok = true;
                for (int j = 0; j < n && ok; j++) {
                    const int l = (int) roundf(GGML_FP16_TO_FP32(prod[j]) / df);
                    const ggml_half p = GGML_FP32_TO_FP16(df * (float) l);
                    ok = l >= lmin && l <= lmax && memcmp(&p, &prod[j], sizeof(p)) == 0;
                    l_out[j] = l;
                }
                if (ok) {
                    *d_out = d;
                    return true;
                }
            }
        }
    }
    return false;
}

static void repack_q3_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q3_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](uint8_t * tile, const block_q3_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            uint8_t * lo_pl   = tile;
            uint8_t * neg_pl  = tile + 256;
            ggml_half * sc_pl = (ggml_half *) (tile + 384);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
            repack_neon_q3_k_hmask(b->hmask, kt_local, neg_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const int e   = kt_local * 32 + lk;
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, e) << ((g & 3) * 2));
                if (!q3_K_get_hbit(b, e)) {
                    neg_pl[pos] |= (uint8_t) (1 << g);
                }
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) q3_K_get_scale(b->scales, kt_local * 2 + sub));
            }
        });
}

static void repack_tiled_q3_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q3_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](block_q3_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile   = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl  = tile;
                const uint8_t *   neg_pl = tile + 256;
                const ggml_half * sc_pl  = (const ggml_half *) (tile + 384);

                for (int lk = 0; lk < 32; lk++) {
                    const int e   = kt_local * 32 + lk;
                    const int g   = lk >> 2;
                    const int pos = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;

                    const int c = e / 128;
                    const int j = (e % 128) / 32;
                    const int l = e % 32;
                    b->qs[c * 32 + l] |= (uint8_t) (lo << (2 * j));
                    if (!((neg_pl[pos] >> g) & 1)) {
                        b->hmask[l] |= (uint8_t) (1 << (c * 4 + j));
                    }
                }

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
            }

            int ls[16];
            if (!hexagon_recover_k_scales(sub_scales, 16, -32, 31, &b->d, ls)) {
                float max_scale = 0.0f;
                for (int s = 0; s < 16; s++) {
                    if (fabsf(GGML_FP16_TO_FP32(sub_scales[s])) > fabsf(max_scale)) {
                        max_scale = GGML_FP16_TO_FP32(sub_scales[s]);
                    }
                }
                b->d = GGML_FP32_TO_FP16(-max_scale / 32.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    ls[s] = (std::max)(-32, (std::min)(31, (int) roundf(GGML_FP16_TO_FP32(sub_scales[s]) * inv_d)));
                }
            }

            for (int s = 0; s < 16; s++) {
                const int l = ls[s] + 32;
                if (s < 8) {
                    b->scales[s] = l & 0xF;
                } else {
                    b->scales[s - 8] |= (uint8_t) ((l & 0xF) << 4);
                }
                b->scales[s % 4 + 8] |= (uint8_t) ((l >> 4) << (2 * (s / 4)));
            }
        });
}

static void repack_q2_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q2_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](uint8_t * tile, const block_q2_K * b, int row, int kt_local) {
            uint8_t * lo_pl   = tile;
            uint8_t * sc_pl   = tile + 256;
            ggml_half * dd_pl = (ggml_half *) (tile + 320);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, kt_local * 32 + lk) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = b->scales[kt_local * 2 + sub];
            }
            if (row / 8 == kt_local % 4) {
                dd_pl[row % 8] = kt_local < 4 ? b->d : (ggml_half) (b->dmin ^ 0x8000);
            }
        });
}

static void repack_tiled_q2_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q2_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](block_q2_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   sc_pl = tile + 256;
                const ggml_half * dd_pl = (const ggml_half *) (tile + 320);

                for (int lk = 0; lk < 32; lk++) {
                    const int e   = kt_local * 32 + lk;
                    const int g   = lk >> 2;
                    const int pos = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                    b->qs[(e / 128) * 32 + e % 32] |= (uint8_t) (lo << (2 * ((e % 128) / 32)));
                }

                for (int sub = 0; sub < 2; sub++) {
                    b->scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
                if (row / 8 == kt_local % 4) {
                    if (kt_local < 4) {
                        b->d = dd_pl[row % 8];
                    } else {
                        b->dmin = (ggml_half) (dd_pl[row % 8] ^ 0x8000);
                    }
                }
            }
        });
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void pack_k4_scales_mins(uint8_t * scales, ggml_half * d, ggml_half * dmin,
                                       const float * sub_scales, const float * sub_mins) {
    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < 8; j++) {
        if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
        if (sub_mins[j]   > max_min)   max_min   = sub_mins[j];
    }

    float inv_scale = 0.0f;
    if (max_scale > 0.0f) {
        *d = GGML_FP32_TO_FP16(max_scale / 63.0f);
        const float d_actual = GGML_FP16_TO_FP32(*d);
        inv_scale = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
    } else {
        *d = GGML_FP32_TO_FP16(0.0f);
    }

    float inv_min = 0.0f;
    if (max_min > 0.0f) {
        *dmin = GGML_FP32_TO_FP16(max_min / 63.0f);
        const float dmin_actual = GGML_FP16_TO_FP32(*dmin);
        inv_min = (dmin_actual > 0.0f) ? (1.0f / dmin_actual) : 0.0f;
    } else {
        *dmin = GGML_FP32_TO_FP16(0.0f);
    }

    for (int j = 0; j < 8; j++) {
        uint8_t ls = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_scale * sub_scales[j]));
        uint8_t lm = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_min * sub_mins[j]));
        if (j < 4) {
            scales[j]     = ls;
            scales[j + 4] = lm;
        } else {
            scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales[j - 4] |= ((ls >> 4) << 6);
            scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
}

static inline void repack_k4_wb_row(const uint8_t * qs_sub, uint8_t * tile_dst, int row, bool high) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    repack_neon_k4_wb_row(qs_sub, tile_dst, row, high);
#else
    const int shift = high ? 4 : 0;
    for (int p = 0; p < 4; ++p) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t lo = (qs_sub[p * 8 + j]     >> shift) & 0x0F;
            const uint8_t hi = (qs_sub[p * 8 + 4 + j] >> shift) & 0x0F;
            tile_dst[p * 128 + row * 4 + j] = (uint8_t) ((hi << 4) | lo);
        }
    }
#endif
}

static inline void unpack_k4_wb_row(uint8_t * qs_sub, const uint8_t * tile_src, int row, bool high) {
    const int shift = high ? 4 : 0;
    for (int p = 0; p < 4; ++p) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t val = tile_src[p * 128 + row * 4 + j];
            qs_sub[p * 8 + j]     |= (uint8_t) ((val & 0x0F) << shift);
            qs_sub[p * 8 + 4 + j] |= (uint8_t) ((val >> 4)   << shift);
        }
    }
}

static void repack_q4_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q4_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [](uint8_t * tile_dst, const block_q4_K * b, int row, int kt_local) {
            const float d    = GGML_FP16_TO_FP32(b->d);
            const float dmin = GGML_FP16_TO_FP32(b->dmin);

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_dst, row, (kt_local & 1) != 0);

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q4_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q4_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [](block_q4_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                unpack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_src, row, (kt_local & 1) != 0);

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static void repack_q5_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q5_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [](uint8_t * tile_dst, const block_q5_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            const float dmin  = GGML_FP16_TO_FP32(b->dmin);
            uint8_t * plane   = tile_dst + 640;

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_dst, row, (kt_local & 1) != 0);

            const uint8_t hbit = (uint8_t) (1 << kt_local);
#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q5_k_qh(b->qh, hbit, plane, row);
#else
            for (int j = 0; j < 4; ++j) {
                uint8_t v = 0;
                for (int g = 0; g < 8; ++g) {
                    if (b->qh[4 * g + j] & hbit) {
                        v |= (uint8_t) (1u << g);
                    }
                }
                plane[row * 4 + j] = v;
            }
#endif

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q5_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q5_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [](block_q5_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const uint8_t *   plane     = tile_src + 640;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                unpack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_src, row, (kt_local & 1) != 0);

                const uint8_t hbit = (uint8_t) (1 << kt_local);
                for (int j = 0; j < 4; ++j) {
                    const uint8_t v = plane[row * 4 + j];
                    for (int g = 0; g < 8; ++g) {
                        if (v & (1u << g)) {
                            b->qh[4 * g + j] |= hbit;
                        }
                    }
                }

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static inline void q1_0_tiled_bit_location(int k, int row, int & byte_offset, int & bit) {
    const int quarter = k / 32;
    const int kq      = k % 32;

    byte_offset = quarter * 128 + 4 * row + (kq % 4);
    bit         = kq / 4;
}

static void repack_q1_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q1_0 * src_matrix = (const block_q1_0 *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles = ne0 / QK1_0;
    const size_t tile_size = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    const int64_t end_slice = (std::min)((int64_t) ((offset + size + slice_size - 1) / slice_size), ne2 * ne3);

    GGML_ASSERT(ne0 % QK1_0 == 0);

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q1_0 * src_slice = src_matrix + (slice_idx - start_slice) * ne1 * n_k_tiles;
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                    memset(tile_dst, 0, tile_size);

                    for (int row = 0; row < 32; row++) {
                        const int64_t r = ct * 32 + row;
                        if (r >= ne1) {
                            continue;
                        }

                        const block_q1_0 & block = src_slice[r * n_k_tiles + kt];
                        scale_dst[row] = block.d;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        repack_neon_q1_0_block(block.qs, tile_dst, row);
#else
                        for (int k = 0; k < QK1_0; k++) {
                            int byte_offset;
                            int bit;
                            q1_0_tiled_bit_location(k, row, byte_offset, bit);
                            if (block.qs[k / 8] & (1u << (k % 8))) {
                                tile_dst[byte_offset] |= (uint8_t) (1u << bit);
                            }
                        }
#endif
                    }
                }
            }
        });
    }
}

static void repack_tiled_q1_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    block_q1_0 * dst_matrix = (block_q1_0 *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles = ne0 / QK1_0;
    const size_t tile_size = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size = ne1 * row_size_bytes;
    const int64_t start_slice = offset / slice_size;
    const int64_t end_slice = (std::min)((int64_t) ((offset + size + slice_size - 1) / slice_size), ne2 * ne3);

    GGML_ASSERT(ne0 % QK1_0 == 0);

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const int64_t start_row = (cur_start_byte - (size_t) slice_idx * slice_size) / row_size_bytes;
        const int64_t end_row = (std::min)((int64_t) ((cur_end_byte - (size_t) slice_idx * slice_size + row_size_bytes - 1) / row_size_bytes), ne1);
        block_q1_0 * dst_slice = dst_matrix + (cur_start_byte - offset) / sizeof(block_q1_0);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_row / 32; ct < (end_row + 31) / 32; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    if (r < start_row || r >= end_row) {
                        continue;
                    }

                    block_q1_0 & block = dst_slice[(r - start_row) * n_k_tiles + kt];
                    memset(block.qs, 0, sizeof(block.qs));
                    block.d = scale_src[row];
                    for (int k = 0; k < QK1_0; k++) {
                        int byte_offset;
                        int bit;
                        q1_0_tiled_bit_location(k, row, byte_offset, bit);
                        if (tile_src[byte_offset] & (1u << bit)) {
                            block.qs[k / 8] |= (uint8_t) (1u << (k % 8));
                        }
                    }
                }
            }
        }
    }
}

// --- IQ4_XS (IQ4_NL tile: the same 4-bit indices, the per-row FP16 scale is d * (ls - 32) of the 32-element group) ---

#define IQ4_XS_QS_PER_KT 16
#define IQ4_XS_SCALE_OFF 512

static inline int iq4_xs_get_scale(const block_iq4_xs * b, int ib) {
    return (((b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((b->scales_h >> (2 * ib)) & 3) << 4)) - 32;
}

static void repack_iq4_xs_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq4_xs>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ4_NL,
        [](uint8_t * tile, const block_iq4_xs * b, int row, int kt_local) {
            ggml_half * scale_dst = (ggml_half *) (tile + IQ4_XS_SCALE_OFF);
            repack_4bit_wb_row(b->qs + kt_local * IQ4_XS_QS_PER_KT, tile, row);
            scale_dst[row] = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(b->d) * (float) iq4_xs_get_scale(b, kt_local));
        });
}

static void repack_tiled_iq4_xs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq4_xs>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ4_NL,
        [](block_iq4_xs * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[QK_K / 32];
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint8_t *   tile      = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile + IQ4_XS_SCALE_OFF);
                unpack_4bit_wb_row(b->qs + kt_local * IQ4_XS_QS_PER_KT, tile, row);
                sub_scales[kt_local] = scale_src[row];
            }

            int ls[QK_K / 32];
            if (!hexagon_recover_k_scales(sub_scales, QK_K / 32, -32, 31, &b->d, ls)) {
                float max_scale = 0.0f;
                for (int s = 0; s < QK_K / 32; s++) {
                    if (fabsf(GGML_FP16_TO_FP32(sub_scales[s])) > fabsf(max_scale)) {
                        max_scale = GGML_FP16_TO_FP32(sub_scales[s]);
                    }
                }
                b->d = GGML_FP32_TO_FP16(-max_scale / 32.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < QK_K / 32; s++) {
                    ls[s] = (std::max)(-32, (std::min)(31, (int) roundf(GGML_FP16_TO_FP32(sub_scales[s]) * inv_d)));
                }
            }

            for (int s = 0; s < QK_K / 32; s++) {
                const int l = ls[s] + 32;
                b->scales_l[s / 2] |= (uint8_t) ((l & 0xF) << (4 * (s % 2)));
                b->scales_h        |= (uint16_t) ((l >> 4) << (2 * s));
            }
        });
}

// --- IQ3_S (576 B 4-bit LUT tile: nibbles q = (w + 15) >> 1 for odd w in [-15, 15], per-row FP16 scale d * (1 + 2 * ls)) ---

#define IQ3_S_SCALE_OFF 512

static inline int iq3_s_get_scale(const block_iq3_s * b, int ib) {
    return 1 + 2 * ((b->scales[ib / 2] >> (4 * (ib % 2))) & 0xF);
}

static inline uint16_t iq3_s_grid_key(const uint8_t m[4]) {
    const uint32_t c0 = ((uint32_t) m[0] - 1u) >> 1;
    const uint32_t c1 = ((uint32_t) m[1] - 1u) >> 1;
    const uint32_t c2 = ((uint32_t) m[2] - 1u) >> 1;
    const uint32_t c3 = ((uint32_t) m[3] - 1u) >> 1;
    return (uint16_t) ((c0 & 7u) | ((c1 & 7u) << 3) | ((c2 & 7u) << 6) | ((c3 & 7u) << 9));
}

static inline uint16_t iq3_s_find_grid_idx(const uint8_t m[4]) {
    static const std::array<uint16_t, 4096> lut = []() {
        std::array<uint16_t, 4096> t{};
        for (uint16_t idx = 0; idx < 512; ++idx) {
            t[iq3_s_grid_key((const uint8_t *) (iq3s_grid + idx))] = idx;
        }
        return t;
    }();
    return lut[iq3_s_grid_key(m)];
}

static void iq3_recover_odd_scales(const ggml_half * prod, float mult, ggml_half * d_out, int * q_out) {
    int jmax = 0;
    for (int j = 1; j < QK_K / 32; j++) {
        if (fabsf(GGML_FP16_TO_FP32(prod[j])) > fabsf(GGML_FP16_TO_FP32(prod[jmax]))) {
            jmax = j;
        }
    }
    const float pmax = GGML_FP16_TO_FP32(prod[jmax]);
    if (!std::isfinite(pmax) || pmax == 0.0f) {
        *d_out = GGML_FP32_TO_FP16(pmax == 0.0f ? 0.0f : pmax);
        for (int j = 0; j < QK_K / 32; j++) {
            q_out[j] = 0;
        }
        return;
    }

    for (int qmax = 15; qmax >= 0; qmax--) {
        const ggml_half d0 = GGML_FP32_TO_FP16(pmax / (mult * (float) (1 + 2 * qmax)));
        for (int ulp : { 0, -1, 1 }) {
            ggml_half d = d0;
            uint16_t bits;
            memcpy(&bits, &d, sizeof(bits));
            bits = (uint16_t) (bits + ulp);
            memcpy(&d, &bits, sizeof(bits));

            const float df = GGML_FP16_TO_FP32(d);
            const float dm = df * mult;
            if (!std::isfinite(dm) || dm == 0.0f) {
                continue;
            }
            bool ok = true;
            for (int j = 0; j < QK_K / 32 && ok; j++) {
                const float qf = roundf((GGML_FP16_TO_FP32(prod[j]) / dm - 1.0f) * 0.5f);
                if (!std::isfinite(qf) || qf < 0.0f || qf > 15.0f) {
                    ok = false;
                    break;
                }
                const int       q = (int) qf;
                const ggml_half p = GGML_FP32_TO_FP16(dm * (float) (1 + 2 * q));
                ok = memcmp(&p, &prod[j], sizeof(p)) == 0;
                q_out[j] = q;
            }
            if (ok) {
                *d_out = d;
                return;
            }
        }
    }

    *d_out = GGML_FP32_TO_FP16(pmax / (mult * 31.0f));
    const float dm    = GGML_FP16_TO_FP32(*d_out) * mult;
    const float inv_d = (std::isfinite(dm) && dm != 0.0f) ? (1.0f / dm) : 0.0f;
    for (int j = 0; j < QK_K / 32; j++) {
        const float qf = roundf((GGML_FP16_TO_FP32(prod[j]) * inv_d - 1.0f) * 0.5f);
        q_out[j] = std::isfinite(qf) ? (int) (std::max)(0.0f, (std::min)(15.0f, qf)) : 0;
    }
}

static void repack_iq3_s_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq3_s>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_S,
        [](uint8_t * tile, const block_iq3_s * b, int row, int kt_local) {
            const uint8_t * qs    = b->qs + kt_local * 8;
            const uint8_t   qh    = b->qh[kt_local];
            const uint8_t * signs = b->signs + kt_local * 4;
            for (int p = 0; p < 4; ++p) {
                const uint8_t * g0 = (const uint8_t *) (iq3s_grid + (qs[2 * p + 0] | (((qh >> (2 * p + 0)) & 1u) << 8)));
                const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * p + 1] | (((qh >> (2 * p + 1)) & 1u) << 8)));
                const uint8_t   s  = signs[p];
                for (int j = 0; j < 4; ++j) {
                    const int     w0 = (s & (1u << j))       ? -(int) g0[j] : (int) g0[j];
                    const int     w1 = (s & (1u << (j + 4))) ? -(int) g1[j] : (int) g1[j];
                    const uint8_t q0 = (uint8_t) ((w0 + 15) >> 1);
                    const uint8_t q1 = (uint8_t) ((w1 + 15) >> 1);
                    tile[p * 128 + row * 4 + j] = (uint8_t) (q0 | (q1 << 4));
                }
            }
            ggml_half * scale_dst = (ggml_half *) (tile + IQ3_S_SCALE_OFF);
            scale_dst[row] = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(b->d) * (float) iq3_s_get_scale(b, kt_local));
        });
}

static void repack_tiled_iq3_s(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq3_s>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_S,
        [](block_iq3_s * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[QK_K / 32];
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint8_t *   tile      = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile + IQ3_S_SCALE_OFF);
                sub_scales[kt_local]        = scale_src[row];
                uint8_t qh_byte = 0;
                for (int p = 0; p < 4; ++p) {
                    uint8_t m0[4], m1[4];
                    uint8_t s = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t byte = tile[p * 128 + row * 4 + j];
                        const int     w0   = 2 * (int) (byte & 0x0F) - 15;
                        const int     w1   = 2 * (int) (byte >> 4)   - 15;
                        if (w0 < 0) {
                            s |= (uint8_t) (1u << j);
                            m0[j] = (uint8_t) (-w0);
                        } else {
                            m0[j] = (uint8_t) w0;
                        }
                        if (w1 < 0) {
                            s |= (uint8_t) (1u << (j + 4));
                            m1[j] = (uint8_t) (-w1);
                        } else {
                            m1[j] = (uint8_t) w1;
                        }
                    }
                    const uint16_t idx0 = iq3_s_find_grid_idx(m0);
                    const uint16_t idx1 = iq3_s_find_grid_idx(m1);
                    b->qs[kt_local * 8 + 2 * p + 0] = (uint8_t) (idx0 & 0xFFu);
                    b->qs[kt_local * 8 + 2 * p + 1] = (uint8_t) (idx1 & 0xFFu);
                    qh_byte |= (uint8_t) (((idx0 >> 8) & 1u) << (2 * p + 0));
                    qh_byte |= (uint8_t) (((idx1 >> 8) & 1u) << (2 * p + 1));
                    b->signs[kt_local * 4 + p] = s;
                }
                b->qh[kt_local] = qh_byte;
            }

            int qs_idx[QK_K / 32];
            iq3_recover_odd_scales(sub_scales, 1.0f, &b->d, qs_idx);
            for (int s = 0; s < QK_K / 32; s++) {
                b->scales[s / 2] |= (uint8_t) ((qs_idx[s] & 0xF) << (4 * (s % 2)));
            }
        });
}

// --- IQ3_XXS (576 B 4-bit LUT tile: nibbles for signed magnitudes in {4,12,20,28,36,44,52,62}, per-row FP16 scale d * (0.5 + ls) * 0.5) ---

#define IQ3_XXS_SCALE_OFF 512

static inline uint16_t iq3_xxs_grid_key_codes(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
    return (uint16_t) ((c0 & 7u) | ((c1 & 7u) << 3) | ((c2 & 7u) << 6) | ((c3 & 7u) << 9));
}

static inline uint8_t iq3_xxs_find_grid_idx(const uint8_t c[4]) {
    static const std::array<uint8_t, 4096> lut = []() {
        std::array<uint8_t, 4096> t{};
        for (uint16_t idx = 0; idx < 256; ++idx) {
            const uint8_t * g = (const uint8_t *) (iq3xxs_grid + idx);
            const uint16_t  k = iq3_xxs_grid_key_codes(
                ((uint32_t) g[0] - 4u) >> 3, ((uint32_t) g[1] - 4u) >> 3,
                ((uint32_t) g[2] - 4u) >> 3, ((uint32_t) g[3] - 4u) >> 3);
            t[k] = (uint8_t) idx;
        }
        return t;
    }();
    return lut[iq3_xxs_grid_key_codes(c[0], c[1], c[2], c[3])];
}

static void repack_iq3_xxs_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq3_xxs>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_XXS,
        [](uint8_t * tile, const block_iq3_xxs * b, int row, int kt_local) {
            const uint8_t * qs = b->qs + kt_local * 8;
            uint32_t aux32;
            memcpy(&aux32, b->qs + QK_K / 4 + kt_local * 4, sizeof(aux32));
            for (int p = 0; p < 4; ++p) {
                const uint8_t * g0 = (const uint8_t *) (iq3xxs_grid + qs[2 * p + 0]);
                const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * p + 1]);
                const uint8_t   s  = ksigns_iq2xs[(aux32 >> (7 * p)) & 127u];
                for (int j = 0; j < 4; ++j) {
                    const uint8_t k0 = (uint8_t) (((uint32_t) g0[j] - 4u) >> 3);
                    const uint8_t k1 = (uint8_t) (((uint32_t) g1[j] - 4u) >> 3);
                    const uint8_t q0 = (s & (1u << j))       ? (uint8_t) (7u - k0) : (uint8_t) (8u + k0);
                    const uint8_t q1 = (s & (1u << (j + 4))) ? (uint8_t) (7u - k1) : (uint8_t) (8u + k1);
                    tile[p * 128 + row * 4 + j] = (uint8_t) (q0 | (q1 << 4));
                }
            }
            ggml_half * scale_dst = (ggml_half *) (tile + IQ3_XXS_SCALE_OFF);
            scale_dst[row] = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(b->d) * (0.5f + (float) (aux32 >> 28)) * 0.5f);
        });
}

static void repack_tiled_iq3_xxs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq3_xxs>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ3_XXS,
        [](block_iq3_xxs * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[QK_K / 32];
            uint32_t  aux_signs[QK_K / 32];
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint8_t *   tile      = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile + IQ3_XXS_SCALE_OFF);
                sub_scales[kt_local]        = scale_src[row];
                uint32_t aux32 = 0;
                for (int p = 0; p < 4; ++p) {
                    uint8_t c0[4], c1[4];
                    uint8_t s = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t byte = tile[p * 128 + row * 4 + j];
                        const uint8_t q0   = byte & 0x0Fu;
                        const uint8_t q1   = byte >> 4;
                        if (q0 < 8u) {
                            s |= (uint8_t) (1u << j);
                            c0[j] = (uint8_t) (7u - q0);
                        } else {
                            c0[j] = (uint8_t) (q0 - 8u);
                        }
                        if (q1 < 8u) {
                            s |= (uint8_t) (1u << (j + 4));
                            c1[j] = (uint8_t) (7u - q1);
                        } else {
                            c1[j] = (uint8_t) (q1 - 8u);
                        }
                    }
                    b->qs[kt_local * 8 + 2 * p + 0] = iq3_xxs_find_grid_idx(c0);
                    b->qs[kt_local * 8 + 2 * p + 1] = iq3_xxs_find_grid_idx(c1);
                    aux32 |= ((uint32_t) (s & 127u)) << (7 * p);
                }
                aux_signs[kt_local] = aux32;
            }

            int qs_idx[QK_K / 32];
            iq3_recover_odd_scales(sub_scales, 0.25f, &b->d, qs_idx);
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint32_t aux32 = aux_signs[kt_local] | (((uint32_t) (qs_idx[kt_local] & 0xFu)) << 28);
                memcpy(b->qs + QK_K / 4 + kt_local * 4, &aux32, sizeof(aux32));
            }
        });
}

// --- IQ2_XXS (lossless 264 B tile: 32 rows x 8 B of qs + 4 FP16 d for rows 4*kt_local..4*kt_local+3) ---

#define IQ2_XXS_QS_PER_KT   4
#define IQ2_XXS_QS_PL_BYTES 256
#define IQ2_XXS_D_PER_KT    4

static void repack_iq2_xxs_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq2_xxs>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ2_XXS,
        [](uint8_t * tile, const block_iq2_xxs * b, int row, int kt_local) {
            ggml_half * dd_pl = (ggml_half *) (tile + IQ2_XXS_QS_PL_BYTES);
            memcpy(tile + row * sizeof(uint16_t) * IQ2_XXS_QS_PER_KT, &b->qs[kt_local * IQ2_XXS_QS_PER_KT],
                   sizeof(uint16_t) * IQ2_XXS_QS_PER_KT);
            if (row / IQ2_XXS_D_PER_KT == kt_local) {
                dd_pl[row % IQ2_XXS_D_PER_KT] = b->d;
            }
        });
}

static void repack_tiled_iq2_xxs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq2_xxs>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ2_XXS,
        [](block_iq2_xxs * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const ggml_half * dd_pl = (const ggml_half *) (tile + IQ2_XXS_QS_PL_BYTES);
                memcpy(&b->qs[kt_local * IQ2_XXS_QS_PER_KT], tile + row * sizeof(uint16_t) * IQ2_XXS_QS_PER_KT,
                       sizeof(uint16_t) * IQ2_XXS_QS_PER_KT);
                if (row / IQ2_XXS_D_PER_KT == kt_local) {
                    b->d = dd_pl[row % IQ2_XXS_D_PER_KT];
                }
            }
        });
}

// --- NVFP4 (576 B tile: 4-K-grouped wb nibbles + 2 UE4M3 scales per row, one block-64 = 2 k-tiles) ---

#define NVFP4_TILE_NIBBLE_BYTES 512
#define NVFP4_KT_PER_BLOCK      (QK_NVFP4 / 32)
#define NVFP4_SUB_PER_KT        (32 / QK_NVFP4_SUB)

static inline void repack_nvfp4_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
    for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
        const uint8_t * qs_sub = qs + u * (QK_NVFP4_SUB / 2);
        for (int j = 0; j < 4; ++j) {
            tile_dst[(2 * u + 0) * 128 + row * 4 + j] = (uint8_t) (((qs_sub[4 + j] & 0x0F) << 4) | (qs_sub[j] & 0x0F));
            tile_dst[(2 * u + 1) * 128 + row * 4 + j] = (uint8_t) ((qs_sub[4 + j] & 0xF0) | (qs_sub[j] >> 4));
        }
    }
}

static inline void unpack_nvfp4_wb_row(uint8_t * qs, const uint8_t * tile_src, int row) {
    for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
        uint8_t * qs_sub = qs + u * (QK_NVFP4_SUB / 2);
        for (int j = 0; j < 4; ++j) {
            const uint8_t p0 = tile_src[(2 * u + 0) * 128 + row * 4 + j];
            const uint8_t p1 = tile_src[(2 * u + 1) * 128 + row * 4 + j];
            qs_sub[j]     = (uint8_t) ((p0 & 0x0F) | ((p1 & 0x0F) << 4));
            qs_sub[4 + j] = (uint8_t) ((p0 >> 4)   | (p1 & 0xF0));
        }
    }
}

static void repack_nvfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % QK_NVFP4 == 0);
    GGML_UNUSED(size);

    const block_nvfp4 * src = (const block_nvfp4 *) data;
    const int64_t blocks_per_row = t->ne[0] / QK_NVFP4;
    const int64_t n_k_tiles      = blocks_per_row * NVFP4_KT_PER_BLOCK;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;
    const size_t  ct_bytes       = (size_t) n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_nvfp4 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            // Padding rows require zeroed tiles
            memset(dst_slice + (size_t) ct0 * ct_bytes, 0, (size_t) (ct1 - ct0) * ct_bytes);

            const int64_t r0 = (int64_t) ct0 * 32;
            const int64_t r1 = (std::min)((int64_t) ct1 * 32, t->ne[1]);
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t ct  = r / 32;
                const int     row = (int) (r % 32);
                for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
                    const block_nvfp4 & b = src_slice[r * blocks_per_row + blk];
                    for (int h = 0; h < NVFP4_KT_PER_BLOCK; ++h) {
                        uint8_t * tile = dst_slice + (ct * n_k_tiles + blk * NVFP4_KT_PER_BLOCK + h) * HTP_TENSOR_TILE_SIZE_NVFP4;
                        repack_nvfp4_wb_row(b.qs + h * 16, tile, row);
                        for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
                            tile[NVFP4_TILE_NIBBLE_BYTES + u * 32 + row] = b.d[h * NVFP4_SUB_PER_KT + u];
                        }
                    }
                }
            }
        });
    }
}

static void repack_tiled_nvfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QK_NVFP4 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));

    const size_t blocks_per_row   = t->ne[0] / QK_NVFP4;
    const size_t blocks_per_slice = t->ne[1] * blocks_per_row;
    const size_t n_k_tiles        = blocks_per_row * NVFP4_KT_PER_BLOCK;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;

    const size_t first_block = offset / sizeof(block_nvfp4);
    const size_t end_block   = (offset + size + sizeof(block_nvfp4) - 1) / sizeof(block_nvfp4);

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice    = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t r        = in_slice / blocks_per_row;
        const size_t blk      = in_slice % blocks_per_row;
        const size_t ct       = r / 32;
        const int    row      = (int) (r % 32);

        block_nvfp4 b = {};
        for (int h = 0; h < NVFP4_KT_PER_BLOCK; ++h) {
            const uint8_t * tile = (const uint8_t *) t->data + slice * matrix_size +
                (ct * n_k_tiles + blk * NVFP4_KT_PER_BLOCK + h) * HTP_TENSOR_TILE_SIZE_NVFP4;
            unpack_nvfp4_wb_row(b.qs + h * 16, tile, row);
            for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
                b.d[h * NVFP4_SUB_PER_KT + u] = tile[NVFP4_TILE_NIBBLE_BYTES + u * 32 + row];
            }
        }

        const size_t block_begin = block_index * sizeof(block_nvfp4);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_nvfp4), offset + size);
        memcpy((uint8_t *) data + copy_begin - offset, (const uint8_t *) &b + copy_begin - block_begin, copy_end - copy_begin);
    }
}

// --- F8_E4M3 (1024 B tile: 32x32 in 4-K-grouped vrmpy byte order, lossless) ---

static void repack_f8_e4m3_to_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<uint8_t, 32>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_F8_E4M3,
        [](uint8_t * tile_dst, const uint8_t * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            for (int p = 0; p < 8; p++) {
                const int64_t c_base = (int64_t) kt * 32 + p * 4;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    const uint8_t * r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    uint8_t * dst = tile_dst + p * 128 + row * 4;
                    if (r_ptr && c_base + 4 <= ne0) {
                        memcpy(dst, r_ptr + c_base, 4);
                    } else {
                        for (int j = 0; j < 4; j++) {
                            dst[j] = (r_ptr && c_base + j < ne0) ? r_ptr[c_base + j] : 0;
                        }
                    }
                }
            }
        });
}

static void unpack_f8_e4m3_from_tiled(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<uint8_t, 32>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_F8_E4M3,
        [](uint8_t * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            for (int p = 0; p < 8; p++) {
                const int64_t c_base = (int64_t) kt * 32 + p * 4;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    if (r >= start_row && r < end_row) {
                        uint8_t * r_ptr = dst_slice + (r - start_row) * row_stride;
                        const uint8_t * src = tile_src + p * 128 + row * 4;
                        if (c_base + 4 <= ne0) {
                            memcpy(r_ptr + c_base, src, 4);
                        } else {
                            for (int j = 0; j < 4; j++) {
                                if (c_base + j < ne0) {
                                    r_ptr[c_base + j] = src[j];
                                }
                            }
                        }
                    }
                }
            }
        });
}

// --- Top-level Repack / Unpack Dispatchers ---

void htp_repack_tensor_tiled(ggml_tensor * tensor, const void * data, size_t size) {
    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_q1_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_q4_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_q4_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_q5_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_q5_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_q8_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_mxfp4_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_NVFP4:
            repack_nvfp4_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_F8_E4M3:
            repack_f8_e4m3_to_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ2_XXS:
            repack_iq2_xxs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ4_XS:
            repack_iq4_xs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_S:
            repack_iq3_s_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            repack_iq3_xxs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_q2_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_q2_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_q3_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_q4_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_q5_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_q6_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_F16:
            repack_float_to_f16_tiled<uint16_t>(tensor, data, 0, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            repack_float_to_f16_tiled<float>(tensor, data, 0, size,
                [](float v) { return (uint16_t) GGML_FP32_TO_FP16(v); });
            break;
        case GGML_TYPE_BF16:
            repack_float_to_f16_tiled<ggml_bf16_t>(tensor, data, 0, size,
                [](ggml_bf16_t v) { return (uint16_t) GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(v)); });
            break;
        default:
            break;
    }
}

void htp_unpack_tensor_tiled(void * data, const ggml_tensor * tensor, size_t offset, size_t size) {
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));

    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_tiled_q1_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_tiled_q4_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_tiled_q4_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_tiled_q5_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_tiled_q5_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_tiled_q8_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_tiled_mxfp4(data, tensor, offset, size);
            break;
        case GGML_TYPE_NVFP4:
            repack_tiled_nvfp4(data, tensor, offset, size);
            break;
        case GGML_TYPE_F8_E4M3:
            unpack_f8_e4m3_from_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_XXS:
            repack_tiled_iq2_xxs(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ4_XS:
            repack_tiled_iq4_xs(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_S:
            repack_tiled_iq3_s(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ3_XXS:
            repack_tiled_iq3_xxs(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_tiled_q2_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_tiled_q2_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_tiled_q3_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_tiled_q4_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_tiled_q5_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_tiled_q6_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_F16:
            unpack_f16_tiled_to_float<uint16_t>(data, tensor, offset, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            unpack_f16_tiled_to_float<float>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp16_to_fp32((ggml_fp16_t) v); });
            break;
        case GGML_TYPE_BF16:
            unpack_f16_tiled_to_float<ggml_bf16_t>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp32_to_bf16(ggml_fp16_to_fp32((ggml_fp16_t) v)); });
            break;
        default:
            memcpy(data, (const char *) tensor->data + offset, size);
            break;
    }
}

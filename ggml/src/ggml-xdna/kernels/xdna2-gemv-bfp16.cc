// AIE2P small-batch GEMV kernel (1..8 rows, 32-bit float sums, in-core bfp16/Q4_K/Q5_K/Q6_K weight decoding).
// Vector loads on AIE2P silently align down to 32-byte boundaries, so all pieces and sub-fields are 32-byte aligned.
// Block-stream mac_8x8_8x8T scheme follows mlir-aie aie_kernels/linalg/mm_bfp.cc (Copyright (C) 2025 Advanced Micro Devices, Inc., Apache-2.0 WITH LLVM-exception).

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {

constexpr unsigned XDNA_BLOCK       = 8;                              // values of a block, and blocks of a group
constexpr unsigned XDNA_BLOCK_BYTES = 9;                              // bytes of a block
constexpr unsigned XDNA_LANES       = XDNA_BLOCK * XDNA_BLOCK;        // values of a group, and sums of a group of Y
constexpr unsigned XDNA_GROUP_BYTES = XDNA_BLOCK * XDNA_BLOCK_BYTES;  // 72
#ifndef XDNA2_GEMV_GROUPS_OUT
#    define XDNA2_GEMV_GROUPS_OUT 2
#endif
constexpr unsigned XDNA_GROUPS_OUT     = XDNA2_GEMV_GROUPS_OUT;  // groups of 8 outputs of a block: pieces of a tile
constexpr unsigned XDNA_OBJECT_BYTES   = XDNA_GROUPS_OUT * 2304;
constexpr unsigned XDNA_TILE_GROUPS    = 32;                     // groups of 8 values of K of a tile
constexpr unsigned XDNA_STAGE_BYTES    = XDNA_TILE_GROUPS * XDNA_GROUP_BYTES;  // 2304
constexpr unsigned XDNA_PIECE_COUNTER  = XDNA_STAGE_BYTES;                     // offsets of the counters in stage
constexpr unsigned XDNA_CARRY_COUNTER  = XDNA_STAGE_BYTES + 4;
constexpr unsigned XDNA_OBJECT_COUNTER = XDNA_STAGE_BYTES + 8;
constexpr unsigned XDNA_FACTORS = XDNA_STAGE_BYTES + 64;  // the factors of the sub-blocks of a piece (aligned to 64)
constexpr unsigned XDNA_BASES   = XDNA_FACTORS + 16 * XDNA_LANES * 2;  // and the bases of those of Q4_K and Q5_K
constexpr unsigned XDNA_CARRY   = XDNA_BASES + 8 * XDNA_LANES * 4;     // a piece that goes on into the next object
constexpr unsigned XDNA_CARRY_BYTES = 1792;

// the formats, and the bytes of a piece of each
constexpr int32_t  XDNA_FORMAT_BFP16 = 0;
constexpr int32_t  XDNA_FORMAT_Q4_K  = 1;
constexpr int32_t  XDNA_FORMAT_Q5_K  = 2;
constexpr int32_t  XDNA_FORMAT_Q6_K  = 3;
constexpr unsigned XDNA_PIECE_BFP16  = 2304;
constexpr unsigned XDNA_PIECE_Q4_K   = 1152;
constexpr unsigned XDNA_PIECE_Q5_K   = 1408;
constexpr unsigned XDNA_PIECE_Q6_K   = 1696;

// where the parts of a piece start
constexpr unsigned XDNA_SCALES_K    = 32;    // Q4_K, Q5_K: the 12 bytes of scales and minimums
constexpr unsigned XDNA_VALUES_K    = 128;   // Q4_K, Q5_K: the 4-bit values
constexpr unsigned XDNA_FIFTH_Q5_K  = 1152;  // Q5_K: the fifth bits
constexpr unsigned XDNA_SCALES_Q6_K = 32;    // Q6_K: the 8-bit scales
constexpr unsigned XDNA_VALUES_Q6_K = 160;   // Q6_K: the low 4 bits
constexpr unsigned XDNA_TOP_Q6_K    = 1184;  // Q6_K: the top 2 bits

static_assert(XDNA_OBJECT_BYTES % 32 == 0 && XDNA_PIECE_Q5_K % 32 == 0 && XDNA_PIECE_Q6_K % 32 == 0,
              "pieces aligned to 32 bytes");
static_assert(XDNA_CARRY_BYTES >= XDNA_PIECE_Q6_K, "the carry holds a piece");

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_groups = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;

inline int32_t & xdna2_gemv_bfp16_counter(uint8_t * stage, unsigned offset) {
    return *reinterpret_cast<int32_t *>(stage + offset);
}

// bytes of a group of X: its rows, padded to a multiple of 4
inline unsigned xdna2_gemv_bfp16_group_bytes_x(unsigned rows) {
    return (rows * XDNA_BLOCK_BYTES + 3) & ~3u;
}

inline unsigned xdna2_gemv_bfp16_piece_bytes(int32_t format) {
    return format == XDNA_FORMAT_Q4_K ? XDNA_PIECE_Q4_K :
           format == XDNA_FORMAT_Q5_K ? XDNA_PIECE_Q5_K :
           format == XDNA_FORMAT_Q6_K ? XDNA_PIECE_Q6_K :
                                        XDNA_PIECE_BFP16;
}

// The groups of a tile, words 32-bit words each, into the slots of the stage, with the copy of a group unrolled.
template <unsigned words>
inline void xdna2_gemv_bfp16_stage_words(const uint32_t * __restrict from, uint32_t * __restrict to) {
    for (unsigned slot = 0; slot < XDNA_TILE_GROUPS; ++slot) {
#pragma clang loop unroll(full)
        for (unsigned i = 0; i < words; ++i) {
            to[i] = from[i];
        }
        from += words;
        to += XDNA_GROUP_BYTES / 4;
    }
}

// Copies the groups of X of a tile into the stage, from group first of X on, in 32-bit words: a copy for every
// number of rows, since with a loop over the words of a group several rows took about twice as long as one.
inline void xdna2_gemv_bfp16_stage(const uint8_t * __restrict x,
                                   uint8_t * __restrict stage,
                                   unsigned rows,
                                   unsigned first) {
    const unsigned words             = xdna2_gemv_bfp16_group_bytes_x(rows) / 4;
    const uint32_t * __restrict from = reinterpret_cast<const uint32_t *>(x + first * words * 4);
    uint32_t * __restrict to         = reinterpret_cast<uint32_t *>(stage);
    switch (words) {
        case 3:
            xdna2_gemv_bfp16_stage_words<3>(from, to);
            break;
        case 5:
            xdna2_gemv_bfp16_stage_words<5>(from, to);
            break;
        case 7:
            xdna2_gemv_bfp16_stage_words<7>(from, to);
            break;
        case 9:
            xdna2_gemv_bfp16_stage_words<9>(from, to);
            break;
        case 12:
            xdna2_gemv_bfp16_stage_words<12>(from, to);
            break;
        case 14:
            xdna2_gemv_bfp16_stage_words<14>(from, to);
            break;
        case 16:
            xdna2_gemv_bfp16_stage_words<16>(from, to);
            break;
        default:
            xdna2_gemv_bfp16_stage_words<18>(from, to);
            break;
    }
}

// copies bytes (a multiple of 32) from from to to, both aligned to 32
inline void xdna2_gemv_bfp16_copy(const uint8_t * __restrict from, uint8_t * __restrict to, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += 32) {
        aie::store_v(to + i, aie::load_v<32>(from + i));
    }
}

inline xdna2_sums xdna2_gemv_bfp16_load_sums(const float * __restrict sums, bool first) {
    xdna2_sums sum;
    if (first) {
        sum = aie::zeros<accfloat, XDNA_LANES>();
    } else {
        sum.from_vector(aie::load_v<XDNA_LANES>(sums));
    }
    return sum;
}

void xdna2_gemv_bfp16_piece_bfp16(const uint8_t * __restrict piece,
                                  float * __restrict sums,
                                  uint8_t * __restrict stage,
                                  bool first) {
    xdna2_groups stream_w(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(piece)));
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(stage));
    xdna2_sums   sum = xdna2_gemv_bfp16_load_sums(sums, first);
#pragma clang loop unroll_count(4)
    for (unsigned group = 0; group < XDNA_TILE_GROUPS; ++group) {
        // rows of X by outputs of W, along 8 values of K
        sum = mac_8x8_8x8T(stream_x.pop(), stream_w.pop(), sum);
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

// each of the first 8 lanes 8 times: lane 8j + t gets lane j
template <typename T> inline aie::vector<T, 64> xdna2_gemv_bfp16_repeat8(const aie::vector<T, 64> & values) {
    const auto [two, two_high]     = aie::interleave_zip(values, values, 1);
    const auto [four, four_high]   = aie::interleave_zip(two, two, 2);
    const auto [eight, eight_high] = aie::interleave_zip(four, four, 4);
    (void) two_high;
    (void) four_high;
    (void) eight_high;
    return eight;
}

// 128 + q in bf16 for 64 integers q from 0 to 127, one per byte: every byte next to 0x43, the high byte of 128 in
// bf16, gives bf16 0x4300 | q
inline aie::vector<bfloat16, 64> xdna2_gemv_bfp16_plus128(const aie::vector<uint8, 64> & q) {
    const aie::vector<uint8, 64> v43 = aie::broadcast<uint8, 64>(uint8(0x43));
    const auto [low, high]           = aie::interleave_zip(q, v43, 1);
    return aie::concat(low, high).template cast_to<bfloat16>();
}

// The 8 values of 16 bits at from (bf16), each 8 times in a row: lane 8j + t gets value j.
inline aie::vector<bfloat16, 64> xdna2_gemv_bfp16_eight_times(const uint8_t * __restrict from) {
    const aie::vector<uint16, 32> pair =
        aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(from)), aie::zeros<uint16, 16>());
    const auto [v2, v2High] = aie::interleave_zip(pair, pair, 1);
    const auto [v4, v4High] = aie::interleave_zip(v2, v2, 2);
    const auto [v8, v8High] = aie::interleave_zip(v4, v4, 4);
    (void) v2High;
    (void) v4High;
    // v8: values 0 to 3, 8 times each; v8High: 4 to 7
    return aie::concat(v8, v8High).template cast_to<bfloat16>();
}

inline aie::vector<bfloat16, 64> xdna2_gemv_bfp16_repeat8_from16(const aie::vector<uint16, 32> & pair) {
    const auto [v2, v2_high] = aie::interleave_zip(pair, pair, 1);
    const auto [v4, v4_high] = aie::interleave_zip(v2, v2, 2);
    const auto [v8, v8_high] = aie::interleave_zip(v4, v4, 4);
    (void) v2_high;
    (void) v4_high;
    return aie::concat(v8, v8_high).template cast_to<bfloat16>();
}

// Compute Q4_K / Q5_K sub-block bf16 factors and midpoint-centered f32 bases from exact fp16 superblock scales.
void xdna2_gemv_bfp16_prepare_k(const uint8_t * __restrict piece, uint8_t * __restrict stage, bool fifth) {
    const aie::vector<bfloat16, 64> v128     = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> one      = aie::broadcast<bfloat16, 64>(bfloat16(1.0f));
    const aie::vector<bfloat16, 64> qmid     = aie::broadcast<bfloat16, 64>(bfloat16(fifth ? 15.5f : 7.5f));
    const aie::vector<uint8, 64>    low4     = aie::broadcast<uint8, 64>(uint8(0x0f));
    const aie::vector<uint8, 64>    low6     = aie::broadcast<uint8, 64>(uint8(0x3f));
    const aie::vector<uint8, 32>    bytes0   = aie::load_v<32>(piece + XDNA_SCALES_K);
    const aie::vector<uint8, 32>    bytes4   = aie::load_v<32>(piece + XDNA_SCALES_K + 32);
    const aie::vector<uint8, 32>    bytes8   = aie::load_v<32>(piece + XDNA_SCALES_K + 64);
    const aie::vector<uint8, 64>    low_half = aie::concat(bytes0, bytes4);
    const aie::vector<uint8, 64>    top      = aie::downshift(low_half, 6);
    const aie::vector<uint8, 64>    high_half =
        aie::concat(aie::bit_and(bytes8, low4.extract<32>(0)), aie::downshift(bytes8, 4));
    const aie::vector<uint8, 64>  six_low  = aie::bit_and(low_half, low6);
    const aie::vector<uint8, 64>  six_high = aie::bit_or(high_half, aie::upshift(top, 4));
    const aie::vector<uint8, 64>  scales   = aie::concat(six_low.extract<32>(0), six_high.extract<32>(0));
    const aie::vector<uint8, 64>  mins     = aie::concat(six_low.extract<32>(1), six_high.extract<32>(1));
    const aie::vector<uint16, 32> raw =
        aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(piece)), aie::zeros<uint16, 16>());
    const aie::vector<uint16, 32> zero = aie::zeros<uint16, 32>();
    const aie::vector<uint16, 32> sign = aie::bit_and(raw, aie::broadcast<uint16, 32>(uint16(0x8000)));
    const aie::vector<uint16, 32> exp5 =
        aie::bit_and(aie::downshift(raw, 10), aie::broadcast<uint16, 32>(uint16(0x001f)));
    const aie::mask<32>           normal = aie::ge(exp5, uint16(1));
    const aie::vector<uint16, 32> hi_all = aie::select(
        zero,
        aie::bit_or(sign, aie::add(aie::downshift(aie::bit_and(raw, aie::broadcast<uint16, 32>(uint16(0x7ff8))), 3),
                                   aie::broadcast<uint16, 32>(uint16(0x3800)))),
        normal);
    const aie::vector<uint16, 32> lb_raw =
        aie::bit_or(sign, aie::upshift(aie::add(exp5, aie::broadcast<uint16, 32>(uint16(105))), 7));
    const aie::vector<uint16, 32> lp_all = aie::select(
        zero, aie::bit_or(lb_raw, aie::upshift(aie::bit_and(raw, aie::broadcast<uint16, 32>(uint16(0x0007))), 4)),
        normal);
    const aie::vector<uint16, 32>   lb_all = aie::select(zero, lb_raw, normal);
    const aie::vector<bfloat16, 64> d_hi   = xdna2_gemv_bfp16_repeat8_from16(hi_all);
    const aie::vector<bfloat16, 64> dm_hi  = xdna2_gemv_bfp16_repeat8_from16(aie::shuffle_down(hi_all, 8));
    const aie::vector<bfloat16, 64> d_lo =
        aie::msc(aie::mul(xdna2_gemv_bfp16_repeat8_from16(lp_all), one), xdna2_gemv_bfp16_repeat8_from16(lb_all), one)
            .template to_vector<bfloat16>();
    const aie::vector<bfloat16, 64> dm_lo =
        aie::msc(aie::mul(xdna2_gemv_bfp16_repeat8_from16(aie::shuffle_down(lp_all, 8)), one),
                 xdna2_gemv_bfp16_repeat8_from16(aie::shuffle_down(lb_all, 8)), one)
            .template to_vector<bfloat16>();

    bfloat16 * __restrict factors = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    float * __restrict bases      = reinterpret_cast<float *>(stage + XDNA_BASES);
    for (unsigned sub = 0; sub < 8; ++sub) {
        const aie::vector<bfloat16, 64> scale =
            xdna2_gemv_bfp16_plus128(xdna2_gemv_bfp16_repeat8(aie::shuffle_down(scales, sub * 8)));
        const aie::vector<bfloat16, 64> minimum =
            xdna2_gemv_bfp16_plus128(xdna2_gemv_bfp16_repeat8(aie::shuffle_down(mins, sub * 8)));
        const xdna2_sums dsc = aie::msc(aie::mac(aie::msc(aie::mul(d_lo, scale), d_lo, v128), d_hi, scale), d_hi, v128);
        const aie::vector<bfloat16, 64> factor  = dsc.template to_vector<bfloat16>();
        const aie::vector<bfloat16, 64> dsc_rem = aie::msc(dsc, factor, one).template to_vector<bfloat16>();
        const xdna2_sums                neg_dmmn =
            aie::mac(aie::msc(aie::mac(aie::negmul(dm_lo, minimum), dm_lo, v128), dm_hi, minimum), dm_hi, v128);
        const xdna2_sums base = aie::msc(aie::mac(neg_dmmn, dsc_rem, qmid), factor, v128);
        aie::store_v(factors + sub * XDNA_LANES, factor);
        aie::store_v(bases + sub * XDNA_LANES, base.template to_vector<float>());
    }
}

// A piece of Q4_K (in_fifth null) or of Q5_K (in_fifth its fifth bits).
void xdna2_gemv_bfp16_piece_k(const uint8_t * __restrict piece,
                              const uint8_t * __restrict in_fifth,
                              float * __restrict sums,
                              uint8_t * __restrict stage,
                              bool first) {
    xdna2_gemv_bfp16_prepare_k(piece, stage, in_fifth != nullptr);
    const bfloat16 * __restrict factors = reinterpret_cast<const bfloat16 *>(stage + XDNA_FACTORS);
    const float * __restrict bases      = reinterpret_cast<const float *>(stage + XDNA_BASES);
    const uint8_t * __restrict values   = piece + XDNA_VALUES_K;
    const aie::vector<uint8, 64> v16    = aie::broadcast<uint8, 64>(uint8(16));
    // One set of sums: decoding a group takes longer than a product needs before the next can use its sums, and the
    // core has 5 registers for sets of 64 sums in floats
    xdna2_sums                   sum    = xdna2_gemv_bfp16_load_sums(sums, first);
    xdna2_groups                 stream_x(reinterpret_cast<bfp16ebs8 *>(stage));
    for (unsigned sub = 0; sub < 8; ++sub) {
        const aie::vector<bfloat16, 64> factor = aie::load_v<XDNA_LANES>(factors + sub * XDNA_LANES);
        xdna2_sums                      base;
        base.from_vector(aie::load_v<XDNA_LANES>(bases + sub * XDNA_LANES));
        if (in_fifth == nullptr) {
#pragma clang loop unroll(full)
            for (unsigned group = 0; group < 4; ++group) {
                // a group is 8 outputs by 8 values of K of 4 bits: 32 bytes
                const aie::vector<uint8, 64> q =
                    aie::load_v<64>(reinterpret_cast<const uint4 *>(values + (sub * 4 + group) * 32)).unpack();
                sum = mac_8x8_8x8T(stream_x.pop(),
                                   aie::mac(base, xdna2_gemv_bfp16_plus128(q), factor).template to_vector<bfp16ebs8>(),
                                   sum);
            }
        } else {
            // the fifth bits of the 4 groups of the sub-block, 8 bytes each: bit t of byte j is the one of lane 8j + t, so
            // the two words of a group are a mask of its 64 lanes
            const uint32_t * __restrict fifth = reinterpret_cast<const uint32_t *>(in_fifth + sub * 32);
#pragma clang loop unroll(full)
            for (unsigned group = 0; group < 4; ++group) {
                const aie::vector<uint8, 64> low =
                    aie::load_v<64>(reinterpret_cast<const uint4 *>(values + (sub * 4 + group) * 32)).unpack();
                const aie::mask<64>          five = aie::mask<64>::from_uint32(fifth[2 * group], fifth[2 * group + 1]);
                const aie::vector<uint8, 64> q    = aie::select(low, aie::bit_or(low, v16), five);
                sum                               = mac_8x8_8x8T(stream_x.pop(),
                                                                 aie::mac(base, xdna2_gemv_bfp16_plus128(q), factor).template to_vector<bfp16ebs8>(),
                                                                 sum);
            }
        }
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

// The factors of the 16 sub-blocks of a piece of Q6_K, into stage: factor s is d * scale of the sub-block s, rounded
// to bf16, in the 8 lanes of every output. The scale is a signed byte: with its low 7 bits as l, d * scale is
// d * (128 + l) - 128 * d when it is positive and d * (128 + l) - 256 * d when it is negative, products of two bf16
// that are exact in 32 bits.
void xdna2_gemv_bfp16_prepare_q6_k(const uint8_t * __restrict piece, uint8_t * __restrict stage) {
    const aie::vector<bfloat16, 64> v128     = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> v256     = aie::broadcast<bfloat16, 64>(bfloat16(256.0f));
    const aie::vector<uint8, 64>    low7     = aie::broadcast<uint8, 64>(uint8(0x7f));
    // d of the 8 outputs in lane 8s + j, for 8 sub-blocks at a time
    const aie::vector<uint16, 16>   d8       = aie::load_v<16>(reinterpret_cast<const uint16 *>(piece));
    const aie::vector<uint16, 16>   d8_twice = aie::concat(d8.extract<8>(0), d8.extract<8>(0));
    const aie::vector<uint16, 32>   d32      = aie::concat(d8_twice, d8_twice);
    const aie::vector<bfloat16, 64> d        = aie::concat(d32, d32).template cast_to<bfloat16>();
    bfloat16 * __restrict factors            = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    for (unsigned half = 0; half < 2; ++half) {
        // the scales of 8 sub-blocks of the 8 outputs, lane 8s + j
        const aie::vector<uint8, 64>    scales = aie::concat(aie::load_v<32>(piece + XDNA_SCALES_Q6_K + half * 64),
                                                             aie::load_v<32>(piece + XDNA_SCALES_Q6_K + half * 64 + 32));
        const aie::vector<bfloat16, 64> c      = aie::select(v128, v256, aie::ge(scales, uint8(128)));
        const aie::vector<bfloat16, 64> all =
            aie::msc(aie::mul(d, xdna2_gemv_bfp16_plus128(aie::bit_and(scales, low7))), d, c)
                .template to_vector<bfloat16>();
        for (unsigned sub = 0; sub < 8; ++sub) {
            aie::store_v(factors + (half * 8 + sub) * XDNA_LANES,
                         xdna2_gemv_bfp16_repeat8(aie::shuffle_down(all, sub * 8)));
        }
    }
}

void xdna2_gemv_bfp16_piece_q6_k(const uint8_t * __restrict piece,
                                 float * __restrict sums,
                                 uint8_t * __restrict stage,
                                 bool first) {
    xdna2_gemv_bfp16_prepare_q6_k(piece, stage);
    const bfloat16 * __restrict factors      = reinterpret_cast<const bfloat16 *>(stage + XDNA_FACTORS);
    const aie::vector<bfloat16, 64> minus160 = aie::broadcast<bfloat16, 64>(bfloat16(-160.0f));
    const aie::vector<uint8, 64>    low2     = aie::broadcast<uint8, 64>(uint8(3));
    xdna2_sums                      sum      = xdna2_gemv_bfp16_load_sums(sums, first);
    xdna2_groups                    stream_x(reinterpret_cast<bfp16ebs8 *>(stage));
    for (unsigned sub = 0; sub < 16; ++sub) {
        const aie::vector<bfloat16, 64> factor = aie::load_v<XDNA_LANES>(factors + sub * XDNA_LANES);
        // (q - 32) * factor is (128 + q) * factor - 160 * factor
        const xdna2_sums                base   = aie::mul(factor, minus160);
        // the top 2 bits of the two groups: lanes 0 to 31 the fields of the first group, 32 to 63 those of the second
        const aie::vector<uint8, 64>    top =
            aie::load_v<64>(reinterpret_cast<const uint4 *>(piece + XDNA_TOP_Q6_K + sub * 32)).unpack();
        const aie::vector<uint8, 64> top_low  = aie::bit_and(top, low2);
        const aie::vector<uint8, 64> top_high = aie::downshift(top, 2);
#pragma clang loop unroll(full)
        for (unsigned group = 0; group < 2; ++group) {
            const aie::vector<uint8, 64> low =
                aie::load_v<64>(reinterpret_cast<const uint4 *>(piece + XDNA_VALUES_Q6_K + (sub * 2 + group) * 32))
                    .unpack();
            const aie::vector<uint8, 64> high = aie::concat(top_low.extract<32>(group), top_high.extract<32>(group));
            const aie::vector<uint8, 64> q    = aie::bit_or(low, aie::upshift(high, 4));
            sum =
                mac_8x8_8x8T(stream_x.pop(),
                             aie::mac(base, xdna2_gemv_bfp16_plus128(q), factor).template to_vector<bfp16ebs8>(), sum);
        }
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

// The piece index of the block, at piece: tile index / G, group of outputs index % G.
inline void xdna2_gemv_bfp16_piece(const uint8_t * __restrict x,
                                   const uint8_t * __restrict piece,
                                   float * __restrict y,
                                   uint8_t * __restrict stage,
                                   unsigned rows,
                                   int32_t  format,
                                   unsigned index) {
    const unsigned tile  = index / XDNA_GROUPS_OUT;
    const unsigned group = index % XDNA_GROUPS_OUT;
    if (group == 0) {
        xdna2_gemv_bfp16_stage(x, stage, rows, tile * XDNA_TILE_GROUPS);
    }
    float * __restrict sums = y + group * XDNA_LANES;
    const bool first        = tile == 0;
    if (format == XDNA_FORMAT_Q4_K) {
        xdna2_gemv_bfp16_piece_k(piece, nullptr, sums, stage, first);
    } else if (format == XDNA_FORMAT_Q5_K) {
        xdna2_gemv_bfp16_piece_k(piece, piece + XDNA_FIFTH_Q5_K, sums, stage, first);
    } else if (format == XDNA_FORMAT_Q6_K) {
        xdna2_gemv_bfp16_piece_q6_k(piece, sums, stage, first);
    } else {
        xdna2_gemv_bfp16_piece_bfp16(piece, sums, stage, first);
    }
}
}  // namespace

extern "C" {

#ifndef XDNA2_GEMV_LOAD_X

void xdna2_gemv_bfp16(uint8_t * __restrict x,
                      uint8_t * __restrict w,
                      float * __restrict y,
                      uint8_t * __restrict stage,
                      int32_t in_rows,
                      int32_t first,
                      int32_t format,
                      int32_t tiles) {
    int32_t & next    = xdna2_gemv_bfp16_counter(stage, XDNA_PIECE_COUNTER);
    int32_t & carried = xdna2_gemv_bfp16_counter(stage, XDNA_CARRY_COUNTER);
    if (first) {
        next    = 0;
        carried = 0;
    }
    const unsigned           piece_bytes = xdna2_gemv_bfp16_piece_bytes(format);
    const unsigned           n_pieces    = unsigned(tiles) * XDNA_GROUPS_OUT;
    const unsigned           rows        = unsigned(in_rows);
    unsigned                 index       = unsigned(next);
    unsigned                 at          = 0;
    // the core starts in the rounding mode floor: the decoded values are rounded to bf16 and bfp16 to the nearest
    const aie::rounding_mode saved       = aie::swap_rounding(aie::rounding_mode::conv_even);
    uint8_t * __restrict carry           = stage + XDNA_CARRY;
    if (carried > 0 && index < n_pieces) {
        // the piece that began in the last object: its first part is in the carry, the rest starts this object
        const unsigned rest = piece_bytes - unsigned(carried);
        xdna2_gemv_bfp16_copy(w, carry + carried, rest);
        xdna2_gemv_bfp16_piece(x, carry, y, stage, rows, format, index);
        index++;
        at = rest;
    }
    while (index < n_pieces && at + piece_bytes <= XDNA_OBJECT_BYTES) {
        xdna2_gemv_bfp16_piece(x, w + at, y, stage, rows, format, index);
        index++;
        at += piece_bytes;
    }
    carried = 0;
    if (index < n_pieces && at < XDNA_OBJECT_BYTES) {
        carried = int32_t(XDNA_OBJECT_BYTES - at);
        xdna2_gemv_bfp16_copy(w + at, carry, XDNA_OBJECT_BYTES - at);
    }
    next = int32_t(index);
    aie::set_rounding(saved);
}

#else

void xdna2_gemv_load_x(uint8_t * __restrict object, uint8_t * __restrict x, uint8_t * __restrict stage, int32_t first) {
    int32_t & object_idx            = xdna2_gemv_bfp16_counter(stage, XDNA_OBJECT_COUNTER);
    object_idx                      = first ? 0 : object_idx + 1;
    const int32_t * __restrict from = reinterpret_cast<const int32_t *>(object);
    int32_t * __restrict to         = reinterpret_cast<int32_t *>(x + (unsigned) object_idx * XDNA_OBJECT_BYTES);
    for (unsigned i = 0; i < XDNA_OBJECT_BYTES / 32; ++i) {
        aie::store_v(to + 8 * i, aie::load_v<8>(from + 8 * i));
    }
}

#endif

}  // extern "C"

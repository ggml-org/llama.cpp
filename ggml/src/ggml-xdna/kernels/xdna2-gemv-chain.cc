// AIE2P chained token-generation kernel (xdna2-gemv 9, see overlays/designs/gemv_chain.py).
// Even/odd core pairs split K across 4608-byte half-objects and reduce over cascade across up to 4 chained phases per command.
// Supports bfp16, Q4_K, Q5_K, Q6_K, and Q8_0 weights, RMS norm prologues, residual/SwiGLU epilogues, and Gated Delta Net linear-attention recurrence.

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {

constexpr unsigned XDNA_BLOCK        = 8;                              // values of a block, and blocks of a group
constexpr unsigned XDNA_BLOCK_BYTES  = 9;                              // bytes of a block
constexpr unsigned XDNA_LANES        = XDNA_BLOCK * XDNA_BLOCK;        // values of a group, and sums of a group of Y
constexpr unsigned XDNA_GROUP_BYTES  = XDNA_BLOCK * XDNA_BLOCK_BYTES;  // 72
constexpr unsigned XDNA_GROUPS_OUT   = 4;     // groups of 8 outputs of a block: pieces of a tile
constexpr unsigned XDNA_OBJECT_BYTES = 4608;  // bytes of an object of a core: half an object of a channel
constexpr unsigned XDNA_TILE_GROUPS  = 32;    // groups of 8 values of K of a tile
constexpr unsigned XDNA_STAGE_BYTES  = XDNA_TILE_GROUPS * XDNA_GROUP_BYTES;  // 2304
constexpr unsigned XDNA_PIECE_COUNTER =
    XDNA_STAGE_BYTES;      // offsets of the counters in stage: the next piece of the block,
constexpr unsigned XDNA_CARRY_COUNTER =
    XDNA_STAGE_BYTES + 4;  // the bytes of a piece carried from the last object, and where
constexpr unsigned XDNA_OBJECT_COUNTER = XDNA_STAGE_BYTES + 8;  // the next call goes on in the object (0: a new object)
constexpr unsigned XDNA_FACTORS = XDNA_STAGE_BYTES + 64;  // the factors of the sub-blocks of a piece (aligned to 64)
constexpr unsigned XDNA_BASES   = XDNA_FACTORS + 16 * XDNA_LANES * 2;  // and the bases of those of Q4_K and Q5_K
constexpr unsigned XDNA_CARRY   = XDNA_BASES + 8 * XDNA_LANES * 4;     // a piece that goes on into the next object
constexpr unsigned XDNA_CARRY_BYTES = 1792;

// the formats, and the bytes of a piece of each
constexpr int32_t  XDNA_FORMAT_BFP16 = 0;
constexpr int32_t  XDNA_FORMAT_Q4_K  = 1;
constexpr int32_t  XDNA_FORMAT_Q5_K  = 2;
constexpr int32_t  XDNA_FORMAT_Q6_K  = 3;
constexpr int32_t  XDNA_FORMAT_Q8_0  = 4;
constexpr unsigned XDNA_PIECE_BFP16  = 2304;
constexpr unsigned XDNA_PIECE_Q4_K   = 1152;
constexpr unsigned XDNA_PIECE_Q5_K   = 1408;
constexpr unsigned XDNA_PIECE_Q6_K   = 1696;
constexpr unsigned XDNA_PIECE_Q8_0   = 2176;

// where the parts of a piece start
constexpr unsigned XDNA_SCALES_K    = 32;    // Q4_K, Q5_K: the 12 bytes of scales and minimums
constexpr unsigned XDNA_VALUES_K    = 128;   // Q4_K, Q5_K: the 4-bit values
constexpr unsigned XDNA_FIFTH_Q5_K  = 1152;  // Q5_K: the fifth bits
constexpr unsigned XDNA_SCALES_Q6_K = 32;    // Q6_K: the 8-bit scales
constexpr unsigned XDNA_VALUES_Q6_K = 160;   // Q6_K: the low 4 bits
constexpr unsigned XDNA_TOP_Q6_K    = 1184;  // Q6_K: the top 2 bits
constexpr unsigned XDNA_VALUES_Q8_0 = 128;   // Q8_0: the 8-bit signed values, after [8][8] bf16 scales

static_assert(XDNA_OBJECT_BYTES % 32 == 0 && XDNA_PIECE_Q5_K % 32 == 0 && XDNA_PIECE_Q6_K % 32 == 0 &&
                  XDNA_PIECE_Q8_0 % 32 == 0,
              "pieces aligned to 32 bytes");
static_assert(XDNA_CARRY_BYTES >= XDNA_PIECE_Q6_K && XDNA_BASES + XDNA_PIECE_Q8_0 <= XDNA_CARRY + XDNA_CARRY_BYTES,
              "the carry holds a piece");

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_groups = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;

inline int32_t & xdna2_gemv_chain_counter(uint8_t * stage, unsigned offset) {
    return *reinterpret_cast<int32_t *>(stage + offset);
}

// bytes of a group of X: its rows, padded to a multiple of 4
inline unsigned xdna2_gemv_chain_group_bytes_x(unsigned rows) {
    return (rows * XDNA_BLOCK_BYTES + 3) & ~3u;
}

inline unsigned xdna2_gemv_chain_piece_bytes(int32_t format) {
    return format == XDNA_FORMAT_Q4_K ? XDNA_PIECE_Q4_K :
           format == XDNA_FORMAT_Q5_K ? XDNA_PIECE_Q5_K :
           format == XDNA_FORMAT_Q6_K ? XDNA_PIECE_Q6_K :
           format == XDNA_FORMAT_Q8_0 ? XDNA_PIECE_Q8_0 :
                                        XDNA_PIECE_BFP16;
}

// The groups of a tile, stride 32-bit words apart, into the slots of the stage, copy words each (copy >= stride),
// with the copy of a group unrolled.
template <unsigned copy>
inline void xdna2_gemv_chain_stage_words(const uint32_t * __restrict from, uint32_t * __restrict to, unsigned stride) {
    for (unsigned slot = 0; slot < XDNA_TILE_GROUPS; ++slot) {
#pragma clang loop unroll(full)
        for (unsigned i = 0; i < copy; ++i) {
            to[i] = from[i];
        }
        from += stride;
        to += XDNA_GROUP_BYTES / 4;
    }
}

// Copies the groups of X of a tile into the stage, from group first of X on, in 32-bit words, with a copy unrolled for
// 1, 2, 4 and 8 rows, since with a loop over the words of a group several rows took about twice as long as one. With
// 3, 5, 6 or 7 rows the copy for the next of those takes a few words more of every group, the first rows of the next
// group (or, after the last group, of what follows X), which go to rows the phase does not have. Version 6 has 4 copies
// instead of one for every number of rows: with 8, the program of core 0 did not fit in its 16 KB.
inline void xdna2_gemv_chain_stage(const uint8_t * __restrict x,
                                   uint8_t * __restrict stage,
                                   unsigned rows,
                                   unsigned first) {
    const unsigned words             = xdna2_gemv_chain_group_bytes_x(rows) / 4;
    const uint32_t * __restrict from = reinterpret_cast<const uint32_t *>(x + first * words * 4);
    uint32_t * __restrict to         = reinterpret_cast<uint32_t *>(stage);
    if (words <= 3) {
        xdna2_gemv_chain_stage_words<3>(from, to, words);
        return;
    }
    for (unsigned slot = 0; slot < XDNA_TILE_GROUPS; ++slot) {
#pragma clang loop unroll(disable)
        for (unsigned i = 0; i < words; ++i) {
            to[i] = from[i];
        }
        from += words;
        to += XDNA_GROUP_BYTES / 4;
    }
}

// copies bytes (a multiple of 32) from from to to, both aligned to 32
inline void xdna2_gemv_chain_copy(const uint8_t * __restrict from, uint8_t * __restrict to, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += 32) {
        aie::store_v(to + i, aie::load_v<32>(from + i));
    }
}

inline xdna2_sums xdna2_gemv_chain_load_sums(const float * __restrict sums, bool first) {
    xdna2_sums sum;
    if (first) {
        sum = aie::zeros<accfloat, XDNA_LANES>();
    } else {
        sum.from_vector(aie::load_v<XDNA_LANES>(sums));
    }
    return sum;
}

void xdna2_gemv_chain_piece_bfp16(const uint8_t * __restrict piece,
                                  float * __restrict sums,
                                  uint8_t * __restrict stage,
                                  bool first) {
    xdna2_groups stream_w(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(piece)));
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(stage));
    xdna2_sums   sum = xdna2_gemv_chain_load_sums(sums, first);
#pragma clang loop unroll_count(4)
    for (unsigned group = 0; group < XDNA_TILE_GROUPS; ++group) {
        // rows of X by outputs of W, along 8 values of K
        sum = mac_8x8_8x8T(stream_x.pop(), stream_w.pop(), sum);
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

// each of the first 8 lanes 8 times: lane 8j + t gets lane j
template <typename T> inline aie::vector<T, 64> xdna2_gemv_chain_repeat8(const aie::vector<T, 64> & values) {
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
inline aie::vector<bfloat16, 64> xdna2_gemv_chain_plus128(const aie::vector<uint8, 64> & q) {
    const aie::vector<uint8, 64> v43 = aie::broadcast<uint8, 64>(uint8(0x43));
    const auto [low, high]           = aie::interleave_zip(q, v43, 1);
    return aie::concat(low, high).template cast_to<bfloat16>();
}

// The first 8 lanes of pair (32-lane uint16), each 8 times in a row as bf16: lane 8j + t gets lane j.
inline aie::vector<bfloat16, 64> xdna2_gemv_chain_repeat8_from16(const aie::vector<uint16, 32> & pair) {
    const auto [v2, v2High] = aie::interleave_zip(pair, pair, 1);
    const auto [v4, v4High] = aie::interleave_zip(v2, v2, 2);
    const auto [v8, v8High] = aie::interleave_zip(v4, v4, 4);
    (void) v2High;
    (void) v4High;
    return aie::concat(v8, v8High).template cast_to<bfloat16>();
}

// The 8 values of 16 bits at from (bf16, 32-byte aligned), each 8 times in a row: lane 8j + t gets value j.
inline aie::vector<bfloat16, 64> xdna2_gemv_chain_eight_times(const uint8_t * __restrict from) {
    return xdna2_gemv_chain_repeat8_from16(
        aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(from)), aie::zeros<uint16, 16>()));
}

// Compute Q4_K / Q5_K sub-block bf16 factors and midpoint-centered f32 bases from exact fp16 superblock scales.
void xdna2_gemv_chain_prepare_k(const uint8_t * __restrict piece, uint8_t * __restrict stage, bool fifth) {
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
    const aie::vector<bfloat16, 64> d_hi   = xdna2_gemv_chain_repeat8_from16(hi_all);
    const aie::vector<bfloat16, 64> dm_hi  = xdna2_gemv_chain_repeat8_from16(aie::shuffle_down(hi_all, 8));
    const aie::vector<bfloat16, 64> d_lo =
        aie::msc(aie::mul(xdna2_gemv_chain_repeat8_from16(lp_all), one), xdna2_gemv_chain_repeat8_from16(lb_all), one)
            .template to_vector<bfloat16>();
    const aie::vector<bfloat16, 64> dm_lo =
        aie::msc(aie::mul(xdna2_gemv_chain_repeat8_from16(aie::shuffle_down(lp_all, 8)), one),
                 xdna2_gemv_chain_repeat8_from16(aie::shuffle_down(lb_all, 8)), one)
            .template to_vector<bfloat16>();

    bfloat16 * __restrict factors = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    float * __restrict bases      = reinterpret_cast<float *>(stage + XDNA_BASES);
    for (unsigned sub = 0; sub < 8; ++sub) {
        const aie::vector<bfloat16, 64> scale =
            xdna2_gemv_chain_plus128(xdna2_gemv_chain_repeat8(aie::shuffle_down(scales, sub * 8)));
        const aie::vector<bfloat16, 64> minimum =
            xdna2_gemv_chain_plus128(xdna2_gemv_chain_repeat8(aie::shuffle_down(mins, sub * 8)));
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
void xdna2_gemv_chain_piece_k(const uint8_t * __restrict piece,
                              const uint8_t * __restrict in_fifth,
                              float * __restrict sums,
                              uint8_t * __restrict stage,
                              bool first) {
    xdna2_gemv_chain_prepare_k(piece, stage, in_fifth != nullptr);
    const bfloat16 * __restrict factors = reinterpret_cast<const bfloat16 *>(stage + XDNA_FACTORS);
    const float * __restrict bases      = reinterpret_cast<const float *>(stage + XDNA_BASES);
    const uint8_t * __restrict values   = piece + XDNA_VALUES_K;
    const aie::vector<uint8, 64> v16    = aie::broadcast<uint8, 64>(uint8(16));
    // One set of sums: decoding a group takes longer than a product needs before the next can use its sums, and the
    // core has 5 registers for sets of 64 sums in floats
    xdna2_sums                   sum    = xdna2_gemv_chain_load_sums(sums, first);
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
                                   aie::mac(base, xdna2_gemv_chain_plus128(q), factor).template to_vector<bfp16ebs8>(),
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
                                                                 aie::mac(base, xdna2_gemv_chain_plus128(q), factor).template to_vector<bfp16ebs8>(),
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
void xdna2_gemv_chain_prepare_q6_k(const uint8_t * __restrict piece, uint8_t * __restrict stage) {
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
            aie::msc(aie::mul(d, xdna2_gemv_chain_plus128(aie::bit_and(scales, low7))), d, c)
                .template to_vector<bfloat16>();
        for (unsigned sub = 0; sub < 8; ++sub) {
            aie::store_v(factors + (half * 8 + sub) * XDNA_LANES,
                         xdna2_gemv_chain_repeat8(aie::shuffle_down(all, sub * 8)));
        }
    }
}

void xdna2_gemv_chain_piece_q6_k(const uint8_t * __restrict piece,
                                 float * __restrict sums,
                                 uint8_t * __restrict stage,
                                 bool first) {
    xdna2_gemv_chain_prepare_q6_k(piece, stage);
    const bfloat16 * __restrict factors      = reinterpret_cast<const bfloat16 *>(stage + XDNA_FACTORS);
    const aie::vector<bfloat16, 64> minus160 = aie::broadcast<bfloat16, 64>(bfloat16(-160.0f));
    const aie::vector<uint8, 64>    low2     = aie::broadcast<uint8, 64>(uint8(3));
    xdna2_sums                      sum      = xdna2_gemv_chain_load_sums(sums, first);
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
                             aie::mac(base, xdna2_gemv_chain_plus128(q), factor).template to_vector<bfp16ebs8>(), sum);
        }
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

void xdna2_gemv_chain_piece_q8_0(const uint8_t * __restrict piece,
                                 float * __restrict sums,
                                 uint8_t * __restrict stage,
                                 bool first) {
    const aie::vector<bfloat16, 64> v128 = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> v256 = aie::broadcast<bfloat16, 64>(bfloat16(256.0f));
    const aie::vector<uint8, 64>    low7 = aie::broadcast<uint8, 64>(uint8(0x7f));
    xdna2_sums                      sum  = xdna2_gemv_chain_load_sums(sums, first);
    xdna2_groups                    stream_x(reinterpret_cast<bfp16ebs8 *>(stage));
    for (unsigned sub = 0; sub < 8; ++sub) {
        const aie::vector<uint16, 32> pair_d = aie::concat(
            aie::load_v<16>(reinterpret_cast<const uint16 *>(piece + (sub / 2) * 32)), aie::zeros<uint16, 16>());
        const aie::vector<bfloat16, 64> factor =
            xdna2_gemv_chain_repeat8_from16(sub % 2 == 0 ? pair_d : aie::shuffle_down(pair_d, 8));
        const uint8_t * __restrict sub_values = piece + XDNA_VALUES_Q8_0 + sub * 256;
#pragma clang loop unroll(full)
        for (unsigned group = 0; group < 4; ++group) {
            const uint8_t * __restrict at     = sub_values + group * 64;
            const aie::vector<uint8, 64>    u = aie::concat(aie::load_v<32>(at), aie::load_v<32>(at + 32));
            const aie::vector<bfloat16, 64> c = aie::select(v128, v256, aie::ge(u, uint8(128)));
            const auto w = aie::msc(aie::mul(xdna2_gemv_chain_plus128(aie::bit_and(u, low7)), factor), c, factor)
                               .template to_vector<bfp16ebs8>();
            sum = mac_8x8_8x8T(stream_x.pop(), w, sum);
        }
    }
    aie::store_v(sums, sum.template to_vector<float>());
}

// The piece index of the block, at piece: tile index / G, group of outputs index % G. A function of its own, as
// version 5 had it (two places called it): inline in one place it took 500 bytes more.
__attribute__((noinline)) void xdna2_gemv_chain_piece(const uint8_t * __restrict x,
                                                      const uint8_t * __restrict piece,
                                                      float * __restrict y,
                                                      uint8_t * __restrict stage,
                                                      unsigned rows,
                                                      int32_t  format,
                                                      unsigned index) {
#if defined(XDNA2_CHAIN_NO_COMPUTE)
    // only the path of the data: the pieces are counted, not computed
    (void) x;
    (void) piece;
    (void) y;
    (void) stage;
    (void) rows;
    (void) format;
    (void) index;
    return;
#endif
    const unsigned tile  = index / XDNA_GROUPS_OUT;
    const unsigned group = index % XDNA_GROUPS_OUT;
    if (group == 0) {
        xdna2_gemv_chain_stage(x, stage, rows, tile * XDNA_TILE_GROUPS);
    }
    float * __restrict sums = y + group * XDNA_LANES;
    const bool first        = tile == 0;
    if (format == XDNA_FORMAT_Q4_K || format == XDNA_FORMAT_Q5_K) {
        xdna2_gemv_chain_piece_k(piece, format == XDNA_FORMAT_Q5_K ? piece + XDNA_FIFTH_Q5_K : nullptr, sums, stage,
                                 first);
    } else if (format == XDNA_FORMAT_Q6_K) {
        xdna2_gemv_chain_piece_q6_k(piece, sums, stage, first);
    } else if (format == XDNA_FORMAT_Q8_0) {
        xdna2_gemv_chain_piece_q8_0(piece, sums, stage, first);
    } else {
        xdna2_gemv_chain_piece_bfp16(piece, sums, stage, first);
    }
}

// the counters of the prologue and the epilogue, after those of the pieces, and the floats of the norm
constexpr unsigned XDNA_PROLOGUE_COUNTER = XDNA_STAGE_BYTES + 12;  // the next object of the prologue
constexpr unsigned XDNA_BLOCK_COUNTER    = XDNA_STAGE_BYTES + 16;  // the next block of the phase, for the epilogue
constexpr unsigned XDNA_SQUARES          = XDNA_STAGE_BYTES + 20;  // the sum of the squares of h of the core (float)
constexpr unsigned XDNA_SCALE            = XDNA_STAGE_BYTES + 24;  // the scale of the norm (float)
constexpr unsigned XDNA_NORMED           = XDNA_STAGE_BYTES + 28;  // whether the sums of the phase take that scale
constexpr unsigned XDNA_PHASE_COUNTER    = XDNA_STAGE_BYTES + 32;  // the phase that runs
constexpr unsigned XDNA_SEGMENT_COUNTER  = XDNA_STAGE_BYTES + 36;  // the blocks of the segment that have ended (gemv)
constexpr unsigned XDNA_ROW_COUNTER = XDNA_STAGE_BYTES + 40;  // the next row of the block to emit (finish sets it to 0)
constexpr unsigned XDNA_CHUNK       = 1152;                   // floats of an object of a core

// The recurrence of a layer of linear attention (version 8): the gated delta net of ggml (ggml_gated_delta_net with
// heads of 128 and one gate per head, as Qwen3.5 has), one head of values per core. The state of a head is 128 rows of
// 128 floats (row j is column j of the state of the model: ggml keeps it transposed), which come 9 to an object of a
// core (4608 bytes), 15 objects a head, the last one with 2 rows and padding; every row evolves alone.
constexpr unsigned XDNA_GDN_DIM         = 128;                                     // values of a head
constexpr unsigned XDNA_GDN_ROW_BYTES   = XDNA_GDN_DIM * 4;                        // bytes of a row of the state
constexpr unsigned XDNA_GDN_ROWS_OBJECT = XDNA_OBJECT_BYTES / XDNA_GDN_ROW_BYTES;  // 9
constexpr unsigned XDNA_GDN_CALLS_HEAD =
    (XDNA_GDN_DIM + XDNA_GDN_ROWS_OBJECT - 1) / XDNA_GDN_ROWS_OBJECT * XDNA_GDN_ROWS_OBJECT;  // 135
// The inputs of a head in X, in floats: q, k, beta v, the decay e^g of the gate g and beta e^g (the host computes them:
// an exponential of 32-bit floats took 1.1 KB of program, as the core has no scalar floating point). They come in an
// object of the prologue of the phase for every head of the core, which the prologue of X in bfp16 (mode 0) copies as
// it is. After them, the parts of k, q and e^g in bf16 that the first row of a head leaves for the others, and the
// parts of the row that runs.
constexpr unsigned XDNA_GDN_Q           = 0;
constexpr unsigned XDNA_GDN_K           = 128;
constexpr unsigned XDNA_GDN_BETA_V      = 256;
constexpr unsigned XDNA_GDN_DECAY       = 384;
constexpr unsigned XDNA_GDN_BETA_DECAY  = 385;
constexpr unsigned XDNA_GDN_PARTS_K     = 400;                    // k in three parts of bf16, 128 each (192 floats)
constexpr unsigned XDNA_GDN_PARTS_Q     = 592;                    // q in two (128 floats)
constexpr unsigned XDNA_GDN_PARTS_DECAY = 720;                    // e^g in three, 16 lanes each (24 floats)
constexpr unsigned XDNA_GDN_PARTS_ROW   = 752;                    // the row in three (192 floats)
constexpr unsigned XDNA_GDN_INPUTS      = XDNA_OBJECT_BYTES / 4;  // floats of X of a head: an object of a core
// its counters in stage
constexpr unsigned XDNA_GDN_CALL_COUNTER =
    XDNA_STAGE_BYTES + 44;  // the next row of the head (0 to 134; from 128 on, padding)
constexpr unsigned XDNA_GDN_HEAD_COUNTER = XDNA_STAGE_BYTES + 48;  // the head of the core that runs
constexpr unsigned XDNA_GDN_PART_COUNTER = XDNA_STAGE_BYTES + 52;  // core 0: the next object of Y of a row
constexpr unsigned XDNA_GDN_ROW_AT       = XDNA_STAGE_BYTES + 56;  // core 0: where that row is in its object (bytes)
constexpr unsigned XDNA_GDN_NEXT_AT      = XDNA_STAGE_BYTES + 60;  // where the next row is in its object (bytes)

// Version 9: a phase of a layer of linear attention (params[phase][26] = 1), as qwen35.cpp computes it when
// generating (build_layer_attn_linear): the convolution of the channels of q, k and v with the 3 old states of every
// channel (ggml_ssm_conv), its SiLU, the L2 norms of q and k (build_gdn_l2_norm: x / sqrt(sum of x^2 + eps)) before
// the recurrence, and after it the gated norm of every head (build_norm_gated: rms_norm(o) times the weights times
// silu(z)). The pair of stream s takes the head of keys s and the value heads s (core 0) and s + 16 (core 1), which
// share it. Every product is of bf16 into 32-bit float sums: one of 32-bit floats takes some 25 bundles of
// instructions to emulate, and with them the program of neither core fitted. What they feed is bf16 at most anyway:
// the recurrence of a prompt takes q, k and v in bf16 and the model does not notice, and the gated norm goes to a
// product in bfp16. Core 0 has no room for a SiLU either, so core 1 does all of them: it convolves the 512 channels of
// the pair, takes the SiLU and the L2 norms of q and k, computes the gate of both heads (the weights of the norm times
// silu(z)), and sends q, k and v of head s and its gate to core 0 over the cascade; both then put the inputs of the
// recurrence of their head in X[0] (q, k, beta v, e^g and beta e^g), where xdna2_gemv_chain_gdn_row reads them, and xdna2_gemv_chain_gdn_row ends the
// head with o sqrt(128) / sqrt(sum of o^2 + E) times the gate (with the outputs o of xdna2_gemv_chain_gdn_row, which lack the
// 1 / sqrt(128) of ggml, that is rms_norm(o) with eps if E is 16384 eps, and the weights carry the sqrt(128)).
// The objects of the prologue (mode 3) go to the objects 1 to 3 of X of every core (offsets in bytes):
//   X[1]  from the host, every token: the floats beta [0], e^g [4], beta e^g [8], E [12] and the eps of the L2 norms
//         [16] of the head of the core; core 1, in bf16, x of the 512 channels of the pair [64, 1088) (q and k of the
//         head of keys, v of head s and v of head s + 16) and their 3 old states of the convolution by tap, [3][512]
//         [1088, 4160) (the host lays them out so, and writes the new ones, [s1, s2, x], to the cache)
//   X[2]  from the host, every token: core 1, in bf16, z of head s + 16 [0, 256) and of head s [256, 512)
//   X[3]  from the host, the same every token: core 1, in bf16, the weights of the gated norm times sqrt(128) [0,
//         256) and the 4 weights of the convolution of the channels by tap, [4][512] [256, 4352)
// Core 1 keeps the convolution after the SiLU in X[4] (floats), and both cores the gate of their head after it (core 1\n// then that of head s, and the convolution before the SiLU in bf16).
constexpr unsigned XDNA_LA_ITEM       = 26;
constexpr unsigned XDNA_LA_CHANNELS   = 512;
constexpr unsigned XDNA_LA_TOKEN      = XDNA_OBJECT_BYTES;  // X[1], in bytes; its floats:
constexpr unsigned XDNA_LA_BETA       = 0;
constexpr unsigned XDNA_LA_DECAY      = 1;
constexpr unsigned XDNA_LA_BETA_DECAY = 2;
constexpr unsigned XDNA_LA_EPS_GATED  = 3;
constexpr unsigned XDNA_LA_EPS_L2     = 4;
constexpr unsigned XDNA_LA_INPUT      = XDNA_LA_TOKEN + 64;     // its bf16
constexpr unsigned XDNA_LA_STATES     = XDNA_LA_TOKEN + 1088;
constexpr unsigned XDNA_LA_Z          = 2 * XDNA_OBJECT_BYTES;  // X[2]
constexpr unsigned XDNA_LA_FIXED      = 3 * XDNA_OBJECT_BYTES;  // X[3]
constexpr unsigned XDNA_LA_NORM       = XDNA_LA_FIXED;
constexpr unsigned XDNA_LA_WEIGHTS    = XDNA_LA_FIXED + 256;
constexpr unsigned XDNA_LA_CONV       = 4 * XDNA_CHUNK;  // X[4], in floats: the convolution after the SiLU
constexpr unsigned XDNA_LA_GATE =
    XDNA_LA_CONV + XDNA_LA_CHANNELS;        // the gate of the head of the core, then (core 1) that of head s
constexpr unsigned XDNA_LA_SUMS =
    (XDNA_LA_GATE + 2 * XDNA_GDN_DIM) * 4;  // core 1: the convolution before the SiLU, in bf16 (bytes)
static_assert(XDNA_LA_STATES + 3 * XDNA_LA_CHANNELS * 2 <= 2 * XDNA_OBJECT_BYTES &&
                  XDNA_LA_SUMS + XDNA_LA_CHANNELS * 2 <= 7 * XDNA_OBJECT_BYTES &&
                  XDNA_LA_Z + 2 * XDNA_GDN_DIM * 2 <= XDNA_LA_FIXED &&
                  XDNA_LA_WEIGHTS + 4 * XDNA_LA_CHANNELS * 2 <= 4 * XDNA_OBJECT_BYTES &&
                  XDNA_LA_GATE + 2 * XDNA_GDN_DIM <= 7 * XDNA_CHUNK,
              "the objects of a phase of linear attention fit in X");

// where the parameters of a phase start, and their items
constexpr unsigned XDNA_PARAMS_PHASE     = 0;
constexpr unsigned XDNA_PARAMS_PER_PHASE = 32;
constexpr unsigned XDNA_PROLOGUE_MODE    = 0;
constexpr unsigned XDNA_ROWS_ITEM        = 2;
constexpr unsigned XDNA_EPILOGUE_MODE    = 4;
constexpr unsigned XDNA_RESIDUAL_ITEM    = 5;
constexpr unsigned XDNA_EPS_ITEM         = 6;
constexpr unsigned XDNA_VALUES_ITEM      = 7;
constexpr unsigned XDNA_INVERSE_ITEM     = 25;  // 1 / K, for the mean of the RMS norm (a float)
constexpr unsigned XDNA_PARAMS_WORDS     = 160;
constexpr unsigned XDNA_PARAMS_ENDED =
    4 * XDNA_PARAMS_PER_PHASE + 1;  // whether the last call of the gemv ended a block

// Offsets inside the per-core chain buffer (1728 floats: residual [0, 320), h [320, 640), gate [640, 1728)).
constexpr unsigned XDNA_CHAIN_RESIDUAL = 0;
constexpr unsigned XDNA_CHAIN_H        = 320;
constexpr unsigned XDNA_CHAIN_GATE     = 640;

inline float & xdna2_gemv_chain_float_at(uint8_t * stage, unsigned offset) {
    return *reinterpret_cast<float *>(stage + offset);
}

using xdna2_acc16   = aie::accum<accfloat, 16>;
using xdna2_bf16x16 = aie::vector<bfloat16, 16>;

// The 32-bit floats of acc as three parts of bf16 that add up to them (to some 24 bits): the high part, rounded, and
// again for what is left, which the core takes out of the accumulator exactly as a product by 1.0 (as the emulation of
// the compiler does it).
inline void xdna2_gemv_chain_split3(xdna2_acc16     acc,
                                    xdna2_bf16x16 & high,
                                    xdna2_bf16x16 & middle,
                                    xdna2_bf16x16 & low) {
    const xdna2_bf16x16 one = aie::broadcast<bfloat16, 16>(bfloat16(1.0f));
    high                    = acc.template to_vector<bfloat16>();
    acc                     = aie::msc(acc, high, one);
    middle                  = acc.template to_vector<bfloat16>();
    acc                     = aie::msc(acc, middle, one);
    low                     = acc.template to_vector<bfloat16>();
}

// acc + a b for 32-bit floats a and b given as their three parts of bf16: the six products of parts whose weight is
// 2^-16 or more of the product (the other three are under 2^-24 of it)
inline xdna2_acc16 xdna2_gemv_chain_mac3(xdna2_acc16           acc,
                                         const xdna2_bf16x16 & a0,
                                         const xdna2_bf16x16 & a1,
                                         const xdna2_bf16x16 & a2,
                                         const xdna2_bf16x16 & b0,
                                         const xdna2_bf16x16 & b1,
                                         const xdna2_bf16x16 & b2) {
    acc = aie::mac(acc, a0, b0);
    acc = aie::mac(acc, a0, b1);
    acc = aie::mac(acc, a1, b0);
    acc = aie::mac(acc, a0, b2);
    acc = aie::mac(acc, a1, b1);
    return aie::mac(acc, a2, b0);
}

// version 9: 16 or 32 floats rounded to bf16
inline xdna2_bf16x16 xdna2_gemv_chain_to_bf16(const aie::vector<float, 16> & values) {
    xdna2_acc16 acc;
    acc.from_vector(values);
    return acc.template to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32> xdna2_gemv_chain_to_bf16(const aie::vector<float, 32> & values) {
    aie::accum<accfloat, 32> acc;
    acc.from_vector(values);
    return acc.template to_vector<bfloat16>();
}

// version 9: 1 / sqrt(the sum of the squares of the 128 floats at at (rounded to bf16) + eps), in all the lanes of a
// vector of bf16 (the sum and eps added in the lanes of a vector: the core has no scalar floating point)
inline xdna2_bf16x16 xdna2_gemv_chain_inverse_norm(const float * __restrict at, float eps) {
    xdna2_acc16 sum = aie::zeros<accfloat, 16>();
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        const xdna2_bf16x16 values = xdna2_gemv_chain_to_bf16(aie::load_v<16>(at + i));
        sum                        = aie::mac(sum, values, values);
    }
    const aie::vector<float, 16> total =
        aie::add(aie::broadcast<float, 16>(aie::reduce_add(sum.template to_vector<float>())), eps);
    return xdna2_gemv_chain_to_bf16(aie::broadcast<float, 16>(aie::invsqrt(total[0])));
}

// version 9: the gated norm of the head of the core after the recurrence, over its 128 outputs in sums: o times
// 1 / sqrt(sum of o^2 + E) times the gate of the head (see XDNA_LA_ITEM)
inline void xdna2_gemv_chain_gated_norm(float * __restrict sums, const uint8_t * __restrict x) {
    const float * __restrict gate = reinterpret_cast<const float *>(x) + XDNA_LA_GATE;
    const xdna2_bf16x16 scale =
        xdna2_gemv_chain_inverse_norm(sums, reinterpret_cast<const float *>(x + XDNA_LA_TOKEN)[XDNA_LA_EPS_GATED]);
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        const aie::vector<float, 16> factor =
            aie::mul(xdna2_gemv_chain_to_bf16(aie::load_v<16>(gate + i)), scale).template to_vector<float>();
        aie::store_v(sums + i,
                     aie::mul(xdna2_gemv_chain_to_bf16(aie::load_v<16>(sums + i)), xdna2_gemv_chain_to_bf16(factor))
                         .template to_vector<float>());
    }
}

// The next row of the recurrence of the head of the core, in its object w: what ggml_gated_delta_net does to row j of
// a head for a token (ops.cpp, ggml_gdn_head_128): the row times the decay e^g, delta = (v[j] - row . k) beta, the row
// plus delta k, and the output j = row . q, kept in sums[j] without the 1 / sqrt(128) of ggml (whoever reads it
// applies it, or the RMS norm that follows makes it go away). core 0 leaves the new row in its object, from where core
// 0 sends it to Y; core 1 sends it to core 0 over the cascade, and its outputs after the last row. The rows of the
// padding of the last object of a head (from 128 on) are skipped. Returns the objects of Y core 0 sends for the row:
// 8 (its row and that of core 1), 16 after the last row of a head (and both outputs), 0 for padding.
//
// The core has no products of 32-bit floats: the compiler emulates one with 9 products of bf16 and the splitting of
// both operands into three parts (some 25 bundles of instructions), and a row took about 3,000 cycles. Here every row
// is split once, k, q and e^g once a head (by its first row), and a product of two of them is the 6 products of xdna2_gemv_chain_mac3:
// the row is e^g row + delta k in one accumulator, and delta = beta v[j] - beta e^g (row . k) with the row before its
// decay (beta v and beta e^g come from the host), its one product of 32-bit floats emulated by the compiler. The output
// takes two parts of the new row by two of q (some 16 bits): it goes to an RMS norm and then, rounded to bfp16, to a
// product.
template <int core>
inline int32_t xdna2_gemv_chain_gdn_row(uint8_t * __restrict w,
                                        uint8_t * __restrict x,
                                        float * __restrict sums,
                                        uint8_t * __restrict stage,
                                        const int32_t * __restrict params) {
    int32_t &      call    = xdna2_gemv_chain_counter(stage, XDNA_GDN_CALL_COUNTER);
    int32_t &      next_at = xdna2_gemv_chain_counter(stage, XDNA_GDN_NEXT_AT);
    const unsigned row     = unsigned(call);
    const unsigned at      = unsigned(next_at);
    call                   = row + 1 == XDNA_GDN_CALLS_HEAD ? 0 : int32_t(row + 1);
    next_at                = at + XDNA_GDN_ROW_BYTES == XDNA_OBJECT_BYTES ? 0 : int32_t(at + XDNA_GDN_ROW_BYTES);
    if (row >= XDNA_GDN_DIM) {
        return 0;
    }
    const aie::rounding_mode saved    = aie::swap_rounding(aie::rounding_mode::conv_even);
    int32_t &                head     = xdna2_gemv_chain_counter(stage, XDNA_GDN_HEAD_COUNTER);
    float * __restrict in             = reinterpret_cast<float *>(x) + XDNA_GDN_INPUTS * unsigned(head);
    bfloat16 * __restrict parts_k     = reinterpret_cast<bfloat16 *>(in + XDNA_GDN_PARTS_K);
    bfloat16 * __restrict parts_q     = reinterpret_cast<bfloat16 *>(in + XDNA_GDN_PARTS_Q);
    bfloat16 * __restrict parts_decay = reinterpret_cast<bfloat16 *>(in + XDNA_GDN_PARTS_DECAY);
    bfloat16 * __restrict parts_row   = reinterpret_cast<bfloat16 *>(in + XDNA_GDN_PARTS_ROW);
    float * __restrict state          = reinterpret_cast<float *>(w + at);
    xdna2_bf16x16 a0, a1, a2;
    if (row == 0) {
        // the first row of the head: the parts of k, q and e^g for all its rows
        for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
            xdna2_acc16 values;
            values.from_vector(aie::load_v<16>(in + XDNA_GDN_K + i));
            xdna2_gemv_chain_split3(values, a0, a1, a2);
            aie::store_v(parts_k + i, a0);
            aie::store_v(parts_k + XDNA_GDN_DIM + i, a1);
            aie::store_v(parts_k + 2 * XDNA_GDN_DIM + i, a2);
            values.from_vector(aie::load_v<16>(in + XDNA_GDN_Q + i));
            xdna2_gemv_chain_split3(values, a0, a1, a2);
            aie::store_v(parts_q + i, a0);
            aie::store_v(parts_q + XDNA_GDN_DIM + i, a1);
        }
        xdna2_acc16 decay;
        decay.from_vector(aie::broadcast<float, 16>(in[XDNA_GDN_DECAY]));
        xdna2_gemv_chain_split3(decay, a0, a1, a2);
        aie::store_v(parts_decay, a0);
        aie::store_v(parts_decay + 16, a1);
        aie::store_v(parts_decay + 32, a2);
    }
#if defined(XDNA2_CHAIN_NO_COMPUTE)
    // only the path of the data: core 1 sends a row of zeros, and the outputs after the last row
    (void) in;
    (void) parts_k;
    (void) parts_q;
    (void) parts_decay;
    (void) parts_row;
    (void) a0;
    (void) a1;
    (void) a2;
    if (core != 0) {
        for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
            put_mcd(v16float(aie::zeros<float, 16>()));
        }
    }
#else
    // The parts of the row, and its dot product with k (before the decay). (Three accumulators for its six products, so
    // that the chains overlap, were slower: the core has too few registers of accumulators, and they went to the stack.)
    xdna2_acc16 dot = aie::zeros<accfloat, 16>();
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        xdna2_acc16 values;
        values.from_vector(aie::load_v<16>(state + i));
        xdna2_gemv_chain_split3(values, a0, a1, a2);
        aie::store_v(parts_row + i, a0);
        aie::store_v(parts_row + XDNA_GDN_DIM + i, a1);
        aie::store_v(parts_row + 2 * XDNA_GDN_DIM + i, a2);
        dot = xdna2_gemv_chain_mac3(dot, a0, a1, a2, aie::load_v<16>(parts_k + i),
                                    aie::load_v<16>(parts_k + XDNA_GDN_DIM + i),
                                    aie::load_v<16>(parts_k + 2 * XDNA_GDN_DIM + i));
    }
    // delta = beta v[j] - beta e^g (row . k), the same in every lane, in three parts
    const aie::vector<float, 16> delta = aie::sub(
        aie::broadcast<float, 16>(in[XDNA_GDN_BETA_V + row]),
        aie::mul(aie::broadcast<float, 16>(aie::reduce_add(dot.template to_vector<float>())), in[XDNA_GDN_BETA_DECAY])
            .template to_vector<float>());
    xdna2_acc16 delta_acc;
    delta_acc.from_vector(delta);
    xdna2_bf16x16 d0, d1, d2;
    xdna2_gemv_chain_split3(delta_acc, d0, d1, d2);
    const xdna2_bf16x16 e0  = aie::load_v<16>(parts_decay);
    const xdna2_bf16x16 e1  = aie::load_v<16>(parts_decay + 16);
    const xdna2_bf16x16 e2  = aie::load_v<16>(parts_decay + 32);
    const xdna2_bf16x16 one = aie::broadcast<bfloat16, 16>(bfloat16(1.0f));
    // the new row, e^g row + delta k, and its dot product with q
    xdna2_acc16         out = aie::zeros<accfloat, 16>();
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        xdna2_acc16 new_obj = xdna2_gemv_chain_mac3(aie::zeros<accfloat, 16>(), aie::load_v<16>(parts_row + i),
                                                    aie::load_v<16>(parts_row + XDNA_GDN_DIM + i),
                                                    aie::load_v<16>(parts_row + 2 * XDNA_GDN_DIM + i), e0, e1, e2);
        new_obj =
            xdna2_gemv_chain_mac3(new_obj, aie::load_v<16>(parts_k + i), aie::load_v<16>(parts_k + XDNA_GDN_DIM + i),
                                  aie::load_v<16>(parts_k + 2 * XDNA_GDN_DIM + i), d0, d1, d2);
        const aie::vector<float, 16> s = new_obj.template to_vector<float>();
        if (core == 0) {
            aie::store_v(state + i, s);
        } else {
            put_mcd(v16float(s));
        }
        const xdna2_bf16x16 s0 = new_obj.template to_vector<bfloat16>();
        const xdna2_bf16x16 s1 = aie::msc(new_obj, s0, one).template to_vector<bfloat16>();
        const xdna2_bf16x16 q0 = aie::load_v<16>(parts_q + i);
        out                    = aie::mac(out, s0, q0);
        out                    = aie::mac(out, s0, aie::load_v<16>(parts_q + XDNA_GDN_DIM + i));
        out                    = aie::mac(out, s1, q0);
    }
    sums[row] = aie::reduce_add(out.template to_vector<float>());
#endif
    const bool last    = row + 1 == XDNA_GDN_DIM;
    int32_t    objects = 8;
    if (core == 0) {
        xdna2_gemv_chain_counter(stage, XDNA_GDN_PART_COUNTER) = 0;
        xdna2_gemv_chain_counter(stage, XDNA_GDN_ROW_AT)       = int32_t(at);
    }
    if (last) {
#if !defined(XDNA2_CHAIN_NO_COMPUTE)
        // version 9: in a phase of linear attention, the gated norm of the head before its outputs leave
        if (params[XDNA_PARAMS_PHASE +
                   XDNA_PARAMS_PER_PHASE * unsigned(xdna2_gemv_chain_counter(stage, XDNA_PHASE_COUNTER)) +
                   XDNA_LA_ITEM] != 0) {
            xdna2_gemv_chain_gated_norm(sums, x);
        }
#else
        (void) params;
#endif
        if (core != 0) {
            for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
                put_mcd(v16float(aie::load_v<16>(sums + i)));
            }
        }
        objects = 16;
        head++;
    }
    aie::set_rounding(saved);
    return objects;
}

// 64 floats of one row, rounded to the nearest (even) as 8 blocks of bfp16, into the slots of 12 bytes of X for one
// row (9 bytes of a block, padded to a multiple of 4), from the slot group on
__attribute__((noinline)) void xdna2_gemv_chain_round_row(const float * __restrict from,
                                                          uint8_t * __restrict x,
                                                          unsigned group,
                                                          uint8_t * __restrict temp) {
    aie::accum<accfloat, XDNA_LANES> acc;
    acc.from_vector(aie::load_v<XDNA_LANES>(from));
    aie::block_vector_output_buffer_stream<bfp16ebs8, XDNA_LANES> out(reinterpret_cast<bfp16ebs8 *>(temp));
    out << acc.template to_vector<bfp16ebs8>();
    for (unsigned j = 0; j < XDNA_BLOCK; ++j) {
        uint8_t * __restrict to = x + (group + j) * 12;
        for (unsigned b = 0; b < XDNA_BLOCK_BYTES; ++b) {
            to[b] = temp[j * XDNA_BLOCK_BYTES + b];
        }
    }
}

}  // namespace

extern "C" {

#if defined(XDNA2_CHAIN_PARAMS)

void xdna2_chain_params(uint8_t * __restrict object, int32_t * __restrict params, uint8_t * __restrict stage) {
    const int32_t * __restrict from = reinterpret_cast<const int32_t *>(object);
    for (unsigned i = 0; i < XDNA_PARAMS_WORDS; i += 8) {
        aie::store_v(params + i, aie::load_v<8>(from + i));
    }
    xdna2_gemv_chain_counter(stage, XDNA_PHASE_COUNTER) = -1;
}

#elif defined(XDNA2_CHAIN_PHASE)

void xdna2_chain_phase(uint8_t * __restrict stage, int32_t * __restrict params) {
    params[XDNA_PARAMS_ENDED] = 0;
    xdna2_gemv_chain_counter(stage, XDNA_PHASE_COUNTER)++;
    xdna2_gemv_chain_counter(stage, XDNA_PROLOGUE_COUNTER) = -1;
    xdna2_gemv_chain_counter(stage, XDNA_PIECE_COUNTER)    = 0;
    xdna2_gemv_chain_counter(stage, XDNA_CARRY_COUNTER)    = 0;
    xdna2_gemv_chain_counter(stage, XDNA_OBJECT_COUNTER)   = 0;
    xdna2_gemv_chain_counter(stage, XDNA_SEGMENT_COUNTER)  = 0;
    xdna2_gemv_chain_counter(stage, XDNA_BLOCK_COUNTER)    = 0;
    xdna2_gemv_chain_float_at(stage, XDNA_SQUARES)         = 0.0f;
    xdna2_gemv_chain_counter(stage, XDNA_NORMED)           = 0;
    xdna2_gemv_chain_counter(stage, XDNA_GDN_CALL_COUNTER) = 0;
    xdna2_gemv_chain_counter(stage, XDNA_GDN_HEAD_COUNTER) = 0;
    xdna2_gemv_chain_counter(stage, XDNA_GDN_NEXT_AT)      = 0;
}

#elif defined(XDNA2_CHAIN_PROLOGUE)

void xdna2_chain_prologue(uint8_t * __restrict object,
                          uint8_t * __restrict x,
                          uint8_t * __restrict stage,
                          float * __restrict chain,
                          int32_t * __restrict params,
                          int32_t core) {
    const unsigned phase_now         = unsigned(xdna2_gemv_chain_counter(stage, XDNA_PHASE_COUNTER));
    const int32_t * __restrict phase = params + XDNA_PARAMS_PHASE + XDNA_PARAMS_PER_PHASE * phase_now;
    int32_t & index                  = xdna2_gemv_chain_counter(stage, XDNA_PROLOGUE_COUNTER);
    index++;
    const int32_t  mode     = phase[XDNA_PROLOGUE_MODE];
    const unsigned residual = unsigned(phase[XDNA_RESIDUAL_ITEM]);
    const unsigned values   = unsigned(phase[XDNA_VALUES_ITEM]);  // values of K of the core
    const unsigned at       = unsigned(index);
    if (at < residual) {
        // the residual of the stream: core 0 keeps it (320 floats at most)
        if (core == 0 && at == 0) {
            const float * __restrict from = reinterpret_cast<const float *>(object);
            for (unsigned i = 0; i < XDNA_CHAIN_H - XDNA_CHAIN_RESIDUAL; i += 16) {
                aie::store_v(chain + XDNA_CHAIN_RESIDUAL + i, aie::load_v<16>(from + i));
            }
        }
        return;
    }
    const unsigned obj_idx = at - residual;
    if (mode == 0 || mode == 3) {
        const int32_t * __restrict from = reinterpret_cast<const int32_t *>(object);
        int32_t * __restrict to = reinterpret_cast<int32_t *>(x + (obj_idx + (mode == 3 ? 1 : 0)) * XDNA_OBJECT_BYTES);
        for (unsigned i = 0; i < XDNA_OBJECT_BYTES / 32; ++i) {
            aie::store_v(to + 8 * i, aie::load_v<8>(from + 8 * i));
        }
        return;
    }
    const aie::rounding_mode saved  = aie::swap_rounding(aie::rounding_mode::conv_even);
    uint8_t * __restrict temp       = stage + XDNA_CARRY;
    const unsigned n_chunks         = (values + XDNA_CHUNK - 1) / XDNA_CHUNK;
    const float * __restrict floats = reinterpret_cast<const float *>(object);
    if (mode == 1) {
        const unsigned first_value = obj_idx * XDNA_CHUNK;
        for (unsigned i = 0; i < XDNA_CHUNK && first_value + i < values; i += XDNA_LANES) {
            xdna2_gemv_chain_round_row(floats + i, x, (first_value + i) / XDNA_BLOCK, temp);
        }
        aie::set_rounding(saved);
        return;
    }
    if (obj_idx < n_chunks) {
        const unsigned first_value   = obj_idx * XDNA_CHUNK;
        float * __restrict keep      = reinterpret_cast<float *>(x) + first_value;
        aie::accum<accfloat, 16> sum = aie::zeros<accfloat, 16>();
        for (unsigned i = 0; i < XDNA_CHUNK && first_value + i < values; i += 16) {
            const aie::vector<float, 16> h = aie::load_v<16>(floats + i);
            aie::store_v(keep + i, h);
            sum = aie::mac(sum, h, h);
        }
        xdna2_gemv_chain_float_at(stage, XDNA_SQUARES) += aie::reduce_add(sum.template to_vector<float>());
    } else {
        const unsigned first_value = (obj_idx - n_chunks) * XDNA_CHUNK;
        const float * __restrict h = reinterpret_cast<const float *>(x) + first_value;
        alignas(64) float product[XDNA_LANES];
        for (unsigned i = 0; i < XDNA_CHUNK && first_value + i < values; i += XDNA_LANES) {
            aie::store_v(product, aie::mul(aie::load_v<XDNA_LANES>(h + i), aie::load_v<XDNA_LANES>(floats + i))
                                      .template to_vector<float>());
            xdna2_gemv_chain_round_row(product, x, (first_value + i) / XDNA_BLOCK, temp);
        }
        if (obj_idx + 1 == 2 * n_chunks) {
            // the last object: the sums of squares of both cores, over the cascade from core 1 to core 0
            if (core == 1) {
                aie::vector<float, 16> send = aie::zeros<float, 16>();
                send[0]                     = xdna2_gemv_chain_float_at(stage, XDNA_SQUARES);
                put_mcd(v16float(send));
            } else {
                const aie::vector<float, 16> got = get_scd_v16float();
                float                        eps;
                float                        inverse;
                __builtin_memcpy(&eps, &phase[XDNA_EPS_ITEM], sizeof(eps));
                __builtin_memcpy(&inverse, &phase[XDNA_INVERSE_ITEM], sizeof(inverse));
                // the mean of the squares, as their sum times 1 / K from the host, in the lanes of a vector (version 8): a
                // division of scalar floats took the routines __divsf3 and __floatunsisf, 1.3 KB of the program of both cores
                const aie::vector<float, 16> sum =
                    aie::add(aie::broadcast<float, 16>(xdna2_gemv_chain_float_at(stage, XDNA_SQUARES)), got);
                const float mean                             = aie::mul(sum, inverse).template to_vector<float>()[0];
                xdna2_gemv_chain_float_at(stage, XDNA_SCALE) = aie::invsqrt(mean + eps);
                xdna2_gemv_chain_counter(stage, XDNA_NORMED) = 1;
            }
        }
    }
    aie::set_rounding(saved);
}

#elif defined(XDNA2_CHAIN_GEMV)

void xdna2_chain_gemv(uint8_t * __restrict x,
                      uint8_t * __restrict w,
                      float * __restrict sums,
                      uint8_t * __restrict stage,
                      int32_t * __restrict params,
                      int32_t in_rows,
                      int32_t format,
                      int32_t tiles,
                      int32_t blocks) {
    int32_t & next            = xdna2_gemv_chain_counter(stage, XDNA_PIECE_COUNTER);
    int32_t & carried         = xdna2_gemv_chain_counter(stage, XDNA_CARRY_COUNTER);
    int32_t & resume          = xdna2_gemv_chain_counter(stage, XDNA_OBJECT_COUNTER);
    int32_t & ended           = xdna2_gemv_chain_counter(stage, XDNA_SEGMENT_COUNTER);
    params[XDNA_PARAMS_ENDED] = 0;
    if (ended >= blocks) {
        next    = 0;
        carried = 0;
        resume  = 0;
        ended   = 0;
        return;
    }
    const unsigned           piece_bytes = xdna2_gemv_chain_piece_bytes(format);
    const unsigned           n_pieces    = unsigned(tiles) * XDNA_GROUPS_OUT;
    const unsigned           rows        = unsigned(in_rows);
    unsigned                 index       = unsigned(next);
    unsigned                 at          = unsigned(resume);
    bool                     block_ends  = false;
    // the core starts in the rounding mode floor: the decoded values are rounded to bf16 and bfp16 to the nearest
    const aie::rounding_mode saved       = aie::swap_rounding(aie::rounding_mode::conv_even);
    uint8_t * __restrict carry           = stage + (format == XDNA_FORMAT_Q8_0 ? XDNA_BASES : XDNA_CARRY);
    // One place that computes a piece, so that the code of the pieces is there once (with a second one for the piece
    // carried over, the program of core 0 did not fit in its 16 KB).
    while (!block_ends) {
        const uint8_t * piece   = w + at;  // not __restrict: it may point to the carry, written just before
        unsigned        next_at = at + piece_bytes;
        if (at == 0 && carried > 0) {
            // the piece that began in the last object: its first part is in the carry, the rest starts this object
            const unsigned rest = piece_bytes - unsigned(carried);
            xdna2_gemv_chain_copy(w, carry + carried, rest);
            piece   = carry;
            next_at = rest;
            carried = 0;
        } else if (next_at > XDNA_OBJECT_BYTES) {
            break;
        }
        xdna2_gemv_chain_piece(x, piece, sums, stage, rows, format, index);
        index++;
        at         = next_at;
        block_ends = index == n_pieces;
    }
    if (block_ends) {
        // the block is finished (core 0) or sent (core 1) before the next call goes on here, in the same object (a block
        // takes an object at least, so it cannot end at its start: at > 0)
        next   = 0;
        resume = int32_t(at);
        ended++;
        params[XDNA_PARAMS_ENDED] = 1;
    } else {
        // the object is over: a piece that does not fit goes on in the next one
        next   = int32_t(index);
        resume = 0;
        if (at < XDNA_OBJECT_BYTES) {
            carried = int32_t(XDNA_OBJECT_BYTES - at);
            xdna2_gemv_chain_copy(w + at, carry, XDNA_OBJECT_BYTES - at);
        }
    }
    aie::set_rounding(saved);
}

#elif defined(XDNA2_CHAIN_SEND)

void xdna2_chain_send(float * __restrict sums, uint8_t * __restrict stage) {
    (void) stage;
    for (unsigned i = 0; i < XDNA_GROUPS_OUT * XDNA_LANES; i += 16) {
        put_mcd(v16float(aie::load_v<16>(sums + i)));
    }
}

#elif defined(XDNA2_CHAIN_FINISH)

void xdna2_chain_finish(float * __restrict sums,
                        uint8_t * __restrict stage,
                        float * __restrict chain,
                        int32_t * __restrict params) {
    const unsigned phase_now         = unsigned(xdna2_gemv_chain_counter(stage, XDNA_PHASE_COUNTER));
    const int32_t * __restrict phase = params + XDNA_PARAMS_PHASE + XDNA_PARAMS_PER_PHASE * phase_now;
    const bool  normed               = xdna2_gemv_chain_counter(stage, XDNA_NORMED) != 0;
    const float scale                = xdna2_gemv_chain_float_at(stage, XDNA_SCALE);
    float * __restrict y             = sums;  // the block is finished where it was summed, and then emitted row by row
    xdna2_gemv_chain_counter(stage, XDNA_ROW_COUNTER) = 0;
    // the sums of core 0 and those of core 1, added, and the scale of the norm
    for (unsigned i = 0; i < XDNA_GROUPS_OUT * XDNA_LANES; i += 16) {
        aie::vector<float, 16> sum = aie::add(aie::load_v<16>(sums + i), aie::vector<float, 16>(get_scd_v16float()));
        if (normed) {
            sum = aie::mul(sum, scale).template to_vector<float>();
        }
        aie::store_v(y + i, sum);
    }
    const int32_t mode  = phase[XDNA_EPILOGUE_MODE];
    int32_t &     block = xdna2_gemv_chain_counter(stage, XDNA_BLOCK_COUNTER);
    if (mode == 0) {
        block++;
        return;
    }
    // one row: the 32 outputs of the block are row 0 of its 4 groups, y[64 g + i]
    if (mode == 1 || mode == 2) {
        const float * __restrict add = chain + (mode == 1 ? XDNA_CHAIN_RESIDUAL : XDNA_CHAIN_H) + 32 * unsigned(block);
        float * __restrict keep      = chain + XDNA_CHAIN_H + 32 * unsigned(block);
        for (unsigned g = 0; g < XDNA_GROUPS_OUT; ++g) {
            const aie::vector<float, 8> sum = aie::add(aie::load_v<8>(y + XDNA_LANES * g), aie::load_v<8>(add + 8 * g));
            aie::store_v(y + XDNA_LANES * g, sum);
            if (mode == 1) {
                aie::store_v(keep + 8 * g, sum);
            }
        }
        block++;
        return;
    }
    // SwiGLU: the blocks of segment 0 (the gate) are kept, those of segment 1 (the up) become silu(gate) * up
    if (block < phase[8]) {
        float * __restrict gate = chain + XDNA_CHAIN_GATE + 32 * unsigned(block);
        for (unsigned g = 0; g < XDNA_GROUPS_OUT; ++g) {
            aie::store_v(gate + 8 * g, aie::load_v<8>(y + XDNA_LANES * g));
        }
        block++;
        return;
    }
    const unsigned up_block           = unsigned(block) - unsigned(phase[8]);
    const float * __restrict gate_src = chain + XDNA_CHAIN_GATE + 32 * up_block;
    alignas(32) float gate_arr[32];
    alignas(32) float up_arr[32];
    for (unsigned g = 0; g < XDNA_GROUPS_OUT; ++g) {
        aie::store_v(gate_arr + 8 * g, aie::load_v<8>(gate_src + 8 * g));
        aie::store_v(up_arr + 8 * g, aie::load_v<8>(y + XDNA_LANES * g));
    }
    const aie::vector<float, 32> g         = aie::load_v<32>(gate_arr);
    const aie::vector<float, 32> minus_log = aie::mul(g, -1.4426950408889634f).template to_vector<float>();
    const aie::vector<float, 32> exp =
        aie::mul(aie::exp2<bfloat16>(minus_log), bfloat16(1.0f)).template to_vector<float>();
    const aie::vector<float, 32> den  = aie::add(exp, 1.0f);
    const aie::vector<float, 32> silu = aie::mul(g, aie::inv(den)).template to_vector<float>();
    aie::store_v(up_arr, aie::mul(silu, aie::load_v<32>(up_arr)).template to_vector<float>());
    for (unsigned g = 0; g < XDNA_GROUPS_OUT; ++g) {
        aie::store_v(y + XDNA_LANES * g, aie::load_v<8>(up_arr + 8 * g));
    }
    block++;
}

#elif defined(XDNA2_CHAIN_EMIT)

void xdna2_chain_emit(float * __restrict y, float * __restrict sums, uint8_t * __restrict stage) {
    int32_t & row = xdna2_gemv_chain_counter(stage, XDNA_ROW_COUNTER);
    // row r of the 4 groups of the block, [group][8 rows][8 outputs] in the sums, as [group][8 outputs]
    for (unsigned g = 0; g < XDNA_GROUPS_OUT; ++g) {
        aie::store_v(y + XDNA_BLOCK * g, aie::load_v<8>(sums + XDNA_LANES * g + XDNA_BLOCK * unsigned(row)));
    }
    row++;
}

#elif defined(XDNA2_CHAIN_GDN0)

void xdna2_chain_gdn0(uint8_t * __restrict w,
                      uint8_t * __restrict x,
                      float * __restrict sums,
                      uint8_t * __restrict stage,
                      int32_t * __restrict params) {
    params[XDNA_PARAMS_ENDED] = xdna2_gemv_chain_gdn_row<0>(w, x, sums, stage, params);
}

#elif defined(XDNA2_CHAIN_GDN1)

void xdna2_chain_gdn1(uint8_t * __restrict w,
                      uint8_t * __restrict x,
                      float * __restrict sums,
                      uint8_t * __restrict stage,
                      int32_t * __restrict params) {
    (void) xdna2_gemv_chain_gdn_row<1>(w, x, sums, stage, params);
}

#elif defined(XDNA2_CHAIN_GDN_EMIT)

void xdna2_chain_gdn_emit(float * __restrict y,
                          uint8_t * __restrict w,
                          float * __restrict sums,
                          uint8_t * __restrict stage) {
    int32_t &      part = xdna2_gemv_chain_counter(stage, XDNA_GDN_PART_COUNTER);
    const unsigned at   = unsigned(part);
    part                = int32_t(at + 1);
    if ((at & 4) != 0) {
        // parts 4 to 7 (the row) and 12 to 15 (the outputs) of core 1, over the cascade
        aie::store_v(y, aie::vector<float, 16>(get_scd_v16float()));
        aie::store_v(y + 16, aie::vector<float, 16>(get_scd_v16float()));
        return;
    }
    // parts 0 to 3, the row of core 0 where it was updated; 8 to 11, its outputs
    const float * __restrict from =
        at < 8 ? reinterpret_cast<const float *>(w + xdna2_gemv_chain_counter(stage, XDNA_GDN_ROW_AT)) : sums;
    const unsigned offset = 32 * (at & 3);
    aie::store_v(y, aie::load_v<16>(from + offset));
    aie::store_v(y + 16, aie::load_v<16>(from + offset + 16));
}

#elif defined(XDNA2_CHAIN_CONV)

}  // extern "C"

namespace {

// silu(x) = x / (1 + 2^(-x log2 e)) for count values of bf16 (a multiple of 32), into floats: -log2 e in two parts of
// bf16 (to some 16 bits), the exponential of bf16 precision as in the SwiGLU of xdna2_chain_finish; one place for the
// three calls of xdna2_chain_conv
__attribute__((noinline)) void xdna2_gemv_chain_silu(const bfloat16 * __restrict in,
                                                     float * __restrict out,
                                                     unsigned count) {
    for (unsigned i = 0; i < count; i += 32) {
        const aie::vector<bfloat16, 32> x   = aie::load_v<32>(in + i);
        aie::accum<accfloat, 32>        arg = aie::mul(x, bfloat16(-1.4453125f));
        arg                                 = aie::mac(arg, x, bfloat16(0.0026168823f));
        const aie::vector<float, 32> exp =
            aie::mul(aie::exp2<bfloat16>(arg.template to_vector<float>()), bfloat16(1.0f)).template to_vector<float>();
        aie::store_v(out + i,
                     aie::mul(x, xdna2_gemv_chain_to_bf16(aie::inv(aie::add(exp, 1.0f)))).template to_vector<float>());
    }
}

// x / sqrt(sum of the squares of x + eps) for the 128 floats at at, in place (build_gdn_l2_norm)
__attribute__((noinline)) void xdna2_gemv_chain_l2_norm(float * __restrict at, float eps) {
    const xdna2_bf16x16 scale = xdna2_gemv_chain_inverse_norm(at, eps);
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        aie::store_v(at + i,
                     aie::mul(xdna2_gemv_chain_to_bf16(aie::load_v<16>(at + i)), scale).template to_vector<float>());
    }
}

}  // namespace

extern "C" {

void xdna2_chain_conv(uint8_t * __restrict raw_x, int32_t * __restrict params) {
    (void) params;
    float * __restrict x             = reinterpret_cast<float *>(raw_x);
    const float * __restrict scalars = reinterpret_cast<const float *>(raw_x + XDNA_LA_TOKEN);
    const aie::rounding_mode saved   = aie::swap_rounding(aie::rounding_mode::conv_even);
#    if defined(XDNA2_CHAIN_NO_COMPUTE)
    for (unsigned i = 0; i < 4 * XDNA_GDN_DIM; i += 16) {
        put_mcd(v16float(aie::zeros<float, 16>()));
    }
#    else
    const bfloat16 * __restrict in      = reinterpret_cast<const bfloat16 *>(raw_x + XDNA_LA_INPUT);
    const bfloat16 * __restrict states  = reinterpret_cast<const bfloat16 *>(raw_x + XDNA_LA_STATES);
    const bfloat16 * __restrict weights = reinterpret_cast<const bfloat16 *>(raw_x + XDNA_LA_WEIGHTS);
    bfloat16 * __restrict sums          = reinterpret_cast<bfloat16 *>(raw_x + XDNA_LA_SUMS);
    for (unsigned c = 0; c < XDNA_LA_CHANNELS; c += 32) {
        aie::accum<accfloat, 32> acc = aie::mul(aie::load_v<32>(states + c), aie::load_v<32>(weights + c));
        acc                          = aie::mac(acc, aie::load_v<32>(states + XDNA_LA_CHANNELS + c),
                                                aie::load_v<32>(weights + XDNA_LA_CHANNELS + c));
        acc                          = aie::mac(acc, aie::load_v<32>(states + 2 * XDNA_LA_CHANNELS + c),
                                                aie::load_v<32>(weights + 2 * XDNA_LA_CHANNELS + c));
        acc = aie::mac(acc, aie::load_v<32>(in + c), aie::load_v<32>(weights + 3 * XDNA_LA_CHANNELS + c));
        aie::store_v(sums + c, acc.template to_vector<bfloat16>());
    }
    xdna2_gemv_chain_silu(sums, x + XDNA_LA_CONV, XDNA_LA_CHANNELS);
    xdna2_gemv_chain_l2_norm(x + XDNA_LA_CONV, scalars[XDNA_LA_EPS_L2]);
    xdna2_gemv_chain_l2_norm(x + XDNA_LA_CONV + XDNA_GDN_DIM, scalars[XDNA_LA_EPS_L2]);
    xdna2_gemv_chain_silu(reinterpret_cast<const bfloat16 *>(raw_x + XDNA_LA_Z), x + XDNA_LA_GATE, 2 * XDNA_GDN_DIM);
    const bfloat16 * __restrict norm = reinterpret_cast<const bfloat16 *>(raw_x + XDNA_LA_NORM);
    for (unsigned i = 0; i < 2 * XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_LA_GATE + i, aie::mul(aie::load_v<16>(norm + (i % XDNA_GDN_DIM)),
                                                    xdna2_gemv_chain_to_bf16(aie::load_v<16>(x + XDNA_LA_GATE + i)))
                                               .template to_vector<float>());
    }
    // q, k and v of head s and its gate, to core 0 over the cascade
    for (unsigned i = 0; i < 3 * XDNA_GDN_DIM; i += 16) {
        put_mcd(v16float(aie::load_v<16>(x + XDNA_LA_CONV + i)));
    }
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        put_mcd(v16float(aie::load_v<16>(x + XDNA_LA_GATE + XDNA_GDN_DIM + i)));
    }
    // the inputs of the recurrence of head s + 16: q, k and beta v
    for (unsigned i = 0; i < 2 * XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_GDN_Q + i, aie::load_v<16>(x + XDNA_LA_CONV + i));
    }
    const xdna2_bf16x16 beta = xdna2_gemv_chain_to_bf16(aie::broadcast<float, 16>(scalars[XDNA_LA_BETA]));
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_GDN_BETA_V + i,
                     aie::mul(xdna2_gemv_chain_to_bf16(aie::load_v<16>(x + XDNA_LA_CONV + 3 * XDNA_GDN_DIM + i)), beta)
                         .template to_vector<float>());
    }
#    endif
    // e^g and beta e^g, as the host gives them
    x[XDNA_GDN_DECAY]      = scalars[XDNA_LA_DECAY];
    x[XDNA_GDN_BETA_DECAY] = scalars[XDNA_LA_BETA_DECAY];
    aie::set_rounding(saved);
}

#elif defined(XDNA2_CHAIN_CONV_RECV)

void xdna2_chain_conv_recv(uint8_t * __restrict raw_x, int32_t * __restrict params) {
    (void) params;
    float * __restrict x             = reinterpret_cast<float *>(raw_x);
    const float * __restrict scalars = reinterpret_cast<const float *>(raw_x + XDNA_LA_TOKEN);
    const aie::rounding_mode saved   = aie::swap_rounding(aie::rounding_mode::conv_even);
    // q, k and v of the head of this core (s) from core 1, where the recurrence reads them, and its gate
    for (unsigned i = 0; i < 3 * XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_GDN_Q + i, aie::vector<float, 16>(get_scd_v16float()));
    }
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_LA_GATE + i, aie::vector<float, 16>(get_scd_v16float()));
    }
#    if !defined(XDNA2_CHAIN_NO_COMPUTE)
    const xdna2_bf16x16 beta = xdna2_gemv_chain_to_bf16(aie::broadcast<float, 16>(scalars[XDNA_LA_BETA]));
    for (unsigned i = 0; i < XDNA_GDN_DIM; i += 16) {
        aie::store_v(x + XDNA_GDN_BETA_V + i,
                     aie::mul(xdna2_gemv_chain_to_bf16(aie::load_v<16>(x + XDNA_GDN_BETA_V + i)), beta)
                         .template to_vector<float>());
    }
#    endif
    // e^g and beta e^g, as the host gives them
    x[XDNA_GDN_DECAY]      = scalars[XDNA_LA_DECAY];
    x[XDNA_GDN_BETA_DECAY] = scalars[XDNA_LA_BETA_DECAY];
    aie::set_rounding(saved);
}

#endif

}  // extern "C"

// AIE2P mixture-of-experts kernel (xdna2-moe 1, see overlays/designs/moe_experts.py).
// Multiplies chunks of 1..24 rows (1..3 row groups) by routed expert weights in bfp16, Q4_K, Q5_K, Q6_K, Q8_0, or Q5_1, with optional in-core SwiGLU fusion across gate and up segments.

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {

constexpr unsigned XDNA_BLOCK        = 8;
constexpr unsigned XDNA_BLOCK_BYTES  = 9;
constexpr unsigned XDNA_LANES        = XDNA_BLOCK * XDNA_BLOCK;
constexpr unsigned XDNA_GROUP_BYTES  = XDNA_BLOCK * XDNA_BLOCK_BYTES;  // 72
constexpr unsigned XDNA_GROUPS_OUT   = 4;                              // groups of 8 outputs of a block (32 outputs)
constexpr unsigned XDNA_OBJECT_BYTES = 4608;                           // bytes of a half-object of a core
constexpr unsigned XDNA_TILE_GROUPS  = 32;                             // groups of 8 values of K in a tile of 256
constexpr unsigned XDNA_TILE_BYTES_X = XDNA_TILE_GROUPS * XDNA_GROUP_BYTES;  // 2304 bytes per row group and tile of K
constexpr unsigned XDNA_SUMS_PER_ROW_GROUP  = XDNA_GROUPS_OUT * XDNA_LANES;  // 256 floats per group of 8 rows
constexpr unsigned XDNA_MAX_ROW_GROUPS      = 3;
constexpr unsigned XDNA_MAX_ROWS            = XDNA_MAX_ROW_GROUPS * XDNA_BLOCK;  // 24 rows per chunk at most
constexpr unsigned XDNA_TABLE_OFFSET_X      = 6 * XDNA_OBJECT_BYTES;  // 7th object slot of x holds the chunk table
constexpr unsigned XDNA_PARAMS_HEADER_BYTES = 64;                     // 16 int32 parameters at the start of object 0
constexpr unsigned XDNA_TABLE_BYTES = XDNA_OBJECT_BYTES - XDNA_PARAMS_HEADER_BYTES;  // 4544 bytes = 1136 uint32 entries

// Offsets inside stage (5952 bytes: 64B counters, 2048B factors, 2048B bases, 1792B carry)
constexpr unsigned XDNA_PIECE_COUNTER    = 0;
constexpr unsigned XDNA_CARRY_COUNTER    = 4;
constexpr unsigned XDNA_OBJECT_COUNTER   = 8;
constexpr unsigned XDNA_SEGMENT_COUNTER  = 12;
constexpr unsigned XDNA_CHUNK_COUNTER    = 16;
constexpr unsigned XDNA_X_OBJECT_COUNTER = 20;
constexpr unsigned XDNA_ROWS_NOW         = 24;
constexpr unsigned XDNA_ROW_GROUPS_NOW   = 28;
constexpr unsigned XDNA_BLOCK_COUNTER    = 32;
constexpr unsigned XDNA_ROW_COUNTER      = 36;
constexpr unsigned XDNA_EMIT_FROM_CHAIN  = 40;
constexpr unsigned XDNA_FACTORS          = 64;
constexpr unsigned XDNA_BASES            = XDNA_FACTORS + 16 * XDNA_LANES * 2;
constexpr unsigned XDNA_CARRY            = XDNA_BASES + 8 * XDNA_LANES * 4;
constexpr unsigned XDNA_CARRY_BYTES      = 1792;

// Parameter indices (16 int32 words in object 0)
constexpr unsigned XDNA_PARAM_CHUNKS      = 0;
constexpr unsigned XDNA_PARAM_TILES       = 1;
constexpr unsigned XDNA_PARAM_SWIGLU      = 2;
constexpr unsigned XDNA_PARAM_BLOCKS0     = 3;
constexpr unsigned XDNA_PARAM_OBJECTS0    = 4;
constexpr unsigned XDNA_PARAM_FORMAT0     = 5;
constexpr unsigned XDNA_PARAM_BLOCKS1     = 6;
constexpr unsigned XDNA_PARAM_OBJECTS1    = 7;
constexpr unsigned XDNA_PARAM_FORMAT1     = 8;
constexpr unsigned XDNA_PARAM_TAIL_GROUPS = 9;
constexpr unsigned XDNA_PARAM_TAIL_SUBS   = 10;
constexpr unsigned XDNA_PARAM_OBJECTS_X   = 12;
constexpr unsigned XDNA_PARAM_ENDED       = 13;
constexpr unsigned XDNA_PARAM_EMIT_ROWS   = 14;
constexpr unsigned XDNA_PARAMS_WORDS      = 16;

// Weight formats and piece sizes
constexpr int32_t  XDNA_FORMAT_BFP16 = 0;
constexpr int32_t  XDNA_FORMAT_Q4_K  = 1;
constexpr int32_t  XDNA_FORMAT_Q5_K  = 2;
constexpr int32_t  XDNA_FORMAT_Q6_K  = 3;
constexpr int32_t  XDNA_FORMAT_Q8_0  = 4;
constexpr int32_t  XDNA_FORMAT_Q5_1  = 5;
constexpr unsigned XDNA_PIECE_BFP16  = 2304;
constexpr unsigned XDNA_PIECE_Q4_K   = 1152;
constexpr unsigned XDNA_PIECE_Q5_K   = 1408;
constexpr unsigned XDNA_PIECE_Q6_K   = 1696;
constexpr unsigned XDNA_PIECE_Q8_0   = 2176;
constexpr unsigned XDNA_PIECE_Q5_1   = 1536;

constexpr unsigned XDNA_SCALES_K    = 32;
constexpr unsigned XDNA_VALUES_K    = 128;
constexpr unsigned XDNA_FIFTH_Q5_K  = 1152;
constexpr unsigned XDNA_FIFTH_Q5_1  = 1280;
constexpr unsigned XDNA_SCALES_Q6_K = 32;
constexpr unsigned XDNA_VALUES_Q6_K = 160;
constexpr unsigned XDNA_TOP_Q6_K    = 1184;
constexpr unsigned XDNA_VALUES_Q8_0 = 128;

static_assert(XDNA_OBJECT_BYTES % 32 == 0 && XDNA_TABLE_BYTES % 32 == 0 && XDNA_PIECE_Q8_0 % 32 == 0 &&
                  XDNA_PIECE_Q5_1 % 32 == 0,
              "aligned to 32 bytes");
static_assert(XDNA_CARRY_BYTES >= XDNA_PIECE_Q6_K && XDNA_CARRY_BYTES >= XDNA_PIECE_Q5_1 &&
                  XDNA_BASES + XDNA_PIECE_Q8_0 <= XDNA_CARRY + XDNA_CARRY_BYTES,
              "the carry holds a piece");

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_groups = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;

inline int32_t & xdna2_moe_counter(uint8_t * stage, unsigned offset) {
    return *reinterpret_cast<int32_t *>(stage + offset);
}

inline unsigned xdna2_moe_piece_bytes(int32_t format, unsigned subs) {
    if (format == XDNA_FORMAT_Q8_0) {
        return (subs >> 1) * 32 + subs * 256;
    }
    if (format == XDNA_FORMAT_Q5_1) {
        return (subs >> 1) * 64 + subs * 160;
    }
    return format == XDNA_FORMAT_Q4_K ? XDNA_PIECE_Q4_K :
           format == XDNA_FORMAT_Q5_K ? XDNA_PIECE_Q5_K :
           format == XDNA_FORMAT_Q6_K ? XDNA_PIECE_Q6_K :
                                        XDNA_PIECE_BFP16;
}

inline void xdna2_moe_copy(const uint8_t * __restrict from, uint8_t * __restrict to, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += 32) {
        aie::store_v(to + i, aie::load_v<32>(from + i));
    }
}

inline xdna2_sums xdna2_moe_load_sums(const float * __restrict sums, bool first) {
    xdna2_sums sum;
    if (first) {
        sum = aie::zeros<accfloat, XDNA_LANES>();
    } else {
        sum.from_vector(aie::load_v<XDNA_LANES>(sums));
    }
    return sum;
}

template <unsigned row_groups>
inline void xdna2_moe_run_bfp16(const uint8_t * __restrict piece,
                                const uint8_t * __restrict tile_x,
                                float * __restrict sums,
                                bool first) {
    xdna2_groups stream_w(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(piece)));
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(tile_x)));
    xdna2_sums   sum0 = xdna2_moe_load_sums(sums, first);
    xdna2_sums   sum1 = row_groups >= 2 ? xdna2_moe_load_sums(sums + XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   sum2 = row_groups >= 3 ? xdna2_moe_load_sums(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
#pragma clang loop unroll_count(4)
    for (unsigned group = 0; group < XDNA_TILE_GROUPS; ++group) {
        const auto w = stream_w.pop();
        sum0         = mac_8x8_8x8T(stream_x.pop(), w, sum0);
        if constexpr (row_groups >= 2) {
            sum1 = mac_8x8_8x8T(stream_x.pop(), w, sum1);
        }
        if constexpr (row_groups >= 3) {
            sum2 = mac_8x8_8x8T(stream_x.pop(), w, sum2);
        }
    }
    aie::store_v(sums, sum0.template to_vector<float>());
    if constexpr (row_groups >= 2) {
        aie::store_v(sums + XDNA_SUMS_PER_ROW_GROUP, sum1.template to_vector<float>());
    }
    if constexpr (row_groups >= 3) {
        aie::store_v(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, sum2.template to_vector<float>());
    }
}

template <typename T> inline aie::vector<T, 64> xdna2_moe_repeat8(const aie::vector<T, 64> & values) {
    const auto [two, two_high]     = aie::interleave_zip(values, values, 1);
    const auto [four, four_high]   = aie::interleave_zip(two, two, 2);
    const auto [eight, eight_high] = aie::interleave_zip(four, four, 4);
    (void) two_high;
    (void) four_high;
    (void) eight_high;
    return eight;
}

inline aie::vector<bfloat16, 64> xdna2_moe_plus128(const aie::vector<uint8, 64> & q) {
    const aie::vector<uint8, 64> v43 = aie::broadcast<uint8, 64>(uint8(0x43));
    const auto [low, high]           = aie::interleave_zip(q, v43, 1);
    return aie::concat(low, high).template cast_to<bfloat16>();
}

inline aie::vector<bfloat16, 64> xdna2_moe_repeat8_from16(const aie::vector<uint16, 32> & pair) {
    const auto [v2, v2High] = aie::interleave_zip(pair, pair, 1);
    const auto [v4, v4High] = aie::interleave_zip(v2, v2, 2);
    const auto [v8, v8High] = aie::interleave_zip(v4, v4, 4);
    (void) v2High;
    (void) v4High;
    return aie::concat(v8, v8High).template cast_to<bfloat16>();
}

inline aie::vector<bfloat16, 64> xdna2_moe_eight_times(const uint8_t * __restrict from) {
    return xdna2_moe_repeat8_from16(
        aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(from)), aie::zeros<uint16, 16>()));
}

void xdna2_moe_prepare_k(const uint8_t * __restrict piece, uint8_t * __restrict stage, bool fifth) {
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
    const aie::vector<bfloat16, 64> d_hi   = xdna2_moe_repeat8_from16(hi_all);
    const aie::vector<bfloat16, 64> dm_hi  = xdna2_moe_repeat8_from16(aie::shuffle_down(hi_all, 8));
    const aie::vector<bfloat16, 64> d_lo =
        aie::msc(aie::mul(xdna2_moe_repeat8_from16(lp_all), one), xdna2_moe_repeat8_from16(lb_all), one)
            .template to_vector<bfloat16>();
    const aie::vector<bfloat16, 64> dm_lo =
        aie::msc(aie::mul(xdna2_moe_repeat8_from16(aie::shuffle_down(lp_all, 8)), one),
                 xdna2_moe_repeat8_from16(aie::shuffle_down(lb_all, 8)), one)
            .template to_vector<bfloat16>();

    bfloat16 * __restrict factors = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    float * __restrict bases      = reinterpret_cast<float *>(stage + XDNA_BASES);
    for (unsigned sub = 0; sub < 8; ++sub) {
        const aie::vector<bfloat16, 64> scale =
            xdna2_moe_plus128(xdna2_moe_repeat8(aie::shuffle_down(scales, sub * 8)));
        const aie::vector<bfloat16, 64> minimum =
            xdna2_moe_plus128(xdna2_moe_repeat8(aie::shuffle_down(mins, sub * 8)));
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

template <unsigned row_groups>
inline void xdna2_moe_run_k(const uint8_t * __restrict values,
                            const uint8_t * __restrict in_fifth,
                            const uint8_t * __restrict tile_x,
                            float * __restrict sums,
                            const bfloat16 * __restrict factors,
                            const float * __restrict bases,
                            unsigned subs,
                            bool     first) {
    const aie::vector<uint8, 64> v16  = aie::broadcast<uint8, 64>(uint8(16));
    xdna2_sums                   sum0 = xdna2_moe_load_sums(sums, first);
    xdna2_sums                   sum1 = row_groups >= 2 ? xdna2_moe_load_sums(sums + XDNA_SUMS_PER_ROW_GROUP, first) :
                                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   sum2 = row_groups >= 3 ? xdna2_moe_load_sums(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(tile_x)));
    for (unsigned sub = 0; sub < subs; ++sub) {
        const aie::vector<bfloat16, 64> factor = aie::load_v<XDNA_LANES>(factors + sub * XDNA_LANES);
        xdna2_sums                      base;
        base.from_vector(aie::load_v<XDNA_LANES>(bases + sub * XDNA_LANES));
        if (in_fifth == nullptr) {
#pragma clang loop unroll(full)
            for (unsigned group = 0; group < 4; ++group) {
                const aie::vector<uint8, 64> q =
                    aie::load_v<64>(reinterpret_cast<const uint4 *>(values + (sub * 4 + group) * 32)).unpack();
                const auto w = aie::mac(base, xdna2_moe_plus128(q), factor).template to_vector<bfp16ebs8>();
                sum0         = mac_8x8_8x8T(stream_x.pop(), w, sum0);
                if constexpr (row_groups >= 2) {
                    sum1 = mac_8x8_8x8T(stream_x.pop(), w, sum1);
                }
                if constexpr (row_groups >= 3) {
                    sum2 = mac_8x8_8x8T(stream_x.pop(), w, sum2);
                }
            }
        } else {
            const uint32_t * __restrict fifth = reinterpret_cast<const uint32_t *>(in_fifth + sub * 32);
#pragma clang loop unroll(full)
            for (unsigned group = 0; group < 4; ++group) {
                const aie::vector<uint8, 64> low =
                    aie::load_v<64>(reinterpret_cast<const uint4 *>(values + (sub * 4 + group) * 32)).unpack();
                const aie::mask<64>          five = aie::mask<64>::from_uint32(fifth[2 * group], fifth[2 * group + 1]);
                const aie::vector<uint8, 64> q    = aie::select(low, aie::bit_or(low, v16), five);
                const auto w = aie::mac(base, xdna2_moe_plus128(q), factor).template to_vector<bfp16ebs8>();
                sum0         = mac_8x8_8x8T(stream_x.pop(), w, sum0);
                if constexpr (row_groups >= 2) {
                    sum1 = mac_8x8_8x8T(stream_x.pop(), w, sum1);
                }
                if constexpr (row_groups >= 3) {
                    sum2 = mac_8x8_8x8T(stream_x.pop(), w, sum2);
                }
            }
        }
    }
    aie::store_v(sums, sum0.template to_vector<float>());
    if constexpr (row_groups >= 2) {
        aie::store_v(sums + XDNA_SUMS_PER_ROW_GROUP, sum1.template to_vector<float>());
    }
    if constexpr (row_groups >= 3) {
        aie::store_v(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, sum2.template to_vector<float>());
    }
}

void xdna2_moe_prepare_q6_k(const uint8_t * __restrict piece, uint8_t * __restrict stage) {
    const aie::vector<bfloat16, 64> v128     = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> v256     = aie::broadcast<bfloat16, 64>(bfloat16(256.0f));
    const aie::vector<uint8, 64>    low7     = aie::broadcast<uint8, 64>(uint8(0x7f));
    const aie::vector<uint16, 16>   d8       = aie::load_v<16>(reinterpret_cast<const uint16 *>(piece));
    const aie::vector<uint16, 16>   d8_twice = aie::concat(d8.extract<8>(0), d8.extract<8>(0));
    const aie::vector<uint16, 32>   d32      = aie::concat(d8_twice, d8_twice);
    const aie::vector<bfloat16, 64> d        = aie::concat(d32, d32).template cast_to<bfloat16>();
    bfloat16 * __restrict factors            = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    for (unsigned half = 0; half < 2; ++half) {
        const aie::vector<uint8, 64>    scales = aie::concat(aie::load_v<32>(piece + XDNA_SCALES_Q6_K + half * 64),
                                                             aie::load_v<32>(piece + XDNA_SCALES_Q6_K + half * 64 + 32));
        const aie::vector<bfloat16, 64> c      = aie::select(v128, v256, aie::ge(scales, uint8(128)));
        const aie::vector<bfloat16, 64> all =
            aie::msc(aie::mul(d, xdna2_moe_plus128(aie::bit_and(scales, low7))), d, c).template to_vector<bfloat16>();
        for (unsigned sub = 0; sub < 8; ++sub) {
            aie::store_v(factors + (half * 8 + sub) * XDNA_LANES, xdna2_moe_repeat8(aie::shuffle_down(all, sub * 8)));
        }
    }
}

template <unsigned row_groups>
inline void xdna2_moe_run_q6_k(const uint8_t * __restrict piece,
                               const uint8_t * __restrict tile_x,
                               float * __restrict sums,
                               const bfloat16 * __restrict factors,
                               bool first) {
    const aie::vector<bfloat16, 64> minus160 = aie::broadcast<bfloat16, 64>(bfloat16(-160.0f));
    const aie::vector<uint8, 64>    low2     = aie::broadcast<uint8, 64>(uint8(3));
    xdna2_sums                      sum0     = xdna2_moe_load_sums(sums, first);
    xdna2_sums   sum1 = row_groups >= 2 ? xdna2_moe_load_sums(sums + XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   sum2 = row_groups >= 3 ? xdna2_moe_load_sums(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(tile_x)));
    for (unsigned sub = 0; sub < 16; ++sub) {
        const aie::vector<bfloat16, 64> factor = aie::load_v<XDNA_LANES>(factors + sub * XDNA_LANES);
        const xdna2_sums                base   = aie::mul(factor, minus160);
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
            const auto w = aie::mac(base, xdna2_moe_plus128(q), factor).template to_vector<bfp16ebs8>();
            sum0         = mac_8x8_8x8T(stream_x.pop(), w, sum0);
            if constexpr (row_groups >= 2) {
                sum1 = mac_8x8_8x8T(stream_x.pop(), w, sum1);
            }
            if constexpr (row_groups >= 3) {
                sum2 = mac_8x8_8x8T(stream_x.pop(), w, sum2);
            }
        }
    }
    aie::store_v(sums, sum0.template to_vector<float>());
    if constexpr (row_groups >= 2) {
        aie::store_v(sums + XDNA_SUMS_PER_ROW_GROUP, sum1.template to_vector<float>());
    }
    if constexpr (row_groups >= 3) {
        aie::store_v(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, sum2.template to_vector<float>());
    }
}

template <unsigned row_groups>
inline void xdna2_moe_run_q8_0(const uint8_t * __restrict piece,
                               const uint8_t * __restrict tile_x,
                               float * __restrict sums,
                               unsigned pairs,
                               bool     first) {
    const aie::vector<bfloat16, 64> v128 = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> v256 = aie::broadcast<bfloat16, 64>(bfloat16(256.0f));
    const aie::vector<uint8, 64>    low7 = aie::broadcast<uint8, 64>(uint8(0x7f));
    const uint8_t * __restrict values    = piece + pairs * 32;
    xdna2_sums   sum0                    = xdna2_moe_load_sums(sums, first);
    xdna2_sums   sum1 = row_groups >= 2 ? xdna2_moe_load_sums(sums + XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   sum2 = row_groups >= 3 ? xdna2_moe_load_sums(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, first) :
                                          aie::zeros<accfloat, XDNA_LANES>();
    xdna2_groups stream_x(reinterpret_cast<bfp16ebs8 *>(const_cast<uint8_t *>(tile_x)));
    for (unsigned pair = 0; pair < pairs; ++pair) {
        const aie::vector<uint16, 32> pair_d =
            aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(piece + pair * 32)), aie::zeros<uint16, 16>());
        for (unsigned half = 0; half < 2; ++half) {
            const aie::vector<bfloat16, 64> factor =
                xdna2_moe_repeat8_from16(half == 0 ? pair_d : aie::shuffle_down(pair_d, 8));
            const unsigned sub = pair * 2 + half;
#pragma clang loop unroll(full)
            for (unsigned group = 0; group < 4; ++group) {
                const uint8_t * __restrict at     = values + (sub * 4 + group) * 64;
                const aie::vector<uint8, 64>    u = aie::concat(aie::load_v<32>(at), aie::load_v<32>(at + 32));
                const aie::vector<bfloat16, 64> c = aie::select(v128, v256, aie::ge(u, uint8(128)));
                const auto w = aie::msc(aie::mul(xdna2_moe_plus128(aie::bit_and(u, low7)), factor), c, factor)
                                   .template to_vector<bfp16ebs8>();
                sum0 = mac_8x8_8x8T(stream_x.pop(), w, sum0);
                if constexpr (row_groups >= 2) {
                    sum1 = mac_8x8_8x8T(stream_x.pop(), w, sum1);
                }
                if constexpr (row_groups >= 3) {
                    sum2 = mac_8x8_8x8T(stream_x.pop(), w, sum2);
                }
            }
        }
    }
    aie::store_v(sums, sum0.template to_vector<float>());
    if constexpr (row_groups >= 2) {
        aie::store_v(sums + XDNA_SUMS_PER_ROW_GROUP, sum1.template to_vector<float>());
    }
    if constexpr (row_groups >= 3) {
        aie::store_v(sums + 2 * XDNA_SUMS_PER_ROW_GROUP, sum2.template to_vector<float>());
    }
}

__attribute__((noinline)) void xdna2_moe_prepare_q5_1(const uint8_t * __restrict piece,
                                                      uint8_t * __restrict stage,
                                                      unsigned pairs) {
    const aie::vector<bfloat16, 64> minus128 = aie::broadcast<bfloat16, 64>(bfloat16(-128.0f));
    const aie::vector<bfloat16, 64> one      = aie::broadcast<bfloat16, 64>(bfloat16(1.0f));
    bfloat16 * __restrict factors            = reinterpret_cast<bfloat16 *>(stage + XDNA_FACTORS);
    float * __restrict bases                 = reinterpret_cast<float *>(stage + XDNA_BASES);
    const unsigned mins_off                  = pairs * 32;
    for (unsigned pair = 0; pair < pairs; ++pair) {
        const aie::vector<uint16, 32> pair_d =
            aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(piece + pair * 32)), aie::zeros<uint16, 16>());
        const aie::vector<uint16, 32> pair_m = aie::concat(
            aie::load_v<16>(reinterpret_cast<const uint16 *>(piece + mins_off + pair * 32)), aie::zeros<uint16, 16>());
        for (unsigned half = 0; half < 2; ++half) {
            const aie::vector<bfloat16, 64> factor =
                xdna2_moe_repeat8_from16(half == 0 ? pair_d : aie::shuffle_down(pair_d, 8));
            const aie::vector<bfloat16, 64> min =
                xdna2_moe_repeat8_from16(half == 0 ? pair_m : aie::shuffle_down(pair_m, 8));
            const xdna2_sums base = aie::mac(aie::mul(min, one), factor, minus128);
            const unsigned   sub  = pair * 2 + half;
            aie::store_v(factors + sub * XDNA_LANES, factor);
            aie::store_v(bases + sub * XDNA_LANES, base.template to_vector<float>());
        }
    }
}

__attribute__((noinline)) void xdna2_moe_piece(const uint8_t * __restrict x,
                                               const uint8_t * __restrict piece,
                                               float * __restrict in_sums,
                                               uint8_t * __restrict stage,
                                               unsigned row_groups,
                                               unsigned groups_out,
                                               unsigned subs,
                                               int32_t  format,
                                               unsigned index) {
#if defined(XDNA2_MOE_NO_COMPUTE)
    (void) x;
    (void) piece;
    (void) in_sums;
    (void) stage;
    (void) row_groups;
    (void) groups_out;
    (void) subs;
    (void) format;
    (void) index;
    return;
#endif
    unsigned tile  = 0;
    unsigned group = index;
    if (groups_out == XDNA_GROUPS_OUT) {
        tile  = index >> 2;
        group = index & 3u;
    } else {
        while (group >= groups_out) {
            group -= groups_out;
            ++tile;
        }
    }
    const uint8_t * __restrict tile_x   = x + tile * row_groups * XDNA_TILE_BYTES_X;
    float * __restrict sums             = in_sums + group * XDNA_LANES;
    const bool first                    = tile == 0;
    const bfloat16 * __restrict factors = reinterpret_cast<const bfloat16 *>(stage + XDNA_FACTORS);
    const float * __restrict bases      = reinterpret_cast<const float *>(stage + XDNA_BASES);

    if (format == XDNA_FORMAT_Q6_K) {
        xdna2_moe_prepare_q6_k(piece, stage);
        if (row_groups == 1) {
            xdna2_moe_run_q6_k<1>(piece, tile_x, sums, factors, first);
        } else if (row_groups == 2) {
            xdna2_moe_run_q6_k<2>(piece, tile_x, sums, factors, first);
        } else {
            xdna2_moe_run_q6_k<3>(piece, tile_x, sums, factors, first);
        }
    } else if (format == XDNA_FORMAT_Q8_0) {
        const unsigned pairs = subs >> 1;
        if (row_groups == 1) {
            xdna2_moe_run_q8_0<1>(piece, tile_x, sums, pairs, first);
        } else if (row_groups == 2) {
            xdna2_moe_run_q8_0<2>(piece, tile_x, sums, pairs, first);
        } else {
            xdna2_moe_run_q8_0<3>(piece, tile_x, sums, pairs, first);
        }
    } else if (format == XDNA_FORMAT_Q4_K || format == XDNA_FORMAT_Q5_K || format == XDNA_FORMAT_Q5_1) {
        const unsigned pairs              = subs >> 1;
        const uint8_t * __restrict values = format == XDNA_FORMAT_Q5_1 ? piece + pairs * 64 : piece + XDNA_VALUES_K;
        const uint8_t * __restrict fifth  = format == XDNA_FORMAT_Q5_1 ? piece + pairs * 64 + subs * 128 :
                                            format == XDNA_FORMAT_Q5_K ? piece + XDNA_FIFTH_Q5_K :
                                                                         nullptr;
        if (format == XDNA_FORMAT_Q5_1) {
            xdna2_moe_prepare_q5_1(piece, stage, pairs);
        } else {
            xdna2_moe_prepare_k(piece, stage, format == XDNA_FORMAT_Q5_K);
        }
        if (row_groups == 1) {
            xdna2_moe_run_k<1>(values, fifth, tile_x, sums, factors, bases, subs, first);
        } else if (row_groups == 2) {
            xdna2_moe_run_k<2>(values, fifth, tile_x, sums, factors, bases, subs, first);
        } else {
            xdna2_moe_run_k<3>(values, fifth, tile_x, sums, factors, bases, subs, first);
        }
    } else {
        if (row_groups == 1) {
            xdna2_moe_run_bfp16<1>(piece, tile_x, sums, first);
        } else if (row_groups == 2) {
            xdna2_moe_run_bfp16<2>(piece, tile_x, sums, first);
        } else {
            xdna2_moe_run_bfp16<3>(piece, tile_x, sums, first);
        }
    }
}

}  // namespace

extern "C" {

#if defined(XDNA2_MOE_PARAMS)

void xdna2_moe_params(uint8_t * __restrict object,
                      int32_t * __restrict params,
                      uint8_t * __restrict x,
                      uint8_t * __restrict stage) {
    const int32_t * __restrict from = reinterpret_cast<const int32_t *>(object);
    for (unsigned i = 0; i < XDNA_PARAMS_WORDS; i += 8) {
        aie::store_v(params + i, aie::load_v<8>(from + i));
    }
    xdna2_moe_copy(object + XDNA_PARAMS_HEADER_BYTES, x + XDNA_TABLE_OFFSET_X, XDNA_TABLE_BYTES);
    xdna2_moe_counter(stage, XDNA_CHUNK_COUNTER) = 0;
}

#elif defined(XDNA2_MOE_CHUNK)

void xdna2_moe_chunk(uint8_t * __restrict x, uint8_t * __restrict stage, int32_t * __restrict params) {
    int32_t &      chunk = xdna2_moe_counter(stage, XDNA_CHUNK_COUNTER);
    const uint32_t entry = reinterpret_cast<const uint32_t *>(x + XDNA_TABLE_OFFSET_X)[unsigned(chunk)];
    chunk++;
    const unsigned rows                             = entry & 0xffffu;
    const unsigned objects_x                        = entry >> 16;
    params[XDNA_PARAM_OBJECTS_X]                    = int32_t(objects_x);
    params[XDNA_PARAM_ENDED]                        = 0;
    params[XDNA_PARAM_EMIT_ROWS]                    = 0;
    xdna2_moe_counter(stage, XDNA_ROWS_NOW)         = int32_t(rows);
    xdna2_moe_counter(stage, XDNA_ROW_GROUPS_NOW)   = int32_t((rows + XDNA_BLOCK - 1) / XDNA_BLOCK);
    xdna2_moe_counter(stage, XDNA_X_OBJECT_COUNTER) = 0;
    xdna2_moe_counter(stage, XDNA_PIECE_COUNTER)    = 0;
    xdna2_moe_counter(stage, XDNA_CARRY_COUNTER)    = 0;
    xdna2_moe_counter(stage, XDNA_OBJECT_COUNTER)   = 0;
    xdna2_moe_counter(stage, XDNA_SEGMENT_COUNTER)  = 0;
    xdna2_moe_counter(stage, XDNA_BLOCK_COUNTER)    = 0;
}

#elif defined(XDNA2_MOE_X)

void xdna2_moe_x(uint8_t * __restrict object, uint8_t * __restrict x, uint8_t * __restrict stage) {
    int32_t & index = xdna2_moe_counter(stage, XDNA_X_OBJECT_COUNTER);
    xdna2_moe_copy(object, x + unsigned(index) * XDNA_OBJECT_BYTES, XDNA_OBJECT_BYTES);
    index++;
}

#elif defined(XDNA2_MOE_GEMV)

void xdna2_moe_gemv(uint8_t * __restrict x,
                    uint8_t * __restrict w,
                    float * __restrict sums,
                    uint8_t * __restrict stage,
                    int32_t * __restrict params,
                    int32_t format,
                    int32_t tiles,
                    int32_t blocks) {
    int32_t & next           = xdna2_moe_counter(stage, XDNA_PIECE_COUNTER);
    int32_t & carried        = xdna2_moe_counter(stage, XDNA_CARRY_COUNTER);
    int32_t & resume         = xdna2_moe_counter(stage, XDNA_OBJECT_COUNTER);
    int32_t & ended          = xdna2_moe_counter(stage, XDNA_SEGMENT_COUNTER);
    params[XDNA_PARAM_ENDED] = 0;
    if (ended >= blocks) {
        next    = 0;
        carried = 0;
        resume  = 0;
        ended   = 0;
        return;
    }
    const unsigned tail_raw = unsigned(params[XDNA_PARAM_TAIL_GROUPS]);
    const unsigned groups_now =
        (ended + 1 == blocks && tail_raw >= 1 && tail_raw <= XDNA_GROUPS_OUT) ? tail_raw : XDNA_GROUPS_OUT;
    const unsigned n_pieces         = unsigned(tiles) * groups_now;
    const unsigned tail_subs_raw    = unsigned(params[XDNA_PARAM_TAIL_SUBS]);
    const unsigned tail_subs        = (tail_subs_raw >= 2 && tail_subs_raw <= 8 && (tail_subs_raw & 1u) == 0 &&
                                (format == XDNA_FORMAT_Q8_0 || format == XDNA_FORMAT_Q5_1)) ?
                                          tail_subs_raw :
                                          8u;
    const unsigned tail_piece_start = unsigned(tiles - 1) * groups_now;
    const unsigned row_groups       = unsigned(xdna2_moe_counter(stage, XDNA_ROW_GROUPS_NOW));
    unsigned       index            = unsigned(next);
    unsigned       at               = unsigned(resume);
    if (index == 0 && carried == 0 && groups_now < XDNA_GROUPS_OUT) {
        for (unsigned i = 0; i < XDNA_MAX_ROW_GROUPS * XDNA_SUMS_PER_ROW_GROUP; i += 16) {
            aie::store_v(sums + i, aie::zeros<float, 16>());
        }
    }
    bool                     block_ends = false;
    const aie::rounding_mode saved      = aie::swap_rounding(aie::rounding_mode::conv_even);
    uint8_t * __restrict carry          = stage + (format == XDNA_FORMAT_Q8_0 ? XDNA_BASES : XDNA_CARRY);
    while (!block_ends) {
        const unsigned  subs_now    = index >= tail_piece_start ? tail_subs : 8u;
        const unsigned  piece_bytes = xdna2_moe_piece_bytes(format, subs_now);
        const uint8_t * piece       = w + at;
        unsigned        next_at     = at + piece_bytes;
        if (at == 0 && carried > 0) {
            const unsigned rest = piece_bytes - unsigned(carried);
            xdna2_moe_copy(w, carry + carried, rest);
            piece   = carry;
            next_at = rest;
            carried = 0;
        } else if (next_at > XDNA_OBJECT_BYTES) {
            break;
        }
        xdna2_moe_piece(x, piece, sums, stage, row_groups, groups_now, subs_now, format, index);
        index++;
        at         = next_at;
        block_ends = index == n_pieces;
    }
    if (block_ends) {
        next   = 0;
        resume = int32_t(at);
        ended++;
        params[XDNA_PARAM_ENDED] = 1;
    } else {
        next   = int32_t(index);
        resume = 0;
        if (at < XDNA_OBJECT_BYTES) {
            carried = int32_t(XDNA_OBJECT_BYTES - at);
            xdna2_moe_copy(w + at, carry, XDNA_OBJECT_BYTES - at);
        }
    }
    aie::set_rounding(saved);
}

#elif defined(XDNA2_MOE_SEND)

void xdna2_moe_send(float * __restrict sums, uint8_t * __restrict stage) {
    const unsigned floats = unsigned(xdna2_moe_counter(stage, XDNA_ROW_GROUPS_NOW)) * XDNA_SUMS_PER_ROW_GROUP;
    for (unsigned i = 0; i < floats; i += 16) {
        put_mcd(v16float(aie::load_v<16>(sums + i)));
    }
}

#elif defined(XDNA2_MOE_FINISH)

void xdna2_moe_finish(float * __restrict sums,
                      uint8_t * __restrict stage,
                      float * __restrict chain,
                      int32_t * __restrict params) {
    const unsigned rows   = unsigned(xdna2_moe_counter(stage, XDNA_ROWS_NOW));
    const unsigned floats = unsigned(xdna2_moe_counter(stage, XDNA_ROW_GROUPS_NOW)) * XDNA_SUMS_PER_ROW_GROUP;
    xdna2_moe_counter(stage, XDNA_ROW_COUNTER) = 0;
    for (unsigned i = 0; i < floats; i += 16) {
        const aie::vector<float, 16> sum =
            aie::add(aie::load_v<16>(sums + i), aie::vector<float, 16>(get_scd_v16float()));
        aie::store_v(sums + i, sum);
    }
    if (params[XDNA_PARAM_SWIGLU] == 0) {
        xdna2_moe_counter(stage, XDNA_EMIT_FROM_CHAIN) = 0;
        params[XDNA_PARAM_EMIT_ROWS]                   = int32_t(rows);
        return;
    }
    int32_t &      block   = xdna2_moe_counter(stage, XDNA_BLOCK_COUNTER);
    const unsigned blocks0 = unsigned(params[XDNA_PARAM_BLOCKS0]);
    if (unsigned(block) < blocks0) {
        float * __restrict gate_base = chain + unsigned(block) * rows * 32;
        for (unsigned m = 0; m < rows; ++m) {
            const unsigned base = (m / XDNA_BLOCK) * XDNA_SUMS_PER_ROW_GROUP + (m % XDNA_BLOCK) * XDNA_BLOCK;
            for (unsigned o = 0; o < XDNA_GROUPS_OUT; ++o) {
                aie::store_v(gate_base + m * 32 + 8 * o, aie::load_v<8>(sums + base + o * XDNA_LANES));
            }
        }
        block++;
        params[XDNA_PARAM_EMIT_ROWS] = 0;
        return;
    }
    const aie::rounding_mode saved     = aie::swap_rounding(aie::rounding_mode::conv_even);
    const unsigned           up_block  = unsigned(block) - blocks0;
    const float * __restrict gate_base = chain + up_block * rows * 32;
    alignas(32) float up[32];
    for (unsigned m = 0; m < rows; ++m) {
        const unsigned base = (m / XDNA_BLOCK) * XDNA_SUMS_PER_ROW_GROUP + (m % XDNA_BLOCK) * XDNA_BLOCK;
        for (unsigned o = 0; o < XDNA_GROUPS_OUT; ++o) {
            aie::store_v(up + 8 * o, aie::load_v<8>(sums + base + o * XDNA_LANES));
        }
        const aie::vector<float, 32> g         = aie::load_v<32>(gate_base + m * 32);
        const aie::vector<float, 32> minus_log = aie::mul(g, -1.4426950408889634f).template to_vector<float>();
        const aie::vector<float, 32> exp =
            aie::mul(aie::exp2<bfloat16>(minus_log), bfloat16(1.0f)).template to_vector<float>();
        const aie::vector<float, 32> den  = aie::add(exp, 1.0f);
        const aie::vector<float, 32> silu = aie::mul(g, aie::inv(den)).template to_vector<float>();
        aie::store_v(chain + m * 32, aie::mul(silu, aie::load_v<32>(up)).template to_vector<float>());
    }
    aie::set_rounding(saved);
    block++;
    xdna2_moe_counter(stage, XDNA_EMIT_FROM_CHAIN) = 1;
    params[XDNA_PARAM_EMIT_ROWS]                   = int32_t(rows);
}

#elif defined(XDNA2_MOE_EMIT)

void xdna2_moe_emit(float * __restrict y,
                    float * __restrict sums,
                    float * __restrict chain,
                    uint8_t * __restrict stage) {
    int32_t &      row = xdna2_moe_counter(stage, XDNA_ROW_COUNTER);
    const unsigned m   = unsigned(row);
    row++;
    if (xdna2_moe_counter(stage, XDNA_EMIT_FROM_CHAIN) != 0) {
        const float * __restrict from = chain + m * 32;
        aie::store_v(y, aie::load_v<16>(from));
        aie::store_v(y + 16, aie::load_v<16>(from + 16));
        return;
    }
    const unsigned base = (m / XDNA_BLOCK) * XDNA_SUMS_PER_ROW_GROUP + (m % XDNA_BLOCK) * XDNA_BLOCK;
    for (unsigned o = 0; o < XDNA_GROUPS_OUT; ++o) {
        aie::store_v(y + XDNA_BLOCK * o, aie::load_v<8>(sums + base + o * XDNA_LANES));
    }
}

#endif

}  // extern "C"

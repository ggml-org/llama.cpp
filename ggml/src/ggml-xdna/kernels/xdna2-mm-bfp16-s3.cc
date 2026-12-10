// AIE2P 3-accumulator-set bfp16ebs8 GEMM kernel (8x24 step to leave 2 accumulator registers free for software pipelining), with optional Q6_K/Q8_0 B decompression.
// Block-stream mac_8x8_8x8T scheme follows mlir-aie aie_kernels/linalg/mm_bfp.cc (Copyright (C) 2025 Advanced Micro Devices, Inc., Apache-2.0 WITH LLVM-exception).

#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef XDNA2_DIM_M
#    define XDNA2_DIM_M 64
#endif

#ifndef XDNA2_DIM_K
#    define XDNA2_DIM_K 128
#endif

#ifndef XDNA2_DIM_N
#    define XDNA2_DIM_N 64
#endif

namespace {

constexpr unsigned XDNA_BLOCK = 8;                        // values of a block, and blocks of a group
constexpr unsigned XDNA_LANES = XDNA_BLOCK * XDNA_BLOCK;  // values of a group of A or of B, and sums of a group of C

constexpr unsigned XDNA_ROW_GROUPS    = XDNA2_DIM_M / XDNA_BLOCK;
constexpr unsigned XDNA_GROUPS_K      = XDNA2_DIM_K / XDNA_BLOCK;
constexpr unsigned XDNA_COLUMN_GROUPS = XDNA2_DIM_N / XDNA_BLOCK;
constexpr unsigned XDNA_SETS          = XDNA_COLUMN_GROUPS / 3;  // sets of 3 groups of columns
constexpr unsigned XDNA_LAST          = XDNA_COLUMN_GROUPS % 3;  // groups of columns of the last set: 0 or 2

static_assert(XDNA2_DIM_M % XDNA_BLOCK == 0 && XDNA2_DIM_K % XDNA_BLOCK == 0 && XDNA2_DIM_N % XDNA_BLOCK == 0,
              "the tiles go 8 rows, columns and values of K at a time");
static_assert(XDNA_LAST != 1, "a last set of one group of columns would leave the multiplier waiting");
static_assert(XDNA_ROW_GROUPS * XDNA_SETS >= 4 && (XDNA_LAST == 0 || XDNA_ROW_GROUPS >= 4),
              "the loops are declared with 4 steps or more");

#if defined(XDNA2_C_ROWS) && defined(XDNA2_C_BFP16)
#    error "the rows of the tile are rows of bfloat16"
#endif

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_groups = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;

#ifdef XDNA2_C_BFP16
using xdna2_out    = bfp16ebs8;
using xdna2_writer = aie::block_vector_output_buffer_stream<bfp16ebs8, XDNA_LANES>;
#else
using xdna2_out = bfloat16;
#endif

// A 0 the compiler cannot see. The groups of B of the last set are the same for every step of its loop, and with
// a position it knows the compiler reads them once before the loop and keeps them in the stack: twice as slow.
volatile unsigned g_zero = 0;

// sum + the products of 8 rows of A by 8 columns of B, along 8 values of K: as they are, or transposed for C in
// block floating point
template <typename T> inline xdna2_sums xdna2_mm_bfp16_s3_mac(const T & a, const T & b, const xdna2_sums & sum) {
#ifdef XDNA2_C_BFP16
    return mac_8x8_8x8T(b, a, sum);
#else
    return mac_8x8_8x8T(a, b, sum);
#endif
}

// Writes a set of sums rounded into Out: into the writer of block floating point, or at at sets from out. The
// sums that stay in Sums are stored where they are read, in the loops: through a function, the compiler forgets
// that the two pointers of a loop do not meet, and stops overlapping its steps.
template <typename TOut> inline void xdna2_mm_bfp16_s3_write_out(const xdna2_sums & sum, TOut & out, unsigned at) {
#ifdef XDNA2_C_BFP16
    out.push(sum.template to_vector<bfp16ebs8>());
#else
    aie::store_v(out + at * XDNA_LANES, sum.template to_vector<bfloat16>());
#endif
}

#ifdef XDNA2_C_ROWS
// Writes a set of sums rounded into Out as 8 rows of 8 values: out is the first one, and the rows of the tile are
// XDNA2_DIM_N values apart (16-byte stores at 16-byte boundaries)
inline void xdna2_mm_bfp16_s3_write_rows(const xdna2_sums & sum, bfloat16 * out) {
    const aie::vector<bfloat16, XDNA_LANES> values = sum.template to_vector<bfloat16>();
#    pragma clang loop                      unroll(full)
    for (unsigned i = 0; i < XDNA_BLOCK; ++i) {
        aie::store_v(out + i * XDNA2_DIM_N, values.template extract<XDNA_BLOCK>(i));
    }
}
#endif

// The steps of the sets of 3. in_in and in_sums are the same sums: two pointers that the compiler takes for different
// memory, so that it reads the sums of a step before it writes the ones of the step before (every step reads and
// writes its own).
template <bool from_zero, bool to_out, typename TOut>
inline void xdna2_mm_bfp16_s3_three(const bfp16ebs8 * __restrict in_a,
                                    const bfp16ebs8 * __restrict b,
                                    const float * __restrict in_in,
                                    float * __restrict in_sums,
                                    TOut out) {
    constexpr unsigned steps    = XDNA_ROW_GROUPS * XDNA_SETS;
    const float * __restrict in = in_in;
    float * __restrict sums     = in_sums;
    // one loop over the rows and the sets: Peano only pipelines an innermost loop
#pragma clang loop min_iteration_count(4)
    for (unsigned step = 0; step < steps; ++step) {
        const unsigned row = step / XDNA_SETS;
        const unsigned set = step % XDNA_SETS;
        xdna2_sums     sum0;
        xdna2_sums     sum1;
        xdna2_sums     sum2;
        if constexpr (from_zero) {
            sum0 = aie::zeros<accfloat, XDNA_LANES>();
            sum1 = aie::zeros<accfloat, XDNA_LANES>();
            sum2 = aie::zeros<accfloat, XDNA_LANES>();
        } else {
            sum0.from_vector(aie::load_v<XDNA_LANES>(in));
            sum1.from_vector(aie::load_v<XDNA_LANES>(in + XDNA_LANES));
            sum2.from_vector(aie::load_v<XDNA_LANES>(in + 2 * XDNA_LANES));
        }
        xdna2_groups stream_a(in_a);
        stream_a.seek(row * XDNA_GROUPS_K);
        xdna2_groups stream_b(b);
        stream_b.seek(set * XDNA_GROUPS_K * 3);
#pragma clang loop unroll(full)
        for (unsigned k = 0; k < XDNA_GROUPS_K; ++k) {
            auto a  = stream_a.pop();
            auto b0 = stream_b.pop();
            auto b1 = stream_b.pop();
            auto b2 = stream_b.pop();
            sum0    = xdna2_mm_bfp16_s3_mac(a, b0, sum0);
            sum1    = xdna2_mm_bfp16_s3_mac(a, b1, sum1);
            sum2    = xdna2_mm_bfp16_s3_mac(a, b2, sum2);
        }
        if constexpr (to_out) {
#ifdef XDNA2_C_ROWS
            bfloat16 * rows = out + row * XDNA_BLOCK * XDNA2_DIM_N + set * 3 * XDNA_BLOCK;
            xdna2_mm_bfp16_s3_write_rows(sum0, rows);
            xdna2_mm_bfp16_s3_write_rows(sum1, rows + XDNA_BLOCK);
            xdna2_mm_bfp16_s3_write_rows(sum2, rows + 2 * XDNA_BLOCK);
#else
            xdna2_mm_bfp16_s3_write_out(sum0, out, 0);
            xdna2_mm_bfp16_s3_write_out(sum1, out, 1);
            xdna2_mm_bfp16_s3_write_out(sum2, out, 2);
#endif
        } else {
            aie::store_v(sums, sum0.template to_vector<float>());
            aie::store_v(sums + XDNA_LANES, sum1.template to_vector<float>());
            aie::store_v(sums + 2 * XDNA_LANES, sum2.template to_vector<float>());
        }
        in += 3 * XDNA_LANES;
        sums += 3 * XDNA_LANES;
        if constexpr (to_out) {
#if !defined(XDNA2_C_BFP16) && !defined(XDNA2_C_ROWS)
            out += 3 * XDNA_LANES;
#endif
        }
    }
}

// The steps of the last set, of 2 groups of columns: two sets of sums, one per group, every one taking a multiply
// every 2 cycles, which leaves the multiplier waiting one cycle in three (about 72 % of the cycles).
template <bool from_zero, bool to_out, typename TOut>
inline void xdna2_mm_bfp16_s3_two(const bfp16ebs8 * __restrict in_a,
                                  const bfp16ebs8 * __restrict b,
                                  const float * __restrict in_in,
                                  float * __restrict in_sums,
                                  TOut     out,
                                  unsigned zero) {
    const float * __restrict in = in_in;
    float * __restrict sums     = in_sums;
#pragma clang loop min_iteration_count(4)
    for (unsigned row = 0; row < XDNA_ROW_GROUPS; ++row) {
        xdna2_sums sum0;
        xdna2_sums sum1;
        if constexpr (from_zero) {
            sum0 = aie::zeros<accfloat, XDNA_LANES>();
            sum1 = aie::zeros<accfloat, XDNA_LANES>();
        } else {
            sum0.from_vector(aie::load_v<XDNA_LANES>(in));
            sum1.from_vector(aie::load_v<XDNA_LANES>(in + XDNA_LANES));
        }
        xdna2_groups stream_a(in_a);
        stream_a.seek(row * XDNA_GROUPS_K);
        xdna2_groups stream_b(b);
        stream_b.seek(XDNA_SETS * XDNA_GROUPS_K * 3 + (row & zero));
#pragma clang loop unroll(full)
        for (unsigned k = 0; k < XDNA_GROUPS_K; ++k) {
            auto a  = stream_a.pop();
            auto b0 = stream_b.pop();
            auto b1 = stream_b.pop();
            sum0    = xdna2_mm_bfp16_s3_mac(a, b0, sum0);
            sum1    = xdna2_mm_bfp16_s3_mac(a, b1, sum1);
        }
        if constexpr (to_out) {
#ifdef XDNA2_C_ROWS
            bfloat16 * rows = out + row * XDNA_BLOCK * XDNA2_DIM_N;
            xdna2_mm_bfp16_s3_write_rows(sum0, rows);
            xdna2_mm_bfp16_s3_write_rows(sum1, rows + XDNA_BLOCK);
#else
            xdna2_mm_bfp16_s3_write_out(sum0, out, 0);
            xdna2_mm_bfp16_s3_write_out(sum1, out, 1);
#endif
        } else {
            aie::store_v(sums, sum0.template to_vector<float>());
            aie::store_v(sums + XDNA_LANES, sum1.template to_vector<float>());
        }
        in += 2 * XDNA_LANES;
        sums += 2 * XDNA_LANES;
        if constexpr (to_out) {
#if !defined(XDNA2_C_BFP16) && !defined(XDNA2_C_ROWS)
            out += 2 * XDNA_LANES;
#endif
        }
    }
}

// One tile: the steps of the sets of 3, then the ones of the last set. Out is written in the same order as Sums.
// Its pointers carry no __restrict: in_sums goes into every loop as two pointers, and with one here the compiler
// stops overlapping the steps of the loops that add up (87 cycles for 48 multiplies instead of 60).
template <bool from_zero, bool to_out>
inline void xdna2_mm_bfp16_s3_multiply(const bfp16ebs8 * a, const bfp16ebs8 * b, float * sums, xdna2_out * out) {
    constexpr unsigned first_part = XDNA_ROW_GROUPS * XDNA_SETS * 3;  // groups of 8 x 8 of the sets of 3
    const unsigned     zero       = g_zero;
    float *            two        = sums + first_part * XDNA_LANES;
    if constexpr (to_out) {
#ifdef XDNA2_C_BFP16
        // one writer per loop: the second one starts where the first one ends, 72 bytes per 8 x 8
        xdna2_writer out_three(out);
        xdna2_mm_bfp16_s3_three<from_zero, to_out, xdna2_writer &>(a, b, sums, sums, out_three);
        if constexpr (XDNA_LAST == 2) {
            xdna2_writer out_two(reinterpret_cast<bfp16ebs8 *>(reinterpret_cast<uint8_t *>(out) + first_part * 72));
            xdna2_mm_bfp16_s3_two<from_zero, to_out, xdna2_writer &>(a, b, two, two, out_two, zero);
        }
#elif defined(XDNA2_C_ROWS)
        // the last set of 2 starts at its first column, in every row of the tile
        xdna2_mm_bfp16_s3_three<from_zero, to_out, bfloat16 *>(a, b, sums, sums, out);
        if constexpr (XDNA_LAST == 2) {
            xdna2_mm_bfp16_s3_two<from_zero, to_out, bfloat16 *>(a, b, two, two, out + XDNA_SETS * 3 * XDNA_BLOCK,
                                                                 zero);
        }
#else
        xdna2_mm_bfp16_s3_three<from_zero, to_out, bfloat16 *>(a, b, sums, sums, out);
        if constexpr (XDNA_LAST == 2) {
            xdna2_mm_bfp16_s3_two<from_zero, to_out, bfloat16 *>(a, b, two, two, out + first_part * XDNA_LANES, zero);
        }
#endif
    } else {
        xdna2_mm_bfp16_s3_three<from_zero, to_out, xdna2_out *>(a, b, sums, sums, out);
        if constexpr (XDNA_LAST == 2) {
            xdna2_mm_bfp16_s3_two<from_zero, to_out, xdna2_out *>(a, b, two, two, out, zero);
        }
    }
}

#ifdef XDNA2_MM_COMP

constexpr unsigned XDNA_Q6_K_COL_BYTES = 864;
constexpr unsigned XDNA_Q6_K_SCALES    = 32;
constexpr unsigned XDNA_Q6_K_VALUES    = 96;
constexpr unsigned XDNA_Q6_K_TOP       = 608;
constexpr unsigned XDNA_Q8_COL_BYTES   = 1088;
constexpr unsigned XDNA_Q8_VALUES      = 64;
constexpr unsigned XDNA_BFP_COL_BYTES  = 1152;

using xdna2_block_writer = aie::block_vector_output_buffer_stream<bfp16ebs8, XDNA_LANES>;

__attribute__((noinline)) void xdna2_mm_bfp16_s3_copy32(const uint8_t * __restrict from,
                                                        uint8_t * __restrict to,
                                                        unsigned bytes) {
#    pragma clang loop min_iteration_count(4)
    for (unsigned i = 0; i < bytes; i += 32) {
        aie::store_v(to + i, aie::load_v<32>(from + i));
    }
}

inline aie::vector<bfloat16, 64> xdna2_mm_bfp16_s3_repeat8_bf16(const aie::vector<bfloat16, 64> & values) {
    const auto [two, two_high]     = aie::interleave_zip(values, values, 1);
    const auto [four, four_high]   = aie::interleave_zip(two, two, 2);
    const auto [eight, eight_high] = aie::interleave_zip(four, four, 4);
    (void) two_high;
    (void) four_high;
    (void) eight_high;
    return eight;
}

inline aie::vector<bfloat16, 64> xdna2_mm_bfp16_s3_plus128(const aie::vector<uint8, 64> & q) {
    const aie::vector<uint8, 64> v43 = aie::broadcast<uint8, 64>(uint8(0x43));
    const auto [low, high]           = aie::interleave_zip(q, v43, 1);
    return aie::concat(low, high).template cast_to<bfloat16>();
}

inline aie::vector<bfloat16, 64> xdna2_mm_bfp16_s3_repeat8_from16(const aie::vector<uint16, 32> & pair) {
    return xdna2_mm_bfp16_s3_repeat8_bf16(aie::concat(pair, pair).template cast_to<bfloat16>());
}

// decodes a 6912-byte Q6_K tile (is_q8 == false, 8 column-groups of 864 bytes) or an 8704-byte Q8_0
// tile (is_q8 == true, 8 column-groups of 1088 bytes) in-place into the 9216-byte bfp16 tile order of XDNA_SETS
// ([set][k = 0..15][j = 0..count-1]), working from set 2 down to set 0 so unread sets are untouched.
__attribute__((noinline)) void xdna2_mm_bfp16_s3_decode_tile_comp(uint8_t * b, uint8_t * scratch, bool is_q8) {
    alignas(32) uint8_t             set_arr[2 * XDNA_Q6_K_COL_BYTES];
    const aie::rounding_mode        saved    = aie::swap_rounding(aie::rounding_mode::conv_even);
    const aie::vector<bfloat16, 64> v128     = aie::broadcast<bfloat16, 64>(bfloat16(128.0f));
    const aie::vector<bfloat16, 64> v256     = aie::broadcast<bfloat16, 64>(bfloat16(256.0f));
    const aie::vector<bfloat16, 64> minus160 = aie::broadcast<bfloat16, 64>(bfloat16(-160.0f));
    const aie::vector<uint8, 64>    low7     = aie::broadcast<uint8, 64>(uint8(0x7f));
    const aie::vector<uint8, 64>    low2     = aie::broadcast<uint8, 64>(uint8(3));

#    pragma clang loop unroll(disable)
    for (int set = 2; set >= 0; --set) {
        const unsigned            first_col = unsigned(set) * 3;
        const unsigned            count     = set == 2 ? 2u : 3u;
        aie::vector<bfloat16, 64> all0;
        aie::vector<bfloat16, 64> all1;
        aie::vector<bfloat16, 64> all2;
        if (is_q8) {
            xdna2_mm_bfp16_s3_copy32(b + first_col * XDNA_Q8_COL_BYTES, scratch, count * XDNA_Q8_COL_BYTES);
        } else {
            xdna2_mm_bfp16_s3_copy32(b + first_col * XDNA_Q6_K_COL_BYTES, set_arr, 2 * XDNA_Q6_K_COL_BYTES);
            if (count == 3u) {
                xdna2_mm_bfp16_s3_copy32(b + (first_col + 2u) * XDNA_Q6_K_COL_BYTES, scratch, XDNA_Q6_K_COL_BYTES);
            }
#    pragma clang loop unroll(disable)
            for (unsigned j = 0; j < count; ++j) {
                const uint8_t * __restrict col           = j < 2u ? set_arr + j * XDNA_Q6_K_COL_BYTES : scratch;
                const aie::vector<uint16, 16>   d8       = aie::load_v<16>(reinterpret_cast<const uint16 *>(col));
                const aie::vector<uint16, 16>   d8_twice = aie::concat(d8.extract<8>(0), d8.extract<8>(0));
                const aie::vector<uint16, 32>   d32      = aie::concat(d8_twice, d8_twice);
                const aie::vector<bfloat16, 64> d        = aie::concat(d32, d32).template cast_to<bfloat16>();
                const aie::vector<uint8, 64>    scales =
                    aie::concat(aie::load_v<32>(col + XDNA_Q6_K_SCALES), aie::load_v<32>(col + XDNA_Q6_K_SCALES + 32));
                const aie::vector<bfloat16, 64> c = aie::select(v128, v256, aie::ge(scales, uint8(128)));
                const aie::vector<bfloat16, 64> all =
                    aie::msc(aie::mul(d, xdna2_mm_bfp16_s3_plus128(aie::bit_and(scales, low7))), d, c)
                        .template to_vector<bfloat16>();
                if (j == 0) {
                    all0 = all;
                } else if (j == 1) {
                    all1 = all;
                } else {
                    all2 = all;
                }
            }
        }
        xdna2_block_writer writer(reinterpret_cast<bfp16ebs8 *>(b + first_col * XDNA_BFP_COL_BYTES));
#    pragma clang loop unroll(disable)
        for (unsigned k = 0; k < 16; ++k) {
#    pragma clang loop unroll(disable)
            for (unsigned j = 0; j < count; ++j) {
                const uint8_t * __restrict col =
                    is_q8 ? scratch + j * XDNA_Q8_COL_BYTES : (j < 2u ? set_arr + j * XDNA_Q6_K_COL_BYTES : scratch);
                xdna2_sums acc;
                if (is_q8) {
                    const unsigned                sub = k >> 2;
                    const aie::vector<uint16, 32> pair_d =
                        aie::concat(aie::load_v<16>(reinterpret_cast<const uint16 *>(col + (sub >> 1) * 32)),
                                    aie::zeros<uint16, 16>());
                    const aie::vector<bfloat16, 64> factor =
                        xdna2_mm_bfp16_s3_repeat8_from16((sub & 1u) == 0 ? pair_d : aie::shuffle_down(pair_d, 8));
                    const uint8_t * __restrict at     = col + XDNA_Q8_VALUES + k * 64;
                    const aie::vector<uint8, 64>    u = aie::concat(aie::load_v<32>(at), aie::load_v<32>(at + 32));
                    const aie::vector<bfloat16, 64> c = aie::select(v128, v256, aie::ge(u, uint8(128)));
                    acc = aie::msc(aie::mul(xdna2_mm_bfp16_s3_plus128(aie::bit_and(u, low7)), factor), c, factor);
                } else {
                    const unsigned                  sub   = k >> 1;
                    const aie::vector<bfloat16, 64> all_j = j == 0 ? all0 : j == 1 ? all1 : all2;
                    const aie::vector<bfloat16, 64> factor =
                        xdna2_mm_bfp16_s3_repeat8_bf16(aie::shuffle_down(all_j, sub * 8));
                    const xdna2_sums             base = aie::mul(factor, minus160);
                    const aie::vector<uint8, 64> top =
                        aie::load_v<64>(reinterpret_cast<const uint4 *>(col + XDNA_Q6_K_TOP + sub * 32)).unpack();
                    const aie::vector<uint8, 64> top_low  = aie::bit_and(top, low2);
                    const aie::vector<uint8, 64> top_high = aie::downshift(top, 2);
                    const aie::vector<uint8, 64> low =
                        aie::load_v<64>(reinterpret_cast<const uint4 *>(col + XDNA_Q6_K_VALUES + k * 32)).unpack();
                    const aie::vector<uint8, 64> high =
                        (k & 1u) == 0 ? aie::concat(top_low.extract<32>(0), top_high.extract<32>(0)) :
                                        aie::concat(top_low.extract<32>(1), top_high.extract<32>(1));
                    const aie::vector<uint8, 64> q = aie::bit_or(low, aie::upshift(high, 4));
                    acc                            = aie::mac(base, xdna2_mm_bfp16_s3_plus128(q), factor);
                }
                writer.push(acc.template to_vector<bfp16ebs8>());
            }
        }
    }
    aie::set_rounding(saved);
}

#endif

}  // namespace

extern "C" {

void xdna2_mm_bfp16_s3(bfp16ebs8 * __restrict a, bfp16ebs8 * __restrict b, float * __restrict sums, int32_t first);
void xdna2_mm_bfp16_s3_last_rows(bfp16ebs8 * __restrict a,
                                 bfp16ebs8 * __restrict b,
                                 float * __restrict sums,
                                 xdna2_out * __restrict out);

#if defined(XDNA2_MM_COMP)

__attribute__((noinline)) void xdna2_mm_run_plan(uint8_t * b, uint8_t * c, uint32_t plan) {
#    pragma clang loop unroll(disable)
    while (plan != 0u) {
        const unsigned  from_slot = plan & 7u;
        const unsigned  to_slot   = (plan >> 3u) & 7u;
        const uint8_t * from      = from_slot < 4u ? b + from_slot * 2304u : c + 1280u + (from_slot - 4u) * 2304u;
        uint8_t *       to        = to_slot < 4u ? b + to_slot * 2304u : c + 1280u + (to_slot - 4u) * 2304u;
        xdna2_mm_bfp16_s3_copy32(from, to, 2304u);
        plan >>= 6u;
    }
}

constexpr uint32_t xdna2_mm_move_op(unsigned from, unsigned to, unsigned index) {
    return ((from & 7u) | ((to & 7u) << 3u)) << (6u * index);
}

// One step of compressed B in the prompt overlay (step 0..3: 4 tiles of a 512-input Q6_K quad in 3 objects; step 4: 128-input Q8_0 tile).
void xdna2_mm_comp_step(bfp16ebs8 * __restrict a,
                        bfp16ebs8 * __restrict b,
                        xdna2_out * __restrict scratch_c,
                        float * __restrict sums,
                        int32_t step,
                        int32_t quad,
                        int32_t quads_k) {
    uint8_t *  b_bytes = reinterpret_cast<uint8_t *>(b);
    uint8_t *  c       = reinterpret_cast<uint8_t *>(scratch_c);
    const bool is_q8   = step >= 4;
    if (!is_q8) {
        constexpr uint32_t p0_a = xdna2_mm_move_op(3, 4, 0);
        constexpr uint32_t p1_a = xdna2_mm_move_op(2, 5, 0) | xdna2_mm_move_op(3, 6, 1) | xdna2_mm_move_op(1, 2, 2) |
                                  xdna2_mm_move_op(0, 1, 3) | xdna2_mm_move_op(4, 0, 4);
        constexpr uint32_t p2_a = xdna2_mm_move_op(1, 4, 0) | xdna2_mm_move_op(6, 1, 1) | xdna2_mm_move_op(3, 6, 2) |
                                  xdna2_mm_move_op(2, 3, 3) | xdna2_mm_move_op(0, 2, 4);
        constexpr uint32_t p2_b   = xdna2_mm_move_op(5, 0, 0) | xdna2_mm_move_op(3, 5, 1);
        constexpr uint32_t p3_a   = xdna2_mm_move_op(4, 0, 0) | xdna2_mm_move_op(5, 1, 1) | xdna2_mm_move_op(6, 2, 2);
        const uint32_t     plan_a = step == 0 ? p0_a : step == 1 ? p1_a : step == 2 ? p2_a : p3_a;
        xdna2_mm_run_plan(b_bytes, c, plan_a);
        if (step == 2) {
            xdna2_mm_run_plan(b_bytes, c, p2_b);
        }
    }
    xdna2_mm_bfp16_s3_decode_tile_comp(b_bytes, c, is_q8);
    if (step >= 3 && (quad + 1 == quads_k)) {
        xdna2_mm_bfp16_s3_last_rows(a, b, sums, scratch_c);
    } else {
        const int32_t first = ((step == 0 || is_q8) && quad == 0) ? 1 : 0;
        xdna2_mm_bfp16_s3(a, b, sums, first);
    }
}

#elif !defined(XDNA2_LAST_TILE)

void xdna2_mm_bfp16_s3(bfp16ebs8 * __restrict a, bfp16ebs8 * __restrict b, float * __restrict sums, int32_t first) {
    if (first != 0) {
        const aie::vector<float, XDNA_LANES> zero = aie::zeros<float, XDNA_LANES>();
#    pragma clang loop unroll(disable)
        for (unsigned i = 0; i < XDNA2_DIM_M * XDNA2_DIM_N; i += XDNA_LANES) {
            aie::store_v(sums + i, zero);
        }
    }
    xdna2_mm_bfp16_s3_multiply<false, false>(a, b, sums, nullptr);
}

#else

#    ifdef XDNA2_C_ROWS
void xdna2_mm_bfp16_s3_last_rows(bfp16ebs8 * __restrict a,
                                 bfp16ebs8 * __restrict b,
                                 float * __restrict sums,
                                 xdna2_out * __restrict out) {
#    else
void xdna2_mm_bfp16_s3_last(bfp16ebs8 * __restrict a,
                            bfp16ebs8 * __restrict b,
                            float * __restrict sums,
                            xdna2_out * __restrict out) {
#    endif
    // The core starts in the rounding mode floor, which would push every value of C down by half a step on average:
    // to the nearest, ties to even, for this call only.
    const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
    xdna2_mm_bfp16_s3_multiply<false, true>(a, b, sums, out);
    aie::set_rounding(saved);
}

#endif

}  // extern "C"

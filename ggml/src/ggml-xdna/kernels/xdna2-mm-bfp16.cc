// AIE2P 2x2-group bfp16ebs8 GEMM kernel (32-bit float sums, optional bf16 or bfp16ebs8 output on the final K tile).
// Block-stream mac_8x8_8x8T scheme follows mlir-aie aie_kernels/linalg/mm_bfp.cc (Copyright (C) 2025 Advanced Micro Devices, Inc., Apache-2.0 WITH LLVM-exception).

#include <stdint.h>

#include <aie_api/aie.hpp>

#ifndef XDNA2_DIM_M
#    define XDNA2_DIM_M 64
#endif

#ifndef XDNA2_DIM_K
#    define XDNA2_DIM_K 64
#endif

#ifndef XDNA2_DIM_N
#    define XDNA2_DIM_N 64
#endif

namespace {

constexpr unsigned XDNA_BLOCK = 8;                        // values of a block, and blocks of a group
constexpr unsigned XDNA_LANES = XDNA_BLOCK * XDNA_BLOCK;  // values of a group of A or of B, and sums of a group of C
constexpr unsigned XDNA_PAIR  = 2 * XDNA_BLOCK;           // rows, columns and values of K the kernel takes at a time

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_groups = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;

#ifdef XDNA2_C_BFP16
using xdna2_out = bfp16ebs8;
#else
using xdna2_out = bfloat16;
#endif

// sum + the products of 8 rows of A by 8 columns of B, along 8 values of K: as they are, or transposed for C in
// block floating point
template <typename T> inline xdna2_sums xdna2_mm_bfp16_mac(const T & a, const T & b, const xdna2_sums & sum) {
#ifdef XDNA2_C_BFP16
    return mac_8x8_8x8T(b, a, sum);
#else
    return mac_8x8_8x8T(a, b, sum);
#endif
}

// row_pairs, pairs_k and col_pairs count the tile in pairs of groups: M / 16, K / 16 and N / 16. from_zero starts
// the sums instead of reading them, and to_out writes them rounded to bfloat16 in in_out instead of back in in_sums.
template <unsigned row_pairs, unsigned pairs_k, unsigned col_pairs, bool from_zero, bool to_out>
inline void xdna2_mm_bfp16_multiply(const bfp16ebs8 * __restrict a,
                                    const bfp16ebs8 * __restrict b,
                                    float * __restrict in_sums,
                                    xdna2_out * __restrict in_out) {
    constexpr unsigned steps           = row_pairs * col_pairs;
    constexpr unsigned groups_per_pair = 4 * pairs_k;  // groups of A of 16 rows, and of B of 16 columns

    float * __restrict sums = in_sums;
#ifdef XDNA2_C_BFP16
    aie::block_vector_output_buffer_stream<bfp16ebs8, XDNA_LANES> out(in_out);
#else
    bfloat16 * __restrict out = in_out;
#endif

    // one loop over the rows and the columns: Peano only pipelines an innermost loop
#pragma clang loop min_iteration_count(4)
    for (unsigned step = 0; step < steps; ++step) {
        const unsigned row_pair = step / col_pairs;
        const unsigned col_pair = step % col_pairs;

        // Only the four sets of sums of the step are alive at a time: the core has five registers that hold one,
        // and a set that does not fit in them goes to the stack and back.
        xdna2_sums sum00;
        xdna2_sums sum01;
        xdna2_sums sum10;
        xdna2_sums sum11;
        if constexpr (from_zero) {
            sum00 = aie::zeros<accfloat, XDNA_LANES>();
            sum01 = aie::zeros<accfloat, XDNA_LANES>();
            sum10 = aie::zeros<accfloat, XDNA_LANES>();
            sum11 = aie::zeros<accfloat, XDNA_LANES>();
        } else {
            sum00.from_vector(aie::load_v<XDNA_LANES>(sums));
            sum01.from_vector(aie::load_v<XDNA_LANES>(sums + XDNA_LANES));
            sum10.from_vector(aie::load_v<XDNA_LANES>(sums + 2 * XDNA_LANES));
            sum11.from_vector(aie::load_v<XDNA_LANES>(sums + 3 * XDNA_LANES));
        }

        // Each stream keeps its state in one of the two registers AIE2P has for that: one stream for A, one for B.
        xdna2_groups stream_a(a);
        stream_a.seek(row_pair * groups_per_pair);
        xdna2_groups stream_b(b);
        stream_b.seek(col_pair * groups_per_pair);

#pragma clang loop unroll(full)
        for (unsigned pair = 0; pair < pairs_k; ++pair) {
            // rows 0 to 7 and 8 to 15 of the step (columns, for B), each along 8 and 8 values of K
            auto a0a = stream_a.pop();
            auto a0b = stream_a.pop();
            auto a1a = stream_a.pop();
            auto a1b = stream_a.pop();
            auto b0a = stream_b.pop();
            auto b0b = stream_b.pop();
            auto b1a = stream_b.pop();
            auto b1b = stream_b.pop();
            sum00    = xdna2_mm_bfp16_mac(a0a, b0a, sum00);
            sum01    = xdna2_mm_bfp16_mac(a0a, b1a, sum01);
            sum10    = xdna2_mm_bfp16_mac(a1a, b0a, sum10);
            sum11    = xdna2_mm_bfp16_mac(a1a, b1a, sum11);
            sum00    = xdna2_mm_bfp16_mac(a0b, b0b, sum00);
            sum01    = xdna2_mm_bfp16_mac(a0b, b1b, sum01);
            sum10    = xdna2_mm_bfp16_mac(a1b, b0b, sum10);
            sum11    = xdna2_mm_bfp16_mac(a1b, b1b, sum11);
        }

        if constexpr (to_out) {
#ifdef XDNA2_C_BFP16
            out.push(sum00.template to_vector<bfp16ebs8>());
            out.push(sum01.template to_vector<bfp16ebs8>());
            out.push(sum10.template to_vector<bfp16ebs8>());
            out.push(sum11.template to_vector<bfp16ebs8>());
#else
            aie::store_v(out, sum00.template to_vector<bfloat16>());
            aie::store_v(out + XDNA_LANES, sum01.template to_vector<bfloat16>());
            aie::store_v(out + 2 * XDNA_LANES, sum10.template to_vector<bfloat16>());
            aie::store_v(out + 3 * XDNA_LANES, sum11.template to_vector<bfloat16>());
            out += 4 * XDNA_LANES;
#endif
        } else {
            aie::store_v(sums, sum00.template to_vector<float>());
            aie::store_v(sums + XDNA_LANES, sum01.template to_vector<float>());
            aie::store_v(sums + 2 * XDNA_LANES, sum10.template to_vector<float>());
            aie::store_v(sums + 3 * XDNA_LANES, sum11.template to_vector<float>());
        }
        sums += 4 * XDNA_LANES;
    }
}

template <unsigned row_pairs, unsigned col_pairs> constexpr void xdna2_mm_bfp16_check_tile() {
    static_assert(XDNA2_DIM_M % XDNA_PAIR == 0, "the rows of the tile of A go 16 at a time");
    static_assert(XDNA2_DIM_K % XDNA_PAIR == 0, "the K of the tile is walked 16 values at a time");
    static_assert(XDNA2_DIM_N % XDNA_PAIR == 0, "the columns of the tile of B go 16 at a time");
    static_assert(row_pairs * col_pairs >= 4, "the loop over the tile of C is declared with 4 steps or more");
}

}  // namespace

extern "C" {

#ifndef XDNA2_LAST_TILE

void xdna2_mm_bfp16(bfp16ebs8 * __restrict a, bfp16ebs8 * __restrict b, float * __restrict sums, int32_t first) {
    constexpr unsigned row_pairs = XDNA2_DIM_M / XDNA_PAIR;
    constexpr unsigned pairs_k   = XDNA2_DIM_K / XDNA_PAIR;
    constexpr unsigned col_pairs = XDNA2_DIM_N / XDNA_PAIR;
    xdna2_mm_bfp16_check_tile<row_pairs, col_pairs>();

    if (first != 0) {
        xdna2_mm_bfp16_multiply<row_pairs, pairs_k, col_pairs, true, false>(a, b, sums, nullptr);
    } else {
        xdna2_mm_bfp16_multiply<row_pairs, pairs_k, col_pairs, false, false>(a, b, sums, nullptr);
    }
}

#else

void xdna2_mm_bfp16_last(bfp16ebs8 * __restrict a,
                         bfp16ebs8 * __restrict b,
                         float * __restrict sums,
                         xdna2_out * __restrict out) {
    constexpr unsigned row_pairs = XDNA2_DIM_M / XDNA_PAIR;
    constexpr unsigned pairs_k   = XDNA2_DIM_K / XDNA_PAIR;
    constexpr unsigned col_pairs = XDNA2_DIM_N / XDNA_PAIR;
    xdna2_mm_bfp16_check_tile<row_pairs, col_pairs>();

    // The core starts in the rounding mode floor, which would push every value of C down by half a step on average:
    // to the nearest, ties to even, for this call only.
    const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
    xdna2_mm_bfp16_multiply<row_pairs, pairs_k, col_pairs, false, true>(a, b, sums, out);
    aie::set_rounding(saved);
}

#endif

}  // extern "C"

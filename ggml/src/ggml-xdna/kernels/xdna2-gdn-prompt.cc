// AIE2P chunked Gated Delta Net recurrence kernel (16-token chunks, split-bfp16 matrix products) for the prompt overlay.
// Block-stream mac_8x8_8x8T scheme follows mlir-aie aie_kernels/linalg/mm_bfp.cc (Copyright (C) 2025 Advanced Micro Devices, Inc., Apache-2.0 WITH LLVM-exception).

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {

constexpr unsigned XDNA_CHUNK       = 16;              // tokens of a chunk
constexpr unsigned XDNA_DIM         = 128;             // values of a head of k, q, v and of a row of the state
constexpr unsigned XDNA_ROWS_J      = 8;               // value indices of a head in this core
constexpr unsigned XDNA_HEADS       = 2;               // value heads of a core
constexpr unsigned XDNA_LANES       = 64;              // values of a group of 8 x 8
constexpr unsigned XDNA_GROUP_BYTES = 72;              // a group in bfp16
constexpr unsigned XDNA_PAIR_BYTES  = 2 * XDNA_GROUP_BYTES;
constexpr unsigned XDNA_BLOCKS_T    = XDNA_CHUNK / 8;  // blocks of 8 tokens
constexpr unsigned XDNA_BLOCKS_D    = XDNA_DIM / 8;    // blocks of 8 values of a head
constexpr unsigned XDNA_CHUNKS_OUT  = 8;               // chunks an object of C holds

// in0 (k, q and Gamma) and in1 (v^T and the factors), in bytes
constexpr unsigned XDNA_AT_Q       = XDNA_CHUNK * XDNA_DIM * 2;
constexpr unsigned XDNA_AT_GAMMA   = 2 * XDNA_AT_Q;
constexpr unsigned XDNA_GAMMA_HEAD = 3 * XDNA_LANES * 2;
constexpr unsigned XDNA_AT_BETA    = XDNA_HEADS * XDNA_DIM * XDNA_CHUNK * 2;
constexpr unsigned XDNA_AT_E       = XDNA_AT_BETA + XDNA_HEADS * XDNA_CHUNK * 4;
constexpr unsigned XDNA_AT_G       = XDNA_AT_E + XDNA_HEADS * XDNA_CHUNK * 4;
constexpr unsigned XDNA_AT_DECAY   = XDNA_AT_G + XDNA_HEADS * XDNA_CHUNK * 4;

// work0 and work1, in bytes
constexpr unsigned XDNA_AT_K       = 0;
constexpr unsigned XDNA_AT_Q_PAIRS = XDNA_BLOCKS_D * XDNA_BLOCKS_T * XDNA_PAIR_BYTES;
constexpr unsigned XDNA_AT_KT      = 0;
constexpr unsigned XDNA_AT_S       = XDNA_BLOCKS_D * XDNA_BLOCKS_T * XDNA_PAIR_BYTES;

// sums: the state, then the work of a chunk; in floats up to XDNA_AT_PAIRS, in bytes from there
constexpr unsigned XDNA_AT_STATE = 0;
constexpr unsigned XDNA_AT_KK    = XDNA_HEADS * XDNA_BLOCKS_D * XDNA_LANES;  // k k^T, groups 00, 10, 11
constexpr unsigned XDNA_AT_QK    = XDNA_AT_KK + 3 * XDNA_LANES;              // q k^T, alike
constexpr unsigned XDNA_AT_KS    = XDNA_AT_QK + 3 * XDNA_LANES;  // (K S)^T [head][block of t]: rows j, columns t
constexpr unsigned XDNA_AT_QS    = XDNA_AT_KS + XDNA_HEADS * XDNA_BLOCKS_T * XDNA_LANES;  // (Q S)^T alike
constexpr unsigned XDNA_AT_M     = XDNA_AT_QS + XDNA_HEADS * XDNA_BLOCKS_T * XDNA_LANES;  // M [head][groups 00, 10, 11]
constexpr unsigned XDNA_AT_R     = XDNA_AT_M + XDNA_HEADS * 3 * XDNA_LANES;               // R, then Y, of a head
constexpr unsigned XDNA_AT_PAIRS = XDNA_AT_R + XDNA_BLOCKS_T * XDNA_LANES;
constexpr unsigned XDNA_BYTES_PAIRS = XDNA_AT_PAIRS * 4;
constexpr unsigned XDNA_AT_GN       = XDNA_BYTES_PAIRS;                 // (D_G new)^T [head][block of t], for the state
constexpr unsigned XDNA_AT_A10      = XDNA_AT_GN + XDNA_HEADS * XDNA_BLOCKS_T * XDNA_PAIR_BYTES;
constexpr unsigned XDNA_AT_T        = XDNA_AT_A10 + XDNA_PAIR_BYTES;    // T00, T11
constexpr unsigned XDNA_AT_KQ       = XDNA_AT_T + 2 * XDNA_PAIR_BYTES;  // Gamma (Q K^T) [head][00, 10, 11]
constexpr unsigned XDNA_AT_N        = XDNA_AT_KQ + XDNA_HEADS * 3 * XDNA_PAIR_BYTES;  // new^T [block of t]
constexpr unsigned XDNA_AT_COUNTER  = XDNA_AT_N + XDNA_BLOCKS_T * XDNA_PAIR_BYTES;
constexpr unsigned XDNA_SUMS_BYTES  = 16384;
static_assert(XDNA_AT_COUNTER + 4 <= XDNA_SUMS_BYTES, "the work of a chunk does not fit in the sums");

using xdna2_sums   = aie::accum<accfloat, XDNA_LANES>;
using xdna2_bf16   = aie::vector<bfloat16, XDNA_LANES>;
using xdna2_floats = aie::vector<float, XDNA_LANES>;
using xdna2_block  = aie::block_vector<bfp16ebs8, XDNA_LANES>;
using xdna2_reader = aie::block_vector_input_buffer_stream<bfp16ebs8, XDNA_LANES>;
using xdna2_writer = aie::block_vector_output_buffer_stream<bfp16ebs8, XDNA_LANES>;

// the two parts of a group: the high one, and what is left of the 32-bit floats
struct xdna2_pair {
    xdna2_block hi;
    xdna2_block lo;
};

// the lanes of a group are 8 rows of 8 columns
constexpr uint64_t XDNA_DIAGONAL = 0x8040201008040201ull;

inline bfp16ebs8 * xdna2_gdn_prompt_groups(uint8_t * base, unsigned bytes) {
    return reinterpret_cast<bfp16ebs8 *>(base + bytes);
}

inline xdna2_sums xdna2_gdn_prompt_from_vector(const xdna2_floats & floats) {
    xdna2_sums sum;
    sum.from_vector(floats);
    return sum;
}

inline xdna2_sums xdna2_gdn_prompt_from_floats(const float * floats) {
    return xdna2_gdn_prompt_from_vector(aie::load_v<XDNA_LANES>(floats));
}

// p8 on every row of a group
inline xdna2_floats xdna2_gdn_prompt_columns(const float * p8) {
    const aie::vector<float, 8> v = aie::load_v<8>(p8);
    return aie::concat(v, v, v, v, v, v, v, v);
}

// Extract the 8x8 diagonal lanes as floats.
inline xdna2_floats xdna2_gdn_prompt_diagonal_floats(const xdna2_floats & on) {
    return aie::select(aie::zeros<float, XDNA_LANES>(), on, aie::mask<XDNA_LANES>::from_uint64(XDNA_DIAGONAL));
}

// minus the identity in bfp16, built in registers: every function that splits builds its own, because a block of
// bfp16 that a function reads from memory (a reference) comes in byte by byte
inline xdna2_block xdna2_gdn_prompt_minus_identity() {
    return xdna2_gdn_prompt_from_vector(xdna2_gdn_prompt_diagonal_floats(aie::broadcast<float, XDNA_LANES>(-1.0f)))
        .template to_vector<bfp16ebs8>();
}

inline xdna2_pair xdna2_gdn_prompt_split(xdna2_sums sum, const xdna2_block & minus_i) {
    xdna2_pair pair;
    pair.hi = sum.template to_vector<bfp16ebs8>();
    sum     = mac_8x8_8x8T(pair.hi, minus_i, sum);
    pair.lo = sum.template to_vector<bfp16ebs8>();
    return pair;
}

// diag(p8), split
inline xdna2_pair xdna2_gdn_prompt_diagonal(const float * p8, const xdna2_block & minus_i) {
    return xdna2_gdn_prompt_split(
        xdna2_gdn_prompt_from_vector(xdna2_gdn_prompt_diagonal_floats(xdna2_gdn_prompt_columns(p8))), minus_i);
}

inline void xdna2_gdn_prompt_put(xdna2_writer & out, const xdna2_pair & pair) {
    out.push(pair.hi);
    out.push(pair.lo);
}

inline xdna2_pair xdna2_gdn_prompt_get(xdna2_reader & in) {
    xdna2_pair pair;
    pair.hi = in.pop();
    pair.lo = in.pop();
    return pair;
}

inline xdna2_pair xdna2_gdn_prompt_pair_at(uint8_t * base, unsigned bytes) {
    xdna2_reader in(xdna2_gdn_prompt_groups(base, bytes));
    return xdna2_gdn_prompt_get(in);
}

inline void xdna2_gdn_prompt_pair_to(uint8_t * base, unsigned bytes, const xdna2_pair & pair) {
    xdna2_writer out(xdna2_gdn_prompt_groups(base, bytes));
    xdna2_gdn_prompt_put(out, pair);
}

// sum + A B^T with both split
inline xdna2_sums xdna2_gdn_prompt_mac3(xdna2_sums sum, const xdna2_pair & a, const xdna2_pair & b) {
    sum = mac_8x8_8x8T(a.hi, b.hi, sum);
    sum = mac_8x8_8x8T(a.hi, b.lo, sum);
    return mac_8x8_8x8T(a.lo, b.hi, sum);
}

inline xdna2_sums xdna2_gdn_prompt_product(const xdna2_pair & a, const xdna2_pair & b) {
    return xdna2_gdn_prompt_mac3(aie::zeros<accfloat, XDNA_LANES>(), a, b);
}

inline xdna2_floats xdna2_gdn_prompt_floats(const xdna2_sums & sum) {
    return sum.template to_vector<float>();
}

// the three parts of bf16 of a group of 32-bit floats
inline void xdna2_gdn_prompt_parts3(xdna2_sums sum, xdna2_bf16 & p1, xdna2_bf16 & p2, xdna2_bf16 & p3) {
    const xdna2_bf16 one = aie::broadcast<bfloat16, XDNA_LANES>(bfloat16(1.0f));
    p1                   = sum.template to_vector<bfloat16>();
    sum                  = aie::msc(sum, p1, one);
    p2                   = sum.template to_vector<bfloat16>();
    sum                  = aie::msc(sum, p2, one);
    p3                   = sum.template to_vector<bfloat16>();
}

// a group of 32-bit floats by bf16, lane by lane: three exact products
inline xdna2_sums xdna2_gdn_prompt_times(const xdna2_sums & sum, const xdna2_bf16 & factor) {
    xdna2_bf16 p1;
    xdna2_bf16 p2;
    xdna2_bf16 p3;
    xdna2_gdn_prompt_parts3(sum, p1, p2, p3);
    xdna2_sums out = aie::mul(p1, factor);
    out            = aie::mac(out, p2, factor);
    return aie::mac(out, p3, factor);
}

// The groups of bf16 at in (transposed: each one transposed), split into out in the order [block of d][block of
// t]: one writer per loop, because the core has one register of stream for writing, and with three writers in one
// loop the compiler kept it in the stack and emptied it at every push
// loop (48 cycles for three groups). The transposition is a parameter of the template: a branch in the loop kept the
// compiler from overlapping its steps.
template <bool transposed>
__attribute__((noinline)) void xdna2_gdn_prompt_split_bf16(const bfloat16 * __restrict in,
                                                           uint8_t * __restrict in_out) {
    const xdna2_block minus_i = xdna2_gdn_prompt_minus_identity();
    xdna2_writer      out(xdna2_gdn_prompt_groups(in_out, 0));
#pragma clang loop min_iteration_count(4)
    for (unsigned at = 0; at < XDNA_BLOCKS_D * XDNA_BLOCKS_T; ++at) {
        const unsigned   d     = at / XDNA_BLOCKS_T;
        const unsigned   t     = at % XDNA_BLOCKS_T;
        const xdna2_bf16 group = aie::load_v<XDNA_LANES>(in + (t * XDNA_BLOCKS_D + d) * XDNA_LANES);
        if constexpr (transposed) {
            xdna2_gdn_prompt_put(out, xdna2_gdn_prompt_split(xdna2_sums(aie::transpose(group, 8, 8)), minus_i));
        } else {
            xdna2_gdn_prompt_put(out, xdna2_gdn_prompt_split(xdna2_sums(group), minus_i));
        }
    }
}

// the state, split in the order [block of d][head]
__attribute__((noinline)) void xdna2_gdn_prompt_split_state(const float * __restrict in, uint8_t * __restrict in_out) {
    const xdna2_block minus_i = xdna2_gdn_prompt_minus_identity();
    xdna2_writer      out(xdna2_gdn_prompt_groups(in_out, 0));
#pragma clang loop min_iteration_count(4)
    for (unsigned at = 0; at < XDNA_BLOCKS_D * XDNA_HEADS; ++at) {
        const unsigned d = at / XDNA_HEADS;
        const unsigned h = at % XDNA_HEADS;
        xdna2_gdn_prompt_put(
            out,
            xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_floats(in + (h * XDNA_BLOCKS_D + d) * XDNA_LANES), minus_i));
    }
}

// k, q and k^T split, and the state
__attribute__((noinline)) void xdna2_gdn_prompt_split_inputs(const bfloat16 * k,
                                                             const bfloat16 * q,
                                                             const float *    sums,
                                                             uint8_t *        work0,
                                                             uint8_t *        work1) {
    xdna2_gdn_prompt_split_bf16<false>(k, work0 + XDNA_AT_K);
    xdna2_gdn_prompt_split_bf16<false>(q, work0 + XDNA_AT_Q_PAIRS);
    xdna2_gdn_prompt_split_bf16<true>(k, work1 + XDNA_AT_KT);
    xdna2_gdn_prompt_split_state(sums + XDNA_AT_STATE, work1 + XDNA_AT_S);
}

// a B^T for the four groups of two readers of pairs along d, 2 pairs each (blocks of t or heads): [a][b] into out
__attribute__((noinline)) void xdna2_gdn_prompt_four(uint8_t * in_a, uint8_t * in_b, float * out) {
    xdna2_reader a(xdna2_gdn_prompt_groups(in_a, 0));
    xdna2_reader b(xdna2_gdn_prompt_groups(in_b, 0));
    xdna2_sums   v00 = aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   v01 = aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   v10 = aie::zeros<accfloat, XDNA_LANES>();
    xdna2_sums   v11 = aie::zeros<accfloat, XDNA_LANES>();
    for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
        const xdna2_pair a0 = xdna2_gdn_prompt_get(a);
        const xdna2_pair a1 = xdna2_gdn_prompt_get(a);
        const xdna2_pair b0 = xdna2_gdn_prompt_get(b);
        const xdna2_pair b1 = xdna2_gdn_prompt_get(b);
        v00                 = xdna2_gdn_prompt_mac3(v00, a0, b0);
        v01                 = xdna2_gdn_prompt_mac3(v01, a0, b1);
        v10                 = xdna2_gdn_prompt_mac3(v10, a1, b0);
        v11                 = xdna2_gdn_prompt_mac3(v11, a1, b1);
    }
    aie::store_v(out, xdna2_gdn_prompt_floats(v00));
    aie::store_v(out + XDNA_LANES, xdna2_gdn_prompt_floats(v01));
    aie::store_v(out + 2 * XDNA_LANES, xdna2_gdn_prompt_floats(v10));
    aie::store_v(out + 3 * XDNA_LANES, xdna2_gdn_prompt_floats(v11));
}

// k k^T and q k^T (groups 00, 10, 11), and (K S)^T and (Q S)^T [head][block of t], along d
__attribute__((noinline)) void xdna2_gdn_prompt_products(uint8_t * work0, uint8_t * work1, float * sums) {
    for (unsigned which = 0; which < 2; ++which) {
        xdna2_reader x(xdna2_gdn_prompt_groups(work0, which == 0 ? XDNA_AT_K : XDNA_AT_Q_PAIRS));
        xdna2_reader k(xdna2_gdn_prompt_groups(work0, XDNA_AT_K));
        xdna2_sums   v00 = aie::zeros<accfloat, XDNA_LANES>();
        xdna2_sums   v10 = aie::zeros<accfloat, XDNA_LANES>();
        xdna2_sums   v11 = aie::zeros<accfloat, XDNA_LANES>();
        for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
            const xdna2_pair x0 = xdna2_gdn_prompt_get(x);
            const xdna2_pair x1 = xdna2_gdn_prompt_get(x);
            const xdna2_pair k0 = xdna2_gdn_prompt_get(k);
            const xdna2_pair k1 = xdna2_gdn_prompt_get(k);
            v00                 = xdna2_gdn_prompt_mac3(v00, x0, k0);
            v10                 = xdna2_gdn_prompt_mac3(v10, x1, k0);
            v11                 = xdna2_gdn_prompt_mac3(v11, x1, k1);
        }
        float * out = sums + (which == 0 ? XDNA_AT_KK : XDNA_AT_QK);
        aie::store_v(out, xdna2_gdn_prompt_floats(v00));
        aie::store_v(out + XDNA_LANES, xdna2_gdn_prompt_floats(v10));
        aie::store_v(out + 2 * XDNA_LANES, xdna2_gdn_prompt_floats(v11));
    }
    xdna2_gdn_prompt_four(work1 + XDNA_AT_S, work0 + XDNA_AT_K, sums + XDNA_AT_KS);
    xdna2_gdn_prompt_four(work1 + XDNA_AT_S, work0 + XDNA_AT_Q_PAIRS, sums + XDNA_AT_QS);
}

// (I + D)^-1 for D = M_dd D_beta, the diagonal block of M at in_m, beta of its tokens at beta: by doubling,
// (I - D)(I + D^2)(I + D^4), with every power of D and its transpose (D^T = D_beta M_dd^T), into pairs at to
__attribute__((noinline)) void xdna2_gdn_prompt_inverse(const float * in_m,
                                                        const float * beta,
                                                        uint8_t *     pairs,
                                                        unsigned      to) {
    const xdna2_block  minus_i = xdna2_gdn_prompt_minus_identity();
    const xdna2_floats i       = xdna2_gdn_prompt_diagonal_floats(aie::broadcast<float, XDNA_LANES>(1.0f));
    const xdna2_pair   m       = xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_floats(in_m), minus_i);
    const xdna2_pair   b       = xdna2_gdn_prompt_diagonal(beta, minus_i);
    const xdna2_sums   d       = xdna2_gdn_prompt_product(m, b);
    const xdna2_pair   dp      = xdna2_gdn_prompt_split(d, minus_i);
    const xdna2_pair   dt      = xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(b, m), minus_i);
    const xdna2_pair   d2      = xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(dp, dt), minus_i);   // D D
    const xdna2_sums   d2t     = xdna2_gdn_prompt_product(dt, dp);                                    // D^T D^T
    const xdna2_floats d4t =
        xdna2_gdn_prompt_floats(xdna2_gdn_prompt_product(xdna2_gdn_prompt_split(d2t, minus_i), d2));  // D^2^T D^2^T
    const xdna2_pair minus = xdna2_gdn_prompt_split(
        xdna2_gdn_prompt_from_vector(aie::sub(i, xdna2_gdn_prompt_floats(d))), minus_i);              // I - D
    const xdna2_pair plus2 = xdna2_gdn_prompt_split(
        xdna2_gdn_prompt_from_vector(aie::add(i, xdna2_gdn_prompt_floats(d2t))), minus_i);            // (I + D^2)^T
    const xdna2_pair p = xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(minus, plus2), minus_i);  // (I - D)(I + D^2)
    const xdna2_pair plus4 =
        xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_vector(aie::add(i, d4t)), minus_i);           // (I + D^4)^T
    xdna2_gdn_prompt_pair_to(pairs, to, xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(p, plus4), minus_i));
}

// M = Gamma (K K^T) without its diagonal, and Kq = Gamma (Q K^T) with it, groups 00, 10, 11 of both heads
__attribute__((noinline)) void xdna2_gdn_prompt_gamma_times(const uint8_t * in0, float * sums) {
    const xdna2_block minus_i = xdna2_gdn_prompt_minus_identity();
    uint8_t *         pairs   = reinterpret_cast<uint8_t *>(sums);
    const bfloat16 *  gamma   = reinterpret_cast<const bfloat16 *>(in0 + XDNA_AT_GAMMA);
    for (unsigned at = 0; at < XDNA_HEADS * 3; ++at) {
        const unsigned   group = at % 3;
        const xdna2_bf16 gam   = aie::load_v<XDNA_LANES>(gamma + at * XDNA_LANES);
        const xdna2_bf16 under = group == 1 ? gam :
                                              aie::select(gam, aie::zeros<bfloat16, XDNA_LANES>(),
                                                          aie::mask<XDNA_LANES>::from_uint64(XDNA_DIAGONAL));
        aie::store_v(sums + XDNA_AT_M + at * XDNA_LANES,
                     xdna2_gdn_prompt_floats(xdna2_gdn_prompt_times(
                         xdna2_gdn_prompt_from_floats(sums + XDNA_AT_KK + group * XDNA_LANES), under)));
        xdna2_gdn_prompt_pair_to(
            pairs, XDNA_AT_KQ + at * XDNA_PAIR_BYTES,
            xdna2_gdn_prompt_split(
                xdna2_gdn_prompt_times(xdna2_gdn_prompt_from_floats(sums + XDNA_AT_QK + group * XDNA_LANES), gam),
                minus_i));
    }
}

// the inverse by blocks, new and the outputs of one head; (D_G new)^T is left for the state
__attribute__((noinline)) void xdna2_gdn_prompt_head(unsigned        head,
                                                     const uint8_t * in1,
                                                     float *         sums,
                                                     float *         out,
                                                     unsigned        block_j) {
    const xdna2_block minus_i = xdna2_gdn_prompt_minus_identity();
    uint8_t *         pairs   = reinterpret_cast<uint8_t *>(sums);
    const float *     beta    = reinterpret_cast<const float *>(in1 + XDNA_AT_BETA) + head * XDNA_CHUNK;
    const float *     e       = reinterpret_cast<const float *>(in1 + XDNA_AT_E) + head * XDNA_CHUNK;
    const float *     g       = reinterpret_cast<const float *>(in1 + XDNA_AT_G) + head * XDNA_CHUNK;
    const bfloat16 *  v       = reinterpret_cast<const bfloat16 *>(in1);
    const float *     m       = sums + XDNA_AT_M + head * 3 * XDNA_LANES;
    const unsigned    kq      = XDNA_AT_KQ + head * 3 * XDNA_PAIR_BYTES;
    // T00 and T11, and A10 = M10 D_beta of the first block
    xdna2_gdn_prompt_inverse(m, beta, pairs, XDNA_AT_T);
    xdna2_gdn_prompt_inverse(m + 2 * XDNA_LANES, beta + 8, pairs, XDNA_AT_T + XDNA_PAIR_BYTES);
    xdna2_gdn_prompt_pair_to(
        pairs, XDNA_AT_A10,
        xdna2_gdn_prompt_split(
            xdna2_gdn_prompt_product(xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_floats(m + XDNA_LANES), minus_i),
                                     xdna2_gdn_prompt_diagonal(beta, minus_i)),
            minus_i));
    // R^T = V^T - (K S)^T D_E, rows j and columns t
    for (unsigned t = 0; t < XDNA_BLOCKS_T; ++t) {
        const xdna2_sums vt(
            aie::load_v<XDNA_LANES>(v + ((head * XDNA_BLOCKS_D + block_j) * XDNA_BLOCKS_T + t) * XDNA_LANES));
        const xdna2_pair ks = xdna2_gdn_prompt_split(
            xdna2_gdn_prompt_from_floats(sums + XDNA_AT_KS + (head * XDNA_BLOCKS_T + t) * XDNA_LANES), minus_i);
        aie::store_v(sums + XDNA_AT_R + t * XDNA_LANES,
                     aie::sub(xdna2_gdn_prompt_floats(vt), xdna2_gdn_prompt_floats(xdna2_gdn_prompt_product(
                                                               ks, xdna2_gdn_prompt_diagonal(e + 8 * t, minus_i)))));
    }
    // X^T = R^T T^T by blocks, X0 = T00 R0 and X1 = T11 (R1 - A10 X0), and new^T = X^T D_beta
    const xdna2_pair x0 = xdna2_gdn_prompt_split(
        xdna2_gdn_prompt_product(xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_floats(sums + XDNA_AT_R), minus_i),
                                 xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_T)),
        minus_i);
    const xdna2_floats y1 =
        aie::sub(aie::load_v<XDNA_LANES>(sums + XDNA_AT_R + XDNA_LANES),
                 xdna2_gdn_prompt_floats(xdna2_gdn_prompt_product(x0, xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_A10))));
    const xdna2_pair x1 = xdna2_gdn_prompt_split(
        xdna2_gdn_prompt_product(xdna2_gdn_prompt_split(xdna2_gdn_prompt_from_vector(y1), minus_i),
                                 xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_T + XDNA_PAIR_BYTES)),
        minus_i);
    xdna2_gdn_prompt_pair_to(
        pairs, XDNA_AT_N,
        xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(x0, xdna2_gdn_prompt_diagonal(beta, minus_i)), minus_i));
    xdna2_gdn_prompt_pair_to(
        pairs, XDNA_AT_N + XDNA_PAIR_BYTES,
        xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(x1, xdna2_gdn_prompt_diagonal(beta + 8, minus_i)), minus_i));
    // the outputs, o = D_E (Q S) + Kq new, rows t and columns j, into this chunk's place of the object of C; and
    // (D_G new)^T for the state
    for (unsigned t = 0; t < XDNA_BLOCKS_T; ++t) {
        const xdna2_pair n  = xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_N + t * XDNA_PAIR_BYTES);
        const xdna2_pair qs = xdna2_gdn_prompt_split(
            xdna2_gdn_prompt_from_floats(sums + XDNA_AT_QS + (head * XDNA_BLOCKS_T + t) * XDNA_LANES), minus_i);
        xdna2_sums sum = xdna2_gdn_prompt_product(xdna2_gdn_prompt_diagonal(e + 8 * t, minus_i), qs);
        sum            = xdna2_gdn_prompt_mac3(sum, xdna2_gdn_prompt_pair_at(pairs, kq + t * XDNA_PAIR_BYTES),
                                               xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_N));
        if (t == 1) {
            sum = xdna2_gdn_prompt_mac3(sum, xdna2_gdn_prompt_pair_at(pairs, kq + 2 * XDNA_PAIR_BYTES), n);
        }
        aie::store_v(out + t * XDNA_LANES, xdna2_gdn_prompt_floats(sum));
        xdna2_gdn_prompt_pair_to(
            pairs, XDNA_AT_GN + (head * XDNA_BLOCKS_T + t) * XDNA_PAIR_BYTES,
            xdna2_gdn_prompt_split(xdna2_gdn_prompt_product(n, xdna2_gdn_prompt_diagonal(g + 8 * t, minus_i)),
                                   minus_i));
    }
}

// S <- e^cs_last S + K^T (D_G new), in two passes with few values alive each (in one, the three parts of the decay,
// the two pairs of (D_G new)^T and those of k^T went in and out of the stack: 50 cycles a group). The decay goes
// through the matrix unit too: the state in three parts of bfp16 (some 21 bits of the largest of every 8 values of a
// row, which are alike: k has norm 1) by e^cs_last on the diagonal in three parts, the six products whose weight is
// 2^-16 or more, in two chains. Lane by lane, as three parts of bf16 by three, it took five registers of sums and
// the compiler did not overlap the steps (30 to 37 cycles a group). in and out are the same state: two pointers
// that the compiler takes for different memory, so that it overlaps the steps of the loop (every step reads and
// writes its own group).
__attribute__((noinline)) void xdna2_gdn_prompt_decay(const float * decay,
                                                      const float * __restrict in_in,
                                                      float * __restrict in_out) {
    const xdna2_block minus_i = xdna2_gdn_prompt_minus_identity();
    for (unsigned h = 0; h < XDNA_HEADS; ++h) {
        xdna2_sums diagonal =
            xdna2_gdn_prompt_from_vector(xdna2_gdn_prompt_diagonal_floats(aie::broadcast<float, XDNA_LANES>(decay[h])));
        const xdna2_block d1        = diagonal.template to_vector<bfp16ebs8>();
        diagonal                    = mac_8x8_8x8T(d1, minus_i, diagonal);
        const xdna2_block d2        = diagonal.template to_vector<bfp16ebs8>();
        diagonal                    = mac_8x8_8x8T(d2, minus_i, diagonal);
        const xdna2_block d3        = diagonal.template to_vector<bfp16ebs8>();
        const float * __restrict in = in_in + h * XDNA_BLOCKS_D * XDNA_LANES;
        float * __restrict out      = in_out + h * XDNA_BLOCKS_D * XDNA_LANES;
#pragma clang loop min_iteration_count(4)
        for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
            xdna2_sums        s     = xdna2_gdn_prompt_from_floats(in + d * XDNA_LANES);
            const xdna2_block s1    = s.template to_vector<bfp16ebs8>();
            s                       = mac_8x8_8x8T(s1, minus_i, s);
            const xdna2_block s2    = s.template to_vector<bfp16ebs8>();
            s                       = mac_8x8_8x8T(s2, minus_i, s);
            const xdna2_block s3    = s.template to_vector<bfp16ebs8>();
            xdna2_sums        sum_a = mul_8x8_8x8T(s1, d1);
            xdna2_sums        sum_b = mul_8x8_8x8T(s1, d2);
            sum_a                   = mac_8x8_8x8T(s2, d1, sum_a);
            sum_b                   = mac_8x8_8x8T(s1, d3, sum_b);
            sum_a                   = mac_8x8_8x8T(s2, d2, sum_a);
            sum_b                   = mac_8x8_8x8T(s3, d1, sum_b);
            aie::store_v(out + d * XDNA_LANES,
                         xdna2_gdn_prompt_floats(aie::add(sum_a, xdna2_gdn_prompt_floats(sum_b))));
        }
    }
}

__attribute__((noinline)) void xdna2_gdn_prompt_update(uint8_t * work1,
                                                       uint8_t * pairs,
                                                       const float * __restrict in_in,
                                                       float * __restrict in_out) {
    for (unsigned h = 0; h < XDNA_HEADS; ++h) {
        const xdna2_pair g0 = xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_GN + (h * XDNA_BLOCKS_T) * XDNA_PAIR_BYTES);
        const xdna2_pair g1 = xdna2_gdn_prompt_pair_at(pairs, XDNA_AT_GN + (h * XDNA_BLOCKS_T + 1) * XDNA_PAIR_BYTES);
        xdna2_reader     kt(xdna2_gdn_prompt_groups(work1, XDNA_AT_KT));
        const float * __restrict in = in_in + h * XDNA_BLOCKS_D * XDNA_LANES;
        float * __restrict out      = in_out + h * XDNA_BLOCKS_D * XDNA_LANES;
#pragma clang loop min_iteration_count(4)
        for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
            const xdna2_pair kt0   = xdna2_gdn_prompt_get(kt);
            const xdna2_pair kt1   = xdna2_gdn_prompt_get(kt);
            xdna2_sums       sum_c = mac_8x8_8x8T(g0.hi, kt0.hi, xdna2_gdn_prompt_from_floats(in + d * XDNA_LANES));
            xdna2_sums       sum_d = mul_8x8_8x8T(g1.hi, kt1.hi);
            sum_c                  = mac_8x8_8x8T(g0.hi, kt0.lo, sum_c);
            sum_d                  = mac_8x8_8x8T(g1.hi, kt1.lo, sum_d);
            sum_c                  = mac_8x8_8x8T(g0.lo, kt0.hi, sum_c);
            sum_d                  = mac_8x8_8x8T(g1.lo, kt1.hi, sum_d);
            aie::store_v(out + d * XDNA_LANES,
                         xdna2_gdn_prompt_floats(aie::add(sum_c, xdna2_gdn_prompt_floats(sum_d))));
        }
    }
}

}  // namespace

extern "C" {

#if defined(XDNA2_GDN_STATE) || defined(XDNA2_GDN_ALL)
void xdna2_gdn_state(uint8_t * object, float * sums, int32_t row_at, int32_t row) {
    int32_t * counter = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(sums) + XDNA_AT_COUNTER);
    if (row_at == 0) {
        *counter = 0;
    }
    if (row_at != row) {
        return;
    }
    // [head][j][d] into groups [head][block of d][8 j][8 d]
    const float * in = reinterpret_cast<const float *>(object);
    for (unsigned h = 0; h < XDNA_HEADS; ++h) {
        for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
            xdna2_floats group;
            for (unsigned j = 0; j < XDNA_ROWS_J; ++j) {
                group.insert(j, aie::load_v<8>(in + (h * XDNA_ROWS_J + j) * XDNA_DIM + 8 * d));
            }
            aie::store_v(sums + XDNA_AT_STATE + (h * XDNA_BLOCKS_D + d) * XDNA_LANES, group);
        }
    }
}

#endif

#if defined(XDNA2_GDN_KQ) || defined(XDNA2_GDN_ALL)
// the first half of a chunk, with its first object: k and q split, the products along d, M and Kq
void xdna2_gdn_kq(uint8_t * in0, float * sums, uint8_t * work0, uint8_t * work1) {
#    if defined(XDNA2_GDN_SKIP_KQ)
    return;  // to measure: the data move without this half
#    endif
    // the core starts in the rounding mode floor; the splits and the products of bf16 want the nearest
    const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
    // XDNA2_GDN_SKIP_<piece>: to measure what every piece takes
#    if !defined(XDNA2_GDN_SKIP_SPLIT)
    xdna2_gdn_prompt_split_inputs(reinterpret_cast<const bfloat16 *>(in0),
                                  reinterpret_cast<const bfloat16 *>(in0 + XDNA_AT_Q), sums, work0, work1);
#    endif
#    if !defined(XDNA2_GDN_SKIP_PRODUCTS)
    xdna2_gdn_prompt_products(work0, work1, sums);
#    endif
#    if !defined(XDNA2_GDN_SKIP_GAMMA)
    xdna2_gdn_prompt_gamma_times(in0, sums);
#    endif
    aie::set_rounding(saved);
}

#endif

#if defined(XDNA2_GDN_REST) || defined(XDNA2_GDN_ALL)
// the second half, with its second object: the inverses, new, the outputs and the state
void xdna2_gdn_rest(uint8_t * in1, float * sums, uint8_t * work1, float * out, int32_t block_j) {
#    if defined(XDNA2_GDN_SKIP_REST)
    return;  // to measure: the data move without this half
#    endif
    const aie::rounding_mode saved   = aie::swap_rounding(aie::rounding_mode::conv_even);
    int32_t *                counter = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(sums) + XDNA_AT_COUNTER);
    const unsigned           chunk   = *counter;
#    if !defined(XDNA2_GDN_SKIP_HEAD)
    for (unsigned h = 0; h < XDNA_HEADS; ++h) {
        xdna2_gdn_prompt_head(h, in1, sums, out + (h * XDNA_CHUNKS_OUT + chunk) * XDNA_CHUNK * XDNA_ROWS_J, block_j);
    }
#    endif
#    if !defined(XDNA2_GDN_SKIP_DECAY)
    xdna2_gdn_prompt_decay(reinterpret_cast<const float *>(in1 + XDNA_AT_DECAY), sums + XDNA_AT_STATE,
                           sums + XDNA_AT_STATE);
#    endif
#    if !defined(XDNA2_GDN_SKIP_UPDATE)
    xdna2_gdn_prompt_update(work1, reinterpret_cast<uint8_t *>(sums), sums + XDNA_AT_STATE, sums + XDNA_AT_STATE);
#    endif
    *counter = (chunk + 1) % XDNA_CHUNKS_OUT;
    aie::set_rounding(saved);
}

#endif

#if defined(XDNA2_GDN_STATE_OUT) || defined(XDNA2_GDN_ALL)
void xdna2_gdn_state_out(float * sums, float * out) {
    for (unsigned h = 0; h < XDNA_HEADS; ++h) {
        for (unsigned d = 0; d < XDNA_BLOCKS_D; ++d) {
            const xdna2_floats group =
                aie::load_v<XDNA_LANES>(sums + XDNA_AT_STATE + (h * XDNA_BLOCKS_D + d) * XDNA_LANES);
            for (unsigned j = 0; j < XDNA_ROWS_J; ++j) {
                aie::store_v(out + (h * XDNA_ROWS_J + j) * XDNA_DIM + 8 * d, group.template extract<8>(j));
            }
        }
    }
}

#endif

}  // extern "C"

#pragma once

#include <cstdint>

namespace ggml_cuda_sm61 {

// Standard PTX lop3.b32 truth-table basis vectors:
//   index = (a_bit << 2) | (b_bit << 1) | c_bit
static constexpr uint8_t LOP3_TA = 0xF0u;
static constexpr uint8_t LOP3_TB = 0xCCu;
static constexpr uint8_t LOP3_TC = 0xAAu;

// (a & b) | c
static constexpr uint8_t LOP3_LUT_AND_OR = uint8_t((LOP3_TA & LOP3_TB) | LOP3_TC); // 0xEA
// (a & ~c) | (b & c) : bitwise mux selecting a where mask==0, b where mask==1
static constexpr uint8_t LOP3_LUT_SELECT = uint8_t((LOP3_TA & uint8_t(~LOP3_TC)) | (LOP3_TB & LOP3_TC)); // 0xD8

static constexpr __host__ __device__ __forceinline__ uint32_t eval_lop3(
        const uint32_t a, const uint32_t b, const uint32_t c, const uint8_t lut) {
    uint32_t out = 0u;
    if (lut & 0x01u) { out |= ~a & ~b & ~c; }
    if (lut & 0x02u) { out |= ~a & ~b &  c; }
    if (lut & 0x04u) { out |= ~a &  b & ~c; }
    if (lut & 0x08u) { out |= ~a &  b &  c; }
    if (lut & 0x10u) { out |=  a & ~b & ~c; }
    if (lut & 0x20u) { out |=  a & ~b &  c; }
    if (lut & 0x40u) { out |=  a &  b & ~c; }
    if (lut & 0x80u) { out |=  a &  b &  c; }
    return out;
}

template <uint8_t lut>
static __device__ __forceinline__ uint32_t lop3_b32(
        const uint32_t a, const uint32_t b, const uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(int(lut)));
    return d;
#else
    return eval_lop3(a, b, c, lut);
#endif
}

template <uint8_t lut, bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ uint32_t sm61_lop3(
        const uint32_t a, const uint32_t b, const uint32_t c) {
    if constexpr (consteval_only) {
        return eval_lop3(a, b, c, lut);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
        return lop3_b32<lut>(a, b, c);
#else
        return eval_lop3(a, b, c, lut);
#endif
    }
}

// Compute (a & mask) | c in a single lop3.b32 instruction.
template <uint32_t mask, bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ uint32_t lop3_and_or(
        const uint32_t a, const uint32_t c) {
    return sm61_lop3<LOP3_LUT_AND_OR, consteval_only>(a, mask, c);
}

// Compute (lo_val & ~mask) | (hi_val & mask) in a single lop3.b32 instruction.
template <bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ uint32_t lop3_select(
        const uint32_t lo_val, const uint32_t hi_val, const uint32_t mask) {
    return sm61_lop3<LOP3_LUT_SELECT, consteval_only>(lo_val, hi_val, mask);
}

// Compute x * ((1u << shift) - 1u) == (x << shift) - x in 2 integer ALU ops (SHL + IADD),
// preventing nvcc on sm_61 from strength-reducing * 63, * 7, * 255 into 16-bit XMAD chains.
template <uint32_t shift>
static __device__ __forceinline__ uint32_t mul_pow2_sub1_ptx(const uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t tmp, out;
    asm("shl.b32 %0, %2, %3;\n\tsub.u32 %1, %0, %2;" : "=&r"(tmp), "=r"(out) : "r"(x), "n"(shift));
    return out;
#else
    return (x << shift) - x;
#endif
}

template <uint32_t shift, bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ uint32_t mul_pow2_sub1(const uint32_t x) {
    if constexpr (consteval_only) {
        return (x << shift) - x;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        return mul_pow2_sub1_ptx<shift>(x);
#else
        return (x << shift) - x;
#endif
    }
}

// Convert Q3_K packed 2-bit low values (aligned at bits [1:0] per byte) and inverted
// hmask bit (aligned at bit 2 of each byte, where 1 indicates subtracting 4) directly
// into signed int8x4 in [-4, 3], eliminating __vsub4 / 0xFCFCFCFC compensation dp4a.
template <bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ int sm61_q3_k_s8x4(
        const uint32_t vl_shifted, const uint32_t vh_inv_shifted) {
    // 0x04 * 63 = 0xFC: sign-extends bit 2 into bits [7:2] per byte without inter-byte carry.
    const uint32_t top6 = mul_pow2_sub1<6, consteval_only>(vh_inv_shifted & 0x04040404u);
    return static_cast<int>(lop3_and_or<0x03030303u, consteval_only>(vl_shifted, top6));
}

// Convert Q6_K / Q3_K-scale 6-bit unsigned offset values ((ql & 0x0F) | (qh & 0x30))
// directly into signed int8x4 (q6 - 32 in [-32, 31]), eliminating __vsub4 / 0xE0E0E0E0 dp4a.
template <bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ int sm61_q6_k_s8x4(
        const uint32_t ql_shifted, const uint32_t qh_shifted_left4) {
    // Bit 5 == 0 -> sign-extend bits [7:5] to 0xE0 (0x20 * 7 = 0xE0, zero inter-byte carry).
    const uint32_t top3    = mul_pow2_sub1<3, consteval_only>((~qh_shifted_left4) & 0x20202020u);
    const uint32_t b4_top3 = lop3_and_or<0x10101010u, consteval_only>(qh_shifted_left4, top3);
    return static_cast<int>(lop3_and_or<0x0F0F0F0Fu, consteval_only>(ql_shifted, b4_top3));
}

// Branchless sign negation for 4 packed strictly positive int8 grid values (1 <= byte <= 127),
// such as iq3xxs_grid (bytes in [4, 62]) and iq3s_grid (bytes in [1, 15]).
// Bit k of sign_nibble (k = 0..3) negates byte k. Zero inter-byte carry because 256 - g in [129, 255].
template <bool consteval_only = false>
static constexpr __host__ __device__ __forceinline__ int sm61_negate_pos_s8x4_nibble(
        const uint32_t grid_pos, const uint32_t sign_nibble) {
    const uint32_t t    = (sign_nibble & 0x03u) | ((sign_nibble & 0x0Cu) << 14);
    const uint32_t s01  = (t * 0x0081u) & 0x01010101u;
    const uint32_t mask = mul_pow2_sub1<8, consteval_only>(s01);
    return static_cast<int>((grid_pos ^ mask) + s01);
}

// Recover 8-bit IQ3_XXS sign byte from 7 stored bits using even-parity 8th sign bit.
static __device__ __forceinline__ uint32_t sm61_iq3xxs_signs8(const uint32_t aux_shifted) {
    const uint32_t v = aux_shifted & 0x7Fu;
#if defined(__CUDA_ARCH__)
    const uint32_t p = __popc(v) & 1u;
#else
    const uint32_t p = static_cast<uint32_t>(__builtin_popcount(v)) & 1u;
#endif
    return v | (p << 7);
}

namespace detail {

static constexpr uint32_t pack_s8x4(const int8_t b0, const int8_t b1, const int8_t b2, const int8_t b3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(b0)) <<  0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) <<  8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

static constexpr bool verify_lop3_primitives() {
    if (LOP3_LUT_AND_OR != 0xEAu || LOP3_LUT_SELECT != 0xD8u) {
        return false;
    }
    if (lop3_select<true>(0x12345678u, 0x9ABCDEF0u, 0xF0F00F0Fu) != ((0x12345678u & ~0xF0F00F0Fu) | (0x9ABCDEF0u & 0xF0F00F0Fu))) {
        return false;
    }
    return true;
}

static constexpr bool verify_q3_k_s8x4() {
    for (int v = 0; v < 8; ++v) {
        const uint32_t vl     = static_cast<uint32_t>(v & 3) * 0x01010101u;
        const uint32_t vh_inv = (v < 4 ? 0x04040404u : 0u);
        const int      got    = sm61_q3_k_s8x4<true>(vl | 0xFCFCFCFCu, vh_inv | 0xFBFBFBFBu);
        const int8_t   exp    = static_cast<int8_t>(v - 4);
        if (static_cast<uint32_t>(got) != pack_s8x4(exp, exp, exp, exp)) {
            return false;
        }
    }
    return true;
}

static constexpr bool verify_q6_k_s8x4() {
    for (int v = 0; v < 64; ++v) {
        const uint32_t ql  = static_cast<uint32_t>(v & 0x0F) * 0x01010101u;
        const uint32_t qh4 = static_cast<uint32_t>(v & 0x30) * 0x01010101u;
        const int      got = sm61_q6_k_s8x4<true>(ql | 0xF0F0F0F0u, qh4 | 0xCFCFCFCFu);
        const int8_t   exp = static_cast<int8_t>(v - 32);
        if (static_cast<uint32_t>(got) != pack_s8x4(exp, exp, exp, exp)) {
            return false;
        }
    }
    return true;
}

static constexpr bool verify_negate_grid_word(const uint32_t grid) {
    const int8_t b0 = static_cast<int8_t>(static_cast<uint8_t>((grid >>  0) & 0xFFu));
    const int8_t b1 = static_cast<int8_t>(static_cast<uint8_t>((grid >>  8) & 0xFFu));
    const int8_t b2 = static_cast<int8_t>(static_cast<uint8_t>((grid >> 16) & 0xFFu));
    const int8_t b3 = static_cast<int8_t>(static_cast<uint8_t>((grid >> 24) & 0xFFu));
    for (uint32_t sn = 0; sn < 16u; ++sn) {
        const int got = sm61_negate_pos_s8x4_nibble<true>(grid, sn | 0xFFFFFFF0u);
        const uint32_t exp = pack_s8x4(
            (sn & 1u) ? -b0 : b0,
            (sn & 2u) ? -b1 : b1,
            (sn & 4u) ? -b2 : b2,
            (sn & 8u) ? -b3 : b3);
        if (static_cast<uint32_t>(got) != exp) {
            return false;
        }
    }
    return true;
}

static_assert(verify_lop3_primitives(), "sm61 lop3 LUT verification failed");
static_assert(verify_q3_k_s8x4(), "sm61 Q3_K s8x4 conversion verification failed");
static_assert(verify_q6_k_s8x4(), "sm61 Q6_K s8x4 conversion verification failed");
static_assert(verify_negate_grid_word(0x3e1c0c04u), "sm61 IQ3_XXS grid negation verification failed");
static_assert(verify_negate_grid_word(0x0f070301u), "sm61 IQ3_S grid negation verification failed");

} // namespace detail

} // namespace ggml_cuda_sm61

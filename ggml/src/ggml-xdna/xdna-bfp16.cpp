#include "xdna-bfp16.h"

#include <cmath>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#endif

namespace {

const uint32_t XDNA_EXPONENT_MASK  = 0xff;  // of a 32-bit float, after shifting it down
const uint32_t XDNA_EXPONENT_SHIFT = 23;
const uint32_t XDNA_FRACTION_MASK  = 0x7fffff;
const uint32_t XDNA_HIDDEN_BIT     = 0x800000;  // the leading 1 of a normal float
const int      XDNA_MANTISSA_SHIFT = 17;        // from the 24 bits of a float to 7 bits and a sign
const int      XDNA_EXPONENT_BIAS  = 133;       // a mantissa of 1 with this exponent is 1.0

// What a mantissa of 1 is worth with every exponent a block can have. A mantissa times it is exact: both are
// powers of two times a small integer, and the product is the value std::ldexp gives, also when it is denormal.
struct xdna_bfp16_scales {
    float scales_arr[256];

    xdna_bfp16_scales() {
        for (int i = 0; i < 256; i++) {
            scales_arr[i] = std::ldexp(1.0f, i - XDNA_EXPONENT_BIAS);
        }
    }
};

const xdna_bfp16_scales XDNA_SCALES;

}  // namespace

bool xdna_bfp16_encode(const float * values, uint8_t * block, xdna_rounding rounding) {
    uint32_t bits[XDNA_BFP16_VALUES];
    std::memcpy(bits, values, sizeof(bits));

    uint32_t largest = 0;
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        const uint32_t exponent = (bits[i] >> XDNA_EXPONENT_SHIFT) & XDNA_EXPONENT_MASK;
        if (exponent == XDNA_EXPONENT_MASK) {
            return false;  // infinity or not a number
        }
        largest = exponent > largest ? exponent : largest;
    }

    block[0] = uint8_t(largest);
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        const uint32_t exponent = (bits[i] >> XDNA_EXPONENT_SHIFT) & XDNA_EXPONENT_MASK;
        const bool     negative = (bits[i] >> 31) != 0;
        const uint32_t fraction = (bits[i] & XDNA_FRACTION_MASK) | (exponent != 0 ? XDNA_HIDDEN_BIT : 0);
        const int      shift    = int(largest - exponent);  // how far below the largest value of the block it is
        int32_t        mantissa = 0;
        if (rounding == XDNA_ROUNDING_NEAREST) {
            // the quotient of a 24-bit integer by a power of two is exact in a double, so this rounds only once
            const double is_signed = negative ? -double(fraction) : double(fraction);
            const int    down      = XDNA_MANTISSA_SHIFT + shift < 62 ? XDNA_MANTISSA_SHIFT + shift : 62;
            mantissa               = int32_t(std::nearbyint(std::ldexp(is_signed, -down)));
            mantissa               = mantissa > 127 ? 127 : (mantissa < -128 ? -128 : mantissa);
        } else if (shift >= 32) {
            mantissa = negative ? -1 : 0;
        } else {
            // two's complement in 32 bits, its byte at the mantissa shift, and then down by the distance, keeping the
            // sign: both shifts round towards minus infinity
            const uint32_t complement = negative ? uint32_t(0) - fraction : fraction;
            mantissa                  = int32_t(int8_t(uint8_t(complement >> XDNA_MANTISSA_SHIFT)));
            mantissa >>= shift < 31 ? shift : 31;
        }
        block[1 + i] = uint8_t(int8_t(mantissa));
    }
    return true;
}

namespace {

// One block, rounded to the nearest, with integers only. A mantissa is the 24 bits of the value (its fraction
// and the leading 1 of a normal float) over a power of two, rounded to the nearest and, half way, to the even
// one: the quotient, plus 1 when what is left over is more than half the divisor, or exactly half with an odd
// quotient. Past a divisor of 2 to the 25 the result is always 0, so the shift is held at 31. The loops are over
// the 8 values of the block, for the compiler to do them at once.
inline bool xdna_bfp16_encode_nearest_block(const float * values, uint8_t * block) {
    uint32_t bits[XDNA_BFP16_VALUES];
    uint32_t exponents[XDNA_BFP16_VALUES];
    std::memcpy(bits, values, sizeof(bits));

    uint32_t largest = 0;
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        exponents[i] = (bits[i] >> XDNA_EXPONENT_SHIFT) & XDNA_EXPONENT_MASK;
        largest      = exponents[i] > largest ? exponents[i] : largest;
    }
    if (largest == XDNA_EXPONENT_MASK) {
        return false;  // infinity or not a number
    }

    int32_t mantissas[XDNA_BFP16_VALUES];
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        const uint32_t fraction  = (bits[i] & XDNA_FRACTION_MASK) | (exponents[i] != 0 ? XDNA_HIDDEN_BIT : 0);
        uint32_t       down      = uint32_t(XDNA_MANTISSA_SHIFT) + largest - exponents[i];
        down                     = down < 31 ? down : 31;
        const uint32_t quotient  = fraction >> down;
        const uint32_t rest      = fraction & ((uint32_t(1) << down) - 1);
        const uint32_t half      = uint32_t(1) << (down - 1);
        const uint32_t up        = (rest > half ? 1u : 0u) | ((rest == half ? 1u : 0u) & quotient);
        const int32_t  rounded   = int32_t(quotient + up);
        const int32_t  is_signed = (bits[i] >> 31) != 0 ? -rounded : rounded;
        mantissas[i]             = is_signed > 127 ? 127 : is_signed;
    }
    block[0] = uint8_t(largest);
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        block[1 + i] = uint8_t(int8_t(mantissas[i]));
    }
    return true;
}

}  // namespace

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    define XDNA_BFP16_AVX2 1

namespace {

// the largest exponents from which a block goes by the product of floats (xdna_bfp16_encode_nearest_avx2), and the
// biased exponent of 2 to the power of (133 - largest) is this minus the largest
const uint32_t XDNA_FAST_LARGEST = 8;
const uint32_t XDNA_SCALE_BIAS   = 133 + 127;

// The same, with the 8 values of a block in one 256-bit register. With scales, the values of block i are first
// (value * scales[i]) * in_weights[j], two products of floats in that order as the scalar code does them (an RMS norm and
// its weights, ggml-xdna), so the blocks are the same bit for bit; before, the products went one value at a
// time into a temporary (the library is built for the baseline of x86-64).
__attribute__((target("avx2"))) bool xdna_bfp16_encode_nearest_avx2(const float * values,
                                                                    size_t        stride,
                                                                    uint32_t      count,
                                                                    uint8_t *     blocks,
                                                                    const float * scales     = nullptr,
                                                                    const float * in_weights = nullptr) {
    const __m256i one        = _mm256_set1_epi32(1);
    const __m256i exponent   = _mm256_set1_epi32(int(XDNA_EXPONENT_MASK));
    const __m256i k_fraction = _mm256_set1_epi32(int(XDNA_FRACTION_MASK));
    const __m256i hidden     = _mm256_set1_epi32(int(XDNA_HIDDEN_BIT));
    const __m256i shift      = _mm256_set1_epi32(XDNA_MANTISSA_SHIFT);
    const __m256i shift_max  = _mm256_set1_epi32(31);
    const __m256i top        = _mm256_set1_epi32(127);
    const __m256  weights    = scales != nullptr ? _mm256_loadu_ps(in_weights) : _mm256_setzero_ps();
    bool          finite     = true;
    for (uint32_t i = 0; i < count; i++) {
        __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(values + i * stride));
        if (scales != nullptr) {
            const __m256 scaled = _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_set1_ps(scales[i]));
            bits                = _mm256_castps_si256(_mm256_mul_ps(scaled, weights));
        }
        const __m256i exponents = _mm256_and_si256(_mm256_srli_epi32(bits, int(XDNA_EXPONENT_SHIFT)), exponent);
        // the largest exponent of the 8
        __m128i       max = _mm_max_epu32(_mm256_castsi256_si128(exponents), _mm256_extracti128_si256(exponents, 1));
        max               = _mm_max_epu32(max, _mm_shuffle_epi32(max, _MM_SHUFFLE(1, 0, 3, 2)));
        max               = _mm_max_epu32(max, _mm_shuffle_epi32(max, _MM_SHUFFLE(2, 3, 0, 1)));
        const uint32_t largest = uint32_t(_mm_cvtsi128_si32(max));
        if (largest == XDNA_EXPONENT_MASK) {
            finite = false;  // infinity or not a number
            continue;
        }
        __m256i mantissas;
        if (largest >= XDNA_FAST_LARGEST) {
            // a mantissa is the value times 2 to the power of (133 - the largest exponent), rounded to the
            // nearest and, half way, to the even one: the product by a power of two is exact (it is under 128 in magnitude,
            // and what falls under the normal floats is far under a half, 0 either way) and the conversion rounds so in the
            // default mode of the processor; the packs below hold +128 at +127 as the integers do. The same bytes as the
            // integers below, which a denormal value can only change with a largest exponent under 8.
            const __m256 scale =
                _mm256_castsi256_ps(_mm256_set1_epi32(int((XDNA_SCALE_BIAS - largest) << XDNA_EXPONENT_SHIFT)));
            mantissas = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_castsi256_ps(bits), scale));
        } else {
            // the 24 bits of every value: its fraction and, when it is a normal float, the leading 1
            const __m256i normal   = _mm256_andnot_si256(_mm256_cmpeq_epi32(exponents, _mm256_setzero_si256()), hidden);
            const __m256i fraction = _mm256_or_si256(_mm256_and_si256(bits, k_fraction), normal);
            // how far down each one goes, held at 31
            const __m256i down     = _mm256_min_epu32(
                _mm256_add_epi32(_mm256_sub_epi32(_mm256_set1_epi32(int(largest)), exponents), shift), shift_max);
            const __m256i quotient = _mm256_srlv_epi32(fraction, down);
            const __m256i rest     = _mm256_sub_epi32(fraction, _mm256_sllv_epi32(quotient, down));
            const __m256i half     = _mm256_sllv_epi32(one, _mm256_sub_epi32(down, one));
            // one more when what is left is over half, or exactly half with an odd quotient (both are under 2 to the 31)
            const __m256i up       = _mm256_or_si256(_mm256_and_si256(_mm256_cmpgt_epi32(rest, half), one),
                                                     _mm256_and_si256(_mm256_cmpeq_epi32(rest, half), quotient));
            // the sign of the value, and a mantissa that would be +128 stays at +127
            mantissas              = _mm256_add_epi32(quotient, _mm256_and_si256(up, one));
            mantissas              = _mm256_sign_epi32(mantissas, _mm256_or_si256(bits, one));
            mantissas              = _mm256_min_epi32(mantissas, top);
        }
        // from 32 bits to 8: the packs work on each half of the register, values 0 to 3 and 4 to 7
        const __m256i words = _mm256_packs_epi32(mantissas, mantissas);
        const __m256i bytes = _mm256_packs_epi16(words, words);
        const int32_t low   = _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes));
        const int32_t high  = _mm_cvtsi128_si32(_mm256_extracti128_si256(bytes, 1));
        uint8_t *     block = blocks + size_t(i) * XDNA_BFP16_BYTES;
        block[0]            = uint8_t(largest);
        std::memcpy(block + 1, &low, sizeof(low));
        std::memcpy(block + 5, &high, sizeof(high));
    }
    return finite;
}

}  // namespace
#endif

bool xdna_bfp16_encode_nearest(const float * values, size_t stride, uint32_t count, uint8_t * blocks) {
#ifdef XDNA_BFP16_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx2) {
        return xdna_bfp16_encode_nearest_avx2(values, stride, count, blocks);
    }
#endif
    bool finite = true;
    for (uint32_t i = 0; i < count; i++) {
        finite &= xdna_bfp16_encode_nearest_block(values + i * stride, blocks + size_t(i) * XDNA_BFP16_BYTES);
    }
    return finite;
}

bool xdna_bfp16_encode_nearest_normed(const float * values,
                                      size_t        stride,
                                      uint32_t      count,
                                      const float * scales,
                                      const float * weights,
                                      uint8_t *     blocks) {
#ifdef XDNA_BFP16_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx2) {
        return xdna_bfp16_encode_nearest_avx2(values, stride, count, blocks, scales, weights);
    }
#endif
    bool finite = true;
    for (uint32_t i = 0; i < count; i++) {
        float normed[XDNA_BFP16_VALUES];
        for (uint32_t j = 0; j < XDNA_BFP16_VALUES; j++) {
            normed[j] = (values[i * stride + j] * scales[i]) * weights[j];
        }
        finite &= xdna_bfp16_encode_nearest_block(normed, blocks + size_t(i) * XDNA_BFP16_BYTES);
    }
    return finite;
}

void xdna_bfp16_decode(const uint8_t * block, float * values) {
    const float scale = XDNA_SCALES.scales_arr[block[0]];
    for (uint32_t i = 0; i < XDNA_BFP16_VALUES; i++) {
        values[i] = float(int8_t(block[1 + i])) * scale;
    }
}

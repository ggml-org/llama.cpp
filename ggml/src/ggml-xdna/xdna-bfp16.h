#pragma once

// AIE2P bfp16ebs8 block floating-point codecs (8 signed 8-bit mantissas sharing one 8-bit exponent in 9 bytes) and bf16/fp16 scalar helpers.

#include <cstddef>
#include <cstdint>
#include <cstring>

const uint32_t XDNA_BFP16_VALUES = 8;  // values of a block
const uint32_t XDNA_BFP16_BYTES  = 9;  // bytes of a block

// what a mantissa becomes when the value has more bits than it holds
enum xdna_rounding {
    XDNA_ROUNDING_FLOOR,    // towards minus infinity: what the encoder of mlir-aie does by default
    XDNA_ROUNDING_NEAREST,  // to the nearest, ties to even; a mantissa that would be +128 stays at +127
};

// Encodes 8 values into a block. False when one of them is not finite: the block is then not written.
bool xdna_bfp16_encode(const float * values, uint8_t * block, xdna_rounding rounding);

// Encode count blocks of 8 floats (strided by stride floats) to bfp16ebs8 using round-to-nearest-even; returns false on non-finite input.
bool xdna_bfp16_encode_nearest(const float * values, size_t stride, uint32_t count, uint8_t * blocks);

// Encode count blocks with fused row RMS norm scale and column norm weight ((values[i * stride + j] * scales[i]) * weights[j]).
bool xdna_bfp16_encode_nearest_normed(const float * values,
                                      size_t        stride,
                                      uint32_t      count,
                                      const float * scales,
                                      const float * weights,
                                      uint8_t *     blocks);

// the 8 values a block holds
void xdna_bfp16_decode(const uint8_t * block, float * values);

// bfloat16, how an overlay can give C back: the upper 16 bits of a 32-bit float, 8 bits of mantissa.

// The bfloat16 nearest to value, ties to even, as the cores round in the mode conv_even; a NaN stays a NaN.
inline uint16_t xdna_bf16_from_float(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x40);  // a quiet NaN
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

inline float xdna_bf16_to_float(uint16_t in_value) {
    const uint32_t bits  = uint32_t(in_value) << 16;
    float          value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// an IEEE half-precision float (the d and dmin of Q4_K) as a 32-bit float
inline float xdna_half_to_float(uint16_t half) {
    const uint32_t sign     = uint32_t(half & 0x8000) << 16;
    const uint32_t exponent = (half >> 10) & 0x1f;
    uint32_t       mantissa = half & 0x3ff;
    uint32_t       bits     = 0;
    if (exponent == 0x1f) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else if (exponent != 0) {
        bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    } else if (mantissa != 0) {
        // subnormal: normalise it
        uint32_t shift = 0;
        while ((mantissa & 0x400) == 0) {
            mantissa <<= 1;
            shift++;
        }
        bits = sign | ((113 - shift) << 23) | ((mantissa & 0x3ff) << 13);
    } else {
        bits = sign;
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

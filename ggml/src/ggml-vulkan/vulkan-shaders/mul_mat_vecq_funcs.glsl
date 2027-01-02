#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "int8_decode.glsl"

// load_a_tile() loads and decodes the K_PER_ITER values of a row that go with cache_b_qs, and dot_a_tile() multiplies them with it.

#if A_BIAS > 0 && !defined(SCALES16)
// The sums in B correct for the bias. That takes less work than subtracting it from the values.
#define SUM_BIAS
#define DECODE_A decode_unsigned_a
#else
#define DECODE_A decode_a
#endif

#if defined(SCALES16)
const uint NUM_SCALES = K_PER_ITER / 16;
#else
const uint NUM_SCALES = 1;
#endif

struct a_tile {
    int32_t qs[K_PER_ITER / 4];
    float scales[NUM_SCALES];
#if defined(HAS_MIN) || defined(MINS16)
    float min_;
#endif
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint block = block_of(ib_a), group = group_of(ib_a);

    a_tile t;
#if K_PER_ITER == 8
    const ivec2 words = ivec2(DECODE_A(block, group, iqs));
    t.qs[0] = words.x;
    t.qs[1] = words.y;
#else
    [[unroll]] for (uint pair = 0; pair < K_PER_ITER / 8; ++pair) {
        const ivec2 words = ivec2(DECODE_A(block, group, iqs * (K_PER_ITER / 8) + pair));
        t.qs[word_index(pair, 0)] = words.x;
        t.qs[word_index(pair, 1)] = words.y;
    }
#endif
#if defined(SCALES16)
    [[unroll]] for (uint s = 0; s < NUM_SCALES; ++s) {
        t.scales[s] = scale16_a(block, group * 2 + iqs + s);
    }
#else
    t.scales[0] = scale_a(block, group);
#endif
#if defined(MINS16)
    t.min_ = min16_a(block, group * 2 + iqs);
#elif defined(HAS_MIN)
    t.min_ = min_a(block, group);
#endif
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    float sum = 0;
    const uint words = K_PER_ITER / 4 / NUM_SCALES;
    [[unroll]] for (uint s = 0; s < NUM_SCALES; ++s) {
        int32_t q_sum = 0;
        [[unroll]] for (uint i = s * words; i < (s + 1) * words; ++i) {
            q_sum += dotPacked4x8EXT(t.qs[i], cache_b_qs[i]);
        }
        sum += t.scales[s] * float(q_sum);
    }
    // cache_b_ds.y is the sum of the 32 values of the block of B, so each call for the block adds its share.
    const float b_share = cache_b_ds.y * (K_PER_ITER / 32.0);
#ifdef SUM_BIAS
    float result = cache_b_ds.x * sum - t.scales[0] * A_BIAS * b_share;
#else
    float result = cache_b_ds.x * sum;
#endif
#if defined(MINS16)
    // The sums in B are for 32 values.
    int32_t b_sum = 0;
    [[unroll]] for (uint i = 0; i < K_PER_ITER / 4; ++i) {
        b_sum += dotPacked4x8EXT(0x01010101, cache_b_qs[i]);
    }
    result += cache_b_ds.x * t.min_ * float(b_sum);
#elif defined(HAS_MIN)
    result += t.min_ * b_share;
#endif
    return FLOAT_TYPE(result);
}

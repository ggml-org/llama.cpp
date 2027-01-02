// The dot products of 16-value NVFP4 sub-blocks.
// A sub-block is two words, each with the values k to k + 3 in the low nibbles of its bytes and k + 8 to k + 11 in the high nibbles.
// The arrays here have the values i and i + 8 in element i, because they share a byte.

// Unpacks word k of a sub-block, without the scale
void nvfp4_unpack(inout vec2 v[8], const uint k, const uint word) {
#ifdef USE_OCP_FP4
    // Converting whole bytes takes half the conversion instructions of extracting each value
    const u16vec2 half_words = unpack16(word);
    const vec4 v01 = vec4(unpackFloat4xfe2m1EXT(half_words.x));
    const vec4 v23 = vec4(unpackFloat4xfe2m1EXT(half_words.y));
    v[k*4]     = v01.xy;
    v[k*4 + 1] = v01.zw;
    v[k*4 + 2] = v23.xy;
    v[k*4 + 3] = v23.zw;
#else
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint q = (word >> (8 * j)) & 0xFF;
        v[k*4 + j] = vec2(kvalues_mxfp4[q & 0xF], kvalues_mxfp4[q >> 4]) * 0.5;
    }
#endif
}

// Sets the vector values for word k: lo is k to k + 3, and hi is k + 8 to k + 11
void nvfp4_set_b(inout vec2 b[8], const uint k, const vec4 lo, const vec4 hi) {
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        b[k*4 + l] = vec2(lo[l], hi[l]);
    }
}

float nvfp4_dot(const vec2 b[8], const vec2 v[8]) {
    vec2 sum = b[0] * v[0];
    [[unroll]] for (uint i = 1; i < 8; ++i) {
        sum = fma(b[i], v[i], sum);
    }
    return sum.x + sum.y;
}

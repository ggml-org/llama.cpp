#if !defined(DATA_A_F32) && !defined(DATA_A_F16)
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif

#include "types.glsl"

#if defined(DATA_A_F32)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return data_a[a_offset + ib];
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(data_a[a_offset + ib], data_a[a_offset + ib + 1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a[a_offset + ib    ], data_a[a_offset + ib + 1],
                data_a[a_offset + ib + 2], data_a[a_offset + ib + 3]);
}
vec4 dequantize4_aligned(uint ib, uint iqs, uint a_offset) {
    return data_a_v4[(a_offset + ib) / 4];
}

#endif

#if defined(DATA_A_F16)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return data_a[a_offset + ib];
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(data_a[a_offset + ib], data_a[a_offset + ib + 1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a[a_offset + ib    ], data_a[a_offset + ib + 1],
                data_a[a_offset + ib + 2], data_a[a_offset + ib + 3]);
}
vec4 dequantize4_aligned(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a_v4[(a_offset + ib) / 4]);
}
#endif

#if defined(DATA_A_BF16)
#ifdef USE_NATIVE_BF16
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return FLOAT_TYPE(data_a[a_offset + ib]);
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(data_a[a_offset + ib], data_a[a_offset + ib + 1]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a[a_offset + ib    ], data_a[a_offset + ib + 1],
                data_a[a_offset + ib + 2], data_a[a_offset + ib + 3]);
}
vec4 dequantize4_aligned(uint ib, uint iqs, uint a_offset) {
    return vec4(data_a_v4[(a_offset + ib) / 4]);
}
#else
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return bf16_to_fp32(data_a[a_offset + ib]);
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(bf16_to_fp32(data_a[a_offset + ib]), bf16_to_fp32(data_a[a_offset + ib + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    return vec4(bf16_to_fp32(data_a[a_offset + ib    ]), bf16_to_fp32(data_a[a_offset + ib + 1]),
                bf16_to_fp32(data_a[a_offset + ib + 2]), bf16_to_fp32(data_a[a_offset + ib + 3]));
}
vec4 dequantize4_aligned(uint ib, uint iqs, uint a_offset) {
    return bf16_to_fp32(uvec4(data_a_v4[(a_offset + ib) / 4]));
}
#endif
#endif

#if defined(DATA_A_Q4_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return (vec2(vui & 0xF, vui >> 4) - 8.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return (vec4(vui & 0xF, (vui >> 4) & 0xF, (vui >> 8) & 0xF, vui >> 12) - 8.0f);
}
#endif

#if defined(DATA_A_Q4_1)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2(vui & 0xF, vui >> 4);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4(vui & 0xF, (vui >> 4) & 0xF, (vui >> 8) & 0xF, vui >> 12);
}
#endif

#if defined(DATA_A_Q5_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = uint(data_a[a_offset + ib].qh[1]) << 16 | data_a[a_offset + ib].qh[0];
    const ivec2 qh = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return (vec2((vui & 0xF) | qh.x, (vui >> 4) | qh.y) - 16.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = uint(data_a_packed16[a_offset + ib].qh[1]) << 16 | data_a_packed16[a_offset + ib].qh[0];
    const ivec2 qh0 = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const ivec2 qh1 = ivec2(((uint_qh >> (iqs + 1)) << 4) & 0x10, (uint_qh >> (iqs + 13)) & 0x10);
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return (vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y) - 16.0f);
}
#endif

#if defined(DATA_A_Q5_1)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = data_a[a_offset + ib].qh;
    const ivec2 qh = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2((vui & 0xF) | qh.x, (vui >> 4) | qh.y);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint uint_qh = data_a_packed16[a_offset + ib].qh;
    const ivec2 qh0 = ivec2(((uint_qh >> iqs) << 4) & 0x10, (uint_qh >> (iqs + 12)) & 0x10);
    const ivec2 qh1 = ivec2(((uint_qh >> (iqs + 1)) << 4) & 0x10, (uint_qh >> (iqs + 13)) & 0x10);
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4((vui & 0xF) | qh0.x, ((vui >> 4) & 0xF) | qh0.y, ((vui >> 8) & 0xF) | qh1.x, (vui >> 12) | qh1.y);
}
#endif

#if defined(DATA_A_Q8_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(int(data_a[a_offset + ib].qs[iqs]), int(data_a[a_offset + ib].qs[iqs + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const i8vec2 v0 = unpack8(int32_t(data_a_packed16[a_offset + ib].qs[iqs/2])).xy; // vec4 used due to #12147
    const i8vec2 v1 = unpack8(int32_t(data_a_packed16[a_offset + ib].qs[iqs/2 + 1])).xy;
    return vec4(v0.x, v0.y, v1.x, v1.y);
}
#endif

#if defined(DATA_A_Q1_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 8u]) >> (iqs % 8u);
    return vec2(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 8u]) >> (iqs % 8u);
    return vec4(
        (bits & 1u) != 0u ? 1.0f : -1.0f,
        (bits & 2u) != 0u ? 1.0f : -1.0f,
        (bits & 4u) != 0u ? 1.0f : -1.0f,
        (bits & 8u) != 0u ? 1.0f : -1.0f);
}
#endif

#if defined(DATA_A_Q2_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 4u]) >> (2u * (iqs % 4u));
    return vec2(bits & 3u, (bits >> 2u) & 3u) - 1.0f;
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint bits = uint(data_a[a_offset + ib].qs[iqs / 4u]);
    return vec4(bits & 3u, (bits >> 2u) & 3u, (bits >> 4u) & 3u, bits >> 6u) - 1.0f;
}
#endif

#if defined(DATA_A_IQ1_S)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = iqs / 8;
    const int i8 = int(iqs % 8);
    const uint qh = data_a[a_offset + ib].qh[ib32];
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const float dl = float(2 * bitfieldExtract(qh, 12, 3) + 1);
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const uint idxhi = bitfieldExtract(qh, 3 * int(ib8 & 3), 3);
    const int16_t grid = int16_t(iq1s_grid[qs | (idxhi << 8)]);
    // Signed bitfield extract.
    const ivec2 gvec = ivec2(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2)
    );
    return dl * (vec2(gvec) + delta);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = iqs / 8;
    const int i8 = int(iqs % 8);
    const uint qh = data_a[a_offset + ib].qh[ib32];
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const float dl = 2 * bitfieldExtract(qh, 12, 3) + 1;
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | (bitfieldExtract(qh, 3 * int(ib8 & 3), 3) << 8)]);
    // Signed bitfield extract.
    const ivec4 gvec = ivec4(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2),
      bitfieldExtract(grid, 2 * (i8 + 2), 2),
      bitfieldExtract(grid, 2 * (i8 + 3), 2)
    );
    return dl * (vec4(gvec) + delta);
}
#endif

#if defined(DATA_A_IQ1_M)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib8 = iqs / 8;
    const uint ib16 = iqs / 16;
    const int i8 = int(iqs % 8);
    const uint sc = data_a[a_offset + ib].scales[iqs / 64];
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const uint qh = uint(data_a[a_offset + ib].qh[ib16]) >> (4 * (ib8 & 1));
    const float dl = 2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1;
    const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7) << 8)]);
    // Signed bitfield extract.
    const ivec2 gvec = ivec2(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2)
    );
    return dl * (vec2(gvec) + delta);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib8 = iqs / 8;
    const uint ib16 = iqs / 16;
    const int i8 = int(iqs % 8);
    const uint sc = data_a[a_offset + ib].scales[iqs / 64];
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const uint qh = uint(data_a[a_offset + ib].qh[ib16]) >> (4 * (ib8 & 1));
    const float dl = 2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1;
    const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;
    const int16_t grid = int16_t(iq1s_grid[qs | ((qh & 7) << 8)]);
    // Signed bitfield extract.
    const ivec4 gvec = ivec4(
      bitfieldExtract(grid, 2 * (i8), 2),
      bitfieldExtract(grid, 2 * (i8 + 1), 2),
      bitfieldExtract(grid, 2 * (i8 + 2), 2),
      bitfieldExtract(grid, 2 * (i8 + 3), 2)
    );
    return dl * (vec4(gvec) + delta);
}
#endif

#if defined(DATA_A_IQ2_XXS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = (iqs / 8) % 4;
    const uint qs = data_a[a_offset + ib].qs[8 * ib32 + ib8];
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[4 * ib32 + 2],
        data_a_packed16[a_offset + ib].qs[4 * ib32 + 3]));
    const float db = 0.25 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xxs_grid[qs][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = (iqs / 8) % 4;
    const uint qs = data_a[a_offset + ib].qs[8 * ib32 + ib8];
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[4 * ib32 + 2],
        data_a_packed16[a_offset + ib].qs[4 * ib32 + 3]));
    const float db = 0.25 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * int(ib8), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xxs_grid[qs][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ2_XS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint scale = (uint(data_a[a_offset + ib].scales[iqs / 32]) >> (4 * ((iqs / 16) & 1))) & 0xf;
    const uint qs = data_a[a_offset + ib].qs[iqs / 8];
    const float db = 0.25 * (0.5 + scale);
    const uint sign7 = qs >> 9;
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xs_grid[qs & 511][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint scale = (uint(data_a[a_offset + ib].scales[iqs / 32]) >> (4 * ((iqs / 16) & 1))) & 0xf;
    const uint qs = data_a[a_offset + ib].qs[iqs / 8];
    const float db = 0.25 * (0.5 + scale);
    const uint sign7 = qs >> 9;
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq2xs_grid[qs & 511][(iqs % 8) / 4] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ2_S)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = iqs / 8;

    const uint scale = (uint(data_a[a_offset + ib].scales[ib32]) >> (4 * ((iqs / 16) & 1))) & 0xf;
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const uint qh = data_a[a_offset + ib].qh[ib32];
    const uint qhshift = 2 * (ib8 % 4);
    const uint sign = uint(data_a[a_offset + ib].qs[QUANT_K / 8 + ib8]) >> (iqs % 8);

    const float db = 0.25 * (0.5 + scale);
    const u8vec4 grid = unpack8(iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)][(iqs % 8) / 4]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid[iqs % 4] * (sign0 ? -1.0 : 1.0),
        grid[(iqs % 4) + 1] * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint ib8 = iqs / 8;

    const uint scale = (uint(data_a[a_offset + ib].scales[ib32]) >> (4 * ((iqs / 16) & 1))) & 0xf;
    const uint qs = data_a[a_offset + ib].qs[ib8];
    const uint qh = data_a[a_offset + ib].qh[ib32];
    const uint qhshift = 2 * (ib8 % 4);
    const uint sign = uint(data_a[a_offset + ib].qs[QUANT_K / 8 + ib8]) >> (iqs % 8);

    const float db = 0.25 * (0.5 + scale);
    const u8vec4 grid = unpack8(iq2s_grid[qs | ((qh << (8 - qhshift)) & 0x300)][(iqs % 8) / 4]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ3_XXS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4;
    const uint ib32 = iqs / 32;
    const uint is = QUANT_K / 4 + 4 * ib32;
    const uint qs = data_a[a_offset + ib].qs[ib4];
    // Scales are stored as packed 7+7+7+7+4 bits (4 sign tuples and 1 int4 scale)
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[is / 2],
        data_a_packed16[a_offset + ib].qs[is / 2 + 1]));
    const float db = 0.5 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * (int(ib4 / 2) % 4), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq3xxs_grid[qs] >> (8 * (iqs % 4)));
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    return db * vec2(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4;
    const uint ib32 = iqs / 32;
    const uint is = QUANT_K / 4 + 4 * ib32;
    // Read the grid index byte from a 16-bit word, so that the neighboring 4 values share the load.
    const uint qs = (uint(data_a_packed16[a_offset + ib].qs[ib4 / 2]) >> (8 * (ib4 % 2))) & 0xFF;
    const uint signs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[is / 2],
        data_a_packed16[a_offset + ib].qs[is / 2 + 1]));
    const float db = 0.5 * (0.5 + (signs >> 28));
    const uint sign7 = bitfieldExtract(signs, 7 * (int(ib4 / 2) % 4), 7);
    // Add parity bit
    const uint sign8 = sign7 | (bitCount(sign7) << 7);
    const uint sign = sign8 >> (iqs % 8);
    const u8vec4 grid = unpack8(iq3xxs_grid[qs]);
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    return db * vec4(
        grid.x * (sign0 ? -1.0 : 1.0),
        grid.y * (sign1 ? -1.0 : 1.0),
        grid.z * (sign2 ? -1.0 : 1.0),
        grid.w * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ3_S)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint qs = data_a[a_offset + ib].qs[iqs / 4];
    const uint qh = data_a[a_offset + ib].qh[iqs / 32];
    const uint sign = uint(data_a[a_offset + ib].signs[iqs / 8]) >> (iqs % 8);
    const uint scale = data_a[a_offset + ib].scales[iqs / 64];
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    const float db = 1 + 2 * ((scale >> (4 * ((iqs / 32) & 1))) & 0xf);
    const uint32_t grid = iq3s_grid[qs | ((qh << (8 - ((iqs / 4) % 8))) & 256)] >> (8 * (iqs % 4));
    return db * vec2(
        int(grid & 0xFF) * (sign0 ? -1.0 : 1.0),
        int((grid >> 8) & 0xFF) * (sign1 ? -1.0 : 1.0)
    );
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib4 = iqs / 4;
    const uint ib32 = iqs / 32;
    const uint qs = data_a[a_offset + ib].qs[ib4];
    const uint qh = data_a[a_offset + ib].qh[ib32];
    const uint sign = uint(data_a[a_offset + ib].signs[iqs / 8]) >> (iqs % 8);
    const uint scale = data_a[a_offset + ib].scales[ib32 / 2];
    bool sign0 = (sign & 1) != 0;
    bool sign1 = (sign & 2) != 0;
    bool sign2 = (sign & 4) != 0;
    bool sign3 = (sign & 8) != 0;
    const float db = 1 + 2 * ((scale >> (4 * (ib32 & 1))) & 0xf);
    const uint32_t grid = iq3s_grid[qs | ((qh << (8 - ib4 % 8)) & 256)] >> (8 * (iqs % 4));
    return db * vec4(
        int(grid & 0xFF) * (sign0 ? -1.0 : 1.0),
        int((grid >> 8) & 0xFF) * (sign1 ? -1.0 : 1.0),
        int((grid >> 16) & 0xFF) * (sign2 ? -1.0 : 1.0),
        int((grid >> 24) & 0xFF) * (sign3 ? -1.0 : 1.0)
    );
}
#endif

#if defined(DATA_A_IQ4_XS)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint iq = 16 * ib32 + (iqs % 16);

    const uint sl = (uint(data_a[a_offset + ib].scales_l[ib32/2]) >> (4 * (ib32 & 1))) & 0xF;
    const uint sh = (data_a[a_offset + ib].scales_h >> (2 * ib32)) & 3;
    const uint qshift = (iqs & 16) >> 2;
    u8vec2 qs = u8vec2(data_a[a_offset + ib].qs[iq], data_a[a_offset + ib].qs[iq + 1]);
    qs = (qs >> qshift) & uint8_t(0xF);

    const float dl = float(int(sl | (sh << 4)) - 32);
    return dl * vec2(kvalues_iq4nl[qs.x], kvalues_iq4nl[qs.y]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib32 = iqs / 32;
    const uint iq = 16 * ib32 + (iqs % 16);

    const uint sl = (uint(data_a[a_offset + ib].scales_l[ib32/2]) >> (4 * (ib32 & 1))) & 0xF;
    const uint sh = (data_a[a_offset + ib].scales_h >> (2 * ib32)) & 3;
    const uint qshift = (iqs & 16) >> 2;
    const u8vec4 qs = unpack8((data_a_packed32[a_offset + ib].qs[iq/4] >> qshift) & 0x0F0F0F0F);

    const float dl = float(int(sl | (sh << 4)) - 32);
    return dl * vec4(
        kvalues_iq4nl[qs.x], kvalues_iq4nl[qs.y],
        kvalues_iq4nl[qs.z], kvalues_iq4nl[qs.w]);
}
#endif

#if defined(DATA_A_IQ4_NL)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
    return vec2(kvalues_iq4nl[vui & 0xF], kvalues_iq4nl[vui >> 4]);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[iqs/2]);
    return vec4(kvalues_iq4nl[vui & 0xF], kvalues_iq4nl[(vui >> 4) & 0xF], kvalues_iq4nl[(vui >> 8) & 0xF], kvalues_iq4nl[vui >> 12]);
}
#endif

#if defined(DATA_A_MXFP4)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint vui = uint(data_a[a_offset + ib].qs[iqs]);
#ifdef USE_OCP_FP4
    return vec2(unpackFloat2xfe2m1EXT(uint8_t(vui)));
#else
    return vec2(kvalues_mxfp4[vui & 0xF], kvalues_mxfp4[vui >> 4]) * 0.5;
#endif
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
#ifdef USE_OCP_FP4
    const uint16_t vui = uint16_t(uint(data_a[a_offset + ib].qs[iqs]) |
                                  uint(data_a[a_offset + ib].qs[iqs + 1]) << 8);
    return vec4(unpackFloat4xfe2m1EXT(vui));
#else
    vec2 v0 = dequantize(ib, iqs, a_offset);
    vec2 v1 = dequantize(ib, iqs + 1, a_offset);
    return vec4(v0.x, v0.y, v1.x, v1.y);
#endif
}
#endif

#if defined(DATA_A_NVFP4)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint sub = iqs >> 4;
    const float d = ue4m3_to_fp32(data_a[a_offset + ib].d[sub]);
    const uint j = iqs & 7;
    const uint shift = (iqs & 8) >> 1; // 0 or 4
#ifdef USE_OCP_FP4
    const uint vui = uint(data_a_packed16[a_offset + ib].qs[(sub * 8u + j) / 2u]);
    return vec2(bitcastExtractfe2m1EXT(unpack8(vui).xy, shift)) * d;
#else
    const uint vui0 = uint(data_a[a_offset + ib].qs[sub * 8u + j]);
    const uint vui1 = uint(data_a[a_offset + ib].qs[sub * 8u + j + 1]);
    const uint qs0 = (vui0 >> shift) & 0xF;
    const uint qs1 = (vui1 >> shift) & 0xF;
    return vec2(float(kvalues_mxfp4[qs0]), float(kvalues_mxfp4[qs1])) * d * 0.5;
#endif
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
#ifdef USE_OCP_FP4
    const uint sub = iqs >> 4;
    const float d = ue4m3_to_fp32(data_a[a_offset + ib].d[sub]);
    const uint j = iqs & 7;
    const uint shift = (iqs & 8) >> 1; // 0 or 4
    const uint vui = data_a_packed32[a_offset + ib].qs[(sub * 8u + j) / 4u];
    return vec4(bitcastExtractfe2m1EXT(unpack8(vui), shift)) * d;
#else
    const uint sub = iqs >> 4;
    const float d = ue4m3_to_fp32(data_a[a_offset + ib].d[sub]);
    const uint j = iqs & 7;
    const uint shift = (iqs & 8) >> 1; // 0 or 4
    const uint q = (data_a_packed32[a_offset + ib].qs[(sub * 8u + j) / 4u] >> shift) & 0x0F0F0F0F;
    return vec4(float(kvalues_mxfp4[q & 0xF]), float(kvalues_mxfp4[(q >> 8) & 0xF]),
                float(kvalues_mxfp4[(q >> 16) & 0xF]), float(kvalues_mxfp4[q >> 24])) * d * 0.5;
#endif
}
#endif

#if defined(DATA_A_F8_E4M3)
FLOAT_TYPE dequantize1(uint ib, uint iqs, uint a_offset) {
    return FLOAT_TYPE(e4m3_to_fp32(data_a[a_offset + ib + iqs]));
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return vec2(e4m3_to_fp32(data_a[idx]), e4m3_to_fp32(data_a[idx + 1]));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return e4m3_to_fp32(u8vec4(data_a[idx    ], data_a[idx + 1],
                               data_a[idx + 2], data_a[idx + 3]));
}
vec4 dequantize4_aligned(uint ib, uint iqs, uint a_offset) {
    const uint idx = a_offset + ib + iqs;
    return e4m3_to_fp32(data_a_packed32[idx / 4]);
}
#endif

#if defined(DATA_A_F32) || defined(DATA_A_F16) || defined(DATA_A_BF16)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(0, 0);
}
#endif

#if defined(DATA_A_F8_E4M3)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1.0, 0.0);
}
#endif

#if defined(DATA_A_IQ1_M)
vec2 get_dm(uint ib, uint a_offset) {
    const uint16_t[4] scales = data_a[a_offset + ib].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);
    return vec2(d, 0);
}
#endif

#if defined(DATA_A_Q2_0) || defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_Q1_0)
vec2 get_dm(uint ib, uint a_offset) {
    const float d = float(data_a[a_offset + ib].d);
    return vec2(d, 0);
}
#endif

#if defined(DATA_A_MXFP4)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(e8m0_to_fp32(data_a[a_offset + ib].e), 0);
}
#endif

#if defined(DATA_A_NVFP4)
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1.0, 0.0);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
vec2 get_dm(uint ib, uint a_offset) {
    const vec2 dm = vec2(data_a_packed32[a_offset + ib].dm);
    return dm;
}
#endif

#if defined(DATA_A_Q2_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint qsi = (iqs / 64) * 32 + (iqs % 16) * 2; // 0,2,4..30
    const uint scalesi = iqs / 8;                      // 0..15
    const uint qsshift = ((iqs % 64) / 16) * 2;        // 0,2,4,6

    const uvec2 qs = uvec2(data_a[a_offset + ib].qs[qsi], data_a[a_offset + ib].qs[qsi + 1]);
    const uint scales = data_a[a_offset + ib].scales[scalesi];
    const vec2 dm = vec2(data_a[a_offset + ib].dm);

    return dm.x * float(scales & 0xF) * vec2((qs >> qsshift) & 3) - dm.y * float(scales >> 4);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint qsi = (iqs / 128) * 32 + iqs % 32;
    const uint qsshift = ((iqs % 128) / 32) * 2;
    const uint scales = data_a[a_offset + ib].scales[iqs / 16];
    const vec2 dm = vec2(data_a[a_offset + ib].dm);
    const uint q = (data_a_packed32[a_offset + ib].qs[qsi / 4] >> qsshift) & 0x03030303;
    return fma(vec4(dm.x * float(scales & 0xF)), vec4(unpack8(q)), vec4(-dm.y * float(scales >> 4)));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_TQ1_0)
float tq1_0_val(uint ib, uint e, uint a_offset) {
    const uint bidx = tq1_0_byte_of(e);
    const uint qbyte = uint(bidx < 48u ? data_a[a_offset + ib].qs[bidx]
                                       : data_a[a_offset + ib].qh[bidx - 48u]);
    return float(tq1_0_trit(qbyte, tq1_0_digit_of(e))) - 1.0;
}
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    return vec2(tq1_0_val(ib, iqs, a_offset), tq1_0_val(ib, iqs + 1u, a_offset));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_TQ2_0)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    // elem e -> byte qs[(e/128)*32 + e%32], bits 2*((e%128)/32); w = q - 1 (d applied via get_dm)
    const uint qsi   = (iqs / 128) * 32 + (iqs % 32);  // iqs even -> qsi, qsi+1 in same group/level
    const uint shift = 2 * ((iqs % 128) / 32);

    const uvec2 qs = uvec2(data_a[a_offset + ib].qs[qsi], data_a[a_offset + ib].qs[qsi + 1]);
    return vec2((qs >> shift) & 3) - 1.0;
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_Q3_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 64;                     // 0,1
    const uint qsi = n * 32 + (iqs % 16) * 2;    // 0,2,4..62
    const uint hmi =          (iqs % 16) * 2;    // 0,2,4..30
    const uint j = (iqs % 64) / 4;               // 0..3
    const uint is = iqs / 8;                     // 0..15
    const uint halfsplit = ((iqs % 64) / 16);    // 0,1,2,3
    const uint qsshift = halfsplit * 2;          // 0,2,4,6
    const uint m = 1 << (4 * n + halfsplit);     // 1,2,4,8,16,32,64,128

    const int8_t us = int8_t(((data_a[a_offset + ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                          | (((data_a[a_offset + ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
    const float dl = float(data_a[a_offset + ib].d) * float(us - 32);

    return vec2(dl * float(int8_t((data_a[a_offset + ib].qs[qsi    ] >> qsshift) & 3) - (((data_a[a_offset + ib].hmask[hmi    ] & m) != 0) ? 0 : 4)),
                dl * float(int8_t((data_a[a_offset + ib].qs[qsi + 1] >> qsshift) & 3) - (((data_a[a_offset + ib].hmask[hmi + 1] & m) != 0) ? 0 : 4)));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint n = iqs / 128;
    const uint qsi = n * 32 + iqs % 32;
    const uint hmi = iqs % 32;
    const uint is = iqs / 16;
    const uint halfsplit = (iqs % 128) / 32;
    const uint m = 1 << (4 * n + halfsplit);

    const int8_t us = int8_t(((data_a[a_offset + ib].scales[is % 8] >> (4 * int(is / 8))) & 0xF)
                          | (((data_a[a_offset + ib].scales[8 + (is % 4)] >> (2 * int(is / 4))) & 3) << 4));
    const float dl = float(data_a[a_offset + ib].d) * float(us - 32);

    const uint qs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[qsi / 2], data_a_packed16[a_offset + ib].qs[qsi / 2 + 1]));
    const uint hm = pack32(u16vec2(data_a_packed16[a_offset + ib].hmask[hmi / 2], data_a_packed16[a_offset + ib].hmask[hmi / 2 + 1]));
    const vec4 q = vec4(unpack8((qs >> (2 * halfsplit)) & 0x03030303));
    const vec4 h = vec4(unpack8((hm >> (4 * n + halfsplit)) & 0x01010101));
    return dl * (q - 4.0 + 4.0 * h);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_Q4_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 32;                   // 0,1,2,3
    const uint b = (iqs % 32) / 16;            // 0,1
    const uint is = 2 * n + b;                 // 0..7
    const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126

    const vec2 loadd = vec2(data_a[a_offset + ib].dm);

    const uint scidx0 = (is < 4) ? is : (is + 4);
    const uint scidx1 = (is < 4) ? is : (is - 4);
    const uint scidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint scidxshift1 = (is < 4) ? 0 : 2;
    const uint mbidx0 = is + 4;
    const uint mbidx1 = (is < 4) ? is + 4 : is;
    const uint mbidxmask0 = (is < 4) ? 0xF : 0xF0;
    const uint mbidxshift0 = (is < 4) ? 0 : 4;
    const uint mbidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint mbidxshift1 = (is < 4) ? 0 : 2;

    const uint8_t sc = uint8_t((data_a[a_offset + ib].scales[scidx0] & 0xF) | ((data_a[a_offset + ib].scales[scidx1] & scidxmask1) >> scidxshift1));
    const uint8_t mbyte = uint8_t((data_a[a_offset + ib].scales[mbidx0] & mbidxmask0) >> mbidxshift0 | ((data_a[a_offset + ib].scales[mbidx1] & mbidxmask1) >> mbidxshift1));

    const float d = loadd.x * sc;
    const float m = -loadd.y * mbyte;

    return vec2(fma(d, float((data_a[a_offset + ib].qs[qsi    ] >> (b * 4)) & 0xF), m),
                fma(d, float((data_a[a_offset + ib].qs[qsi + 1] >> (b * 4)) & 0xF), m));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_Q5_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 32;                   // 0,1,2,3
    const uint b = (iqs % 32) / 16;            // 0,1
    const uint is = 2 * n + b;                 // 0..7
    const uint qsi = n * 32 + (iqs % 16) * 2;  // 0,2,4..126
    const uint qhi = (iqs % 16) * 2;           // 0,2,4..30

    const uint8_t hm = uint8_t(1 << (iqs / 16));

    const vec2 loadd = vec2(data_a[a_offset + ib].dm);

    const uint scidx0 = (is < 4) ? is : (is + 4);
    const uint scidx1 = (is < 4) ? is : (is - 4);
    const uint scidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint scidxshift1 = (is < 4) ? 0 : 2;
    const uint mbidx0 = is + 4;
    const uint mbidx1 = (is < 4) ? is + 4 : is;
    const uint mbidxmask0 = (is < 4) ? 0xF : 0xF0;
    const uint mbidxshift0 = (is < 4) ? 0 : 4;
    const uint mbidxmask1 = (is < 4) ? 0x30 : 0xC0;
    const uint mbidxshift1 = (is < 4) ? 0 : 2;

    const uint8_t sc    = uint8_t((data_a[a_offset + ib].scales[scidx0] & 0xF)                         | ((data_a[a_offset + ib].scales[scidx1] & scidxmask1) >> scidxshift1));
    const uint8_t mbyte = uint8_t(((data_a[a_offset + ib].scales[mbidx0] & mbidxmask0) >> mbidxshift0) | ((data_a[a_offset + ib].scales[mbidx1] & mbidxmask1) >> mbidxshift1));

    const float d = loadd.x * sc;
    const float m = -loadd.y * mbyte;

    return vec2(fma(d, float((data_a[a_offset + ib].qs[qsi    ] >> (b * 4)) & 0xF) + float((data_a[a_offset + ib].qh[qhi    ] & hm) != 0 ? 16 : 0), m),
                fma(d, float((data_a[a_offset + ib].qs[qsi + 1] >> (b * 4)) & 0xF) + float((data_a[a_offset + ib].qh[qhi + 1] & hm) != 0 ? 16 : 0), m));
}
// Values iqs to iqs + 3, where iqs is a multiple of 4. They are in one sub-block of 32 values, with one scale and min.
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint is = iqs / 32;                  // sub-block 0..7
    const uint b = is % 2;                     // low or high nibbles
    const uint qsi = (is / 2) * 32 + iqs % 32; // byte of the first value

    const vec2 loadd = vec2(data_a[a_offset + ib].dm);
    // The 6-bit scale and min of sub-block is, computed without branching on is, which differs between lanes.
    const uint b0 = data_a[a_offset + ib].scales[is];
    const uint b1 = data_a[a_offset + ib].scales[is + 4];
    const uint b2 = data_a[a_offset + ib].scales[is < 4 ? is : is - 4];
    const uint sc = is < 4 ? (b0 & 0x3F) : ((b1 & 0xF) | ((b2 & 0xC0) >> 2));
    const uint mb = is < 4 ? (b1 & 0x3F) : ((b1 >> 4) | ((b0 & 0xC0) >> 2));
    const uint q = (data_a_packed32[a_offset + ib].qs[qsi / 4] >> (b * 4)) & 0x0F0F0F0F;
    const uint h = (data_a_packed32[a_offset + ib].qh[(iqs % 32) / 4] >> is) & 0x01010101;
    return fma(vec4(loadd.x * float(sc)), vec4(unpack8(q)) + 16.0 * vec4(unpack8(h)), vec4(-loadd.y * float(mb)));
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_Q6_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    iqs /= 2;
    const uint n = iqs / 64;                    // 0,1
    const uint b = (iqs % 64) / 32;             // 0,1
    const uint is_b = (iqs % 16) / 8;           // 0,1
    const uint qhshift = ((iqs % 64) / 16) * 2; // 0,2,4,6
    const uint is = 8 * n + qhshift + is_b;     // 0..15
    const uint qsi = n * 64 + (iqs % 32) * 2;   // 0,2,4..126
    const uint qhi = n * 32 + (iqs % 16) * 2;   // 0,2,4..62

    const float dscale = float(data_a[a_offset + ib].d) * float(data_a[a_offset + ib].scales[is]);

    return vec2(dscale * float(int8_t(((data_a[a_offset + ib].ql[qsi    ] >> (b * 4)) & 0xF) | (((data_a[a_offset + ib].qh[qhi    ] >> qhshift) & 3) << 4)) - 32),
                dscale * float(int8_t(((data_a[a_offset + ib].ql[qsi + 1] >> (b * 4)) & 0xF) | (((data_a[a_offset + ib].qh[qhi + 1] >> qhshift) & 3) << 4)) - 32));
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint n = iqs / 128;
    const uint b = (iqs % 128) / 64;
    const uint qhshift = ((iqs % 128) / 32) * 2;
    const uint qli = n * 64 + iqs % 64;
    const uint qhi = n * 32 + iqs % 32;

    const float dscale = float(data_a[a_offset + ib].d) * float(data_a[a_offset + ib].scales[iqs / 16]);
    const uint ql = pack32(u16vec2(data_a_packed16[a_offset + ib].ql[qli / 2], data_a_packed16[a_offset + ib].ql[qli / 2 + 1]));
    const uint qh = pack32(u16vec2(data_a_packed16[a_offset + ib].qh[qhi / 2], data_a_packed16[a_offset + ib].qh[qhi / 2 + 1]));
    const uint q = ((ql >> (b * 4)) & 0x0F0F0F0F) | (((qh >> qhshift) & 0x03030303) << 4);
    return dscale * (vec4(unpack8(q)) - 32.0);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(1, 0);
}
#endif

#if defined(DATA_A_JQ2_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const int  ls   = int((data_a[a_offset + ib].scales[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF) - 8;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ2K_PHASE);
    const uint qi   = 32 * (g / 4) + 16 * (ib16 & 1) + (iqs % 16);
    const uint qsh  = 2 * (g % 4);

    const uint q0 = (data_a[a_offset + ib].qs[qi    ] >> qsh) & 3;
    const uint q1 = (data_a[a_offset + ib].qs[qi + 1] >> qsh) & 3;

    return float(ls) * vec2(float(kvalues_jq2k[q0]) + ph, float(kvalues_jq2k[q1]) + ph);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const int  ls   = int((data_a[a_offset + ib].scales[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF) - 8;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ2K_PHASE);
    const uint qi   = 8 * (g / 4) + 4 * (ib16 & 1) + (iqs % 16) / 4;

    const u8vec4 q = unpack8((data_a_packed32[a_offset + ib].qs[qi] >> (2 * (g % 4))) & 0x03030303);

    return float(ls) * (vec4(kvalues_jq2k[q.x], kvalues_jq2k[q.y], kvalues_jq2k[q.z], kvalues_jq2k[q.w]) + ph);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_JQ3_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const uint m    = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const int  mag  = int(2 * m + 1);
    const int  ls   = ((uint(data_a[a_offset + ib].scales_h) >> ib16) & 1) != 0 ? -mag : mag;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ3K_PHASE);
    const uint qi   = 32 * (g / 4) + 16 * (ib16 & 1) + (iqs % 16);
    const uint qhi  = 16 * (ib16 & 1) + (iqs % 16);
    const uint qsh  = 2 * (g % 4);

    const uint q0 = ((data_a[a_offset + ib].qs[qi    ] >> qsh) & 3) | (((data_a[a_offset + ib].qh[qhi    ] >> g) & 1) << 2);
    const uint q1 = ((data_a[a_offset + ib].qs[qi + 1] >> qsh) & 3) | (((data_a[a_offset + ib].qh[qhi + 1] >> g) & 1) << 2);

    return float(ls) * vec2(float(kvalues_jq3k[q0]) + ph, float(kvalues_jq3k[q1]) + ph);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const uint m    = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const int  mag  = int(2 * m + 1);
    const int  ls   = ((uint(data_a[a_offset + ib].scales_h) >> ib16) & 1) != 0 ? -mag : mag;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ3K_PHASE);
    // the block is 2 mod 4 bytes, so each 4-byte payload is a pair of uint16 reads
    const uint qi   = 16 * (g / 4) + 8 * (ib16 & 1) + (iqs % 16) / 2;
    const uint qhi  = 8 * (ib16 & 1) + (iqs % 16) / 2;

    const uint qs = pack32(u16vec2(data_a_packed16[a_offset + ib].qs[qi], data_a_packed16[a_offset + ib].qs[qi + 1]));
    const uint qh = pack32(u16vec2(data_a_packed16[a_offset + ib].qh[qhi], data_a_packed16[a_offset + ib].qh[qhi + 1]));
    const u8vec4 q = unpack8(((qs >> (2 * (g % 4))) & 0x03030303) | (((qh >> g) & 0x01010101) << 2));

    return float(ls) * (vec4(kvalues_jq3k[q.x], kvalues_jq3k[q.y], kvalues_jq3k[q.z], kvalues_jq3k[q.w]) + ph);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_JQ4_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint sl   = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const uint sh   = (data_a[a_offset + ib].scales_h[ib16 / 4] >> (2 * (ib16 % 4))) & 3;
    const int  ls   = int(sl | (sh << 4)) - 32;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ4K_PHASE);
    const uint qi   = 16 * (ib16 / 2) + (iqs % 16);
    const uint qsh  = 4 * (ib16 & 1);

    const uint q0 = (data_a[a_offset + ib].qs[qi    ] >> qsh) & 0xF;
    const uint q1 = (data_a[a_offset + ib].qs[qi + 1] >> qsh) & 0xF;

    return float(ls) * vec2(float(kvalues_jq4k[q0]) + ph, float(kvalues_jq4k[q1]) + ph);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint sl   = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const uint sh   = (data_a[a_offset + ib].scales_h[ib16 / 4] >> (2 * (ib16 % 4))) & 3;
    const int  ls   = int(sl | (sh << 4)) - 32;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ4K_PHASE);
    const uint qi   = 4 * (ib16 / 2) + (iqs % 16) / 4;

    const u8vec4 q = unpack8((data_a_packed32[a_offset + ib].qs[qi] >> (4 * (ib16 & 1))) & 0x0F0F0F0F);

    return float(ls) * (vec4(kvalues_jq4k[q.x], kvalues_jq4k[q.y], kvalues_jq4k[q.z], kvalues_jq4k[q.w]) + ph);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_JQ5_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const uint sl   = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const uint sh   = (data_a[a_offset + ib].scales_h[ib16 / 4] >> (2 * (ib16 % 4))) & 3;
    const int  ls   = int(sl | (sh << 4)) - 32;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ5K_PHASE);
    const uint qi   = 32 * (g / 2) + 16 * (ib16 & 1) + (iqs % 16);
    const uint qhi  = 16 * (ib16 & 1) + (iqs % 16);
    const uint qsh  = 4 * (g % 2);

    const uint q0 = ((data_a[a_offset + ib].qs[qi    ] >> qsh) & 0xF) | (((data_a[a_offset + ib].qh[qhi    ] >> g) & 1) << 4);
    const uint q1 = ((data_a[a_offset + ib].qs[qi + 1] >> qsh) & 0xF) | (((data_a[a_offset + ib].qh[qhi + 1] >> g) & 1) << 4);

    return float(ls) * vec2(float(kvalues_jq5k[q0]) + ph, float(kvalues_jq5k[q1]) + ph);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const uint sl   = (data_a[a_offset + ib].scales_l[ib16 / 2] >> (4 * (ib16 & 1))) & 0xF;
    const uint sh   = (data_a[a_offset + ib].scales_h[ib16 / 4] >> (2 * (ib16 % 4))) & 3;
    const int  ls   = int(sl | (sh << 4)) - 32;
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ5K_PHASE);
    const uint qi   = 8 * (g / 2) + 4 * (ib16 & 1) + (iqs % 16) / 4;
    const uint qhi  = 4 * (ib16 & 1) + (iqs % 16) / 4;

    const uint qs = (data_a_packed32[a_offset + ib].qs[qi] >> (4 * (g % 2))) & 0x0F0F0F0F;
    const uint qh = (data_a_packed32[a_offset + ib].qh[qhi] >> g) & 0x01010101;
    const u8vec4 q = unpack8(qs | (qh << 4));

    return float(ls) * (vec4(kvalues_jq5k[q.x], kvalues_jq5k[q.y], kvalues_jq5k[q.z], kvalues_jq5k[q.w]) + ph);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

#if defined(DATA_A_JQ6_K)
vec2 dequantize(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const float ls  = float(data_a[a_offset + ib].scales[ib16]);
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ6K_PHASE);
    const uint qi   = 32 * (g / 2) + 16 * (ib16 & 1) + (iqs % 16);
    const uint qhi  = 32 * (g / 4) + 16 * (ib16 & 1) + (iqs % 16);
    const uint qsh  = 4 * (g % 2);
    const uint hsh  = 2 * (g % 4);

    const uint q0 = ((data_a[a_offset + ib].qs[qi    ] >> qsh) & 0xF) | (((data_a[a_offset + ib].qh[qhi    ] >> hsh) & 3) << 4);
    const uint q1 = ((data_a[a_offset + ib].qs[qi + 1] >> qsh) & 0xF) | (((data_a[a_offset + ib].qh[qhi + 1] >> hsh) & 3) << 4);

    return ls * vec2(float(kvalues_jq6k[q0]) + ph, float(kvalues_jq6k[q1]) + ph);
}
vec4 dequantize4(uint ib, uint iqs, uint a_offset) {
    const uint ib16 = iqs / 16;
    const uint g    = ib16 / 2;
    const float ls  = float(data_a[a_offset + ib].scales[ib16]);
    const float ph  = float(((uint(data_a[a_offset + ib].extra) >> ib16) & 1) * JQ6K_PHASE);
    const uint qi   = 8 * (g / 2) + 4 * (ib16 & 1) + (iqs % 16) / 4;
    const uint qhi  = 8 * (g / 4) + 4 * (ib16 & 1) + (iqs % 16) / 4;

    const uint qs = (data_a_packed32[a_offset + ib].qs[qi] >> (4 * (g % 2))) & 0x0F0F0F0F;
    const uint qh = (data_a_packed32[a_offset + ib].qh[qhi] >> (2 * (g % 4))) & 0x03030303;
    const u8vec4 q = unpack8(qs | (qh << 4));

    return ls * (vec4(kvalues_jq6k[q.x], kvalues_jq6k[q.y], kvalues_jq6k[q.z], kvalues_jq6k[q.w]) + ph);
}
vec2 get_dm(uint ib, uint a_offset) {
    return vec2(float(data_a[a_offset + ib].d), 0);
}
#endif

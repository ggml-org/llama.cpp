#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"

#if defined(DATA_A_Q2_0)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib / 2].d);
}
#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib].d);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q2_0)
uint unpack_q2_0(uint bits) {
    // Move bit pairs [1:0], [3:2], [5:4], [7:6] to [1:0], [9:8], [17:16], [25:24].
    bits &= 0xffu;
    bits = (bits | (bits << 12u)) & 0x000f000fu;
    return (bits | (bits << 6u)) & 0x03030303u;
}

i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 1u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 2].qs[qs_idx],
                                     data_a_packed16[ib / 2].qs[qs_idx + 1]));
    return i32vec4(unpack_q2_0(bits), unpack_q2_0(bits >> 8u),
                   unpack_q2_0(bits >> 16u), unpack_q2_0(bits >> 24u));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 2-byte loads for Q8_0 blocks (34 bytes)
int32_t repack(uint ib, uint iqs) {
    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                          data_a_packed16[ib].qs[iqs * 2 + 1]));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * da * dsb.x);
}
#endif

#if defined(DATA_A_MXFP4)
// 1-byte loads for mxfp4 blocks (17 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_mxfp4[i_a0.x], kvalues_mxfp4[i_a0.y], kvalues_mxfp4[i_a0.z], kvalues_mxfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_mxfp4[i_a1.x], kvalues_mxfp4[i_a1.y], kvalues_mxfp4[i_a1.z], kvalues_mxfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum) * 0.5);
}
#endif

#if defined(DATA_A_Q2_0)
struct a_tile {
    i32vec4 qs;
    FLOAT_TYPE dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs), get_dm(ib_a));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    // 16 quants per call => divide sums by 32/16 = 2
    return mul_q8_1(q_sum, t.dm, cache_b_ds, 2);
}
#elif defined(DATA_A_NVFP4)
struct a_tile {
    i32vec4 qs;
    FLOAT_TYPE d;
};

// The doubled magnitudes of the 8 E2M1 values in x: 0, 1, 2, 3, 4, 6, 8, 12 for the codes 0 to 7.
// These are code + e + 2*(code == 7), where e is the mantissa and low exponent bit of codes with the high exponent bit set.
uint nvfp4_magnitudes(uint x) {
    const uint high = ((x >> 2) & 0x11111111u) | ((x >> 1) & 0x22222222u);
    const uint e = x & high;
    return (x & 0x77777777u) + e + ((e << 1) & e & 0x22222222u);
}

// Negates the bytes of mag that have a 1 in sign. Those bytes must not be zero.
int32_t negate_bytes(uint mag, uint sign) {
    return int32_t((mag ^ (sign * 255u)) + sign);
}

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 2;
    const uint sub = (ib_a % 2) * 2 + iqs;

    a_tile t;
    [[unroll]] for (uint i = 0; i < 2; ++i) {
        const uint x = data_a_packed32[ib].qs[sub * 2 + i];
        const uint mag = nvfp4_magnitudes(x);
        // No sign for negative zeros
        const uint sign = (x >> 3) & (x | (x >> 1) | (x >> 2)) & 0x11111111u;
        // Values 0 to 7 are in the low nibbles, and 8 to 15 in the high nibbles
        t.qs[i]     = negate_bytes( mag       & 0x0F0F0F0Fu,  sign       & 0x01010101u);
        t.qs[i + 2] = negate_bytes((mag >> 4) & 0x0F0F0F0Fu, (sign >> 4) & 0x01010101u);
    }
    t.d = FLOAT_TYPE(ue4m3_to_fp32_build(uint(data_a[ib].d[sub])) * 0.5);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(t.d * cache_b_ds.x * float(q_sum));
}
#elif defined(DATA_A_QUANT_LEGACY) || defined(DATA_A_MXFP4)
#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
#define A_TILE_DM_TYPE FLOAT_TYPEV2
#else
// Q4_0/Q5_0/Q8_0/MXFP4 only need the scale. Keeping a scalar here avoids
// broadcasting it to a vec2 and carrying the unused component across the
// column loop.
#define A_TILE_DM_TYPE FLOAT_TYPE
#endif
struct a_tile {
    int32_t qs0;
    int32_t qs1;
    A_TILE_DM_TYPE dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    a_tile t;
#if QUANT_R == 2
    const i32vec2 data_a_qs = repack(ib_a, iqs);
    t.qs0 = data_a_qs.x;
    t.qs1 = data_a_qs.y;
#else
    t.qs0 = repack(ib_a, iqs * 2);
    t.qs1 = repack(ib_a, iqs * 2 + 1);
#endif
    t.dm = get_dm(ib_a);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(t.qs0, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs1, cache_b_qs[1]);

    // 2 quants per call => divide sums by 8/2 = 4
    return mul_q8_1(q_sum, t.dm, cache_b_ds, 4);
}
#undef A_TILE_DM_TYPE
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

struct a_tile {
    i32vec4 qs;
    uint8_t scale;
    vec2 dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_scale(ib_a, iqs * 4), vec2(get_dm(ib_a)));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t sum_d = 0;
    int32_t sum_m = 0;

    const int32_t scale_m = int32_t(t.scale >> 4) * 0x01010101; // Duplicate 8-bit value across 32-bits.

    sum_d += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[0]);

    sum_d += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[1]);

    sum_d += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[2]);

    sum_d += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]) * (t.scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (float(t.dm.x) * float(sum_d) - float(t.dm.y) * float(sum_m)));
}
#endif

#if defined(DATA_A_Q3_K)
// 2-byte loads for Q3_K blocks (110 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;
    const uint hm_shift = iqs_k / 8;

    const uvec4 qs = uvec4( uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 7]) << 16));

    const uvec4 hmask = uvec4( uint32_t(data_a_packed16[ib_k].hmask[iqs * 2    ]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 1]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 2]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 3]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 4]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 5]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 6]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 7]) << 16));

    // bitwise OR to add 4 if hmask is set, subtract later
    const uint vals0 = ((    qs.x >> qs_shift) & 0x03030303) |
                       (((hmask.x >> hm_shift) & 0x01010101) << 2);
    const uint vals1 = ((    qs.y >> qs_shift) & 0x03030303) |
                       (((hmask.y >> hm_shift) & 0x01010101) << 2);
    const uint vals2 = ((    qs.z >> qs_shift) & 0x03030303) |
                       (((hmask.z >> hm_shift) & 0x01010101) << 2);
    const uint vals3 = ((    qs.w >> qs_shift) & 0x03030303) |
                       (((hmask.w >> hm_shift) & 0x01010101) << 2);

    // Subtract 4 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x04040404) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 4;

    const int8_t scale = int8_t(((data_a[ib_k].scales[is % 8      ] >> (4 * (is / 8))) & 0x0F0F) |
                               (((data_a[ib_k].scales[8 + (is % 4)] >> (2 * (is / 4))) & 0x0303) << 4));
    return float(data_a[ib_k].d) * float(scale - 32);
}

struct a_tile {
    i32vec4 qs;
    float d_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_d_scale(ib_a, iqs * 4));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * t.d_scale * float(q_sum));
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// 4-byte loads for Q4_K blocks (144 bytes) and Q5_K blocks (176 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 16) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 16) / 8) * 4;

#if defined(DATA_A_Q4_K)
    const uint32_t vals0 = (data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals1 = (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals2 = (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals3 = (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F;

    return i32vec4(vals0, vals1, vals2, vals3);
#else // defined(DATA_A_Q5_K)
    const uint qh_idx = iqs;
    const uint qh_shift = iqs_k / 8;

    return i32vec4(((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx    ] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 1] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 2] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 3] >> qh_shift) & 0x01010101) << 4));
#endif
}

vec2 get_dm_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 8;

    const uvec3 scales = uvec3(data_a_packed32[ib_k].scales[0],
                               data_a_packed32[ib_k].scales[1],
                               data_a_packed32[ib_k].scales[2]);
    const uint scalesoffs = (is & 3) * 8;

    const uint scidx0 = (is < 4) ? 0 : 2;
    const uint scidxshift0 = scalesoffs;
    const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
    const uint mbidx0 = (is < 4) ? 1 : 2;
    const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
    const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;

    const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
    const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));
    u8vec2 scale_dm = u8vec2(sc, mbyte);

    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm) * FLOAT_TYPEV2(scale_dm);
}

struct a_tile {
    i32vec4 qs;
    vec2 dm_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_dm_scale(ib_a, iqs * 4));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.dm_scale.x) * float(q_sum) - float(t.dm_scale.y) * float(cache_b_ds.y / 2));
}
#endif

#if defined(DATA_A_Q6_K)
// 2-byte loads for Q6_K blocks (210 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint ql_idx = (iqs_k / 32) * 16 + iqs_k % 16;
    const uint ql_shift = ((iqs_k % 32) / 16) * 4;

    const uint qh_idx = (iqs_k / 32) * 8 + iqs;
    const uint qh_shift = ((iqs_k % 32) / 8) * 2;

    const uvec4 ql = uvec4( uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 7]) << 16));

    const uvec4 qh = uvec4( uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 7]) << 16));

    const uint vals0 = (( ql.x >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.x >> qh_shift) & 0x03030303) << 4);
    const uint vals1 = (( ql.y >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.y >> qh_shift) & 0x03030303) << 4);
    const uint vals2 = (( ql.z >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.z >> qh_shift) & 0x03030303) << 4);
    const uint vals3 = (( ql.w >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.w >> qh_shift) & 0x03030303) << 4);

    // Subtract 32 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x20202020) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    return float(data_a[ib_k].d) * float(data_a[ib_k].scales[iqs_k / 4]);
}

struct a_tile {
    i32vec4 qs;
    float d_scale;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    return a_tile(repack4(ib_a, iqs * 4), get_d_scale(ib_a, iqs * 4));
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.d_scale) * float(q_sum));
}
#endif

#if defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
struct a_tile {
    uvec4 qs;
    float d;
};

#if defined(DATA_A_IQ4_XS)
a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    a_tile t;
    t.qs.x = data_a_packed32[ib].qs[4 * ib32 + 0];
    t.qs.y = data_a_packed32[ib].qs[4 * ib32 + 1];
    t.qs.z = data_a_packed32[ib].qs[4 * ib32 + 2];
    t.qs.w = data_a_packed32[ib].qs[4 * ib32 + 3];

    const uint sl = (data_a_packed32[ib].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib].scales_h >> (2 * ib32)) & 3;
    t.d = float(data_a[ib].d) * float(int(sl | (sh << 4)) - 32);

    return t;
}
#else
// one iq4_nl block holds one q8_1 block
a_tile load_a_tile(const uint ib_a, const uint iqs) {
    a_tile t;
    t.qs.x = pack32(u16vec2(data_a_packed16[ib_a].qs[0], data_a_packed16[ib_a].qs[1]));
    t.qs.y = pack32(u16vec2(data_a_packed16[ib_a].qs[2], data_a_packed16[ib_a].qs[3]));
    t.qs.z = pack32(u16vec2(data_a_packed16[ib_a].qs[4], data_a_packed16[ib_a].qs[5]));
    t.qs.w = pack32(u16vec2(data_a_packed16[ib_a].qs[6], data_a_packed16[ib_a].qs[7]));
    t.d = float(data_a[ib_a].d);
    return t;
}
#endif

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;
    const i32vec2 qs_a0 = iq4nl_to_i8x8(t.qs.x);
    const i32vec2 qs_a1 = iq4nl_to_i8x8(t.qs.y);
    const i32vec2 qs_a2 = iq4nl_to_i8x8(t.qs.z);
    const i32vec2 qs_a3 = iq4nl_to_i8x8(t.qs.w);

    q_sum += dotPacked4x8EXT(qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a0.y, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(qs_a1.x, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(qs_a2.x, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a2.y, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(qs_a3.x, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(qs_a3.y, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * t.d * float(q_sum));
}
#endif

#if defined(DATA_A_IQ1_S)
void repack8(uint ib, uint iqs, out i32vec4 out0, out i32vec4 out1) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib].qs[(4 * ib32 + 0) / 2];
    const uint qs16_1 = data_a_packed16[ib].qs[(4 * ib32 + 2) / 2];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 3 * int(0), 3);
    const uint hi1 = bitfieldExtract(qh, 3 * int(1), 3);
    const uint hi2 = bitfieldExtract(qh, 3 * int(2), 3);
    const uint hi3 = bitfieldExtract(qh, 3 * int(3), 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    out0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                   (grid0 >> 4) & 0x0F0F0F0F,
                   (grid1 >> 0) & 0x0F0F0F0F,
                   (grid1 >> 4) & 0x0F0F0F0F);
    out1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                   (grid2 >> 4) & 0x0F0F0F0F,
                   (grid3 >> 0) & 0x0F0F0F0F,
                   (grid3 >> 4) & 0x0F0F0F0F);
}

vec2 get_dm(uint ib, uint iqs) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;

    const float d = float(data_a[ib].d);
    const float dl = d * float(2 * bitfieldExtract(qh, 12, 3) + 1);

    // the -1 cancels out the bias in iq1s_grid_gpu
    return FLOAT_TYPEV2(dl, dl * (delta - 1));
}

struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    vec2 dm;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    a_tile t;
    repack8(ib_k, iqs_k, t.qs0, t.qs1);
    t.dm = get_dm(ib_k, iqs_k);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(t.dm.x) * float(q_sum) + float(t.dm.y) * float(cache_b_ds.y));
}
#endif

#if defined(DATA_A_IQ1_M)
struct a_tile {
    float dl0;
    float dl1;
    int32_t grid0;
    int32_t grid1;
    int32_t grid2;
    int32_t grid3;
    uint qh16;
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    const uint ib32 = iqs_k / 32;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];
    const uint sc = data_a[ib_k].scales[ib64];

    a_tile t;
    t.dl0 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32) & 3), 3) + 1);
    t.dl1 = d * (2 * bitfieldExtract(sc, 3 * int((2 * ib32 + 1) & 3), 3) + 1);
    t.qh16 = qh16;
    t.grid0 = int32_t(iq1s_grid_gpu[(qs32 & 0xFF) | ((qh16 & 7) << 8)]);
    t.grid1 = int32_t(iq1s_grid_gpu[((qs32 >> 8) & 0xFF) | (((qh16 >> 4) & 7) << 8)]);
    t.grid2 = int32_t(iq1s_grid_gpu[((qs32 >> 16) & 0xFF) | (((qh16 >> 8) & 7) << 8)]);
    t.grid3 = int32_t(iq1s_grid_gpu[((qs32 >> 24) & 0xFF) | (((qh16 >> 12) & 7) << 8)]);
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    float sum = 0;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? t.dl0 : t.dl1;
        const int32_t grid = (l == 0) ? t.grid0 : (l == 1) ? t.grid1 : (l == 2) ? t.grid2 : t.grid3;
        const float delta = (((t.qh16 >> (4 * l)) & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);

        int32_t y_sum = 0;
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 0]);
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 1]);

        // the -1 cancels out the bias in iq1s_grid_gpu
        sum += dl * (q_sum + y_sum * (delta - 1));
    }
    sum *= float(cache_b_ds.x);

    return sum;
}
#endif

#if defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S)
// Grid words hold magnitudes as int8x4, signs are separate bits (bit j for byte j).
// Negate a byte as (v ^ 0xFF) + 1. No grid value is 0, so the +1 never carries into the next byte.
int32_t iq_apply_signs4(const uint grid, const uint signs) {
    const uint s = ((signs & 0xFu) * 0x00204081u) & 0x01010101u; // bit j -> lowest bit of byte j
    return int32_t((grid ^ (s * 0xFFu)) + s);
}

// 7 stored sign bits, the 8th gives an even count (ksigns_iq2xs)
uint iq_signs8(const uint s7) {
    return s7 | ((bitCount(s7) & 1u) << 7);
}

struct a_tile {
    i32vec4 qs0;
    i32vec4 qs1;
    float d0; // weights 0-15
    float d1; // weights 16-31
};

a_tile load_a_tile(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    int32_t w[8];
    float d0, d1;
#if defined(DATA_A_IQ2_XXS)
    const uint qs = pack32(u16vec2(data_a_packed16[ib].qs[4 * ib32 + 0], data_a_packed16[ib].qs[4 * ib32 + 1]));
    const uint signscale = pack32(u16vec2(data_a_packed16[ib].qs[4 * ib32 + 2], data_a_packed16[ib].qs[4 * ib32 + 3]));
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uvec2 grid = iq2xxs_grid[bitfieldExtract(qs, 8 * int(l), 8)];
        const uint signs = iq_signs8(bitfieldExtract(signscale, 7 * int(l), 7));
        w[2 * l + 0] = iq_apply_signs4(grid.x, signs);
        w[2 * l + 1] = iq_apply_signs4(grid.y, signs >> 4);
    }
    d0 = float(data_a[ib].d) * 0.25f * (0.5f + float(signscale >> 28));
    d1 = d0;
#elif defined(DATA_A_IQ2_XS)
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint q = uint(data_a[ib].qs[4 * ib32 + l]);
        const uvec2 grid = iq2xs_grid[q & 511];
        const uint signs = iq_signs8(q >> 9);
        w[2 * l + 0] = iq_apply_signs4(grid.x, signs);
        w[2 * l + 1] = iq_apply_signs4(grid.y, signs >> 4);
    }
    const uint scale = uint(data_a[ib].scales[ib32]);
    d0 = float(data_a[ib].d) * 0.25f * (0.5f + float(scale & 0xF));
    d1 = float(data_a[ib].d) * 0.25f * (0.5f + float(scale >> 4));
#elif defined(DATA_A_IQ2_S)
    const uint qs = pack32(u16vec2(data_a_packed16[ib].qs[2 * ib32 + 0], data_a_packed16[ib].qs[2 * ib32 + 1]));
    const uint sg = pack32(u16vec2(data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32 + 0], data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32 + 1]));
    const uint qh = uint(data_a[ib].qh[ib32]);
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uvec2 grid = iq2s_grid[bitfieldExtract(qs, 8 * int(l), 8) | ((qh << (8 - 2 * l)) & 0x300)];
        const uint signs = bitfieldExtract(sg, 8 * int(l), 8);
        w[2 * l + 0] = iq_apply_signs4(grid.x, signs);
        w[2 * l + 1] = iq_apply_signs4(grid.y, signs >> 4);
    }
    const uint scale = uint(data_a[ib].scales[ib32]);
    d0 = float(data_a[ib].d) * 0.25f * (0.5f + float(scale & 0xF));
    d1 = float(data_a[ib].d) * 0.25f * (0.5f + float(scale >> 4));
#elif defined(DATA_A_IQ3_XXS)
    const uint signscale = pack32(u16vec2(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32 + 0], data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32 + 1]));
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint idx = uint(data_a_packed16[ib].qs[4 * ib32 + l]);
        const uint signs = iq_signs8(bitfieldExtract(signscale, 7 * int(l), 7));
        w[2 * l + 0] = iq_apply_signs4(iq3xxs_grid[idx & 0xFF], signs);
        w[2 * l + 1] = iq_apply_signs4(iq3xxs_grid[idx >> 8], signs >> 4);
    }
    d0 = float(data_a[ib].d) * 0.5f * (0.5f + float(signscale >> 28));
    d1 = d0;
#else // DATA_A_IQ3_S
    const uint qh = uint(data_a[ib].qh[ib32]);
    const uint sg = pack32(u16vec2(data_a_packed16[ib].signs[2 * ib32 + 0], data_a_packed16[ib].signs[2 * ib32 + 1]));
    [[unroll]] for (uint l = 0; l < 4; ++l) {
        const uint idx = uint(data_a_packed16[ib].qs[4 * ib32 + l]);
        const uint signs = bitfieldExtract(sg, 8 * int(l), 8);
        w[2 * l + 0] = iq_apply_signs4(iq3s_grid[(idx & 0xFF) | ((qh << (8 - 2 * l)) & 0x100)], signs);
        w[2 * l + 1] = iq_apply_signs4(iq3s_grid[(idx >> 8)   | ((qh << (7 - 2 * l)) & 0x100)], signs >> 4);
    }
    const uint scale = (uint(data_a[ib].scales[ib32 / 2]) >> (4 * (ib32 & 1))) & 0xF;
    d0 = float(data_a[ib].d) * float(1 + 2 * scale);
    d1 = d0;
#endif

    a_tile t;
    t.qs0 = i32vec4(w[0], w[1], w[2], w[3]);
    t.qs1 = i32vec4(w[4], w[5], w[6], w[7]);
    t.d0 = d0;
    t.d1 = d1;
    return t;
}

FLOAT_TYPE dot_a_tile(const a_tile t) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(t.qs0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(t.qs0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(t.qs0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(t.qs0.w, cache_b_qs[3]);
    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(t.qs1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(t.qs1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(t.qs1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(t.qs1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (t.d0 * float(q_sum0) + t.d1 * float(q_sum1)));
}
#endif

// Non-hoisted path (legacy 4/8-bit types and Q2_K): reproduce the base per-column
// load+dot without an indexed a_tile array.
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    return dot_a_tile(load_a_tile(ib_a, iqs));
}

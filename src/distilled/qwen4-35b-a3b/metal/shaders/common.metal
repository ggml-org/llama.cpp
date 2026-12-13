// Shared quantization helpers, activations, and reductions for Qwen4-35B-A3B Metal

struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

constant half kvalues_iq4nl_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

inline float q4m_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float q4m_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float q4m_softplus(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

inline float4 bf16x4_to_f32x4(ushort4 b) {
    return float4(
        as_type<float>(uint(b.x) << 16),
        as_type<float>(uint(b.y) << 16),
        as_type<float>(uint(b.z) << 16),
        as_type<float>(uint(b.w) << 16));
}

inline float simd_sum8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float simd_max16(float v) {
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
}

inline float tg_sum4(float v, threadgroup float * sh, uint sgitg, uint tiisg) {
    v = simd_sum(v);
    if (tiisg == 0u) sh[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = sh[0] + sh[1] + sh[2] + sh[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_sum8(float v, threadgroup float * sh, uint sgitg, uint tiisg) {
    v = simd_sum(v);
    if (tiisg == 0u) sh[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = simd_sum(tiisg < 8u ? sh[tiisg] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float tg_max8(float v, threadgroup float * sh, uint sgitg, uint tiisg) {
    v = simd_max(v);
    if (tiisg == 0u) sh[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float res = simd_max(tiisg < 8u ? sh[tiisg] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float sum_x8_h4_f32(
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7) {
    const float4 xs = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3))
                    + (float4(x4) + float4(x5)) + (float4(x6) + float4(x7));
    return (xs.x + xs.y) + (xs.z + xs.w);
}

inline void load_x8_h4(
        device const float4 * xp,
        thread half4 & x0, thread half4 & x1, thread half4 & x2, thread half4 & x3,
        thread half4 & x4, thread half4 & x5, thread half4 & x6, thread half4 & x7) {
    x0 = half4(xp[0]); x1 = half4(xp[1]); x2 = half4(xp[2]); x3 = half4(xp[3]);
    x4 = half4(xp[4]); x5 = half4(xp[5]); x6 = half4(xp[6]); x7 = half4(xp[7]);
}

// SoA Q4_0 full-block (32-element) dot product with half4 x (FP32 accumulation for large activations)
inline float dot_q4_0_soa_h4(
        uint4 q, float d,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7,
        float xsum) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;

    float s = float(dot(half4(as_type<uchar4>(lo.x)), x0)) + float(dot(half4(as_type<uchar4>(lo.y)), x1))
            + float(dot(half4(as_type<uchar4>(lo.z)), x2)) + float(dot(half4(as_type<uchar4>(lo.w)), x3))
            + float(dot(half4(as_type<uchar4>(hi.x)), x4)) + float(dot(half4(as_type<uchar4>(hi.y)), x5))
            + float(dot(half4(as_type<uchar4>(hi.z)), x6)) + float(dot(half4(as_type<uchar4>(hi.w)), x7));
    return d * (s - 8.0f * xsum);
}

// SoA Q8_0 full-block (32-element) dot product with half4 x (FP32 accumulation for large activations)
inline float dot_q8_0_soa_h4(
        uint4 q_lo, uint4 q_hi, float d,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7) {
    float s = float(dot(half4(as_type<char4>(q_lo.x)), x0)) + float(dot(half4(as_type<char4>(q_lo.y)), x1))
            + float(dot(half4(as_type<char4>(q_lo.z)), x2)) + float(dot(half4(as_type<char4>(q_lo.w)), x3))
            + float(dot(half4(as_type<char4>(q_hi.x)), x4)) + float(dot(half4(as_type<char4>(q_hi.y)), x5))
            + float(dot(half4(as_type<char4>(q_hi.z)), x6)) + float(dot(half4(as_type<char4>(q_hi.w)), x7));
    return d * s;
}

// 8x8 simdgroup MMA helpers for SoA Q8_0 / Q4_0 multi-token GEMV (T = 2..8, pure FP32 accumulation)
inline short q4m_mma_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short q4m_mma_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

constexpr constant static ushort q4m_mma_f16_1024_bits = 0x6400;
constexpr constant static half   q4m_mma_f16_1024      = 1024.0h;

inline half2 q4m_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | q4m_mma_f16_1024_bits);
}

struct q4m_mma_q4_0 {
    typedef ushort2 quants;
    enum { qk = 32, b1 = 8, qs_bytes_per_blk = 16, uses_iq4_lut = 0 };

    static short b_off(short fm) { return 2 * fm; }

    static quants load_soa(device const char * qs_row, uint ib, short fn) {
        return ((device const ushort2 *) qs_row)[ib * 4u + (uint(fn) >> 1)];
    }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v * (1.0f / 16.0f); }

    static bool b1_step(short s) { return (s & 1) != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        constexpr ushort lo_mask = 0x000F;
        constexpr ushort hi_mask = 0x00F0;
        constexpr half   lo_zero = 8.0h;
        constexpr half   hi_zero = 128.0h;

        const ushort2 qq = s < 2 ? q : (q >> 8);
        return (s & 1) == 0
            ? q4m_mma_1024_plus(qq & lo_mask) - (q4m_mma_f16_1024 + lo_zero)
            : q4m_mma_1024_plus(qq & hi_mask) - (q4m_mma_f16_1024 + hi_zero);
    }
    static half2 frag_tg(quants q, short s, threadgroup const half *) { return frag(q, s); }
};

struct q4m_mma_q8_0 {
    typedef ushort4 quants;
    enum { qk = 32, b1 = 2, qs_bytes_per_blk = 32, uses_iq4_lut = 0 };

    static short b_off(short fm) { return 8 * (fm / 2) + 2 * (fm % 2); }

    static quants load_soa(device const char * qs_row, uint ib, short fn) {
        return ((device const ushort4 *) qs_row)[ib * 4u + (uint(fn) >> 1)];
    }
    static quants prep(quants q) { return q ^ ushort4(0x8080u); }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return (s & 1) != 0; }

    static half2 frag(quants q, short s) {
        constexpr ushort byte_mask = 0x00FF;
        constexpr half   q_bias    = q4m_mma_f16_1024 + 128.0h;

        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = (s & 1) == 0 ? w : (w >> 8);
        return q4m_mma_1024_plus(qq & byte_mask) - q_bias;
    }
    static half2 frag_tg(quants q, short s, threadgroup const half *) { return frag(q, s); }
};

struct q4m_mma_iq4_nl {
    typedef ushort2 quants;
    enum { qk = 32, b1 = 8, qs_bytes_per_blk = 16, uses_iq4_lut = 1 };

    static short b_off(short fm) { return 2 * fm; }

    static quants load_soa(device const char * qs_row, uint ib, short fn) {
        return ((device const ushort2 *) qs_row)[ib * 4u + (uint(fn) >> 1)];
    }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return (s & 1) != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag_tg(quants q, short s, threadgroup const half * lut) {
        const ushort2 qq  = (s < 2) ? q : (q >> 8);
        const ushort2 nib = ((s & 1) == 0) ? (qq & 0x000Fu) : ((qq >> 4) & 0x000Fu);
        return half2(lut[nib.x], lut[nib.y]);
    }
};

inline void unpack_q8_0_soa_h4(
        uint4 q_lo, uint4 q_hi,
        thread half4 & w0, thread half4 & w1, thread half4 & w2, thread half4 & w3,
        thread half4 & w4, thread half4 & w5, thread half4 & w6, thread half4 & w7) {
    w0 = half4(as_type<char4>(q_lo.x)); w1 = half4(as_type<char4>(q_lo.y));
    w2 = half4(as_type<char4>(q_lo.z)); w3 = half4(as_type<char4>(q_lo.w));
    w4 = half4(as_type<char4>(q_hi.x)); w5 = half4(as_type<char4>(q_hi.y));
    w6 = half4(as_type<char4>(q_hi.z)); w7 = half4(as_type<char4>(q_hi.w));
}

inline void unpack_q4_0_soa_h4(
        uint4 q,
        thread half4 & w0, thread half4 & w1, thread half4 & w2, thread half4 & w3,
        thread half4 & w4, thread half4 & w5, thread half4 & w6, thread half4 & w7) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    w0 = half4(as_type<uchar4>(lo.x)) - half4(8.0h);
    w1 = half4(as_type<uchar4>(lo.y)) - half4(8.0h);
    w2 = half4(as_type<uchar4>(lo.z)) - half4(8.0h);
    w3 = half4(as_type<uchar4>(lo.w)) - half4(8.0h);
    w4 = half4(as_type<uchar4>(hi.x)) - half4(8.0h);
    w5 = half4(as_type<uchar4>(hi.y)) - half4(8.0h);
    w6 = half4(as_type<uchar4>(hi.z)) - half4(8.0h);
    w7 = half4(as_type<uchar4>(hi.w)) - half4(8.0h);
}

inline float dot_w8_x8_f32(
        half4 w0, half4 w1, half4 w2, half4 w3,
        half4 w4, half4 w5, half4 w6, half4 w7,
        float d, device const float4 * xp) {
    float s = float(dot(w0, half4(xp[0]))) + float(dot(w1, half4(xp[1])))
            + float(dot(w2, half4(xp[2]))) + float(dot(w3, half4(xp[3])))
            + float(dot(w4, half4(xp[4]))) + float(dot(w5, half4(xp[5])))
            + float(dot(w6, half4(xp[6]))) + float(dot(w7, half4(xp[7])));
    return d * s;
}

inline half4 iq4nl_lut4(uint packed_nibbles) {
    return half4(
        kvalues_iq4nl_h[(packed_nibbles      ) & 0xFu],
        kvalues_iq4nl_h[(packed_nibbles >>  8) & 0xFu],
        kvalues_iq4nl_h[(packed_nibbles >> 16) & 0xFu],
        kvalues_iq4nl_h[(packed_nibbles >> 24) & 0xFu]);
}

// SoA IQ4_NL full-block (32-element) dot product with half4 x (FP32 accumulation for large activations)
inline float dot_iq4_nl_soa_h4(
        uint4 q, float d,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;

    float s = float(dot(iq4nl_lut4(lo.x), x0)) + float(dot(iq4nl_lut4(lo.y), x1))
            + float(dot(iq4nl_lut4(lo.z), x2)) + float(dot(iq4nl_lut4(lo.w), x3))
            + float(dot(iq4nl_lut4(hi.x), x4)) + float(dot(iq4nl_lut4(hi.y), x5))
            + float(dot(iq4nl_lut4(hi.z), x6)) + float(dot(iq4nl_lut4(hi.w), x7));
    return d * s;
}

// Threadgroup-memory IQ4_NL LUT helpers (hits 32-byte TG SRAM instead of constant-cache gathers)
inline half4 iq4nl_lut4_tg(uint packed_nibbles, threadgroup const half * lut) {
    return half4(
        lut[(packed_nibbles      ) & 0xFu],
        lut[(packed_nibbles >>  8) & 0xFu],
        lut[(packed_nibbles >> 16) & 0xFu],
        lut[(packed_nibbles >> 24) & 0xFu]);
}

inline void unpack_iq4_nl_soa_h4_tg(
        uint4 q, threadgroup const half * lut,
        thread half4 & w0, thread half4 & w1, thread half4 & w2, thread half4 & w3,
        thread half4 & w4, thread half4 & w5, thread half4 & w6, thread half4 & w7) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    w0 = iq4nl_lut4_tg(lo.x, lut); w1 = iq4nl_lut4_tg(lo.y, lut);
    w2 = iq4nl_lut4_tg(lo.z, lut); w3 = iq4nl_lut4_tg(lo.w, lut);
    w4 = iq4nl_lut4_tg(hi.x, lut); w5 = iq4nl_lut4_tg(hi.y, lut);
    w6 = iq4nl_lut4_tg(hi.z, lut); w7 = iq4nl_lut4_tg(hi.w, lut);
}

inline float dot_iq4_nl_soa_h4_tg_f32(
        uint4 q, float d, threadgroup const half * lut,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;

    float s = float(dot(iq4nl_lut4_tg(lo.x, lut), x0)) + float(dot(iq4nl_lut4_tg(lo.y, lut), x1))
            + float(dot(iq4nl_lut4_tg(lo.z, lut), x2)) + float(dot(iq4nl_lut4_tg(lo.w, lut), x3))
            + float(dot(iq4nl_lut4_tg(hi.x, lut), x4)) + float(dot(iq4nl_lut4_tg(hi.y, lut), x5))
            + float(dot(iq4nl_lut4_tg(hi.z, lut), x6)) + float(dot(iq4nl_lut4_tg(hi.w, lut), x7));
    return d * s;
}

// Dequantize SoA Q4_0 block (32 elements) to half4[8]
inline void dequant_q4_0_soa_blk32(uint4 q, half bd, thread half4 reg[8]) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    const half  md = -8.0h * bd;

    reg[0] = half4(as_type<uchar4>(lo.x)) * bd + md;
    reg[1] = half4(as_type<uchar4>(lo.y)) * bd + md;
    reg[2] = half4(as_type<uchar4>(lo.z)) * bd + md;
    reg[3] = half4(as_type<uchar4>(lo.w)) * bd + md;
    reg[4] = half4(as_type<uchar4>(hi.x)) * bd + md;
    reg[5] = half4(as_type<uchar4>(hi.y)) * bd + md;
    reg[6] = half4(as_type<uchar4>(hi.z)) * bd + md;
    reg[7] = half4(as_type<uchar4>(hi.w)) * bd + md;
}

// Dequantize SoA Q8_0 block (32 elements) to half4[8]
inline void dequant_q8_0_soa_blk32(uint4 q_lo, uint4 q_hi, half d, thread half4 reg[8]) {
    reg[0] = half4(as_type<char4>(q_lo.x)) * d;
    reg[1] = half4(as_type<char4>(q_lo.y)) * d;
    reg[2] = half4(as_type<char4>(q_lo.z)) * d;
    reg[3] = half4(as_type<char4>(q_lo.w)) * d;
    reg[4] = half4(as_type<char4>(q_hi.x)) * d;
    reg[5] = half4(as_type<char4>(q_hi.y)) * d;
    reg[6] = half4(as_type<char4>(q_hi.z)) * d;
    reg[7] = half4(as_type<char4>(q_hi.w)) * d;
}

// Dequantize SoA IQ4_NL block (32 elements) to half4[8]
inline void dequant_iq4_nl_soa_blk32(uint4 q, half d, thread half4 reg[8]) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;

    reg[0] = iq4nl_lut4(lo.x) * d;
    reg[1] = iq4nl_lut4(lo.y) * d;
    reg[2] = iq4nl_lut4(lo.z) * d;
    reg[3] = iq4nl_lut4(lo.w) * d;
    reg[4] = iq4nl_lut4(hi.x) * d;
    reg[5] = iq4nl_lut4(hi.y) * d;
    reg[6] = iq4nl_lut4(hi.z) * d;
    reg[7] = iq4nl_lut4(hi.w) * d;
}

// Dequantize one element (idx in 0..255) of a Q6_K block
inline float dequant_q6_K_elem(device const block_q6_K * b, uint idx) {
    const uint n   = idx >> 7;
    const uint rem = idx & 127u;
    const uint q_g = rem >> 5;
    const uint l   = rem & 31u;

    const uint ql_off = n * 64u + ((q_g & 1u) ? 32u : 0u) + l;
    const uint qh_off = n * 32u + l;
    const uint is     = l >> 4;
    const uint sc_idx = n * 8u + q_g * 2u + is;

    const uint8_t ql_byte = b->ql[ql_off];
    const uint8_t qh_byte = b->qh[qh_off];

    const uint low4  = (q_g < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
    const uint high2 = (qh_byte >> (q_g * 2u)) & 0x03u;
    const int  q     = int(low4 | (high2 << 4)) - 32;

    return float(b->d) * float(b->scales[sc_idx]) * float(q);
}

// Dequant 4 strided weights (x[0], x[32], x[64], x[96]) of a Q6_K block at (n, sub, lane16)
inline float4 dequant_q6_K_lane16(device const block_q6_K * b, float d0, uint n, uint sub, uint lane16) {
    const uint l    = sub * 16u + lane16;
    const uint sc_b = n * 8u + sub;
    const uint qh   = b->qh[n * 32u + l];
    const uint qa   = b->ql[n * 64u + l];
    const uint qb   = b->ql[n * 64u + l + 32u];
    const float4 qv = float4(
        int((qa & 0x0Fu) | (((qh     ) & 3u) << 4)) - 32,
        int((qb & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32,
        int((qa >> 4)    | (((qh >> 4) & 3u) << 4)) - 32,
        int((qb >> 4)    | (((qh >> 6) & 3u) << 4)) - 32);
    const float4 sv = float4(b->scales[sc_b + 0u], b->scales[sc_b + 2u], b->scales[sc_b + 4u], b->scales[sc_b + 6u]);
    return (d0 * sv) * qv;
}

// Generic row dot product across 16 lanes (lane16 = 0..15) for a 32-aligned K row.
// Supports Q8_0 SoA, Q4_0 SoA, IQ4_NL SoA, Q6_K, BF16, F32.
inline float dot_row_lane16(
        device const char   * w_base,
        uint                  dtype,
        uint                  K,
        uint                  N_rows,
        uint                  row,
        device const float  * x,
        uint                  lane16) {
    float acc = 0.0f;
    if (dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) row * nb * 2u;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 32u) + (ulong) row * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            acc += dot_q8_0_soa_h4(qs[ib * 2u], qs[ib * 2u + 1u], float(sc[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    } else if (dtype == Q4M_TYPE_IQ4_NL) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) row * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16u) + (ulong) row * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            acc += dot_iq4_nl_soa_h4(qs[ib], float(sc[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    } else if (dtype == Q4M_TYPE_Q4_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) row * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16u) + (ulong) row * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
            acc += dot_q4_0_soa_h4(qs[ib], float(sc[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        }
    } else if (dtype == Q4M_TYPE_Q6_K) {
        const uint nb = K / 256u;
        device const block_q6_K * bw = (device const block_q6_K *) w_base + (ulong) row * nb;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q6_K * b = bw + ib;
            const float d = float(b->d);
            const uint base_x = ib * 256u;
            for (uint n = 0; n < 2u; ++n) {
                for (uint sub = 0; sub < 2u; ++sub) {
                    const uint xoff = base_x + n * 128u + sub * 16u + lane16;
                    const float4 wv = dequant_q6_K_lane16(b, d, n, sub, lane16);
                    acc += dot(wv, float4(x[xoff], x[xoff + 32u], x[xoff + 64u], x[xoff + 96u]));
                }
            }
        }
    } else if (dtype == Q4M_TYPE_BF16) {
        device const ushort4 * w4 = (device const ushort4 *) w_base + (ulong) row * (K / 4u);
        device const float4  * x4 = (device const float4  *) x;
        for (uint i = lane16; i < K / 4u; i += 16u) {
            acc += dot(bf16x4_to_f32x4(w4[i]), x4[i]);
        }
    } else if (dtype == Q4M_TYPE_F16) {
        device const half4  * w4 = (device const half4  *) w_base + (ulong) row * (K / 4u);
        device const float4 * x4 = (device const float4 *) x;
        for (uint i = lane16; i < K / 4u; i += 16u) {
            acc += dot(float4(w4[i]), x4[i]);
        }
    } else if (dtype == Q4M_TYPE_F32) {
        device const float4 * w4 = (device const float4 *) w_base + (ulong) row * (K / 4u);
        device const float4 * x4 = (device const float4 *) x;
        for (uint i = lane16; i < K / 4u; i += 16u) {
            acc += dot(w4[i], x4[i]);
        }
    }
    return simd_sum16(acc);
}

// Dequantize 32 elements (sub32 in 0..7) of a Q6_K block to half4[8]
inline void dequant_q6_K_blk32(device const block_q6_K * b, uint sub32, thread half4 reg[8]) {
    const uint n   = sub32 >> 2;
    const uint q_g = sub32 & 3u;
    const uint ql_base = n * 64u + ((q_g & 1u) ? 32u : 0u);
    const uint qh_base = n * 32u;
    const float d = float(b->d);
    const float sc0 = d * float(b->scales[n * 8u + q_g * 2u + 0u]);
    const float sc1 = d * float(b->scales[n * 8u + q_g * 2u + 1u]);
    const uint sh_qh = q_g * 2u;

    for (uint i = 0; i < 8u; ++i) {
        const float sc = (i < 4u) ? sc0 : sc1;
        const uint l0 = i * 4u;
        float4 vals;
        for (uint j = 0; j < 4u; ++j) {
            const uint l = l0 + j;
            const uint8_t ql_b = b->ql[ql_base + l];
            const uint8_t qh_b = b->qh[qh_base + l];
            const uint low4  = (q_g < 2u) ? (ql_b & 0x0Fu) : (ql_b >> 4);
            const uint high2 = (qh_b >> sh_qh) & 0x03u;
            vals[j] = sc * float(int(low4 | (high2 << 4)) - 32);
        }
        reg[i] = half4(vals);
    }
}

// Shared 4-step 8x8 MMA block multiply-accumulate for SoA Q8_0 / Q4_0 / IQ4_NL (NT rows x 8 tokens)
template <typename Q, short NT>
inline void q4m_mma_blk32_step_tg(
        thread const typename Q::quants qc[NT],
        thread const float              dc[NT],
        float2                          b0_0,
        float2                          b0_1,
        float2                          b1_0,
        float2                          b1_1,
        threadgroup const half        * s_iq4nl,
        thread float                    acc[NT][2]) {
    simdgroup_float8x8 mp[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    #pragma unroll
    for (short s = 0; s < 4; ++s) {
        const float2 v0 = Q::b1_step(s) ? b1_0 : b0_0;
        const float2 v1 = Q::b1_step(s) ? b1_1 : b0_1;
        simdgroup_float8x8 mb;
        mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
        mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const half2 h = Q::frag_tg(qc[t], s, s_iq4nl);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
        }
    }
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc[t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[t][0]);
        acc[t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[t][1]);
    }
}

template <short NT>
inline float q4m_mma_tg_reduce4(
        thread const float acc[NT][2],
        threadgroup float * red,
        ushort sg_id,
        ushort lane) {
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        red[(sg_id * NT + t) * 64 + 2 * lane + 0] = acc[t][0];
        red[(sg_id * NT + t) * 64 + 2 * lane + 1] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = uint(sg_id) * 32u + uint(lane);
    return red[0u * (NT * 64u) + idx] + red[1u * (NT * 64u) + idx]
         + red[2u * (NT * 64u) + idx] + red[3u * (NT * 64u) + idx];
}

template <short NT>
inline float2 q4m_mma_tg_reduce4_2(
        thread const float acc_a[NT][2],
        thread const float acc_b[NT][2],
        threadgroup float * red_a,
        threadgroup float * red_b,
        ushort sg_id,
        ushort lane) {
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        red_a[(sg_id * NT + t) * 64 + 2 * lane + 0] = acc_a[t][0];
        red_a[(sg_id * NT + t) * 64 + 2 * lane + 1] = acc_a[t][1];
        red_b[(sg_id * NT + t) * 64 + 2 * lane + 0] = acc_b[t][0];
        red_b[(sg_id * NT + t) * 64 + 2 * lane + 1] = acc_b[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint idx = uint(sg_id) * 32u + uint(lane);
    const float sa = red_a[0u * (NT * 64u) + idx] + red_a[1u * (NT * 64u) + idx]
                   + red_a[2u * (NT * 64u) + idx] + red_a[3u * (NT * 64u) + idx];
    const float sb = red_b[0u * (NT * 64u) + idx] + red_b[1u * (NT * 64u) + idx]
                   + red_b[2u * (NT * 64u) + idx] + red_b[3u * (NT * 64u) + idx];
    return float2(sa, sb);
}

inline void q4m_hc_combine_2rows(
        device float       * res_hc,
        device const float * hc_inject,
        uint                 tok,
        uint                 r0,
        bool                 has_r1,
        float                v0,
        float                v1) {
    device const float * inj = hc_inject + (ulong) tok * Q4M_HC_MULT;
    device float * dst_t = res_hc + (ulong) tok * Q4M_HC_DIM + r0;
    #pragma unroll
    for (uint s = 0; s < Q4M_HC_MULT; ++s) {
        const float w_inj = 2.0f * q4m_sigmoid(inj[s]);
        dst_t[s * Q4M_N_EMBD] += v0 * w_inj;
        if (has_r1) {
            dst_t[s * Q4M_N_EMBD + 1u] += v1 * w_inj;
        }
    }
}

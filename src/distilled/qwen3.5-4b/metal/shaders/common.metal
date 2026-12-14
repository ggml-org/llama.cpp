// GGUF quantization block structs (packed to exact byte sizes)
struct block_q4_1 {
    half    d;
    half    m;
    uint8_t qs[16];
};

struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

inline half q35m_to_half(float x) {
    return half(clamp(x, -65504.0f, 65504.0f));
}

template <typename T>
inline T q35m_cast_from_f32(float v);

template <>
inline float q35m_cast_from_f32<float>(float v) {
    return v;
}

template <>
inline half q35m_cast_from_f32<half>(float v) {
    return q35m_to_half(v);
}

inline float q35m_silu(float x) {
    if (x < -80.0f) return 0.0f;
    return x / (1.0f + exp(-x));
}

inline float q35m_sigmoid(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

inline float q35m_softplus(float x) {
    if (x >  20.0f) return x;
    if (x < -80.0f) return 0.0f;
    const float ex = exp(x);
    if (ex < 1.0f) {
        // log1p(ex) via atanh series avoids cancellation for small exp(x) under fast math
        const float y  = ex / (2.0f + ex);
        const float y2 = y * y;
        float p = 1.0f / 13.0f;
        p = p * y2 + 1.0f / 11.0f;
        p = p * y2 + 1.0f / 9.0f;
        p = p * y2 + 1.0f / 7.0f;
        p = p * y2 + 1.0f / 5.0f;
        p = p * y2 + 1.0f / 3.0f;
        p = p * y2 + 1.0f;
        return 2.0f * y * p;
    }
    return log(1.0f + ex);
}

// 16-byte-aligned SoA Q4_0 full-block (32-element) dot product with half4 x and FP32 accumulation
inline float dot_q4_0_soa_h4(
        uint4 q, float d,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7,
        float xsum) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;

    const float s = dot(float4(as_type<uchar4>(lo.x)), float4(x0))
                  + dot(float4(as_type<uchar4>(lo.y)), float4(x1))
                  + dot(float4(as_type<uchar4>(lo.z)), float4(x2))
                  + dot(float4(as_type<uchar4>(lo.w)), float4(x3))
                  + dot(float4(as_type<uchar4>(hi.x)), float4(x4))
                  + dot(float4(as_type<uchar4>(hi.y)), float4(x5))
                  + dot(float4(as_type<uchar4>(hi.z)), float4(x6))
                  + dot(float4(as_type<uchar4>(hi.w)), float4(x7));
    return d * (s - 8.0f * xsum);
}

// 16-byte-aligned SoA Q8_0 full-block (32-element) dot product with FP32 accumulation
inline float dot_q8_0_soa_h4(
        uint4 q_lo, uint4 q_hi, float d,
        half4 x0, half4 x1, half4 x2, half4 x3,
        half4 x4, half4 x5, half4 x6, half4 x7) {
    const float s = dot(float4(as_type<char4>(q_lo.x)), float4(x0))
                  + dot(float4(as_type<char4>(q_lo.y)), float4(x1))
                  + dot(float4(as_type<char4>(q_lo.z)), float4(x2))
                  + dot(float4(as_type<char4>(q_lo.w)), float4(x3))
                  + dot(float4(as_type<char4>(q_hi.x)), float4(x4))
                  + dot(float4(as_type<char4>(q_hi.y)), float4(x5))
                  + dot(float4(as_type<char4>(q_hi.z)), float4(x6))
                  + dot(float4(as_type<char4>(q_hi.w)), float4(x7));
    return d * s;
}

inline float simd_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float dot_q4_1_hb(device const block_q4_1 * b, uint is_hi, float4 x0, float4 x1, float4 x2, float4 x3, float xsum) {
    const float bd = float(b->d);
    const float d1 = is_hi ? (bd * 0.0625f) : bd;
    const float d2 = d1 * (1.0f / 256.0f);
    const float m  = float(b->m);
    const ushort m0 = is_hi ? 0x00F0u : 0x000Fu;
    const ushort m1 = m0 << 8;

    device const ushort * qs = (device const ushort *) b->qs;
    const ushort w0 = qs[0], w1 = qs[1], w2 = qs[2], w3 = qs[3];
    const ushort w4 = qs[4], w5 = qs[5], w6 = qs[6], w7 = qs[7];

    float s0 = 0.0f;
    float s1 = 0.0f;
    s0 += float(w0 & m0) * x0.x + float(w1 & m0) * x0.z + float(w2 & m0) * x1.x + float(w3 & m0) * x1.z
        + float(w4 & m0) * x2.x + float(w5 & m0) * x2.z + float(w6 & m0) * x3.x + float(w7 & m0) * x3.z;
    s1 += float(w0 & m1) * x0.y + float(w1 & m1) * x0.w + float(w2 & m1) * x1.y + float(w3 & m1) * x1.w
        + float(w4 & m1) * x2.y + float(w5 & m1) * x2.w + float(w6 & m1) * x3.y + float(w7 & m1) * x3.w;
    return d1 * s0 + d2 * s1 + m * xsum;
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

inline void load_x8_h4(
        device const float4 * xp,
        thread half4 & x0, thread half4 & x1, thread half4 & x2, thread half4 & x3,
        thread half4 & x4, thread half4 & x5, thread half4 & x6, thread half4 & x7) {
    x0 = half4(clamp(xp[0], -65504.0f, 65504.0f));
    x1 = half4(clamp(xp[1], -65504.0f, 65504.0f));
    x2 = half4(clamp(xp[2], -65504.0f, 65504.0f));
    x3 = half4(clamp(xp[3], -65504.0f, 65504.0f));
    x4 = half4(clamp(xp[4], -65504.0f, 65504.0f));
    x5 = half4(clamp(xp[5], -65504.0f, 65504.0f));
    x6 = half4(clamp(xp[6], -65504.0f, 65504.0f));
    x7 = half4(clamp(xp[7], -65504.0f, 65504.0f));
}

// Dequantize one element (idx in 0..255) of a Q6_K block
inline float dequant_q6_K_elem(device const block_q6_K * b, uint idx) {
    const uint n   = idx >> 7;        // 0 or 1 (128-elem half)
    const uint rem = idx & 127u;
    const uint q_g = rem >> 5;        // 0..3 (32-elem quadrant)
    const uint l   = rem & 31u;       // 0..31

    const uint ql_off = n * 64u + ((q_g & 1u) ? 32u : 0u) + l;
    const uint qh_off = n * 32u + l;
    const uint is     = l >> 4;       // 0 or 1
    const uint sc_idx = n * 8u + q_g * 2u + is;

    const uint8_t ql_byte = b->ql[ql_off];
    const uint8_t qh_byte = b->qh[qh_off];

    const uint low4  = (q_g < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
    const uint high2 = (qh_byte >> (q_g * 2u)) & 0x03u;
    const int  q     = int(low4 | (high2 << 4)) - 32;

    return float(b->d) * float(b->scales[sc_idx]) * float(q);
}

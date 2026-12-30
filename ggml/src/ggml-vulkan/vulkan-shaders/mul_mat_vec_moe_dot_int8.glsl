// The dot products of mul_mat_vec_moe.comp with b quantized to q8_1.

#define A_BINDING_0 4
#define A_BINDING_1 5
#include "int8_decode.glsl"

// A lane multiplies PARTS parts of a block, each with PART_WORDS words that have the same scale. It uses all bits of the bytes that it
// loads. So for the types that store the values of several groups in the same bytes, the parts are in these groups.
// Part n is in the group (part_quad() << 2) | part_group(), and part_pair() is its first pair of words.
#if defined(DATA_A_Q2_K) || defined(DATA_A_Q3_K) || defined(DATA_A_Q6_K)
#define BLOCK_LANES 16
#define PARTS 4
#define PART_WORDS 1
uint part_quad(const uint l) { return l / 8; }
uint part_group(const uint l, const uint n) { return n; }
uint part_pair(const uint l, const uint n) { return l % 8 / 2; }
#elif defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
#define BLOCK_LANES 16
#define PARTS 2
#define PART_WORDS 2
uint part_quad(const uint l) { return l / 8; }
uint part_group(const uint l, const uint n) { return l / 4 % 2 * 2 + n; }
uint part_pair(const uint l, const uint n) { return l % 4; }
#elif defined(DATA_A_IQ4_XS)
#define BLOCK_LANES 16
#define PARTS 1
#define PART_WORDS 4
uint part_quad(const uint l) { return l / 8; }
uint part_group(const uint l, const uint n) { return l / 2 % 4; }
uint part_pair(const uint l, const uint n) { return l % 2 * 2; }
#elif BLOCK_GROUPS == 1
// The blocks have 32 values, so there is only one group
#if defined(DATA_A_IQ4_NL)
#define BLOCK_LANES 4
#else
#define BLOCK_LANES 2
#endif
#define PARTS 1
#define PART_WORDS (8 / BLOCK_LANES)
uint part_quad(const uint l) { return 0; }
uint part_group(const uint l, const uint n) { return 0; }
uint part_pair(const uint l, const uint n) { return l * (4 / BLOCK_LANES); }
#else
// iq1, iq2 and iq3: a group per lane
#define BLOCK_LANES 8
#if defined(SCALES16)
#define PARTS 2
#else
#define PARTS 1
#endif
#define PART_WORDS (8 / PARTS)
uint part_quad(const uint l) { return l / 4; }
uint part_group(const uint l, const uint n) { return l % 4; }
uint part_pair(const uint l, const uint n) { return n * 2; }
#endif

// The scale and min of a part are part_scale().x * block_scale().x and -part_scale().y * block_scale().y. The K quants have integers for
// the parts, so that there is only one float multiplication per part.
#if defined(DATA_A_Q2_K)
#define HAS_PART_MIN
vec2 block_scale(const a_block block) { return block_scale_and_min(block); }
ivec2 part_scale(const a_block block, const uint quad, const uint group, const uint pair) {
    const uint x = scale_and_min(block, quad * 8 + group / 2 * 4) >> (group % 2 * 16 + pair / 2 * 8);
    return ivec2(x & 15u, (x >> 4) & 15u);
}
#elif defined(DATA_A_Q3_K) || defined(DATA_A_Q6_K)
vec2 block_scale(const a_block block) { return vec2(block_scale_a(block), 0.0); }
ivec2 part_scale(const a_block block, const uint quad, const uint group, const uint pair) {
    return ivec2(bitfieldExtract(int(int_scales16_a(block, quad * 8 + group / 2 * 4)), int(group % 2 * 16 + pair / 2 * 8), 8), 0);
}
#elif defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
#define HAS_PART_MIN
vec2 block_scale(const a_block block) { return unpackHalf2x16(A_U128(block, 0).x); }
ivec2 part_scale(const a_block block, const uint quad, const uint group, const uint pair) {
    const uvec4 header = A_U128(block, 0);
    return ivec2((int_scales_a(header, quad) >> (group * 8)) & 255u, (int_mins_a(header, quad) >> (group * 8)) & 255u);
}
#else
vec2 block_scale(const a_block block) { return vec2(1.0, 0.0); }
vec2 part_scale(const a_block block, const uint quad, const uint group, const uint pair) {
#if defined(SCALES16)
    return vec2(scale16_a(block, quad * 8 + group * 2 + pair / 2), 0.0);
#else
    return vec2(scale_a(block, (quad << 2) | group), 0.0);
#endif
}
#endif

// The types with a bias use the unsigned values, and correct the sum.
#if defined(A_BIAS)
#define DECODE_A decode_unsigned_a
#else
#define DECODE_A decode_a
#endif

// A step covers ROW_LANES / BLOCK_LANES blocks.
void rows_dot_int8(const bool up, const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    const uint nb = K / QUANT_K;                    // blocks per row
    const uint bps = ROW_LANES / BLOCK_LANES;       // blocks per step
    const uint l = lane % BLOCK_LANES;
    // With one word per part, adjacent lanes split a pair. Odd lanes start 4 bytes later so both lanes get their word in q.x.
    const uint word = PART_WORDS == 1 ? l % 2 : 0;
    [[unroll]] for (uint step = 0; step < (nb + bps - 1) / bps; ++step) {
        const uint bk = step * bps + lane / BLOCK_LANES;
        if (nb % bps != 0 && bk >= nb) {
            continue;
        }
        float sum[MAX_ROWS];
        float min_sum[MAX_ROWS];
        [[unroll]] for (uint i = 0; i < MAX_ROWS; ++i) {
            sum[i] = 0.0;
            min_sum[i] = 0.0;
        }
        int32_t b[PARTS * PART_WORDS];
        float b_scale[PARTS];
        int32_t b_sum[PARTS];
        [[unroll]] for (uint n = 0; n < PARTS; ++n) {
            const uint quad = part_quad(l), group = part_group(l, n), pair = part_pair(l, n);
            // The 4 blocks of b with this part, and its block in them. b_base is in units of 4 values.
#if BLOCK_GROUPS == 1
            const uint x4 = (b_base / 8 + bk) / 4, b_group = (b_base / 8 + bk) % 4;
#else
            const uint x4 = b_base / 32 + bk * 2 + quad, b_group = group;
#endif
            b_scale[n] = float(data_b[x4].ds[b_group].x);
            b_sum[n] = 0;
            [[unroll]] for (uint w = 0; w < PART_WORDS; ++w) {
                b[n * PART_WORDS + w] = data_b[x4].qs[b_group * 8 + word_index(pair + w / 2, word + w % 2)];
                b_sum[n] += dotPacked4x8EXT(0x01010101, b[n * PART_WORDS + w]);
            }
        }
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const uint ib = ib_first + i * nb + bk;
            [[unroll]] for (uint n = 0; n < PARTS; ++n) {
                const uint quad = part_quad(l), group = part_group(l, n), pair = part_pair(l, n);
                int32_t q_sum = 0;
                [[unroll]] for (uint w = 0; w < PART_WORDS; w += 2) {
                    const ivec2 q = ivec2(DECODE_A(a_block(ib, word * 4, up), (quad << 2) | group, pair + w / 2));
                    q_sum += dotPacked4x8EXT(q.x, b[n * PART_WORDS + w]);
#if PART_WORDS > 1
                    q_sum += dotPacked4x8EXT(q.y, b[n * PART_WORDS + w + 1]);
#endif
                }
#if defined(A_BIAS)
                q_sum -= A_BIAS * b_sum[n];
#endif
                const a_block block = a_block(ib, 0, up);
                sum[i] += float(q_sum * part_scale(block, quad, group, pair).x) * b_scale[n];
#if defined(HAS_PART_MIN)
                min_sum[i] += float(b_sum[n] * part_scale(block, quad, group, pair).y) * b_scale[n];
#endif
            }
        }
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const vec2 dm = block_scale(a_block(ib_first + i * nb + bk, 0, up));
            acc[i] += sum[i] * dm.x - min_sum[i] * dm.y;
        }
    }
}

void rows_dot(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    rows_dot_int8(false, ib_first, b_base, lane, acc);
}
void rows_dot_up(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    rows_dot_int8(true, ib_first, b_base, lane, acc);
}

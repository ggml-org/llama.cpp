// How the quantized types store the weights of a row, for the shaders that multiply them as int8.
//
// - A group is 32 values. A block of the type has BLOCK_GROUPS groups in BLOCK_BYTES bytes.
// - A group has 8 words of 4 int8 values. They are decoded in pairs that come from the same bytes or from bytes next to each other.
//   pair (0 to 3) selects them, and word_index() is the position of a word in the group.
// - decode_a() returns both words of the pair.
// - The value of a weight is decode_a() * scale_a() + min_a(). Types without a min don't have min_a(), and the others define
//   HAS_MIN. Types with a scale for each 16 values define SCALES16, and have scale16_a() instead of scale_a().
//   q2_K also has a min for each 16 values, MINS16 and min16_a().
//
// The functions take the offset of a block in the buffer in bytes, and a group. The group can also be one in the blocks after that.
// With DECODE_IN_CALLBACK, decode_a() is for the decode callbacks of coopMatLoadTensorNV, and takes their buffer reference.

#include "types.glsl"

// A_ALIGN is the alignment of the words in bytes.
#if defined(DATA_A_Q2_0)
#define BLOCK_BYTES 18
#define BLOCK_GROUPS 2
#define A_ALIGN 2
#elif defined(DATA_A_Q2_K)
#define BLOCK_BYTES 84
#define BLOCK_GROUPS 8
#define A_ALIGN 4
#define SCALES16
#define MINS16
#elif defined(DATA_A_Q3_K)
#define BLOCK_BYTES 110
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#define SCALES16
#elif defined(DATA_A_Q4_K)
#define BLOCK_BYTES 144
#define BLOCK_GROUPS 8
#define A_ALIGN 16
#define HAS_MIN
#elif defined(DATA_A_Q5_K)
#define BLOCK_BYTES 176
#define BLOCK_GROUPS 8
#define A_ALIGN 16
#define HAS_MIN
#elif defined(DATA_A_Q6_K)
#define BLOCK_BYTES 210
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#define SCALES16
#elif defined(DATA_A_Q4_0)
#define BLOCK_BYTES 18
#define BLOCK_GROUPS 1
#define A_ALIGN 2
#elif defined(DATA_A_Q4_1)
#define BLOCK_BYTES 20
#define BLOCK_GROUPS 1
#define A_ALIGN 4
#define HAS_MIN
#elif defined(DATA_A_Q5_0)
#define BLOCK_BYTES 22
#define BLOCK_GROUPS 1
#define A_ALIGN 2
#elif defined(DATA_A_Q5_1)
#define BLOCK_BYTES 24
#define BLOCK_GROUPS 1
#define A_ALIGN 4
#define HAS_MIN
#elif defined(DATA_A_Q8_0)
#define BLOCK_BYTES 34
#define BLOCK_GROUPS 1
#define A_ALIGN 2
#elif defined(DATA_A_IQ1_S)
#define BLOCK_BYTES 50
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#elif defined(DATA_A_IQ1_M)
#define BLOCK_BYTES 56
#define BLOCK_GROUPS 8
#define A_ALIGN 8
#define SCALES16
#elif defined(DATA_A_IQ2_XXS)
#define BLOCK_BYTES 66
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#elif defined(DATA_A_IQ2_XS)
#define BLOCK_BYTES 74
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#define SCALES16
#elif defined(DATA_A_IQ2_S)
#define BLOCK_BYTES 82
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#define SCALES16
#elif defined(DATA_A_IQ3_XXS)
#define BLOCK_BYTES 98
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#elif defined(DATA_A_IQ3_S)
#define BLOCK_BYTES 110
#define BLOCK_GROUPS 8
#define A_ALIGN 2
#elif defined(DATA_A_IQ4_NL)
#define BLOCK_BYTES 18
#define BLOCK_GROUPS 1
#define A_ALIGN 2
#elif defined(DATA_A_IQ4_XS)
#define BLOCK_BYTES 136
#define BLOCK_GROUPS 8
#define A_ALIGN 4
#elif defined(DATA_A_MXFP4)
#define BLOCK_BYTES 17
#define BLOCK_GROUPS 1
#define A_ALIGN 1
#elif defined(DATA_A_NVFP4)
#define BLOCK_BYTES 36
#define BLOCK_GROUPS 2
#define A_ALIGN 4
#define SCALES16
#endif

// The block and the group in it for the 32 values at index i / 32
uint block_of(const uint i32) { return i32 / BLOCK_GROUPS * BLOCK_BYTES; }
uint group_of(const uint i32) { return i32 % BLOCK_GROUPS; }

#if !defined(A_BINDING_0)
#define A_BLOCK uint
#define A_OFFSET(block) (block)
#define A_U16(block, i)  data_a_u16[i]
#define A_U32(block, i)  data_a_u32[i]
#define A_U64(block, i)  data_a_u64[i]
#define A_U128(block, i) data_a_u128[i]
layout(binding = 0) readonly buffer BUF_A_U16  { uint16_t data_a_u16[]; };
layout(binding = 0) readonly buffer BUF_A_U32  { uint data_a_u32[]; };
layout(binding = 0) readonly buffer BUF_A_U64  { uvec2 data_a_u64[]; };
layout(binding = 0) readonly buffer BUF_A_U128 { uvec4 data_a_u128[]; };
#if A_ALIGN == 1
layout(binding = 0) readonly buffer BUF_A_U8   { uint8_t data_a_u8[]; };
#endif
#else
// For a shader with weights in two bindings, A_BINDING_0 and A_BINDING_1. A block is its index and its binding, and an offset in it in
// bytes. The group has to be in this block. Only for the types with an alignment of 2 to 16 bytes.
struct a_block { uint index; uint offset; bool second; };
#define A_BLOCK a_block
#define A_OFFSET(block) (block.offset)
#define A_U16(block, i)  (block.second ? data_a1_u16[block.index].v[i]  : data_a0_u16[block.index].v[i])
#define A_U32(block, i)  (block.second ? data_a1_u32[block.index].v[i]  : data_a0_u32[block.index].v[i])
#define A_U64(block, i)  (block.second ? data_a1_u64[block.index].v[i]  : data_a0_u64[block.index].v[i])
#define A_U128(block, i) (block.second ? data_a1_u128[block.index].v[i] : data_a0_u128[block.index].v[i])
struct block_u16 { uint16_t v[BLOCK_BYTES / 2]; };
layout(binding = A_BINDING_0) readonly buffer BUF_A0_U16 { block_u16 data_a0_u16[]; };
layout(binding = A_BINDING_1) readonly buffer BUF_A1_U16 { block_u16 data_a1_u16[]; };
#if A_ALIGN >= 4
struct block_u32 { uint v[BLOCK_BYTES / 4]; };
layout(binding = A_BINDING_0) readonly buffer BUF_A0_U32 { block_u32 data_a0_u32[]; };
layout(binding = A_BINDING_1) readonly buffer BUF_A1_U32 { block_u32 data_a1_u32[]; };
#endif
#if A_ALIGN >= 8
struct block_u64 { uvec2 v[BLOCK_BYTES / 8]; };
layout(binding = A_BINDING_0) readonly buffer BUF_A0_U64 { block_u64 data_a0_u64[]; };
layout(binding = A_BINDING_1) readonly buffer BUF_A1_U64 { block_u64 data_a1_u64[]; };
#endif
#if A_ALIGN >= 16
struct block_u128 { uvec4 v[BLOCK_BYTES / 16]; };
layout(binding = A_BINDING_0) readonly buffer BUF_A0_U128 { block_u128 data_a0_u128[]; };
layout(binding = A_BINDING_1) readonly buffer BUF_A1_U128 { block_u128 data_a1_u128[]; };
#endif
#endif

// Loads from the buffer. block + offset is the address in bytes, and var is a part of it that depends on the invocation.
uint load16(const A_BLOCK block, const uint offset, const uint var) { return A_U16(block, (A_OFFSET(block) + offset + var) / 2); }

uint load32(const A_BLOCK block, const uint offset, const uint var) {
    const uint x = A_OFFSET(block) + offset + var;
#if A_ALIGN >= 4
    return A_U32(block, x / 4);
#elif A_ALIGN == 2
    return pack32(u16vec2(A_U16(block, x / 2), A_U16(block, x / 2 + 1)));
#else
    return pack32(u8vec4(data_a_u8[x], data_a_u8[x + 1], data_a_u8[x + 2], data_a_u8[x + 3]));
#endif
}

uvec2 load64(const A_BLOCK block, const uint offset, const uint var) {
#if A_ALIGN >= 8
    return A_U64(block, (A_OFFSET(block) + offset + var) / 8);
#elif A_ALIGN == 4
    const uint x = (A_OFFSET(block) + offset + var) / 4;
    return uvec2(A_U32(block, x), A_U32(block, x + 1));
#else
    return uvec2(load32(block, offset, var), load32(block, offset + 4, var));
#endif
}

#if !defined(DECODE_IN_CALLBACK)
#define A_ADDR A_BLOCK
#else
#define A_ADDR decode_buf_a
#define BK_BYTES (BLOCK_BYTES * 8 / BLOCK_GROUPS)   // for the BK = 256 values of a load in mul_mmq_small_n_cm2.comp

const uint BLOCK_K = BLOCK_GROUPS * 32;
// The address of a row is a multiple of the size of a block. A load goes past the end of this struct when BK is several blocks.
struct block_a { uint8_t bytes[BLOCK_BYTES]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer decode_buf_a { block_a data; };

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer buf64 { uint64_t v[256]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer buf32 { uint v[1024]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer buf16 { uint16_t v[2048]; };

// coopMatLoadTensorNV starts at a multiple of 16 bytes, and the block of BK values is this many bytes after that. The
// shader sets it for each block.
#if BK_BYTES % 16 != 0 || BLOCK_GROUPS < 8
#define HAS_MISALIGN
uint a_misalign;
#else
const uint a_misalign = 0;
#endif

// offset only depends on the group, so it is a compile-time constant once the callbacks are inlined and the loop over the groups is
// unrolled. The conditions and shifts that use it cost nothing then. var is the part of the address that depends on the invocation. It
// is added first, so that all loads of an invocation share one address. var is a multiple of the size of the load.
uint load16(const decode_buf_a a, const uint offset, const uint var) {
    return buf16(uint64_t(a) + a_misalign + var).v[offset / 2];
}

// For types where BK_BYTES is a multiple of 4
uint load32(const decode_buf_a a, const uint offset, const uint var) {
    buf32 words = buf32(uint64_t(a) + a_misalign + var);
    const uint shift = offset % 4 * 8;     // a constant
    const uint x = words.v[offset / 4] >> shift;
    return shift == 0 ? x : x | (words.v[offset / 4 + 1] << (32 - shift));
}

uvec2 load64(const decode_buf_a a, const uint offset, const uint var) {
#if BK_BYTES % 8 == 0
    buf64 words = buf64(uint64_t(a) + a_misalign + var);
    const uint shift = offset % 8 * 8;     // a constant
    const uint64_t x = words.v[offset / 8] >> shift;
    return unpack32(shift == 0 ? x : x | (words.v[offset / 8 + 1] << (64 - shift)));
#else
    // The value can be in two 8-byte words. Both have to be inside of the buffer, for the first and the last block too. The shifts by
    // 1 and 8 are separate because a shift by 64 is undefined.
    if (offset % 8 == 0) {
        // q3_K, q6_K: the word with the first byte, and the next one. These values are never at the end of a block.
        const uint64_t start = uint64_t(a) + a_misalign;
        const uint shift = uint(start) % 8 * 8;
        buf64 words = buf64((start & ~uint64_t(7)) + var);
        return unpack32((words.v[offset / 8] >> shift) | ((words.v[offset / 8 + 1] << 1) << (63 - shift)));
    }
    // iq2_xxs, iq3_s: the word with the last byte, and the previous one. These values are never at the start of a block.
    const uint64_t last = uint64_t(a) + a_misalign + offset % 8 + 7;
    const uint shift = uint(last) % 8 * 8;
    buf64 words = buf64((last & ~uint64_t(7)) - 8 + var);
    return unpack32(((words.v[offset / 8] >> 8) >> shift) | (words.v[offset / 8 + 1] << (56 - shift)));
#endif
}
#endif

// load64(a, offset, 0)[i]. The callbacks load both words, because the loads for other groups can use the other one.
uint load64_word(const A_ADDR a, const uint offset, const uint i) {
#if defined(DECODE_IN_CALLBACK)
    return load64(a, offset, 0)[i];
#else
    return load32(a, offset, i * 4);
#endif
}

// The first word from x, and the second one from x >> shift
uvec2 words(const uint x, const uint shift) { return uvec2(x, x >> shift); }

// The low nibbles of the bytes of x, and the high ones
uvec2 nibbles(const uint x) { return words(x, 4) & 0x0f0f0f0fu; }

// Subtracts y from each byte of x. The bytes of x must be below y + 128. Mesa compiles this better than unpack8 and pack32.
uvec2 sub_bytes(const uvec2 x, const uint y) {
    return (x + (128 - y) * 0x01010101u) ^ 0x80808080u;
}

// Negates the bytes of x that have a 1 in the same byte of negative. Those bytes must not be zero.
uvec2 negate_bytes(const uvec2 x, const uvec2 negative) {
    return (x ^ ((negative << 8) - negative)) + negative;
}

float half_to_float(const uint x) { return unpackHalf2x16(x).x; }

#if defined(DATA_A_Q2_0)
// fp16 scale, 64 values of 2 bits. A byte has a word.
#define A_BIAS 1
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uint bits = load16(a, group / 2 * BLOCK_BYTES + 2 + group % 2 * 8, pair * 2);
    // Move the bit pairs to the bytes.
    uvec2 x = words(bits, 8) & 0xffu;
    x = (x | (x << 12)) & 0x000f000fu;
    return (x | (x << 6)) & 0x03030303u;
}
float scale_a(const A_BLOCK block, const uint group) { return half_to_float(load16(block, group / 2 * BLOCK_BYTES, 0)); }

#elif defined(DATA_A_Q2_K)
// 16 bytes with the 4 bit scales and mins of 16 values, 64 bytes with the values, fp16 d, fp16 dmin
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    return (load64(a, 16 + group / 4 * 32, pair * 8) >> (group % 4 * 2)) & 0x03030303u;
}
uint scale_and_min(const A_BLOCK block, const uint h) { return load32(block, h / 4 * 4, 0) >> (h % 4 * 8); }
vec2 block_scale_and_min(const A_BLOCK block) { return unpackHalf2x16(load32(block, 80, 0)); }
float scale16_a(const A_BLOCK block, const uint h) { return float(scale_and_min(block, h) & 15u) * block_scale_and_min(block).x; }
float min16_a(const A_BLOCK block, const uint h) { return -float((scale_and_min(block, h) >> 4) & 15u) * block_scale_and_min(block).y; }

#elif defined(DATA_A_Q3_K)
// 32 bytes with the high bit, 64 bytes with the low 2 bits, 12 bytes with the 6 bit scales of 16 values, fp16 d
#define A_BIAS 4
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uvec2 high = load64(a, 0, pair * 8) >> group;
    const uvec2 low  = load64(a, 32 + group / 4 * 32, pair * 8) >> (group % 4 * 2);
    return (low & 0x03030303u) | ((high & 0x01010101u) << 2);
}
// The int8 scales of 4 times 16 values, h is a multiple of 4. They have 4 low bits and 2 high bits.
uint int_scales16_a(const A_BLOCK block, const uint h) {
    const uint low  = (load32(block, 96, h % 8) >> (h / 8 * 4)) & 0x0f0f0f0fu;
    const uint high = (load32(block, 104, 0) >> (h / 4 * 2)) & 0x03030303u;
    return ((low | (high << 4)) + 0x60606060u) ^ 0x80808080u;
}
float block_scale_a(const A_BLOCK block) { return half_to_float(load16(block, 108, 0)); }

#elif defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// q4_K: fp16 d, fp16 dmin, 12 bytes with the 6 bit scales and mins, 128 bytes of nibbles
// q5_K: the same, but 32 bytes with the high bits of the values come before the nibbles
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
#if defined(DATA_A_Q4_K)
    return (load64(a, 16 + group / 2 * 32, pair * 8) >> (group % 2 * 4)) & 0x0f0f0f0fu;
#else
    const uvec2 low  = load64(a, 48 + group / 2 * 32, pair * 8) >> (group % 2 * 4);
    const uvec2 high = load64(a, 16, pair * 8) >> group;
    return (low & 0x0f0f0f0fu) | ((high & 0x01010101u) << 4);
#endif
}
// The 6 bit values of the groups 0 to 3 (quad = 0) or 4 to 7 (quad = 1), in the bytes of the result. The groups 0 to 3 have them in the
// bytes of x. The groups 4 to 7 have the high 2 bits there, and the low 4 in y.
uint unpack_6bit(const uint x, const uint y, const uint quad) {
    return quad == 0 ? x & 0x3f3f3f3fu : (y & 0x0f0f0f0fu) | ((x >> 2) & 0x30303030u);
}
uint int_scales_a(const uvec4 header, const uint quad) { return unpack_6bit(header.y, header.w, quad); }
uint int_mins_a(const uvec4 header, const uint quad) { return unpack_6bit(header.z, header.w >> 4, quad); }
float scale_a(const A_BLOCK block, const uint group) {
    const uvec4 header = A_U128(block, A_OFFSET(block) / 16);
    return float((int_scales_a(header, group / 4) >> (group % 4 * 8)) & 255u) * unpackHalf2x16(header.x).x;
}
float min_a(const A_BLOCK block, const uint group) {
    const uvec4 header = A_U128(block, A_OFFSET(block) / 16);
    return -float((int_mins_a(header, group / 4) >> (group % 4 * 8)) & 255u) * unpackHalf2x16(header.x).y;
}

#elif defined(DATA_A_Q6_K)
// 128 bytes with the low nibbles, 64 bytes with the high 2 bits, 16 int8 scales, fp16 d
#define A_BIAS 32
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uvec2 low  = load64(a, group / 4 * 64 + group % 2 * 32, pair * 8) >> (group / 2 % 2 * 4);
    const uvec2 high = load64(a, 128 + group / 4 * 32, pair * 8) >> (group % 4 * 2);
    return (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4);
}
// The int8 scales of 4 times 16 values, h is a multiple of 4
uint int_scales16_a(const A_BLOCK block, const uint h) { return load32(block, 192, h); }
float block_scale_a(const A_BLOCK block) { return half_to_float(load16(block, 208, 0)); }

#elif defined(DATA_A_Q8_0)
// fp16 scale, 32 int8 values
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
#if defined(DECODE_IN_CALLBACK)
    if (ROW_ALIGN < 8) {
        return uvec2(load32(a, group * BLOCK_BYTES + 2, pair * 8), load32(a, group * BLOCK_BYTES + 6, pair * 8));
    }
#endif
    return load64(a, group * BLOCK_BYTES + 2, pair * 8);
}

#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q4_1)
// fp16 scale, fp16 min for q4_1, 16 bytes. The low nibbles are the first 16 values, the high ones the others.
#define PARTS_ARE_HALVES
#if defined(DATA_A_Q4_0)
#define A_BIAS 8
#define VALUES_OFFSET 2
#else
#define A_BIAS 0
#define VALUES_OFFSET 4
#endif
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    return nibbles(load32(a, group * BLOCK_BYTES + VALUES_OFFSET, pair * 4));
}

#elif defined(DATA_A_Q5_0) || defined(DATA_A_Q5_1)
// fp16 scale, fp16 min for q5_1, 4 bytes with the high bits, 16 bytes with the low 4 bits like q4_0
#define PARTS_ARE_HALVES
#if defined(DATA_A_Q5_0)
#define A_BIAS 16
#define HIGH_BITS_OFFSET 2
#else
#define A_BIAS 0
#define HIGH_BITS_OFFSET 4
#endif
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uint start = group * BLOCK_BYTES + HIGH_BITS_OFFSET;
    const uint bits  = load32(a, start, 0) >> (pair * 4);
    const uvec2 high = words(bits, 16) & 15u;
    const uvec2 low  = nibbles(load32(a, start + 4, pair * 4));
    // The multiplication puts the 4 high bits into bit 4 of the 4 bytes.
    return low | ((high * 0x02040810u) & 0x10101010u);
}

#elif defined(DATA_A_IQ4_NL) || defined(DATA_A_IQ4_XS)
// iq4_nl: fp16 scale, 16 bytes
// iq4_xs: fp16 d, 2 bytes with the high 2 bits of the scales, 4 bytes with their low 4 bits, 8 times 16 bytes
// The low nibbles are the first 16 values of a group, the high nibbles the others. They are indices into a table.
#define PARTS_ARE_HALVES
#if defined(DATA_A_IQ4_NL)
#define VALUES_OFFSET(g) ((g) * BLOCK_BYTES + 2)
#else
#define VALUES_OFFSET(g) (8 + (g) * 16)
float scale_a(const A_BLOCK block, const uint group) {
    const uint x = load32(block, 0, 0);
    const uint low  = (load32(block, 4, 0) >> (group * 4)) & 15u;
    const uint high = (x >> (16 + group * 2)) & 3u;
    return float(int(low | (high << 4)) - 32) * half_to_float(x);
}
#endif

#if !defined(DECODE_IN_CALLBACK)
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    return uvec2(iq4nl_to_i8x8(load32(a, VALUES_OFFSET(group), pair * 4)));
}
#else
// The table is in shared memory, and mul_mmq_small_n_cm2.comp is faster without it.

// Bits of a where mask is set, else bits of b
uint select_bits(const uint mask, const uint a, const uint b) { return (a & mask) | (b & ~mask); }

// Looks up the 16 nibbles of x without a table: every bit of a table entry is a logic function of the 4 bits of the index. This
// transposes the nibbles, so that a word has the same bit of 8 indices, computes the 8 bits of the entries, and transposes back.
// Returns the entries for the low and the high nibbles of x.x, and then of x.y.
uvec4 lookup(const uvec2 x) {
    const uint a = select_bits(0x33333333u, x.x, x.y << 2), b = select_bits(0x33333333u, x.x >> 2, x.y);
    const uvec4 v = uvec4(a, a >> 1, b, b >> 1);   // the 4 bits of the indices

    uvec4 lo, hi;                                  // the bits 0 to 3 and 4 to 7 of the entries
    const uint t0 = (v.x ^ v.y) | (v.x ^ v.z);
    hi.x = v.x ^ (v.w & t0);
    hi.y = v.y ^ (hi.x & ~v.x);
    hi.z = v.z & (v.y | ~hi.y);
    hi.w = ~v.w;
    const uint t1 = (v.y ^ v.z) & (v.z | hi.y);
    lo.w = t0 ^ (v.w & (t0 & t1));
    const uint t2 = (v.y ^ v.w) & (v.y | lo.w);
    lo.x = (v.z ^ t2) | (~v.x & ~v.z);
    lo.z = t1 | (v.x & t2);
    lo.y = hi.y ^ ((v.x ^ lo.z) & (hi.y | lo.z));

    const uint c01 = select_bits(0x55555555u, lo.x, lo.y << 1), c23 = select_bits(0x55555555u, lo.z, lo.w << 1);
    const uint c45 = select_bits(0x55555555u, hi.x, hi.y << 1), c67 = select_bits(0x55555555u, hi.z, hi.w << 1);
    const uint l0 = select_bits(0x33333333u, c01, c23 << 2), l1 = select_bits(0x33333333u, c01 >> 2, c23);
    const uint h0 = select_bits(0x33333333u, c45, c67 << 2), h1 = select_bits(0x33333333u, c45 >> 2, c67);
    return uvec4(select_bits(0x0f0f0f0fu, l0, h0 << 4), select_bits(0x0f0f0f0fu, l0 >> 4, h0),
                 select_bits(0x0f0f0f0fu, l1, h1 << 4), select_bits(0x0f0f0f0fu, l1 >> 4, h1));
}
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    // A lookup is for two groups, and is the same code in all calls that need it.
    const uint first = group / 2 * 2;
    const uvec2 x = uvec2(load32(a, VALUES_OFFSET(first), pair * 4), load32(a, VALUES_OFFSET(first + 1), pair * 4));
    const uvec4 values = lookup(x);
    return group % 2 == 0 ? values.xy : values.zw;
}
#endif

#elif defined(DATA_A_IQ1_S) || defined(DATA_A_IQ1_M)
// The values are g + 1/8 or g - 1/8, where g is -1, 0 or 1 and comes from a grid. decode_a() returns them times 8, so that they are
// integers from -9 to 9. The grid has g + 1 as nibbles, for 8 values. high has the high 3 bits of the index, and sign is 1 for -1/8.
#define A_BIAS 9
uvec2 decode_iq1(const uint low, const uint high, const uint sign) {
    const uint index = (low & 255u) | ((high & 7u) << 8);
#if defined(DECODE_IN_CALLBACK)
    const uint grid = iq_grid[IQ1S_GRID_GPU_OFFSET / 4 + index];
#else
    const uint grid = iq1s_grid_gpu[index];
#endif
    return nibbles(grid) * 8 + (~sign & 1u) * 0x02020202u;
}
#if defined(DATA_A_IQ1_S)
// fp16 d, 32 bytes with the low bits of the grid indices of 8 values, and for each group 16 bits with the high bits of 4 indices,
// the 3 bit scale and the sign
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uint low  = load16(a, 2 + group * 4, pair / 2 * 2) >> (pair % 2 * 8);
    const uint high = load16(a, 34 + group * 2, 0);
    return decode_iq1(low, high >> (pair * 3), high >> 15);
}
float scale_a(const A_BLOCK block, const uint group) {
    return float(((load16(block, 34 + group * 2, 0) >> 12) & 7u) * 2 + 1) * 0.125 * half_to_float(load16(block, 0, 0));
}
#else
// 32 bytes with the low bits of the grid indices of 8 values, 16 bytes with their high bits and signs, and 4 times 16 bits with the
// 3 bit scales of 4 times 16 values and 4 bits of the fp16 d
uvec2 decode_unsigned_a(const A_ADDR a, const uint group, const uint pair) {
    const uint low  = load32(a, group * 4, 0) >> (pair * 8);
    const uint high = load16(a, 32 + group * 2, 0) >> (pair * 4);
    return decode_iq1(low, high, high >> 3);
}
float scale16_a(const A_BLOCK block, const uint h) {
    const uvec2 scales = load64(block, 48, 0);
    const uvec2 d = ((scales >> 12) & 0x0fu) | ((scales >> 24) & 0xf0u);
    const uint scale = (scales[h / 8] >> (h / 4 % 2 * 16 + h % 4 * 3)) & 7u;
    return float(scale * 2 + 1) * 0.125 * half_to_float(d.x | (d.y << 8));
}
#endif

#elif defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S)
// The grids have the magnitudes of the values, 4 per word. No value is 0. Shaders with callbacks read them from the buffer, and the others
// from their copy in shared memory.
#if defined(DECODE_IN_CALLBACK)
#define GRID(table, offset, index) iq_grid[(offset) + (index)]
#else
#define GRID(table, offset, index) table[index]
#endif

// Negates the bytes of x whose bit in signs is set.
uvec2 apply_signs(const uvec2 x, const uvec2 signs) {
    return negate_bytes(x, ((signs & 15u) * 0x00204081u) & 0x01010101u);
}
// Some types store 7 of 8 signs. The 8th one makes the number of negative values even.
uint add_sign(const uint signs7) { return signs7 | ((bitCount(signs7) & 1u) << 7); }

#if defined(DATA_A_IQ2_XXS)
// fp16 d, and for each group 4 grid indices of 8 values, and a word with 4 times 7 signs and the 4 bit scale
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uvec2 x = load64(a, 2 + group * 8, 0);
    const uint index = (x.x >> (pair * 8)) & 255u;
    return apply_signs(GRID(iq2xxs_grid, IQ2XXS_GRID_OFFSET / 8, index), words(add_sign((x.y >> (pair * 7)) & 127u), 4));
}
float scale_a(const A_BLOCK block, const uint group) {
    return float((load16(block, 2 + group * 8 + 6, 0) >> 12) * 2 + 1) * 0.125 * half_to_float(load16(block, 0, 0));
}
#elif defined(DATA_A_IQ2_XS)
// fp16 d, for each 8 values 16 bits with a 9 bit grid index and 7 signs, 8 bytes with the 4 bit scales of 16 values
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uint x = load16(a, 2 + group * 8, pair * 2);
    return apply_signs(GRID(iq2xs_grid, IQ2XS_GRID_OFFSET / 8, x & 511u), words(add_sign(x >> 9), 4));
}
float scale16_a(const A_BLOCK block, const uint h) {
    return float(((load16(block, 66 + h / 4 * 2, 0) >> (h % 4 * 4)) & 15u) * 2 + 1) * 0.125 * half_to_float(load16(block, 0, 0));
}
#elif defined(DATA_A_IQ2_S)
// fp16 d, 32 grid indices of 8 values, 32 bytes of signs, 8 bytes with the high 2 bits of the indices, 8 bytes with the 4 bit scales of
// 16 values
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uint low   = (load64_word(a, 2 + group / 2 * 8, group % 2) >> (pair * 8)) & 255u;
    const uint signs = load64_word(a, 34 + group / 2 * 8, group % 2) >> (pair * 8);
    const uint high  = (load16(a, 66 + group / 2 * 2, 0) >> (group % 2 * 8 + pair * 2)) & 3u;
    return apply_signs(GRID(iq2s_grid, IQ2S_GRID_OFFSET / 8, low | (high << 8)), words(signs, 4));
}
float scale16_a(const A_BLOCK block, const uint h) {
    return float(((load16(block, 74 + h / 4 * 2, 0) >> (h % 4 * 4)) & 15u) * 2 + 1) * 0.125 * half_to_float(load16(block, 0, 0));
}
#elif defined(DATA_A_IQ3_XXS)
// fp16 d, 64 grid indices of 4 values, and for each group a word with 4 times 7 signs and the 4 bit scale
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uvec2 index = words(load16(a, 2 + group * 8, pair * 2), 8) & 255u;
    const uint signs7 = (load64_word(a, 66 + group / 2 * 8, group % 2) >> (pair * 7)) & 127u;
    const uvec2 magnitudes = uvec2(GRID(iq3xxs_grid, IQ3XXS_GRID_OFFSET / 4, index.x), GRID(iq3xxs_grid, IQ3XXS_GRID_OFFSET / 4, index.y));
    return apply_signs(magnitudes, words(add_sign(signs7), 4));
}
float scale_a(const A_BLOCK block, const uint group) {
    return float((load16(block, 66 + group * 4 + 2, 0) >> 12) * 2 + 1) * 0.25 * half_to_float(load16(block, 0, 0));
}
#else
// fp16 d, 64 grid indices of 4 values, 8 bytes with their high bits, 32 bytes of signs, 4 bytes with 4 bit scales
#define PARTS_ARE_HALVES
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uint bits  = load64_word(a, 66, group / 4) >> (group % 4 * 8 + pair);
    const uint signs = load64_word(a, 74 + group / 2 * 8, group % 2) >> (pair * 4);
    const uvec2 low   = load64(a, 2 + group * 8, 0) >> (pair * 8);
    const uvec2 index = (low & 255u) | ((words(bits, 4) & 1u) << 8);
    const uvec2 magnitudes = uvec2(GRID(iq3s_grid, IQ3S_GRID_OFFSET / 4, index.x), GRID(iq3s_grid, IQ3S_GRID_OFFSET / 4, index.y));
    return apply_signs(magnitudes, words(signs, 16));
}
float scale_a(const A_BLOCK block, const uint group) {
    return float(((load16(block, 106 + group / 4 * 2, 0) >> (group % 4 * 4)) & 15u) * 2 + 1) * half_to_float(load16(block, 0, 0));
}
#endif

#elif defined(DATA_A_MXFP4) || defined(DATA_A_NVFP4)
// Decodes the 4 fp4 values in the low nibbles of the bytes of x, and the 4 in the high nibbles. This returns twice the values, so that
// they are integers: 0, 1, 2, 3, 4, 6, 8, 12 for the codes 0 to 7. Bit 3 of a code is the sign.
uvec2 fp4_to_i8(const uint x) {
    // These are code + e + 2*(code == 7), where e is the mantissa and low exponent bit of codes with the high exponent bit set.
    const uint high = ((x >> 2) & 0x11111111u) | ((x >> 1) & 0x22222222u);
    const uint e = x & high;
    const uint magnitudes = (x & 0x77777777u) + e + ((e << 1) & e & 0x22222222u);
    // No sign for negative zeros
    const uint negative = (x >> 3) & (x | (x >> 1) | (x >> 2)) & 0x11111111u;
    return negate_bytes(nibbles(magnitudes), nibbles(negative));
}

#if defined(DATA_A_MXFP4)
// a power of 2 in fp8 as the scale, 16 bytes with fp4 values like q4_0. decode_a() returns twice the values.
#define PARTS_ARE_HALVES
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    return fp4_to_i8(load32(a, group * BLOCK_BYTES + 1, pair * 4));
}
float scale_a(const A_BLOCK block, const uint group) { return e8m0_to_fp32(data_a_u8[block + group * BLOCK_BYTES]) * 0.5; }
#else
// 4 fp8 scales, and for each scale 8 bytes with 16 fp4 values. The low nibbles are the first 8 of them, the high ones
// the others. decode_a() returns twice the values.
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    return fp4_to_i8(load32(a, group / 2 * BLOCK_BYTES + 4 + group % 2 * 16, pair * 4));
}
float scale16_a(const A_BLOCK block, const uint h) {
    return ue4m3_to_fp32_build((load32(block, h / 4 * BLOCK_BYTES, 0) >> (h % 4 * 8)) & 255u) * 0.5;
}
#endif
#endif

#if defined(DATA_A_Q3_K) || defined(DATA_A_Q6_K)
float scale16_a(const A_BLOCK block, const uint h) {
    return block_scale_a(block) * float(bitfieldExtract(int(int_scales16_a(block, h / 4 * 4)), int(h % 4) * 8, 8));
}
#endif

#ifdef A_BIAS
// The values of these types are stored as unsigned numbers, with A_BIAS added. A shader can also use those and correct for the bias
// with the sum of the values of B.
uvec2 decode_a(const A_ADDR a, const uint group, const uint pair) {
    const uvec2 x = decode_unsigned_a(a, group, pair);
    return A_BIAS == 0 ? x : sub_bytes(x, A_BIAS);
}
#endif

#if BLOCK_GROUPS == 1 && defined(HAS_MIN)
// One load for both. A caller that needs both also only has one.
vec2 scale_and_min_a(const A_BLOCK block, const uint group) { return unpackHalf2x16(load32(block, group * BLOCK_BYTES, 0)); }
float scale_a(const A_BLOCK block, const uint group) { return scale_and_min_a(block, group).x; }
float min_a(const A_BLOCK block, const uint group) { return scale_and_min_a(block, group).y; }
#elif BLOCK_GROUPS == 1 && !defined(DATA_A_MXFP4)
float scale_a(const A_BLOCK block, const uint group) { return half_to_float(load16(block, group * BLOCK_BYTES, 0)); }
#endif

#if defined(DECODE_IN_CALLBACK)
// The scales index and index + 1 as fp16, for an even index
uint scale_pair_a(const A_BLOCK block, const uint index) {
#if defined(DATA_A_MXFP4)
    // fp16 does not have the range of these scales, so this returns the exponents.
    const uint x = block + index * BLOCK_BYTES;
    return uint(data_a_u8[x]) | (uint(data_a_u8[x + BLOCK_BYTES]) << 16);
#elif BLOCK_GROUPS == 1 && BLOCK_BYTES % 4 == 0
    const uint x = block + index * BLOCK_BYTES;
    return (data_a_u32[x / 4] & 0xffffu) | (data_a_u32[(x + BLOCK_BYTES) / 4] << 16);
#elif BLOCK_GROUPS == 1
    // The offset of the second one is not a multiple of 4.
    const uint x = block + index * BLOCK_BYTES;
    return (data_a_u32[x / 4] & 0xffffu) | (data_a_u32[(x + BLOCK_BYTES - 2) / 4] & 0xffff0000u);
#elif defined(SCALES16)
    return packHalf2x16(vec2(scale16_a(block, index), scale16_a(block, index + 1)));
#else
    return packHalf2x16(vec2(scale_a(block, index), scale_a(block, index + 1)));
#endif
}
vec2 unpack_scale_pair(const uint x) {
#if defined(DATA_A_MXFP4)
    return vec2(e8m0_to_fp32(uint8_t(x & 255u)), e8m0_to_fp32(uint8_t(x >> 16))) * 0.5;
#else
    return unpackHalf2x16(x);
#endif
}
#endif

// The position in the group of the first (part = 0) or second word of a pair
uint word_index(const uint pair, const uint part) {
#if defined(PARTS_ARE_HALVES)
    return pair + part * 4;
#elif defined(DATA_A_NVFP4)
    return pair / 2 * 4 + pair % 2 + part * 2;
#else
    return pair * 2 + part;
#endif
}

#if defined(DATA_A_MXFP4) || defined(DATA_A_NVFP4)
// The fp4 values are decoded without the tables of types.glsl, so these don't need to be initialized.
#undef NEEDS_INIT_IQ_SHMEM
#endif

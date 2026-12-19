#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable

// MoE GEMM with cl_qcom_kernel_cooperative_matrix, after the dense coopmat GEMM:
// A is dequantized in f16 and handed to the MMA from registers (no local memory, no barriers in the K loop),
// K-quant scales are decoded once per 256 K and the accumulator is f16. Arguments and layouts as in the
// *_f32_ns_coopmat kernels (q8_0: as kernel_gemm_moe_q8_0_f32_ns). Build with one of -DT_Q4_0 -DT_Q5_0 -DT_Q4_K
// -DT_Q5_K -DT_Q6_K -DT_MXFP4 -DT_Q8_0.
// mxfp4 keeps an f32 accumulator (gpt-oss weights reach 2^9, too large for f16 sums), q8_0 too (faster there).
// Keep the kernel alone in the program.

#define NCOL 32
#if defined(T_MXFP4) || defined(T_Q8_0)
#define ACC_F32
#endif

#ifdef ACC_F32
typedef float acc_t;
#define ACC_ZERO 0.0f
#else
typedef half acc_t;
#define ACC_ZERO 0.0h
#endif

typedef half  mat_a_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 16, CLK_COOPERATIVE_MATRIX_A_QCOM)));
typedef half  mat_b_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 16, NCOL, CLK_COOPERATIVE_MATRIX_B_QCOM)));
typedef acc_t mat_c_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, NCOL, CLK_COOPERATIVE_MATRIX_ACCUMULATOR_QCOM)));

typedef half half1024 __attribute__((ext_vector_type(1024)));
typedef half halfC    __attribute__((ext_vector_type(64 * NCOL)));

typedef union {
    half1024 v;
    half16   h;
} a_row_t;

typedef union {
    halfC  v;
    half16 h[NCOL / 16];
} c_row_t;

// A row: 32 k of one weight row as two half16 (k 0..15, 16..31), into the MMA from registers
#define MMA32(lo, hi, kk) { \
        a_row_t ua0; \
        a_row_t ua1; \
        ua0.h = (lo); \
        ua1.h = (hi); \
        mat_a_t a0 = __builtin_astype(ua0.v, mat_a_t); \
        mat_a_t a1 = __builtin_astype(ua1.v, mat_a_t); \
        mat_b_t b0 = qcom_coop_mat_load(bp + (kk),      CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00); \
        mat_b_t b1 = qcom_coop_mat_load(bp + (kk) + 16, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00); \
        acc = qcom_coop_mat_mulAdd(a0, b0, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM); \
        acc = qcom_coop_mat_mulAdd(a1, b1, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM); }

#define LOAD_Q4(img, qo, q) { \
        q.s0 = read_imageui(img, (int)((qo)           )).x; \
        q.s1 = read_imageui(img, (int)((qo) +     ne01)).x; \
        q.s2 = read_imageui(img, (int)((qo) + 2 * ne01)).x; \
        q.s3 = read_imageui(img, (int)((qo) + 3 * ne01)).x; }

// 8 nibbles (+ high bits) -> half8 in the element order of the f32 kernels
inline half8 nib_to_f16x8(uint v, uint4 hb) {
    uint4 t;
    t.s0 =  v        & 0x000F000F;
    t.s1 = (v >>  4) & 0x000F000F;
    t.s2 = (v >>  8) & 0x000F000F;
    t.s3 = (v >> 12) & 0x000F000F;
    t |= hb | (uint4)(0x64006400);
    return as_half8(t);
}

// 8 signed bytes (k 0..3 in a, 4..7 in b) -> half8 of q + 1152 in the B order (k 0 4 1 5 2 6 3 7):
// (q ^ 0x80) is q + 128 as a byte, 0x6400 | byte is 1024 + byte
inline half8 q8_to_f16x8(uint a, uint b) {
    a ^= 0x80808080;
    b ^= 0x80808080;
    uint4 t;
    t.s0 = ( a        & 0xFF) | ((b & 0x000000FF) << 16);
    t.s1 = ((a >>  8) & 0xFF) | ((b & 0x0000FF00) <<  8);
    t.s2 = ((a >> 16) & 0xFF) |  (b & 0x00FF0000);
    t.s3 =  (a >> 24)         | ((b & 0xFF000000) >>  8);
    return as_half8(t | (uint4)(0x64006400));
}

inline uint4 q5_hbits(uint h) {
    return (uint4)(((h << 4) & 0x10) | ((h << 16) & 0x00100000),
                   ((h << 3) & 0x10) | ((h << 15) & 0x00100000),
                   ((h << 2) & 0x10) | ((h << 14) & 0x00100000),
                   ((h << 1) & 0x10) | ((h << 13) & 0x00100000));
}

inline uint4 q6_hbits(uint h) {
    return (uint4)(((h << 4) & 0x30) | ((h << 12) & 0x00300000),
                   ((h << 2) & 0x30) | ((h << 10) & 0x00300000),
                   ( h       & 0x30) | ((h <<  8) & 0x00300000),
                   ((h >> 2) & 0x30) | ((h <<  6) & 0x00300000));
}

inline half8 mxfp4_to_f16x8(uint v, half d) {
    uint4 t;
    t.s0 = ((v << 9) & 0x0E000E00) | ((v << 12) & 0x80008000);
    t.s1 = ((v << 5) & 0x0E000E00) | ((v <<  8) & 0x80008000);
    t.s2 = ((v << 1) & 0x0E000E00) | ((v <<  4) & 0x80008000);
    t.s3 = ((v >> 3) & 0x0E000E00) | ( v        & 0x80008000);
    return as_half8(t) * d;
}

#define H0 ((uint4)(0))

// ---------------------------------------------------------------- per type
#if defined(T_Q4_0)
#define KNAME kernel_gemm_moe_q4_0_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_q, __global const half * src0_d,
#define BLK 32
#define SETUP \
    const uint qbase = expert * (ne00 / 8)  * ne01 + rl; \
    const uint dbase = expert * (ne00 / 32) * ne01 + rl;
#define BLOCK(k0) { \
        uint4 q; LOAD_Q4(src0_q, qbase + ((k0) / 8) * ne01, q) \
        const half d = src0_d[dbase + ((k0) / 32) * ne01]; \
        MMA32((half16)((nib_to_f16x8(q.s0, H0) - (half8)(1032.0h)) * d, (nib_to_f16x8(q.s1, H0) - (half8)(1032.0h)) * d), \
              (half16)((nib_to_f16x8(q.s2, H0) - (half8)(1032.0h)) * d, (nib_to_f16x8(q.s3, H0) - (half8)(1032.0h)) * d), (k0)) }

#elif defined(T_Q5_0)
#define KNAME kernel_gemm_moe_q5_0_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_qs, __global const uint * src0_qh, __global const half * src0_d,
#define BLK 32
#define SETUP \
    const uint qbase = expert * (ne00 / 8)  * ne01 + rl; \
    const uint dbase = expert * (ne00 / 32) * ne01 + rl;
#define BLOCK(k0) { \
        uint4 q; LOAD_Q4(src0_qs, qbase + ((k0) / 8) * ne01, q) \
        const uint bo = dbase + ((k0) / 32) * ne01; \
        const half d = src0_d[bo]; \
        const uint h = src0_qh[bo]; \
        MMA32((half16)((nib_to_f16x8(q.s0, q5_hbits(h      )) - (half8)(1040.0h)) * d, \
                       (nib_to_f16x8(q.s1, q5_hbits(h >>  8)) - (half8)(1040.0h)) * d), \
              (half16)((nib_to_f16x8(q.s2, q5_hbits(h >> 16)) - (half8)(1040.0h)) * d, \
                       (nib_to_f16x8(q.s3, q5_hbits(h >> 24)) - (half8)(1040.0h)) * d), (k0)) }

#elif defined(T_MXFP4)
#define KNAME kernel_gemm_moe_mxfp4_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_q, __global uchar * src0_d,
#define BLK 32
#define SETUP \
    const uint qbase = expert * (ne00 / 8)  * ne01 + rl; \
    const uint ebase = expert * (ne00 / 32) * ne01 + rl;
// 2^(e - 127 + 14) overflows f16 for e > 128 (gpt-oss ffn_down_exps has e up to 136): second factor
#define BLOCK(k0) { \
        uint4 q; LOAD_Q4(src0_q, qbase + ((k0) / 8) * ne01, q) \
        const uint e = src0_d[ebase + ((k0) / 32) * ne01]; \
        const half d = (half)(as_float(min(e, 128u) << 23) * 16384.0f); \
        half16 h0 = (half16)(mxfp4_to_f16x8(q.s0, d), mxfp4_to_f16x8(q.s1, d)); \
        half16 h1 = (half16)(mxfp4_to_f16x8(q.s2, d), mxfp4_to_f16x8(q.s3, d)); \
        if (e > 128) { \
            const half d2 = (half)as_float((e - 1) << 23); \
            h0 *= d2; \
            h1 *= d2; \
        } \
        MMA32(h0, h1, (k0)) }

#elif defined(T_Q4_K) || defined(T_Q5_K)
#if defined(T_Q4_K)
#define KNAME kernel_gemm_moe_q4_k_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_q, __global const half * src0_d, __global const half * src0_dm, \
               __global const uchar * src0_s,
#define HB(j) H0
#else
#define KNAME kernel_gemm_moe_q5_k_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_q, __global const uint * src0_qh, __global const uchar * src0_s, \
               __global const half * src0_d, __global const half * src0_dm,
#define HB(j) q5_hbits(hq >> (8 * (j)))
#endif
#define BLK 256
#define SETUP \
    const uint nsb   = ne00 / 256; \
    const uint qbase = expert * (ne00 / 8) * ne01 + rl; \
    const uint dbase = expert * nsb * ne01 + rl; \
    const uint hbase = expert * nsb * 8 * ne01 + rl; \
    global const uint * sp = (global const uint *)(src0_s + (expert * ne01 + rl) * (nsb * 12));
#if defined(T_Q5_K)
#define LOAD_HQ(sub) const uint hq = src0_qh[hbase + (sub) * ne01];
#else
#define LOAD_HQ(sub)
#endif
// one K step of 32, sub-block j of the super-block at k0
#define STEP(k0, j, sc, bi) { \
        uint4 q; LOAD_Q4(src0_q, qbase + ((k0) / 8 + (j) * 4) * ne01, q) \
        LOAD_HQ((k0) / 32 + (j)) \
        MMA32((half16)((nib_to_f16x8(q.s0, HB(0)) - (half8)(1024.0h)) * (sc) + (bi), \
                       (nib_to_f16x8(q.s1, HB(1)) - (half8)(1024.0h)) * (sc) + (bi)), \
              (half16)((nib_to_f16x8(q.s2, HB(2)) - (half8)(1024.0h)) * (sc) + (bi), \
                       (nib_to_f16x8(q.s3, HB(3)) - (half8)(1024.0h)) * (sc) + (bi)), (k0) + (j) * 32) }
#define BLOCK(k0) { \
        const uint sb = (k0) / 256; \
        const float d  = (float)src0_d [dbase + sb * ne01]; \
        const float dm = (float)src0_dm[dbase + sb * ne01]; \
        const uchar4 c0 = as_uchar4(sp[sb * 3 + 0]); \
        const uchar4 c1 = as_uchar4(sp[sb * 3 + 1]); \
        const uchar4 c2 = as_uchar4(sp[sb * 3 + 2]); \
        const uchar4 sl = c0 & (uchar)0x3F; \
        const uchar4 ml = c1 & (uchar)0x3F; \
        const uchar4 sh = (c2 & (uchar)0x0F) | ((c0 >> (uchar)2) & (uchar)0x30); \
        const uchar4 mh = (c2 >> (uchar)4)   | ((c1 >> (uchar)2) & (uchar)0x30); \
        const half8 S = convert_half8(d  * convert_float8((uchar8)(sl, sh))); \
        const half8 B = convert_half8(-dm * convert_float8((uchar8)(ml, mh))); \
        STEP(k0, 0, S.s0, B.s0) STEP(k0, 1, S.s1, B.s1) STEP(k0, 2, S.s2, B.s2) STEP(k0, 3, S.s3, B.s3) \
        STEP(k0, 4, S.s4, B.s4) STEP(k0, 5, S.s5, B.s5) STEP(k0, 6, S.s6, B.s6) STEP(k0, 7, S.s7, B.s7) }

#elif defined(T_Q6_K)
#define KNAME kernel_gemm_moe_q6_k_f32_ns_coopmat2
#define A_ARGS __read_only image1d_buffer_t src0_ql, __global const uint * src0_qh, __global const char * src0_s, \
               __global const half * src0_d,
#define BLK 256
#define SETUP \
    const uint nsb   = ne00 / 256; \
    const uint qbase = expert * (ne00 / 8) * ne01 + rl; \
    const uint dbase = expert * nsb * ne01 + rl; \
    const uint hbase = expert * (nsb * 16) * ne01 + rl; \
    global const char * sp = src0_s + (expert * ne01 + rl) * (nsb * 16);
#define STEP(k0, j, sl, sh) { \
        uint4 q; LOAD_Q4(src0_ql, qbase + ((k0) / 8 + (j) * 4) * ne01, q) \
        const uint qhb = hbase + (((k0) / 32 + (j)) * 2) * ne01; \
        const uint h0 = src0_qh[qhb]; \
        const uint h1 = src0_qh[qhb + ne01]; \
        MMA32((half16)((nib_to_f16x8(q.s0, q6_hbits(h0      )) - (half8)(1056.0h)) * (sl), \
                       (nib_to_f16x8(q.s1, q6_hbits(h0 >> 16)) - (half8)(1056.0h)) * (sl)), \
              (half16)((nib_to_f16x8(q.s2, q6_hbits(h1      )) - (half8)(1056.0h)) * (sh), \
                       (nib_to_f16x8(q.s3, q6_hbits(h1 >> 16)) - (half8)(1056.0h)) * (sh)), (k0) + (j) * 32) }
#define BLOCK(k0) { \
        const uint sb = (k0) / 256; \
        const float d = (float)src0_d[dbase + sb * ne01]; \
        const half16 S = convert_half16(d * convert_float16(vload16(sb, sp))); \
        STEP(k0, 0, S.s0, S.s1) STEP(k0, 1, S.s2, S.s3) STEP(k0, 2, S.s4, S.s5) STEP(k0, 3, S.s6, S.s7) \
        STEP(k0, 4, S.s8, S.s9) STEP(k0, 5, S.sa, S.sb) STEP(k0, 6, S.sc, S.sd) STEP(k0, 7, S.se, S.sf) }

#elif defined(T_Q8_0)
#define KNAME kernel_gemm_moe_q8_0_f32_ns_coopmat2
// row-major codes [E][M][K] and one scale per 32 K, as read by kernel_gemm_moe_q8_0_f32_ns
#define A_ARGS __global const char * src0_q, __global const half * src0_d,
#define BLK 32
#define SETUP \
    global const uint * wq = (global const uint *)(src0_q + (ulong)(expert * ne01 + rl) * ne00); \
    global const half * wd = src0_d + (ulong)(expert * ne01 + rl) * (ne00 / 32);
#define BLOCK(k0) { \
        const uint8 q = vload8(0, wq + (k0) / 4); \
        const half  d = wd[(k0) / 32]; \
        MMA32((half16)((q8_to_f16x8(q.s0, q.s1) - (half8)(1152.0h)) * d, (q8_to_f16x8(q.s2, q.s3) - (half8)(1152.0h)) * d), \
              (half16)((q8_to_f16x8(q.s4, q.s5) - (half8)(1152.0h)) * d, (q8_to_f16x8(q.s6, q.s7) - (half8)(1152.0h)) * d), (k0)) }

#else
#error "one of T_Q4_0 T_Q5_0 T_Q4_K T_Q5_K T_Q6_K T_MXFP4 T_Q8_0"
#endif

#define STORE_C(v, idx) { \
        if ((idx) != 0xFFFFFFFFu && wr) { \
            write_imagef(dst, (int)((idx) * ne01 + row + lane), (float)(v)); \
        } }

#define STORE_C16(u, ix) \
    STORE_C(u.s0, ix.s0) STORE_C(u.s1, ix.s1) STORE_C(u.s2, ix.s2) STORE_C(u.s3, ix.s3) \
    STORE_C(u.s4, ix.s4) STORE_C(u.s5, ix.s5) STORE_C(u.s6, ix.s6) STORE_C(u.s7, ix.s7) \
    STORE_C(u.s8, ix.s8) STORE_C(u.s9, ix.s9) STORE_C(u.sa, ix.sa) STORE_C(u.sb, ix.sb) \
    STORE_C(u.sc, ix.sc) STORE_C(u.sd, ix.sd) STORE_C(u.se, ix.se) STORE_C(u.sf, ix.sf)

// global size (64, ne01/64 rounded up, max tiles), local size (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void KNAME(
        A_ARGS
        __global     const half *     src1,      // B: [slot][K] f16
        __global     uint *           src2,      // token slot -> dst row, 0xFFFFFFFF for padding
        __global     ushort *         src2_emap, // tile -> expert
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
        uint is_ragged,
        uint skip_gran
) {
    const uint lane = get_local_id(0);
    const uint row  = get_global_id(1) * 64;
    const uint tile = get_global_id(2);

    if (tile >= (uint)total_tiles[0]) {
        return;
    }

    const uint expert = src2_emap[tile];
    const uint col    = tile * 32;
    // rows past ne01 (ne01 % 64 == 32) load the last row and are not stored
    const uint rl     = min(row + lane, ne01 - 1);

    local uint out_idx[NCOL];
    if (lane < NCOL) {
        out_idx[lane] = src2[col + lane];
    }

    global const half * bp = src1 + (ulong)col * ne00;
    SETUP

    mat_c_t acc = qcom_coop_mat_init(ACC_ZERO);

#pragma unroll 1
    for (uint k0 = 0; k0 < ne00; k0 += BLK) {
        BLOCK(k0)
    }

    const bool wr = row + lane < ne01;
#ifdef ACC_F32
    local float lc[64 * NCOL];
    qcom_coop_mat_store(lc, acc, CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, NCOL);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint c = 0; c < NCOL / 16; c++) {
        const uint16  ix = vload16(c, out_idx);
        const float16 u  = vload16(c, lc + lane * NCOL);
        STORE_C16(u, ix)
    }
#else
    c_row_t uc;
    uc.v = __builtin_astype(acc, halfC);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint c = 0; c < NCOL / 16; c++) {
        const uint16 ix = vload16(c, out_idx);
        STORE_C16(uc.h[c], ix)
    }
#endif
}

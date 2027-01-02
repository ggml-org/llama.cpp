#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable

// MoE prefill GEMM over AoS IQ experts with cl_qcom_kernel_cooperative_matrix (Adreno 850):
// m64n32k16, f16 in, f32 accumulate. Same tiling and arguments as kernel_gemm_moe_q4_0_f32_ns_coopmat
// (one wave = 64 weight rows x one tile of 32 token slots), except that A is read straight from the
// GGUF block layout: each lane dequantizes 32 values of its own row per K step and stages them through
// local memory. B is the f16 copy of kernel_moe_reorder_b_f16, whose k order in each group of 8 is
// 0 4 1 5 2 6 3 7, so the dequant emits the same order.
// Built once per type with -DIQ_TYPE=1 (iq2_xxs), 2 (iq2_xs), 3 (iq2_s), 4 (iq1_m); one kernel per program.

typedef half  mat_a_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 16, CLK_COOPERATIVE_MATRIX_A_QCOM)));
typedef half  mat_b_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 16, 32, CLK_COOPERATIVE_MATRIX_B_QCOM)));
typedef float mat_c_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 32, CLK_COOPERATIVE_MATRIX_ACCUMULATOR_QCOM)));

#define QK_K 256

#if IQ_TYPE == 1
#define BLK_BYTES 66
#elif IQ_TYPE == 2
#define BLK_BYTES 74
#elif IQ_TYPE == 3
#define BLK_BYTES 82
#elif IQ_TYPE == 4
#define BLK_BYTES 56
#define IQ1M_DELTA 0.125f
#else
#error "IQ_TYPE"
#endif

// ksigns_iq2xs[v] == v | (parity(v) << 7)
inline uint iq_signs7(uint code7) {
    return code7 | ((uint)(popcount(code7) & 1u) << 7);
}

// the sign bit of each of the 8 values, in the 0 4 1 5 2 6 3 7 order, as half sign bits
inline ushort8 iq_sign_mask(uint sg) {
    return (ushort8)((ushort)((sg << 15) & 0x8000u), (ushort)((sg << 11) & 0x8000u),
                     (ushort)((sg << 14) & 0x8000u), (ushort)((sg << 10) & 0x8000u),
                     (ushort)((sg << 13) & 0x8000u), (ushort)((sg <<  9) & 0x8000u),
                     (ushort)((sg << 12) & 0x8000u), (ushort)((sg <<  8) & 0x8000u));
}

// 8 grid bytes (lo word = values 0..3, hi word = 4..7) in the 0 4 1 5 2 6 3 7 order
inline half8 iq_grid8(uint lo, uint hi) {
    const uchar4 l = as_uchar4(lo);
    const uchar4 h = as_uchar4(hi);
    return convert_half8((uchar8)(l.x, h.x, l.y, h.y, l.z, h.z, l.w, h.w));
}

inline half8 iq_group(__read_only image1d_buffer_t grid, uint gi, uint sg, float dl) {
    const uint lo = read_imageui(grid, (int)(2*gi + 0)).x;
    const uint hi = read_imageui(grid, (int)(2*gi + 1)).x;
    const half8 g = as_half8(as_ushort8(iq_grid8(lo, hi)) ^ iq_sign_mask(sg));
    return g * (half)dl;
}

// 32 values of sub block it of the super block at b: k 0..15 to *a0, 16..31 to *a1
inline void iq_dequant32(global const uchar * b, uint it, __read_only image1d_buffer_t grid, half16 * a0, half16 * a1) {
    half8 g[4];
#if IQ_TYPE == 1
    const float  d  = (float)(*(global const half *)b);
    const ushort4 q = vload4(0, (global const ushort *)(b + 2) + 4*it);
    const uint a0w  = (uint)q.s0 | ((uint)q.s1 << 16);
    const uint a1w  = (uint)q.s2 | ((uint)q.s3 << 16);
    const float db  = d * (0.5f + (float)(a1w >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        g[l] = iq_group(grid, (a0w >> (8*l)) & 0xFFu, iq_signs7((a1w >> (7*l)) & 127u), db);
    }
#elif IQ_TYPE == 2
    const float  d  = (float)(*(global const half *)b);
    const ushort4 q = vload4(0, (global const ushort *)(b + 2) + 4*it);
    const uint   sc = b[66 + it];
    const float dlo = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    const float dhi = d * (0.5f + (float)(sc >>  4)) * 0.25f;
    const uint qq[4] = { q.s0, q.s1, q.s2, q.s3 };
    for (int l = 0; l < 4; ++l) {
        g[l] = iq_group(grid, qq[l] & 511u, iq_signs7(qq[l] >> 9), l < 2 ? dlo : dhi);
    }
#elif IQ_TYPE == 3
    const float   d  = (float)(*(global const half *)b);
    const ushort2 qv = vload2(0, (global const ushort *)(b + 2 + 4*it));
    const ushort2 sv = vload2(0, (global const ushort *)(b + 2 + 32 + 4*it));
    const uint    qh = b[66 + it];
    const uint    sc = b[74 + it];
    const float dlo = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    const float dhi = d * (0.5f + (float)(sc >>  4)) * 0.25f;
    const uint qw = (uint)qv.s0 | ((uint)qv.s1 << 16);
    const uint sw = (uint)sv.s0 | ((uint)sv.s1 << 16);
    for (int l = 0; l < 4; ++l) {
        const uint gi = ((qw >> (8*l)) & 0xFFu) | ((qh << (8 - 2*l)) & 0x300u);
        g[l] = iq_group(grid, gi, (sw >> (8*l)) & 0xFFu, l < 2 ? dlo : dhi);
    }
#elif IQ_TYPE == 4
    const uint  qw  = *(global const uint *)(b + 4*it);
    const uint  hw  = *(global const ushort *)(b + 32 + 2*it);
    const uint2 sw  = vload2(0, (global const uint *)(b + 48));
    const uint s01 = sw.x, s23 = sw.y;
    const ushort u16 = (ushort)((s01 >> 12) & 0x000f) | (ushort)((s01 >> 24) & 0x00f0)
                     | (ushort)((s23 >>  4) & 0x0f00) | (ushort)((s23 >> 16) & 0xf000);
    const float dsuper = (float)as_half(u16);
    const uint  scw = ((it >> 1) == 0 ? s01 : (it >> 1) == 1 ? (s01 >> 16) : (it >> 1) == 2 ? s23 : (s23 >> 16)) & 0xffffu;
    const uint  sh  = 6u * (it & 1u);
    const float dl0 = dsuper * (float)(2*((scw >> sh) & 7) + 1);
    const float dl1 = dsuper * (float)(2*((scw >> (sh + 3)) & 7) + 1);
    for (int l = 0; l < 4; ++l) {
        const uint  qhb = (hw >> (8*(l >> 1))) & 0xffu;
        const uint  hs  = 4u * (uint)(l & 1);
        const float dlt = ((qhb >> hs) & 0x08u) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
        const uint  gi  = ((qw >> (8*l)) & 0xffu) | (((qhb >> hs) & 7u) << 8);
        const uint  gw  = read_imageui(grid, (int)gi).x;
        const uchar4 by = as_uchar4(gw);
        // low nibble of byte j = value j, high nibble = value j+4: the 0 4 1 5 ... order is byte by byte
        const half8 u = convert_half8((uchar8)(by.x & 15, by.x >> 4, by.y & 15, by.y >> 4,
                                               by.z & 15, by.z >> 4, by.w & 15, by.w >> 4));
        g[l] = (u + (half)dlt) * (half)(l < 2 ? dl0 : dl1);
    }
#endif
    *a0 = (half16)(g[0], g[1]);
    *a1 = (half16)(g[2], g[3]);
}

#define STORE_C(v, idx) { \
        if ((idx) != 0xFFFFFFFFu && wr) { \
            write_imagef(dst, (int)((idx) * ne01 + row + lane), (v)); \
        } }

#define STORE_C16(u, ix) \
    STORE_C(u.s0, ix.s0) STORE_C(u.s1, ix.s1) STORE_C(u.s2, ix.s2) STORE_C(u.s3, ix.s3) \
    STORE_C(u.s4, ix.s4) STORE_C(u.s5, ix.s5) STORE_C(u.s6, ix.s6) STORE_C(u.s7, ix.s7) \
    STORE_C(u.s8, ix.s8) STORE_C(u.s9, ix.s9) STORE_C(u.sa, ix.sa) STORE_C(u.sb, ix.sb) \
    STORE_C(u.sc, ix.sc) STORE_C(u.sd, ix.sd) STORE_C(u.se, ix.se) STORE_C(u.sf, ix.sf)

// global size (64, ne01/64 rounded up, max tiles), local size (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void kernel_gemm_moe_iq_f32_coopmat(
        __global     const uchar *    src0,      // A: GGUF AoS expert blocks
        __read_only  image1d_buffer_t grid,      // the type's grid table (uint words)
        __global     const half *     src1,      // B: [slot][K] f16 from kernel_moe_reorder_b_f16
        __global     uint *           src2,      // token slot -> dst row, 0xFFFFFFFF for padding
        __global     ushort *         src2_emap, // tile -> expert
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
        uint is_ragged,
        uint skip_gran,
        ulong offset0,
        ulong nb01,
        ulong nb02
) {
    const uint lane = get_local_id(0);
    const uint row  = get_global_id(1) * 64;
    const uint tile = get_global_id(2);

    if (tile >= (uint)total_tiles[0]) {
        return;
    }

    const uint expert = src2_emap[tile];
    const uint col    = tile * 32;
    // rows past ne01 load the last row and are not stored
    const uint rl     = min(row + lane, ne01 - 1);

    local uint out_idx[32];
    if (lane < 32) {
        out_idx[lane] = src2[col + lane];
    }

    global const uchar * wrow = src0 + offset0 + (ulong)expert * nb02 + (ulong)rl * nb01;
    global const half  * bp   = src1 + (ulong)col * ne00;

    local half  la[2][64 * 16];  // A tiles, row-major, ld 16
    local float lc[64 * 32];     // C tile, row-major, ld 32

    mat_c_t acc = qcom_coop_mat_init(0.0f);

#pragma unroll 1
    for (uint k0 = 0; k0 < ne00; k0 += 32) {
        half16 a0v, a1v;
        iq_dequant32(wrow + (k0 / QK_K) * BLK_BYTES, (k0 / 32) & 7u, grid, &a0v, &a1v);

        vstore16(a0v, 0, la[0] + lane * 16);
        vstore16(a1v, 0, la[1] + lane * 16);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        mat_a_t a0 = qcom_coop_mat_load(la[0], CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, 16);
        mat_a_t a1 = qcom_coop_mat_load(la[1], CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, 16);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        mat_b_t b0 = qcom_coop_mat_load(bp + k0,      CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00);
        mat_b_t b1 = qcom_coop_mat_load(bp + k0 + 16, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ne00);
        acc = qcom_coop_mat_mulAdd(a0, b0, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
        acc = qcom_coop_mat_mulAdd(a1, b1, acc, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
    }

    qcom_coop_mat_store(lc, acc, CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, 32);

    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const uint16 ix0 = vload16(0, out_idx);
    const uint16 ix1 = vload16(1, out_idx);

    const bool wr = row + lane < ne01;
    const float16 c0 = vload16(0, lc + lane * 32);
    const float16 c1 = vload16(1, lc + lane * 32);
    STORE_C16(c0, ix0)
    STORE_C16(c1, ix1)
}

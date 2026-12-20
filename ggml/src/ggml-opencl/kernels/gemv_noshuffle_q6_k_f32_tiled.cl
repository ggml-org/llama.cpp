// Tiled-wide q6_K GEMV for the long-vocab lm_head/embed (decode path).
//
// Pairs with kernel_convert_block_q6_k_tiled_ns (cvt.cl): the weights are laid
// out CANONICALLY (6-bit code in element order e in [0,256)) and TILED by 64
// output rows so the 64-thread lane group coalesces every weight load. Both the
// pack (convert) and the unpack (here) are owned by us — correct by construction
// against the reference ggml q6_K dequant, no bit-interleave reverse-engineering.
//
// One work-item produces one output row. A work-group is {64 lanes, 4 subgroups}:
// the 64 lanes cover the 64 rows of one tile (coalesced reads), the 4 subgroups
// split the K-blocks and reduce through __local at the end.
//
// Weights are read from __global (coalesced) rather than image1d_buffer: the
// lm_head is read once per token with no reuse, and the Adreno texture cache
// caps such a streaming read well below the coalesced-global rate
// (see opencl_q6k_gemv_o4_shipped / x2-90 roofline notes).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_qcom_reqd_sub_group_size
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#endif

#define NSUBGROUPS 4
#define TILE_ROWS  64

#if defined(ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_gemv_noshuffle_q6_K_f32_tiled(
    __global uint4 * src0_ql,   // tiled: 8 uint4 granules / superblock
    __global uint4 * src0_qh,   // tiled: 4 uint4 granules / superblock
    __global char  * src0_s,    // tiled: 16 chars / superblock
    __global half  * src0_d,    // tiled: 1 half  / superblock
    read_only image1d_buffer_t src1,   // activation (RGBA f32)
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01
) {
    int grp = get_local_id(1);          // subgroup index 0..3 (splits K)
    int row = get_global_id(0);         // output row along ne01
    int rt  = row / TILE_ROWS;
    int rit = row % TILE_ROWS;

    int nb = ne00 / 256;                // superblocks per row

    float acc = 0.0f;

    for (int sb = grp; sb < nb; sb += NSUBGROUPS) {
        int tile_blk = rt * nb + sb;    // ne02 == 1 for lm_head/embed

        // d + 16 scales for this (row, superblock)
        float dval = (float)src0_d[tile_blk * TILE_ROWS + rit];
        __global char * sc = src0_s + (tile_blk * TILE_ROWS + rit) * 16;

        // 32 ql-uints (8 codes/uint) + 16 qh-uints (16 codes/uint)
        uint ql[32];
        uint qh[16];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint4 v = src0_ql[(tile_blk * 8 + g) * TILE_ROWS + rit];
            ql[g*4+0] = v.x; ql[g*4+1] = v.y; ql[g*4+2] = v.z; ql[g*4+3] = v.w;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 v = src0_qh[(tile_blk * 4 + g) * TILE_ROWS + rit];
            qh[g*4+0] = v.x; qh[g*4+1] = v.y; qh[g*4+2] = v.z; qh[g*4+3] = v.w;
        }

        // dequant 256 codes in canonical e-order, MAC with activation.
        int act_base = sb * 64;         // activation float4 pixel base (256/4)
        #pragma unroll
        for (int e4 = 0; e4 < 64; ++e4) {
            float4 a = read_imagef(src1, act_base + e4);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int  e    = e4 * 4 + t;
                uint low4 = (ql[e >> 3] >> ((e & 7) * 4)) & 0xF;
                uint hi2  = (qh[e >> 4] >> ((e & 15) * 2)) & 0x3;
                int  code = (int)(low4 | (hi2 << 4)) - 32;
                int  sidx = ((e >> 7) << 3) + (((e >> 5) & 3) << 1) + ((e >> 4) & 1);
                float scale = (float)sc[sidx] * dval;
                float av = (t == 0) ? a.x : (t == 1) ? a.y : (t == 2) ? a.z : a.w;
                acc += (float)code * scale * av;
            }
        }
    }

    // reduce across the NSUBGROUPS subgroups (same rit, different K-subset)
    local float reduce_lm[NSUBGROUPS * TILE_ROWS];
    reduce_lm[grp * TILE_ROWS + rit] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        float total = reduce_lm[0 * TILE_ROWS + rit]
                    + reduce_lm[1 * TILE_ROWS + rit]
                    + reduce_lm[2 * TILE_ROWS + rit]
                    + reduce_lm[3 * TILE_ROWS + rit];
        dst = (global float*)((global char*)dst + offsetd);
        dst[row] = total;
    }
}

// Same layout, K split over half superblocks (128 codes) so the 4 subgroups stay
// balanced when the superblock count is not a multiple of 4 (K = 2560 is 10), and
// each scale applied once per 16 codes.
#if defined(ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_gemv_noshuffle_q6_K_f32_tiled_h(
    __global uint4 * src0_ql,
    __global uint4 * src0_qh,
    __global char  * src0_s,
    __global half  * src0_d,
    read_only image1d_buffer_t src1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01
) {
    int grp = get_local_id(1);
    int row = get_global_id(0);
    int rt  = row / TILE_ROWS;
    int rit = row % TILE_ROWS;

    int nb = ne00 / 256;

    float acc = 0.0f;

    for (int hb = grp; hb < 2 * nb; hb += NSUBGROUPS) {
        int sb = hb >> 1;
        int h  = hb & 1;
        int tile_blk = rt * nb + sb;

        float dval = (float)src0_d[tile_blk * TILE_ROWS + rit];
        __global char * sc = src0_s + (tile_blk * TILE_ROWS + rit) * 16 + h * 8;

        // this half: ql granules 4h..4h+3, qh granules 2h..2h+1
        uint ql[16];
        uint qh[8];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 v = src0_ql[(tile_blk * 8 + h * 4 + g) * TILE_ROWS + rit];
            ql[g*4+0] = v.x; ql[g*4+1] = v.y; ql[g*4+2] = v.z; ql[g*4+3] = v.w;
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint4 v = src0_qh[(tile_blk * 4 + h * 2 + g) * TILE_ROWS + rit];
            qh[g*4+0] = v.x; qh[g*4+1] = v.y; qh[g*4+2] = v.z; qh[g*4+3] = v.w;
        }

        int act_base = sb * 64 + h * 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = 0.0f;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                float4 a = read_imagef(src1, act_base + j * 4 + t4);
                uint l = ql[j * 2 + (t4 >> 1)] >> ((t4 & 1) * 16);
                uint q = qh[j] >> (t4 * 8);
                p += (float)((int)(((l      ) & 0xF) | (((q     ) & 3) << 4)) - 32) * a.x;
                p += (float)((int)(((l >>  4) & 0xF) | (((q >> 2) & 3) << 4)) - 32) * a.y;
                p += (float)((int)(((l >>  8) & 0xF) | (((q >> 4) & 3) << 4)) - 32) * a.z;
                p += (float)((int)(((l >> 12) & 0xF) | (((q >> 6) & 3) << 4)) - 32) * a.w;
            }
            acc += (float)sc[j] * dval * p;
        }
    }

    local float reduce_lm[NSUBGROUPS * TILE_ROWS];
    reduce_lm[grp * TILE_ROWS + rit] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        float total = reduce_lm[0 * TILE_ROWS + rit]
                    + reduce_lm[1 * TILE_ROWS + rit]
                    + reduce_lm[2 * TILE_ROWS + rit]
                    + reduce_lm[3 * TILE_ROWS + rit];
        dst = (global float*)((global char*)dst + offsetd);
        dst[row] = total;
    }
}

// Multi-column (ne1 in [2..4]) variant of the tiled q6_K decode GEMV, for the
// speculative/MTP VERIFY lm_head/embed (drafts + 1 bonus). Identical tiled weight
// layout + unpack as the ne1=1 kernel above; each WI computes up to 4 output columns,
// streaming the (large) lm_head weight ONCE per superblock and reusing it across
// the verify activation columns (dequant once per code, MAC into 4 accs). This
// is the lm_head analogue of the per-layer mc3 GEMV; the multiply order matches
// the ne1=1 kernel, so each column is byte-identical to a standalone tiled GEMV.
#if defined(ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_gemv_noshuffle_q6_K_f32_tiled_mc3(
    __global uint4 * src0_ql,
    __global uint4 * src0_qh,
    __global char  * src0_s,
    __global half  * src0_d,
    read_only image1d_buffer_t src1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01,
    int ne1
) {
    int grp = get_local_id(1);
    int row = get_global_id(0);
    int rt  = row / TILE_ROWS;
    int rit = row % TILE_ROWS;

    int nb = ne00 / 256;
    int col_stride = ne00 / 4;          // activation float4 pixels per column

    // columns past ne1 re-read the last column and are not stored
    int col1 = min(1, ne1 - 1) * col_stride;
    int col2 = min(2, ne1 - 1) * col_stride;
    int col3 = min(3, ne1 - 1) * col_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int sb = grp; sb < nb; sb += NSUBGROUPS) {
        int tile_blk = rt * nb + sb;

        float dval = (float)src0_d[tile_blk * TILE_ROWS + rit];
        __global char * sc = src0_s + (tile_blk * TILE_ROWS + rit) * 16;

        uint ql[32];
        uint qh[16];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint4 v = src0_ql[(tile_blk * 8 + g) * TILE_ROWS + rit];
            ql[g*4+0] = v.x; ql[g*4+1] = v.y; ql[g*4+2] = v.z; ql[g*4+3] = v.w;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 v = src0_qh[(tile_blk * 4 + g) * TILE_ROWS + rit];
            qh[g*4+0] = v.x; qh[g*4+1] = v.y; qh[g*4+2] = v.z; qh[g*4+3] = v.w;
        }

        int act_base = sb * 64;
        #pragma unroll
        for (int e4 = 0; e4 < 64; ++e4) {
            float4 a0 = read_imagef(src1, act_base + e4);
            float4 a1 = read_imagef(src1, col1 + act_base + e4);
            float4 a2 = read_imagef(src1, col2 + act_base + e4);
            float4 a3 = read_imagef(src1, col3 + act_base + e4);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int  e    = e4 * 4 + t;
                uint low4 = (ql[e >> 3] >> ((e & 7) * 4)) & 0xF;
                uint hi2  = (qh[e >> 4] >> ((e & 15) * 2)) & 0x3;
                int  code = (int)(low4 | (hi2 << 4)) - 32;
                int  sidx = ((e >> 7) << 3) + (((e >> 5) & 3) << 1) + ((e >> 4) & 1);
                float w   = (float)code * ((float)sc[sidx] * dval);  // dequant+scale once
                float av0 = (t == 0) ? a0.x : (t == 1) ? a0.y : (t == 2) ? a0.z : a0.w;
                float av1 = (t == 0) ? a1.x : (t == 1) ? a1.y : (t == 2) ? a1.z : a1.w;
                float av2 = (t == 0) ? a2.x : (t == 1) ? a2.y : (t == 2) ? a2.z : a2.w;
                float av3 = (t == 0) ? a3.x : (t == 1) ? a3.y : (t == 2) ? a3.z : a3.w;
                acc0 += w * av0;
                acc1 += w * av1;
                acc2 += w * av2;
                acc3 += w * av3;
            }
        }
    }

    local float4 reduce_lm[NSUBGROUPS * TILE_ROWS];
    reduce_lm[grp * TILE_ROWS + rit] = (float4)(acc0, acc1, acc2, acc3);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        float4 total = reduce_lm[0 * TILE_ROWS + rit]
                     + reduce_lm[1 * TILE_ROWS + rit]
                     + reduce_lm[2 * TILE_ROWS + rit]
                     + reduce_lm[3 * TILE_ROWS + rit];
        dst = (global float*)((global char*)dst + offsetd);
        // dst column-major [ne01 rows x ne1 cols]: (row, col) at col*ne01 + row
        dst[0*ne01 + row] = total.x;
        dst[1*ne01 + row] = total.y;
        if (ne1 > 2) dst[2*ne01 + row] = total.z;
        if (ne1 > 3) dst[3*ne01 + row] = total.w;
    }
}

// Eight-column variant of tiled_mc3 for verify widths 5..8 (MTP n_max 7 sends
// up to 8 columns). The same superblock is dequantized once and MAC'd into 8
// accumulators, so the 262144-row lm_head streams once per verify step instead
// of falling through to the BN=16 tiled GEMM. Multiply order per column is the
// same as the ne1=1 kernel.
#if defined(ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_gemv_noshuffle_q6_K_f32_tiled_mc8(
    __global uint4 * src0_ql,
    __global uint4 * src0_qh,
    __global char  * src0_s,
    __global half  * src0_d,
    read_only image1d_buffer_t src1,
    global float * dst,
    ulong offsetd,
    int ne00,
    int ne01,
    int ne1
) {
    int grp = get_local_id(1);
    int row = get_global_id(0);
    int rt  = row / TILE_ROWS;
    int rit = row % TILE_ROWS;

    int nb = ne00 / 256;
    int col_stride = ne00 / 4;

    // columns past ne1 re-read the last column and are not stored
    int col1 = min(1, ne1 - 1) * col_stride;
    int col2 = min(2, ne1 - 1) * col_stride;
    int col3 = min(3, ne1 - 1) * col_stride;
    int col4 = min(4, ne1 - 1) * col_stride;
    int col5 = min(5, ne1 - 1) * col_stride;
    int col6 = min(6, ne1 - 1) * col_stride;
    int col7 = min(7, ne1 - 1) * col_stride;

    float4 accA = (float4)(0.0f);   // columns 0..3
    float4 accB = (float4)(0.0f);   // columns 4..7

    for (int sb = grp; sb < nb; sb += NSUBGROUPS) {
        int tile_blk = rt * nb + sb;

        float dval = (float)src0_d[tile_blk * TILE_ROWS + rit];
        __global char * sc = src0_s + (tile_blk * TILE_ROWS + rit) * 16;

        uint ql[32];
        uint qh[16];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint4 v = src0_ql[(tile_blk * 8 + g) * TILE_ROWS + rit];
            ql[g*4+0] = v.x; ql[g*4+1] = v.y; ql[g*4+2] = v.z; ql[g*4+3] = v.w;
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 v = src0_qh[(tile_blk * 4 + g) * TILE_ROWS + rit];
            qh[g*4+0] = v.x; qh[g*4+1] = v.y; qh[g*4+2] = v.z; qh[g*4+3] = v.w;
        }

        int act_base = sb * 64;
        #pragma unroll 4
        for (int e4 = 0; e4 < 64; ++e4) {
            int p = act_base + e4;
            float4 a0 = read_imagef(src1, p);
            float4 a1 = read_imagef(src1, col1 + p);
            float4 a2 = read_imagef(src1, col2 + p);
            float4 a3 = read_imagef(src1, col3 + p);
            float4 a4 = read_imagef(src1, col4 + p);
            float4 a5 = read_imagef(src1, col5 + p);
            float4 a6 = read_imagef(src1, col6 + p);
            float4 a7 = read_imagef(src1, col7 + p);
            float4 w4;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int  e    = e4 * 4 + t;
                uint low4 = (ql[e >> 3] >> ((e & 7) * 4)) & 0xF;
                uint hi2  = (qh[e >> 4] >> ((e & 15) * 2)) & 0x3;
                int  code = (int)(low4 | (hi2 << 4)) - 32;
                int  sidx = ((e >> 7) << 3) + (((e >> 5) & 3) << 1) + ((e >> 4) & 1);
                float w   = (float)code * ((float)sc[sidx] * dval);
                if (t == 0) w4.x = w; else if (t == 1) w4.y = w; else if (t == 2) w4.z = w; else w4.w = w;
            }
            // same per-column accumulation order as the scalar kernels: x, y, z, w
            accA.s0 += w4.x * a0.x; accA.s0 += w4.y * a0.y; accA.s0 += w4.z * a0.z; accA.s0 += w4.w * a0.w;
            accA.s1 += w4.x * a1.x; accA.s1 += w4.y * a1.y; accA.s1 += w4.z * a1.z; accA.s1 += w4.w * a1.w;
            accA.s2 += w4.x * a2.x; accA.s2 += w4.y * a2.y; accA.s2 += w4.z * a2.z; accA.s2 += w4.w * a2.w;
            accA.s3 += w4.x * a3.x; accA.s3 += w4.y * a3.y; accA.s3 += w4.z * a3.z; accA.s3 += w4.w * a3.w;
            accB.s0 += w4.x * a4.x; accB.s0 += w4.y * a4.y; accB.s0 += w4.z * a4.z; accB.s0 += w4.w * a4.w;
            accB.s1 += w4.x * a5.x; accB.s1 += w4.y * a5.y; accB.s1 += w4.z * a5.z; accB.s1 += w4.w * a5.w;
            accB.s2 += w4.x * a6.x; accB.s2 += w4.y * a6.y; accB.s2 += w4.z * a6.z; accB.s2 += w4.w * a6.w;
            accB.s3 += w4.x * a7.x; accB.s3 += w4.y * a7.y; accB.s3 += w4.z * a7.z; accB.s3 += w4.w * a7.w;
        }
    }

    local float4 reduce_a[NSUBGROUPS * TILE_ROWS];
    local float4 reduce_b[NSUBGROUPS * TILE_ROWS];
    reduce_a[grp * TILE_ROWS + rit] = accA;
    reduce_b[grp * TILE_ROWS + rit] = accB;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (grp == 0) {
        float4 ta = reduce_a[0 * TILE_ROWS + rit] + reduce_a[1 * TILE_ROWS + rit]
                  + reduce_a[2 * TILE_ROWS + rit] + reduce_a[3 * TILE_ROWS + rit];
        float4 tb = reduce_b[0 * TILE_ROWS + rit] + reduce_b[1 * TILE_ROWS + rit]
                  + reduce_b[2 * TILE_ROWS + rit] + reduce_b[3 * TILE_ROWS + rit];
        dst = (global float*)((global char*)dst + offsetd);
        dst[0*ne01 + row] = ta.x;
        dst[1*ne01 + row] = ta.y;
        dst[2*ne01 + row] = ta.z;
        dst[3*ne01 + row] = ta.w;
        dst[4*ne01 + row] = tb.x;
        if (ne1 > 5) dst[5*ne01 + row] = tb.y;
        if (ne1 > 6) dst[6*ne01 + row] = tb.z;
        if (ne1 > 7) dst[7*ne01 + row] = tb.w;
    }
}

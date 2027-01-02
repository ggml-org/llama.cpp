#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#define QK_K 256
#define IQ1_M_DELTA 0.125f

// no d field: the super block scale is 4 nibbles spread over scales[]
typedef struct {
    uchar qs[QK_K/8];
    uchar qh[QK_K/16];
    uchar scales[QK_K/32];
} block_iq1_m;

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 64
#endif

#undef  BLOCK_STRIDE
// 8 threads cover one super block, one 32 element sub block each
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 1
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_iq1_m_f32(
        global char * src0,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne12,
        ulong nb11,
        ulong nb12,
        ulong nb13,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;  // super block index
    int it = get_sub_group_local_id()%8;  // sub block inside the super block

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;

    int i12 = im%ne12;
    int i13 = im/ne12;

    ulong offset_src0 = first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03;
    ulong offset_src1 =        r1*nb11 + (i12   )*nb12 + (i13   )*nb13;

    global block_iq1_m * x = (global block_iq1_m *) (src0 + offset_src0);
    global float         * y = (global float         *) (src1 + offset_src1);

    float yl[32];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        global char * xrow = (global char *)(x + ib);

        // only ne01 output rows exist; reading past them can pull in an inf scale
        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            global block_iq1_m * xb = (global block_iq1_m *)(xrow + row*nb01);

            global ushort * sc = (global ushort *)xb->scales;
            ushort u16 = (ushort)(((uint)sc[0] >> 12) | (((uint)sc[1] >> 8) & 0x00f0)
                                | (((uint)sc[2] >> 4) & 0x0f00) | ((uint)sc[3] & 0xf000));
            float dsuper = (float)as_half(u16);

            float acc = 0.f;
            for (int il = 0; il < 4; ++il) {
                int   ib16 = 2*it + il/2;
                float dl   = dsuper * (float)(2*(((uint)sc[ib16/4] >> (3*(ib16%4))) & 7) + 1);

                uchar qhb = xb->qh[2*it + il/2];
                float dlt = (qhb & (0x08 << (4*(il%2)))) ? (-1.f - IQ1_M_DELTA) : (-1.f + IQ1_M_DELTA);

                uint gi = (uint)xb->qs[4*it+il] | ((((uint)qhb >> (4*(il%2))) & 7) << 8);
                uint g  = iq1_s_grid[gi];

                float a = 0.f;
                for (int j = 0; j < 4; ++j) {
                    a += yl[8*il+j+0] * ((float)((g >> (8*j+0)) & 0xF) + dlt);
                    a += yl[8*il+j+4] * ((float)((g >> (8*j+4)) & 0xF) + dlt);
                }
                acc += dl * a;
            }

            sumf[row] += acc;
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst + im*ne0*ne1 + r1*ne0;

    for (int row = 0; row < N_DST; ++row) {
        all_sum = sub_group_reduce_add(sumf[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                dst_f32[first_row + row] = all_sum;
            }
        }
    }
}
#endif

// ---- MUL_MAT_ID variant (generated from the dense kernel above) ----
#ifndef IQ_MV_VEC
#define IQ_MV_VEC 1
#endif
#define IQ1M_DELTA 0.125f
#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 2
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_id_iq1_m_f32(
        global char * src0,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * src2,
        ulong offset2,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        int ne11,
        int ne12,
        ulong nb11,
        ulong nb12,
        int ne20,
        int ne21,
        ulong nb21,
        int ne0,
        int ne1
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;  // super block index
    int it = get_sub_group_local_id()%8;  // sub block inside the super block

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    // one z slice per (token, expert slot)
    const int iid1 = get_group_id(2)/ne20;
    const int idx  = get_group_id(2)%ne20;
    const int i02  = ((global int *) (src2 + iid1*nb21))[idx];
    if (i02 == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }
    const int i11  = idx % ne11;
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;

    ulong offset_src0 = (ulong)first_row*nb01 + (ulong)i02*nb02;
    ulong offset_src1 = (ulong)i11*nb11 + (ulong)iid1*nb12;

    global block_iq1_m * x = (global block_iq1_m *) (src0 + offset_src0);
    global float         * y = (global float         *) (src1 + offset_src1);

    float yl[32];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        global char * xrow = (global char *)(x + ib);

        // only ne01 output rows exist; reading past them can pull in an inf scale
        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            global block_iq1_m * xb = (global block_iq1_m *)(xrow + row*nb01);

            global ushort * sc = (global ushort *)xb->scales;
            ushort u16 = (ushort)(((uint)sc[0] >> 12) | (((uint)sc[1] >> 8) & 0x00f0)
                                | (((uint)sc[2] >> 4) & 0x0f00) | ((uint)sc[3] & 0xf000));
            float dsuper = (float)as_half(u16);

            float acc = 0.f;
#if IQ_MV_VEC
            // block is 56 bytes of uchar: qs at +0 so qs + 4*it is uint aligned,
            // qh at +32 so qh + 2*it is ushort aligned
            uint   qw = *(global uint   *)(xb->qs + 4*it);
            ushort hw = *(global ushort *)(xb->qh + 2*it);
#endif
            for (int il = 0; il < 4; ++il) {
                int   ib16 = 2*it + il/2;
                float dl   = dsuper * (float)(2*(((uint)sc[ib16/4] >> (3*(ib16%4))) & 7) + 1);

#if IQ_MV_VEC
                uchar qhb = (il < 2) ? (uchar)(hw & 0xff) : (uchar)(hw >> 8);
#else
                uchar qhb = xb->qh[2*it + il/2];
#endif
                float dlt = (qhb & (0x08 << (4*(il%2)))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);

#if IQ_MV_VEC
                uint gi = ((qw >> (8*il)) & 0xff) | ((((uint)qhb >> (4*(il%2))) & 7) << 8);
#else
                uint gi = (uint)xb->qs[4*it+il] | ((((uint)qhb >> (4*(il%2))) & 7) << 8);
#endif
                uint g  = iq1_s_grid[gi];

                float a = 0.f;
                for (int j = 0; j < 4; ++j) {
                    a += yl[8*il+j+0] * ((float)((g >> (8*j+0)) & 0xF) + dlt);
                    a += yl[8*il+j+4] * ((float)((g >> (8*j+4)) & 0xF) + dlt);
                }
                acc += dl * a;
            }

            sumf[row] += acc;
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst + (ulong)idx*ne0 + (ulong)iid1*ne1*ne0;

    for (int row = 0; row < N_DST; ++row) {
        all_sum = sub_group_reduce_add(sumf[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                dst_f32[first_row + row] = all_sum;
            }
        }
    }
}
#endif

// ---- MoE prefill GEMM (tiled, AoS weights) ----
// One lane = one output row; the 32 activations of the K step are shared through local memory as
// half4 [token][4]: 16 token columns per half4 row group, same packing as kernel_gemm_moe_f16_f32_ns.
#define MOE_GEMM_DOT16(a_reg, b_lm, c_reg, lm_offset) \
    acc.s0 = dot(a_reg.s0123, b_lm[lm_offset + 0]);  acc.s1 = dot(a_reg.s0123, b_lm[lm_offset + 1]); \
    acc.s2 = dot(a_reg.s0123, b_lm[lm_offset + 2]);  acc.s3 = dot(a_reg.s0123, b_lm[lm_offset + 3]); \
    acc.s4 = dot(a_reg.s0123, b_lm[lm_offset + 4]);  acc.s5 = dot(a_reg.s0123, b_lm[lm_offset + 5]); \
    acc.s6 = dot(a_reg.s0123, b_lm[lm_offset + 6]);  acc.s7 = dot(a_reg.s0123, b_lm[lm_offset + 7]); \
    acc.s8 = dot(a_reg.s0123, b_lm[lm_offset + 8]);  acc.s9 = dot(a_reg.s0123, b_lm[lm_offset + 9]); \
    acc.sa = dot(a_reg.s0123, b_lm[lm_offset + 10]); acc.sb = dot(a_reg.s0123, b_lm[lm_offset + 11]); \
    acc.sc = dot(a_reg.s0123, b_lm[lm_offset + 12]); acc.sd = dot(a_reg.s0123, b_lm[lm_offset + 13]); \
    acc.se = dot(a_reg.s0123, b_lm[lm_offset + 14]); acc.sf = dot(a_reg.s0123, b_lm[lm_offset + 15]); \
    acc.s0 += dot(a_reg.s4567, b_lm[lm_offset + 32]); acc.s1 += dot(a_reg.s4567, b_lm[lm_offset + 33]); \
    acc.s2 += dot(a_reg.s4567, b_lm[lm_offset + 34]); acc.s3 += dot(a_reg.s4567, b_lm[lm_offset + 35]); \
    acc.s4 += dot(a_reg.s4567, b_lm[lm_offset + 36]); acc.s5 += dot(a_reg.s4567, b_lm[lm_offset + 37]); \
    acc.s6 += dot(a_reg.s4567, b_lm[lm_offset + 38]); acc.s7 += dot(a_reg.s4567, b_lm[lm_offset + 39]); \
    acc.s8 += dot(a_reg.s4567, b_lm[lm_offset + 40]); acc.s9 += dot(a_reg.s4567, b_lm[lm_offset + 41]); \
    acc.sa += dot(a_reg.s4567, b_lm[lm_offset + 42]); acc.sb += dot(a_reg.s4567, b_lm[lm_offset + 43]); \
    acc.sc += dot(a_reg.s4567, b_lm[lm_offset + 44]); acc.sd += dot(a_reg.s4567, b_lm[lm_offset + 45]); \
    acc.se += dot(a_reg.s4567, b_lm[lm_offset + 46]); acc.sf += dot(a_reg.s4567, b_lm[lm_offset + 47]); \
    c_reg += convert_float16(acc); \
    acc.s0 = dot(a_reg.s89ab, b_lm[lm_offset + 64]);  acc.s1 = dot(a_reg.s89ab, b_lm[lm_offset + 65]); \
    acc.s2 = dot(a_reg.s89ab, b_lm[lm_offset + 66]);  acc.s3 = dot(a_reg.s89ab, b_lm[lm_offset + 67]); \
    acc.s4 = dot(a_reg.s89ab, b_lm[lm_offset + 68]);  acc.s5 = dot(a_reg.s89ab, b_lm[lm_offset + 69]); \
    acc.s6 = dot(a_reg.s89ab, b_lm[lm_offset + 70]);  acc.s7 = dot(a_reg.s89ab, b_lm[lm_offset + 71]); \
    acc.s8 = dot(a_reg.s89ab, b_lm[lm_offset + 72]);  acc.s9 = dot(a_reg.s89ab, b_lm[lm_offset + 73]); \
    acc.sa = dot(a_reg.s89ab, b_lm[lm_offset + 74]);  acc.sb = dot(a_reg.s89ab, b_lm[lm_offset + 75]); \
    acc.sc = dot(a_reg.s89ab, b_lm[lm_offset + 76]);  acc.sd = dot(a_reg.s89ab, b_lm[lm_offset + 77]); \
    acc.se = dot(a_reg.s89ab, b_lm[lm_offset + 78]);  acc.sf = dot(a_reg.s89ab, b_lm[lm_offset + 79]); \
    acc.s0 += dot(a_reg.scdef, b_lm[lm_offset + 96]);  acc.s1 += dot(a_reg.scdef, b_lm[lm_offset + 97]); \
    acc.s2 += dot(a_reg.scdef, b_lm[lm_offset + 98]);  acc.s3 += dot(a_reg.scdef, b_lm[lm_offset + 99]); \
    acc.s4 += dot(a_reg.scdef, b_lm[lm_offset + 100]); acc.s5 += dot(a_reg.scdef, b_lm[lm_offset + 101]); \
    acc.s6 += dot(a_reg.scdef, b_lm[lm_offset + 102]); acc.s7 += dot(a_reg.scdef, b_lm[lm_offset + 103]); \
    acc.s8 += dot(a_reg.scdef, b_lm[lm_offset + 104]); acc.s9 += dot(a_reg.scdef, b_lm[lm_offset + 105]); \
    acc.sa += dot(a_reg.scdef, b_lm[lm_offset + 106]); acc.sb += dot(a_reg.scdef, b_lm[lm_offset + 107]); \
    acc.sc += dot(a_reg.scdef, b_lm[lm_offset + 108]); acc.sd += dot(a_reg.scdef, b_lm[lm_offset + 109]); \
    acc.se += dot(a_reg.scdef, b_lm[lm_offset + 110]); acc.sf += dot(a_reg.scdef, b_lm[lm_offset + 111]); \
    c_reg += convert_float16(acc);

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 3
kernel void kernel_gemm_moe_iq1_m_f32_aos(
        global char *                 src0,      // iq1_m expert weights, AoS, [n_expert][ne01] rows of nb01 bytes
        ulong                         offset0,
        __read_only  image1d_buffer_t src1,      // reordered activations (f32), tiles of 32 tokens
        global uint *                 src2,      // post-router out indices
        global ushort *               src2_emap, // expert per tile
        __write_only image1d_buffer_t dst,
        global int *                  total_tiles,
        uint                          ne00,
        uint                          ne01,
        ulong                         nb01,
        ulong                         nb02
) {
    const uint block_id_m = get_global_id(1); // 64-row tile
    const uint block_id_n = get_global_id(2); // 32-token tile

    if (block_id_n >= (uint)total_tiles[0]) {
        return;
    }

    float16 c_lo = (float16)(0.f); // tokens 0..15 of the tile
    float16 c_hi = (float16)(0.f); // tokens 16..31
    half16  acc;
    local half4 shared_b[128];

    const ushort expert_id = src2_emap[block_id_n];
    const uint row = block_id_m * 64;
    const uint col = block_id_n * 32;

    // tail lanes of a partial 64-row tile re-read the last row; their results are not stored
    const uint my_row = min(row + (uint)get_local_id(0), ne01 - 1u);
    global block_iq1_m * wrow = (global block_iq1_m *)(src0 + offset0 + (ulong)expert_id*nb02 + (ulong)my_row*nb01);

    const uint lid = get_local_id(0);
    uint2 b_global_offset;
    b_global_offset.x = ((lid & 3) << 2) + (lid >> 2) * ne00;
    b_global_offset.y = b_global_offset.x + (16 * ne00);
    uint2 b_local_offset;
    b_local_offset.x = (lid & 3) * 32 + (lid >> 2);
    b_local_offset.y = b_local_offset.x + 16;

    float w[32];
    for (uint step = 0; step < ne00; step += 32) {
        global block_iq1_m * xb = wrow + step/256;
        const int it = (step % 256) / 32;
    {
        global ushort * sc = (global ushort *)xb->scales;
        const ushort u16 = (ushort)(((uint)sc[0] >> 12) | (((uint)sc[1] >> 8) & 0x00f0)
                                  | (((uint)sc[2] >> 4) & 0x0f00) | ((uint)sc[3] & 0xf000));
        const float dsuper = (float)as_half(u16);
        for (int il = 0; il < 4; ++il) {
            const int   ib16 = 2*it + il/2;
            const float dl   = dsuper * (float)(2*(((uint)sc[ib16/4] >> (3*(ib16%4))) & 7) + 1);
            const uchar qhb  = xb->qh[2*it + il/2];
            const float dlt  = (qhb & (0x08 << (4*(il%2)))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
            const uint  gi   = (uint)xb->qs[4*it+il] | ((((uint)qhb >> (4*(il%2))) & 7) << 8);
            const uint  g    = iq1_s_grid[gi];
            for (int j = 0; j < 4; ++j) {
                w[8*il+j+0] = dl * ((float)((g >> (8*j+0)) & 0xF) + dlt);
                w[8*il+j+4] = dl * ((float)((g >> (8*j+4)) & 0xF) + dlt);
            }
        }
    }
        for (int half_k = 0; half_k < 2; ++half_k) {
            const half16 a = convert_half16(vload16(half_k, w));
            const uint b_sub_offset = col * ne00 + step + 16*half_k;
            float8 bx;
            bx.lo = read_imagef(src1, (b_sub_offset + b_global_offset.x) / 4);
            bx.hi = read_imagef(src1, (b_sub_offset + b_global_offset.y) / 4);
            const half8 bh = convert_half8(bx);
            barrier(CLK_LOCAL_MEM_FENCE); // previous K step finished reading shared_b
            shared_b[b_local_offset.x] = bh.lo;
            shared_b[b_local_offset.y] = bh.hi;
            barrier(CLK_LOCAL_MEM_FENCE);
            MOE_GEMM_DOT16(a, shared_b, c_lo, 0);
            MOE_GEMM_DOT16(a, shared_b, c_hi, 16);
        }
    }

    // every lane reaches the index load and the barriers; only the stores are guarded
    // (lanes past ne01 exit after the barrier, and lanes 0..31 load the indices)
    local uint out_idx[32];
    if (lid < 32) {
        uint idx = src2[block_id_n * 32 + lid];
        if (idx == 0xFFFFFFFF) {
            idx = src2[block_id_n * 32 + 0];
        }
        out_idx[lid] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint m = row + lid;
    const bool store = m < ne01;
    // padded slots duplicate slot 0's index: write them first and slot 0 last
    if (store) {
    write_imagef(dst, out_idx[1]  + m, c_lo.s1); write_imagef(dst, out_idx[2]  + m, c_lo.s2);
    write_imagef(dst, out_idx[3]  + m, c_lo.s3); write_imagef(dst, out_idx[4]  + m, c_lo.s4);
    write_imagef(dst, out_idx[5]  + m, c_lo.s5); write_imagef(dst, out_idx[6]  + m, c_lo.s6);
    write_imagef(dst, out_idx[7]  + m, c_lo.s7); write_imagef(dst, out_idx[8]  + m, c_lo.s8);
    write_imagef(dst, out_idx[9]  + m, c_lo.s9); write_imagef(dst, out_idx[10] + m, c_lo.sa);
    write_imagef(dst, out_idx[11] + m, c_lo.sb); write_imagef(dst, out_idx[12] + m, c_lo.sc);
    write_imagef(dst, out_idx[13] + m, c_lo.sd); write_imagef(dst, out_idx[14] + m, c_lo.se);
    write_imagef(dst, out_idx[15] + m, c_lo.sf);
    write_imagef(dst, out_idx[16] + m, c_hi.s0); write_imagef(dst, out_idx[17] + m, c_hi.s1);
    write_imagef(dst, out_idx[18] + m, c_hi.s2); write_imagef(dst, out_idx[19] + m, c_hi.s3);
    write_imagef(dst, out_idx[20] + m, c_hi.s4); write_imagef(dst, out_idx[21] + m, c_hi.s5);
    write_imagef(dst, out_idx[22] + m, c_hi.s6); write_imagef(dst, out_idx[23] + m, c_hi.s7);
    write_imagef(dst, out_idx[24] + m, c_hi.s8); write_imagef(dst, out_idx[25] + m, c_hi.s9);
    write_imagef(dst, out_idx[26] + m, c_hi.sa); write_imagef(dst, out_idx[27] + m, c_hi.sb);
    write_imagef(dst, out_idx[28] + m, c_hi.sc); write_imagef(dst, out_idx[29] + m, c_hi.sd);
    write_imagef(dst, out_idx[30] + m, c_hi.se); write_imagef(dst, out_idx[31] + m, c_hi.sf);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (store) {
        write_imagef(dst, out_idx[0] + m, c_lo.s0);
    }
}
#endif

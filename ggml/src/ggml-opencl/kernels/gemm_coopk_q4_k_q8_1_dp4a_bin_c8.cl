#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

#ifndef COOPK_NSG
#define COOPK_NSG 4
#endif
#define COK_SG   64
#define COK_ROWS 4

#define COK_PACK4(a, b, c, e) \
    (((uint)(a) & 0xFFu) | (((uint)(b) & 0xFFu) << 8) | (((uint)(c) & 0xFFu) << 16) | (((uint)(e) & 0xFFu) << 24))

// Pack each four K values as (0, 2, 1, 3); scales and sums are interleaved at width eight.
kernel void kernel_quant_a_q8_1_k4(
    global const float * src,
    global uint        * qa,
    global half        * ds,
    ulong offset_src,
    int total_blocks,
    int k_b
) {
    const int blk = get_global_id(0);
    if (blk >= 8 * k_b) {
        return;
    }
    const int col = blk / k_b;
    const int b = blk % k_b;
    if (blk >= total_blocks) {
        vstore8((uint8)(0), 0, qa + blk * 8);
        ds[(2 * b) * 8 + col] = (half)0;
        ds[(2 * b + 1) * 8 + col] = (half)0;
        return;
    }
    src = (global const float *)((global const char *)src + offset_src);
    const int base = blk * 32;
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = src[base + i];
        amax = fmax(amax, fabs(v[i]));
    }
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q[32];
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        q[i] = (int)rint(v[i] * id);
        sum += q[i];
    }
    uint8 out;
    out.s0 = COK_PACK4(q[ 0], q[ 2], q[ 1], q[ 3]);
    out.s1 = COK_PACK4(q[ 4], q[ 6], q[ 5], q[ 7]);
    out.s2 = COK_PACK4(q[ 8], q[10], q[ 9], q[11]);
    out.s3 = COK_PACK4(q[12], q[14], q[13], q[15]);
    out.s4 = COK_PACK4(q[16], q[18], q[17], q[19]);
    out.s5 = COK_PACK4(q[20], q[22], q[21], q[23]);
    out.s6 = COK_PACK4(q[24], q[26], q[25], q[27]);
    out.s7 = COK_PACK4(q[28], q[30], q[29], q[31]);
    vstore8(out, 0, qa + blk * 8);
    ds[(2 * b) * 8 + col] = (half)d;
    ds[(2 * b + 1) * 8 + col] = (half)(d * (float)sum);
}

#define COK_SPREAD(t) (((t) | ((t) << 12)) & 0x0F0F0F0Fu)
#define COK_DOT_RC4(r, c) \
    d##r.s##c = dot_acc_sat_4x8packed_ss_int(W0.s##r, A.s0, d##r.s##c); \
    d##r.s##c = dot_acc_sat_4x8packed_ss_int(W1.s##r, A.s1, d##r.s##c); \
    d##r.s##c = dot_acc_sat_4x8packed_ss_int(W2.s##r, A.s2, d##r.s##c); \
    d##r.s##c = dot_acc_sat_4x8packed_ss_int(W3.s##r, A.s3, d##r.s##c);
#define COK_DOT_COL4(c, t) \
    { const uint4 A = read_imageui(src1_qa, (c) * k_t + (t)); \
      COK_DOT_RC4(0, c) COK_DOT_RC4(1, c) COK_DOT_RC4(2, c) COK_DOT_RC4(3, c) }

kernel void kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8(
    global const uint  * src0_q,
    global const uchar * src0_s,
    global const half  * src0_d,
    global const half  * src0_dm,
    read_only image1d_buffer_t src1_qa,
    read_only image1d_buffer_t src1_ds,
    global float * dst,
    ulong offsetd,
    int m,
    int k,
    int n_no_padding,
    uchar mask_d6,
    uchar mask_d4,
    uchar mask_hi2,
    int ksplit
) {
    dst = (global float *)((global char *)dst + offsetd);
    const int gx = get_global_id(0);
    const int sg = get_local_id(1);
    const int lane = get_local_id(0);
    const int ks = get_group_id(1);
    const int row0 = gx * COK_ROWS;
    const int num_32blk = k / 32;
    const int k_t = k >> 4;
    const int fence = (int)(mask_d6 >> 6);
    const int nslice = ksplit * COOPK_NSG;
    const int chunk = (num_32blk + nslice - 1) / nslice;
    const int b_beg = (ks * COOPK_NSG + sg) * chunk;
    const int b_end = min(b_beg + chunk, num_32blk);
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    float8 acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    for (int sb = b_beg >> 3; sb * 8 < b_end; ++sb) {
        const half4 dd = vload4(0, src0_d + row0 + sb * m);
        const half4 dmm = vload4(0, src0_dm + row0 + sb * m);
        global const uchar * sc = src0_s + sb * 12 * m + row0;
        const int j_beg = max(b_beg - sb * 8, 0);
        const int j_end = min(b_end - sb * 8, 8);
        for (int j = j_beg; j < j_end; ++j) {
            const int blk = sb * 8 + j;
            int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);
            for (int h = 0; h < 2; ++h) {
                const int u0 = (blk << 2) + (h << 1);
                const int at = (blk << 1) + h;
                const uint4 wa = vload4(0, src0_q + row0 + u0 * m);
                const uint4 wb = vload4(0, src0_q + row0 + (u0 + 1) * m);
                const uint4 W0 = COK_SPREAD(wa & 0xFFFFu);
                const uint4 W1 = COK_SPREAD(wa >> 16);
                const uint4 W2 = COK_SPREAD(wb & 0xFFFFu);
                const uint4 W3 = COK_SPREAD(wb >> 16);
                COK_DOT_COL4(0, at) COK_DOT_COL4(1, at) COK_DOT_COL4(2, at) COK_DOT_COL4(3, at)
                // Keep the second activation group dependent on the first dot products.
                const int at4 = at + (d0.s0 & fence);
                COK_DOT_COL4(4, at4) COK_DOT_COL4(5, at4) COK_DOT_COL4(6, at4) COK_DOT_COL4(7, at4)
            }
            uchar4 scv, mnv;
            if (j < 4) {
                scv = vload4(0, sc + j * m) & (uchar4)(mask_d6);
                mnv = vload4(0, sc + (j + 4) * m) & (uchar4)(mask_d6);
            } else {
                const uchar4 bh = vload4(0, sc + (j + 4) * m);
                const uchar4 bl = vload4(0, sc + (j - 4) * m);
                const uchar4 bj = vload4(0, sc + j * m);
                scv = (bh & (uchar4)(mask_d4)) | ((bl >> (uchar4)(6)) << (uchar4)(4));
                mnv = (bh >> (uchar4)(4)) | ((bj >> (uchar4)(6)) << (uchar4)(4));
            }
            const float4 scf = convert_float4(dd) * convert_float4(scv);
            const float4 mnf = convert_float4(dmm) * convert_float4(mnv);
            const float8 da = convert_float8(as_half8(read_imageui(src1_ds, 2 * blk)));
            acc0 = mad(convert_float8(d0), da * scf.s0, acc0);
            acc1 = mad(convert_float8(d1), da * scf.s1, acc1);
            acc2 = mad(convert_float8(d2), da * scf.s2, acc2);
            acc3 = mad(convert_float8(d3), da * scf.s3, acc3);
            const float8 sa = convert_float8(as_half8(read_imageui(src1_ds, 2 * blk + 1)));
            acc0 = mad(sa, -mnf.s0, acc0);
            acc1 = mad(sa, -mnf.s1, acc1);
            acc2 = mad(sa, -mnf.s2, acc2);
            acc3 = mad(sa, -mnf.s3, acc3);
        }
    }

    local float8 reduceLM[COK_SG * (COOPK_NSG - 1)];
    float8 out0 = (float8)(0.0f), out1 = (float8)(0.0f);
    float8 out2 = (float8)(0.0f), out3 = (float8)(0.0f);
#define COK_REDUCE(accv, outv) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg > 0) { reduceLM[(sg - 1) * COK_SG + lane] = (accv); } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg == 0) { \
        float8 sum = (accv); \
        for (int s = 0; s < COOPK_NSG - 1; s++) { sum += reduceLM[s * COK_SG + lane]; } \
        (outv) = sum; \
    }
    COK_REDUCE(acc0, out0)
    COK_REDUCE(acc1, out1)
    COK_REDUCE(acc2, out2)
    COK_REDUCE(acc3, out3)
#undef COK_REDUCE
#define COK_STORE_COL(c) \
    if ((c) < n_no_padding) { \
        vstore4((float4)(out0.s##c, out1.s##c, out2.s##c, out3.s##c), 0, dst + (c) * m + row0); \
    }
    if (sg == 0) {
        dst += (size_t)ks * (size_t)m * (size_t)n_no_padding;
        COK_STORE_COL(0) COK_STORE_COL(1) COK_STORE_COL(2) COK_STORE_COL(3)
        COK_STORE_COL(4) COK_STORE_COL(5) COK_STORE_COL(6) COK_STORE_COL(7)
    }
#undef COK_STORE_COL
}

// Same GEMM for the 64-row tiled q4_K layout (kernel_convert_block_q4_k_tiled), which keeps the
// e-order nibble packing of the bin layout: only the weight, scale and d/dm addressing differ.
// A workgroup covers four tiles; lane i takes row i of each, so every load is contiguous across lanes.
// Byte i of a row's 12 scale bytes, selected without a private array.
#define COK_SB(S, i) ((uint)(((i) < 4 ? (S).s0 : ((i) < 8 ? (S).s1 : (S).s2)) >> (((i) & 3) * 8)) & 0xFFu)
#define COK_SCMN(S, j, scv, mnv) \
    if ((j) < 4) { \
        scv = COK_SB(S, (j)) & 0x3Fu; \
        mnv = COK_SB(S, (j) + 4) & 0x3Fu; \
    } else { \
        scv = (COK_SB(S, (j) + 4) & 0x0Fu) | ((COK_SB(S, (j) - 4) >> 6) << 4); \
        mnv = (COK_SB(S, (j) + 4) >> 4) | ((COK_SB(S, (j)) >> 6) << 4); \
    }

kernel void kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8(
    global const uint4 * src0_q,
    global const uint  * src0_s,
    global const half  * src0_d,
    global const half  * src0_dm,
    read_only image1d_buffer_t src1_qa,
    read_only image1d_buffer_t src1_ds,
    global float * dst,
    ulong offsetd,
    int m,
    int k,
    int n_no_padding,
    uchar mask_d6,
    int ksplit
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int sg   = get_local_id(1);
    const int lane = get_local_id(0);
    const int ks   = get_group_id(1);

    const int ntiles = m >> 6;
    const int t0 = get_group_id(0) * 4;
    // Tiles past the end recompute the last one and do not store.
    const int ta = min(t0 + 0, ntiles - 1), tb1 = min(t0 + 1, ntiles - 1);
    const int tc = min(t0 + 2, ntiles - 1), td  = min(t0 + 3, ntiles - 1);
    const int nb  = k / 256;
    const int k_t = k >> 4;
    const int fence = (int)(mask_d6 >> 6);

    const int nslice = ksplit * COOPK_NSG;
    const int b_beg  = ks * COOPK_NSG + sg;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
    float8 acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

    for (int sb = b_beg; sb < nb; sb += nslice) {
        const int b0 = ta * nb + sb, b1 = tb1 * nb + sb, b2 = tc * nb + sb, b3 = td * nb + sb;
        const uint3 S0 = vload3(b0 * 64 + lane, src0_s), S1 = vload3(b1 * 64 + lane, src0_s);
        const uint3 S2 = vload3(b2 * 64 + lane, src0_s), S3 = vload3(b3 * 64 + lane, src0_s);
        const float4 dd  = (float4)(src0_d[b0 * 64 + lane], src0_d[b1 * 64 + lane],
                                    src0_d[b2 * 64 + lane], src0_d[b3 * 64 + lane]);
        const float4 dmm = (float4)(src0_dm[b0 * 64 + lane], src0_dm[b1 * 64 + lane],
                                    src0_dm[b2 * 64 + lane], src0_dm[b3 * 64 + lane]);
        for (int j = 0; j < 8; ++j) {
            const int blk = sb * 8 + j;
            const uint4 q0 = src0_q[(b0 * 8 + j) * 64 + lane], q1 = src0_q[(b1 * 8 + j) * 64 + lane];
            const uint4 q2 = src0_q[(b2 * 8 + j) * 64 + lane], q3 = src0_q[(b3 * 8 + j) * 64 + lane];
            int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);
            for (int h = 0; h < 2; ++h) {
                const int at = (blk << 1) + h;
                const uint4 wa = h ? (uint4)(q0.s2, q1.s2, q2.s2, q3.s2) : (uint4)(q0.s0, q1.s0, q2.s0, q3.s0);
                const uint4 wb = h ? (uint4)(q0.s3, q1.s3, q2.s3, q3.s3) : (uint4)(q0.s1, q1.s1, q2.s1, q3.s1);
                const uint4 W0 = COK_SPREAD(wa & 0xFFFFu);
                const uint4 W1 = COK_SPREAD(wa >> 16);
                const uint4 W2 = COK_SPREAD(wb & 0xFFFFu);
                const uint4 W3 = COK_SPREAD(wb >> 16);
                COK_DOT_COL4(0, at) COK_DOT_COL4(1, at) COK_DOT_COL4(2, at) COK_DOT_COL4(3, at)
                // Keep the second activation group dependent on the first dot products.
                const int at4 = at + (d0.s0 & fence);
                COK_DOT_COL4(4, at4) COK_DOT_COL4(5, at4) COK_DOT_COL4(6, at4) COK_DOT_COL4(7, at4)
            }
            uint sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3;
            COK_SCMN(S0, j, sc0, mn0) COK_SCMN(S1, j, sc1, mn1)
            COK_SCMN(S2, j, sc2, mn2) COK_SCMN(S3, j, sc3, mn3)
            const float4 scf = dd * convert_float4((uint4)(sc0, sc1, sc2, sc3));
            const float4 mnf = dmm * convert_float4((uint4)(mn0, mn1, mn2, mn3));
            const float8 da = convert_float8(as_half8(read_imageui(src1_ds, 2 * blk)));
            acc0 = mad(convert_float8(d0), da * scf.s0, acc0);
            acc1 = mad(convert_float8(d1), da * scf.s1, acc1);
            acc2 = mad(convert_float8(d2), da * scf.s2, acc2);
            acc3 = mad(convert_float8(d3), da * scf.s3, acc3);
            const float8 sa = convert_float8(as_half8(read_imageui(src1_ds, 2 * blk + 1)));
            acc0 = mad(sa, -mnf.s0, acc0);
            acc1 = mad(sa, -mnf.s1, acc1);
            acc2 = mad(sa, -mnf.s2, acc2);
            acc3 = mad(sa, -mnf.s3, acc3);
        }
    }

    local float8 reduceLM[COK_SG * (COOPK_NSG - 1)];
    float8 out0 = (float8)(0.0f), out1 = (float8)(0.0f);
    float8 out2 = (float8)(0.0f), out3 = (float8)(0.0f);
#define COK_REDUCE(accv, outv) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg > 0) { reduceLM[(sg - 1) * COK_SG + lane] = (accv); } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg == 0) { \
        float8 sum = (accv); \
        for (int s = 0; s < COOPK_NSG - 1; s++) { sum += reduceLM[s * COK_SG + lane]; } \
        (outv) = sum; \
    }
    COK_REDUCE(acc0, out0)
    COK_REDUCE(acc1, out1)
    COK_REDUCE(acc2, out2)
    COK_REDUCE(acc3, out3)
#undef COK_REDUCE

#define COK_STORE_C(c, outv) if ((c) < n_no_padding) { o[(c) * m] = (outv).s##c; }
#define COK_STORE_TILE(r, outv) \
    if (t0 + (r) < ntiles) { \
        global float * o = dst + (t0 + (r)) * 64 + lane; \
        COK_STORE_C(0, outv) COK_STORE_C(1, outv) COK_STORE_C(2, outv) COK_STORE_C(3, outv) \
        COK_STORE_C(4, outv) COK_STORE_C(5, outv) COK_STORE_C(6, outv) COK_STORE_C(7, outv) \
    }
    if (sg == 0) {
        dst += (size_t)ks * (size_t)m * (size_t)n_no_padding;
        COK_STORE_TILE(0, out0) COK_STORE_TILE(1, out1) COK_STORE_TILE(2, out2) COK_STORE_TILE(3, out3)
    }
#undef COK_STORE_TILE
#undef COK_STORE_C
}

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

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

constant float kvalues_iq4nl[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
      1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

// 8 sub blocks of 32 elements, same 16 entry codebook as iq4_nl
typedef struct {
    half   d;
    ushort scales_h;
    uchar  scales_l[QK_K/64];
    uchar  qs[QK_K/2];
} block_iq4_xs;

#ifdef INTEL_GPU
#define N_DST 4 // rows per subgroup
#define N_SG 2  // subgroups per work group
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 8 // 8 rows amortize the per-lane activation load; 16 was only 3% faster on X2
#define N_SG 2
#define N_SIMDWIDTH 64
#endif

// 8 lanes cover one super block, one sub block each
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

#ifdef cl_khr_subgroup_shuffle
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#define IQID_SHUFFLE 1
#define iqid_shx(v, m) sub_group_shuffle_xor((v), (m))
#elif defined(cl_qcom_subgroup_shuffle)
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#define IQID_SHUFFLE 1
#define iqid_shx(v, m) qcom_sub_group_shuffle_xor((v), (m), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
#else
#define IQID_SHUFFLE 0
#endif

// The nibble's codebook value through a select chain over the table packed as
// int8 immediates. A __constant table indexed by a divergent nibble is a real
// load per weight; this is ALU only (-18% kernel time on X2, as for
// IQ4XS_MV_CB 3 in mul_mv_iq4_xs_f32_flat.cl).
inline float iq4nl_cbsel_id(uint n) {
    const uint t01 = (n & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;
    const uint t23 = (n & 4u) ? 0x71594535u : 0x26190D01u;
    const uint t   = (n & 8u) ? t23 : t01;
    return (float)(char)((t >> ((n & 3u) * 8u)) & 0xFFu);
}

// One packed uint holds 4 quant bytes = 8 weights. yl points at the activation
// for the first low nibble; the matching high nibbles are 16 slots further on.
inline float iq4xs_word(uint w, private float * yl) {
    float acc = 0.f;
    acc += yl[ 0] * iq4nl_cbsel_id((w      ) & 0xf);
    acc += yl[16] * iq4nl_cbsel_id((w >>  4) & 0xf);
    acc += yl[ 1] * iq4nl_cbsel_id((w >>  8) & 0xf);
    acc += yl[17] * iq4nl_cbsel_id((w >> 12) & 0xf);
    acc += yl[ 2] * iq4nl_cbsel_id((w >> 16) & 0xf);
    acc += yl[18] * iq4nl_cbsel_id((w >> 20) & 0xf);
    acc += yl[ 3] * iq4nl_cbsel_id((w >> 24) & 0xf);
    acc += yl[19] * iq4nl_cbsel_id((w >> 28) & 0xf);
    return acc;
}

// MUL_MAT_ID over AoS iq4_xs experts: one z slice per (token, expert slot).
#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 1
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_id_iq4_xs_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * src2,
    ulong         offset2,
    global char * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01,
    ulong         nb01,
    ulong         nb02,
    int           ne11,
    int           ne12,
    ulong         nb11,
    ulong         nb12,
    int           ne20,
    int           ne21,
    ulong         nb21,
    int           ne0,
    int           ne1
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    const int iid1 = get_group_id(2)/ne20;
    const int idx  = get_group_id(2)%ne20;

    const int i02 = ((global int *) (src2 + iid1*nb21))[idx];
    if (i02 == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    const int i11 = idx % ne11;
    const int i12 = iid1;

    global char  * src0_cur = src0 + (ulong)i02*nb02;
    global float * y        = (global float *) (src1 + (ulong)i11*nb11 + (ulong)i12*nb12);
    global float * dst_f32  = (global float *) (dst + ((ulong)idx*ne0 + (ulong)i12*ne1*ne0)*sizeof(float));

    int       ix = get_sub_group_local_id()/8;  // super block index
    const int it = get_sub_group_local_id()%8;  // sub block inside the super block

    const int nb = ne00/QK_K;

    // A short row (ne00 < BLOCK_STRIDE super blocks, e.g. the 512-wide MoE down) would leave
    // the spare ix lanes idle: give them more rows instead. rpg row groups of N_DST rows per
    // subgroup; the host sizes the grid with the same rpg. Lanes past rpg*nbs (nb not a power
    // of two) do no work.
    const int nbs = nb < BLOCK_STRIDE ? nb : BLOCK_STRIDE;
    const int rpg = BLOCK_STRIDE / nbs;
    const int ixr = ix / nbs;
    ix = ix % nbs;

    const int base_row  = (get_group_id(0)*N_SG + get_sub_group_id()) * rpg * N_DST;
    const int first_row = base_row + ixr * N_DST;

    global block_iq4_xs * x = (global block_iq4_xs *) (src0_cur + (ulong)first_row*nb01);

    float yl[32];
    float sumf[N_DST] = {0.f};

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = (ixr < rpg ? ix : nb); ib < nb; ib += nbs) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        global char * xrow = (global char *)(x + ib);

        // only ne01 output rows exist; reading past them can pull in an inf scale
        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            global block_iq4_xs * xb = (global block_iq4_xs *)(xrow + row*nb01);

            const int ls = ((xb->scales_l[it/2] >> (4*(it%2))) & 0xf) | (((xb->scales_h >> (2*it)) & 3) << 4);
            const float dl = (float)xb->d * (float)(ls - 32);

            // qs sits 8 bytes into a 136 byte block, so uint2 alignment holds but uint4 does not.
            global uint2 * q2 = (global uint2 *)(xb->qs + 16*it);
            const uint2 wa = q2[0];
            const uint2 wb = q2[1];
            float acc = 0.f;
            acc += iq4xs_word(wa.s0, yl +  0);
            acc += iq4xs_word(wa.s1, yl +  4);
            acc += iq4xs_word(wb.s0, yl +  8);
            acc += iq4xs_word(wb.s1, yl + 12);

            sumf[row] += dl * acc;
        }

        y4 += nbs * QK_K;
    }

#if IQID_SHUFFLE && N_DST == 8
    if ((nbs & (nbs - 1)) == 0) {
        // Reduce-scatter: the 8 lanes of a super block (it) each end up holding one row, three
        // xor steps halving the row vector; the remaining lanes of the row group (nbs*8, a power
        // of two) are folded by a plain butterfly. 10 shuffles for 8 rows instead of a full
        // reduction per row (rpg times that on short rows).
        const uint lane = get_sub_group_local_id();
        const float4 lo4 = (float4)(sumf[0], sumf[1], sumf[2], sumf[3]);
        const float4 hi4 = (float4)(sumf[4], sumf[5], sumf[6], sumf[7]);
        const bool   u1  = (lane & 1u) != 0;
        const float4 k4  = u1 ? hi4 : lo4;
        const float4 x4  = u1 ? lo4 : hi4;
        const float4 s4  = k4 + (float4)(iqid_shx(x4.s0, 1u), iqid_shx(x4.s1, 1u), iqid_shx(x4.s2, 1u), iqid_shx(x4.s3, 1u));
        const bool   u2  = (lane & 2u) != 0;
        const float2 k2  = u2 ? s4.hi : s4.lo;
        const float2 x2  = u2 ? s4.lo : s4.hi;
        const float2 s2  = k2 + (float2)(iqid_shx(x2.s0, 2u), iqid_shx(x2.s1, 2u));
        const bool   u3  = (lane & 4u) != 0;
        float s1 = (u3 ? s2.s1 : s2.s0) + iqid_shx(u3 ? s2.s0 : s2.s1, 4u);
        // constant masks, every lane shuffling: a shuffle in a loop crashes the Adreno 850 (E17)
        // compiler, so the fold over the rest of the row group is unrolled and selected
        const float f8  = iqid_shx(s1, 8u);
        s1 += nbs >= 2 ? f8  : 0.f;
        const float f16 = iqid_shx(s1, 16u);
        s1 += nbs >= 4 ? f16 : 0.f;
        const float f32 = iqid_shx(s1, 32u);
        s1 += nbs >= 8 ? f32 : 0.f;
        const int r = first_row + (int)(((lane & 1u) << 2) | (lane & 2u) | ((lane >> 2) & 1u));
        if (ix == 0 && ixr < rpg && r < ne01) {
            dst_f32[r] = s1;
        }
        return;
    }
#endif
    for (int g = 0; g < rpg; ++g) {
        for (int row = 0; row < N_DST; ++row) {
            const float tot = sub_group_reduce_add(ixr == g ? sumf[row] : 0.f);
            const int   r   = base_row + g * N_DST + row;
            if (get_sub_group_local_id() == 0 && r < ne01) {
                dst_f32[r] = tot;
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

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 2
kernel void kernel_gemm_moe_iq4_xs_f32_aos(
        global char *                 src0,      // iq4_xs expert weights, AoS, [n_expert][ne01] rows of nb01 bytes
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
    global block_iq4_xs * wrow = (global block_iq4_xs *)(src0 + offset0 + (ulong)expert_id*nb02 + (ulong)my_row*nb01);

    const uint lid = get_local_id(0);
    uint2 b_global_offset;
    b_global_offset.x = ((lid & 3) << 2) + (lid >> 2) * ne00;
    b_global_offset.y = b_global_offset.x + (16 * ne00);
    uint2 b_local_offset;
    b_local_offset.x = (lid & 3) * 32 + (lid >> 2);
    b_local_offset.y = b_local_offset.x + 16;

    float w[32];
    for (uint step = 0; step < ne00; step += 32) {
        global block_iq4_xs * xb = wrow + step/256;
        const int it = (step % 256) / 32;
    {
        const int ls = ((xb->scales_l[it/2] >> (4*(it%2))) & 0xf) | (((xb->scales_h >> (2*it)) & 3) << 4);
        const float dl = (float)xb->d * (float)(ls - 32);
        global uchar * q = xb->qs + 16*it;
        for (int j = 0; j < 16; ++j) {
            const uchar b = q[j];
            w[j]      = dl * kvalues_iq4nl[b & 0xf];
            w[j + 16] = dl * kvalues_iq4nl[b >> 4];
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

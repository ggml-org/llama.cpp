#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable

// Fused flash attention (Adreno 850) with cl_qcom_kernel_cooperative_matrix, DK = DV = 64, 128, 256 or 512
// (-DDK=..; 128 when not given). O is DVW/64 accumulators of 64x64 per wave.
// -DDR=80 / 96 / 112 (with DK = 128; quantized K/V only for 96/64): the head size is DR, on the DK = 128 tile. Q.K stops at DR;
// the last 64-wide O accumulator starts at column DR - 64, overlapping the first, so V reads stay in the row.
// -DDVO=..: V head size below the K head size: 96/64, 192/128, 320/256, 576/512 (MLA).
// One wave = 64 rows; lane r owns one (query token, head) row, so the online softmax is per lane.
//
//   F == 1 (prefill): dim 1 = head h, rows = 64 consecutive query tokens of that head.
//   F  > 1 (decode / small batch, GQA fold): dim 1 = kv head hk, row r = token r / F, head hk*F + r % F,
//                     so the F query heads that share a kv head read K/V once. 64/F tokens per wave.
//   dim 2 = KV split. With n_split > 1 each split writes an unnormalized partial O and its (m, l) to
//   part_o / part_ml, and kernel_fa_coopmat_reduce combines them.
//
// q    f32 [DK, n_q, n_head]          element (k, i, h) at q + i*nbq1 + h*nbq2         (bytes)
// k,v  f16 [DK, n_kv, n_head_kv]      element (k, j, h) at k + j*nbk1 + h*nbk2
// mask f16 [n_kv, n_q]                element (j, i)    at mask + i*nbm1
// dst  f32 [DV, n_head, n_q]          element (d, h, i) at dst + ((i*n_head + h)*DV + d)*4
// sinks f32 [n_head] (has_sinks): one extra logit per head in the softmax sum, with no value.
// softcap != 0: S = softcap * tanh(S) (Q is pre-scaled by scale / softcap). ALiBi (max_bias > 0): the mask is
// scaled by the head's slope (m0, m1, n_head_log2 as on the CPU); -inf entries stay fully masked.
// n_kv must be a multiple of 64 (llama pads the KV to 256).
//
// FA_QK_I8: Q K^T in int8. The kernel_fa_i8_* pre-pass moves a per-dim gain g = sqrt(amax|K| / amax|Q|)
// from K to Q, packs K / g as int8 with one scale ks per kv head and writes Q * g * ks.
// Here Q gets one int8 scale per row; the scores are two 64x32 int tiles per KV block (DK >= 256: see FA_I8_ROWS).
//
// FA_KV_Q8_0 / FA_KV_Q4_0: K and V are blocks of 32 (strides still in bytes). K is dequantized into
// registers (a B operand built from registers is read as lane = column, element = row: lane = KV row,
// 16 dims each); V is dequantized 16 rows at a time into a local tile and loaded from there.

#ifndef DK
#define DK 128
#endif
#if DK != 64 && DK != 128 && DK != 192 && DK != 256 && DK != 320 && DK != 512 && DK != 576
#error "flash_attn_coopmat: DK = 64, 128, 192, 256, 320, 512 or 576"
#endif
#ifndef DR
#define DR DK
#endif
#if DR != DK && (DK != 128 || DR % 16 != 0 || DR < 64 || DR > 128)
#error "flash_attn_coopmat: DR = 80, 96 or 112 needs DK = 128"
#endif
// output (V) head size; DV = its accumulator width, a multiple of 64
#ifndef DVO
#define DVO DR
#endif
#if DVO % 16 != 0 || DVO < 64 || DVO > DR
#error "flash_attn_coopmat: DVO must be a multiple of 16, 64 .. DR"
#endif
#define DV (((DVO) + 63) / 64 * 64)
// first column of 64-wide O accumulator n
#define VCOL(n) min(64 * (n), DVO - 64)

// DV split: NDV waves per 64 rows, each owning DVW of the output dims (dim 0 group NDV*w + part);
// each computes the full S (FA_SHARED_S below shares it). FA_DV_SPLIT (DV = 256 prefill) uses 128; DV = 512 always splits.
#if defined(FA_DV_SPLIT) || DV == 512
#define DVW 128
#else
#define DVW DV
#endif
#define NDV (DV / DVW)
// FA_SHARED_S (NDV > 1): the NDV waves of one work group take the same rows; each computes Q.K over 1/NDV of
// the head and the partial S tiles are summed through local memory, instead of every wave doing all of Q.K
#if defined(FA_SHARED_S) && (NDV == 1 || (DR / 16) % NDV != 0)
#error "flash_attn_coopmat: FA_SHARED_S needs NDV > 1 dividing DR / 16"
#endif

// M(n, x, y) once per 64-wide output accumulator o<n> of this wave
#if DVW == 64
#define ACC_EACH(M, x, y) M(0, x, y)
#elif DVW == 128
#define ACC_EACH(M, x, y) M(0, x, y) M(1, x, y)
#else
#define ACC_EACH(M, x, y) M(0, x, y) M(1, x, y) M(2, x, y) M(3, x, y)
#endif

typedef half mat_a_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 16, CLK_COOPERATIVE_MATRIX_A_QCOM)));
typedef half mat_b_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 16, 64, CLK_COOPERATIVE_MATRIX_B_QCOM)));
typedef half mat_c_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 64, CLK_COOPERATIVE_MATRIX_ACCUMULATOR_QCOM)));

typedef half half1024 __attribute__((ext_vector_type(1024)));
typedef half half4096 __attribute__((ext_vector_type(4096)));

typedef union { half1024 v; half16 h; } a_row_t;
typedef union { half4096 v; struct { half16 h0, h1, h2, h3; } s; } c_row_t;

#ifdef FA_QK_I8
#if defined(FA_STREAM_P) || defined(FA_SHARED_S) || defined(FA_KV_Q8_0) || defined(FA_KV_Q4_0) || (DK > 256 && DK != 512) || DR != DK
#error "FA_QK_I8: f16 K/V prefill build, DK = DR = 64 .. 256 or 512"
#endif
#if DK == 512 || defined(FA_DV_SPLIT)
// DK = 512 and the DV-split DK = 256 build: the NDV waves of a work group take the same rows and I8_STEP KV rows
// per step. Wave w scores KV rows 32w .. 32w + 31 of the step; the waves exchange row max, row sum and
// probabilities through local memory. n_kv must be a multiple of I8_STEP.
#define FA_I8_ROWS
#if DK == 512
// Q is int8 from the pre-pass (kernel_fa_i8_qpack), each row followed by its f32 scale
#define I8_STEP 128
#define I8_Q_PRE
// row pitch of the pre-pass int8 Q
#define QP_LD (DK + 32)
#else
#define I8_STEP 64
#endif
#endif
typedef char mat_ai_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 32, CLK_COOPERATIVE_MATRIX_A_QCOM)));
typedef char mat_bi_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 32, 32, CLK_COOPERATIVE_MATRIX_B_QCOM)));
typedef int  mat_ci_t __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, 64, 32, CLK_COOPERATIVE_MATRIX_ACCUMULATOR_QCOM)));
typedef char char2048 __attribute__((ext_vector_type(2048)));
typedef int  int2048  __attribute__((ext_vector_type(2048)));
typedef union { char2048 v; uint8 u; } ai_row_t;
// local int8 Q, row = lane
#define QI_LD (DK + 8)
#endif

// Built with -cl-fast-relaxed-math (the softmax is exp-bound), which lets the compiler assume no
// infinities. The mask's -inf is therefore rewritten to the most negative finite half with integer
// ops, and the running max starts at -32768: a masked score then contributes exp(-65504 - m) == 0 even
// in a KV split with no unmasked score, whose large masked V would otherwise overflow the half P.V.
#define NEG_BIG (-32768.0f)
// local Q, row = lane. A padded pitch keeps the 64 lanes' 16-half reads on different banks; at DK = 256
// the pad would take it past 32 KB, so those rows are unpadded and their 16-half chunks rotated by lane.
#if DK == 256
#define Q_LD    DK
#define Q_AT(r, kk) ((r) * Q_LD + ((((kk) + (r)) & (DK / 16 - 1)) * 16))
#else
#define Q_LD    (DK + 8)
#define Q_AT(r, kk) ((r) * Q_LD + (kk) * 16)
#endif

#if defined(FA_KV_Q8_0) || defined(FA_KV_Q4_0)
#define FA_KV_QUANT
#endif

#if defined(FA_KV_Q8_0)
#define KV_BLK 34
// the 32 values of the block at p (2-byte aligned): first 16 in *lo, last 16 in *hi
inline void deq_blk(global const char * p, half16 * lo, half16 * hi) {
    global const ushort * u = (global const ushort *) p;
    const half d = as_half(u[0]);
    const ushort16 q = vload16(0, u + 1);
    *lo = convert_half16(as_char16(q.lo)) * d;
    *hi = convert_half16(as_char16(q.hi)) * d;
}
// values 16*hf .. 16*hf + 15 of the block at p
inline half16 deq_half(global const char * p, int hf) {
    global const ushort * u = (global const ushort *) p;
    const half d = as_half(u[0]);
    return convert_half16(as_char16(vload8(0, u + 1 + 8 * hf))) * d;
}
#elif defined(FA_KV_Q4_0)
#define KV_BLK 18
inline void deq_blk(global const char * p, half16 * lo, half16 * hi) {
    global const ushort * u = (global const ushort *) p;
    const half d = as_half(u[0]);
    const uchar16 q = as_uchar16(vload8(0, u + 1));
    *lo = (convert_half16(q & (uchar16)(15)) - (half)8) * d;
    *hi = (convert_half16(q >> (uchar16)(4)) - (half)8) * d;
}
inline half16 deq_half(global const char * p, int hf) {
    global const ushort * u = (global const ushort *) p;
    const half d = as_half(u[0]);
    const uchar16 q = as_uchar16(vload8(0, u + 1));
    return (convert_half16(hf ? q >> (uchar16)(4) : q & (uchar16)(15)) - (half)8) * d;
}
#endif

#ifdef FA_KV_QUANT
// V tile: 16 KV rows x DVW dims, two buffers so one barrier per 16 rows is enough
#define VT_LD DVW
// dequantize V rows j0 + 16*c .. + 15 into vt[c & 1]: DVW units of 16 values, unit u = row * DVW/16 + col16;
// tile columns 64n .. 64n + 63 hold V columns VCOL(n) .. (DVO 96: the second accumulator starts at 32)
#define V_TILE(c) { \
            for (int u = lane; u < DVW; u += 64) { \
                const int vr_ = u / (DVW / 16), c16 = u % (DVW / 16); \
                const int vc_ = (VCOL(c16 / 4) + (c16 % 4) * 16) / 16; \
                global const char * src = vbq + (ulong)(j0 + (c) * 16 + vr_) * nbv1 + (vc_ >> 1) * KV_BLK; \
                vstore16(deq_half(src, vc_ & 1), 0, vt[(c) & 1] + vr_ * VT_LD + c16 * 16); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); }
#define PV_LOAD_B(n, a, c) \
            mat_b_t b##n = qcom_coop_mat_load(vt[(c) & 1] + 64 * (n), CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, VT_LD);
#else
#define V_TILE(c)
#define PV_LOAD_B(n, a, c) \
            mat_b_t b##n = qcom_coop_mat_load(vr + (ulong)(c) * 16 * ldv + VCOL(n), CLK_COOPERATIVE_MATRIX_LAYOUT_ROW_MAJOR_QCOM, ldv);
#endif
#define PV_FMA(n, a, c) \
            o##n = qcom_coop_mat_mulAdd(a, b##n, o##n, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
// a chunk's B loads first, then its mulAdds
#define PV_LOAD_MULADD(a, c) { V_TILE(c) ACC_EACH(PV_LOAD_B, a, c) ACC_EACH(PV_FMA, a, c) }

#define O_INIT(n, x, y)  mat_c_t o##n = qcom_coop_mat_init(0.0);
#define O_SCALE(n, x, y) \
            u.v = __builtin_astype(o##n, half4096); \
            u.s.h0 *= ha; u.s.h1 *= ha; u.s.h2 *= ha; u.s.h3 *= ha; \
            o##n = __builtin_astype(u.v, mat_c_t);
#define O_STORE(n, x, y) \
        u.v = __builtin_astype(o##n, half4096); \
        vstore16(convert_float16(u.s.h0) * il, 0, out + VCOL(n) +  0); \
        vstore16(convert_float16(u.s.h1) * il, 0, out + VCOL(n) + 16); \
        vstore16(convert_float16(u.s.h2) * il, 0, out + VCOL(n) + 32); \
        vstore16(convert_float16(u.s.h3) * il, 0, out + VCOL(n) + 48);

// mask * slope (ALiBi; slope 1 otherwise) for 16 scores; -inf entries become -65504
inline float16 load_mask16(global const half * p, float slope) {
    const ushort16 b = vload16(0, (global const ushort *) p);
    return select(convert_float16(as_half16(b)) * slope, (float16)(-65504.0f), convert_int16(b == (ushort16)(0xFC00)));
}

kernel void kernel_fa_coopmat(
        global const char * q,    ulong offq, ulong nbq1, ulong nbq2,
        global const char * k,    ulong offk, ulong nbk1, ulong nbk2,
        global const char * v,    ulong offv, ulong nbv1, ulong nbv2,
        global const char * mask, ulong offm, ulong nbm1,
        global       char * dst_base, ulong offd,
        global       float * part_o,
        global       float * part_ml,
        int n_q, int n_kv, int n_head, int n_head_kv, float scale,
        int F_arg, int kv_per_split,
        global const char * sinks, ulong offs, int has_sinks,
        float softcap, float max_bias, float m0, float m1, int n_head_log2
#ifdef FA_QK_I8
        , global const char * k8
#endif
) {
    const int F = F_arg;
    q    += offq;
    k    += offk;
    v    += offv;
    mask += offm;
    global float * dst = (global float *)(dst_base + offd);

    const int lane   = get_local_id(0) % 64;
    const int split  = get_group_id(2);
    const int n_split = get_num_groups(2);
    const int T      = 64 / F;                       // query tokens per wave

    int h, hk;
    if (F == 1) {
        h  = get_group_id(1);
        hk = h / (n_head / n_head_kv);
    } else {
        hk = get_group_id(1);
        h  = hk * F + lane % F;
    }
#if defined(FA_I8_ROWS)
    const int  wv     = get_local_id(0) / 64;
    const int  dv0    = wv * DVW;
    const int  i      = get_group_id(0) * T + lane / F;
    local half  p_lds[64 * I8_STEP];
    local float m_lds[64 * NDV];
    local float l_lds[64 * NDV];
    // 16-value chunk c of a row's probabilities, rotated by lane to spread the rows over the banks
#define P_AT(c) ((lane * I8_STEP) + ((((c) + lane) & (I8_STEP / 16 - 1)) * 16))
#elif defined(FA_SHARED_S)
    const int  wv     = get_local_id(0) / 64;
    const int  dv0    = wv * DVW;
    const int  i      = get_group_id(0) * T + lane / F;
    local half s_lds[NDV * 64 * 64];
    // 16-half chunk c of a row, rotated by lane to spread the rows over the banks
#define S_AT(w, c) ((((w) * 64 + lane) * 64) + ((((c) + lane) & 3) * 16))
#elif NDV > 1
    const int  dv0    = (get_group_id(0) % NDV) * DVW;
    const int  i      = (get_group_id(0) / NDV) * T + lane / F;
#else
    const int  dv0    = 0;
    const int  i      = get_group_id(0) * T + lane / F;
#endif
    const bool valid  = lane < T * F && i < n_q;
    const float slope = max_bias > 0.0f ? (h < n_head_log2 ? pown(m0, h + 1) : pown(m1, 2 * (h - n_head_log2) + 1)) : 1.0f;
    const int  ic     = min(i, n_q - 1);

    global const float * qr = (global const float *)(q + (ulong)ic * nbq1 + (ulong)h * nbq2);
#ifdef I8_Q_PRE
    global const uint * q8r = (global const uint *) qr;
    const float sq = qr[DK / 4] * scale;
    global const char * k8b = k8 + (ulong)hk * n_kv * DK;
#elif defined(FA_QK_I8)
    // int8 Q in local memory; sq = row scale * attention scale
    local char q8_lds[64 * QI_LD];
    float sq;
    {
        float16 am = 0.0f;
        for (int kk = 0; kk < DR / 16; kk++) {
            am = fmax(am, fabs(vload16(0, qr + kk * 16)));
        }
        const float8 a8 = fmax(am.lo, am.hi);
        const float4 a4 = fmax(a8.lo, a8.hi);
        const float2 a2 = fmax(a4.lo, a4.hi);
        const float amax = fmax(a2.x, a2.y);
        const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
        sq = amax * scale / 127.0f;
#ifdef FA_I8_ROWS
        // each wave packs its share of the dims
        for (int kk = wv * (DR / 16 / NDV); kk < (wv + 1) * (DR / 16 / NDV); kk++) {
#else
        for (int kk = 0; kk < DR / 16; kk++) {
#endif
            vstore16(convert_char16_sat_rte(vload16(0, qr + kk * 16) * iq), 0, q8_lds + lane * QI_LD + kk * 16);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#ifdef FA_I8_ROWS
    local const uint * q8r = (local const uint *)(q8_lds + lane * QI_LD);
#endif
    global const char * k8b = k8 + (ulong)hk * n_kv * DK;
#elif DK >= 320 || (defined(FA_KV_QUANT) && DK >= 192)
    // the Q tile does not fit (40 KB and up from DK 320; at 192 and 256 it leaves no room for the V tile): read Q from global memory for every KV block
#define Q_A16(kk) convert_half16(vload16(0, qr + (kk) * 16) * scale)
#else
    // Q (pre-scaled, f16) in local memory, row = lane: keeping it as 8 A operands in registers spills
    local half q_lds[64 * Q_LD];
    for (int kk = 0; kk < DR / 16; kk++) {
        vstore16(convert_half16(vload16(0, qr + kk * 16) * scale), 0, q_lds + Q_AT(lane, kk));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#define Q_A16(kk) vload16(0, q_lds + Q_AT(lane, kk))
#endif

#ifdef FA_KV_QUANT
    global const char * kbq = k + (ulong)hk * nbk2;
    global const char * vbq = v + (ulong)hk * nbv2 + (dv0 / 32) * KV_BLK;
    local half vt[2][16 * VT_LD];
#else
    global const half * kb = (global const half *)(k + (ulong)hk * nbk2);
    global const half * vb = (global const half *)(v + (ulong)hk * nbv2) + dv0;
    const int ldk = (int)(nbk1 / 2);
    const int ldv = (int)(nbv1 / 2);
#endif
    global const half * mr = (global const half *)(mask + (ulong)ic * nbm1);

    ACC_EACH(O_INIT, _, _)
    float m = NEG_BIG;
    float l = 0.0f;

    const int j_beg = split * kv_per_split;
    const int j_end = min(n_kv, j_beg + kv_per_split);

#ifdef FA_I8_ROWS
    for (int j0 = j_beg; j0 < j_end; j0 += I8_STEP) {
        // this wave's 32 KV rows
        const int jw = j0 + wv * 32;
        global const char * k8r = k8b + (ulong)jw * DK;
        mat_ci_t si = qcom_coop_mat_init(0);
        for (int kb = 0; kb < DK / 32; kb++) {
            ai_row_t ua;
            ua.u = vload8(0, q8r + kb * 8);
            mat_bi_t mb = qcom_coop_mat_load(k8r + kb * 32, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, DK);
            si = qcom_coop_mat_mulAdd(__builtin_astype(ua.v, mat_ai_t), mb, si, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
        }
        const int2048 iv = __builtin_astype(si, int2048);
        const float16 sa = convert_float16(iv.lo.lo.lo.lo.lo.lo.lo) * sq + load_mask16(mr + jw, slope);
        const float16 sb = convert_float16(iv.lo.lo.lo.lo.lo.lo.hi) * sq + load_mask16(mr + jw + 16, slope);
        {
            const float16 mx = fmax(sa, sb);
            const float8  m8 = fmax(mx.lo, mx.hi);
            const float4  m4 = fmax(m8.lo, m8.hi);
            const float2  m2 = fmax(m4.lo, m4.hi);
            m_lds[lane * NDV + wv] = fmax(m2.x, m2.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#if NDV == 4
        const float4 mw = vload4(lane, m_lds);
        const float mnew  = fmax(m, fmax(fmax(mw.x, mw.y), fmax(mw.z, mw.w)));
#else
        const float2 mw = vload2(lane, m_lds);
        const float mnew  = fmax(m, fmax(mw.x, mw.y));
#endif
        const float alpha = exp(m - mnew);
        m = mnew;
        {
            const half16 pa = convert_half16(exp(sa - mnew));
            const half16 pb = convert_half16(exp(sb - mnew));
            vstore16(pa, 0, p_lds + P_AT(2 * wv));
            vstore16(pb, 0, p_lds + P_AT(2 * wv + 1));
            // the row sum uses the rounded probabilities, as P V does
            const float16 ps = convert_float16(pa) + convert_float16(pb);
            const float8  p8 = ps.lo + ps.hi;
            const float4  p4 = p8.lo + p8.hi;
            const float2  pp = p4.lo + p4.hi;
            l_lds[lane * NDV + wv] = pp.x + pp.y;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        {
#if NDV == 4
            const float4 lw = vload4(lane, l_lds);
            l = l * alpha + ((lw.x + lw.y) + (lw.z + lw.w));
#else
            const float2 lw = vload2(lane, l_lds);
            l = l * alpha + (lw.x + lw.y);
#endif
        }
        {
            const half ha = (half)alpha;
            c_row_t u;
            ACC_EACH(O_SCALE, _, _)
        }
        global const half * vr = vb + (ulong)j0 * ldv;
#define PV(c) { \
            a_row_t pa; \
            pa.h = vload16(0, p_lds + P_AT(c)); \
            mat_a_t a = __builtin_astype(pa.v, mat_a_t); \
            PV_LOAD_MULADD(a, c) }
        PV(0) PV(1) PV(2) PV(3)
#if I8_STEP == 128
        PV(4) PV(5) PV(6) PV(7)
#endif
#undef PV
    }
#else
    for (int j0 = j_beg; j0 < j_end; j0 += 64) {
#ifdef FA_QK_I8
        global const char * k8r = k8b + (ulong)j0 * DK;
        local const uint * q8r = (local const uint *)(q8_lds + lane * QI_LD);
        float16 s0, s1, s2, s3;
        // 32 KV rows, scaled to f32
#define QK_I8_TILE(t, sa, sb) { \
            mat_ci_t si = qcom_coop_mat_init(0); \
            for (int kb = 0; kb < DK / 32; kb++) { \
                ai_row_t ua; \
                ua.u = vload8(0, q8r + kb * 8); \
                mat_bi_t mb = qcom_coop_mat_load(k8r + (t) * 32 * DK + kb * 32, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, DK); \
                si = qcom_coop_mat_mulAdd(__builtin_astype(ua.v, mat_ai_t), mb, si, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM); \
            } \
            const int2048 iv = __builtin_astype(si, int2048); \
            sa = convert_float16(iv.lo.lo.lo.lo.lo.lo.lo) * sq; \
            sb = convert_float16(iv.lo.lo.lo.lo.lo.lo.hi) * sq; }
        QK_I8_TILE(0, s0, s1)
        QK_I8_TILE(1, s2, s3)
#undef QK_I8_TILE
        s0 += load_mask16(mr + j0 +  0, slope);
        s1 += load_mask16(mr + j0 + 16, slope);
        s2 += load_mask16(mr + j0 + 32, slope);
        s3 += load_mask16(mr + j0 + 48, slope);
#else
        mat_c_t s = qcom_coop_mat_init(0.0);
#ifdef FA_KV_QUANT
        global const char * kr = kbq + (ulong)(j0 + lane) * nbk1;
        for (int kb = 0; kb < DR / 32; kb++) {
            a_row_t qk, kv;
            half16 k0, k1;
            deq_blk(kr + kb * KV_BLK, &k0, &k1);
            qk.h = Q_A16(2 * kb);
            kv.h = k0;
            s = qcom_coop_mat_mulAdd(__builtin_astype(qk.v, mat_a_t), __builtin_astype(kv.v, mat_b_t), s, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
            qk.h = Q_A16(2 * kb + 1);
            kv.h = k1;
            s = qcom_coop_mat_mulAdd(__builtin_astype(qk.v, mat_a_t), __builtin_astype(kv.v, mat_b_t), s, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
        }
#else
#ifdef FA_SHARED_S
        for (int kk = wv * (DR / 16 / NDV); kk < (wv + 1) * (DR / 16 / NDV); kk++) {
#else
        for (int kk = 0; kk < DR / 16; kk++) {
#endif
            a_row_t qk;
            qk.h = Q_A16(kk);
            mat_a_t a = __builtin_astype(qk.v, mat_a_t);
            mat_b_t b = qcom_coop_mat_load(kb + (ulong)j0 * ldk + kk * 16, CLK_COOPERATIVE_MATRIX_LAYOUT_COLUMN_MAJOR_QCOM, ldk);
            s = qcom_coop_mat_mulAdd(a, b, s, CLK_COOPERATIVE_MATRIX_OPERAND_NONE_QCOM);
        }
#endif

        c_row_t us;
        us.v = __builtin_astype(s, half4096);
#ifdef FA_SHARED_S
        // sum the NDV partial tiles, in the same order in every wave
        vstore16(us.s.h0, 0, s_lds + S_AT(wv, 0));
        vstore16(us.s.h1, 0, s_lds + S_AT(wv, 1));
        vstore16(us.s.h2, 0, s_lds + S_AT(wv, 2));
        vstore16(us.s.h3, 0, s_lds + S_AT(wv, 3));
        barrier(CLK_LOCAL_MEM_FENCE);
        us.s.h0 = vload16(0, s_lds + S_AT(0, 0));
        us.s.h1 = vload16(0, s_lds + S_AT(0, 1));
        us.s.h2 = vload16(0, s_lds + S_AT(0, 2));
        us.s.h3 = vload16(0, s_lds + S_AT(0, 3));
        for (int w = 1; w < NDV; w++) {
            us.s.h0 += vload16(0, s_lds + S_AT(w, 0));
            us.s.h1 += vload16(0, s_lds + S_AT(w, 1));
            us.s.h2 += vload16(0, s_lds + S_AT(w, 2));
            us.s.h3 += vload16(0, s_lds + S_AT(w, 3));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        if (softcap != 0.0f) {
            us.s.h0 = convert_half16(softcap * tanh(convert_float16(us.s.h0)));
            us.s.h1 = convert_half16(softcap * tanh(convert_float16(us.s.h1)));
            us.s.h2 = convert_half16(softcap * tanh(convert_float16(us.s.h2)));
            us.s.h3 = convert_half16(softcap * tanh(convert_float16(us.s.h3)));
        }
#endif // FA_QK_I8

#ifndef FA_STREAM_P
        // prefill build: all 64 probabilities at once, then the four P.V updates
#ifndef FA_QK_I8
        float16 s0 = convert_float16(us.s.h0) + load_mask16(mr + j0 +  0, slope);
        float16 s1 = convert_float16(us.s.h1) + load_mask16(mr + j0 + 16, slope);
        float16 s2 = convert_float16(us.s.h2) + load_mask16(mr + j0 + 32, slope);
        float16 s3 = convert_float16(us.s.h3) + load_mask16(mr + j0 + 48, slope);
#endif

        float16 mx = fmax(fmax(s0, s1), fmax(s2, s3));
        float8  m8 = fmax(mx.lo, mx.hi);
        float4  m4 = fmax(m8.lo, m8.hi);
        float2  m2 = fmax(m4.lo, m4.hi);
        const float mnew  = fmax(m, fmax(m2.x, m2.y));
        const float alpha = exp(m - mnew);
        m = mnew;

        const float16 p0 = exp(s0 - mnew);
        const float16 p1 = exp(s1 - mnew);
        const float16 p2 = exp(s2 - mnew);
        const float16 p3 = exp(s3 - mnew);
        float16 ps = p0 + p1 + p2 + p3;
        float8  p8 = ps.lo + ps.hi;
        float4  p4 = p8.lo + p8.hi;
        float2  pp = p4.lo + p4.hi;
        l = l * alpha + pp.x + pp.y;

        {
            const half ha = (half)alpha;
            c_row_t u;
            ACC_EACH(O_SCALE, _, _)
        }

        // convert all four P chunks before the P.V updates (converting inside each update is 1.4x slower here)
        a_row_t pa0, pa1, pa2, pa3;
        pa0.h = convert_half16(p0);
        pa1.h = convert_half16(p1);
        pa2.h = convert_half16(p2);
        pa3.h = convert_half16(p3);
        mat_a_t a0 = __builtin_astype(pa0.v, mat_a_t);
        mat_a_t a1 = __builtin_astype(pa1.v, mat_a_t);
        mat_a_t a2 = __builtin_astype(pa2.v, mat_a_t);
        mat_a_t a3 = __builtin_astype(pa3.v, mat_a_t);

#ifndef FA_KV_QUANT
        global const half * vr = vb + (ulong)j0 * ldv;
#endif
#define PV(a, c) { PV_LOAD_MULADD(a, c) }
        PV(a0, 0)
        PV(a1, 1)
        PV(a2, 2)
        PV(a3, 3)
#undef PV
#else
        // small-batch build: row max first, then one 16-column chunk of P at a time straight into
        // its P.V update, which keeps fewer f32 temporaries live
        float16 mx = fmax(fmax(convert_float16(us.s.h0) + load_mask16(mr + j0 +  0, slope),
                               convert_float16(us.s.h1) + load_mask16(mr + j0 + 16, slope)),
                          fmax(convert_float16(us.s.h2) + load_mask16(mr + j0 + 32, slope),
                               convert_float16(us.s.h3) + load_mask16(mr + j0 + 48, slope)));
        float8  m8 = fmax(mx.lo, mx.hi);
        float4  m4 = fmax(m8.lo, m8.hi);
        float2  m2 = fmax(m4.lo, m4.hi);
        const float mnew  = fmax(m, fmax(m2.x, m2.y));
        const float alpha = exp(m - mnew);
        m = mnew;

        {
            const half ha = (half)alpha;
            c_row_t u;
            ACC_EACH(O_SCALE, _, _)
        }

        // P = exp(S - m) one chunk at a time, straight into its P.V update
#ifndef FA_KV_QUANT
        global const half * vr = vb + (ulong)j0 * ldv;
#endif
        float lsum = 0.0f;
#define PV_CHUNK(hc, c) { \
            const float16 p = exp(convert_float16(hc) + load_mask16(mr + j0 + (c) * 16, slope) - mnew); \
            const float8 p8 = p.lo + p.hi; const float4 p4 = p8.lo + p8.hi; const float2 p2 = p4.lo + p4.hi; \
            lsum += p2.x + p2.y; \
            a_row_t pa; \
            pa.h = convert_half16(p); \
            mat_a_t a = __builtin_astype(pa.v, mat_a_t); \
            PV_LOAD_MULADD(a, c) }
        PV_CHUNK(us.s.h0, 0)
        PV_CHUNK(us.s.h1, 1)
        PV_CHUNK(us.s.h2, 2)
        PV_CHUNK(us.s.h3, 3)
#undef PV_CHUNK
        l = l * alpha + lsum;
#endif
    }
#endif // FA_I8_ROWS

    // no unmasked score in the row (masked scores are -65504): write 0, like the CPU
    if (m < -32768.0f) {
        l = 0.0f;
    }
    if (valid) {
        float il = 1.0f;
        global float * out;
        if (n_split == 1) {
            il  = l > 0.0f ? 1.0f / l : 0.0f;
            if (has_sinks && l > 0.0f) {
                const float sk = ((global const float *)(sinks + offs))[h];
                const float mm = fmax(m, sk);
                const float c  = exp(m - mm);
                il = c / (l * c + exp(sk - mm));
            }
            out = dst + ((ulong)i * n_head + h) * DVO;
        } else {
            const ulong pr = ((ulong)split * n_head + h) * n_q + i;
            out = part_o + pr * DVO;
            part_ml[pr * 2 + 0] = m;
            part_ml[pr * 2 + 1] = l;
        }
        out += dv0;
        c_row_t u;
        ACC_EACH(O_STORE, _, _)
    }
}

// combine the KV splits: global (DV, n_head, n_q)
kernel void kernel_fa_coopmat_reduce(
        global const float * part_o,
        global const float * part_ml,
        global       char  * dst_base,
        ulong                offd,
        int n_q, int n_head, int n_split,
        global const char * sinks, ulong offs, int has_sinks
) {
    global float * dst = (global float *)(dst_base + offd);
    const int d = get_global_id(0);
    const int h = get_global_id(1);
    const int i = get_global_id(2);

    float M = NEG_BIG;
    for (int s = 0; s < n_split; s++) {
        M = fmax(M, part_ml[(((ulong)s * n_head + h) * n_q + i) * 2]);
    }
    float L = 0.0f, O = 0.0f;
    if (has_sinks) {
        const float sk = ((global const float *)(sinks + offs))[h];
        if (M > -32768.0f) {
            const float mm = fmax(M, sk);
            L = exp(sk - mm);
            M = mm;
        }
    }
    for (int s = 0; s < n_split; s++) {
        const ulong pr = ((ulong)s * n_head + h) * n_q + i;
        const float w  = exp(part_ml[pr * 2] - M);
        L += w * part_ml[pr * 2 + 1];
        O += w * part_o[pr * DVO + d];
    }
    dst[((ulong)i * n_head + h) * DVO + d] = L > 0.0f ? O / L : 0.0f;
}

#ifdef FA_KV_QUANT
// prefill: K or V to dense f16 [DK, ne1, heads] for the f16 build, one block of 32 per work item
kernel void kernel_fa_coopmat_deq(global const char * src, ulong off, ulong nb1, ulong nb2,
                                  int nblk0, int ne1, int n, global half * dst) {
    const int g = get_global_id(0);
    if (g >= n) {
        return;
    }
    const int b = g % nblk0;
    const int r = g / nblk0;
    half16 lo, hi;
    deq_blk(src + off + (ulong)(r / ne1) * nb2 + (ulong)(r % ne1) * nb1 + b * KV_BLK, &lo, &hi);
    vstore16(lo, 0, dst + (ulong)g * 32);
    vstore16(hi, 0, dst + (ulong)g * 32 + 16);
}
#endif

#if DK <= 128 && !defined(FA_STREAM_P) && !defined(FA_DV_SPLIT) && !defined(FA_SHARED_S) && !defined(FA_QK_I8)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
// Small-batch decode without the matrix unit (f16, q8_0 or q4_0 K/V): one 64-lane wave per (kv head, KV split)
// serves the n_q * G <= VEC_G query rows of that kv head (row i * G + g = token i, head hk * G + g). Q.K: lane = KV
// row of the 64-row tile. P.V: lanes = 4 row groups x 16 lanes of 8 output dims; the row groups are summed through
// local memory at the end. Same arguments and partial layout as kernel_fa_coopmat (F_arg = G), so
// kernel_fa_coopmat_reduce combines the splits. VEC_G 8 spills registers.
#define VEC_G 4
#define VEC_EACH(M) M(0) M(1) M(2) M(3)
// values d .. d + 7 (d % 8 == 0) of the K or V row at p, as f32
#if defined(FA_KV_Q8_0)
#define VEC_KV8(p, d) (convert_float8(as_char8(vload4(0, (global const ushort *)((p) + ((d) / 32) * KV_BLK) + 1 + ((d) % 32) / 2))) * \
                       (float) as_half(*(global const ushort *)((p) + ((d) / 32) * KV_BLK)))
#elif defined(FA_KV_Q4_0)
inline float8 vec_q4_8(global const char * b, int o) {
    const uchar8 q = as_uchar8(vload4(0, (global const ushort *) b + 1 + (o % 16) / 2));
    return (convert_float8(o >= 16 ? q >> (uchar8)(4) : q & (uchar8)(15)) - 8.0f) * (float) as_half(*(global const ushort *) b);
}
#define VEC_KV8(p, d) vec_q4_8((p) + ((d) / 32) * KV_BLK, (d) % 32)
#else
#define VEC_KV8(p, d) convert_float8(vload8(0, (global const half *)(p) + (d)))
#endif
kernel void kernel_fa_vec_dec(
        global const char * q,    ulong offq, ulong nbq1, ulong nbq2,
        global const char * k,    ulong offk, ulong nbk1, ulong nbk2,
        global const char * v,    ulong offv, ulong nbv1, ulong nbv2,
        global const char * mask, ulong offm, ulong nbm1,
        global       char * dst_base, ulong offd,
        global       float * part_o,
        global       float * part_ml,
        int n_q, int n_kv, int n_head, int n_head_kv, float scale,
        int G, int kv_per_split,
        global const char * sinks, ulong offs, int has_sinks,
        float softcap, float max_bias, float m0, float m1, int n_head_log2
) {
    q    += offq;
    k    += offk;
    v    += offv;
    mask += offm;
    global float * dst = (global float *)(dst_base + offd);

    const int lane    = get_local_id(0);
    const int hk      = get_group_id(1);
    const int split   = get_group_id(2);
    const int n_split = get_num_groups(2);
    const int rg      = lane / 16;          // P.V row group
    const int c8      = (lane % 16) * 8;    // P.V first output dim
    const int NR      = n_q * G;            // query rows, <= VEC_G

    local float q_lds[VEC_G * DR];
    local float p_lds[VEC_G * 64];
    local float o_lds[4 * VEC_G * 128];

    for (int x = lane; x < NR * DR; x += 64) {
        const int r = x / DR, d = x % DR;
        q_lds[x] = ((global const float *)(q + (ulong)(r / G) * nbq1 + (ulong)(hk * G + r % G) * nbq2))[d] * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#define VEC_DECL(g) \
    float vm##g = NEG_BIG, vl##g = 0.0f; \
    float8 vo##g = (float8)(0.0f); \
    const int h##g = hk * G + g % G; \
    const float slope##g = max_bias > 0.0f ? (h##g < n_head_log2 ? pown(m0, h##g + 1) : pown(m1, 2 * (h##g - n_head_log2) + 1)) : 1.0f;
    VEC_EACH(VEC_DECL)

    global const char * kb = k + (ulong)hk * nbk2;
    global const char * vb = v + (ulong)hk * nbv2;

    const int j_beg = split * kv_per_split;
    const int j_end = min(n_kv, j_beg + kv_per_split);

    for (int j0 = j_beg; j0 < j_end; j0 += 64) {
        const int j = j0 + lane;
        // Q.K for this lane's row, all G heads at once
#define VEC_S_DECL(g) float s##g = 0.0f;
        VEC_EACH(VEC_S_DECL)
        global const char * kr = kb + (ulong)j * nbk1;
        for (int d = 0; d < DR; d += 8) {
            const float8 kv8 = VEC_KV8(kr, d);
#define VEC_QK(g) if (g < NR) { s##g += dot(kv8.lo, vload4(0, q_lds + g * DR + d)) + dot(kv8.hi, vload4(1, q_lds + g * DR + d)); }
            VEC_EACH(VEC_QK)
        }

#define VEC_SOFTMAX(g) \
        if (g < NR) { \
            float s = s##g; \
            if (softcap != 0.0f) { s = softcap * tanh(s); } \
            const ushort mb = ((global const ushort *)(mask + (ulong)(g / G) * nbm1))[j]; \
            s += mb == 0xFC00 ? -65504.0f : (float) as_half(mb) * slope##g; \
            const float mnew  = fmax(vm##g, sub_group_reduce_max(s)); \
            const float alpha = exp(vm##g - mnew); \
            const float p     = exp(s - mnew); \
            vl##g = vl##g * alpha + sub_group_reduce_add(p); \
            vm##g = mnew; \
            vo##g *= alpha; \
            p_lds[g * 64 + lane] = p; \
        }
        VEC_EACH(VEC_SOFTMAX)
        barrier(CLK_LOCAL_MEM_FENCE);

        // P.V: this lane's 8 dims over its 16 rows
        if (c8 < DVO) {
            global const char * vr = vb + (ulong)(j0 + rg * 16) * nbv1;
            for (int r = 0; r < 16; r++) {
                const float8 vv = VEC_KV8(vr + (ulong)r * nbv1, c8);
                const int pr = rg * 16 + r;
#define VEC_PV(g) if (g < NR) { vo##g += p_lds[g * 64 + pr] * vv; }
                VEC_EACH(VEC_PV)
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // sum the 4 row groups
#define VEC_O_PUT(g) if (g < NR && c8 < DVO) { vstore8(vo##g, 0, o_lds + (rg * VEC_G + g) * 128 + c8); }
    VEC_EACH(VEC_O_PUT)
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rg != 0 || c8 >= DVO) {
        return;
    }
#define VEC_O_OUT(g) \
    if (g < NR) { \
        float8 o = vload8(0, o_lds + g * 128 + c8) + vload8(0, o_lds + (VEC_G + g) * 128 + c8) + \
                   vload8(0, o_lds + (2 * VEC_G + g) * 128 + c8) + vload8(0, o_lds + (3 * VEC_G + g) * 128 + c8); \
        const int h = h##g, i = g / G; \
        float l = vm##g < -32768.0f ? 0.0f : vl##g; \
        if (n_split == 1) { \
            float il = l > 0.0f ? 1.0f / l : 0.0f; \
            if (has_sinks && l > 0.0f) { \
                const float sk = ((global const float *)(sinks + offs))[h]; \
                const float mm = fmax(vm##g, sk); \
                const float cc = exp(vm##g - mm); \
                il = cc / (l * cc + exp(sk - mm)); \
            } \
            vstore8(o * il, 0, dst + ((ulong)i * n_head + h) * DVO + c8); \
        } else { \
            const ulong pr = ((ulong)split * n_head + h) * n_q + i; \
            vstore8(o, 0, part_o + pr * DVO + c8); \
            if (c8 == 0) { part_ml[pr * 2 + 0] = vm##g; part_ml[pr * 2 + 1] = l; } \
        } \
    }
    VEC_EACH(VEC_O_OUT)
}
#endif

#ifdef FA_QK_I8
// int8 pre-pass: kstat, qstat -> gain -> kpack, qgain.
// gain buffer per kv head: g[0..DK), then max |K / g| per 16-dim chunk.
#define FA_I8_GS (DK + 32)
#define FA_I8_NC (DK / 16)

// amax |K| per dim over one split of the KV rows
kernel void kernel_fa_i8_kstat(
        global const char * k, ulong offk, ulong nbk1, ulong nbk2,
        global float * part_k,
        int n_kv, int n_head_kv, int n_split
) {
    const int c  = get_global_id(0) % FA_I8_NC;
    const int s  = get_global_id(0) / FA_I8_NC;
    const int hk = get_global_id(1);
    if (s >= n_split) {
        return;
    }
    const int rows = (n_kv + n_split - 1) / n_split;
    const int j0   = s * rows;
    const int j1   = min(n_kv, j0 + rows);
    global const char * kp = k + offk + (ulong)hk * nbk2 + c * 32;
    half16 m = 0.0h;
    for (int j = j0; j < j1; j++) {
        m = fmax(m, fabs(vload16(0, (global const half *)(kp + (ulong)j * nbk1))));
    }
    vstore16(convert_float16(m), 0, part_k + ((ulong)(s * n_head_kv + hk) * DK) + c * 16);
}

// amax |Q| per dim over one split of the query rows
kernel void kernel_fa_i8_qstat(
        global const char * q, ulong offq, ulong nbq1, ulong nbq2,
        global float * part_q,
        int n_q, int n_head, int n_split
) {
    const int c = get_global_id(0) % FA_I8_NC;
    const int s = get_global_id(0) / FA_I8_NC;
    const int h = get_global_id(1);
    if (s >= n_split) {
        return;
    }
    const int rows = (n_q + n_split - 1) / n_split;
    const int i0   = s * rows;
    const int i1   = min(n_q, i0 + rows);
    global const char * qp = q + offq + (ulong)h * nbq2 + c * 64;
    float16 m = 0.0f;
    for (int i = i0; i < i1; i++) {
        m = fmax(m, fabs(vload16(0, (global const float *)(qp + (ulong)i * nbq1))));
    }
    vstore16(m, 0, part_q + ((ulong)(s * n_head + h) * DK) + c * 16);
}

// g for one 16-dim chunk, and the chunk's max |K / g|
kernel void kernel_fa_i8_gain(
        global const float * part_k,
        global const float * part_q,
        global float * gain,
        int n_head, int n_head_kv, int n_split_k, int n_split_q
) {
    const int c  = get_global_id(0);
    const int hk = get_global_id(1);
    if (c >= 32) {
        return;
    }
    global float * gp = gain + (ulong)hk * FA_I8_GS;
    if (c >= FA_I8_NC) {
        gp[DK + c] = 0.0f;
        return;
    }
    const int G = n_head / n_head_kv;
    float16 ak = 0.0f;
    for (int s = 0; s < n_split_k; s++) {
        ak = fmax(ak, vload16(0, part_k + ((ulong)(s * n_head_kv + hk) * DK) + c * 16));
    }
    float16 aq = 0.0f;
    for (int s = 0; s < n_split_q; s++) {
        for (int g = 0; g < G; g++) {
            aq = fmax(aq, vload16(0, part_q + ((ulong)(s * n_head + hk * G + g) * DK) + c * 16));
        }
    }
    // all-zero dim: g = 1
    const int16 ok = (ak > 0.0f) & (aq > 0.0f);
    const float16 gv = select((float16)(1.0f), sqrt(ak / select((float16)(1.0f), aq, ok)), ok);
    vstore16(gv, 0, gp + c * 16);
    const float16 r  = ak / gv;
    const float8  r8 = fmax(r.lo, r.hi);
    const float4  r4 = fmax(r8.lo, r8.hi);
    const float2  r2 = fmax(r4.lo, r4.hi);
    gp[DK + c] = fmax(r2.x, r2.y);
}

// K scale of a kv head
inline float fa_i8_ks(global const float * gp) {
    const float16 m  = fmax(vload16(0, gp + DK), vload16(0, gp + DK + 16));
    const float8  m8 = fmax(m.lo, m.hi);
    const float4  m4 = fmax(m8.lo, m8.hi);
    const float2  m2 = fmax(m4.lo, m4.hi);
    return fmax(m2.x, m2.y) / 127.0f;
}

// K8 = round(K / g / ks)
kernel void kernel_fa_i8_kpack(
        global const char * k, ulong offk, ulong nbk1, ulong nbk2,
        global const float * gain,
        global char * k8,
        int n_kv
) {
    const int c  = get_global_id(0) % FA_I8_NC;
    const int j  = get_global_id(0) / FA_I8_NC;
    const int hk = get_global_id(1);
    if (j >= n_kv) {
        return;
    }
    global const float * gp = gain + (ulong)hk * FA_I8_GS;
    const float ks = fa_i8_ks(gp);
    const float16 ig = (ks > 0.0f ? 1.0f / ks : 0.0f) / vload16(0, gp + c * 16);
    const float16 kv = convert_float16(vload16(0, (global const half *)(k + offk + (ulong)hk * nbk2 + (ulong)j * nbk1) + c * 16));
    vstore16(convert_char16_sat_rte(kv * ig), 0, k8 + ((ulong)hk * n_kv + j) * DK + c * 16);
}

// QG = Q * g * ks, contiguous [DK, n_q, n_head]
kernel void kernel_fa_i8_qgain(
        global const char * q, ulong offq, ulong nbq1, ulong nbq2,
        global const float * gain,
        global float * qg,
        int n_q, int n_head, int n_head_kv
) {
    const int c = get_global_id(0) % FA_I8_NC;
    const int i = get_global_id(0) / FA_I8_NC;
    const int h = get_global_id(1);
    if (i >= n_q) {
        return;
    }
    global const float * gp = gain + (ulong)(h / (n_head / n_head_kv)) * FA_I8_GS;
    global const float * qr = (global const float *)(q + offq + (ulong)h * nbq2 + (ulong)i * nbq1);
    vstore16(vload16(c, qr) * (vload16(c, gp) * fa_i8_ks(gp)), c, qg + ((ulong)h * n_q + i) * DK);
}

#ifdef I8_Q_PRE
// Q8 = round(Q * g * ks / row scale): rows of DK int8 followed by the f32 scale, pitch QP_LD.
// One work item per 16-dim chunk, two rows per work group; the row max goes through local memory.
kernel void kernel_fa_i8_qpack(
        global const char * q, ulong offq, ulong nbq1, ulong nbq2,
        global const float * gain,
        global char * q8,
        int n_q, int n_head, int n_head_kv
) {
    const int c   = get_global_id(0) % FA_I8_NC;
    const int i   = get_global_id(0) / FA_I8_NC;
    const int h   = get_global_id(1);
    const int lid = get_local_id(0);
    local float cm[64];
    global const float * gp = gain + (ulong)(h / (n_head / n_head_kv)) * FA_I8_GS;
    global const float * qr = (global const float *)(q + offq + (ulong)h * nbq2 + (ulong)min(i, n_q - 1) * nbq1);
    const float16 x  = vload16(c, qr) * vload16(c, gp);
    const float16 ax = fabs(x);
    const float8  x8 = fmax(ax.lo, ax.hi);
    const float4  x4 = fmax(x8.lo, x8.hi);
    const float2  x2 = fmax(x4.lo, x4.hi);
    cm[lid] = fmax(x2.x, x2.y);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i >= n_q) {
        return;
    }
    const float16 am = fmax(vload16(0, cm + (lid & ~31)), vload16(1, cm + (lid & ~31)));
    const float8  a8 = fmax(am.lo, am.hi);
    const float4  a4 = fmax(a8.lo, a8.hi);
    const float2  a2 = fmax(a4.lo, a4.hi);
    const float amax = fmax(a2.x, a2.y);
    global char * dp = q8 + ((ulong)h * n_q + i) * QP_LD;
    vstore16(convert_char16_sat_rte(x * (amax > 0.0f ? 127.0f / amax : 0.0f)), c, dp);
    if (c == 0) {
        *(global float *)(dp + DK) = amax * fa_i8_ks(gp) / 127.0f;
    }
}
#endif
#endif // FA_QK_I8

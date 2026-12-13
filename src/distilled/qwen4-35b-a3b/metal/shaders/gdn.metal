// Gated DeltaNet fused kernels for Qwen4-35B-A3B
// Differences vs Qwen3.5:
//   - buf_ba order is [beta (0..31), alpha (32..63)]
//   - gated output norm uses sigmoid(z), not silu(z)
//   - optional per-token FP16 rollback snapshot write for O(1) speculative rollback

// Decode Megakernel (T <= 4):
// Grid: (32, 1, 1) -> 1 TG per V-head (h_v = 0..31, h_k = h_v % 16)
// Threads: (128, 1, 1) -> 4 simdgroups, 1 thread per head_dim (d = 0..127)
kernel void kernel_gdn_decode_fused(
        constant q4m_kargs_gdn & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device       char      * state_buf [[buffer(2)]],
        device const float     * buf_qkvz  [[buffer(3)]],
        device const float     * buf_ba    [[buffer(4)]],
        device       float     * dst_out   [[buffer(5)]],
        uint  h_v   [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_k = h_v & 15u;

    device const float * conv_w   = (device const float *) (trunk_buf + args.conv_w_off);
    device const float * ssm_a    = (device const float *) (trunk_buf + args.ssm_a_off);
    device const float * ssm_dt   = (device const float *) (trunk_buf + args.ssm_dt_off);
    device const float * ssm_norm = (device const float *) (trunk_buf + args.ssm_norm_off);

    device const float * conv_st = (device const float *) (state_buf + args.conv_st_off);
    device       half  * ssm_st  = (device       half  *) (state_buf + args.ssm_st_off) + (ulong) h_v * 128u * 128u;

    const uint ch_q = h_k * 128u + tid;
    const uint ch_k = 2048u + h_k * 128u + tid;
    const uint ch_v = 4096u + h_v * 128u + tid;

    float qh0 = conv_st[0u * 8192u + ch_q];
    float qh1 = conv_st[1u * 8192u + ch_q];
    float qh2 = conv_st[2u * 8192u + ch_q];

    float kh0 = conv_st[0u * 8192u + ch_k];
    float kh1 = conv_st[1u * 8192u + ch_k];
    float kh2 = conv_st[2u * 8192u + ch_k];

    float vh0 = conv_st[0u * 8192u + ch_v];
    float vh1 = conv_st[1u * 8192u + ch_v];
    float vh2 = conv_st[2u * 8192u + ch_v];

    const float4 qw = ((device const float4 *) conv_w)[ch_q];
    const float4 kw = ((device const float4 *) conv_w)[ch_k];
    const float4 vw = ((device const float4 *) conv_w)[ch_v];

    const float a_val  = ssm_a[h_v];
    const float dt_val = ssm_dt[h_v];
    const float nw_val = ssm_norm[tid];

    constexpr ulong ssm_layer_elems = 32ul * 128ul * 128ul;

    // Register-resident T-loop for all non-prefill decode/verify batches (T <= Q4M_GDN_SNAP_SLOTS = 4):
    // reads & writes 30 MB ssm_st ONCE instead of T times (8 KB TG SRAM)
    const uint T = min(args.n_tokens, Q4M_GDN_SNAP_SLOTS);
    threadgroup float sq_all[Q4M_GDN_SNAP_SLOTS * 128];
    threadgroup float sk_all[Q4M_GDN_SNAP_SLOTS * 128];
    threadgroup float sv_all[Q4M_GDN_SNAP_SLOTS * 128];
    threadgroup float sy_all[Q4M_GDN_SNAP_SLOTS * 128];
    threadgroup float sg_tmp[4];

    float beta_all[Q4M_GDN_SNAP_SLOTS];
    float g_exp_all[Q4M_GDN_SNAP_SLOTS];

    // Phase 1: Conv1d + SiLU + L2-norm(Q, K) + beta/g_exp for all T tokens
    for (uint t = 0; t < T; ++t) {
        device const float * qkvz_t = buf_qkvz + (ulong) t * Q4M_GDN_QKVZ_DIM;
        device const float * ba_t   = buf_ba   + (ulong) t * Q4M_GDN_BA_DIM;

        const float q_in = qkvz_t[ch_q];
        const float k_in = qkvz_t[ch_k];
        const float v_in = qkvz_t[ch_v];

        const float qc = q4m_silu(qw.x * qh0 + qw.y * qh1 + qw.z * qh2 + qw.w * q_in);
        const float kc = q4m_silu(kw.x * kh0 + kw.y * kh1 + kw.z * kh2 + kw.w * k_in);
        const float vc = q4m_silu(vw.x * vh0 + vw.y * vh1 + vw.z * vh2 + vw.w * v_in);

        qh0 = qh1; qh1 = qh2; qh2 = q_in;
        kh0 = kh1; kh1 = kh2; kh2 = k_in;
        vh0 = vh1; vh1 = vh2; vh2 = v_in;

        const float q_inv = rsqrt(tg_sum4(qc * qc, sg_tmp, sg_id, lane) + args.eps);
        sq_all[t * 128u + tid] = qc * q_inv;
        const float k_inv = rsqrt(tg_sum4(kc * kc, sg_tmp, sg_id, lane) + args.eps);
        sk_all[t * 128u + tid] = kc * k_inv;
        sv_all[t * 128u + tid] = vc;

        beta_all[t]  = q4m_sigmoid(ba_t[h_v]);
        g_exp_all[t] = exp(q4m_softplus(ba_t[32u + h_v] + dt_val) * a_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Load each ssm_st row ONCE into registers, step through all T tokens, write ONCE
    for (uint r = 0; r < 32u; ++r) {
        const uint row_v = sg_id * 32u + r;
        device half4 * s_row = (device half4 *) (ssm_st + row_v * 128u);
        float4 s4 = float4(s_row[lane]);
        half4 h4 = half4(0.0h);

        for (uint t = 0; t < T; ++t) {
            const float4 q4 = ((threadgroup const float4 *) (sq_all + t * 128u))[lane];
            const float4 k4 = ((threadgroup const float4 *) (sk_all + t * 128u))[lane];

            s4 *= g_exp_all[t];
            const float s_k = simd_sum(dot(s4, k4));
            const float d   = (sv_all[t * 128u + row_v] - s_k) * beta_all[t];
            s4 += k4 * d;

            const float y = simd_sum(dot(s4, q4)) * Q4M_GDN_SCALE;
            if (lane == 0u) {
                sy_all[t * 128u + row_v] = y;
            }

            h4 = half4(clamp(s4, -65504.0f, 65504.0f));
            if (args.snap_enable != 0u) {
                const uint slot = (args.snap_ring_idx + t) % Q4M_GDN_SNAP_SLOTS;
                device half * snap_st = (device half *) (state_buf + args.snap_st_off)
                    + (ulong) slot * ssm_layer_elems + (ulong) h_v * 128u * 128u;
                ((device half4 *) (snap_st + row_v * 128u))[lane] = h4;
            }
            // Match FP16 state rounding between steps for bit-exact parity with T=1 and rollback
            s4 = float4(h4);
        }
        s_row[lane] = h4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Output RMSNorm + sigmoid(z) gate for all T tokens
    for (uint t = 0; t < T; ++t) {
        device const float * qkvz_t = buf_qkvz + (ulong) t * Q4M_GDN_QKVZ_DIM;
        const float y_val = sy_all[t * 128u + tid];
        const float y_inv = rsqrt(tg_sum4(y_val * y_val, sg_tmp, sg_id, lane) / 128.0f + args.eps);
        const float z_val = qkvz_t[8192u + h_v * 128u + tid];
        dst_out[(ulong) t * Q4M_GDN_D_INNER + h_v * 128u + tid] = (y_val * y_inv * nw_val) * q4m_sigmoid(z_val);
    }
}

// Prefill Step 1a: Parallel-T Conv1d(k=4) + SiLU + L2-norm(Q,K) + beta/g gates
// Grid: (64, T, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_conv_l2(
        constant q4m_kargs_gdn & args         [[buffer(0)]],
        device const char      * trunk_buf    [[buffer(1)]],
        device const char      * state_buf    [[buffer(2)]],
        device const float     * buf_qkvz     [[buffer(3)]],
        device       float     * buf_ba       [[buffer(4)]],
        device       float     * buf_gdn_conv [[buffer(5)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint head_id = tgpig.x;
    const uint t       = tgpig.y;
    if (t >= args.n_tokens) return;

    const uint ch = head_id * 128u + tid;
    device const float * conv_w  = (device const float *) (trunk_buf + args.conv_w_off);
    device const float * conv_st = (device const float *) (state_buf + args.conv_st_off);
    const float4 w = ((device const float4 *) conv_w)[ch];

    const float x3 = buf_qkvz[(ulong) t * Q4M_GDN_QKVZ_DIM + ch];
    const float x2 = (t >= 1u) ? buf_qkvz[(ulong) (t - 1u) * Q4M_GDN_QKVZ_DIM + ch] : conv_st[2u * 8192u + ch];
    const float x1 = (t >= 2u) ? buf_qkvz[(ulong) (t - 2u) * Q4M_GDN_QKVZ_DIM + ch] : conv_st[(1u + t) * 8192u + ch];
    const float x0 = (t >= 3u) ? buf_qkvz[(ulong) (t - 3u) * Q4M_GDN_QKVZ_DIM + ch] : conv_st[(0u + t) * 8192u + ch];

    float c = q4m_silu(w.x * x0 + w.y * x1 + w.z * x2 + w.w * x3);

    if (head_id < 32u) {
        threadgroup float sg_tmp[4];
        c *= rsqrt(tg_sum4(c * c, sg_tmp, sg_id, lane) + args.eps);
    }

    buf_gdn_conv[(ulong) t * Q4M_GDN_CONV_CH + ch] = c;

    if (head_id == 0u && tid < 32u) {
        const float a_val  = ((device const float *) (trunk_buf + args.ssm_a_off))[tid];
        const float dt_val = ((device const float *) (trunk_buf + args.ssm_dt_off))[tid];
        device float * ba_t = buf_ba + (ulong) t * Q4M_GDN_BA_DIM;
        // in-place: [0..31] = beta_sigmoid, [32..63] = g (log decay)
        ba_t[tid]       = q4m_sigmoid(ba_t[tid]);
        ba_t[32u + tid] = q4m_softplus(ba_t[32u + tid] + dt_val) * a_val;
    }
}

// Save final 3 taps into conv_state for both decode (T < 3) and prefill (T >= 3).
// When snap_enable != 0, also writes per-token 3-tap conv_state snapshots for O(1) rollback.
// Grid: (64, 1, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_conv_state_save(
        constant q4m_kargs_gdn & args      [[buffer(0)]],
        device       char      * state_buf [[buffer(1)]],
        device const float     * buf_qkvz  [[buffer(2)]],
        uint head_id [[threadgroup_position_in_grid]],
        uint tid     [[thread_index_in_threadgroup]]) {
    const uint ch = head_id * 128u + tid;
    const uint T  = args.n_tokens;
    device float * conv_st = (device float *) (state_buf + args.conv_st_off);

    if (args.snap_enable != 0u) {
        const float h1 = conv_st[1u * 8192u + ch];
        const float h2 = conv_st[2u * 8192u + ch];
        for (uint t = 0; t < T; ++t) {
            const uint slot = (args.snap_ring_idx + t) % Q4M_GDN_SNAP_SLOTS;
            device float * snap = (device float *) (state_buf + args.conv_snap_off)
                                + (ulong) slot * 3ul * 8192ul;
            const uint n_new = t + 1u;
            const float v0 = (n_new >= 3u) ? buf_qkvz[(ulong) (n_new - 3u) * Q4M_GDN_QKVZ_DIM + ch] : ((n_new == 2u) ? h2 : h1);
            const float v1 = (n_new >= 2u) ? buf_qkvz[(ulong) (n_new - 2u) * Q4M_GDN_QKVZ_DIM + ch] : h2;
            const float v2 = buf_qkvz[(ulong) (n_new - 1u) * Q4M_GDN_QKVZ_DIM + ch];
            snap[0u * 8192u + ch] = v0;
            snap[1u * 8192u + ch] = v1;
            snap[2u * 8192u + ch] = v2;
        }
    }

    if (T < 3u) {
        for (uint h = 0; h < 3u - T; ++h) {
            conv_st[h * 8192u + ch] = conv_st[(h + T) * 8192u + ch];
        }
        for (uint h = 3u - T; h < 3u; ++h) {
            conv_st[h * 8192u + ch] = buf_qkvz[(ulong) (T - 3u + h) * Q4M_GDN_QKVZ_DIM + ch];
        }
        return;
    }
    conv_st[0u * 8192u + ch] = buf_qkvz[(ulong) (T - 3u) * Q4M_GDN_QKVZ_DIM + ch];
    conv_st[1u * 8192u + ch] = buf_qkvz[(ulong) (T - 2u) * Q4M_GDN_QKVZ_DIM + ch];
    conv_st[2u * 8192u + ch] = buf_qkvz[(ulong) (T - 1u) * Q4M_GDN_QKVZ_DIM + ch];
}

// Chunked WY layout inside buf_gdn_wy (C = 32, max_chunks = Q4M_MAX_UBATCH/32, H_v = 32, D = 128):
//   W_chunk, U_chunk, K_tilde, Q_gamma : [32][Q4M_MAX_UBATCH][128] half each
//   M_chunk                            : [32][max_chunks][32][32] half
//   Gamma_end                          : [32][max_chunks] float
constant uint  Q4M_WY_MAX_CHUNKS  = Q4M_MAX_UBATCH / 32u;
constant ulong Q4M_WY_PLANE_BYTES = (ulong) Q4M_GDN_V_HEADS * Q4M_MAX_UBATCH * Q4M_GDN_HEAD_DIM * 2ul;
constant ulong Q4M_WY_OFF_W       = 0ul;
constant ulong Q4M_WY_OFF_U       = 1ul * Q4M_WY_PLANE_BYTES;
constant ulong Q4M_WY_OFF_K       = 2ul * Q4M_WY_PLANE_BYTES;
constant ulong Q4M_WY_OFF_Q       = 3ul * Q4M_WY_PLANE_BYTES;
constant ulong Q4M_WY_OFF_M       = 4ul * Q4M_WY_PLANE_BYTES;
constant ulong Q4M_WY_OFF_G       = Q4M_WY_OFF_M + (ulong) Q4M_GDN_V_HEADS * Q4M_WY_MAX_CHUNKS * 1024ul * 2ul;

union q4m_wy_shared {
    float4 align_f4[512];
    half   h[32 * 128];
    float  f[2048];
};

// Prefill Step 2a: Chunked WY Prep (C=32) using Metal 4 matmul2d
// Grid: (32, n_chunks, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_wy_prep(
        constant q4m_kargs_gdn & args         [[buffer(0)]],
        device const float     * buf_gdn_conv [[buffer(1)]],
        device const float     * buf_ba       [[buffer(2)]],
        device       char      * buf_wy       [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_v = tgpig.x;
    const uint h_k = h_v & 15u;
    const uint c   = tgpig.y;
    const uint t0  = c * 32u;
    if (t0 >= args.n_tokens) return;
    const uint len = min(32u, args.n_tokens - t0);

    threadgroup q4m_wy_shared s_shared;
    threadgroup half  * s_buf = s_shared.h;
    threadgroup half  s_mat[32 * 32];
    threadgroup float s_gamma[32];
    threadgroup float s_beta[32];

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            if (i < len) {
                device const float * ba_i = buf_ba + (ulong) (t0 + i) * Q4M_GDN_BA_DIM;
                acc += ba_i[32u + h_v]; // g
                s_gamma[i] = acc;
                s_beta[i]  = ba_i[h_v]; // beta
            } else {
                s_gamma[i] = acc;
                s_beta[i]  = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = s_gamma[len - 1u];
    const ulong chunk_off = ((ulong) h_v * Q4M_MAX_UBATCH + t0) * 128u;
    device half * W_dst = (device half *) (buf_wy + Q4M_WY_OFF_W) + chunk_off;
    device half * U_dst = (device half *) (buf_wy + Q4M_WY_OFF_U) + chunk_off;
    device half * K_dst = (device half *) (buf_wy + Q4M_WY_OFF_K) + chunk_off;
    device half * Q_dst = (device half *) (buf_wy + Q4M_WY_OFF_Q) + chunk_off;
    device half * M_dst = (device half *) (buf_wy + Q4M_WY_OFF_M) + ((ulong) h_v * Q4M_WY_MAX_CHUNKS + c) * 1024u;

    const uint d = tid;
    for (uint i = 0; i < 32u; ++i) {
        if (i < len) {
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q4M_GDN_CONV_CH;
            const float qv = conv_i[h_k * 128u + d];
            const float kv = conv_i[2048u + h_k * 128u + d];
            const float gi = s_gamma[i];
            s_buf[i * 128u + d] = half(kv);
            K_dst[i * 128u + d] = half(exp(g_end - gi) * kv);
            U_dst[i * 128u + d] = half(qv);
            Q_dst[i * 128u + d] = half(exp(gi) * qv * Q4M_GDN_SCALE);
        } else {
            s_buf[i * 128u + d] = 0.0h;
            K_dst[i * 128u + d] = 0.0h;
            U_dst[i * 128u + d] = 0.0h;
            Q_dst[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    auto tBuf  = tensor(s_shared.h, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto tQraw = tensor(U_dst, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto tMat  = tensor(s_mat, dextents<int32_t, 2>(32,  32), array<int, 2>({1, 32}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 32, 128, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_gram;

    auto cKK  = mm_gram.get_destination_cooperative_tensor<decltype(tBuf),  decltype(tBuf), float>();
    auto cQK  = mm_gram.get_destination_cooperative_tensor<decltype(tQraw), decltype(tBuf), float>();
    auto cTmp = mm_gram.get_destination_cooperative_tensor<decltype(tBuf),  decltype(tBuf), half>();

    mm_gram.run(tBuf,  tBuf, cKK);
    mm_gram.run(tQraw, tBuf, cQK);

    for (uint k = 0; k < cQK.get_capacity(); ++k) cTmp[k] = half(cQK[k]);
    cTmp.store(tMat);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint i = idx >> 5;
        const uint j = idx & 31u;
        if (i < len && j <= i) {
            M_dst[idx] = half(exp(s_gamma[i] - s_gamma[j]) * float(s_mat[idx]) * Q4M_GDN_SCALE);
        } else {
            M_dst[idx] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < cKK.get_capacity(); ++k) cTmp[k] = half(cKK[k]);
    cTmp.store(tMat);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * s_A = s_shared.f;
    threadgroup float * s_T = s_shared.f + 1024u;

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint i = idx >> 5;
        const uint j = idx & 31u;
        if (i < len && j < i) {
            s_A[idx] = s_beta[i] * exp(s_gamma[i] - s_gamma[j]) * float(s_mat[idx]);
        } else {
            s_A[idx] = (i == j) ? 1.0f : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const uint j = lane;
        for (uint i = 0; i < j; ++i) {
            s_T[i * 32u + j] = 0.0f;
        }
        s_T[j * 32u + j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float sum = 0.0f;
            for (uint m = j; m < i; ++m) {
                sum += s_A[i * 32u + m] * s_T[m * 32u + j];
            }
            s_T[i * 32u + j] = -sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        s_mat[idx] = half(clamp(s_T[idx], -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 128, 32, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_tu;

    auto cOut  = mm_tu.get_destination_cooperative_tensor<decltype(tMat), decltype(tBuf), float>();
    auto cOutH = mm_tu.get_destination_cooperative_tensor<decltype(tMat), decltype(tBuf), half>();

    for (uint i = 0; i < 32u; ++i) {
        if (i < len) {
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q4M_GDN_CONV_CH;
            s_buf[i * 128u + d] = half(s_beta[i] * exp(s_gamma[i]) * conv_i[2048u + h_k * 128u + d]);
        } else {
            s_buf[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm_tu.run(tMat, tBuf, cOut);
    for (uint k = 0; k < cOut.get_capacity(); ++k) cOutH[k] = half(clamp(cOut[k], -65504.0f, 65504.0f));
    auto tWdst = tensor(W_dst, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    cOutH.store(tWdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 32u; ++i) {
        if (i < len) {
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q4M_GDN_CONV_CH;
            s_buf[i * 128u + d] = half(s_beta[i] * conv_i[4096u + h_v * 128u + d]);
        } else {
            s_buf[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm_tu.run(tMat, tBuf, cOut);
    for (uint k = 0; k < cOut.get_capacity(); ++k) cOutH[k] = half(clamp(cOut[k], -65504.0f, 65504.0f));
    auto tUdst = tensor(U_dst, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    cOutH.store(tUdst);

    if (tid == 0u) {
        ((device float *) (buf_wy + Q4M_WY_OFF_G))[(ulong) h_v * Q4M_WY_MAX_CHUNKS + c] = exp(g_end);
    }
}

// Prefill Step 2b: Chunked WY Inter-Chunk Recurrence via Metal 4 matmul2d
// Grid: (32, 4, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_wy_rec(
        constant q4m_kargs_gdn & args      [[buffer(0)]],
        device       char      * state_buf [[buffer(1)]],
        device const char      * buf_wy    [[buffer(2)]],
        device       float     * dst_out   [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    const uint h_v      = tgpig.x;
    const uint row_base = tgpig.y * 32u;
    const uint n_chunks = (args.n_tokens + 31u) / 32u;

    threadgroup half s_S[32 * 128];
    threadgroup half s_D[32 * 32];

    device half * ssm_st = (device half *) (state_buf + args.ssm_st_off) +
                           (ulong) h_v * 128u * 128u + (ulong) row_base * 128u;
    device half * W_head = (device half *) (buf_wy + Q4M_WY_OFF_W) + (ulong) h_v * Q4M_MAX_UBATCH * 128u;
    device half * U_head = (device half *) (buf_wy + Q4M_WY_OFF_U) + (ulong) h_v * Q4M_MAX_UBATCH * 128u;
    device half * K_head = (device half *) (buf_wy + Q4M_WY_OFF_K) + (ulong) h_v * Q4M_MAX_UBATCH * 128u;
    device half * Q_head = (device half *) (buf_wy + Q4M_WY_OFF_Q) + (ulong) h_v * Q4M_MAX_UBATCH * 128u;
    device half * M_head = (device half *) (buf_wy + Q4M_WY_OFF_M) + (ulong) h_v * Q4M_WY_MAX_CHUNKS * 1024u;
    device const float * G_head = (device const float *) (buf_wy + Q4M_WY_OFF_G) + (ulong) h_v * Q4M_WY_MAX_CHUNKS;

    auto tS_dev = tensor(ssm_st, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto tS_tg  = tensor(s_S,    dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto tD_tg  = tensor(s_D,    dextents<int32_t, 2>(32,  32), array<int, 2>({1, 32}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 32, 128, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_ws;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 32, 128, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_qs;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 32, 32, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_md;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 128, 32, true, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_dk;

    auto tK_proto = tensor(K_head, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    auto cS  = mm_dk.get_destination_cooperative_tensor<decltype(tD_tg), decltype(tK_proto), float>();
    auto cSh = mm_dk.get_destination_cooperative_tensor<decltype(tD_tg), decltype(tK_proto), half>();
    cSh.load(tS_dev);
    for (uint k = 0; k < cS.get_capacity(); ++k) {
        cS[k] = float(cSh[k]);
    }

    for (uint c = 0; c < n_chunks; ++c) {
        const uint t0  = c * 32u;
        const uint len = min(32u, args.n_tokens - t0);
        const float g_decay = G_head[c];

        for (uint k = 0; k < cS.get_capacity(); ++k) {
            cSh[k] = half(clamp(cS[k], -65504.0f, 65504.0f));
        }
        cSh.store(tS_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor(W_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        auto tU = tensor(U_head + (ulong) t0 * 128u + row_base, dextents<int32_t, 2>(32, 32), array<int, 2>({1, 128}));
        auto tK = tensor(K_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        auto tQ = tensor(Q_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        auto tM = tensor(M_head + (ulong) c * 1024u, dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));

        auto cWS = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tS_tg), float>();
        auto cUh = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tS_tg), half>();
        auto cDh = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tS_tg), half>();
        mm_ws.run(tW, tS_tg, cWS);
        cUh.load(tU);
        for (uint k = 0; k < cWS.get_capacity(); ++k) {
            cDh[k] = half(clamp(float(cUh[k]) - cWS[k], -65504.0f, 65504.0f));
        }
        cDh.store(tD_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO = mm_md.get_destination_cooperative_tensor<decltype(tM), decltype(tD_tg), float>();
        mm_md.run(tM, tD_tg, cO);
        mm_qs.run(tQ, tS_tg, cO);

        device float * o_dst = dst_out + (ulong) t0 * Q4M_GDN_D_INNER + h_v * 128u + row_base;
        auto tO = tensor(o_dst, dextents<int32_t, 2>(32, int(len)), array<int, 2>({1, int(Q4M_GDN_D_INNER)}));
        cO.store(tO);

        for (uint k = 0; k < cS.get_capacity(); ++k) {
            cS[k] *= g_decay;
        }
        mm_dk.run(tD_tg, tK, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0; k < cS.get_capacity(); ++k) {
        cSh[k] = half(clamp(cS[k], -65504.0f, 65504.0f));
    }
    cSh.store(tS_dev);
}

// Prefill Step 2c: Gated RMSNorm with sigmoid(z) -> FP16 output for GEMM ssm_out
// Grid: (32, T, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_gated_norm(
        constant q4m_kargs_gdn & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device const float     * buf_qkvz  [[buffer(2)]],
        device const float     * src_y     [[buffer(3)]],
        device       half      * dst_out_h [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_v = tgpig.x;
    const uint t   = tgpig.y;
    if (t >= args.n_tokens) return;

    const float y_val = src_y[(ulong) t * Q4M_GDN_D_INNER + h_v * 128u + tid];
    threadgroup float sg_tmp[4];
    const float y_inv = rsqrt(tg_sum4(y_val * y_val, sg_tmp, sg_id, lane) / 128.0f + args.eps);
    const float nw    = ((device const float *) (trunk_buf + args.ssm_norm_off))[tid];
    const float z_val = buf_qkvz[(ulong) t * Q4M_GDN_QKVZ_DIM + 8192u + h_v * 128u + tid];
    // qwen4exp uses sigmoid(z)
    dst_out_h[(ulong) t * Q4M_GDN_D_INNER + h_v * 128u + tid] = half((y_val * y_inv * nw) * q4m_sigmoid(z_val));
}

// Fallback recurrence for small prefill (T < 16): direct recurrence + sigmoid(z) gated norm -> FP16
// Grid: (32, 1, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_rec_norm(
        constant q4m_kargs_gdn & args         [[buffer(0)]],
        device const char      * trunk_buf    [[buffer(1)]],
        device       char      * state_buf    [[buffer(2)]],
        device const float     * buf_gdn_conv [[buffer(3)]],
        device const float     * buf_ba       [[buffer(4)]],
        device const float     * buf_qkvz     [[buffer(5)]],
        device       half      * dst_out_h    [[buffer(6)]],
        uint  h_v   [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_k = h_v & 15u;
    device const float * ssm_norm = (device const float *) (trunk_buf + args.ssm_norm_off);
    device half * ssm_st = (device half *) (state_buf + args.ssm_st_off) + (ulong) h_v * 128u * 128u;
    const float nw_val = ssm_norm[tid];

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sv[128];
    threadgroup float sy[128];
    threadgroup float sg_tmp[4];

    for (uint t = 0; t < args.n_tokens; ++t) {
        device const float * conv_t = buf_gdn_conv + (ulong) t * Q4M_GDN_CONV_CH;
        device const float * ba_t   = buf_ba       + (ulong) t * Q4M_GDN_BA_DIM;

        sq[tid] = conv_t[h_k * 128u + tid];
        sk[tid] = conv_t[2048u + h_k * 128u + tid];
        sv[tid] = conv_t[4096u + h_v * 128u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta  = ba_t[h_v];
        const float g_exp = exp(ba_t[32u + h_v]);

        const float4 q4 = ((threadgroup const float4 *) sq)[lane];
        const float4 k4 = ((threadgroup const float4 *) sk)[lane];

        for (uint r = 0; r < 32u; ++r) {
            const uint row_v = sg_id * 32u + r;
            device half4 * s_row = (device half4 *) (ssm_st + row_v * 128u);

            float4 s4 = float4(s_row[lane]) * g_exp;
            const float s_k = simd_sum(dot(s4, k4));
            const float d   = (sv[row_v] - s_k) * beta;
            s4 += k4 * d;
            s_row[lane] = half4(clamp(s4, -65504.0f, 65504.0f));

            const float y = simd_sum(dot(s4, q4)) * Q4M_GDN_SCALE;
            if (lane == 0u) sy[row_v] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float y_val = sy[tid];
        const float y_inv = rsqrt(tg_sum4(y_val * y_val, sg_tmp, sg_id, lane) / 128.0f + args.eps);
        const float z_val = buf_qkvz[(ulong) t * Q4M_GDN_QKVZ_DIM + 8192u + h_v * 128u + tid];
        dst_out_h[(ulong) t * Q4M_GDN_D_INNER + h_v * 128u + tid] = half((y_val * y_inv * nw_val) * q4m_sigmoid(z_val));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

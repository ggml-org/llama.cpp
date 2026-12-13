// Gated DeltaNet fused kernels (Decode megakernel + Prefill Chunked WY / fallback recurrence)

// Decode Megakernel (T <= 4):
// Grid: (32, 1, 1) -> 1 TG per V-head (h_v = 0..31, h_k = h_v % 16)
// Threads: (128, 1, 1) -> 4 simdgroups, 1 thread per head_dim (d = 0..127)
// conv_state writeback is performed by kernel_gdn_conv_state_save after a barrier (avoids cross-TG WAR race).
kernel void kernel_gdn_decode_fused(
        constant q35m_kargs_gdn & args       [[buffer(0)]],
        device const char       * layers_buf [[buffer(1)]],
        device       char       * state_buf  [[buffer(2)]],
        device const float      * buf_qkvz   [[buffer(3)]],
        device const float      * buf_ab     [[buffer(4)]],
        device       float      * dst_out    [[buffer(5)]],
        uint  h_v   [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_k = h_v & 15u; // h_v % 16 (matches ggml_gated_delta_net)

    device const float * conv_w   = (device const float *) (layers_buf + args.conv_w_off);
    device const float * ssm_a    = (device const float *) (layers_buf + args.ssm_a_off);
    device const float * ssm_dt   = (device const float *) (layers_buf + args.ssm_dt_off);
    device const float * ssm_norm = (device const float *) (layers_buf + args.ssm_norm_off);

    device const float * conv_st = (device const float *) (state_buf + args.conv_st_off);
    device       half  * ssm_st  = (device       half  *) (state_buf + args.ssm_st_off) + h_v * 128u * 128u;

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

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sv[128];
    threadgroup float sy[128];
    threadgroup float sg_tmp[4];

    for (uint t = 0; t < args.n_tokens; ++t) {
        device const float * qkvz_t = buf_qkvz + t * Q35M_GDN_QKVZ_DIM;
        device const float * ab_t   = buf_ab   + t * Q35M_GDN_AB_DIM;

        const float q_in = qkvz_t[ch_q];
        const float k_in = qkvz_t[ch_k];
        const float v_in = qkvz_t[ch_v];

        const float qc = q35m_silu(qw.x * qh0 + qw.y * qh1 + qw.z * qh2 + qw.w * q_in);
        const float kc = q35m_silu(kw.x * kh0 + kw.y * kh1 + kw.z * kh2 + kw.w * k_in);
        const float vc = q35m_silu(vw.x * vh0 + vw.y * vh1 + vw.z * vh2 + vw.w * v_in);

        qh0 = qh1; qh1 = qh2; qh2 = q_in;
        kh0 = kh1; kh1 = kh2; kh2 = k_in;
        vh0 = vh1; vh1 = vh2; vh2 = v_in;

        const float q_inv = rsqrt(tg_sum4(qc * qc, sg_tmp, sg_id, lane) + args.eps);
        sq[tid] = qc * q_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float k_inv = rsqrt(tg_sum4(kc * kc, sg_tmp, sg_id, lane) + args.eps);
        sk[tid] = kc * k_inv;
        sv[tid] = vc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_exp = exp(q35m_softplus(ab_t[h_v] + dt_val) * a_val);
        const float beta  = q35m_sigmoid(ab_t[32u + h_v]);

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

            const float y = simd_sum(dot(s4, q4)) * Q35M_GDN_SCALE;
            if (lane == 0) {
                sy[row_v] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float y_val = sy[tid];
        const float y_inv = rsqrt(tg_sum4(y_val * y_val, sg_tmp, sg_id, lane) / 128.0f + args.eps);
        const float z_val = qkvz_t[8192u + h_v * 128u + tid];
        dst_out[t * Q35M_GDN_D_INNER + h_v * 128u + tid] = (y_val * y_inv * nw_val) * q35m_silu(z_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill Step 1a: Parallel-T Conv1d(k=4) + SiLU + L2-norm(Q,K) + alpha/beta/g gates
// Grid: (64, T, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_conv_l2(
        constant q35m_kargs_gdn & args         [[buffer(0)]],
        device const char       * layers_buf   [[buffer(1)]],
        device const char       * state_buf    [[buffer(2)]],
        device const float      * buf_qkvz     [[buffer(3)]],
        device       float      * buf_ab       [[buffer(4)]],
        device       float      * buf_gdn_conv [[buffer(5)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint head_id = tgpig.x;
    const uint t       = tgpig.y;
    if (t >= args.n_tokens) return;

    const uint ch = head_id * 128u + tid;
    device const float * conv_w  = (device const float *) (layers_buf + args.conv_w_off);
    device const float * conv_st = (device const float *) (state_buf  + args.conv_st_off);
    const float4 w = ((device const float4 *) conv_w)[ch];

    const float x3 = buf_qkvz[(ulong) t * Q35M_GDN_QKVZ_DIM + ch];
    const float x2 = (t >= 1u) ? buf_qkvz[(ulong) (t - 1u) * Q35M_GDN_QKVZ_DIM + ch] : conv_st[2u * 8192u + ch];
    const float x1 = (t >= 2u) ? buf_qkvz[(ulong) (t - 2u) * Q35M_GDN_QKVZ_DIM + ch] : conv_st[(1u + t) * 8192u + ch];
    const float x0 = (t >= 3u) ? buf_qkvz[(ulong) (t - 3u) * Q35M_GDN_QKVZ_DIM + ch] : conv_st[(0u + t) * 8192u + ch];

    float c = q35m_silu(w.x * x0 + w.y * x1 + w.z * x2 + w.w * x3);

    if (head_id < 32u) {
        threadgroup float sg_tmp[4];
        c *= rsqrt(tg_sum4(c * c, sg_tmp, sg_id, lane) + args.eps);
    }

    buf_gdn_conv[(ulong) t * Q35M_GDN_CONV_CH + ch] = c;

    if (head_id == 0u && tid < 32u) {
        const float a_val  = ((device const float *) (layers_buf + args.ssm_a_off))[tid];
        const float dt_val = ((device const float *) (layers_buf + args.ssm_dt_off))[tid];
        device float * ab_t = buf_ab + (ulong) t * Q35M_GDN_AB_DIM;
        ab_t[tid]       = q35m_softplus(ab_t[tid] + dt_val) * a_val;
        ab_t[32u + tid] = q35m_sigmoid(ab_t[32u + tid]);
    }
}

// Save final 3 taps into conv_state for both decode (T < 3) and prefill (T >= 3).
// Grid: (64, 1, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_conv_state_save(
        constant q35m_kargs_gdn & args      [[buffer(0)]],
        device       char       * state_buf [[buffer(1)]],
        device const float      * buf_qkvz  [[buffer(2)]],
        uint head_id [[threadgroup_position_in_grid]],
        uint tid     [[thread_index_in_threadgroup]]) {
    const uint ch = head_id * 128u + tid;
    const uint T  = args.n_tokens;
    device float * conv_st = (device float *) (state_buf + args.conv_st_off);
    if (T < 3u) {
        for (uint h = 0; h < 3u - T; ++h) {
            conv_st[h * 8192u + ch] = conv_st[(h + T) * 8192u + ch];
        }
        for (uint h = 3u - T; h < 3u; ++h) {
            conv_st[h * 8192u + ch] = buf_qkvz[(ulong) (T - 3u + h) * Q35M_GDN_QKVZ_DIM + ch];
        }
        return;
    }
    conv_st[0u * 8192u + ch] = buf_qkvz[(ulong) (T - 3u) * Q35M_GDN_QKVZ_DIM + ch];
    conv_st[1u * 8192u + ch] = buf_qkvz[(ulong) (T - 2u) * Q35M_GDN_QKVZ_DIM + ch];
    conv_st[2u * 8192u + ch] = buf_qkvz[(ulong) (T - 1u) * Q35M_GDN_QKVZ_DIM + ch];
}

// Chunked WY layout inside buf_gdn_wy (C = 32, max_chunks = 32, max_T = 1024, H_v = 32, D = 128):
//   [0..8MB)    : W_chunk   [32][1024][128] half
//   [8..16MB)   : U_chunk   [32][1024][128] half
//   [16..24MB)  : K_tilde   [32][1024][128] half
//   [24..32MB)  : Q_gamma   [32][1024][128] half
//   [32..34MB)  : M_chunk   [32][32][32][32] half
//   [34MB..+4K) : Gamma_end [32][32] float
constant ulong Q35M_WY_OFF_W = 0ul;
constant ulong Q35M_WY_OFF_U = 8388608ul;
constant ulong Q35M_WY_OFF_K = 16777216ul;
constant ulong Q35M_WY_OFF_Q = 25165824ul;
constant ulong Q35M_WY_OFF_M = 33554432ul;
constant ulong Q35M_WY_OFF_G = 35651584ul;

// Prefill Step 2a: Chunked WY Prep (C=32) using Metal 4 matmul2d (10.25 KB TG mem)
// Grid: (32, n_chunks, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_wy_prep(
        constant q35m_kargs_gdn & args         [[buffer(0)]],
        device const float      * buf_gdn_conv [[buffer(1)]],
        device const float      * buf_ab       [[buffer(2)]],
        device       char       * buf_wy       [[buffer(3)]],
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

    threadgroup half  s_buf[32 * 128]; // 8 KB: K -> (s_A|s_T) -> kb -> vb
    threadgroup half  s_mat[32 * 32];  // 2 KB: staging for KK/QK/T
    threadgroup float s_gamma[32];
    threadgroup float s_beta[32];

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            if (i < len) {
                device const float * ab_i = buf_ab + (ulong) (t0 + i) * Q35M_GDN_AB_DIM;
                acc += ab_i[h_v];
                s_gamma[i] = acc;
                s_beta[i]  = ab_i[32u + h_v];
            } else {
                s_gamma[i] = acc;
                s_beta[i]  = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = s_gamma[len - 1u];
    const ulong chunk_off = ((ulong) h_v * 1024u + t0) * 128u;
    device half * W_dst = (device half *) (buf_wy + Q35M_WY_OFF_W) + chunk_off;
    device half * U_dst = (device half *) (buf_wy + Q35M_WY_OFF_U) + chunk_off;
    device half * K_dst = (device half *) (buf_wy + Q35M_WY_OFF_K) + chunk_off;
    device half * Q_dst = (device half *) (buf_wy + Q35M_WY_OFF_Q) + chunk_off;
    device half * M_dst = (device half *) (buf_wy + Q35M_WY_OFF_M) + ((ulong) h_v * 32u + c) * 1024u;

    const uint d = tid;
    for (uint i = 0; i < 32u; ++i) {
        if (i < len) {
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q35M_GDN_CONV_CH;
            const float qv = conv_i[h_k * 128u + d];
            const float kv = conv_i[2048u + h_k * 128u + d];
            const float gi = s_gamma[i];
            s_buf[i * 128u + d] = half(kv);
            K_dst[i * 128u + d] = half(exp(g_end - gi) * kv);
            U_dst[i * 128u + d] = half(qv);
            Q_dst[i * 128u + d] = half(exp(gi) * qv * Q35M_GDN_SCALE);
        } else {
            s_buf[i * 128u + d] = 0.0h;
            K_dst[i * 128u + d] = 0.0h;
            U_dst[i * 128u + d] = 0.0h;
            Q_dst[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    auto tBuf  = tensor(s_buf, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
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

    for (uint k = 0; k < cQK.get_capacity(); ++k) {
        if (cQK.is_valid_element(k)) {
            cTmp[k] = q35m_to_half(cQK[k]);
        }
    }
    cTmp.store(tMat);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint i = idx >> 5;
        const uint j = idx & 31u;
        if (i < len && j <= i) {
            M_dst[idx] = q35m_to_half(exp(s_gamma[i] - s_gamma[j]) * float(s_mat[idx]) * Q35M_GDN_SCALE);
        } else {
            M_dst[idx] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < cKK.get_capacity(); ++k) {
        if (cKK.is_valid_element(k)) {
            cTmp[k] = q35m_to_half(cKK[k]);
        }
    }
    cTmp.store(tMat);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * s_A = (threadgroup float *) s_buf;
    threadgroup float * s_T = (threadgroup float *) (s_buf + 2048u);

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

    // Invert unit lower-triangular A -> T in FP32 (32 parallel lanes)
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
        s_mat[idx] = q35m_to_half(s_T[idx]);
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
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q35M_GDN_CONV_CH;
            s_buf[i * 128u + d] = q35m_to_half(s_beta[i] * exp(s_gamma[i]) * conv_i[2048u + h_k * 128u + d]);
        } else {
            s_buf[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm_tu.run(tMat, tBuf, cOut);
    for (uint k = 0; k < cOut.get_capacity(); ++k) {
        if (cOut.is_valid_element(k)) {
            cOutH[k] = q35m_to_half(cOut[k]);
        }
    }
    auto tWdst = tensor(W_dst, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    cOutH.store(tWdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 32u; ++i) {
        if (i < len) {
            device const float * conv_i = buf_gdn_conv + (ulong) (t0 + i) * Q35M_GDN_CONV_CH;
            s_buf[i * 128u + d] = q35m_to_half(s_beta[i] * conv_i[4096u + h_v * 128u + d]);
        } else {
            s_buf[i * 128u + d] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm_tu.run(tMat, tBuf, cOut);
    for (uint k = 0; k < cOut.get_capacity(); ++k) {
        if (cOut.is_valid_element(k)) {
            cOutH[k] = q35m_to_half(cOut[k]);
        }
    }
    auto tUdst = tensor(U_dst, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
    cOutH.store(tUdst);

    if (tid == 0u) {
        ((device float *) (buf_wy + Q35M_WY_OFF_G))[(ulong) h_v * 32u + c] = exp(g_end);
    }
}

// Prefill Step 2b: Chunked WY Inter-Chunk Recurrence via Metal 4 matmul2d (C=32, 10 KB TG mem)
// Grid: (32, 4, 1) -> 128 TGs (32 V-heads x 4 slices of 32 rows of S), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_wy_rec(
        constant q35m_kargs_gdn & args      [[buffer(0)]],
        device       char       * state_buf [[buffer(1)]],
        device const char       * buf_wy    [[buffer(2)]],
        device       float      * dst_out   [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    const uint h_v      = tgpig.x;
    const uint row_base = tgpig.y * 32u;
    const uint n_chunks = (args.n_tokens + 31u) / 32u;

    threadgroup half s_S[32 * 128]; // 8 KB: FP16 copy of S_slice for matmul2d
    threadgroup half s_D[32 * 32];  // 2 KB: FP16 D_slice = U - W * S^T

    device half  * ssm_st = (device half  *) (state_buf + args.ssm_st_off) +
                            (ulong) h_v * 128u * 128u + (ulong) row_base * 128u;
    device half  * W_head = (device half  *) (buf_wy + Q35M_WY_OFF_W) + (ulong) h_v * 1024u * 128u;
    device half  * U_head = (device half  *) (buf_wy + Q35M_WY_OFF_U) + (ulong) h_v * 1024u * 128u;
    device half  * K_head = (device half  *) (buf_wy + Q35M_WY_OFF_K) + (ulong) h_v * 1024u * 128u;
    device half  * Q_head = (device half  *) (buf_wy + Q35M_WY_OFF_Q) + (ulong) h_v * 1024u * 128u;
    device half  * M_head = (device half  *) (buf_wy + Q35M_WY_OFF_M) + (ulong) h_v * 32u * 1024u;
    device const float * G_head = (device const float *) (buf_wy + Q35M_WY_OFF_G) + (ulong) h_v * 32u;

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
            32, 32, 32, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_md;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 128, 32, true, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_upd;

    auto cS  = mm_upd.get_destination_cooperative_tensor<decltype(tD_tg), decltype(tS_tg), float>();
    auto cSh = mm_upd.get_destination_cooperative_tensor<decltype(tD_tg), decltype(tS_tg), half>();
    auto cWS = mm_ws.get_destination_cooperative_tensor<decltype(tS_tg), decltype(tS_tg), float>();
    auto cUh = mm_ws.get_destination_cooperative_tensor<decltype(tS_tg), decltype(tS_tg), half>();
    auto cDh = mm_ws.get_destination_cooperative_tensor<decltype(tS_tg), decltype(tS_tg), half>();
    auto cY  = mm_ws.get_destination_cooperative_tensor<decltype(tS_tg), decltype(tS_tg), float>();

    cSh.load(tS_dev);
    for (uint k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            cS[k] = float(cSh[k]);
        }
    }

    for (uint c = 0; c < n_chunks; ++c) {
        const uint t0  = c * 32u;
        const int  len = int(min(32u, args.n_tokens - t0));

        for (uint k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                cSh[k] = q35m_to_half(cS[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cSh.store(tS_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor(W_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        auto tU = tensor(U_head + (ulong) t0 * 128u + row_base, dextents<int32_t, 2>(32, 32), array<int, 2>({1, 128}));
        mm_ws.run(tW, tS_tg, cWS);
        cUh.load(tU);
        for (uint k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                cDh[k] = q35m_to_half(float(cUh[k]) - cWS[k]);
            }
        }
        cDh.store(tD_tg);

        auto tQ = tensor(Q_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        auto tM = tensor(M_head + (ulong) c * 1024u, dextents<int32_t, 2>(32,  32), array<int, 2>({1, 32}));
        mm_ws.run(tQ, tS_tg, cY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_md.run(tM, tD_tg, cY);

        device float * y_dst = dst_out + (ulong) t0 * Q35M_GDN_D_INNER + h_v * 128u + row_base;
        auto tY = tensor(y_dst, dextents<int32_t, 2>(32, len), array<int, 2>({1, int(Q35M_GDN_D_INNER)}));
        cY.store(tY);

        const float g_end = G_head[c];
        for (uint k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                cS[k] *= g_end;
            }
        }
        auto tK = tensor(K_head + (ulong) t0 * 128u, dextents<int32_t, 2>(128, 32), array<int, 2>({1, 128}));
        mm_upd.run(tD_tg, tK, cS);
    }

    for (uint k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            cSh[k] = q35m_to_half(cS[k]);
        }
    }
    cSh.store(tS_dev);
}

// Prefill Step 2a (fallback for small T): Barrier-free register-resident 128x128 GDN recurrence
kernel void kernel_gdn_prefill_rec_norm(
        constant q35m_kargs_gdn & args         [[buffer(0)]],
        device       char       * state_buf    [[buffer(1)]],
        device const float      * buf_gdn_conv [[buffer(2)]],
        device const float      * buf_ab       [[buffer(3)]],
        device       float      * dst_out      [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_v = tgpig.x;
    const uint h_k = h_v & 15u;
    device half * ssm_st = (device half *) (state_buf + args.ssm_st_off) + h_v * 128u * 128u;

    float4 ls[8];
    const uint row_base = tgpig.y * 32u + sg_id * 8u;
    for (uint r = 0; r < 8u; ++r) {
        ls[r] = float4(((device const half4 *) (ssm_st + (row_base + r) * 128u))[lane]);
    }

    for (uint t = 0; t < args.n_tokens; ++t) {
        device const float * conv_t = buf_gdn_conv + t * Q35M_GDN_CONV_CH;
        device const float * ab_t   = buf_ab       + t * Q35M_GDN_AB_DIM;
        const float g_exp = exp(ab_t[h_v]);
        const float beta  = ab_t[32u + h_v];

        const float4 q4 = ((device const float4 *) (conv_t + h_k * 128u))[lane];
        const float4 k4 = ((device const float4 *) (conv_t + 2048u + h_k * 128u))[lane];
        device const float * v_ptr = conv_t + 4096u + h_v * 128u;
        device       float * o_ptr = dst_out + t * Q35M_GDN_D_INNER + h_v * 128u + row_base;

        for (uint r = 0; r < 8u; ++r) {
            ls[r] *= g_exp;
            const float s_k = simd_sum(dot(ls[r], k4));
            const float d   = (v_ptr[row_base + r] - s_k) * beta;
            ls[r] += k4 * d;
            const float y   = simd_sum(dot(ls[r], q4)) * Q35M_GDN_SCALE;
            if (lane == 0) {
                o_ptr[r] = y;
            }
        }
    }

    for (uint r = 0; r < 8u; ++r) {
        ((device half4 *) (ssm_st + (row_base + r) * 128u))[lane] = half4(clamp(ls[r], -65504.0f, 65504.0f));
    }
}

// Prefill Step 2b: Gated RMSNorm (rms_norm(y, ssm_norm) * silu(z)) -> writes half to dst_out_f16
// Grid: (32, T, 1), Threads: (128, 1, 1)
kernel void kernel_gdn_prefill_gated_norm(
        constant q35m_kargs_gdn & args        [[buffer(0)]],
        device const char       * layers_buf  [[buffer(1)]],
        device const float      * buf_qkvz    [[buffer(2)]],
        device const float      * src_y       [[buffer(3)]],
        device       half       * dst_out_f16 [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_v = tgpig.x;
    const uint t   = tgpig.y;
    if (t >= args.n_tokens) return;

    const ulong off = (ulong) t * Q35M_GDN_D_INNER + h_v * 128u;
    const float y_val = src_y[off + tid];

    threadgroup float sg_tmp[4];
    const float y_inv = rsqrt(tg_sum4(y_val * y_val, sg_tmp, sg_id, lane) / 128.0f + args.eps);

    const float nw    = ((device const float *) (layers_buf + args.ssm_norm_off))[tid];
    const float z_val = buf_qkvz[(ulong) t * Q35M_GDN_QKVZ_DIM + 8192u + h_v * 128u + tid];
    dst_out_f16[off + tid] = q35m_to_half((y_val * y_inv * nw) * q35m_silu(z_val));
}

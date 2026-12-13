// Token embedding, LM head, decode GEMV (with optional fused hc_combine), and prefill Metal 4 GEMM

// Token embedding lookup: SoA Q8_0 (or Q6_K fallback) -> res_hc[T, 4, 2048] directly!
// Grid: (64, T, 1) -> 32 elems per TG (64 * 32 = 2048), Threads: (32, 1, 1)
kernel void kernel_tok_embd_hc_q8_0(
        constant q4m_kargs_embd & args     [[buffer(0)]],
        device const char       * embd_buf [[buffer(1)]],
        device const int32_t    * tokens   [[buffer(2)]],
        device       float      * res_hc   [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint blk = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint d = blk * 32u + tid;
    const uint token_id = uint(tokens[tok]);
    float v = 0.0f;
    if (token_id < Q4M_N_VOCAB) {
        constexpr uint nb = Q4M_N_EMBD / 32u;
        const ulong b_idx = (ulong) token_id * nb + blk;
        device const int8_t * qs = (device const int8_t *) (embd_buf + args.w_off) + b_idx * 32ul;
        device const half   * sc = (device const half   *) (embd_buf + args.w_off + (ulong) Q4M_N_VOCAB * nb * 32ul);
        v = float(qs[tid]) * float(sc[b_idx]);
    }
    device float * dst = res_hc + (ulong) tok * Q4M_HC_DIM + d;
    dst[0u * Q4M_N_EMBD] = v;
    dst[1u * Q4M_N_EMBD] = v;
    dst[2u * Q4M_N_EMBD] = v;
    dst[3u * Q4M_N_EMBD] = v;
}

// Token embedding lookup: Q6_K fallback -> res_hc[T, 4, 2048] directly!
// Grid: (8, T, 1), Threads: (256, 1, 1)
kernel void kernel_tok_embd_hc_q6_K(
        constant q4m_kargs_embd & args     [[buffer(0)]],
        device const char       * embd_buf [[buffer(1)]],
        device const int32_t    * tokens   [[buffer(2)]],
        device       float      * res_hc   [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint blk = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint d = blk * 256u + tid;
    const uint token_id = uint(tokens[tok]);
    float v = 0.0f;
    if (token_id < Q4M_N_VOCAB) {
        constexpr uint nb = Q4M_N_EMBD / 256u;
        device const block_q6_K * row = (device const block_q6_K *) (embd_buf + args.w_off) + (ulong) token_id * nb;
        v = dequant_q6_K_elem(row + blk, tid);
    }
    device float * dst = res_hc + (ulong) tok * Q4M_HC_DIM + d;
    dst[0u * Q4M_N_EMBD] = v;
    dst[1u * Q4M_N_EMBD] = v;
    dst[2u * Q4M_N_EMBD] = v;
    dst[3u * Q4M_N_EMBD] = v;
}

// Convert F32 [T, K] -> F16 [T, K] for prefill Metal 4 GEMM
// Grid: (ceil(K/256), T, 1), Threads: (256, 1, 1)
kernel void kernel_f32_to_f16(
        constant q4m_kargs_embd & args [[buffer(0)]],
        device const float      * src  [[buffer(1)]],
        device       half       * dst  [[buffer(2)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint d = tgpig.x * 256u + tid;
    const uint t = tgpig.y;
    if (t >= args.n_tokens || d >= args.n_embd) return;
    dst[(ulong) t * args.n_embd + d] = half(src[(ulong) t * args.n_embd + d]);
}

// High-occupancy Decode GEMV (SoA Q8_0 / Q4_0 / IQ4_NL / BF16 / F32)
// Grid: (ceil(N/8), T, 1), Threads: (64, 1, 1) -> 4 half-simdgroups x 2 rows = 8 rows/TG
// flags bit 0: add to dst; flags bit 1: fused hc_combine directly into dst (= res_hc[T, 4, 2048]) using hc_inject
template <uint Dtype>
kernel void kernel_gemv_t(
        constant q4m_kargs_gemv & args      [[buffer(0)]],
        device const char       * w_buf     [[buffer(1)]],
        device const float      * src_x     [[buffer(2)]],
        device const float      * hc_inject [[buffer(3)]], // used only when flags & 2
        device       float      * dst       [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    if (r0 >= args.ne01) return;

    device const float * x = src_x + (ulong) tok * args.ne00;
    device const char  * w = w_buf + args.w_off;

    float a0 = 0.0f;
    float a1 = 0.0f;
    const bool has_r1 = (r0 + 1u) < args.ne01;

    if constexpr (Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = args.ne00 / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs_base = (device const uint4 *) w;
        device const half  * sc_base = (device const half  *) (w + (ulong) args.ne01 * nb * 32u);
        device const uint4 * q0 = qs_base + (ulong) r0 * nb * 2u;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const uint4 * q1 = has_r1 ? (q0 + nb * 2u) : q0;
        device const half  * d1 = has_r1 ? (d0 + nb) : d0;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q8_0_soa_h4(q0[ib * 2u], q0[ib * 2u + 1u], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) {
                a1 += dot_q8_0_soa_h4(q1[ib * 2u], q1[ib * 2u + 1u], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            }
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
        const uint nb = args.ne00 / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs_base = (device const uint4 *) w;
        device const half  * sc_base = (device const half  *) (w + (ulong) args.ne01 * nb * 16u);
        device const uint4 * q0 = qs_base + (ulong) r0 * nb;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const uint4 * q1 = has_r1 ? (q0 + nb) : q0;
        device const half  * d1 = has_r1 ? (d0 + nb) : d0;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q4_0_soa_h4(q0[ib], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            if (has_r1) {
                a1 += dot_q4_0_soa_h4(q1[ib], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            }
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
        const uint nb = args.ne00 / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs_base = (device const uint4 *) w;
        device const half  * sc_base = (device const half  *) (w + (ulong) args.ne01 * nb * 16u);
        device const uint4 * q0 = qs_base + (ulong) r0 * nb;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const uint4 * q1 = has_r1 ? (q0 + nb) : q0;
        device const half  * d1 = has_r1 ? (d0 + nb) : d0;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_iq4_nl_soa_h4(q0[ib], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            if (has_r1) {
                a1 += dot_iq4_nl_soa_h4(q1[ib], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            }
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_Q6_K) {
        a0 = dot_row_lane16(w, Q4M_TYPE_Q6_K, args.ne00, args.ne01, r0, x, lane16);
        if (has_r1) {
            a1 = dot_row_lane16(w, Q4M_TYPE_Q6_K, args.ne00, args.ne01, r0 + 1u, x, lane16);
        }
    } else if constexpr (Dtype == Q4M_TYPE_BF16) {
        const uint n4 = args.ne00 / 4u;
        device const float4  * x4 = (device const float4  *) x;
        device const ushort4 * w0 = (device const ushort4 *) w + (ulong) r0 * n4;
        device const ushort4 * w1 = has_r1 ? (w0 + n4) : w0;
        for (uint i = lane16; i < n4; i += 16u) {
            const float4 xv = x4[i];
            a0 += dot(bf16x4_to_f32x4(w0[i]), xv);
            if (has_r1) a1 += dot(bf16x4_to_f32x4(w1[i]), xv);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_F16) {
        const uint n4 = args.ne00 / 4u;
        device const float4 * x4 = (device const float4 *) x;
        device const half4  * w0 = (device const half4  *) w + (ulong) r0 * n4;
        device const half4  * w1 = has_r1 ? (w0 + n4) : w0;
        for (uint i = lane16; i < n4; i += 16u) {
            const float4 xv = x4[i];
            a0 += dot(float4(w0[i]), xv);
            if (has_r1) a1 += dot(float4(w1[i]), xv);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else {
        // F32
        const uint n4 = args.ne00 / 4u;
        device const float4 * x4 = (device const float4 *) x;
        device const float4 * w0 = (device const float4 *) w + (ulong) r0 * n4;
        device const float4 * w1 = has_r1 ? (w0 + n4) : w0;
        for (uint i = lane16; i < n4; i += 16u) {
            const float4 xv = x4[i];
            a0 += dot(w0[i], xv);
            if (has_r1) a1 += dot(w1[i], xv);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    }

    if (lane16 == 0u) {
        if (args.flags & 2u) {
            q4m_hc_combine_2rows(dst, hc_inject, tok, r0, has_r1, a0, a1);
        } else {
            device float * out = dst + (ulong) tok * args.dst_stride + r0;
            if (args.flags & 1u) {
                out[0] += a0;
                if (has_r1) out[1] += a1;
            } else {
                out[0] = a0;
                if (has_r1) out[1] = a1;
            }
        }
    }
}

template [[host_name("kernel_gemv_q8_0")]] kernel void kernel_gemv_t<Q4M_TYPE_Q8_0>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_q4_0")]] kernel void kernel_gemv_t<Q4M_TYPE_Q4_0>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_iq4_nl")]] kernel void kernel_gemv_t<Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_q6_K")]] kernel void kernel_gemv_t<Q4M_TYPE_Q6_K>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_bf16")]] kernel void kernel_gemv_t<Q4M_TYPE_BF16>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_f16")]] kernel void kernel_gemv_t<Q4M_TYPE_F16>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);
template [[host_name("kernel_gemv_f32")]] kernel void kernel_gemv_t<Q4M_TYPE_F32>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, uint, uint);

// SoA 8x8 simdgroup_float8x8 MMA GEMV for T = 2..8 (NT=2 -> 16 rows/TG, NSG=4 -> 128 threads/TG, pure FP32 acc)
// Grid: (ceil(N/16), 1, 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_gemv_mma_t(
        constant q4m_kargs_gemv & args      [[buffer(0)]],
        device const char       * w_buf     [[buffer(1)]],
        device const float      * src_x     [[buffer(2)]],
        device const float      * hc_inject [[buffer(3)]],
        device       float      * dst       [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr short NT  = 2;

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;
    const uint  nb  = args.ne00 / 32u;

    device const char * w      = w_buf + args.w_off;
    device const half * sc_all = (device const half *) (w + (ulong) args.ne01 * nb * Q::qs_bytes_per_blk);

    device const char * qs_row[NT];
    device const half * sc_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), args.ne01 - 1u);
        qs_row[t] = w + (ulong) r * nb * Q::qs_bytes_per_blk;
        sc_row[t] = sc_all + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint tok = min(uint(fn + e), args.n_tokens - 1u);
        y[e] = (device const float2 *) (src_x + (ulong) tok * args.ne00 + Q::b_off(fm));
    }

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[2];
    float2 b1[2];

    const uint ib0 = min(uint(sg_id), nb - 1u);
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        q[t] = Q::load_soa(qs_row[t], ib0, fn);
        d[t] = float(sc_row[t][ib0]);
    }
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        b0[e] = y[e][ib0 * 16u];
        b1[e] = y[e][ib0 * 16u + Q::b1];
    }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[2];
        float2 b1c[2];

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0c[e] = b0[e];
            b1c[e] = Q::prep_b1(b1[e]);
        }

        const uint ibn = min(ib + NSG, nb - 1u);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            q[t] = Q::load_soa(qs_row[t], ibn, fn);
            d[t] = float(sc_row[t][ibn]);
        }
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ibn * 16u];
            b1[e] = y[e][ibn * 16u + Q::b1];
        }

        q4m_mma_blk32_step_tg<Q, NT>(qc, dc, b0c[0], b0c[1], b1c[0], b1c[1], nullptr, acc);
    }

    threadgroup float red[NSG * NT * 64];
    const float sum = q4m_mma_tg_reduce4<NT>(acc, red, sg_id, lane);
    const uint idx = uint(sg_id) * 32u + uint(lane);

    const uint t_out = idx >> 6;
    const ushort l   = ushort((idx & 63u) >> 1);
    const uint e_out = idx & 1u;
    const uint r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint r1    = uint(q4m_mma_lane_fn(l)) + e_out;

    if (r0 < args.ne01 && r1 < args.n_tokens) {
        if (args.flags & 2u) {
            q4m_hc_combine_2rows(dst, hc_inject, r1, r0, false, sum, 0.0f);
        } else {
            device float * out = dst + (ulong) r1 * args.dst_stride + r0;
            if (args.flags & 1u) {
                out[0] += sum;
            } else {
                out[0] = sum;
            }
        }
    }
}

template [[host_name("kernel_gemv_mma_q8_0")]] kernel void kernel_gemv_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);
template [[host_name("kernel_gemv_mma_q4_0")]] kernel void kernel_gemv_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_gemv &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);

// High-occupancy SoA Q8_0 LM Head (2048 -> 248320): 2 simdgroups (64 threads) = 8 vocab rows/TG
// Grid: (ceil(248320/8), n_out, 1), Threads: (64, 1, 1)
kernel void kernel_lm_head_q8_0(
        constant q4m_kargs_gemv & args     [[buffer(0)]],
        device const char       * embd_buf [[buffer(1)]],
        device const float      * src_norm [[buffer(2)]],
        device const int32_t    * out_ids  [[buffer(3)]],
        device       float      * logits   [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint out_idx = tgpig.y;
    if (out_idx >= args.n_tokens) return;

    const uint src_tok = uint(out_ids[out_idx]);
    constexpr uint nb = Q4M_N_EMBD / 32u; // 64
    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    if (r0 >= Q4M_N_VOCAB) return;
    const bool has_r1 = (r0 + 1u) < Q4M_N_VOCAB;

    device const float4 * x4 = (device const float4 *) (src_norm + (ulong) src_tok * Q4M_N_EMBD);
    device const char   * w  = embd_buf + args.w_off;
    device const uint4  * qs_base = (device const uint4 *) w;
    device const half   * sc_base = (device const half  *) (w + (ulong) Q4M_N_VOCAB * nb * 32ul);

    device const uint4 * q0 = qs_base + (ulong) r0 * nb * 2u;
    device const half  * d0 = sc_base + (ulong) r0 * nb;
    device const uint4 * q1 = has_r1 ? (q0 + nb * 2u) : q0;
    device const half  * d1 = has_r1 ? (d0 + nb) : d0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = lane16; ib < nb; ib += 16u) {
        half4 x0, x1, x2, x3, x4v, x5, x6, x7;
        load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
        a0 += dot_q8_0_soa_h4(q0[ib * 2u], q0[ib * 2u + 1u], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        if (has_r1) {
            a1 += dot_q8_0_soa_h4(q1[ib * 2u], q1[ib * 2u + 1u], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
    }
    a0 = simd_sum16(a0);
    a1 = simd_sum16(a1);

    if (lane16 == 0u) {
        device float * out = logits + (ulong) out_idx * Q4M_N_VOCAB + r0;
        out[0] = a0;
        if (has_r1) out[1] = a1;
    }
}

// SoA 8x8 simdgroup_float8x8 MMA Q8_0 LM Head for n_out = 2..8 (reads 540 MB output.weight ONCE!)
// Grid: (ceil(248320/16), 1, 1), Threads: (128, 1, 1)
kernel void kernel_lm_head_mma_q8_0(
        constant q4m_kargs_gemv & args     [[buffer(0)]],
        device const char       * embd_buf [[buffer(1)]],
        device const float      * src_norm [[buffer(2)]],
        device const int32_t    * out_ids  [[buffer(3)]],
        device       float      * logits   [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_N_EMBD / 32u;

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    device const char * w      = embd_buf + args.w_off;
    device const half * sc_all = (device const half *) (w + (ulong) Q4M_N_VOCAB * nb * 32ul);

    device const char * qs_row[NT];
    device const half * sc_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), Q4M_N_VOCAB - 1u);
        qs_row[t] = w + (ulong) r * nb * 32ul;
        sc_row[t] = sc_all + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint out_idx = min(uint(fn + e), args.n_tokens - 1u);
        const uint src_tok = uint(out_ids[out_idx]);
        y[e] = (device const float2 *) (src_norm + (ulong) src_tok * Q4M_N_EMBD + q4m_mma_q8_0::b_off(fm));
    }

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    ushort4 q[NT];
    float   d[NT];
    float2  b0[2];
    float2  b1[2];

    const uint ib0 = min(uint(sg_id), nb - 1u);
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        q[t] = q4m_mma_q8_0::load_soa(qs_row[t], ib0, fn);
        d[t] = float(sc_row[t][ib0]);
    }
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        b0[e] = y[e][ib0 * 16u];
        b1[e] = y[e][ib0 * 16u + q4m_mma_q8_0::b1];
    }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        ushort4 qc[NT];
        float   dc[NT];
        float2  b0c[2];
        float2  b1c[2];

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qc[t] = q4m_mma_q8_0::prep(q[t]);
            dc[t] = d[t];
        }
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0c[e] = b0[e];
            b1c[e] = b1[e];
        }

        const uint ibn = min(ib + NSG, nb - 1u);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            q[t] = q4m_mma_q8_0::load_soa(qs_row[t], ibn, fn);
            d[t] = float(sc_row[t][ibn]);
        }
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ibn * 16u];
            b1[e] = y[e][ibn * 16u + q4m_mma_q8_0::b1];
        }

        q4m_mma_blk32_step_tg<q4m_mma_q8_0, NT>(qc, dc, b0c[0], b0c[1], b1c[0], b1c[1], nullptr, acc);
    }

    threadgroup float red[NSG * NT * 64];
    const float sum = q4m_mma_tg_reduce4<NT>(acc, red, sg_id, lane);
    const uint idx = uint(sg_id) * 32u + uint(lane);

    const uint t_out = idx >> 6;
    const ushort l   = ushort((idx & 63u) >> 1);
    const uint e_out = idx & 1u;
    const uint r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint r1    = uint(q4m_mma_lane_fn(l)) + e_out;

    if (r0 < Q4M_N_VOCAB && r1 < args.n_tokens) {
        logits[(ulong) r1 * Q4M_N_VOCAB + r0] = sum;
    }
}

// Q6_K LM Head fallback (2048 -> 248320): 2 simdgroups (64 threads) x 4 vocab rows = 8 rows/TG
kernel void kernel_lm_head_q6_K(
        constant q4m_kargs_gemv & args     [[buffer(0)]],
        device const char       * embd_buf [[buffer(1)]],
        device const float      * src_norm [[buffer(2)]],
        device const int32_t    * out_ids  [[buffer(3)]],
        device       float      * logits   [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint out_idx = tgpig.y;
    if (out_idx >= args.n_tokens) return;

    const uint src_tok = uint(out_ids[out_idx]);
    device const float * sx = src_norm + (ulong) src_tok * Q4M_N_EMBD;

    constexpr uint n_blocks = Q4M_N_EMBD / 256u; // 8 superblocks
    const uint r0 = tgpig.x * 8u + sg_id * 4u;
    if (r0 >= Q4M_N_VOCAB) return;

    device const block_q6_K * w0 = (device const block_q6_K *) (embd_buf + args.w_off) + (ulong) r0 * n_blocks;
    device const block_q6_K * w1 = w0 + n_blocks;
    device const block_q6_K * w2 = w1 + n_blocks;
    device const block_q6_K * w3 = w2 + n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint is     = lane >> 4;
    const uint lane16 = lane & 15u;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        device const block_q6_K * b0 = w0 + ib;
        device const block_q6_K * b1 = w1 + ib;
        device const block_q6_K * b2 = w2 + ib;
        device const block_q6_K * b3 = w3 + ib;
        const float d0 = float(b0->d);
        const float d1 = float(b1->d);
        const float d2 = float(b2->d);
        const float d3 = float(b3->d);
        const uint base_x = ib * 256u;

        for (uint n = 0; n < 2u; ++n) {
            const uint xoff = base_x + n * 128u + lane;
            const float4 xv = float4(sx[xoff], sx[xoff + 32u], sx[xoff + 64u], sx[xoff + 96u]);
            a0 += dot(dequant_q6_K_lane16(b0, d0, n, is, lane16), xv);
            a1 += dot(dequant_q6_K_lane16(b1, d1, n, is, lane16), xv);
            a2 += dot(dequant_q6_K_lane16(b2, d2, n, is, lane16), xv);
            a3 += dot(dequant_q6_K_lane16(b3, d3, n, is, lane16), xv);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0u) {
        device float * out = logits + (ulong) out_idx * Q4M_N_VOCAB + r0;
        out[0] = a0;
        out[1] = a1;
        out[2] = a2;
        out[3] = a3;
    }
}

template <bool F16Acc> struct q4m_gemm_acc { typedef float type; };
template <>            struct q4m_gemm_acc<true> { typedef half type; };

// Prefill Metal 4 Tensor-Op GEMM (mpp::tensor_ops::matmul2d) with NK=64, NRB=64, 4 simdgroups (128 threads)
// Supports Q8_0 SoA, Q4_0 SoA, IQ4_NL SoA, Q6_K, BF16, F16, F32; optional FP16 accumulation on RMSNorm'd inputs
template <uint Dtype, bool F16Acc = false>
kernel void kernel_gemm_t(
        constant q4m_kargs_gemm & args  [[buffer(0)]],
        device const char       * w_buf [[buffer(1)]],
        device const half       * src_x [[buffer(2)]],
        device       float      * dst   [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint n0 = tgpig.x * 64u;
    const uint m0 = tgpig.y * 64u;
    if (n0 >= args.N || m0 >= args.M) return;

    const int  tileM = int(min(64u, args.M - m0));
    const int  tileN = int(min(64u, args.N - n0));
    const int  K     = int(args.K);
    const uint nb    = args.K / 32u;

    threadgroup half sa[64 * 72];

    device half * ptrB = (device half *) src_x;
    auto tAv = tensor(sa, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 72}));
    auto tB  = tensor(ptrB, dextents<int32_t, 2>(K, int(args.N)), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    typedef typename q4m_gemm_acc<F16Acc>::type acc_t;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tAv), acc_t>();

    device float * dstTile = dst + (ulong) n0 * args.dst_stride + m0;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(args.dst_stride)}));

    if (args.flags & 1u) {
        if constexpr (F16Acc) {
            auto cTf = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tAv), float>();
            cTf.load(tD);
            for (uint i = 0; i < cT.get_capacity(); ++i) cT[i] = half(cTf[i]);
        } else {
            cT.load(tD);
        }
    } else {
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            cT[i] = acc_t(0);
        }
    }

    const uint row     = tid >> 1;
    const uint blk_sub = tid & 1u;
    const bool valid_r = (m0 + row) < args.M;
    device const char * w_base = w_buf + args.w_off;
    threadgroup half4 * sa_dst = (threadgroup half4 *) (sa + row * 72u + blk_sub * 32u);

    for (uint kb = 0; kb < nb; kb += 2u) {
        const uint kidx = kb + blk_sub;
        half4 ar[8];
        if (!valid_r) {
            for (uint i = 0; i < 8u; ++i) ar[i] = half4(0.0h);
        } else if constexpr (Dtype == Q4M_TYPE_Q8_0) {
            device const uint4 * qs_row = (device const uint4 *) w_base + (ulong) (m0 + row) * nb * 2u;
            device const half  * sc_row = (device const half  *) (w_base + (ulong) args.M * nb * 32u) + (ulong) (m0 + row) * nb;
            dequant_q8_0_soa_blk32(qs_row[kidx * 2u], qs_row[kidx * 2u + 1u], sc_row[kidx], ar);
        } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
            device const uint4 * qs_row = (device const uint4 *) w_base + (ulong) (m0 + row) * nb;
            device const half  * sc_row = (device const half  *) (w_base + (ulong) args.M * nb * 16u) + (ulong) (m0 + row) * nb;
            dequant_q4_0_soa_blk32(qs_row[kidx], sc_row[kidx], ar);
        } else if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
            device const uint4 * qs_row = (device const uint4 *) w_base + (ulong) (m0 + row) * nb;
            device const half  * sc_row = (device const half  *) (w_base + (ulong) args.M * nb * 16u) + (ulong) (m0 + row) * nb;
            dequant_iq4_nl_soa_blk32(qs_row[kidx], sc_row[kidx], ar);
        } else if constexpr (Dtype == Q4M_TYPE_Q6_K) {
            const uint nb256 = args.K / 256u;
            device const block_q6_K * b_row = (device const block_q6_K *) w_base + (ulong) (m0 + row) * nb256;
            dequant_q6_K_blk32(b_row + (kidx >> 3), kidx & 7u, ar);
        } else if constexpr (Dtype == Q4M_TYPE_BF16) {
            device const ushort4 * w_row = (device const ushort4 *) w_base + (ulong) (m0 + row) * (args.K / 4u) + kidx * 8u;
            for (uint i = 0; i < 8u; ++i) ar[i] = half4(bf16x4_to_f32x4(w_row[i]));
        } else if constexpr (Dtype == Q4M_TYPE_F16) {
            device const half4 * w_row = (device const half4 *) w_base + (ulong) (m0 + row) * (args.K / 4u) + kidx * 8u;
            for (uint i = 0; i < 8u; ++i) ar[i] = w_row[i];
        } else {
            device const float4 * w_row = (device const float4 *) w_base + (ulong) (m0 + row) * (args.K / 4u) + kidx * 8u;
            for (uint i = 0; i < 8u; ++i) ar[i] = half4(w_row[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8u; ++i) sa_dst[i] = ar[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + (ulong) n0 * args.K + kb * 32u,
                          dextents<int32_t, 2>(64, tileN), array<int, 2>({1, K}));
        mm.run(tBv, tAv, cT);
    }

    if constexpr (F16Acc) {
        auto cTf = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tAv), float>();
        for (uint i = 0; i < cT.get_capacity(); ++i) cTf[i] = float(cT[i]);
        cTf.store(tD);
    } else {
        cT.store(tD);
    }
}

template [[host_name("kernel_gemm_q8_0")]] kernel void kernel_gemm_t<Q4M_TYPE_Q8_0, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_q4_0")]] kernel void kernel_gemm_t<Q4M_TYPE_Q4_0, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_iq4_nl")]] kernel void kernel_gemm_t<Q4M_TYPE_IQ4_NL, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_q6_K")]] kernel void kernel_gemm_t<Q4M_TYPE_Q6_K, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_bf16")]] kernel void kernel_gemm_t<Q4M_TYPE_BF16, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f16")]] kernel void kernel_gemm_t<Q4M_TYPE_F16, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f32")]] kernel void kernel_gemm_t<Q4M_TYPE_F32, false>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);

template [[host_name("kernel_gemm_f16acc_q8_0")]] kernel void kernel_gemm_t<Q4M_TYPE_Q8_0, true>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f16acc_q4_0")]] kernel void kernel_gemm_t<Q4M_TYPE_Q4_0, true>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f16acc_bf16")]] kernel void kernel_gemm_t<Q4M_TYPE_BF16, true>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f16acc_f16")]] kernel void kernel_gemm_t<Q4M_TYPE_F16, true>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);
template [[host_name("kernel_gemm_f16acc_f32")]] kernel void kernel_gemm_t<Q4M_TYPE_F32, true>(
        constant q4m_kargs_gemm &, device const char *, device const half *, device float *, uint2, uint);

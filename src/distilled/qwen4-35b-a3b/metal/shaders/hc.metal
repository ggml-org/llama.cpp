// Hyper-Connections (HC) and PLE (blk.1) fused Metal kernels

// Grouped RMSNorm over each of the 4 HC streams [T, 4, 2048] -> buf_xn [T, 8192] F32 (+ optional F16)
// Grid: (4, T, 1), Threads: (256, 1, 1)
kernel void kernel_hc_norm(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const char     * trunk_buf [[buffer(1)]],
        device const float    * res_hc    [[buffer(2)]],
        device       float    * dst_xn    [[buffer(3)]],
        device       half     * dst_xn_h  [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint t = tgpig.y;
    if (t >= args.n_tokens) return;

    device const float * x = res_hc + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    device const float * w = (device const float *) (trunk_buf + args.w_norm_off) + s * Q4M_N_EMBD;
    device       float * y = dst_xn + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;

    float sum2 = 0.0f;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        const float v = x[i];
        sum2 += v * v;
    }

    threadgroup float sg_sums[8];
    const float tot = tg_sum8(sum2, sg_sums, sg_id, lane);
    const float inv_rms = rsqrt(tot / float(Q4M_N_EMBD) + args.eps);

    if (args.xn_mode == 2u) {
        device half * yh = dst_xn_h + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
        for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
            yh[i] = half(x[i] * inv_rms * w[i]);
        }
    } else if (args.xn_mode == 1u) {
        device half * yh = dst_xn_h + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
        for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
            const float outv = x[i] * inv_rms * w[i];
            y[i]  = outv;
            yh[i] = half(outv);
        }
    } else {
        for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
            y[i] = x[i] * inv_rms * w[i];
        }
    }
}

// Fused HC down_inject (8192 -> 260 or 256) + 1/4 scale + SiLU on lo[0..255]
// Decode/verify GEMV: Grid: (33, T, 1) -> 8 rows/TG, Threads: (64, 1, 1)
// Fast-path Q8_0 / Q4_0 shares x load across 2 rows per half-simdgroup (2x X-reuse)
kernel void kernel_hc_down_inject_silu(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const char     * trunk_buf [[buffer(1)]],
        device const float    * src_xn    [[buffer(2)]],
        device       float    * dst_lo    [[buffer(3)]], // [T, 256]
        device       float    * dst_inj   [[buffer(4)]], // [T, 4]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    const uint n_total = args.has_inject ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;
    if (r0 >= n_total) return;

    device const float * x = src_xn + (ulong) tok * Q4M_HC_DIM;
    const bool use_merged = (args.has_merged_down_inj != 0u) || (r0 + 1u < Q4M_HC_LR);
    const uint n_rows = (args.has_inject && args.has_merged_down_inj) ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;

    float a0 = 0.0f;
    float a1 = 0.0f;

    if (use_merged && args.down_dtype == Q4M_TYPE_Q8_0) {
        constexpr uint nb = Q4M_HC_DIM / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const char * w = trunk_buf + args.w_down_off;
        device const uint4 * qs_base = (device const uint4 *) w;
        device const half  * sc_base = (device const half  *) (w + (ulong) n_rows * nb * 32ul);
        device const uint4 * q0 = qs_base + (ulong) r0 * nb * 2u;
        device const uint4 * q1 = q0 + nb * 2u;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const half  * d1 = d0 + nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q8_0_soa_h4(q0[ib * 2u], q0[ib * 2u + 1u], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            a1 += dot_q8_0_soa_h4(q1[ib * 2u], q1[ib * 2u + 1u], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if (use_merged && args.down_dtype == Q4M_TYPE_Q4_0) {
        constexpr uint nb = Q4M_HC_DIM / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const char * w = trunk_buf + args.w_down_off;
        device const uint4 * qs_base = (device const uint4 *) w;
        device const half  * sc_base = (device const half  *) (w + (ulong) n_rows * nb * 16ul);
        device const uint4 * q0 = qs_base + (ulong) r0 * nb;
        device const uint4 * q1 = q0 + nb;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const half  * d1 = d0 + nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q4_0_soa_h4(q0[ib], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            a1 += dot_q4_0_soa_h4(q1[ib], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else {
        for (uint k = 0; k < 2u; ++k) {
            const uint r = r0 + k;
            float v = 0.0f;
            if (args.has_merged_down_inj || r < Q4M_HC_LR) {
                v = dot_row_lane16(trunk_buf + args.w_down_off, args.down_dtype, Q4M_HC_DIM, n_rows, r, x, lane16);
            } else {
                v = dot_row_lane16(trunk_buf + args.w_inj_off, args.inj_dtype, Q4M_HC_DIM, Q4M_HC_MULT, r - Q4M_HC_LR, x, lane16);
            }
            if (k == 0u) a0 = v; else a1 = v;
        }
    }

    if (lane16 == 0u) {
        a0 *= 0.25f;
        a1 *= 0.25f;
        if (r0 < Q4M_HC_LR) {
            dst_lo[(ulong) tok * Q4M_HC_LR + r0]      = q4m_silu(a0);
            dst_lo[(ulong) tok * Q4M_HC_LR + r0 + 1u] = q4m_silu(a1);
        } else {
            dst_inj[(ulong) tok * Q4M_HC_MULT + (r0 - Q4M_HC_LR)]      = a0;
            dst_inj[(ulong) tok * Q4M_HC_MULT + (r0 + 1u - Q4M_HC_LR)] = a1;
        }
    }
}

// SoA 8x8 simdgroup_float8x8 MMA HC down+inject+SiLU for T = 2..8 (merged Q8_0 / Q4_0, pure FP32 acc)
// Grid: (ceil(n_total/16), 1, 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_hc_down_inject_silu_mma_t(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const char     * trunk_buf [[buffer(1)]],
        device const float    * src_xn    [[buffer(2)]],
        device       float    * dst_lo    [[buffer(3)]],
        device       float    * dst_inj   [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_HC_DIM / 32u;

    const uint n_rows = (args.has_inject && args.has_merged_down_inj) ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;
    const short fm    = q4m_mma_lane_fm(lane);
    const short fn    = q4m_mma_lane_fn(lane);
    const uint  i01   = tgpig.x * 16u;

    device const char * w      = trunk_buf + args.w_down_off;
    device const half * sc_all = (device const half *) (w + (ulong) n_rows * nb * Q::qs_bytes_per_blk);

    device const char * qs_row[NT];
    device const half * sc_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), n_rows - 1u);
        qs_row[t] = w + (ulong) r * nb * Q::qs_bytes_per_blk;
        sc_row[t] = sc_all + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint tok = min(uint(fn + e), args.n_tokens - 1u);
        y[e] = (device const float2 *) (src_xn + (ulong) tok * Q4M_HC_DIM + Q::b_off(fm));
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

    if (r0 < n_rows && r1 < args.n_tokens) {
        const float v = sum * 0.25f;
        if (r0 < Q4M_HC_LR) {
            dst_lo[(ulong) r1 * Q4M_HC_LR + r0] = q4m_silu(v);
        } else {
            dst_inj[(ulong) r1 * Q4M_HC_MULT + (r0 - Q4M_HC_LR)] = v;
        }
    }
}

template [[host_name("kernel_hc_down_inject_silu_mma_q8_0")]] kernel void kernel_hc_down_inject_silu_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_hc &, device const char *, device const float *, device float *, device float *, uint2, ushort, ushort);
template [[host_name("kernel_hc_down_inject_silu_mma_q4_0")]] kernel void kernel_hc_down_inject_silu_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_hc &, device const char *, device const float *, device float *, device float *, uint2, ushort, ushort);

// Prefill epilogue for GEMM-computed lo_inject: scale by 1/4, apply SiLU to lo[0..255], copy inject[0..3]
// Grid: (1, T, 1), Threads: (260 -> 256, 1, 1)
kernel void kernel_hc_scale_silu(
        constant q4m_kargs_hc & args       [[buffer(0)]],
        device const float    * src_lo_inj [[buffer(1)]], // [T, 260] or [T, 256]
        device       float    * dst_lo     [[buffer(2)]], // [T, 256]
        device       float    * dst_inj    [[buffer(3)]], // [T, 4]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint stride = args.has_merged_down_inj ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;
    const float v = src_lo_inj[(ulong) tok * stride + tid] * 0.25f;
    dst_lo[(ulong) tok * Q4M_HC_LR + tid] = q4m_silu(v);

    if (args.has_inject && tid < Q4M_HC_MULT) {
        if (args.has_merged_down_inj) {
            dst_inj[(ulong) tok * Q4M_HC_MULT + tid] = src_lo_inj[(ulong) tok * stride + Q4M_HC_LR + tid] * 0.25f;
        } else {
            dst_inj[(ulong) tok * Q4M_HC_MULT + tid] *= 0.25f;
        }
    }
}

// Prefill epilogue for GEMM-computed hc_up gate logits: 0.25 * sum_{s=0..3} sigmoid(gate[s, d]) * xn[s, d]
// Grid: (Q4M_N_EMBD/256 = 8, T, 1), Threads: (256, 1, 1)
kernel void kernel_hc_up_mix_epilogue(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const float    * src_gate  [[buffer(1)]], // [T, 8192]
        device const half     * src_xn_h  [[buffer(2)]], // [T, 8192] F16
        device       float    * dst_mixed [[buffer(3)]], // [T, 2048]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint d   = tgpig.x * 256u + tid;
    const uint tok = tgpig.y;
    if (d >= Q4M_N_EMBD || tok >= args.n_tokens) return;

    device const float * g_t = src_gate + (ulong) tok * Q4M_HC_DIM + d;
    device const half  * x_t = src_xn_h + (ulong) tok * Q4M_HC_DIM + d;
    const float sum = float(x_t[0u * Q4M_N_EMBD]) * q4m_sigmoid(g_t[0u * Q4M_N_EMBD])
                    + float(x_t[1u * Q4M_N_EMBD]) * q4m_sigmoid(g_t[1u * Q4M_N_EMBD])
                    + float(x_t[2u * Q4M_N_EMBD]) * q4m_sigmoid(g_t[2u * Q4M_N_EMBD])
                    + float(x_t[3u * Q4M_N_EMBD]) * q4m_sigmoid(g_t[3u * Q4M_N_EMBD]);
    dst_mixed[(ulong) tok * Q4M_N_EMBD + d] = sum * 0.25f;
}

// Fused HC up (256 -> 8192) + sigmoid(gate)*xn + 4-stream mean -> mixed[T, 2048]
// Zero gate[8192] DRAM write!
// Grid: (256, T, 1) -> 8 dims d per TG, Threads: (64, 1, 1) -> 8 groups of 8 lanes (1 Q8_0/Q4_0 block per lane!)
kernel void kernel_hc_up_mix(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const char     * trunk_buf [[buffer(1)]],
        device const float    * src_lo    [[buffer(2)]], // [T, 256]
        device const float    * src_xn    [[buffer(3)]], // [T, 8192]
        device       float    * dst_mixed [[buffer(4)]], // [T, 2048]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint grp8  = lane >> 3;        // 0..3 within simdgroup
    const uint lane8 = lane & 7u;        // 0..7 (8 blocks of 32 = 256 = Q4M_HC_LR!)
    const uint d     = tgpig.x * 8u + sg_id * 4u + grp8;
    if (d >= Q4M_N_EMBD) return;

    device const float4 * x4 = (device const float4 *) (src_lo + (ulong) tok * Q4M_HC_LR);
    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
    load_x8_h4(x4 + lane8 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);

    device const char * w_base = trunk_buf + args.w_up_off;
    constexpr uint nb = Q4M_HC_LR / 32u; // 8

    float g[4];
    if (args.up_dtype == Q4M_TYPE_Q8_0) {
        device const uint4 * qs_base = (device const uint4 *) w_base;
        device const half  * sc_base = (device const half  *) (w_base + (ulong) Q4M_HC_DIM * nb * 32u);
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            const ulong b_idx = (ulong) row * nb + lane8;
            float dot_v = dot_q8_0_soa_h4(qs_base[b_idx * 2u], qs_base[b_idx * 2u + 1u], float(sc_base[b_idx]),
                                          x0, x1, x2, x3, x4v, x5, x6, x7);
            g[s] = simd_sum8(dot_v);
        }
    } else if (args.up_dtype == Q4M_TYPE_Q4_0) {
        const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
        device const uint4 * qs_base = (device const uint4 *) w_base;
        device const half  * sc_base = (device const half  *) (w_base + (ulong) Q4M_HC_DIM * nb * 16u);
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            const ulong b_idx = (ulong) row * nb + lane8;
            float dot_v = dot_q4_0_soa_h4(qs_base[b_idx], float(sc_base[b_idx]),
                                          x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            g[s] = simd_sum8(dot_v);
        }
    } else if (args.up_dtype == Q4M_TYPE_IQ4_NL) {
        device const uint4 * qs_base = (device const uint4 *) w_base;
        device const half  * sc_base = (device const half  *) (w_base + (ulong) Q4M_HC_DIM * nb * 16u);
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            const ulong b_idx = (ulong) row * nb + lane8;
            float dot_v = dot_iq4_nl_soa_h4(qs_base[b_idx], float(sc_base[b_idx]),
                                            x0, x1, x2, x3, x4v, x5, x6, x7);
            g[s] = simd_sum8(dot_v);
        }
    } else if (args.up_dtype == Q4M_TYPE_Q6_K) {
        device const float * xf = src_lo + (ulong) tok * Q4M_HC_LR;
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            device const block_q6_K * b = (device const block_q6_K *) w_base + row;
            half4 wreg[8];
            dequant_q6_K_blk32(b, lane8, wreg);
            float acc = 0.0f;
            for (uint i = 0; i < 8u; ++i) {
                acc += dot(float4(wreg[i]), ((device const float4 *) (xf + lane8 * 32u))[i]);
            }
            g[s] = simd_sum8(acc);
        }
    } else if (args.up_dtype == Q4M_TYPE_BF16) {
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            device const ushort4 * w4 = (device const ushort4 *) w_base + (ulong) row * 64u + lane8 * 8u;
            float acc = 0.0f;
            for (uint i = 0; i < 8u; ++i) {
                acc += dot(bf16x4_to_f32x4(w4[i]), x4[lane8 * 8u + i]);
            }
            g[s] = simd_sum8(acc);
        }
    } else if (args.up_dtype == Q4M_TYPE_F16) {
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            device const half4 * w4 = (device const half4 *) w_base + (ulong) row * 64u + lane8 * 8u;
            float acc = 0.0f;
            for (uint i = 0; i < 8u; ++i) {
                acc += dot(float4(w4[i]), x4[lane8 * 8u + i]);
            }
            g[s] = simd_sum8(acc);
        }
    } else {
        // F32 fallback
        for (uint s = 0; s < 4u; ++s) {
            const uint row = s * Q4M_N_EMBD + d;
            device const float4 * w4 = (device const float4 *) w_base + (ulong) row * 64u + lane8 * 8u;
            float acc = 0.0f;
            for (uint i = 0; i < 8u; ++i) {
                acc += dot(w4[i], x4[lane8 * 8u + i]);
            }
            g[s] = simd_sum8(acc);
        }
    }

    if (lane8 == 0u) {
        device const float * xn_t = src_xn + (ulong) tok * Q4M_HC_DIM + d;
        float sum = xn_t[0u * Q4M_N_EMBD] * q4m_sigmoid(g[0])
                  + xn_t[1u * Q4M_N_EMBD] * q4m_sigmoid(g[1])
                  + xn_t[2u * Q4M_N_EMBD] * q4m_sigmoid(g[2])
                  + xn_t[3u * Q4M_N_EMBD] * q4m_sigmoid(g[3]);
        dst_mixed[(ulong) tok * Q4M_N_EMBD + d] = sum * 0.25f;
    }
}

// SoA 8x8 simdgroup_float8x8 MMA HC up_mix for ALL T >= 2 (Q8_0 / Q4_0, pure FP32 acc, SINGLE barrier!)
// K = 256 (nb = 8 = 2 blocks/simdgroup); NT = 1 (8 dims/TG), accumulates all 4 streams before 1 barrier.
// Grid: (2048/8 = 256, ceil(T/8), 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_hc_up_mix_mma_t(
        constant q4m_kargs_hc & args      [[buffer(0)]],
        device const char     * trunk_buf [[buffer(1)]],
        device const float    * src_lo    [[buffer(2)]], // [T, 256]
        device const float    * src_xn    [[buffer(3)]], // [T, 8192]
        device       float    * dst_mixed [[buffer(4)]], // [T, 2048]
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr uint  nb  = Q4M_HC_LR / 32u; // 8 == 2 blocks per simdgroup

    const uint  t_base = tgpig.y * 8u;
    if (t_base >= args.n_tokens) return;

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 8u;

    // Preload both K-blocks (ib0 = sg_id, ib1 = sg_id + 4) of src_lo ONCE and reuse across all 4 streams
    float2 b0_0[2], b1_0[2], b0_1[2], b1_1[2];
    const uint ib0 = uint(sg_id);
    const uint ib1 = ib0 + NSG;
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint tok = min(t_base + uint(fn + e), args.n_tokens - 1u);
        device const float2 * ye = (device const float2 *) (src_lo + (ulong) tok * Q4M_HC_LR + Q::b_off(fm));
        b0_0[e] = ye[ib0 * 16u];
        b1_0[e] = Q::prep_b1(ye[ib0 * 16u + Q::b1]);
        b0_1[e] = ye[ib1 * 16u];
        b1_1[e] = Q::prep_b1(ye[ib1 * 16u + Q::b1]);
    }

    device const char * w      = trunk_buf + args.w_up_off;
    device const half * sc_all = (device const half *) (w + (ulong) Q4M_HC_DIM * nb * Q::qs_bytes_per_blk);

    float acc[4][2];
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        const uint r = s * Q4M_N_EMBD + i01 + uint(fm);
        device const char * qs_row = w + (ulong) r * nb * Q::qs_bytes_per_blk;
        device const half * sc_row = sc_all + (ulong) r * nb;

        const typename Q::quants q0 = Q::prep(Q::load_soa(qs_row, ib0, fn));
        const float d0              = float(sc_row[ib0]);
        const typename Q::quants q1 = Q::prep(Q::load_soa(qs_row, ib1, fn));
        const float d1              = float(sc_row[ib1]);

        simdgroup_float8x8 mp0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (short st = 0; st < 4; ++st) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(st) ? b1_0[0] : b0_0[0];
            const float2 v1 = Q::b1_step(st) ? b1_0[1] : b0_0[1];
            mb.thread_elements()[0] = Q::y_step(st) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(st) ? v1.y : v1.x;
            const half2 h = Q::frag(q0, st);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            simdgroup_multiply_accumulate(mp0, ma, mb, mp0);
        }

        simdgroup_float8x8 mp1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (short st = 0; st < 4; ++st) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(st) ? b1_1[0] : b0_1[0];
            const float2 v1 = Q::b1_step(st) ? b1_1[1] : b0_1[1];
            mb.thread_elements()[0] = Q::y_step(st) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(st) ? v1.y : v1.x;
            const half2 h = Q::frag(q1, st);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            simdgroup_multiply_accumulate(mp1, ma, mb, mp1);
        }

        acc[s][0] = fma(d1, mp1.thread_elements()[0], d0 * mp0.thread_elements()[0]);
        acc[s][1] = fma(d1, mp1.thread_elements()[1], d0 * mp0.thread_elements()[1]);
    }

    threadgroup float red[NSG * 4 * 64]; // 4 KB static TG SRAM
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        red[(sg_id * 4u + s) * 64u + 2u * lane + 0u] = acc[s][0];
        red[(sg_id * 4u + s) * 64u + 2u * lane + 1u] = acc[s][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint idx = sg_id * 32u + lane;
    if (idx < 64u) {
        const ushort l_out = ushort(idx >> 1);
        const uint   e_out = idx & 1u;
        const uint   d_out = i01 + uint(q4m_mma_lane_fm(l_out));
        const uint   r1    = t_base + uint(q4m_mma_lane_fn(l_out)) + e_out;
        if (r1 < args.n_tokens) {
            device const float * xn_t = src_xn + (ulong) r1 * Q4M_HC_DIM + d_out;
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 4u; ++s) {
                const float g = red[(0u * 4u + s) * 64u + idx] + red[(1u * 4u + s) * 64u + idx]
                              + red[(2u * 4u + s) * 64u + idx] + red[(3u * 4u + s) * 64u + idx];
                tot += xn_t[s * Q4M_N_EMBD] * q4m_sigmoid(g);
            }
            dst_mixed[(ulong) r1 * Q4M_N_EMBD + d_out] = tot * 0.25f;
        }
    }
}

template [[host_name("kernel_hc_up_mix_mma_q8_0")]] kernel void kernel_hc_up_mix_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_hc &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);
template [[host_name("kernel_hc_up_mix_mma_q4_0")]] kernel void kernel_hc_up_mix_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_hc &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);

// Standalone HC combine (used after prefill GEMM output):
// res_hc[t, s, d] += block_out[t, d] * (2 * sigmoid(inject[t, s]))
// Grid: (8, T, 1), Threads: (256, 1, 1)
kernel void kernel_hc_combine(
        constant q4m_kargs_embd & args      [[buffer(0)]],
        device const float      * block_out [[buffer(1)]],
        device const float      * inject    [[buffer(2)]],
        device       float      * res_hc    [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint d = tgpig.x * 256u + tid;
    const uint t = tgpig.y;
    if (t >= args.n_tokens || d >= Q4M_N_EMBD) return;

    const float bo = block_out[(ulong) t * Q4M_N_EMBD + d];
    q4m_hc_combine_2rows(res_hc, inject, t, d, false, bo, 0.0f);
}

// PLE Step 1: Grouped RMSNorm(key, query) -> per-stream dot/signed-sqrt/sigmoid gate -> gated[T, 8192] & normalized[T, 8192]
// Grid: (4, T, 1), Threads: (256, 1, 1)
kernel void kernel_ple_gate_norm(
        constant q4m_kargs_ple & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device const float     * ple_key   [[buffer(2)]], // [T, 8192]
        device const float     * ple_val   [[buffer(3)]], // [T, 2048]
        device const float     * res_hc    [[buffer(4)]], // [T, 8192]
        device       float     * dst_gated [[buffer(5)]], // [T, 8192]
        device       float     * dst_norm  [[buffer(6)]], // [T, 8192]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint t = tgpig.y;
    if (t >= args.n_tokens) return;

    device const float * kp = ple_key + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    device const float * qp = res_hc  + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    device const float * vp = ple_val + (ulong) t * Q4M_N_EMBD;

    device const float * wk = (device const float *) (trunk_buf + args.norm_key_off)   + s * Q4M_N_EMBD;
    device const float * wq = (device const float *) (trunk_buf + args.norm_query_off) + s * Q4M_N_EMBD;
    device const float * wc = (device const float *) (trunk_buf + args.norm_conv_off)  + s * Q4M_N_EMBD;

    threadgroup float sg_tmp[8];

    float k2 = 0.0f;
    float q2 = 0.0f;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        k2 += kp[i] * kp[i];
        q2 += qp[i] * qp[i];
    }
    const float inv_k = rsqrt(tg_sum8(k2, sg_tmp, sg_id, lane) / float(Q4M_N_EMBD) + args.eps);
    const float inv_q = rsqrt(tg_sum8(q2, sg_tmp, sg_id, lane) / float(Q4M_N_EMBD) + args.eps);

    float dot_kq = 0.0f;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        dot_kq += (kp[i] * inv_k * wk[i]) * (qp[i] * inv_q * wq[i]);
    }
    const float s_val = tg_sum8(dot_kq, sg_tmp, sg_id, lane) * rsqrt(float(Q4M_N_EMBD));
    const float mag   = sqrt(max(abs(s_val), 1e-6f));
    const float sgn   = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    const float gate  = q4m_sigmoid(sgn * mag);

    float g2 = 0.0f;
    device float * gd = dst_gated + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        const float gv = vp[i] * gate;
        gd[i] = gv;
        g2 += gv * gv;
    }
    const float inv_g = rsqrt(tg_sum8(g2, sg_tmp, sg_id, lane) / float(Q4M_N_EMBD) + args.eps);

    device float * nd = dst_norm + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        nd[i] = gd[i] * inv_g * wc[i];
    }
}

// PLE Step 2: Causal dilated depthwise conv1d (K=4, dil=3, hist=9, ch=8192) + SiLU + residual add into res_hc + state update
// Grid: (32, 1, 1) -> 256 channels/TG (32 * 256 = 8192), Threads: (256, 1, 1)
kernel void kernel_ple_conv_add(
        constant q4m_kargs_ple & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device       char      * state_buf [[buffer(2)]],
        device const float     * src_gated [[buffer(3)]], // [T, 8192]
        device const float     * src_norm  [[buffer(4)]], // [T, 8192]
        device       float     * res_hc    [[buffer(5)]], // [T, 8192]
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]]) {
    const uint ch = tgpig * 256u + tid;
    if (ch >= Q4M_HC_DIM) return;

    const float4 w = (args.conv1d_dtype == Q4M_TYPE_F16)
        ? float4(((device const half4 *) (trunk_buf + args.conv1d_off))[ch])
        : ((device const float4 *) (trunk_buf + args.conv1d_off))[ch];

    // conv_st layout: [Q4M_PLE_CONV_HIST (9), Q4M_HC_DIM (8192)] F32 (oldest-first)
    device float * conv_st = (device float *) (state_buf + args.conv_st_off);

    const uint T = args.n_tokens;
    for (uint t = 0; t < T; ++t) {
        // taps at t - 9, t - 6, t - 3, t
        const float x3 = src_norm[(ulong) t * Q4M_HC_DIM + ch];
        const float x2 = (t >= 3u) ? src_norm[(ulong) (t - 3u) * Q4M_HC_DIM + ch] : conv_st[(6u + t) * Q4M_HC_DIM + ch];
        const float x1 = (t >= 6u) ? src_norm[(ulong) (t - 6u) * Q4M_HC_DIM + ch] : conv_st[(3u + t) * Q4M_HC_DIM + ch];
        const float x0 = (t >= 9u) ? src_norm[(ulong) (t - 9u) * Q4M_HC_DIM + ch] : conv_st[(0u + t) * Q4M_HC_DIM + ch];

        const float cv = q4m_silu(w.x * x0 + w.y * x1 + w.z * x2 + w.w * x3);
        res_hc[(ulong) t * Q4M_HC_DIM + ch] += src_gated[(ulong) t * Q4M_HC_DIM + ch] + cv;
    }

    // Optional per-token snapshot of 9-tap PLE conv history for O(1) speculative rollback
    if (args.snap_enable != 0u) {
        for (uint t = 0; t < T; ++t) {
            const uint slot = (args.snap_ring_idx + t) % Q4M_GDN_SNAP_SLOTS;
            device float * snap = (device float *) (state_buf + args.conv_snap_off)
                                + (ulong) slot * Q4M_PLE_CONV_HIST * Q4M_HC_DIM;
            const uint n_new = t + 1u;
            for (uint h = 0; h < Q4M_PLE_CONV_HIST; ++h) {
                const int src_t = int(n_new) - int(Q4M_PLE_CONV_HIST) + int(h);
                snap[h * Q4M_HC_DIM + ch] = (src_t >= 0)
                    ? src_norm[(ulong) uint(src_t) * Q4M_HC_DIM + ch]
                    : conv_st[(h + n_new) * Q4M_HC_DIM + ch];
            }
        }
    }

    // Update 9-tap conv history
    if (T < Q4M_PLE_CONV_HIST) {
        for (uint h = 0; h < Q4M_PLE_CONV_HIST - T; ++h) {
            conv_st[h * Q4M_HC_DIM + ch] = conv_st[(h + T) * Q4M_HC_DIM + ch];
        }
        for (uint h = Q4M_PLE_CONV_HIST - T; h < Q4M_PLE_CONV_HIST; ++h) {
            conv_st[h * Q4M_HC_DIM + ch] = src_norm[(ulong) (T - Q4M_PLE_CONV_HIST + h) * Q4M_HC_DIM + ch];
        }
    } else {
        for (uint h = 0; h < Q4M_PLE_CONV_HIST; ++h) {
            conv_st[h * Q4M_HC_DIM + ch] = src_norm[(ulong) (T - Q4M_PLE_CONV_HIST + h) * Q4M_HC_DIM + ch];
        }
    }
}

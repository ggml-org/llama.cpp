// Fused MoE for Qwen4-35B-A3B (256 experts, top-8 active + 1 shared expert, ff=512)
// - High-occupancy 65-TG x 32-lane coalesced router logits + 1-TG softmax/top-8 + dedup
// - Templated Gate+Up+SwiGLU (1 row/half-sg, TG IQ4_NL LUT, expert-ID dedup for T=2..4)
// - Templated Down+HC-combine (2x X-reuse, TG IQ4_NL LUT, F32 block acc)

template <uint Dtype>
inline float router_dot_1tok(device const char * base, ulong row_off4, device const float4 * x4, uint lane) {
    constexpr uint n4 = Q4M_N_EMBD / 4u;
    float a = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 w;
        if constexpr (Dtype == Q4M_TYPE_F32)       w = ((device const float4 *) base)[row_off4 + i];
        else if constexpr (Dtype == Q4M_TYPE_BF16) w = bf16x4_to_f32x4(((device const ushort4 *) base)[row_off4 + i]);
        else                                       w = float4(((device const half4 *) base)[row_off4 + i]);
        a += dot(w, x4[i]);
    }
    return simd_sum(a);
}

template <uint Dtype, uint NT>
inline void router_dot_mt(device const char * base, ulong row_off4, device const float * src_x, uint lane, thread float (&a)[NT]) {
    constexpr uint n4 = Q4M_N_EMBD / 4u;
    #pragma unroll
    for (uint t = 0; t < NT; ++t) a[t] = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 w;
        if constexpr (Dtype == Q4M_TYPE_F32)       w = ((device const float4 *) base)[row_off4 + i];
        else if constexpr (Dtype == Q4M_TYPE_BF16) w = bf16x4_to_f32x4(((device const ushort4 *) base)[row_off4 + i]);
        else                                       w = float4(((device const half4 *) base)[row_off4 + i]);
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            a[t] += dot(w, ((device const float4 *) (src_x + (ulong) t * Q4M_N_EMBD))[i]);
        }
    }
}

// Kernel 1a: High-occupancy Router Logits [2048 -> 256] + Parallel Shared Expert Gate
// Grid: (65, T, 1) -> TGs 0..63 = 4 experts/TG (32 lanes/expert), TG 64 = sh_gate
// Threads: (128, 1, 1) -> 4 simdgroups
kernel void kernel_moe_router_logits(
        constant q4m_kargs_moe & args        [[buffer(0)]],
        device const char      * trunk_buf   [[buffer(1)]],
        device const float     * src_x       [[buffer(2)]], // [T, 2048]
        device       float     * dst_logits  [[buffer(3)]], // [T, 256]
        device       float     * dst_weights [[buffer(4)]], // [T, 9] (writes slot 8 = sh_gate)
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    device const float4 * x4 = (device const float4 *) (src_x + (ulong) tok * Q4M_N_EMBD);
    constexpr uint n4 = Q4M_N_EMBD / 4u;

    if (tgpig.x == 64u) {
        if (sg_id != 0u) return;
        device const char * sw = trunk_buf + args.sh_gate_off;
        float sh;
        if (args.sh_gate_dtype == Q4M_TYPE_F32)       sh = router_dot_1tok<Q4M_TYPE_F32>(sw, 0ul, x4, lane);
        else if (args.sh_gate_dtype == Q4M_TYPE_BF16) sh = router_dot_1tok<Q4M_TYPE_BF16>(sw, 0ul, x4, lane);
        else                                          sh = router_dot_1tok<Q4M_TYPE_F16>(sw, 0ul, x4, lane);
        if (lane == 0u) {
            dst_weights[(ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED] = q4m_sigmoid(sh);
        }
        return;
    }

    const uint r = tgpig.x * 4u + sg_id;
    device const char * rw = trunk_buf + args.router_off;
    float a;
    if (args.router_dtype == Q4M_TYPE_F32)       a = router_dot_1tok<Q4M_TYPE_F32>(rw, (ulong) r * n4, x4, lane);
    else if (args.router_dtype == Q4M_TYPE_BF16) a = router_dot_1tok<Q4M_TYPE_BF16>(rw, (ulong) r * n4, x4, lane);
    else                                         a = router_dot_1tok<Q4M_TYPE_F16>(rw, (ulong) r * n4, x4, lane);
    if (lane == 0u) {
        dst_logits[(ulong) tok * Q4M_N_EXPERT + r] = a;
    }
}

// Weight-shared Multi-Token Router Logits (compile-time NT = 2, 3, 4, 65 TGs x 32-lane coalesced)
// Grid: (65, 1, 1), Threads: (128, 1, 1)
template <uint NT>
kernel void kernel_moe_router_logits_mt_t(
        constant q4m_kargs_moe & args        [[buffer(0)]],
        device const char      * trunk_buf   [[buffer(1)]],
        device const float     * src_x       [[buffer(2)]],
        device       float     * dst_logits  [[buffer(3)]],
        device       float     * dst_weights [[buffer(4)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    constexpr uint n4 = Q4M_N_EMBD / 4u;

    if (tgpig.x == 64u) {
        if (sg_id != 0u) return;
        float sh[NT];
        device const char * sw = trunk_buf + args.sh_gate_off;
        if (args.sh_gate_dtype == Q4M_TYPE_F32)       router_dot_mt<Q4M_TYPE_F32,  NT>(sw, 0ul, src_x, lane, sh);
        else if (args.sh_gate_dtype == Q4M_TYPE_BF16) router_dot_mt<Q4M_TYPE_BF16, NT>(sw, 0ul, src_x, lane, sh);
        else                                          router_dot_mt<Q4M_TYPE_F16,  NT>(sw, 0ul, src_x, lane, sh);
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            const float sv = simd_sum(sh[t]);
            if (lane == 0u) {
                dst_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED] = q4m_sigmoid(sv);
            }
        }
        return;
    }

    const uint r = tgpig.x * 4u + sg_id;
    float a[NT];
    device const char * rw = trunk_buf + args.router_off;
    if (args.router_dtype == Q4M_TYPE_F32)       router_dot_mt<Q4M_TYPE_F32,  NT>(rw, (ulong) r * n4, src_x, lane, a);
    else if (args.router_dtype == Q4M_TYPE_BF16) router_dot_mt<Q4M_TYPE_BF16, NT>(rw, (ulong) r * n4, src_x, lane, a);
    else                                         router_dot_mt<Q4M_TYPE_F16,  NT>(rw, (ulong) r * n4, src_x, lane, a);

    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        const float v = simd_sum(a[t]);
        if (lane == 0u) {
            dst_logits[(ulong) t * Q4M_N_EXPERT + r] = v;
        }
    }
}

template [[host_name("kernel_moe_router_logits_mt_t2")]] kernel void kernel_moe_router_logits_mt_t<2u>(
        constant q4m_kargs_moe &, device const char *, device const float *, device float *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_router_logits_mt_t3")]] kernel void kernel_moe_router_logits_mt_t<3u>(
        constant q4m_kargs_moe &, device const char *, device const float *, device float *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_router_logits_mt_t4")]] kernel void kernel_moe_router_logits_mt_t<4u>(
        constant q4m_kargs_moe &, device const char *, device const float *, device float *, device float *, uint2, uint, uint);

// Kernel 1b: Softmax + Top-8 + Norm/Scale over 256 router logits
// Grid: (T, 1, 1), Threads: (256, 1, 1)
kernel void kernel_moe_router_topk(
        constant q4m_kargs_moe & args        [[buffer(0)]],
        device const float     * src_logits  [[buffer(1)]], // [T, 256]
        device       uint32_t  * dst_ids     [[buffer(2)]], // [T, 8]
        device       float     * dst_weights [[buffer(3)]], // [T, 9]
        uint  tok   [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    if (tok >= args.n_tokens) return;

    threadgroup float s_prob[Q4M_N_EXPERT];
    threadgroup float sg_tmp[8];

    const float logit = src_logits[(ulong) tok * Q4M_N_EXPERT + tid];

    const float gmax = tg_max8(logit, sg_tmp, sg_id, lane);

    const float ev = exp(logit - gmax);
    const float esum = tg_sum8(ev, sg_tmp, sg_id, lane);
    s_prob[tid] = ev / esum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t top_i[Q4M_N_EXPERT_USED];
        float    top_v[Q4M_N_EXPERT_USED];
        float    wsum = 0.0f;

        for (uint k = 0; k < Q4M_N_EXPERT_USED; ++k) {
            float best_v = -1.0f;
            uint  best_i = 0u;
            for (uint i = 0; i < Q4M_N_EXPERT; ++i) {
                const float p = s_prob[i];
                if (p > best_v) {
                    best_v = p;
                    best_i = i;
                }
            }
            top_i[k] = best_i;
            top_v[k] = best_v;
            s_prob[best_i] = -2.0f;
            wsum += best_v;
        }

        const float inv_sum = args.w_scale / max(wsum, 6.103515625e-5f);
        device uint32_t * out_i = dst_ids     + (ulong) tok * Q4M_N_EXPERT_USED;
        device float    * out_w = dst_weights + (ulong) tok * Q4M_N_EXPERT_SLOTS;
        for (uint k = 0; k < Q4M_N_EXPERT_USED; ++k) {
            out_i[k] = top_i[k];
            out_w[k] = top_v[k] * inv_sum;
        }
    }
}

// Kernel 1c: Deduplicate routed expert IDs across T = 2..4 verify tokens
// Grid: (1, 1, 1), Threads: (32, 1, 1)
kernel void kernel_moe_router_dedup(
        constant q4m_kargs_moe & args    [[buffer(0)]],
        device const uint32_t  * src_ids [[buffer(1)]], // [T, 8]
        device       q4m_moe_dedup * dedup [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int16_t exp_to_u[Q4M_N_EXPERT];
    for (uint i = tid; i < Q4M_N_EXPERT; i += 32u) {
        exp_to_u[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cnt = 0u;
        const uint T = min(args.n_tokens, 4u);
        for (uint t = 0; t < T; ++t) {
            device const uint32_t * ids = src_ids + (ulong) t * Q4M_N_EXPERT_USED;
            for (uint s = 0; s < Q4M_N_EXPERT_USED; ++s) {
                const uint e = ids[s];
                int16_t u = exp_to_u[e];
                if (u < 0) {
                    u = int16_t(cnt++);
                    exp_to_u[e] = u;
                    dedup->uniq_exp[(uint) u]  = e;
                    dedup->uniq_mask[(uint) u] = (1u << t);
                    dedup->uniq_slot[(uint) u * 4u + t] = s;
                } else {
                    dedup->uniq_mask[(uint) u] |= (1u << t);
                    dedup->uniq_slot[(uint) u * 4u + t] = s;
                }
            }
        }
        dedup->uniq_cnt = cnt;
    }
}

inline ulong expert_slice_bytes(uint dtype, uint K, uint N_rows) {
    if (dtype == Q4M_TYPE_IQ4_NL || dtype == Q4M_TYPE_Q4_0) {
        return (ulong) N_rows * (K / 32u) * 18ul;
    }
    if (dtype == Q4M_TYPE_Q8_0) {
        return (ulong) N_rows * (K / 32u) * 34ul;
    }
    if (dtype == Q4M_TYPE_Q6_K) {
        return (ulong) N_rows * (K / 256u) * 210ul;
    }
    if (dtype == Q4M_TYPE_BF16 || dtype == Q4M_TYPE_F16) {
        return (ulong) N_rows * K * 2ul;
    }
    return (ulong) N_rows * K * 4ul;
}

template <uint Dtype>
inline float dot_1row_lane16_tg(
        device const char      * w_base,
        uint                     K,
        uint                     N_rows,
        uint                     r,
        device const float     * x,
        uint                     lane16,
        threadgroup const half * iq4_lut) {
    float a = 0.0f;
    if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) r * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16ul) + (ulong) r * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a += dot_iq4_nl_soa_h4_tg_f32(qs[ib], float(sc[ib]), iq4_lut, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        return simd_sum16(a);
    } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) r * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16ul) + (ulong) r * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
            a += dot_q4_0_soa_h4(qs[ib], float(sc[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        }
        return simd_sum16(a);
    } else if constexpr (Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) r * nb * 2u;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 32ul) + (ulong) r * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a += dot_q8_0_soa_h4(qs[ib * 2u], qs[ib * 2u + 1u], float(sc[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        return simd_sum16(a);
    } else {
        // Q6_K vectorized float4 dot
        const uint nb = K / 256u;
        device const block_q6_K * bw = (device const block_q6_K *) w_base + (ulong) r * nb;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q6_K * b = bw + ib;
            const float d0 = float(b->d);
            const uint base_x = ib * 256u;
            for (uint n = 0; n < 2u; ++n) {
                for (uint sub = 0; sub < 2u; ++sub) {
                    const uint xoff = base_x + n * 128u + sub * 16u + lane16;
                    const float4 wv = dequant_q6_K_lane16(b, d0, n, sub, lane16);
                    a += dot(wv, float4(x[xoff], x[xoff + 32u], x[xoff + 64u], x[xoff + 96u]));
                }
            }
        }
        return simd_sum16(a);
    }
}

// Multi-token weight-shared 1-row dot for active tokens in `mask` (bit t = 1 -> compute a_t)
template <uint Dtype>
inline void dot_1row_lane16_mask_tg(
        device const char      * w_base,
        uint                     K,
        uint                     N_rows,
        uint                     r,
        device const float     * src_x,
        uint                     mask,
        uint                     lane16,
        threadgroup const half * iq4_lut,
        thread float           & a0,
        thread float           & a1,
        thread float           & a2,
        thread float           & a3) {
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (Dtype == Q4M_TYPE_IQ4_NL || Dtype == Q4M_TYPE_Q4_0 || Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        const ulong qs_mul = (Dtype == Q4M_TYPE_Q8_0) ? 2ul : 1ul;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) r * nb * qs_mul;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * (Dtype == Q4M_TYPE_Q8_0 ? 32ul : 16ul)) + (ulong) r * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 w0, w1, w2, w3, w4, w5, w6, w7;
            if constexpr (Dtype == Q4M_TYPE_IQ4_NL)      unpack_iq4_nl_soa_h4_tg(qs[ib], iq4_lut, w0, w1, w2, w3, w4, w5, w6, w7);
            else if constexpr (Dtype == Q4M_TYPE_Q4_0)   unpack_q4_0_soa_h4(qs[ib], w0, w1, w2, w3, w4, w5, w6, w7);
            else                                         unpack_q8_0_soa_h4(qs[ib * 2u], qs[ib * 2u + 1u], w0, w1, w2, w3, w4, w5, w6, w7);
            const float d = float(sc[ib]);
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                if (mask & (1u << t)) {
                    a[t] += dot_w8_x8_f32(w0, w1, w2, w3, w4, w5, w6, w7, d, (device const float4 *) (src_x + (ulong) t * K) + ib * 8u);
                }
            }
        }
    } else {
        // Q6_K
        const uint nb = K / 256u;
        device const block_q6_K * bw = (device const block_q6_K *) w_base + (ulong) r * nb;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q6_K * b = bw + ib;
            const float d0 = float(b->d);
            const uint base_x = ib * 256u;
            for (uint n = 0; n < 2u; ++n) {
                for (uint sub = 0; sub < 2u; ++sub) {
                    const uint xoff = base_x + n * 128u + sub * 16u + lane16;
                    const float4 wv = dequant_q6_K_lane16(b, d0, n, sub, lane16);
                    #pragma unroll
                    for (uint t = 0; t < 4u; ++t) {
                        if (mask & (1u << t)) {
                            device const float * xp = src_x + (ulong) t * K + xoff;
                            a[t] += dot(wv, float4(xp[0], xp[32], xp[64], xp[96]));
                        }
                    }
                }
            }
        }
    }
    a0 = (mask & 1u) ? simd_sum16(a[0]) : 0.0f;
    a1 = (mask & 2u) ? simd_sum16(a[1]) : 0.0f;
    a2 = (mask & 4u) ? simd_sum16(a[2]) : 0.0f;
    a3 = (mask & 8u) ? simd_sum16(a[3]) : 0.0f;
}

// Fused gate + up multi-token weight-shared 1-row dot (loads x0..x7 ONCE per active token per block!)
template <uint Dtype>
inline void dot_1row_gu_lane16_mask_tg(
        device const char      * wg_base,
        device const char      * wu_base,
        uint                     K,
        uint                     n_rows_g,
        uint                     n_rows_u,
        uint                     rg,
        uint                     ru,
        device const float     * src_x,
        uint                     mask,
        uint                     lane16,
        threadgroup const half * iq4_lut,
        thread float           & g0, thread float & g1, thread float & g2, thread float & g3,
        thread float           & u0, thread float & u1, thread float & u2, thread float & u3) {
    float g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (Dtype == Q4M_TYPE_IQ4_NL || Dtype == Q4M_TYPE_Q4_0 || Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        const ulong qs_mul = (Dtype == Q4M_TYPE_Q8_0) ? 2ul : 1ul;
        const ulong qs_b   = (Dtype == Q4M_TYPE_Q8_0) ? 32ul : 16ul;
        device const uint4 * qg = (device const uint4 *) wg_base + (ulong) rg * nb * qs_mul;
        device const half  * dg = (device const half  *) (wg_base + (ulong) n_rows_g * nb * qs_b) + (ulong) rg * nb;
        device const uint4 * qu = (device const uint4 *) wu_base + (ulong) ru * nb * qs_mul;
        device const half  * du = (device const half  *) (wu_base + (ulong) n_rows_u * nb * qs_b) + (ulong) ru * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            const float sg = float(dg[ib]);
            const float su = float(du[ib]);
            const uint4 qg0 = qg[ib * qs_mul], qu0 = qu[ib * qs_mul];
            const uint4 qg1 = (Dtype == Q4M_TYPE_Q8_0) ? qg[ib * 2u + 1u] : uint4(0u);
            const uint4 qu1 = (Dtype == Q4M_TYPE_Q8_0) ? qu[ib * 2u + 1u] : uint4(0u);
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                if (mask & (1u << t)) {
                    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                    load_x8_h4((device const float4 *) (src_x + (ulong) t * K) + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                    if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
                        g[t] += dot_iq4_nl_soa_h4_tg_f32(qg0, sg, iq4_lut, x0, x1, x2, x3, x4v, x5, x6, x7);
                        u[t] += dot_iq4_nl_soa_h4_tg_f32(qu0, su, iq4_lut, x0, x1, x2, x3, x4v, x5, x6, x7);
                    } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
                        const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                        g[t] += dot_q4_0_soa_h4(qg0, sg, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                        u[t] += dot_q4_0_soa_h4(qu0, su, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                    } else {
                        g[t] += dot_q8_0_soa_h4(qg0, qg1, sg, x0, x1, x2, x3, x4v, x5, x6, x7);
                        u[t] += dot_q8_0_soa_h4(qu0, qu1, su, x0, x1, x2, x3, x4v, x5, x6, x7);
                    }
                }
            }
        }
    } else {
        // Q6_K
        const uint nb = K / 256u;
        device const block_q6_K * bgw = (device const block_q6_K *) wg_base + (ulong) rg * nb;
        device const block_q6_K * buw = (device const block_q6_K *) wu_base + (ulong) ru * nb;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q6_K * bg = bgw + ib;
            device const block_q6_K * bu = buw + ib;
            const float dg0 = float(bg->d), du0 = float(bu->d);
            const uint base_x = ib * 256u;
            for (uint n = 0; n < 2u; ++n) {
                for (uint sub = 0; sub < 2u; ++sub) {
                    const uint xoff = base_x + n * 128u + sub * 16u + lane16;
                    const float4 wvg = dequant_q6_K_lane16(bg, dg0, n, sub, lane16);
                    const float4 wvu = dequant_q6_K_lane16(bu, du0, n, sub, lane16);
                    #pragma unroll
                    for (uint t = 0; t < 4u; ++t) {
                        if (mask & (1u << t)) {
                            device const float * xp = src_x + (ulong) t * K + xoff;
                            const float4 xv = float4(xp[0], xp[32], xp[64], xp[96]);
                            g[t] += dot(wvg, xv); u[t] += dot(wvu, xv);
                        }
                    }
                }
            }
        }
    }
    g0 = (mask & 1u) ? simd_sum16(g[0]) : 0.0f; u0 = (mask & 1u) ? simd_sum16(u[0]) : 0.0f;
    g1 = (mask & 2u) ? simd_sum16(g[1]) : 0.0f; u1 = (mask & 2u) ? simd_sum16(u[1]) : 0.0f;
    g2 = (mask & 4u) ? simd_sum16(g[2]) : 0.0f; u2 = (mask & 4u) ? simd_sum16(u[2]) : 0.0f;
    g3 = (mask & 8u) ? simd_sum16(g[3]) : 0.0f; u3 = (mask & 8u) ? simd_sum16(u[3]) : 0.0f;
}

// Kernel 2 (Templated fast path for T == 1 or prefill T > 4): Fused Gate + Up + SwiGLU
// Grid: (128, 9, T) -> 4 output rows/TG (1 row of g+u per half-simdgroup)
template <uint GateDtype, uint UpDtype>
kernel void kernel_moe_gate_up_swiglu_t(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * trunk_buf  [[buffer(1)]],
        device const char                 * expert_buf [[buffer(2)]],
        device const float                * src_x      [[buffer(3)]],
        device const uint32_t             * exp_ids    [[buffer(4)]],
        device       float                * dst_mid    [[buffer(5)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint slot = (args.phase_mask == 1u) ? Q4M_N_EXPERT_USED : tgpig.y;
    const uint tok  = tgpig.z;
    if (tok >= args.n_tokens || slot >= Q4M_N_EXPERT_SLOTS) return;

    ulong slot_entry = 0ul;
    uint  exp_id     = 0u;
    if (slot < Q4M_N_EXPERT_USED) {
        if (args.phase_mask == 2u && exp_slots->hit_cnt == 0u) return;
        if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;
        exp_id = exp_ids[(ulong) tok * Q4M_N_EXPERT_USED + slot];
        if (args.cache_mode != 0u) {
            slot_entry = exp_slots->off[exp_id];
            if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) return;
            if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) return;
        }
    } else if (args.phase_mask == 2u || args.phase_mask == 3u) {
        return;
    }

    threadgroup half s_iq4nl[16];
    if constexpr (GateDtype == Q4M_TYPE_IQ4_NL || UpDtype == Q4M_TYPE_IQ4_NL) {
        if (slot < Q4M_N_EXPERT_USED) {
            const uint tid = sg_id * 32u + lane;
            if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r       = tgpig.x * 4u + sg_id * 2u + half_sg;
    if (r >= Q4M_N_FF_EXP) return;

    device const float * x = src_x + (ulong) tok * Q4M_N_EMBD;
    float g = 0.0f, u = 0.0f;

    if (slot < Q4M_N_EXPERT_USED) {
        const uint e = exp_id;
        if constexpr (GateDtype == UpDtype && (GateDtype == Q4M_TYPE_IQ4_NL || GateDtype == Q4M_TYPE_Q4_0)) {
            constexpr uint nb = Q4M_N_EMBD / 32u;
            const uint n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
            const ulong stride_g = expert_slice_bytes(GateDtype, Q4M_N_EMBD, n_rows_g);
            device const char * wg;
            device const char * wu;
            if (args.cache_mode != 0u) {
                const ulong base = slot_entry & ~Q4M_EXP_HIT_BIT;
                wg = expert_buf + base + args.gate_exp_off;
                wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
            } else {
                wg = expert_buf + args.gate_exp_off + (ulong) e * stride_g;
                wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) e * stride_g);
            }
            const uint ru = args.is_merged_gu ? (r + Q4M_N_FF_EXP) : r;

            device const float4 * x4 = (device const float4 *) x;
            device const uint4 * qg = (device const uint4 *) wg + (ulong) r  * nb;
            device const half  * dg = (device const half  *) (wg + (ulong) n_rows_g * nb * 16ul) + (ulong) r  * nb;
            device const uint4 * qu = (device const uint4 *) wu + (ulong) ru * nb;
            device const half  * du = (device const half  *) (wu + (ulong) n_rows_g * nb * 16ul) + (ulong) ru * nb;

            for (uint ib = lane16; ib < nb; ib += 16u) {
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                if constexpr (GateDtype == Q4M_TYPE_IQ4_NL) {
                    g += dot_iq4_nl_soa_h4_tg_f32(qg[ib], float(dg[ib]), s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                    u += dot_iq4_nl_soa_h4_tg_f32(qu[ib], float(du[ib]), s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                } else {
                    const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                    g += dot_q4_0_soa_h4(qg[ib], float(dg[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                    u += dot_q4_0_soa_h4(qu[ib], float(du[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                }
            }
            g = simd_sum16(g);
            u = simd_sum16(u);
        } else {
            const uint n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
            const ulong g_stride = expert_slice_bytes(GateDtype, Q4M_N_EMBD, n_rows_g);
            const ulong u_stride = expert_slice_bytes(UpDtype,   Q4M_N_EMBD, Q4M_N_FF_EXP);
            device const char * wg;
            device const char * wu;
            if (args.cache_mode != 0u) {
                const ulong base = slot_entry & ~Q4M_EXP_HIT_BIT;
                wg = expert_buf + base + args.gate_exp_off;
                wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
            } else {
                wg = expert_buf + args.gate_exp_off + (ulong) e * g_stride;
                wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) e * u_stride);
            }
            g = dot_1row_lane16_tg<GateDtype>(wg, Q4M_N_EMBD, n_rows_g, r, x, lane16, s_iq4nl);
            u = dot_1row_lane16_tg<UpDtype>  (wu, Q4M_N_EMBD, args.is_merged_gu ? n_rows_g : Q4M_N_FF_EXP,
                                              args.is_merged_gu ? (r + Q4M_N_FF_EXP) : r, x, lane16, s_iq4nl);
        }
    } else {
        if (args.sh_g_dtype == Q4M_TYPE_Q8_0 && args.sh_u_dtype == Q4M_TYPE_Q8_0) {
            constexpr uint nb = Q4M_N_EMBD / 32u;
            device const float4 * x4 = (device const float4 *) x;
            device const char * wg = trunk_buf + args.sh_g_off;
            device const char * wu = trunk_buf + args.sh_u_off;
            device const uint4 * qg = (device const uint4 *) wg + (ulong) r * nb * 2u;
            device const half  * dg = (device const half  *) (wg + (ulong) Q4M_N_FF_SHEXP * nb * 32ul) + (ulong) r * nb;
            device const uint4 * qu = (device const uint4 *) wu + (ulong) r * nb * 2u;
            device const half  * du = (device const half  *) (wu + (ulong) Q4M_N_FF_SHEXP * nb * 32ul) + (ulong) r * nb;
            for (uint ib = lane16; ib < nb; ib += 16u) {
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                g += dot_q8_0_soa_h4(qg[ib * 2u], qg[ib * 2u + 1u], float(dg[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
                u += dot_q8_0_soa_h4(qu[ib * 2u], qu[ib * 2u + 1u], float(du[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
            }
            g = simd_sum16(g);
            u = simd_sum16(u);
        } else if (args.sh_g_dtype == Q4M_TYPE_Q4_0 && args.sh_u_dtype == Q4M_TYPE_Q4_0) {
            constexpr uint nb = Q4M_N_EMBD / 32u;
            device const float4 * x4 = (device const float4 *) x;
            device const char * wg = trunk_buf + args.sh_g_off;
            device const char * wu = trunk_buf + args.sh_u_off;
            device const uint4 * qg = (device const uint4 *) wg + (ulong) r * nb;
            device const half  * dg = (device const half  *) (wg + (ulong) Q4M_N_FF_SHEXP * nb * 16ul) + (ulong) r * nb;
            device const uint4 * qu = (device const uint4 *) wu + (ulong) r * nb;
            device const half  * du = (device const half  *) (wu + (ulong) Q4M_N_FF_SHEXP * nb * 16ul) + (ulong) r * nb;
            for (uint ib = lane16; ib < nb; ib += 16u) {
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                g += dot_q4_0_soa_h4(qg[ib], float(dg[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                u += dot_q4_0_soa_h4(qu[ib], float(du[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            }
            g = simd_sum16(g);
            u = simd_sum16(u);
        } else {
            g = dot_row_lane16(trunk_buf + args.sh_g_off, args.sh_g_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
            u = dot_row_lane16(trunk_buf + args.sh_u_off, args.sh_u_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
        }
    }

    if (lane16 == 0u) {
        dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + r] = q4m_silu(g) * u;
    }
}

// Kernel 2-dedup (T = 2..4 verify batches): reads each unique routed expert + shared expert ONCE!
// Grid: (128, 33, 1) -> y = 0..31 unique routed experts (early exit if y >= uniq_cnt), y = 32 shared expert
// Threads: (64, 1, 1)
template <uint GateDtype, uint UpDtype>
kernel void kernel_moe_gate_up_dedup_t(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * trunk_buf  [[buffer(1)]],
        device const char                 * expert_buf [[buffer(2)]],
        device const float                * src_x      [[buffer(3)]],
        device const q4m_moe_dedup        * dedup      [[buffer(4)]],
        device       float                * dst_mid    [[buffer(5)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint u = (args.phase_mask == 1u) ? 32u : tgpig.y;
    ulong slot_entry = 0ul;
    uint  exp_id     = 0u;
    if (u < 32u) {
        if (args.phase_mask == 2u && exp_slots->hit_cnt == 0u) return;
        if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;
        if (u >= dedup->uniq_cnt) return;
        exp_id = dedup->uniq_exp[u];
        if (args.cache_mode != 0u) {
            slot_entry = exp_slots->off[exp_id];
            if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) return;
            if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) return;
        }
    } else if (args.phase_mask == 2u || args.phase_mask == 3u) {
        return;
    }

    threadgroup half s_iq4nl[16];
    if constexpr (GateDtype == Q4M_TYPE_IQ4_NL || UpDtype == Q4M_TYPE_IQ4_NL) {
        if (u < 32u) {
            const uint tid = sg_id * 32u + lane;
            if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r       = tgpig.x * 4u + sg_id * 2u + half_sg;
    if (r >= Q4M_N_FF_EXP) return;

    if (u < 32u) {
        const uint e    = exp_id;
        const uint mask = dedup->uniq_mask[u];
        const uint n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
        const ulong g_stride = expert_slice_bytes(GateDtype, Q4M_N_EMBD, n_rows_g);
        const ulong u_stride = expert_slice_bytes(UpDtype,   Q4M_N_EMBD, Q4M_N_FF_EXP);
        device const char * wg;
        device const char * wu;
        if (args.cache_mode != 0u) {
            const ulong base = slot_entry & ~Q4M_EXP_HIT_BIT;
            wg = expert_buf + base + args.gate_exp_off;
            wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
        } else {
            wg = expert_buf + args.gate_exp_off + (ulong) e * g_stride;
            wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) e * u_stride);
        }
        const uint ru = args.is_merged_gu ? (r + Q4M_N_FF_EXP) : r;
        const uint n_rows_u = args.is_merged_gu ? n_rows_g : Q4M_N_FF_EXP;

        // Single-token fast path (no weight sharing needed)
        if ((mask & (mask - 1u)) == 0u) {
            const uint tok  = ctz(mask);
            const uint slot = dedup->uniq_slot[u * 4u + tok];
            device const float * x = src_x + (ulong) tok * Q4M_N_EMBD;
            float g = 0.0f, uv = 0.0f;
            if constexpr (GateDtype == UpDtype && (GateDtype == Q4M_TYPE_IQ4_NL || GateDtype == Q4M_TYPE_Q4_0)) {
                constexpr uint nb = Q4M_N_EMBD / 32u;
                device const float4 * x4 = (device const float4 *) x;
                device const uint4 * qg = (device const uint4 *) wg + (ulong) r  * nb;
                device const half  * dg = (device const half  *) (wg + (ulong) n_rows_g * nb * 16ul) + (ulong) r  * nb;
                device const uint4 * qu = (device const uint4 *) wu + (ulong) ru * nb;
                device const half  * du = (device const half  *) (wu + (ulong) n_rows_u * nb * 16ul) + (ulong) ru * nb;
                for (uint ib = lane16; ib < nb; ib += 16u) {
                    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                    load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                    if constexpr (GateDtype == Q4M_TYPE_IQ4_NL) {
                        g  += dot_iq4_nl_soa_h4_tg_f32(qg[ib], float(dg[ib]), s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                        uv += dot_iq4_nl_soa_h4_tg_f32(qu[ib], float(du[ib]), s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                    } else {
                        const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                        g  += dot_q4_0_soa_h4(qg[ib], float(dg[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                        uv += dot_q4_0_soa_h4(qu[ib], float(du[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                    }
                }
                g  = simd_sum16(g);
                uv = simd_sum16(uv);
            } else {
                g  = dot_1row_lane16_tg<GateDtype>(wg, Q4M_N_EMBD, n_rows_g, r,  x, lane16, s_iq4nl);
                uv = dot_1row_lane16_tg<UpDtype>  (wu, Q4M_N_EMBD, n_rows_u, ru, x, lane16, s_iq4nl);
            }
            if (lane16 == 0u) {
                dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + r] = q4m_silu(g) * uv;
            }
            return;
        }

        // Multi-token weight-shared path (2..4 tokens share expert `e`)
        float g0, g1, g2, g3;
        float u0, u1, u2, u3;
        if constexpr (GateDtype == UpDtype) {
            dot_1row_gu_lane16_mask_tg<GateDtype>(wg, wu, Q4M_N_EMBD, n_rows_g, n_rows_u, r, ru, src_x, mask, lane16, s_iq4nl, g0, g1, g2, g3, u0, u1, u2, u3);
        } else {
            dot_1row_lane16_mask_tg<GateDtype>(wg, Q4M_N_EMBD, n_rows_g, r,  src_x, mask, lane16, s_iq4nl, g0, g1, g2, g3);
            dot_1row_lane16_mask_tg<UpDtype>  (wu, Q4M_N_EMBD, n_rows_u, ru, src_x, mask, lane16, s_iq4nl, u0, u1, u2, u3);
        }
        if (lane16 == 0u) {
            if (mask & 1u) dst_mid[(0ul * Q4M_N_EXPERT_SLOTS + dedup->uniq_slot[u * 4u + 0u]) * Q4M_N_FF_EXP + r] = q4m_silu(g0) * u0;
            if (mask & 2u) dst_mid[(1ul * Q4M_N_EXPERT_SLOTS + dedup->uniq_slot[u * 4u + 1u]) * Q4M_N_FF_EXP + r] = q4m_silu(g1) * u1;
            if (mask & 4u) dst_mid[(2ul * Q4M_N_EXPERT_SLOTS + dedup->uniq_slot[u * 4u + 2u]) * Q4M_N_FF_EXP + r] = q4m_silu(g2) * u2;
            if (mask & 8u) dst_mid[(3ul * Q4M_N_EXPERT_SLOTS + dedup->uniq_slot[u * 4u + 3u]) * Q4M_N_FF_EXP + r] = q4m_silu(g3) * u3;
        }
        return;
    }

    // u == 32: Shared expert across all T = 2..4 tokens in 1 weight pass (fused gate+up!)
    const uint T = min(args.n_tokens, 4u);
    const uint mask = (1u << T) - 1u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (args.sh_g_dtype == Q4M_TYPE_Q8_0 && args.sh_u_dtype == Q4M_TYPE_Q8_0) {
        dot_1row_gu_lane16_mask_tg<Q4M_TYPE_Q8_0>(trunk_buf + args.sh_g_off, trunk_buf + args.sh_u_off, Q4M_N_EMBD, Q4M_N_FF_SHEXP, Q4M_N_FF_SHEXP, r, r, src_x, mask, lane16, s_iq4nl, g0, g1, g2, g3, u0, u1, u2, u3);
    } else if (args.sh_g_dtype == Q4M_TYPE_Q4_0 && args.sh_u_dtype == Q4M_TYPE_Q4_0) {
        dot_1row_gu_lane16_mask_tg<Q4M_TYPE_Q4_0>(trunk_buf + args.sh_g_off, trunk_buf + args.sh_u_off, Q4M_N_EMBD, Q4M_N_FF_SHEXP, Q4M_N_FF_SHEXP, r, r, src_x, mask, lane16, s_iq4nl, g0, g1, g2, g3, u0, u1, u2, u3);
    } else {
        for (uint t = 0; t < T; ++t) {
            device const float * x = src_x + (ulong) t * Q4M_N_EMBD;
            const float gv = dot_row_lane16(trunk_buf + args.sh_g_off, args.sh_g_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
            const float uv = dot_row_lane16(trunk_buf + args.sh_u_off, args.sh_u_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
            if (lane16 == 0u) {
                dst_mid[((ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r] = q4m_silu(gv) * uv;
            }
        }
        return;
    }
    if (lane16 == 0u) {
        dst_mid[(0ul * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r] = q4m_silu(g0) * u0;
        if (T > 1u) dst_mid[(1ul * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r] = q4m_silu(g1) * u1;
        if (T > 2u) dst_mid[(2ul * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r] = q4m_silu(g2) * u2;
        if (T > 3u) dst_mid[(3ul * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r] = q4m_silu(g3) * u3;
    }
}

// Generic fallback for any unlisted (gate_dtype, up_dtype) pair (1 row/half-sg)
kernel void kernel_moe_gu_generic(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * trunk_buf  [[buffer(1)]],
        device const char                 * expert_buf [[buffer(2)]],
        device const float                * src_x      [[buffer(3)]],
        device const uint32_t             * exp_ids    [[buffer(4)]],
        device       float                * dst_mid    [[buffer(5)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint slot = (args.phase_mask == 1u) ? Q4M_N_EXPERT_USED : tgpig.y;
    const uint tok  = tgpig.z;
    if (tok >= args.n_tokens || slot >= Q4M_N_EXPERT_SLOTS) return;

    ulong slot_entry = 0ul;
    uint  exp_id     = 0u;
    if (slot < Q4M_N_EXPERT_USED) {
        if (args.phase_mask == 2u && exp_slots->hit_cnt == 0u) return;
        if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;
        exp_id = exp_ids[(ulong) tok * Q4M_N_EXPERT_USED + slot];
        if (args.cache_mode != 0u) {
            slot_entry = exp_slots->off[exp_id];
            if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) return;
            if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) return;
        }
    } else if (args.phase_mask == 2u || args.phase_mask == 3u) {
        return;
    }

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r       = tgpig.x * 4u + sg_id * 2u + half_sg;
    if (r >= Q4M_N_FF_EXP) return;

    device const float * x = src_x + (ulong) tok * Q4M_N_EMBD;
    float g, u;

    if (slot < Q4M_N_EXPERT_USED) {
        const uint e = exp_id;
        const uint n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
        const ulong g_stride = expert_slice_bytes(args.gate_dtype, Q4M_N_EMBD, n_rows_g);
        const ulong u_stride = expert_slice_bytes(args.up_dtype,   Q4M_N_EMBD, Q4M_N_FF_EXP);
        device const char * wg;
        device const char * wu;
        if (args.cache_mode != 0u) {
            const ulong base = slot_entry & ~Q4M_EXP_HIT_BIT;
            wg = expert_buf + base + args.gate_exp_off;
            wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
        } else {
            wg = expert_buf + args.gate_exp_off + (ulong) e * g_stride;
            wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) e * u_stride);
        }
        const uint ru = args.is_merged_gu ? (r + Q4M_N_FF_EXP) : r;
        const uint n_rows_u = args.is_merged_gu ? n_rows_g : Q4M_N_FF_EXP;
        g = dot_row_lane16(wg, args.gate_dtype, Q4M_N_EMBD, n_rows_g, r,  x, lane16);
        u = dot_row_lane16(wu, args.up_dtype,   Q4M_N_EMBD, n_rows_u, ru, x, lane16);
    } else {
        g = dot_row_lane16(trunk_buf + args.sh_g_off, args.sh_g_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
        u = dot_row_lane16(trunk_buf + args.sh_u_off, args.sh_u_dtype, Q4M_N_EMBD, Q4M_N_FF_SHEXP, r, x, lane16);
    }

    if (lane16 == 0u) {
        dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + r] = q4m_silu(g) * u;
    }
}

template [[host_name("kernel_moe_gu_iq4nl_iq4nl")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_iq4nl_q6k")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_q6k_iq4nl")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_Q6_K, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_q6k_q6k")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_Q6_K, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_q40_q40")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_Q4_0, Q4M_TYPE_Q4_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_q80_q80")]] kernel void kernel_moe_gate_up_swiglu_t<Q4M_TYPE_Q8_0, Q4M_TYPE_Q8_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);

template [[host_name("kernel_moe_gu_dedup_iq4nl_iq4nl")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_dedup_iq4nl_q6k")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_dedup_q6k_iq4nl")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_Q6_K, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_dedup_q6k_q6k")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_Q6_K, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_dedup_q40_q40")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_Q4_0, Q4M_TYPE_Q4_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);
template [[host_name("kernel_moe_gu_dedup_q80_q80")]] kernel void kernel_moe_gate_up_dedup_t<Q4M_TYPE_Q8_0, Q4M_TYPE_Q8_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device float *, device const q4m_layer_slot_table *, uint3, uint, uint);

// 2-row dot helper for moe_down (2x X-reuse on src_mid[512], F32 block acc avoids SwiGLU FP16 overflow)
template <uint Dtype>
inline void dot_2rows_down_tg(
        device const char      * w_base,
        uint                     K,
        uint                     N_rows,
        uint                     d0,
        device const float     * x,
        uint                     lane16,
        threadgroup const half * iq4_lut,
        thread float           & a0,
        thread float           & a1) {
    a0 = 0.0f;
    a1 = 0.0f;
    if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) d0 * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16ul) + (ulong) d0 * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_iq4_nl_soa_h4_tg_f32(qs[ib],      float(sc[ib]),      iq4_lut, x0, x1, x2, x3, x4v, x5, x6, x7);
            a1 += dot_iq4_nl_soa_h4_tg_f32(qs[ib + nb], float(sc[ib + nb]), iq4_lut, x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) d0 * nb;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 16ul) + (ulong) d0 * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q4_0_soa_h4(qs[ib],      float(sc[ib]),      x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            a1 += dot_q4_0_soa_h4(qs[ib + nb], float(sc[ib + nb]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else if constexpr (Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        device const float4 * x4 = (device const float4 *) x;
        device const uint4 * qs = (device const uint4 *) w_base + (ulong) d0 * nb * 2u;
        device const half  * sc = (device const half  *) (w_base + (ulong) N_rows * nb * 32ul) + (ulong) d0 * nb;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            half4 x0, x1, x2, x3, x4v, x5, x6, x7;
            load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
            a0 += dot_q8_0_soa_h4(qs[ib * 2u],        qs[ib * 2u + 1u],        float(sc[ib]),      x0, x1, x2, x3, x4v, x5, x6, x7);
            a1 += dot_q8_0_soa_h4(qs[(ib + nb) * 2u], qs[(ib + nb) * 2u + 1u], float(sc[ib + nb]), x0, x1, x2, x3, x4v, x5, x6, x7);
        }
        a0 = simd_sum16(a0);
        a1 = simd_sum16(a1);
    } else {
        // Q6_K
        a0 = dot_1row_lane16_tg<Q4M_TYPE_Q6_K>(w_base, K, N_rows, d0,      x, lane16, iq4_lut);
        a1 = dot_1row_lane16_tg<Q4M_TYPE_Q6_K>(w_base, K, N_rows, d0 + 1u, x, lane16, iq4_lut);
    }
}

// Kernel 3 (Templated fast path): Fused Down across 8 routed + 1 shared + hc_combine into res_hc[4, 2048]
// Grid: (256, T, 1) -> 8 output dims/TG (4 half-simdgroups x 2 dims = 2x X-reuse)
template <uint DownDtype>
kernel void kernel_moe_down_hc_combine_t(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * trunk_buf   [[buffer(1)]],
        device const char                 * expert_buf  [[buffer(2)]],
        device const float                * src_mid     [[buffer(3)]],
        device const uint32_t             * exp_ids     [[buffer(4)]],
        device const float                * exp_weights [[buffer(5)]],
        device const float                * hc_inject   [[buffer(6)]],
        device       float                * res_hc      [[buffer(7)]],
        device const q4m_layer_slot_table * exp_slots   [[buffer(8)]],
        device       float                * moe_acc     [[buffer(9)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;

    threadgroup half s_iq4nl[16];
    if (DownDtype == Q4M_TYPE_IQ4_NL || args.sh_d_dtype == Q4M_TYPE_IQ4_NL) {
        const uint tid = sg_id * 32u + lane;
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint d0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    if (d0 >= Q4M_N_EMBD) return;

    device const uint32_t * ids = exp_ids     + (ulong) tok * Q4M_N_EXPERT_USED;
    device const float    * wts = exp_weights + (ulong) tok * Q4M_N_EXPERT_SLOTS;
    const ulong d_stride = expert_slice_bytes(DownDtype, Q4M_N_FF_EXP, Q4M_N_EMBD);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    if (args.phase_mask != 2u || exp_slots->hit_cnt != 0u) {
        for (uint slot = 0; slot < Q4M_N_EXPERT_USED; ++slot) {
            const uint e = ids[slot];
            ulong slot_entry = 0ul;
            if (args.cache_mode != 0u) {
                slot_entry = exp_slots->off[e];
                if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) continue;
                if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) continue;
            }
            device const float * x = src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP;
            device const char * wd = (args.cache_mode != 0u)
                ? (expert_buf + (slot_entry & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
                : (expert_buf + args.down_exp_off + (ulong) e * d_stride);
            float a0, a1;
            dot_2rows_down_tg<DownDtype>(wd, Q4M_N_FF_EXP, Q4M_N_EMBD, d0, x, lane16, s_iq4nl, a0, a1);
            const float w = wts[slot];
            tot0 += w * a0;
            tot1 += w * a1;
        }
    }

    if (args.phase_mask == 0u || args.phase_mask == 2u) {
        device const float * x = src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP;
        const float w = wts[Q4M_N_EXPERT_USED];
        float a0 = 0.0f, a1 = 0.0f;
        if (args.sh_d_dtype == Q4M_TYPE_Q8_0) {
            dot_2rows_down_tg<Q4M_TYPE_Q8_0>(trunk_buf + args.sh_d_off, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0, x, lane16, s_iq4nl, a0, a1);
        } else if (args.sh_d_dtype == Q4M_TYPE_Q4_0) {
            dot_2rows_down_tg<Q4M_TYPE_Q4_0>(trunk_buf + args.sh_d_off, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0, x, lane16, s_iq4nl, a0, a1);
        } else {
            a0 = dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0,      x, lane16);
            a1 = dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0 + 1u, x, lane16);
        }
        tot0 += w * a0;
        tot1 += w * a1;
    }

    if (lane16 == 0u) {
        if (args.phase_mask == 0u || (args.phase_mask == 2u && exp_slots->miss_cnt == 0u)) {
            q4m_hc_combine_2rows(res_hc, hc_inject, tok, d0, true, tot0, tot1);
        } else if (args.phase_mask == 2u) {
            const ulong aoff = (ulong) tok * Q4M_N_EMBD + d0;
            moe_acc[aoff]      = tot0;
            moe_acc[aoff + 1u] = tot1;
        } else {
            const ulong aoff = (ulong) tok * Q4M_N_EMBD + d0;
            tot0 += moe_acc[aoff];
            tot1 += moe_acc[aoff + 1u];
            q4m_hc_combine_2rows(res_hc, hc_inject, tok, d0, true, tot0, tot1);
        }
    }
}

kernel void kernel_moe_down_generic(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * trunk_buf   [[buffer(1)]],
        device const char                 * expert_buf  [[buffer(2)]],
        device const float                * src_mid     [[buffer(3)]],
        device const uint32_t             * exp_ids     [[buffer(4)]],
        device const float                * exp_weights [[buffer(5)]],
        device const float                * hc_inject   [[buffer(6)]],
        device       float                * res_hc      [[buffer(7)]],
        device const q4m_layer_slot_table * exp_slots   [[buffer(8)]],
        device       float                * moe_acc     [[buffer(9)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint d0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    if (d0 >= Q4M_N_EMBD) return;

    device const uint32_t * ids = exp_ids     + (ulong) tok * Q4M_N_EXPERT_USED;
    device const float    * wts = exp_weights + (ulong) tok * Q4M_N_EXPERT_SLOTS;
    const ulong d_stride = expert_slice_bytes(args.down_dtype, Q4M_N_FF_EXP, Q4M_N_EMBD);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    if (args.phase_mask != 2u || exp_slots->hit_cnt != 0u) {
        for (uint slot = 0; slot < Q4M_N_EXPERT_USED; ++slot) {
            const uint e = ids[slot];
            ulong slot_entry = 0ul;
            if (args.cache_mode != 0u) {
                slot_entry = exp_slots->off[e];
                if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) continue;
                if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) continue;
            }
            device const float * x = src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP;
            device const char * wd = (args.cache_mode != 0u)
                ? (expert_buf + (slot_entry & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
                : (expert_buf + args.down_exp_off + (ulong) e * d_stride);
            const float w = wts[slot];
            tot0 += w * dot_row_lane16(wd, args.down_dtype, Q4M_N_FF_EXP, Q4M_N_EMBD, d0,      x, lane16);
            tot1 += w * dot_row_lane16(wd, args.down_dtype, Q4M_N_FF_EXP, Q4M_N_EMBD, d0 + 1u, x, lane16);
        }
    }

    if (args.phase_mask == 0u || args.phase_mask == 2u) {
        device const float * x = src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP;
        const float w = wts[Q4M_N_EXPERT_USED];
        tot0 += w * dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0,      x, lane16);
        tot1 += w * dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0 + 1u, x, lane16);
    }

    if (lane16 == 0u) {
        if (args.phase_mask == 0u || (args.phase_mask == 2u && exp_slots->miss_cnt == 0u)) {
            q4m_hc_combine_2rows(res_hc, hc_inject, tok, d0, true, tot0, tot1);
        } else if (args.phase_mask == 2u) {
            const ulong aoff = (ulong) tok * Q4M_N_EMBD + d0;
            moe_acc[aoff]      = tot0;
            moe_acc[aoff + 1u] = tot1;
        } else {
            const ulong aoff = (ulong) tok * Q4M_N_EMBD + d0;
            tot0 += moe_acc[aoff];
            tot1 += moe_acc[aoff + 1u];
            q4m_hc_combine_2rows(res_hc, hc_inject, tok, d0, true, tot0, tot1);
        }
    }
}

template [[host_name("kernel_moe_down_iq4nl")]] kernel void kernel_moe_down_hc_combine_t<Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_q6k")]] kernel void kernel_moe_down_hc_combine_t<Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_q40")]] kernel void kernel_moe_down_hc_combine_t<Q4M_TYPE_Q4_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_q80")]] kernel void kernel_moe_down_hc_combine_t<Q4M_TYPE_Q8_0>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const uint32_t *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);

// Kernel 3-dedup (T = 2..4 verify batches): reads each unique routed expert + shared expert ONCE across all NT tokens!
// Grid: (256, 1, 1) -> 8 output dims/TG, Threads: (64, 1, 1)
template <uint DownDtype, uint NT>
kernel void kernel_moe_down_dedup_t(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * trunk_buf   [[buffer(1)]],
        device const char                 * expert_buf  [[buffer(2)]],
        device const float                * src_mid     [[buffer(3)]],
        device const q4m_moe_dedup        * dedup       [[buffer(4)]],
        device const float                * exp_weights [[buffer(5)]],
        device const float                * hc_inject   [[buffer(6)]],
        device       float                * res_hc      [[buffer(7)]],
        device const q4m_layer_slot_table * exp_slots   [[buffer(8)]],
        device       float                * moe_acc     [[buffer(9)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    if (args.phase_mask == 3u && exp_slots->miss_cnt == 0u) return;

    threadgroup half s_iq4nl[16];
    if (DownDtype == Q4M_TYPE_IQ4_NL || args.sh_d_dtype == Q4M_TYPE_IQ4_NL) {
        const uint tid = sg_id * 32u + lane;
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint d0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;
    if (d0 >= Q4M_N_EMBD) return;

    const ulong d_stride = expert_slice_bytes(DownDtype, Q4M_N_FF_EXP, Q4M_N_EMBD);
    const uint  n_uniq   = (args.phase_mask == 2u && exp_slots->hit_cnt == 0u) ? 0u : dedup->uniq_cnt;

    float tot0[NT];
    float tot1[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) { tot0[t] = 0.0f; tot1[t] = 0.0f; }

    for (uint u = 0; u < n_uniq; ++u) {
        const uint e    = dedup->uniq_exp[u];
        ulong slot_entry = 0ul;
        if (args.cache_mode != 0u) {
            slot_entry = exp_slots->off[e];
            if (args.phase_mask == 2u && (slot_entry & Q4M_EXP_HIT_BIT) == 0ul) continue;
            if (args.phase_mask == 3u && (slot_entry & Q4M_EXP_HIT_BIT) != 0ul) continue;
        }
        const uint mask = dedup->uniq_mask[u];
        device const char * wd = (args.cache_mode != 0u)
            ? (expert_buf + (slot_entry & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
            : (expert_buf + args.down_exp_off + (ulong) e * d_stride);

        if constexpr (DownDtype == Q4M_TYPE_IQ4_NL) {
            constexpr uint nb = Q4M_N_FF_EXP / 32u; // 16 == 1 block per lane16!
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 16ul) + (ulong) d0 * nb;
            const uint4 q0 = qs[lane16];
            const float s0 = float(sc[lane16]);
            const uint4 q1 = qs[lane16 + nb];
            const float s1 = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                if (mask & (1u << t)) {
                    const uint slot = dedup->uniq_slot[u * 4u + t];
                    const float w   = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + slot];
                    device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP);
                    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                    load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                    tot0[t] += w * dot_iq4_nl_soa_h4_tg_f32(q0, s0, s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                    tot1[t] += w * dot_iq4_nl_soa_h4_tg_f32(q1, s1, s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                }
            }
        } else if constexpr (DownDtype == Q4M_TYPE_Q4_0) {
            constexpr uint nb = Q4M_N_FF_EXP / 32u; // 16
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 16ul) + (ulong) d0 * nb;
            const uint4 q0 = qs[lane16];
            const float s0 = float(sc[lane16]);
            const uint4 q1 = qs[lane16 + nb];
            const float s1 = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                if (mask & (1u << t)) {
                    const uint slot = dedup->uniq_slot[u * 4u + t];
                    const float w   = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + slot];
                    device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP);
                    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                    load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                    const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                    tot0[t] += w * dot_q4_0_soa_h4(q0, s0, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                    tot1[t] += w * dot_q4_0_soa_h4(q1, s1, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                }
            }
        } else if constexpr (DownDtype == Q4M_TYPE_Q8_0) {
            constexpr uint nb = Q4M_N_FF_EXP / 32u; // 16
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb * 2u;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 32ul) + (ulong) d0 * nb;
            const uint4 q0_lo = qs[lane16 * 2u];
            const uint4 q0_hi = qs[lane16 * 2u + 1u];
            const float s0    = float(sc[lane16]);
            const uint4 q1_lo = qs[(lane16 + nb) * 2u];
            const uint4 q1_hi = qs[(lane16 + nb) * 2u + 1u];
            const float s1    = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                if (mask & (1u << t)) {
                    const uint slot = dedup->uniq_slot[u * 4u + t];
                    const float w   = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + slot];
                    device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP);
                    half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                    load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                    tot0[t] += w * dot_q8_0_soa_h4(q0_lo, q0_hi, s0, x0, x1, x2, x3, x4v, x5, x6, x7);
                    tot1[t] += w * dot_q8_0_soa_h4(q1_lo, q1_hi, s1, x0, x1, x2, x3, x4v, x5, x6, x7);
                }
            }
        } else {
            // Q6_K: nb = 512 / 256 = 2 blocks; dequant wv0/wv1 ONCE across active tokens
            constexpr uint nb = Q4M_N_FF_EXP / 256u;
            device const block_q6_K * b0w = (device const block_q6_K *) wd + (ulong) d0 * nb;
            device const block_q6_K * b1w = b0w + nb;
            for (uint ib = 0; ib < nb; ++ib) {
                device const block_q6_K * b0 = b0w + ib;
                device const block_q6_K * b1 = b1w + ib;
                const float bd0 = float(b0->d);
                const float bd1 = float(b1->d);
                const uint base_x = ib * 256u;
                for (uint n = 0; n < 2u; ++n) {
                    for (uint sub = 0; sub < 2u; ++sub) {
                        const uint xoff = base_x + n * 128u + sub * 16u + lane16;
                        const float4 wv0 = dequant_q6_K_lane16(b0, bd0, n, sub, lane16);
                        const float4 wv1 = dequant_q6_K_lane16(b1, bd1, n, sub, lane16);

                        #pragma unroll
                        for (uint t = 0; t < NT; ++t) {
                            if (mask & (1u << t)) {
                                const uint slot = dedup->uniq_slot[u * 4u + t];
                                const float w   = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + slot];
                                device const float * xp = src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + xoff;
                                const float4 xv = float4(xp[0], xp[32], xp[64], xp[96]);
                                tot0[t] += w * dot(wv0, xv);
                                tot1[t] += w * dot(wv1, xv);
                            }
                        }
                    }
                }
            }
        }
    }

    // Shared expert down: load weights ONCE across all NT tokens (nb = 16 == 1 block per lane16)
    if (args.phase_mask == 0u || args.phase_mask == 2u) {
        if (args.sh_d_dtype == Q4M_TYPE_Q8_0) {
            constexpr uint nb = Q4M_N_FF_SHEXP / 32u;
            device const char  * wd = trunk_buf + args.sh_d_off;
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb * 2u;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 32ul) + (ulong) d0 * nb;
            const uint4 q0_lo = qs[lane16 * 2u];
            const uint4 q0_hi = qs[lane16 * 2u + 1u];
            const float s0    = float(sc[lane16]);
            const uint4 q1_lo = qs[(lane16 + nb) * 2u];
            const uint4 q1_hi = qs[(lane16 + nb) * 2u + 1u];
            const float s1    = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const float w = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED];
                device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP);
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                tot0[t] += w * dot_q8_0_soa_h4(q0_lo, q0_hi, s0, x0, x1, x2, x3, x4v, x5, x6, x7);
                tot1[t] += w * dot_q8_0_soa_h4(q1_lo, q1_hi, s1, x0, x1, x2, x3, x4v, x5, x6, x7);
            }
        } else if (args.sh_d_dtype == Q4M_TYPE_Q4_0) {
            constexpr uint nb = Q4M_N_FF_SHEXP / 32u;
            device const char  * wd = trunk_buf + args.sh_d_off;
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 16ul) + (ulong) d0 * nb;
            const uint4 q0 = qs[lane16];
            const float s0 = float(sc[lane16]);
            const uint4 q1 = qs[lane16 + nb];
            const float s1 = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const float w = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED];
                device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP);
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                const float xsum = sum_x8_h4_f32(x0, x1, x2, x3, x4v, x5, x6, x7);
                tot0[t] += w * dot_q4_0_soa_h4(q0, s0, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
                tot1[t] += w * dot_q4_0_soa_h4(q1, s1, x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
            }
        } else if (args.sh_d_dtype == Q4M_TYPE_IQ4_NL) {
            constexpr uint nb = Q4M_N_FF_SHEXP / 32u;
            device const char  * wd = trunk_buf + args.sh_d_off;
            device const uint4 * qs = (device const uint4 *) wd + (ulong) d0 * nb;
            device const half  * sc = (device const half  *) (wd + (ulong) Q4M_N_EMBD * nb * 16ul) + (ulong) d0 * nb;
            const uint4 q0 = qs[lane16];
            const float s0 = float(sc[lane16]);
            const uint4 q1 = qs[lane16 + nb];
            const float s1 = float(sc[lane16 + nb]);
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                const float w = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED];
                device const float4 * x4 = (device const float4 *) (src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP);
                half4 x0, x1, x2, x3, x4v, x5, x6, x7;
                load_x8_h4(x4 + lane16 * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
                tot0[t] += w * dot_iq4_nl_soa_h4_tg_f32(q0, s0, s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
                tot1[t] += w * dot_iq4_nl_soa_h4_tg_f32(q1, s1, s_iq4nl, x0, x1, x2, x3, x4v, x5, x6, x7);
            }
        } else {
            #pragma unroll
            for (uint t = 0; t < NT; ++t) {
                device const float * x = src_mid + ((ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP;
                const float w  = exp_weights[(ulong) t * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED];
                const float a0 = dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0,      x, lane16);
                const float a1 = dot_row_lane16(trunk_buf + args.sh_d_off, args.sh_d_dtype, Q4M_N_FF_SHEXP, Q4M_N_EMBD, d0 + 1u, x, lane16);
                if (lane16 == 0u) {
                    tot0[t] += w * a0;
                    tot1[t] += w * a1;
                }
            }
        }
    }

    // Single reduction across 16 lanes + fused hc_combine (or phase accumulate) for all NT tokens
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        const float v0 = simd_sum16(tot0[t]);
        const float v1 = simd_sum16(tot1[t]);
        if (lane16 == 0u) {
            if (args.phase_mask == 0u || (args.phase_mask == 2u && exp_slots->miss_cnt == 0u)) {
                q4m_hc_combine_2rows(res_hc, hc_inject, t, d0, true, v0, v1);
            } else if (args.phase_mask == 2u) {
                const ulong aoff = (ulong) t * Q4M_N_EMBD + d0;
                moe_acc[aoff]      = v0;
                moe_acc[aoff + 1u] = v1;
            } else {
                const ulong aoff = (ulong) t * Q4M_N_EMBD + d0;
                const float f0 = v0 + moe_acc[aoff];
                const float f1 = v1 + moe_acc[aoff + 1u];
                q4m_hc_combine_2rows(res_hc, hc_inject, t, d0, true, f0, f1);
            }
        }
    }
}

template [[host_name("kernel_moe_down_dedup_iq4nl_t2")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_IQ4_NL, 2u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_iq4nl_t3")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_IQ4_NL, 3u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_iq4nl_t4")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_IQ4_NL, 4u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q6k_t2")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q6_K, 2u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q6k_t3")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q6_K, 3u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q6k_t4")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q6_K, 4u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q40_t2")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q4_0, 2u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q40_t3")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q4_0, 3u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q40_t4")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q4_0, 4u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q80_t2")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q8_0, 2u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q80_t3")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q8_0, 3u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);
template [[host_name("kernel_moe_down_dedup_q80_t4")]] kernel void kernel_moe_down_dedup_t<Q4M_TYPE_Q8_0, 4u>(
        constant q4m_kargs_moe &, device const char *, device const char *, device const float *, device const q4m_moe_dedup *, device const float *, device const float *, device float *, device const q4m_layer_slot_table *, device float *, uint2, uint, uint);

// ============================================================================
// Prefill (T > 4) Tiled Router + Grouped 8x8 MMA MoE (Gate+Up + Down)
// ============================================================================

// Single-row shared-expert gate for prefill (router logits computed via Metal 4 matmul2d)
// Grid: (T, 1, 1), Threads: (32, 1, 1)
kernel void kernel_moe_shexp_gate_prefill(
        constant q4m_kargs_moe & args        [[buffer(0)]],
        device const char      * trunk_buf   [[buffer(1)]],
        device const float     * src_x       [[buffer(2)]],
        device       float     * dst_weights [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig;
    if (tok >= args.n_tokens) return;
    device const float4 * x4 = (device const float4 *) (src_x + (ulong) tok * Q4M_N_EMBD);

    device const char * sw = trunk_buf + args.sh_gate_off;
    float sv;
    if (args.sh_gate_dtype == Q4M_TYPE_F32)       sv = router_dot_1tok<Q4M_TYPE_F32>(sw, 0ul, x4, lane);
    else if (args.sh_gate_dtype == Q4M_TYPE_BF16) sv = router_dot_1tok<Q4M_TYPE_BF16>(sw, 0ul, x4, lane);
    else                                          sv = router_dot_1tok<Q4M_TYPE_F16>(sw, 0ul, x4, lane);
    if (lane == 0u) {
        dst_weights[(ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED] = q4m_sigmoid(sv);
    }
}

// Group routed (tok, slot) pairs by expert into 8-token tiles for MMA prefill MoE
// Grid: (1, 1, 1), Threads: (256, 1, 1)
kernel void kernel_moe_prefill_group(
        constant q4m_kargs_moe & args     [[buffer(0)]],
        device const uint32_t  * src_ids  [[buffer(1)]], // [T, 8]
        device       q4m_moe_grp * grp    [[buffer(2)]],
        device       uint32_t  * dst_hist [[buffer(3)]], // [256]
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint exp_cnt[Q4M_N_EXPERT];
    threadgroup atomic_uint exp_cur[Q4M_N_EXPERT];

    atomic_store_explicit(&exp_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = args.n_tokens * Q4M_N_EXPERT_USED;
    for (uint p = tid; p < n_pairs; p += 256u) {
        atomic_fetch_add_explicit(&exp_cnt[src_ids[p]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    dst_hist[tid] = atomic_load_explicit(&exp_cnt[tid], memory_order_relaxed);

    if (tid == 0u) {
        uint off = 0u;
        uint nt  = 0u;
        uint nh  = 0u;
        for (uint e = 0; e < Q4M_N_EXPERT; ++e) {
            const uint c = atomic_load_explicit(&exp_cnt[e], memory_order_relaxed);
            atomic_store_explicit(&exp_cur[e], off, memory_order_relaxed);
            uint k = 0u;
            while (c - k >= 16u) {
                const uint take = min(64u, c - k);
                grp->hot_exp[nh]   = e;
                grp->hot_start[nh] = off + k;
                grp->hot_len[nh]   = take;
                ++nh;
                k += take;
            }
            for (; k < c; k += 8u) {
                grp->tile_exp[nt]   = e;
                grp->tile_start[nt] = off + k;
                grp->tile_len[nt]   = min(8u, c - k);
                ++nt;
            }
            off += c;
        }
        grp->n_tiles     = nt;
        grp->n_hot_tiles = nh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < n_pairs; p += 256u) {
        const uint e   = src_ids[p];
        const uint pos = atomic_fetch_add_explicit(&exp_cur[e], 1u, memory_order_relaxed);
        const uint tok  = p >> 3;
        const uint slot = p & 7u;
        grp->sorted_pairs[pos] = (tok << 3) | slot;
    }
}

// Prefill Shared-Expert Gate+Up+SwiGLU via 8x8 MMA (16 rows x 8 tokens/TG, Q8_0 / Q4_0)
// Grid: (Q4M_N_FF_SHEXP/16 = 32, ceil(T/8), 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_moe_shexp_gu_mma_t(
        constant q4m_kargs_moe & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device const float     * src_x     [[buffer(2)]],
        device       float     * dst_mid   [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_N_EMBD / 32u;

    const uint t_base = tgpig.y * 8u;
    if (t_base >= args.n_tokens) return;

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    device const char * wg    = trunk_buf + args.sh_g_off;
    device const char * wu    = trunk_buf + args.sh_u_off;
    device const half * scg_a = (device const half *) (wg + (ulong) Q4M_N_FF_SHEXP * nb * Q::qs_bytes_per_blk);
    device const half * scu_a = (device const half *) (wu + (ulong) Q4M_N_FF_SHEXP * nb * Q::qs_bytes_per_blk);

    device const char * qsg[NT], * qsu[NT];
    device const half * scg[NT], * scu[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), Q4M_N_FF_SHEXP - 1u);
        qsg[t] = wg + (ulong) r * nb * Q::qs_bytes_per_blk;
        scg[t] = scg_a + (ulong) r * nb;
        qsu[t] = wu + (ulong) r * nb * Q::qs_bytes_per_blk;
        scu[t] = scu_a + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint tok = min(t_base + uint(fn + e), args.n_tokens - 1u);
        y[e] = (device const float2 *) (src_x + (ulong) tok * Q4M_N_EMBD + Q::b_off(fm));
    }

    float acc_g[NT][2], acc_u[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f;
        acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f;
    }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        const float2 b0_0 = y[0][ib * 16u];
        const float2 b0_1 = y[1][ib * 16u];
        const float2 b1_0 = Q::prep_b1(y[0][ib * 16u + Q::b1]);
        const float2 b1_1 = Q::prep_b1(y[1][ib * 16u + Q::b1]);

        typename Q::quants qgc[NT], quc[NT];
        float dgc[NT], duc[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qgc[t] = Q::prep(Q::load_soa(qsg[t], ib, fn));
            dgc[t] = float(scg[t][ib]);
            quc[t] = Q::prep(Q::load_soa(qsu[t], ib, fn));
            duc[t] = float(scu[t][ib]);
        }

        simdgroup_float8x8 mpg[NT], mpu[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            mpg[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            mpu[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const float2 v0 = Q::b1_step(s) ? b1_0 : b0_0;
            const float2 v1 = Q::b1_step(s) ? b1_1 : b0_1;
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const half2 hg = Q::frag(qgc[t], s);
                simdgroup_half8x8 mag;
                mag.thread_elements()[0] = hg.x;
                mag.thread_elements()[1] = hg.y;
                simdgroup_multiply_accumulate(mpg[t], mag, mb, mpg[t]);

                const half2 hu = Q::frag(quc[t], s);
                simdgroup_half8x8 mau;
                mau.thread_elements()[0] = hu.x;
                mau.thread_elements()[1] = hu.y;
                simdgroup_multiply_accumulate(mpu[t], mau, mb, mpu[t]);
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            acc_g[t][0] = fma(dgc[t], mpg[t].thread_elements()[0], acc_g[t][0]);
            acc_g[t][1] = fma(dgc[t], mpg[t].thread_elements()[1], acc_g[t][1]);
            acc_u[t][0] = fma(duc[t], mpu[t].thread_elements()[0], acc_u[t][0]);
            acc_u[t][1] = fma(duc[t], mpu[t].thread_elements()[1], acc_u[t][1]);
        }
    }

    threadgroup float red_g[NSG * NT * 64]; // 2 KB
    threadgroup float red_u[NSG * NT * 64]; // 2 KB
    const float2 gu_sum = q4m_mma_tg_reduce4_2<NT>(acc_g, acc_u, red_g, red_u, sg_id, lane);
    const uint   idx    = uint(sg_id) * 32u + uint(lane);
    const float  g_sum  = gu_sum.x;
    const float  u_sum  = gu_sum.y;
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   tok   = t_base + uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_FF_SHEXP && tok < args.n_tokens) {
        dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + r0] = q4m_silu(g_sum) * u_sum;
    }
}

template [[host_name("kernel_moe_shexp_gu_mma_q8_0")]] kernel void kernel_moe_shexp_gu_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device float *, uint2, ushort, ushort);
template [[host_name("kernel_moe_shexp_gu_mma_q4_0")]] kernel void kernel_moe_shexp_gu_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device float *, uint2, ushort, ushort);

// Grouped Routed-Expert Gate+Up+SwiGLU via 8x8 MMA (16 rows x up to 8 tokens/TG, IQ4_NL / Q4_0 / Q8_0)
// Grid: (Q4M_N_FF_EXP/16 = 32, max_tiles, 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_moe_gu_prefill_mma_t(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * expert_buf [[buffer(1)]],
        device const float                * src_x      [[buffer(2)]],
        device const q4m_moe_grp          * grp        [[buffer(3)]],
        device       float                * dst_mid    [[buffer(4)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_tiles) return;

    threadgroup half s_iq4nl[16];
    if constexpr (Q::uses_iq4_lut != 0) {
        const uint tid = sg_id * 32u + lane;
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_N_EMBD / 32u;

    const uint exp_id = grp->tile_exp[tile];
    const uint start  = grp->tile_start[tile];
    const uint len    = grp->tile_len[tile];

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    const uint  n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
    const ulong stride_g = (ulong) n_rows_g * nb * (Q::qs_bytes_per_blk + 2u);
    device const char * wg;
    device const char * wu;
    if (args.cache_mode != 0u) {
        const ulong base = exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT;
        wg = expert_buf + base + args.gate_exp_off;
        wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
    } else {
        wg = expert_buf + args.gate_exp_off + (ulong) exp_id * stride_g;
        wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) exp_id * stride_g);
    }
    device const half * scg_a = (device const half *) (wg + (ulong) n_rows_g * nb * Q::qs_bytes_per_blk);
    device const half * scu_a = (device const half *) (wu + (ulong) n_rows_g * nb * Q::qs_bytes_per_blk);

    device const char * qsg[NT], * qsu[NT];
    device const half * scg[NT], * scu[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint rg = min(i01 + uint(8 * t + fm), Q4M_N_FF_EXP - 1u);
        const uint ru = args.is_merged_gu ? (rg + Q4M_N_FF_EXP) : rg;
        qsg[t] = wg + (ulong) rg * nb * Q::qs_bytes_per_blk;
        scg[t] = scg_a + (ulong) rg * nb;
        qsu[t] = wu + (ulong) ru * nb * Q::qs_bytes_per_blk;
        scu[t] = scu_a + (ulong) ru * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint p_idx = start + min(uint(fn + e), len - 1u);
        const uint tok   = grp->sorted_pairs[p_idx] >> 3;
        y[e] = (device const float2 *) (src_x + (ulong) tok * Q4M_N_EMBD + Q::b_off(fm));
    }

    float acc_g[NT][2], acc_u[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f;
        acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f;
    }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        const float2 b0_0 = y[0][ib * 16u];
        const float2 b0_1 = y[1][ib * 16u];
        const float2 b1_0 = Q::prep_b1(y[0][ib * 16u + Q::b1]);
        const float2 b1_1 = Q::prep_b1(y[1][ib * 16u + Q::b1]);

        typename Q::quants qgc[NT], quc[NT];
        float dgc[NT], duc[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qgc[t] = Q::prep(Q::load_soa(qsg[t], ib, fn));
            dgc[t] = float(scg[t][ib]);
            quc[t] = Q::prep(Q::load_soa(qsu[t], ib, fn));
            duc[t] = float(scu[t][ib]);
        }

        simdgroup_float8x8 mpg[NT], mpu[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            mpg[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            mpu[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const float2 v0 = Q::b1_step(s) ? b1_0 : b0_0;
            const float2 v1 = Q::b1_step(s) ? b1_1 : b0_1;
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const half2 hg = Q::frag_tg(qgc[t], s, s_iq4nl);
                simdgroup_half8x8 mag;
                mag.thread_elements()[0] = hg.x;
                mag.thread_elements()[1] = hg.y;
                simdgroup_multiply_accumulate(mpg[t], mag, mb, mpg[t]);

                const half2 hu = Q::frag_tg(quc[t], s, s_iq4nl);
                simdgroup_half8x8 mau;
                mau.thread_elements()[0] = hu.x;
                mau.thread_elements()[1] = hu.y;
                simdgroup_multiply_accumulate(mpu[t], mau, mb, mpu[t]);
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            acc_g[t][0] = fma(dgc[t], mpg[t].thread_elements()[0], acc_g[t][0]);
            acc_g[t][1] = fma(dgc[t], mpg[t].thread_elements()[1], acc_g[t][1]);
            acc_u[t][0] = fma(duc[t], mpu[t].thread_elements()[0], acc_u[t][0]);
            acc_u[t][1] = fma(duc[t], mpu[t].thread_elements()[1], acc_u[t][1]);
        }
    }

    threadgroup float red_g[NSG * NT * 64]; // 2 KB
    threadgroup float red_u[NSG * NT * 64]; // 2 KB
    const float2 gu_sum = q4m_mma_tg_reduce4_2<NT>(acc_g, acc_u, red_g, red_u, sg_id, lane);
    const uint   idx    = uint(sg_id) * 32u + uint(lane);
    const float  g_sum  = gu_sum.x;
    const float  u_sum  = gu_sum.y;
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   dt    = uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_FF_EXP && dt < len) {
        const uint pair = grp->sorted_pairs[start + dt];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + r0] = q4m_silu(g_sum) * u_sum;
    }
}

template [[host_name("kernel_moe_gu_prefill_mma_iq4nl")]] kernel void kernel_moe_gu_prefill_mma_t<q4m_mma_iq4_nl>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_gu_prefill_mma_q40")]] kernel void kernel_moe_gu_prefill_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_gu_prefill_mma_q80")]] kernel void kernel_moe_gu_prefill_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);

// 16-element sub-block 8x8 MMA step for Q6_K and SoA IQ4_NL (two 8x8 MMAs per sub-block)
template <uint Dtype>
inline void q4m_mma_sub16_step(
        device const char      * w_row,
        device const half      * sc_row,
        uint                     is_global,
        short                    fn,
        threadgroup const half * s_iq4nl,
        simdgroup_float8x8       mb0,
        simdgroup_float8x8       mb1,
        thread float           & acc0,
        thread float           & acc1) {
    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    float ds;
    if constexpr (Dtype == Q4M_TYPE_Q6_K) {
        const uint ib      = is_global >> 4;
        const uint is      = is_global & 15u;
        device const block_q6_K * b = ((device const block_q6_K *) w_row) + ib;
        const uint n       = is >> 3;
        const uint q_idx   = (is >> 1) & 3u;
        const uint l0      = (is & 1u) * 16u + uint(fn);
        const uint l1      = l0 + 8u;
        const uint ql_base = n * 64u + (q_idx & 1u) * 32u;
        const uint qh_base = n * 32u;
        const uint ql_sh   = (q_idx >= 2u) ? 4u : 0u;
        const uint qh_sh   = q_idx * 2u;

        {
            const uint ql01 = ((device const ushort *) (b->ql + ql_base))[l0 >> 1];
            const uint qh01 = ((device const ushort *) (b->qh + qh_base))[l0 >> 1];
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = half(int((((ql01      ) >> ql_sh) & 0x0Fu) | ((((qh01      ) >> qh_sh) & 3u) << 4)) - 32);
            ma.thread_elements()[1] = half(int((((ql01 >> 8u) >> ql_sh) & 0x0Fu) | ((((qh01 >> 8u) >> qh_sh) & 3u) << 4)) - 32);
            simdgroup_multiply_accumulate(mp, ma, mb0, mp);
        }
        {
            const uint ql01 = ((device const ushort *) (b->ql + ql_base))[l1 >> 1];
            const uint qh01 = ((device const ushort *) (b->qh + qh_base))[l1 >> 1];
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = half(int((((ql01      ) >> ql_sh) & 0x0Fu) | ((((qh01      ) >> qh_sh) & 3u) << 4)) - 32);
            ma.thread_elements()[1] = half(int((((ql01 >> 8u) >> ql_sh) & 0x0Fu) | ((((qh01 >> 8u) >> qh_sh) & 3u) << 4)) - 32);
            simdgroup_multiply_accumulate(mp, ma, mb1, mp);
        }
        ds = float(b->d) * float(b->scales[is]);
    } else {
        // SoA IQ4_NL
        const uint ib = is_global >> 1;
        const uint sh = (is_global & 1u) * 4u;
        device const ushort * qs = (device const ushort *) (w_row + (ulong) ib * 16ul);
        {
            const uint q01 = qs[uint(fn) >> 1];
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = s_iq4nl[(q01 >> sh) & 0x0Fu];
            ma.thread_elements()[1] = s_iq4nl[((q01 >> 8u) >> sh) & 0x0Fu];
            simdgroup_multiply_accumulate(mp, ma, mb0, mp);
        }
        {
            const uint q01 = qs[(8u + uint(fn)) >> 1];
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = s_iq4nl[(q01 >> sh) & 0x0Fu];
            ma.thread_elements()[1] = s_iq4nl[((q01 >> 8u) >> sh) & 0x0Fu];
            simdgroup_multiply_accumulate(mp, ma, mb1, mp);
        }
        ds = float(sc_row[ib]);
    }
    acc0 = fma(ds, mp.thread_elements()[0], acc0);
    acc1 = fma(ds, mp.thread_elements()[1], acc1);
}

// Grouped Routed-Expert Gate+Up+SwiGLU via 8x8 MMA for Q6_K / mixed (IQ4_NL, Q6_K) layers
// Grid: (Q4M_N_FF_EXP/16 = 32, max_tiles, 1), Threads: (128, 1, 1)
template <uint GateDtype, uint UpDtype>
kernel void kernel_moe_gu_prefill_mixed_t(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * expert_buf [[buffer(1)]],
        device const float                * src_x      [[buffer(2)]],
        device const q4m_moe_grp          * grp        [[buffer(3)]],
        device       float                * dst_mid    [[buffer(4)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_tiles) return;

    threadgroup half s_iq4nl[16];
    if constexpr (GateDtype == Q4M_TYPE_IQ4_NL || UpDtype == Q4M_TYPE_IQ4_NL) {
        const uint tid = sg_id * 32u + lane;
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr short NSG   = 4;
    constexpr short NT    = 2;
    constexpr uint  nb_16 = Q4M_N_EMBD / 16u; // 128

    const uint exp_id = grp->tile_exp[tile];
    const uint start  = grp->tile_start[tile];
    const uint len    = grp->tile_len[tile];

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    const uint  n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
    const uint  n_rows_u = args.is_merged_gu ? n_rows_g : Q4M_N_FF_EXP;
    const ulong g_stride = expert_slice_bytes(GateDtype, Q4M_N_EMBD, n_rows_g);
    const ulong u_stride = expert_slice_bytes(UpDtype,   Q4M_N_EMBD, Q4M_N_FF_EXP);
    device const char * wg;
    device const char * wu;
    if (args.cache_mode != 0u) {
        const ulong base = exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT;
        wg = expert_buf + base + args.gate_exp_off;
        wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
    } else {
        wg = expert_buf + args.gate_exp_off + (ulong) exp_id * g_stride;
        wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) exp_id * u_stride);
    }

    constexpr uint nb32 = Q4M_N_EMBD / 32u;
    constexpr uint nb256 = Q4M_N_EMBD / 256u;
    device const half * scg_a = (GateDtype == Q4M_TYPE_IQ4_NL)
        ? (device const half *) (wg + (ulong) n_rows_g * nb32 * 16ul) : nullptr;
    device const half * scu_a = (UpDtype == Q4M_TYPE_IQ4_NL)
        ? (device const half *) (wu + (ulong) n_rows_u * nb32 * 16ul) : nullptr;

    device const char * wg_row[NT], * wu_row[NT];
    device const half * scg[NT],    * scu[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint rg = min(i01 + uint(8 * t + fm), Q4M_N_FF_EXP - 1u);
        const uint ru = args.is_merged_gu ? (rg + Q4M_N_FF_EXP) : rg;
        if constexpr (GateDtype == Q4M_TYPE_Q6_K) {
            wg_row[t] = (device const char *) ((device const block_q6_K *) wg + (ulong) rg * nb256);
            scg[t]    = nullptr;
        } else {
            wg_row[t] = wg + (ulong) rg * nb32 * 16ul;
            scg[t]    = scg_a + (ulong) rg * nb32;
        }
        if constexpr (UpDtype == Q4M_TYPE_Q6_K) {
            wu_row[t] = (device const char *) ((device const block_q6_K *) wu + (ulong) ru * nb256);
            scu[t]    = nullptr;
        } else {
            wu_row[t] = wu + (ulong) ru * nb32 * 16ul;
            scu[t]    = scu_a + (ulong) ru * nb32;
        }
    }

    device const float * x_ptr[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint p_idx = start + min(uint(fn + e), len - 1u);
        const uint tok   = grp->sorted_pairs[p_idx] >> 3;
        x_ptr[e] = src_x + (ulong) tok * Q4M_N_EMBD + uint(fm);
    }

    float acc_g[NT][2], acc_u[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f;
        acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f;
    }

    for (uint is_g = sg_id; is_g < nb_16; is_g += NSG) {
        const uint k_off = is_g * 16u;
        simdgroup_float8x8 mb0, mb1;
        mb0.thread_elements()[0] = x_ptr[0][k_off];
        mb0.thread_elements()[1] = x_ptr[1][k_off];
        mb1.thread_elements()[0] = x_ptr[0][k_off + 8u];
        mb1.thread_elements()[1] = x_ptr[1][k_off + 8u];

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            q4m_mma_sub16_step<GateDtype>(wg_row[t], scg[t], is_g, fn, s_iq4nl, mb0, mb1, acc_g[t][0], acc_g[t][1]);
            q4m_mma_sub16_step<UpDtype>  (wu_row[t], scu[t], is_g, fn, s_iq4nl, mb0, mb1, acc_u[t][0], acc_u[t][1]);
        }
    }

    threadgroup float red_g[NSG * NT * 64]; // 2 KB
    threadgroup float red_u[NSG * NT * 64]; // 2 KB
    const float2 gu_sum = q4m_mma_tg_reduce4_2<NT>(acc_g, acc_u, red_g, red_u, sg_id, lane);
    const uint   idx    = uint(sg_id) * 32u + uint(lane);
    const float  g_sum  = gu_sum.x;
    const float  u_sum  = gu_sum.y;
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   dt    = uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_FF_EXP && dt < len) {
        const uint pair = grp->sorted_pairs[start + dt];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        dst_mid[((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + r0] = q4m_silu(g_sum) * u_sum;
    }
}

template [[host_name("kernel_moe_gu_prefill_mixed_iq4nl_q6k")]] kernel void kernel_moe_gu_prefill_mixed_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_gu_prefill_mixed_q6k_iq4nl")]] kernel void kernel_moe_gu_prefill_mixed_t<Q4M_TYPE_Q6_K, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_gu_prefill_mixed_q6k_q6k")]] kernel void kernel_moe_gu_prefill_mixed_t<Q4M_TYPE_Q6_K, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);

// Prefill Shared-Expert Down via 8x8 MMA (16 rows x 8 tokens/TG, Q8_0 / Q4_0): initializes dst_acc[T, 2048]
// Grid: (Q4M_N_EMBD/16 = 128, ceil(T/8), 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_moe_shexp_down_mma_t(
        constant q4m_kargs_moe & args        [[buffer(0)]],
        device const char      * trunk_buf   [[buffer(1)]],
        device const float     * src_mid     [[buffer(2)]],
        device const float     * exp_weights [[buffer(3)]],
        device       float     * dst_acc     [[buffer(4)]], // [T, 2048]
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_N_FF_SHEXP / 32u; // 16

    const uint t_base = tgpig.y * 8u;
    if (t_base >= args.n_tokens) return;

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    device const char * wd     = trunk_buf + args.sh_d_off;
    device const half * sc_all = (device const half *) (wd + (ulong) Q4M_N_EMBD * nb * Q::qs_bytes_per_blk);

    device const char * qs_row[NT];
    device const half * sc_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), Q4M_N_EMBD - 1u);
        qs_row[t] = wd + (ulong) r * nb * Q::qs_bytes_per_blk;
        sc_row[t] = sc_all + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint tok = min(t_base + uint(fn + e), args.n_tokens - 1u);
        y[e] = (device const float2 *) (src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED) * Q4M_N_FF_EXP + Q::b_off(fm));
    }

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        const float2 b0_0 = y[0][ib * 16u];
        const float2 b0_1 = y[1][ib * 16u];
        const float2 b1_0 = Q::prep_b1(y[0][ib * 16u + Q::b1]);
        const float2 b1_1 = Q::prep_b1(y[1][ib * 16u + Q::b1]);

        typename Q::quants qc[NT];
        float dc[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(Q::load_soa(qs_row[t], ib, fn));
            dc[t] = float(sc_row[t][ib]);
        }

        q4m_mma_blk32_step_tg<Q, NT>(qc, dc, b0_0, b0_1, b1_0, b1_1, nullptr, acc);
    }

    threadgroup float red[NSG * NT * 64]; // 2 KB
    const float sum = q4m_mma_tg_reduce4<NT>(acc, red, sg_id, lane);
    const uint idx  = uint(sg_id) * 32u + uint(lane);
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   tok   = t_base + uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_EMBD && tok < args.n_tokens) {
        const float w_sh = exp_weights[(ulong) tok * Q4M_N_EXPERT_SLOTS + Q4M_N_EXPERT_USED];
        dst_acc[(ulong) tok * Q4M_N_EMBD + r0] = sum * w_sh;
    }
}

template [[host_name("kernel_moe_shexp_down_mma_q8_0")]] kernel void kernel_moe_shexp_down_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);
template [[host_name("kernel_moe_shexp_down_mma_q4_0")]] kernel void kernel_moe_shexp_down_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const float *, device float *, uint2, ushort, ushort);

// Grouped Routed-Expert Down via 8x8 MMA (16 rows x up to 8 tokens/TG, IQ4_NL / Q4_0 / Q8_0) + atomic float add
// Grid: (Q4M_N_EMBD/16 = 128, max_tiles, 1), Threads: (128, 1, 1)
template <typename Q>
kernel void kernel_moe_down_prefill_mma_t(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * expert_buf  [[buffer(1)]],
        device const float                * src_mid     [[buffer(2)]],
        device const q4m_moe_grp          * grp         [[buffer(3)]],
        device const float                * exp_weights [[buffer(4)]],
        device       float                * dst_acc     [[buffer(5)]], // [T, 2048]
        device const q4m_layer_slot_table * exp_slots   [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_tiles) return;

    threadgroup half s_iq4nl[16];
    if constexpr (Q::uses_iq4_lut != 0) {
        const uint tid = sg_id * 32u + lane;
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr short NSG = 4;
    constexpr short NT  = 2;
    constexpr uint  nb  = Q4M_N_FF_EXP / 32u; // 16

    const uint exp_id = grp->tile_exp[tile];
    const uint start  = grp->tile_start[tile];
    const uint len    = grp->tile_len[tile];

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    const ulong d_stride = (ulong) Q4M_N_EMBD * nb * (Q::qs_bytes_per_blk + 2u);
    device const char * wd = (args.cache_mode != 0u)
        ? (expert_buf + (exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
        : (expert_buf + args.down_exp_off + (ulong) exp_id * d_stride);
    device const half * sc_all = (device const half *) (wd + (ulong) Q4M_N_EMBD * nb * Q::qs_bytes_per_blk);

    device const char * qs_row[NT];
    device const half * sc_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), Q4M_N_EMBD - 1u);
        qs_row[t] = wd + (ulong) r * nb * Q::qs_bytes_per_blk;
        sc_row[t] = sc_all + (ulong) r * nb;
    }

    device const float2 * y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint pair = grp->sorted_pairs[start + min(uint(fn + e), len - 1u)];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        y[e] = (device const float2 *) (src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + Q::b_off(fm));
    }

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    for (uint ib = sg_id; ib < nb; ib += NSG) {
        const float2 b0_0 = y[0][ib * 16u];
        const float2 b0_1 = y[1][ib * 16u];
        const float2 b1_0 = Q::prep_b1(y[0][ib * 16u + Q::b1]);
        const float2 b1_1 = Q::prep_b1(y[1][ib * 16u + Q::b1]);

        typename Q::quants qc[NT];
        float dc[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(Q::load_soa(qs_row[t], ib, fn));
            dc[t] = float(sc_row[t][ib]);
        }

        q4m_mma_blk32_step_tg<Q, NT>(qc, dc, b0_0, b0_1, b1_0, b1_1, s_iq4nl, acc);
    }

    threadgroup float red[NSG * NT * 64]; // 2 KB
    const float sum = q4m_mma_tg_reduce4<NT>(acc, red, sg_id, lane);
    const uint idx  = uint(sg_id) * 32u + uint(lane);
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   dt    = uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_EMBD && dt < len) {
        const uint pair = grp->sorted_pairs[start + dt];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        const float w   = exp_weights[(ulong) tok * Q4M_N_EXPERT_SLOTS + slot];
        atomic_fetch_add_explicit((device atomic_float *) (dst_acc + (ulong) tok * Q4M_N_EMBD + r0),
                                  sum * w, memory_order_relaxed);
    }
}

template [[host_name("kernel_moe_down_prefill_mma_iq4nl")]] kernel void kernel_moe_down_prefill_mma_t<q4m_mma_iq4_nl>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_down_prefill_mma_q40")]] kernel void kernel_moe_down_prefill_mma_t<q4m_mma_q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);
template [[host_name("kernel_moe_down_prefill_mma_q80")]] kernel void kernel_moe_down_prefill_mma_t<q4m_mma_q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, ushort, ushort);

// Grouped Routed-Expert Down via 8x8 MMA for Q6_K layers + atomic float accumulate
// Grid: (Q4M_N_EMBD/16 = 128, max_tiles, 1), Threads: (128, 1, 1)
kernel void kernel_moe_down_prefill_q6k(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * expert_buf  [[buffer(1)]],
        device const float                * src_mid     [[buffer(2)]],
        device const q4m_moe_grp          * grp         [[buffer(3)]],
        device const float                * exp_weights [[buffer(4)]],
        device       float                * dst_acc     [[buffer(5)]],
        device const q4m_layer_slot_table * exp_slots   [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_tiles) return;

    constexpr short NSG   = 4;
    constexpr short NT    = 2;
    constexpr uint  nb_16 = Q4M_N_FF_EXP / 16u;  // 32
    constexpr uint  nb256 = Q4M_N_FF_EXP / 256u; // 2

    const uint exp_id = grp->tile_exp[tile];
    const uint start  = grp->tile_start[tile];
    const uint len    = grp->tile_len[tile];

    const short fm  = q4m_mma_lane_fm(lane);
    const short fn  = q4m_mma_lane_fn(lane);
    const uint  i01 = tgpig.x * 16u;

    const ulong d_stride = expert_slice_bytes(Q4M_TYPE_Q6_K, Q4M_N_FF_EXP, Q4M_N_EMBD);
    device const block_q6_K * wd = (device const block_q6_K *) ((args.cache_mode != 0u)
        ? (expert_buf + (exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
        : (expert_buf + args.down_exp_off + (ulong) exp_id * d_stride));

    device const char * wd_row[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const uint r = min(i01 + uint(8 * t + fm), Q4M_N_EMBD - 1u);
        wd_row[t] = (device const char *) (wd + (ulong) r * nb256);
    }

    device const float * x_ptr[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        const uint pair = grp->sorted_pairs[start + min(uint(fn + e), len - 1u)];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        x_ptr[e] = src_mid + ((ulong) tok * Q4M_N_EXPERT_SLOTS + slot) * Q4M_N_FF_EXP + uint(fm);
    }

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    for (uint is_g = sg_id; is_g < nb_16; is_g += NSG) {
        const uint k_off = is_g * 16u;
        simdgroup_float8x8 mb0, mb1;
        mb0.thread_elements()[0] = x_ptr[0][k_off];
        mb0.thread_elements()[1] = x_ptr[1][k_off];
        mb1.thread_elements()[0] = x_ptr[0][k_off + 8u];
        mb1.thread_elements()[1] = x_ptr[1][k_off + 8u];

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            q4m_mma_sub16_step<Q4M_TYPE_Q6_K>(wd_row[t], nullptr, is_g, fn, nullptr, mb0, mb1, acc[t][0], acc[t][1]);
        }
    }

    threadgroup float red[NSG * NT * 64]; // 2 KB
    const float sum = q4m_mma_tg_reduce4<NT>(acc, red, sg_id, lane);
    const uint idx  = uint(sg_id) * 32u + uint(lane);
    const uint   t_out = idx >> 6;
    const ushort l     = ushort((idx & 63u) >> 1);
    const uint   e_out = idx & 1u;
    const uint   r0    = i01 + 8u * t_out + uint(q4m_mma_lane_fm(l));
    const uint   dt    = uint(q4m_mma_lane_fn(l)) + e_out;
    if (r0 < Q4M_N_EMBD && dt < len) {
        const uint pair = grp->sorted_pairs[start + dt];
        const uint tok  = pair >> 3;
        const uint slot = pair & 7u;
        const float w   = exp_weights[(ulong) tok * Q4M_N_EXPERT_SLOTS + slot];
        atomic_fetch_add_explicit((device atomic_float *) (dst_acc + (ulong) tok * Q4M_N_EMBD + r0),
                                  sum * w, memory_order_relaxed);
    }
}

// ============================================================================
// Hot 64-token Metal 4 64x64x32 matmul2d MoE Prefill Kernels (for experts with >= 16 tokens)
// ============================================================================

// Dequant 16 consecutive weights of row `r` at 32-element block `kb`, half `half_b` (0 = 0..15, 1 = 16..31)
template <uint Dtype>
inline void dequant_moe_row16(
        device const char      * w_base,
        device const half      * sc_base,
        uint                     K,
        uint                     r,
        uint                     kb,
        uint                     half_b,
        threadgroup const half * s_iq4nl,
        thread half4           & o0,
        thread half4           & o1,
        thread half4           & o2,
        thread half4           & o3) {
    if constexpr (Dtype == Q4M_TYPE_IQ4_NL) {
        const uint nb = K / 32u;
        const ulong b_idx = (ulong) r * nb + kb;
        const uint4 q = ((device const uint4 *) w_base)[b_idx];
        const half  d = sc_base[b_idx];
        const uint sh = half_b * 4u;
        const uint q0 = q.x >> sh;
        const uint q1 = q.y >> sh;
        const uint q2 = q.z >> sh;
        const uint q3 = q.w >> sh;
        o0 = half4(s_iq4nl[ q0        & 0xFu], s_iq4nl[(q0 >>  8) & 0xFu],
                   s_iq4nl[(q0 >> 16) & 0xFu], s_iq4nl[(q0 >> 24) & 0xFu]) * d;
        o1 = half4(s_iq4nl[ q1        & 0xFu], s_iq4nl[(q1 >>  8) & 0xFu],
                   s_iq4nl[(q1 >> 16) & 0xFu], s_iq4nl[(q1 >> 24) & 0xFu]) * d;
        o2 = half4(s_iq4nl[ q2        & 0xFu], s_iq4nl[(q2 >>  8) & 0xFu],
                   s_iq4nl[(q2 >> 16) & 0xFu], s_iq4nl[(q2 >> 24) & 0xFu]) * d;
        o3 = half4(s_iq4nl[ q3        & 0xFu], s_iq4nl[(q3 >>  8) & 0xFu],
                   s_iq4nl[(q3 >> 16) & 0xFu], s_iq4nl[(q3 >> 24) & 0xFu]) * d;
    } else if constexpr (Dtype == Q4M_TYPE_Q4_0) {
        const uint nb = K / 32u;
        const ulong b_idx = (ulong) r * nb + kb;
        const uint4 q = ((device const uint4 *) w_base)[b_idx];
        const half  d = sc_base[b_idx];
        const uint sh = half_b * 4u;
        o0 = (half4(as_type<uchar4>((q.x >> sh) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
        o1 = (half4(as_type<uchar4>((q.y >> sh) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
        o2 = (half4(as_type<uchar4>((q.z >> sh) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
        o3 = (half4(as_type<uchar4>((q.w >> sh) & 0x0F0F0F0Fu)) - half4(8.0h)) * d;
    } else if constexpr (Dtype == Q4M_TYPE_Q8_0) {
        const uint nb = K / 32u;
        const ulong b_idx = (ulong) r * nb + kb;
        const uint4 q = ((device const uint4 *) w_base)[b_idx * 2ul + half_b];
        const half  d = sc_base[b_idx];
        o0 = half4(as_type<char4>(q.x)) * d;
        o1 = half4(as_type<char4>(q.y)) * d;
        o2 = half4(as_type<char4>(q.z)) * d;
        o3 = half4(as_type<char4>(q.w)) * d;
    } else {
        // Q6_K (2-byte aligned loads since sizeof(block_q6_K) == 210)
        const uint nb256 = K / 256u;
        device const block_q6_K * b = (device const block_q6_K *) w_base + (ulong) r * nb256 + (kb >> 3);
        const uint sb32   = kb & 7u;
        const uint n      = sb32 >> 2;
        const uint q_idx  = sb32 & 3u;
        const uint is     = sb32 * 2u + half_b;
        const uint l_base = half_b * 16u;
        const uint ql_off = n * 64u + (q_idx & 1u) * 32u + l_base;
        const uint qh_off = n * 32u + l_base;
        const uint ql_sh  = (q_idx >= 2u) ? 4u : 0u;
        const uint qh_sh  = q_idx * 2u;
        const half ds     = half(float(b->d) * float(b->scales[is]));

        device const ushort * qlp = (device const ushort *) (b->ql + ql_off);
        device const ushort * qhp = (device const ushort *) (b->qh + qh_off);
        const uint ql0 = uint(qlp[0]) | (uint(qlp[1]) << 16);
        const uint ql1 = uint(qlp[2]) | (uint(qlp[3]) << 16);
        const uint ql2 = uint(qlp[4]) | (uint(qlp[5]) << 16);
        const uint ql3 = uint(qlp[6]) | (uint(qlp[7]) << 16);
        const uint qh0 = uint(qhp[0]) | (uint(qhp[1]) << 16);
        const uint qh1 = uint(qhp[2]) | (uint(qhp[3]) << 16);
        const uint qh2 = uint(qhp[4]) | (uint(qhp[5]) << 16);
        const uint qh3 = uint(qhp[6]) | (uint(qhp[7]) << 16);
        o0 = (half4(as_type<uchar4>(((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4))) - half4(32.0h)) * ds;
        o1 = (half4(as_type<uchar4>(((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4))) - half4(32.0h)) * ds;
        o2 = (half4(as_type<uchar4>(((ql2 >> ql_sh) & 0x0F0F0F0Fu) | (((qh2 >> qh_sh) & 0x03030303u) << 4))) - half4(32.0h)) * ds;
        o3 = (half4(as_type<uchar4>(((ql3 >> ql_sh) & 0x0F0F0F0Fu) | (((qh3 >> qh_sh) & 0x03030303u) << 4))) - half4(32.0h)) * ds;
    }
}

// Hot Routed-Expert Gate+Up+SwiGLU via Metal 4 64x64x32 matmul2d (64 rows x 16..64 tokens/TG)
// Grid: (Q4M_N_FF_EXP/64 = 8, max_hot_tiles, 1), Threads: (128, 1, 1)
template <uint GateDtype, uint UpDtype>
kernel void kernel_moe_gu_prefill_hot_t(
        constant q4m_kargs_moe            & args       [[buffer(0)]],
        device const char                 * expert_buf [[buffer(1)]],
        device const float                * src_x      [[buffer(2)]],
        device const q4m_moe_grp          * grp        [[buffer(3)]],
        device       float                * dst_mid    [[buffer(4)]],
        device const q4m_layer_slot_table * exp_slots  [[buffer(5)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_hot_tiles) return;

    threadgroup half s_iq4nl[16];
    if constexpr (GateDtype == Q4M_TYPE_IQ4_NL || UpDtype == Q4M_TYPE_IQ4_NL) {
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
    }

    const uint exp_id = grp->hot_exp[tile];
    const uint start  = grp->hot_start[tile];
    const uint len    = grp->hot_len[tile];
    const uint r0     = tgpig.x * 64u;

    threadgroup uint s_tok[64];
    threadgroup uint s_slot[64];
    if (tid < 64u) {
        const uint pair = grp->sorted_pairs[start + min(tid, len - 1u)];
        s_tok[tid]  = pair >> 3;
        s_slot[tid] = pair & 7u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint nb = Q4M_N_EMBD / 32u; // 64
    const uint  n_rows_g = args.is_merged_gu ? (Q4M_N_FF_EXP * 2u) : Q4M_N_FF_EXP;
    const uint  n_rows_u = args.is_merged_gu ? n_rows_g : Q4M_N_FF_EXP;
    const ulong g_stride = expert_slice_bytes(GateDtype, Q4M_N_EMBD, n_rows_g);
    const ulong u_stride = expert_slice_bytes(UpDtype,   Q4M_N_EMBD, Q4M_N_FF_EXP);
    device const char * wg;
    device const char * wu;
    if (args.cache_mode != 0u) {
        const ulong base = exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT;
        wg = expert_buf + base + args.gate_exp_off;
        wu = args.is_merged_gu ? wg : (expert_buf + base + args.up_exp_off);
    } else {
        wg = expert_buf + args.gate_exp_off + (ulong) exp_id * g_stride;
        wu = args.is_merged_gu ? wg : (expert_buf + args.up_exp_off + (ulong) exp_id * u_stride);
    }

    device const half * scg = (GateDtype == Q4M_TYPE_Q6_K) ? nullptr
        : (device const half *) (wg + (ulong) n_rows_g * nb * (GateDtype == Q4M_TYPE_Q8_0 ? 32ul : 16ul));
    device const half * scu = (UpDtype == Q4M_TYPE_Q6_K) ? nullptr
        : (device const half *) (wu + (ulong) n_rows_u * nb * (UpDtype == Q4M_TYPE_Q8_0 ? 32ul : 16ul));

    threadgroup half sX[64 * 40]; // 5 KB
    threadgroup half sW[64 * 40]; // 5 KB

    auto tX = tensor(sX, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 40}));
    auto tW = tensor(sW, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 40}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 32, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cG = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), half>();
    auto cU = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), half>();
    for (uint i = 0; i < cG.get_capacity(); ++i) { cG[i] = 0.0h; cU[i] = 0.0h; }

    const uint lane_row = tid >> 1; // 0..63
    const uint half_b   = tid & 1u; // 0..1 (16 K-elements per thread)
    const uint rg       = r0 + lane_row;
    const uint ru       = args.is_merged_gu ? (rg + Q4M_N_FF_EXP) : rg;
    const uint tok_l    = s_tok[lane_row];

    threadgroup half4 * sX_dst = (threadgroup half4 *) (sX + lane_row * 40u + half_b * 16u);
    threadgroup half4 * sW_dst = (threadgroup half4 *) (sW + lane_row * 40u + half_b * 16u);

    for (uint kb = 0; kb < nb; ++kb) {
        if (lane_row < len) {
            device const float4 * x4 = (device const float4 *) (src_x + (ulong) tok_l * Q4M_N_EMBD + kb * 32u + half_b * 16u);
            sX_dst[0] = half4(clamp(x4[0], -65504.0f, 65504.0f));
            sX_dst[1] = half4(clamp(x4[1], -65504.0f, 65504.0f));
            sX_dst[2] = half4(clamp(x4[2], -65504.0f, 65504.0f));
            sX_dst[3] = half4(clamp(x4[3], -65504.0f, 65504.0f));
        } else {
            sX_dst[0] = half4(0.0h);
            sX_dst[1] = half4(0.0h);
            sX_dst[2] = half4(0.0h);
            sX_dst[3] = half4(0.0h);
        }

        half4 g0, g1, g2, g3;
        dequant_moe_row16<GateDtype>(wg, scg, Q4M_N_EMBD, rg, kb, half_b, s_iq4nl, g0, g1, g2, g3);
        sW_dst[0] = g0; sW_dst[1] = g1; sW_dst[2] = g2; sW_dst[3] = g3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tX, tW, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 u0, u1, u2, u3;
        dequant_moe_row16<UpDtype>(wu, scu, Q4M_N_EMBD, ru, kb, half_b, s_iq4nl, u0, u1, u2, u3);
        sW_dst[0] = u0; sW_dst[1] = u1; sW_dst[2] = u2; sW_dst[3] = u3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tX, tW, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            const uint r  = r0 + uint(idx[0]);
            const uint dt = uint(idx[1]);
            if (dt < len && r < Q4M_N_FF_EXP) {
                dst_mid[((ulong) s_tok[dt] * Q4M_N_EXPERT_SLOTS + s_slot[dt]) * Q4M_N_FF_EXP + r] =
                    q4m_silu(float(cG[i])) * float(cU[i]);
            }
        }
    }
}

template [[host_name("kernel_moe_gu_prefill_hot_iq4nl_iq4nl")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_gu_prefill_hot_iq4nl_q6k")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_IQ4_NL, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_gu_prefill_hot_q6k_iq4nl")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_Q6_K, Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_gu_prefill_hot_q6k_q6k")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_Q6_K, Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_gu_prefill_hot_q40_q40")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_Q4_0, Q4M_TYPE_Q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_gu_prefill_hot_q80_q80")]] kernel void kernel_moe_gu_prefill_hot_t<Q4M_TYPE_Q8_0, Q4M_TYPE_Q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device float *, device const q4m_layer_slot_table *, uint2, uint);

// Hot Routed-Expert Down via Metal 4 64x64x32 matmul2d (64 rows x 16..64 tokens/TG) + atomic float accumulate
// Grid: (Q4M_N_EMBD/64 = 32, max_hot_tiles, 1), Threads: (128, 1, 1)
template <uint DownDtype>
kernel void kernel_moe_down_prefill_hot_t(
        constant q4m_kargs_moe            & args        [[buffer(0)]],
        device const char                 * expert_buf  [[buffer(1)]],
        device const float                * src_mid     [[buffer(2)]],
        device const q4m_moe_grp          * grp         [[buffer(3)]],
        device const float                * exp_weights [[buffer(4)]],
        device       float                * dst_acc     [[buffer(5)]],
        device const q4m_layer_slot_table * exp_slots   [[buffer(6)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint tile = tgpig.y;
    if (tile >= grp->n_hot_tiles) return;

    threadgroup half s_iq4nl[16];
    if constexpr (DownDtype == Q4M_TYPE_IQ4_NL) {
        if (tid < 16u) s_iq4nl[tid] = kvalues_iq4nl_h[tid];
    }

    const uint exp_id = grp->hot_exp[tile];
    const uint start  = grp->hot_start[tile];
    const uint len    = grp->hot_len[tile];
    const uint d0     = tgpig.x * 64u;

    threadgroup uint  s_tok[64];
    threadgroup uint  s_slot[64];
    threadgroup float s_wt[64];
    if (tid < 64u) {
        const uint pair = grp->sorted_pairs[start + min(tid, len - 1u)];
        const uint tk   = pair >> 3;
        const uint sl   = pair & 7u;
        s_tok[tid]  = tk;
        s_slot[tid] = sl;
        s_wt[tid]   = exp_weights[(ulong) tk * Q4M_N_EXPERT_SLOTS + sl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint nb = Q4M_N_FF_EXP / 32u; // 16
    const ulong d_stride = expert_slice_bytes(DownDtype, Q4M_N_FF_EXP, Q4M_N_EMBD);
    device const char * wd = (args.cache_mode != 0u)
        ? (expert_buf + (exp_slots->off[exp_id] & ~Q4M_EXP_HIT_BIT) + args.down_exp_off)
        : (expert_buf + args.down_exp_off + (ulong) exp_id * d_stride);
    device const half * sc = (DownDtype == Q4M_TYPE_Q6_K) ? nullptr
        : (device const half *) (wd + (ulong) Q4M_N_EMBD * nb * (DownDtype == Q4M_TYPE_Q8_0 ? 32ul : 16ul));

    threadgroup half sX[64 * 40]; // 5 KB
    threadgroup half sW[64 * 40]; // 5 KB

    auto tX = tensor(sX, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 40}));
    auto tW = tensor(sW, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 40}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 32, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cD = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    for (uint i = 0; i < cD.get_capacity(); ++i) cD[i] = 0.0f;

    const uint lane_row = tid >> 1;
    const uint half_b   = tid & 1u;
    const uint rd       = d0 + lane_row;
    const ulong mid_off = ((ulong) s_tok[lane_row] * Q4M_N_EXPERT_SLOTS + s_slot[lane_row]) * Q4M_N_FF_EXP;

    threadgroup half4 * sX_dst = (threadgroup half4 *) (sX + lane_row * 40u + half_b * 16u);
    threadgroup half4 * sW_dst = (threadgroup half4 *) (sW + lane_row * 40u + half_b * 16u);

    for (uint kb = 0; kb < nb; ++kb) {
        if (lane_row < len) {
            device const float4 * x4 = (device const float4 *) (src_mid + mid_off + kb * 32u + half_b * 16u);
            sX_dst[0] = half4(clamp(x4[0], -65504.0f, 65504.0f));
            sX_dst[1] = half4(clamp(x4[1], -65504.0f, 65504.0f));
            sX_dst[2] = half4(clamp(x4[2], -65504.0f, 65504.0f));
            sX_dst[3] = half4(clamp(x4[3], -65504.0f, 65504.0f));
        } else {
            sX_dst[0] = half4(0.0h);
            sX_dst[1] = half4(0.0h);
            sX_dst[2] = half4(0.0h);
            sX_dst[3] = half4(0.0h);
        }

        half4 w0, w1, w2, w3;
        dequant_moe_row16<DownDtype>(wd, sc, Q4M_N_FF_EXP, rd, kb, half_b, s_iq4nl, w0, w1, w2, w3);
        sW_dst[0] = w0; sW_dst[1] = w1; sW_dst[2] = w2; sW_dst[3] = w3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tX, tW, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            const uint d  = d0 + uint(idx[0]);
            const uint dt = uint(idx[1]);
            if (dt < len && d < Q4M_N_EMBD) {
                atomic_fetch_add_explicit((device atomic_float *) (dst_acc + (ulong) s_tok[dt] * Q4M_N_EMBD + d),
                                          cD[i] * s_wt[dt], memory_order_relaxed);
            }
        }
    }
}

template [[host_name("kernel_moe_down_prefill_hot_iq4nl")]] kernel void kernel_moe_down_prefill_hot_t<Q4M_TYPE_IQ4_NL>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_down_prefill_hot_q6k")]] kernel void kernel_moe_down_prefill_hot_t<Q4M_TYPE_Q6_K>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_down_prefill_hot_q40")]] kernel void kernel_moe_down_prefill_hot_t<Q4M_TYPE_Q4_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, uint);
template [[host_name("kernel_moe_down_prefill_hot_q80")]] kernel void kernel_moe_down_prefill_hot_t<Q4M_TYPE_Q8_0>(
        constant q4m_kargs_moe &, device const char *, device const float *, device const q4m_moe_grp *, device const float *, device float *, device const q4m_layer_slot_table *, uint2, uint);

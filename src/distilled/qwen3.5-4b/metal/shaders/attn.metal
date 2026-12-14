// Full-Attention fused kernels (hd=256, hq=16, hkv=4, partial NeoX RoPE rot=64, fused sigmoid gate)
// Planar split-scale Q8_0 KV entry: 272 bytes = [256 x int8_t qs] || [8 x half scales] (16B-aligned)

inline float simd_max16(float v) {
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
}

inline void write_kv_q8_block(device char * dst, uint b, uint sub, float v0, float v1) {
    const float amax = simd_max16(max(abs(v0), abs(v1)));
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    ((device int8_t *) dst)[b * 32u + sub]       = int8_t(clamp(rint(v0 * id), -127.0f, 127.0f));
    ((device int8_t *) dst)[b * 32u + sub + 16u] = int8_t(clamp(rint(v1 * id), -127.0f, 127.0f));
    if (sub == 0u) {
        ((device half *) (dst + 256ul))[b] = q35m_to_half(d);
    }
}

inline void dequant_kv_q8_tile(
        device const char * kv_base, uint p0, uint p_cnt, uint kv_r, uint kv_b,
        threadgroup half4 * skv_dst) {
    if (kv_r < p_cnt) {
        device const char * p = kv_base + (ulong) (p0 + kv_r) * Q35M_KV_Q8_STRIDE;
        const half sc = ((device const half *) (p + 256ul))[kv_b];
        device const char4 * qs = (device const char4 *) (p + kv_b * 32u);
        for (uint i = 0; i < 8u; ++i) {
            skv_dst[i] = half4(qs[i]) * sc;
        }
    } else {
        for (uint i = 0; i < 8u; ++i) {
            skv_dst[i] = half4(0.0h);
        }
    }
}

// Step 1: Fused Q/K per-head RMSNorm + partial NeoX RoPE (rot=64) + Planar Q8_0 or F16 KV Cache Write
// Grid: (24, T, 1) -> 0..15 = Q+gate heads, 16..19 = K heads, 20..23 = V heads
// Threads: (128, 1, 1)
template <bool KvF16>
kernel void kernel_attn_prep_rope_kv_t(
        constant q35m_kargs_attn_prep & args         [[buffer(0)]],
        device const char             * layers_buf   [[buffer(1)]],
        device const float            * buf_qkvg     [[buffer(2)]],
        device const int32_t          * buf_pos      [[buffer(3)]],
        device       float            * buf_q_gate   [[buffer(4)]], // [T*4096 half Q] || [T*4096 float gate]
        device       char             * state_buf    [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint blk = tgpig.x;
    const uint t   = tgpig.y;
    if (t >= args.n_tokens) return;

    device const float * row = buf_qkvg + (ulong) t * Q35M_ATTN_QKVG_DIM;
    const int32_t pos = buf_pos[t];

    if (blk >= 20u) {
        const uint h_kv = blk - 20u;
        if constexpr (KvF16) {
            device const float * v_src = row + 9216u + h_kv * 256u;
            device half * v_dst = (device half *) (state_buf + args.v_cache_off) + ((ulong) h_kv * args.kv_cap + uint(pos)) * 256ul;
            v_dst[tid]        = q35m_to_half(v_src[tid]);
            v_dst[tid + 128u] = q35m_to_half(v_src[tid + 128u]);
        } else {
            const uint b    = tid >> 4;
            const uint sub  = tid & 15u;
            device const float * v_src = row + 9216u + h_kv * 256u + b * 32u;
            device char * v_dst = state_buf + args.v_cache_off + ((ulong) h_kv * args.kv_cap + uint(pos)) * Q35M_KV_Q8_STRIDE;
            write_kv_q8_block(v_dst, b, sub, v_src[sub], v_src[sub + 16u]);
        }
        return;
    }

    threadgroup float svec[256];
    threadgroup float sg_tmp[4];

    const bool is_q = (blk < 16u);
    const uint h    = is_q ? blk : (blk - 16u);
    device const float * src    = is_q ? (row + h * 512u) : (row + 8192u + h * 256u);
    device const float * norm_w = (device const float *) (layers_buf + (is_q ? args.q_norm_off : args.k_norm_off));

    const float v0 = src[tid];
    const float v1 = src[tid + 128u];
    const float inv_rms = rsqrt(tg_sum4(v0 * v0 + v1 * v1, sg_tmp, sg_id, lane) / 256.0f + args.eps);

    svec[tid]        = v0 * inv_rms * norm_w[tid];
    svec[tid + 128u] = v1 * inv_rms * norm_w[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial NeoX RoPE on dims 0..63 (pairs (ic, ic + 32) for ic = 0..31)
    if (tid < 32u) {
        const float freq  = pow(args.rope_freq_base, -2.0f * float(tid) / float(Q35M_ATTN_N_ROT));
        const float theta = float(pos) * freq;
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = svec[tid];
        const float x1 = svec[tid + 32u];
        svec[tid]       = x0 * c - x1 * s;
        svec[tid + 32u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        device half  * q_dst = (device half *) buf_q_gate + (ulong) t * 4096u + h * 256u;
        device float * g_dst = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + h * 256u;
        device const float * g_src = row + h * 512u + 256u;

        q_dst[tid]        = q35m_to_half(svec[tid]        * Q35M_ATTN_SCALE);
        q_dst[tid + 128u] = q35m_to_half(svec[tid + 128u] * Q35M_ATTN_SCALE);
        g_dst[tid]        = g_src[tid];
        g_dst[tid + 128u] = g_src[tid + 128u];
    } else {
        if constexpr (KvF16) {
            device half * k_dst = (device half *) (state_buf + args.k_cache_off) + ((ulong) h * args.kv_cap + uint(pos)) * 256ul;
            k_dst[tid]        = q35m_to_half(svec[tid]);
            k_dst[tid + 128u] = q35m_to_half(svec[tid + 128u]);
        } else {
            const uint b   = tid >> 4;
            const uint sub = tid & 15u;
            device char * k_dst = state_buf + args.k_cache_off + ((ulong) h * args.kv_cap + uint(pos)) * Q35M_KV_Q8_STRIDE;
            write_kv_q8_block(k_dst, b, sub, svec[b * 32u + sub], svec[b * 32u + sub + 16u]);
        }
    }
}

template [[host_name("kernel_attn_prep_rope_kv_q8")]]  kernel void kernel_attn_prep_rope_kv_t<false>(
        constant q35m_kargs_attn_prep &, device const char *, device const float *, device const int32_t *,
        device float *, device char *, uint3, uint, uint, uint);
template [[host_name("kernel_attn_prep_rope_kv_f16")]] kernel void kernel_attn_prep_rope_kv_t<true>(
        constant q35m_kargs_attn_prep &, device const char *, device const float *, device const int32_t *,
        device float *, device char *, uint3, uint, uint, uint);

// Step 2a (Decode): GQA-4 L1-Shared Barrier-Free Split-K FlashAttention on Planar Q8_0 or F16 KV
// Grid: (4, n_splits, T) -> 1 TG per (h_kv, split); 4 simdgroups = 4 Q-heads sharing (K, V) in L1
template <bool KvF16>
kernel void kernel_attn_fa_decode_split_t(
        constant q35m_kargs_fa & args        [[buffer(0)]],
        device const float     * buf_q_gate  [[buffer(1)]],
        device const char      * state_buf   [[buffer(2)]],
        device       float     * buf_partial [[buffer(3)]],
        device       float     * dst_out     [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_kv  = tgpig.x;
    const uint sp    = tgpig.y;
    const uint t     = tgpig.z;
    const uint h_q   = h_kv * 4u + sg_id;

    const uint valid_kv = min(args.kv_len, args.q_pos_base + t + 1u);
    const uint chunk    = (valid_kv + args.n_splits - 1u) / args.n_splits;
    const uint p_start  = sp * chunk;
    const uint p_end    = min(p_start + chunk, valid_kv);

    const uint d_base = lane * 8u;
    const uint q8_blk = lane >> 2; // 0..7 (4 lanes per 32-elem Q8_0 block)
    device const half * q_ptr = (device const half *) buf_q_gate + (ulong) t * 4096u + h_q * 256u + d_base;
    const half4 q_lo = *(device const half4 *) (q_ptr);
    const half4 q_hi = *(device const half4 *) (q_ptr + 4u);

    constexpr ulong kv_stride = KvF16 ? ulong(Q35M_KV_F16_STRIDE) : ulong(Q35M_KV_Q8_STRIDE);
    device const char * k_base = state_buf + args.k_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;
    device const char * v_base = state_buf + args.v_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o_lo  = float4(0.0f);
    float4 o_hi  = float4(0.0f);

    for (uint p = p_start; p < p_end; ++p) {
        device const char * kp = k_base + (ulong) p * kv_stride;
        device const char * vp = v_base + (ulong) p * kv_stride;
        float score;
        if constexpr (KvF16) {
            device const half4 * k4 = (device const half4 *) ((device const half *) kp + d_base);
            score = simd_sum(dot(float4(q_lo), float4(k4[0])) + dot(float4(q_hi), float4(k4[1])));
        } else {
            const char4 k0 = ((device const char4 *) (kp + d_base))[0];
            const char4 k1 = ((device const char4 *) (kp + d_base))[1];
            const half  ks = ((device const half  *) (kp + 256ul))[q8_blk];
            score = simd_sum((dot(float4(q_lo), float4(k0)) + dot(float4(q_hi), float4(k1))) * float(ks));
        }
        const float m_new = (p == p_start) ? score : max(m_max, score);
        const float alpha = (p == p_start) ? 0.0f  : exp(m_max - m_new);
        const float w     = exp(score - m_new);
        if constexpr (KvF16) {
            device const half4 * v4 = (device const half4 *) ((device const half *) vp + d_base);
            o_lo = o_lo * alpha + float4(v4[0]) * w;
            o_hi = o_hi * alpha + float4(v4[1]) * w;
        } else {
            const char4 v0 = ((device const char4 *) (vp + d_base))[0];
            const char4 v1 = ((device const char4 *) (vp + d_base))[1];
            const float vw = w * float(((device const half *) (vp + 256ul))[q8_blk]);
            o_lo = o_lo * alpha + float4(v0) * vw;
            o_hi = o_hi * alpha + float4(v1) * vw;
        }
        l_sum = l_sum * alpha + w;
        m_max = m_new;
    }

    if (args.n_splits == 1u) {
        const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
        device const float * g_ptr = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + h_q * 256u + d_base;
        const float4 g_lo = *(device const float4 *) (g_ptr);
        const float4 g_hi = *(device const float4 *) (g_ptr + 4u);
        const float4 s_lo = float4(q35m_sigmoid(g_lo.x), q35m_sigmoid(g_lo.y), q35m_sigmoid(g_lo.z), q35m_sigmoid(g_lo.w));
        const float4 s_hi = float4(q35m_sigmoid(g_hi.x), q35m_sigmoid(g_hi.y), q35m_sigmoid(g_hi.z), q35m_sigmoid(g_hi.w));
        device float * out = dst_out + (ulong) t * 4096u + h_q * 256u + d_base;
        *(device float4 *) (out)      = (o_lo * inv_l) * s_lo;
        *(device float4 *) (out + 4u) = (o_hi * inv_l) * s_hi;
    } else {
        const ulong slot = ((ulong) (t * 16u + h_q) * args.n_splits + sp) * Q35M_FA_PARTIAL_STRIDE;
        device float * pp = buf_partial + slot;
        if (lane == 0) {
            pp[0] = m_max;
            pp[1] = l_sum;
        }
        *(device float4 *) (pp + 4u + d_base)      = o_lo;
        *(device float4 *) (pp + 4u + d_base + 4u) = o_hi;
    }
}

template [[host_name("kernel_attn_fa_decode_split_q8")]]  kernel void kernel_attn_fa_decode_split_t<false>(
        constant q35m_kargs_fa &, device const float *, device const char *, device float *, device float *,
        uint3, uint, uint);
template [[host_name("kernel_attn_fa_decode_split_f16")]] kernel void kernel_attn_fa_decode_split_t<true>(
        constant q35m_kargs_fa &, device const float *, device const char *, device float *, device float *,
        uint3, uint, uint);

// Step 2b (Decode): Reduce split-K partials + fused sigmoid gate
// Grid: (16, T, 1), Threads: (128, 1, 1)
kernel void kernel_attn_fa_decode_reduce(
        constant q35m_kargs_fa & args        [[buffer(0)]],
        device const float     * buf_partial [[buffer(1)]],
        device const float     * buf_q_gate  [[buffer(2)]],
        device       float     * dst_out     [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint h_q = tgpig.x;
    const uint t   = tgpig.y;

    const ulong base_slot = (ulong) (t * 16u + h_q) * args.n_splits * Q35M_FA_PARTIAL_STRIDE;
    device const float * pp = buf_partial + base_slot;

    float m_max = -1e30f;
    for (uint sp = 0; sp < args.n_splits; ++sp) {
        if (pp[sp * Q35M_FA_PARTIAL_STRIDE + 1u] > 0.0f) {
            m_max = max(m_max, pp[sp * Q35M_FA_PARTIAL_STRIDE + 0u]);
        }
    }

    float l_sum = 0.0f;
    float o0    = 0.0f;
    float o1    = 0.0f;
    for (uint sp = 0; sp < args.n_splits; ++sp) {
        device const float * s = pp + sp * Q35M_FA_PARTIAL_STRIDE;
        const float ls = s[1u];
        if (ls > 0.0f) {
            const float w = exp(s[0u] - m_max);
            l_sum += ls * w;
            o0    += s[4u + tid]        * w;
            o1    += s[4u + tid + 128u] * w;
        }
    }

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    device const float * g_ptr = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + h_q * 256u;
    device float * out = dst_out + (ulong) t * 4096u + h_q * 256u;
    out[tid]        = (o0 * inv_l) * q35m_sigmoid(g_ptr[tid]);
    out[tid + 128u] = (o1 * inv_l) * q35m_sigmoid(g_ptr[tid + 128u]);
}

// Prefill helper: Dequantize planar Q8_0 K and V [0..kv_len) -> contiguous F16 in scratch buf
// args.n_splits == 0xFF: all 4 KV heads; args.n_splits < 4: single KV head h_kv = args.n_splits
kernel void kernel_attn_kv_dequant_q8_f16(
        constant q35m_kargs_fa & args      [[buffer(0)]],
        device const char      * state_buf [[buffer(1)]],
        device       half      * dst_kv    [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const bool single_h = (args.n_splits < 4u);
    const uint h_kv     = single_h ? args.n_splits : tgpig.x;
    const uint h_dst    = single_h ? 0u : tgpig.x;
    const uint n_h_dst  = single_h ? 1u : 4u;
    const uint p        = tgpig.y;
    const uint is_v     = tgpig.z;
    if (p >= args.kv_len) return;

    const ulong src_off = (is_v ? args.v_cache_off : args.k_cache_off)
                        + ((ulong) h_kv * args.kv_cap + p) * Q35M_KV_Q8_STRIDE;
    device const char * src = state_buf + src_off;

    const uint b   = tid >> 4;   // 0..7
    const uint sub = tid & 15u;  // 0..15
    const half sc  = ((device const half *) (src + 256ul))[b];
    device const int8_t * qs = (device const int8_t *) (src + b * 32u);

    const ulong plane_elems = (ulong) n_h_dst * args.kv_len * 256u;
    device half * dst = dst_kv + (is_v ? plane_elems : 0ul) + ((ulong) h_dst * args.kv_len + p) * 256u + b * 32u;
    dst[sub]       = half(qs[sub]) * sc;
    dst[sub + 16u] = half(qs[sub + 16u]) * sc;
}

// Step 2 (Prefill): Metal 4 mpp::tensor_ops::matmul2d Causal FlashAttention (BQ=16, BKV=32, hd=256)
template <bool KvF16>
kernel void kernel_attn_fa_prefill_gated_t(
        constant q35m_kargs_fa & args       [[buffer(0)]],
        device const float     * buf_q_gate [[buffer(1)]],
        device const char      * buf_kv_src [[buffer(2)]], // state_buf (direct F16) or buf_gdn_wy (dequant Q8)
        device       half      * dst_out    [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const bool single_h = !KvF16 && (args.n_splits < 4u);
    const uint h_q      = single_h ? (args.n_splits * 4u + tgpig.x) : tgpig.x;
    const uint q_tile   = tgpig.y * 16u;
    const uint h_kv     = h_q >> 2;
    const uint h_kv_dst = single_h ? 0u : h_kv;
    const uint n_h_dst  = single_h ? 1u : 4u;
    const int  tileQ    = int(min(16u, args.n_tokens - q_tile));

    threadgroup half  sq[16 * 256]; // 8 KB (pre-scaled Q)
    threadgroup float ss[16 * 32];  // 2 KB (S scores)
    threadgroup half  sp[16 * 32];  // 1 KB (P probs)
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float salpha[16];

    {
        const uint qr = tid >> 3;
        const uint qc = (tid & 7u) * 32u;
        const uint qt = q_tile + qr;
        threadgroup half4 * dst_q = (threadgroup half4 *) (sq + qr * 256u + qc);
        if (qt < args.n_tokens) {
            device const half4 * src_q = (device const half4 *) ((device const half *) buf_q_gate + (ulong) qt * 4096u + h_q * 256u + qc);
            for (uint i = 0; i < 8u; ++i) {
                dst_q[i] = src_q[i];
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                dst_q[i] = half4(0.0h);
            }
        }
        if (tid < 16u) {
            sm[tid] = -1e30f;
            sl[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half * k_base;
    device half * v_base;
    if constexpr (KvF16) {
        k_base = (device half *) (buf_kv_src + args.k_cache_off) + (ulong) h_kv * args.kv_cap * 256ul;
        v_base = (device half *) (buf_kv_src + args.v_cache_off) + (ulong) h_kv * args.kv_cap * 256ul;
    } else {
        const ulong plane_elems = (ulong) n_h_dst * args.kv_len * 256u;
        k_base = (device half *) buf_kv_src + (ulong) h_kv_dst * args.kv_len * 256u;
        v_base = (device half *) buf_kv_src + plane_elems + (ulong) h_kv_dst * args.kv_len * 256u;
    }

    auto tQ = tensor(sq, dextents<int32_t, 2>(256, 16), array<int, 2>({1, 256}));
    auto tP = tensor(sp, dextents<int32_t, 2>(32,  16), array<int, 2>({1, 32}));
    auto tS = tensor(ss, dextents<int32_t, 2>(32,  16), array<int, 2>({1, 32}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 256, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 256, 32, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    using tV_t = decltype(tensor(v_base, dextents<int32_t, 2>(256, 32), array<int, 2>({1, 256})));
    auto cO = mm_pv.get_destination_cooperative_tensor<decltype(tP), tV_t, float>();
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            cO[i] = 0.0f;
        }
    }

    const uint max_kv = min(args.kv_len, args.q_pos_base + q_tile + 16u);

    for (uint p0 = 0; p0 < max_kv; p0 += 32u) {
        const uint p_cnt = min(32u, max_kv - p0);

        auto tK = tensor(k_base + (ulong) p0 * 256u, dextents<int32_t, 2>(256, int(p_cnt)), array<int, 2>({1, 256}));
        auto cS = mm_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        mm_qk.run(tQ, tK, cS);
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < 4u; ++r) {
            const uint qr    = sg_id * 4u + r;
            const uint q_pos = args.q_pos_base + q_tile + qr;
            const uint p_abs = p0 + lane;
            const bool valid = (lane < p_cnt && p_abs <= q_pos);
            const float val  = valid ? ss[qr * 32u + lane] : -1e30f;

            const float row_max = simd_max(val);
            const float m_old   = sm[qr];
            const float m_new   = max(m_old, row_max);
            const float alpha   = (p0 == 0u || m_old <= -1e29f) ? 0.0f : exp(m_old - m_new);
            const float w       = valid ? exp(val - m_new) : 0.0f;
            const float w_sum   = simd_sum(w);

            sp[qr * 32u + lane] = half(w);
            if (lane == 0) {
                salpha[qr] = alpha;
                sl[qr]     = sl[qr] * alpha + w_sum;
                sm[qr]     = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p0 > 0u) {
            for (uint i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= salpha[idx[1]];
                }
            }
        }

        auto tV = tensor(v_base + (ulong) p0 * 256u, dextents<int32_t, 2>(256, int(p_cnt)), array<int, 2>({1, 256}));
        mm_pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = mm_pv.get_destination_cooperative_tensor<decltype(tP), tV_t, half>();
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint qt = q_tile + uint(idx[1]);
            if (qt < args.n_tokens) {
                const float inv_l = sl[idx[1]] > 0.0f ? (1.0f / sl[idx[1]]) : 0.0f;
                const float g = buf_q_gate[(ulong) (args.n_tokens + qt) * 4096u + h_q * 256u + uint(idx[0])];
                cOut[i] = q35m_to_half((cO[i] * inv_l) * q35m_sigmoid(g));
            }
        }
    }

    device half * outTile = dst_out + (ulong) q_tile * 4096u + h_q * 256u;
    auto tOut = tensor(outTile, dextents<int32_t, 2>(256, tileQ), array<int, 2>({1, 4096}));
    cOut.store(tOut);
}

template [[host_name("kernel_attn_fa_prefill_gated_deq")]] kernel void kernel_attn_fa_prefill_gated_t<false>(
        constant q35m_kargs_fa &, device const float *, device const char *, device half *,
        uint3, uint, uint, uint);
template [[host_name("kernel_attn_fa_prefill_gated_f16")]] kernel void kernel_attn_fa_prefill_gated_t<true>(
        constant q35m_kargs_fa &, device const float *, device const char *, device half *,
        uint3, uint, uint, uint);

// Step 2 (Prefill, fallback for kv_len > 34816): Direct Q8_0 KV FlashAttention (BQ=16, BKV=16, 9.5 KB TG mem)
kernel void kernel_attn_fa_prefill_gated_q8(
        constant q35m_kargs_fa & args       [[buffer(0)]],
        device const float     * buf_q_gate [[buffer(1)]],
        device const char      * state_buf  [[buffer(2)]],
        device       half      * dst_out    [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_q    = tgpig.x;
    const uint q_tile = tgpig.y * 16u;
    const uint h_kv   = h_q >> 2;
    const int  tileQ  = int(min(16u, args.n_tokens - q_tile));

    threadgroup half  skv[16 * 256]; // 8 KB: reused for K then V
    threadgroup float ss[16 * 16];   // 1 KB (S scores)
    threadgroup half  sp[16 * 16];   // 0.5 KB (P probs)
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float salpha[16];

    if (tid < 16u) {
        sm[tid] = -1e30f;
        sl[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half * q_base = (device half *) buf_q_gate + (ulong) q_tile * 4096u + h_q * 256u;
    device const char * k_base = state_buf + args.k_cache_off + (ulong) h_kv * args.kv_cap * Q35M_KV_Q8_STRIDE;
    device const char * v_base = state_buf + args.v_cache_off + (ulong) h_kv * args.kv_cap * Q35M_KV_Q8_STRIDE;

    auto tQ  = tensor(q_base, dextents<int32_t, 2>(256, tileQ), array<int, 2>({1, 4096}));
    auto tKV = tensor(skv,    dextents<int32_t, 2>(256, 16),    array<int, 2>({1, 256}));
    auto tP  = tensor(sp,     dextents<int32_t, 2>(16,  16),    array<int, 2>({1, 16}));
    auto tS  = tensor(ss,     dextents<int32_t, 2>(16,  16),    array<int, 2>({1, 16}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 16, 256, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 256, 16, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    auto cO = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            cO[i] = 0.0f;
        }
    }

    const uint kv_r = tid >> 3;        // 0..15 (row in BKV=16)
    const uint kv_b = tid & 7u;        // 0..7  (Q8_0 block of 32 elems)
    threadgroup half4 * skv_dst = (threadgroup half4 *) (skv + kv_r * 256u + kv_b * 32u);

    const uint max_kv = min(args.kv_len, args.q_pos_base + q_tile + 16u);

    for (uint p0 = 0; p0 < max_kv; p0 += 16u) {
        const uint p_cnt = min(16u, max_kv - p0);

        dequant_kv_q8_tile(k_base, p0, p_cnt, kv_r, kv_b, skv_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = mm_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
        mm_qk.run(tQ, tKV, cS);
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint half_sg = lane >> 4;
            const uint lane16  = lane & 15u;
            for (uint r = 0; r < 2u; ++r) {
                const uint qr    = sg_id * 4u + r * 2u + half_sg;
                const uint q_pos = args.q_pos_base + q_tile + qr;
                const uint p_abs = p0 + lane16;
                const bool valid = (qr < uint(tileQ) && lane16 < p_cnt && p_abs <= q_pos);
                const float val  = valid ? ss[qr * 16u + lane16] : -1e30f;

                const float row_max = simd_max16(val);
                const float m_old   = sm[qr];
                const float m_new   = max(m_old, row_max);
                const float alpha   = (p0 == 0u || m_old <= -1e29f) ? 0.0f : exp(m_old - m_new);
                const float w       = valid ? exp(val - m_new) : 0.0f;
                const float w_sum   = simd_sum16(w);

                sp[qr * 16u + lane16] = half(w);
                if (lane16 == 0u) {
                    salpha[qr] = alpha;
                    sl[qr]     = sl[qr] * alpha + w_sum;
                    sm[qr]     = m_new;
                }
            }
        }

        dequant_kv_q8_tile(v_base, p0, p_cnt, kv_r, kv_b, skv_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p0 > 0u) {
            for (uint i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= salpha[idx[1]];
                }
            }
        }

        mm_pv.run(tP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cOut = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), half>();
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint qt = q_tile + uint(idx[1]);
            if (qt < args.n_tokens) {
                const float inv_l = sl[idx[1]] > 0.0f ? (1.0f / sl[idx[1]]) : 0.0f;
                const float g = buf_q_gate[(ulong) (args.n_tokens + qt) * 4096u + h_q * 256u + uint(idx[0])];
                cOut[i] = q35m_to_half((cO[i] * inv_l) * q35m_sigmoid(g));
            }
        }
    }

    device half * outTile = dst_out + (ulong) q_tile * 4096u + h_q * 256u;
    auto tOut = tensor(outTile, dextents<int32_t, 2>(256, tileQ), array<int, 2>({1, 4096}));
    cOut.store(tOut);
}

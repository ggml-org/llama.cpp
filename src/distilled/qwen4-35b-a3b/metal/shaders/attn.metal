// Full-Attention + Sparse Indexer (QSA) fused kernels for Qwen4-35B-A3B
// hd=256, hq=16, hkv=2 (GQA-8), partial NeoX RoPE (rot=64), fused sigmoid gate
// Planar split-scale Q8_0 KV entry: Q4M_KV_Q8_STRIDE (272) bytes = [256 x int8_t qs] || [8 x half scales]

inline void write_kv_q8_block(device char * dst, uint b, uint sub, float v0, float v1) {
    const float amax = simd_max16(max(abs(v0), abs(v1)));
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    ((device int8_t *) dst)[b * 32u + sub]       = int8_t(clamp(rint(v0 * id), -127.0f, 127.0f));
    ((device int8_t *) dst)[b * 32u + sub + 16u] = int8_t(clamp(rint(v1 * id), -127.0f, 127.0f));
    if (sub == 0u) {
        ((device half *) (dst + 256ul))[b] = half(d);
    }
}

// Partial NeoX RoPE on dims 0..63 in threadgroup float[128/256]
inline void apply_partial_rope64(threadgroup float * svec, uint tid, uint pos, float rope_freq_base) {
    if (tid < 32u) {
        const float freq  = pow(rope_freq_base, -2.0f * float(tid) / float(Q4M_ATTN_N_ROT));
        const float theta = float(pos) * freq;
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = svec[tid];
        const float x1 = svec[tid + 32u];
        svec[tid]       = x0 * c - x1 * s;
        svec[tid + 32u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Exact 2-pass 8-bit MSB radix threshold selection for top-512 non-negative IEEE-754 halfs
// Uses deterministic warp prefix-scan compaction so output order never depends on thread scheduling
inline void idx_radix_topk512(
        device const half       * sc_out,
        device uint32_t         * out_p,
        uint                      n_vis_pools,
        uint                      tid,
        threadgroup atomic_uint * hist,
        threadgroup uint        & s_prefix,
        threadgroup uint        & s_rem) {
    if (tid == 0u) {
        s_prefix = 0u;
        s_rem    = Q4M_IDX_TOP_POOLS;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 2u; ++pass) {
        const uint shift = 8u - pass * 8u;
        const uint mask  = (pass == 0u) ? 0u : 0xFF00u;
        const uint pref  = s_prefix;

        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < n_vis_pools; b += 256u) {
            const uint u = uint(as_type<ushort>(sc_out[b]));
            if ((u & mask) == pref) {
                const uint bin = (u >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = s_rem;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (rem <= c) {
                    s_prefix = pref | (uint(bin) << shift);
                    s_rem    = rem;
                    break;
                }
                rem -= c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = s_prefix;
    const uint lane   = tid & 31u;
    const uint wg     = tid >> 5;
    constexpr uint nw = 8u;
    const uint chunk  = (n_vis_pools + nw - 1u) / nw;
    const uint wlo    = wg * chunk;
    const uint whi    = min(wlo + chunk, n_vis_pools);
    const uint wlen   = (wlo < whi) ? (whi - wlo) : 0u;
    const uint nstep  = (wlen + 31u) >> 5;

    uint ca = 0u;
    uint ct = 0u;
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint u = uint(as_type<ushort>(sc_out[i]));
        ca += (u >  thresh) ? 1u : 0u;
        ct += (u == thresh) ? 1u : 0u;
    }

    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0u) {
        atomic_store_explicit(&hist[wg],       wca, memory_order_relaxed);
        atomic_store_explicit(&hist[32u + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&hist[tid],       memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&hist[32u + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&hist[tid],       ea, memory_order_relaxed);
            atomic_store_explicit(&hist[32u + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0u) {
            s_prefix = ta;
            s_rem    = tt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = s_prefix;
    const uint tie_total   = s_rem;
    const uint base_wa     = atomic_load_explicit(&hist[wg],       memory_order_relaxed);
    const uint base_wt     = above_total + atomic_load_explicit(&hist[32u + wg], memory_order_relaxed);

    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    if (above_total <= Q4M_IDX_TOP_POOLS && tie_total <= Q4M_IDX_TOP_POOLS - above_total) {
        uint na = 0u;
        uint nt = 0u;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint u = uint(as_type<ushort>(sc_out[i]));
            if (u > thresh) {
                const uint pos = base_wa + excl_a + na;
                if (pos < Q4M_IDX_TOP_POOLS) out_p[pos] = i;
                ++na;
            } else if (u == thresh) {
                const uint pos = base_wt + excl_t + nt;
                if (pos < Q4M_IDX_TOP_POOLS) out_p[pos] = i;
                ++nt;
            }
        }
    } else {
        uint na = 0u;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (uint(as_type<ushort>(sc_out[i])) > thresh) {
                const uint pos = base_wa + excl_a + na;
                if (pos < Q4M_IDX_TOP_POOLS) out_p[pos] = i;
                ++na;
            }
        }

        uint tt = 0u;
        for (uint s = 0u; s < nstep; ++s) {
            const uint i   = wlo + 32u * s + lane;
            const bool ok  = i < whi;
            const bool t   = ok && (uint(as_type<ushort>(sc_out[i])) == thresh);
            const uint pos = base_wt + tt + simd_prefix_exclusive_sum(uint(t));
            if (t && pos < Q4M_IDX_TOP_POOLS) {
                out_p[pos] = i;
            }
            tt += simd_sum(uint(t));
        }
    }
}

// Step 1: Fused Q/K per-head RMSNorm + partial NeoX RoPE (rot=64) + Planar Q8_0 or F16 KV Cache Write
// Grid: (20, T, 1) -> 0..15 = Q+gate heads, 16..17 = K heads, 18..19 = V heads
// Threads: (128, 1, 1)
template <bool KvF16>
kernel void kernel_attn_prep_rope_kv_t(
        constant q4m_kargs_attn_prep & args       [[buffer(0)]],
        device const char            * trunk_buf  [[buffer(1)]],
        device const float           * buf_qkvg   [[buffer(2)]], // [T, 9216]
        device const int32_t         * buf_pos    [[buffer(3)]],
        device       float           * buf_q_gate [[buffer(4)]], // [T*4096 half Q] || [T*4096 float gate]
        device       char            * state_buf  [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint blk = tgpig.x;
    const uint t   = tgpig.y;
    if (t >= args.n_tokens) return;

    device const float * row = buf_qkvg + (ulong) t * Q4M_ATTN_QKVG_DIM;
    const int32_t pos = buf_pos[t];

    if (blk >= 18u) {
        const uint h_kv = blk - 18u;
        if constexpr (KvF16) {
            device const float * v_src = row + 8704u + h_kv * 256u;
            device half * v_dst = (device half *) (state_buf + args.v_cache_off) + ((ulong) h_kv * args.kv_cap + uint(pos)) * 256ul;
            v_dst[tid]        = half(v_src[tid]);
            v_dst[tid + 128u] = half(v_src[tid + 128u]);
        } else {
            const uint b    = tid >> 4;
            const uint sub  = tid & 15u;
            device const float * v_src = row + 8704u + h_kv * 256u + b * 32u;
            device char * v_dst = state_buf + args.v_cache_off + ((ulong) h_kv * args.kv_cap + uint(pos)) * Q4M_KV_Q8_STRIDE;
            write_kv_q8_block(v_dst, b, sub, v_src[sub], v_src[sub + 16u]);
        }
        return;
    }

    threadgroup float svec[256];
    threadgroup float sg_tmp[4];

    const bool is_q = (blk < 16u);
    const uint h    = is_q ? blk : (blk - 16u);
    device const float * src    = is_q ? (row + h * 512u) : (row + 8192u + h * 256u);
    device const float * norm_w = (device const float *) (trunk_buf + (is_q ? args.q_norm_off : args.k_norm_off));

    const float v0 = src[tid];
    const float v1 = src[tid + 128u];
    const float inv_rms = rsqrt(tg_sum4(v0 * v0 + v1 * v1, sg_tmp, sg_id, lane) / 256.0f + args.eps);

    svec[tid]        = v0 * inv_rms * norm_w[tid];
    svec[tid + 128u] = v1 * inv_rms * norm_w[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial NeoX RoPE on dims 0..63
    apply_partial_rope64(svec, tid, uint(pos), args.rope_freq_base);

    if (is_q) {
        device half  * q_dst = (device half *) buf_q_gate + (ulong) t * 4096u + h * 256u;
        device float * g_dst = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + h * 256u;
        device const float * g_src = row + h * 512u + 256u;

        q_dst[tid]        = half(svec[tid]        * Q4M_ATTN_SCALE);
        q_dst[tid + 128u] = half(svec[tid + 128u] * Q4M_ATTN_SCALE);
        g_dst[tid]        = g_src[tid];
        g_dst[tid + 128u] = g_src[tid + 128u];
    } else {
        if constexpr (KvF16) {
            device half * k_dst = (device half *) (state_buf + args.k_cache_off) + ((ulong) h * args.kv_cap + uint(pos)) * 256ul;
            k_dst[tid]        = half(svec[tid]);
            k_dst[tid + 128u] = half(svec[tid + 128u]);
        } else {
            const uint b   = tid >> 4;
            const uint sub = tid & 15u;
            device char * k_dst = state_buf + args.k_cache_off + ((ulong) h * args.kv_cap + uint(pos)) * Q4M_KV_Q8_STRIDE;
            write_kv_q8_block(k_dst, b, sub, svec[b * 32u + sub], svec[b * 32u + sub + 16u]);
        }
    }
}

template [[host_name("kernel_attn_prep_rope_kv_q8")]]  kernel void kernel_attn_prep_rope_kv_t<false>(
        constant q4m_kargs_attn_prep &, device const char *, device const float *, device const int32_t *,
        device float *, device char *, uint3, uint, uint, uint);
template [[host_name("kernel_attn_prep_rope_kv_f16")]] kernel void kernel_attn_prep_rope_kv_t<true>(
        constant q4m_kargs_attn_prep &, device const char *, device const float *, device const int32_t *,
        device float *, device char *, uint3, uint, uint, uint);

// Sparse Indexer Step 1: Store raw indexer K [T, 128] into idx_raw cache (half)
// Grid: (1, T, 1), Threads: (128, 1, 1)
kernel void kernel_idx_k_store(
        constant q4m_kargs_idx & args      [[buffer(0)]],
        device const float     * buf_k_raw [[buffer(1)]],
        device const int32_t   * buf_pos   [[buffer(2)]],
        device       char      * state_buf [[buffer(3)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint t = tgpig.y;
    if (t >= args.n_tokens) return;
    const uint pos = uint(buf_pos[t]);
    device half * dst = (device half *) (state_buf + args.idx_raw_off) + (ulong) pos * Q4M_IDX_HEAD_DIM;
    dst[tid] = half(buf_k_raw[(ulong) t * Q4M_IDX_HEAD_DIM + tid]);
}

// Sparse Indexer Step 2: Build pooled K for newly completed 4-token blocks
// Each block b = pool_start + tgpig.x: mean(raw[4b..4b+3]) -> RMSNorm -> partial NeoX RoPE(pos=4b) -> idx_pool[b]
// Grid: (n_new_pools, 1, 1), Threads: (128, 1, 1)
kernel void kernel_idx_k_pool(
        constant q4m_kargs_idx & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device       char      * state_buf [[buffer(2)]],
        uint  tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint pool_start = args.q_pos_base / Q4M_IDX_KPOOL;
    const uint b = pool_start + tgpig;
    if ((b + 1u) * Q4M_IDX_KPOOL > args.kv_len) return;

    device const half * raw = (device const half *) (state_buf + args.idx_raw_off);
    const uint p0 = b * Q4M_IDX_KPOOL;
    const float m = 0.25f * (
        float(raw[(ulong) (p0 + 0u) * 128u + tid]) +
        float(raw[(ulong) (p0 + 1u) * 128u + tid]) +
        float(raw[(ulong) (p0 + 2u) * 128u + tid]) +
        float(raw[(ulong) (p0 + 3u) * 128u + tid]));

    threadgroup float svec[128];
    threadgroup float sg_tmp[4];
    const float inv_rms = rsqrt(tg_sum4(m * m, sg_tmp, sg_id, lane) / 128.0f + args.eps);
    device const float * kw = (device const float *) (trunk_buf + args.k_norm_off);
    svec[tid] = m * inv_rms * kw[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    apply_partial_rope64(svec, tid, p0, args.rope_freq_base);

    device half * pool_dst = (device half *) (state_buf + args.idx_pool_off) + (ulong) b * 128u;
    pool_dst[tid] = half(svec[tid]);
}

// Sparse Indexer Step 3 (only when kv_len > 2048):
// Norm + RoPE index_q[4, 128], score all visible pools, exact radix-select top-512 pool indices
// Sparse Indexer Decode Step 3b: Multi-TG parallel scoring across all pools -> half buf_scores[T, max_pools]
// Grid: (ceil(n_pools_total/64), T, 1), Threads: (64, 1, 1)
kernel void kernel_idx_score_decode(
        constant q4m_kargs_idx & args       [[buffer(0)]],
        device const char      * state_buf  [[buffer(1)]],
        device const half      * buf_q_h    [[buffer(2)]], // [4, T, 128]
        device const int32_t   * buf_pos    [[buffer(3)]],
        device       half      * buf_scores [[buffer(4)]], // [T, max_pools]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint q_pos = uint(buf_pos[tok]);
    const uint n_vis_pools = (q_pos + 1u) / Q4M_IDX_KPOOL;
    const uint p0 = tgpig.x * 64u;
    if (p0 >= n_vis_pools) return;

    threadgroup half sq[4 * 128];
    for (uint h = 0; h < Q4M_IDX_N_HEAD; ++h) {
        device const half * src = buf_q_h + ((ulong) h * args.n_tokens + tok) * 128u;
        sq[h * 128u + tid]       = src[tid];
        sq[h * 128u + tid + 64u] = src[tid + 64u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = p0 + tid;
    if (b >= n_vis_pools) return;

    const uint max_pools = args.kv_cap / Q4M_IDX_KPOOL;
    device const half4 * kp = (device const half4 *) (state_buf + args.idx_pool_off) + (ulong) b * 32u;

    threadgroup const half4 * sq0 = (threadgroup const half4 *) (sq + 0u * 128u);
    threadgroup const half4 * sq1 = (threadgroup const half4 *) (sq + 1u * 128u);
    threadgroup const half4 * sq2 = (threadgroup const half4 *) (sq + 2u * 128u);
    threadgroup const half4 * sq3 = (threadgroup const half4 *) (sq + 3u * 128u);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint i = 0; i < 32u; ++i) {
        const half4 kv = kp[i];
        d0 += float(dot(sq0[i], kv));
        d1 += float(dot(sq1[i], kv));
        d2 += float(dot(sq2[i], kv));
        d3 += float(dot(sq3[i], kv));
    }
    const float score = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * Q4M_IDX_SCALE;
    buf_scores[(ulong) tok * max_pools + b] = half(min(score, 65504.0f));
}

// Sparse Indexer Prefill Step 3a: Norm + RoPE index_q[T, 4, 128] -> dst_q_h[4, T, 128] F16
// Grid: (T, 4, 1), Threads: (128, 1, 1)
kernel void kernel_idx_q_prep_prefill(
        constant q4m_kargs_idx & args      [[buffer(0)]],
        device const char      * trunk_buf [[buffer(1)]],
        device const float     * buf_idx_q [[buffer(2)]], // [T, 512]
        device const int32_t   * buf_pos   [[buffer(3)]],
        device       half      * dst_q_h   [[buffer(4)]], // [4, T, 128]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    const uint h   = tgpig.y;
    if (tok >= args.n_tokens || h >= Q4M_IDX_N_HEAD) return;

    threadgroup float svec[128];
    threadgroup float sg_tmp[4];

    device const float * qw   = (device const float *) (trunk_buf + args.q_norm_off);
    device const float * q_in = buf_idx_q + (ulong) tok * Q4M_IDX_Q_DIM + h * 128u;

    const float v       = q_in[tid];
    const float inv_rms = rsqrt(tg_sum4(v * v, sg_tmp, sg_id, lane) / 128.0f + args.eps);
    svec[tid] = v * inv_rms * qw[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    apply_partial_rope64(svec, tid, uint(buf_pos[tok]), args.rope_freq_base);

    dst_q_h[((ulong) h * args.n_tokens + tok) * 128u + tid] = half(svec[tid]);
}

// Sparse Indexer Prefill Step 3b: Metal 4 matmul2d<64,64,64> scoring over all 4 heads -> buf_scores[T, max_pools]
// Grid: (ceil(n_pools_total/64), ceil(T/64), 1), Threads: (128, 1, 1)
kernel void kernel_idx_score_gemm_prefill(
        constant q4m_kargs_idx & args       [[buffer(0)]],
        device const char      * state_buf  [[buffer(1)]],
        device const half      * buf_q_h    [[buffer(2)]], // [4, T, 128]
        device const int32_t   * buf_pos    [[buffer(3)]],
        device       half      * buf_scores [[buffer(4)]], // [T, max_pools]
        uint2 tgpig [[threadgroup_position_in_grid]]) {
    const uint n_pools_total = args.kv_len / Q4M_IDX_KPOOL;
    const uint p0 = tgpig.x * 64u;
    const uint t0 = tgpig.y * 64u;
    if (p0 >= n_pools_total || t0 >= args.n_tokens) return;

    const uint tileP = min(64u, n_pools_total - p0);
    const uint tileT = min(64u, args.n_tokens - t0);

    // Causal early-out: skip tiles entirely beyond the last query token's visible pools
    const uint max_q_pos     = uint(buf_pos[t0 + tileT - 1u]);
    const uint max_vis_pools = (max_q_pos + 1u) / Q4M_IDX_KPOOL;
    if (p0 >= max_vis_pools) return;

    device half * k_ptr = (device half *) (state_buf + args.idx_pool_off) + (ulong) p0 * 128u;
    auto tK0 = tensor(k_ptr,       dextents<int32_t, 2>(64, int(tileP)), array<int, 2>({1, 128}));
    auto tK1 = tensor(k_ptr + 64u, dextents<int32_t, 2>(64, int(tileP)), array<int, 2>({1, 128}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    device half * q0_ptr = (device half *) buf_q_h + (ulong) t0 * 128u;
    auto tQ_proto = tensor(q0_ptr, dextents<int32_t, 2>(64, int(tileT)), array<int, 2>({1, 128}));
    auto cSum = mm.get_destination_cooperative_tensor<decltype(tQ_proto), decltype(tK0), float>();
    for (uint i = 0; i < cSum.get_capacity(); ++i) cSum[i] = 0.0f;

    for (uint h = 0; h < Q4M_IDX_N_HEAD; ++h) {
        device half * q_ptr = (device half *) buf_q_h + ((ulong) h * args.n_tokens + t0) * 128u;
        auto tQ0 = tensor(q_ptr,       dextents<int32_t, 2>(64, int(tileT)), array<int, 2>({1, 128}));
        auto tQ1 = tensor(q_ptr + 64u, dextents<int32_t, 2>(64, int(tileT)), array<int, 2>({1, 128}));
        auto cH  = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
        for (uint i = 0; i < cH.get_capacity(); ++i) cH[i] = 0.0f;
        mm.run(tQ0, tK0, cH);
        mm.run(tQ1, tK1, cH);
        for (uint i = 0; i < cH.get_capacity(); ++i) {
            cSum[i] += max(cH[i], 0.0f);
        }
    }

    auto cOut = mm.get_destination_cooperative_tensor<decltype(tQ_proto), decltype(tK0), half>();
    for (uint i = 0; i < cOut.get_capacity(); ++i) {
        cOut[i] = half(min(cSum[i] * Q4M_IDX_SCALE, 65504.0f));
    }

    const uint max_pools = args.kv_cap / Q4M_IDX_KPOOL;
    device half * dst_tile = buf_scores + (ulong) t0 * max_pools + p0;
    auto tOut = tensor(dst_tile, dextents<int32_t, 2>(int(tileP), int(tileT)), array<int, 2>({1, int(max_pools)}));
    cOut.store(tOut);
}

// Sparse Indexer Step 3c: Exact 2-pass 8-bit MSB radix top-512 over precomputed half buf_scores
// Grid: (T, 1, 1), Threads: (256, 1, 1)
kernel void kernel_idx_topk_only(
        constant q4m_kargs_idx & args          [[buffer(0)]],
        device const int32_t   * buf_pos       [[buffer(1)]],
        device const half      * buf_scores    [[buffer(2)]], // [T, max_pools]
        device       uint32_t  * buf_top_pools [[buffer(3)]], // [T, 512]
        uint tok [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (tok >= args.n_tokens) return;

    const uint q_pos = uint(buf_pos[tok]);
    const uint n_vis_pools = (q_pos + 1u) / Q4M_IDX_KPOOL;
    device uint32_t * out_p = buf_top_pools + (ulong) tok * Q4M_IDX_TOP_POOLS;

    if (n_vis_pools <= Q4M_IDX_TOP_POOLS) {
        for (uint i = tid; i < Q4M_IDX_TOP_POOLS; i += 256u) {
            out_p[i] = (i < n_vis_pools) ? i : 0u;
        }
        return;
    }

    const uint max_pools = args.kv_cap / Q4M_IDX_KPOOL;
    threadgroup atomic_uint hist[256];
    threadgroup uint        s_prefix;
    threadgroup uint        s_rem;
    idx_radix_topk512(buf_scores + (ulong) tok * max_pools, out_p, n_vis_pools, tid,
                      hist, s_prefix, s_rem);
}

// Decode Split-K FlashAttention on Planar Q8_0 or F16 KV (supports both dense and sparse top-2048!)
// Grid: (4, n_splits, T) -> h_kv = tgpig.x >> 1 (0..1), q_grp = tgpig.x & 1 (0..1), 4 simdgroups = 4 Q-heads/TG
template <bool KvF16>
kernel void kernel_attn_fa_decode_split_t(
        constant q4m_kargs_fa & args          [[buffer(0)]],
        device const float    * buf_q_gate    [[buffer(1)]],
        device const char     * state_buf     [[buffer(2)]],
        device const uint32_t * buf_top_pools [[buffer(3)]], // [T, 512] when is_sparse == 1
        device       float    * buf_partial   [[buffer(4)]],
        device       float    * dst_out       [[buffer(5)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_kv  = tgpig.x >> 1;
    const uint q_grp = tgpig.x & 1u;
    const uint sp    = tgpig.y;
    const uint t     = tgpig.z;
    const uint h_q   = h_kv * 8u + q_grp * 4u + sg_id;

    const uint valid_kv = min(args.kv_len, args.q_pos_base + t + 1u);
    const bool use_sparse = (args.is_sparse != 0u) && (valid_kv > Q4M_IDX_TOP_K);
    const uint tail_len   = valid_kv & 3u;
    const uint tail_base  = valid_kv & ~3u;
    const uint total_iter = use_sparse ? (Q4M_IDX_TOP_K + tail_len) : valid_kv;

    const uint chunk   = (total_iter + args.n_splits - 1u) / args.n_splits;
    const uint i_start = sp * chunk;
    const uint i_end   = min(i_start + chunk, total_iter);

    const uint d_base = lane * 8u;
    const uint q8_blk = lane >> 2;
    device const half * q_ptr = (device const half *) buf_q_gate + (ulong) t * 4096u + h_q * 256u + d_base;
    const half4 q_lo = *(device const half4 *) (q_ptr);
    const half4 q_hi = *(device const half4 *) (q_ptr + 4u);

    constexpr ulong kv_stride = KvF16 ? Q4M_KV_F16_STRIDE : Q4M_KV_Q8_STRIDE;
    device const char * k_base = state_buf + args.k_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;
    device const char * v_base = state_buf + args.v_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;
    device const uint32_t * top_p = buf_top_pools + (ulong) t * Q4M_IDX_TOP_POOLS;

    float  m_max = -1e30f;
    float  l_sum = 0.0f;
    float4 o_lo  = float4(0.0f);
    float4 o_hi  = float4(0.0f);

    for (uint idx = i_start; idx < i_end; ++idx) {
        const uint p = use_sparse
            ? ((idx < Q4M_IDX_TOP_K) ? (top_p[idx >> 2] * 4u + (idx & 3u)) : (tail_base + (idx - Q4M_IDX_TOP_K)))
            : idx;

        device const char * kp = k_base + (ulong) p * kv_stride;
        device const char * vp = v_base + (ulong) p * kv_stride;
        float score;
        if constexpr (KvF16) {
            device const half4 * k4 = (device const half4 *) ((device const half *) kp + d_base);
            score = simd_sum(float(dot(q_lo, k4[0]) + dot(q_hi, k4[1])));
        } else {
            const char4 k0 = ((device const char4 *) (kp + d_base))[0];
            const char4 k1 = ((device const char4 *) (kp + d_base))[1];
            const half  ks = ((device const half  *) (kp + 256ul))[q8_blk];
            score = simd_sum((dot(float4(q_lo), float4(k0)) + dot(float4(q_hi), float4(k1))) * float(ks));
        }
        const float m_new = (idx == i_start) ? score : max(m_max, score);
        const float alpha = (idx == i_start) ? 0.0f  : exp(m_max - m_new);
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
        const float4 s_lo = float4(q4m_sigmoid(g_lo.x), q4m_sigmoid(g_lo.y), q4m_sigmoid(g_lo.z), q4m_sigmoid(g_lo.w));
        const float4 s_hi = float4(q4m_sigmoid(g_hi.x), q4m_sigmoid(g_hi.y), q4m_sigmoid(g_hi.z), q4m_sigmoid(g_hi.w));
        device float * out = dst_out + (ulong) t * 4096u + h_q * 256u + d_base;
        *(device float4 *) (out)      = (o_lo * inv_l) * s_lo;
        *(device float4 *) (out + 4u) = (o_hi * inv_l) * s_hi;
    } else {
        const ulong slot = ((ulong) (t * 16u + h_q) * args.n_splits + sp) * 258u;
        device float * pp = buf_partial + slot;
        if (lane == 0u) {
            pp[0] = m_max;
            pp[1] = l_sum;
        }
        *(device float4 *) (pp + 2u + d_base)      = o_lo;
        *(device float4 *) (pp + 2u + d_base + 4u) = o_hi;
    }
}

template [[host_name("kernel_attn_fa_decode_split_q8")]]  kernel void kernel_attn_fa_decode_split_t<false>(
        constant q4m_kargs_fa &, device const float *, device const char *, device const uint32_t *,
        device float *, device float *, uint3, uint, uint);
template [[host_name("kernel_attn_fa_decode_split_f16")]] kernel void kernel_attn_fa_decode_split_t<true>(
        constant q4m_kargs_fa &, device const float *, device const char *, device const uint32_t *,
        device float *, device float *, uint3, uint, uint);

// Decode Split-K Reduction + fused sigmoid gate
// Grid: (16, T, 1), Threads: (128, 1, 1)
kernel void kernel_attn_fa_decode_reduce(
        constant q4m_kargs_fa & args        [[buffer(0)]],
        device const float    * buf_partial [[buffer(1)]],
        device const float    * buf_q_gate  [[buffer(2)]],
        device       float    * dst_out     [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint h_q = tgpig.x;
    const uint t   = tgpig.y;

    const ulong base_slot = (ulong) (t * 16u + h_q) * args.n_splits * 258u;
    device const float * pp = buf_partial + base_slot;

    float m_max = -1e30f;
    for (uint sp = 0; sp < args.n_splits; ++sp) {
        if (pp[sp * 258u + 1u] > 0.0f) {
            m_max = max(m_max, pp[sp * 258u + 0u]);
        }
    }

    float l_sum = 0.0f;
    float o0    = 0.0f;
    float o1    = 0.0f;
    for (uint sp = 0; sp < args.n_splits; ++sp) {
        device const float * s = pp + sp * 258u;
        const float ls = s[1u];
        if (ls > 0.0f) {
            const float w = exp(s[0u] - m_max);
            l_sum += ls * w;
            o0    += s[2u + tid]        * w;
            o1    += s[2u + tid + 128u] * w;
        }
    }

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    device const float * g_ptr = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + h_q * 256u;
    device float * out = dst_out + (ulong) t * 4096u + h_q * 256u;
    out[tid]        = (o0 * inv_l) * q4m_sigmoid(g_ptr[tid]);
    out[tid + 128u] = (o1 * inv_l) * q4m_sigmoid(g_ptr[tid + 128u]);
}

// Prefill helper: Dequantize planar Q8_0 K and V [0..kv_len) -> contiguous F16 in scratch buf (for kv_len <= 2048)
// Grid: (2, kv_len, 2), Threads: (128, 1, 1)
kernel void kernel_attn_kv_dequant_q8_f16(
        constant q4m_kargs_fa & args      [[buffer(0)]],
        device const char     * state_buf [[buffer(1)]],
        device       half     * dst_kv    [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint h_kv = tgpig.x;
    const uint p    = tgpig.y;
    const uint is_v = tgpig.z;
    if (p >= args.kv_len || h_kv >= Q4M_ATTN_N_HEAD_KV) return;

    const ulong src_off = (is_v ? args.v_cache_off : args.k_cache_off)
                        + ((ulong) h_kv * args.kv_cap + p) * Q4M_KV_Q8_STRIDE;
    device const char * src = state_buf + src_off;

    const uint b   = tid >> 4;
    const uint sub = tid & 15u;
    const half sc  = ((device const half *) (src + 256ul))[b];
    device const int8_t * qs = (device const int8_t *) (src + b * 32u);

    const ulong plane_elems = (ulong) Q4M_ATTN_N_HEAD_KV * args.kv_len * 256u;
    device half * dst = dst_kv + (is_v ? plane_elems : 0ul) + ((ulong) h_kv * args.kv_len + p) * 256u + b * 32u;
    dst[sub]       = half(qs[sub]) * sc;
    dst[sub + 16u] = half(qs[sub + 16u]) * sc;
}

// Prefill Dense Causal FlashAttention via Metal 4 matmul2d (when kv_len <= 2048)
// Grid: (16, ceil(T/16), 1), Threads: (128, 1, 1)
template <bool KvF16>
kernel void kernel_attn_fa_prefill_gated_t(
        constant q4m_kargs_fa & args       [[buffer(0)]],
        device const float    * buf_q_gate [[buffer(1)]],
        device const char     * buf_kv_src [[buffer(2)]], // buf_gdn_wy (dequant Q8) or state_buf (direct F16)
        device       half     * dst_out    [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint h_q    = tgpig.x;
    const uint q_tile = tgpig.y * 16u;
    const uint h_kv   = h_q >> 3; // GQA-8
    const int  tileQ  = int(min(16u, args.n_tokens - q_tile));

    threadgroup half  sq[16 * 256];
    threadgroup float ss[16 * 32];
    threadgroup half  sp[16 * 32];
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
            for (uint i = 0; i < 8u; ++i) dst_q[i] = src_q[i];
        } else {
            for (uint i = 0; i < 8u; ++i) dst_q[i] = half4(0.0h);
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
        const ulong plane_elems = (ulong) Q4M_ATTN_N_HEAD_KV * args.kv_len * 256u;
        k_base = (device half *) buf_kv_src + (ulong) h_kv * args.kv_len * 256u;
        v_base = (device half *) buf_kv_src + plane_elems + (ulong) h_kv * args.kv_len * 256u;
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

    auto tV_proto = tensor(v_base, dextents<int32_t, 2>(256, 32), array<int, 2>({1, 256}));
    auto cO = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto), float>();
    for (uint i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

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
            if (lane == 0u) {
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

    auto cOut = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto), half>();
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint qt = q_tile + uint(idx[1]);
            if (qt < args.n_tokens) {
                const float inv_l = sl[idx[1]] > 0.0f ? (1.0f / sl[idx[1]]) : 0.0f;
                const float g = buf_q_gate[(ulong) (args.n_tokens + qt) * 4096u + h_q * 256u + uint(idx[0])];
                cOut[i] = half((cO[i] * inv_l) * q4m_sigmoid(g));
            }
        }
    }

    device half * out_tile = dst_out + (ulong) q_tile * 4096u + h_q * 256u;
    auto tOut = tensor(out_tile, dextents<int32_t, 2>(256, tileQ), array<int, 2>({1, 4096}));
    cOut.store(tOut);
}

// Prefill Sparse FlashAttention (when kv_len > 2048): 8 Q-heads share 1 TG + 8x8 MMA over 8-pos KV tiles
// Grid: (Q4M_ATTN_N_HEAD_KV = 2, T, 1), Threads: (128, 1, 1) -> 4 simdgroups share Q[8, 256] and K/V[8, 256]
template [[host_name("kernel_attn_fa_prefill_gated_q8")]]  kernel void kernel_attn_fa_prefill_gated_t<false>(
        constant q4m_kargs_fa &, device const float *, device const char *, device half *, uint3, uint, uint, uint);
template [[host_name("kernel_attn_fa_prefill_gated_f16")]] kernel void kernel_attn_fa_prefill_gated_t<true>(
        constant q4m_kargs_fa &, device const float *, device const char *, device half *, uint3, uint, uint, uint);

template <bool KvF16>
kernel void kernel_attn_fa_prefill_sparse_t(
        constant q4m_kargs_fa & args          [[buffer(0)]],
        device const float    * buf_q_gate    [[buffer(1)]],
        device const char     * state_buf     [[buffer(2)]],
        device const uint32_t * buf_top_pools [[buffer(3)]],
        device       half     * dst_out_h     [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        uint   tid   [[thread_index_in_threadgroup]],
        ushort sg_id [[simdgroup_index_in_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint h_kv = tgpig.x;
    const uint t    = tgpig.y;
    if (t >= args.n_tokens) return;

    const uint valid_kv   = min(args.kv_len, args.q_pos_base + t + 1u);
    const bool use_sparse = valid_kv > Q4M_IDX_TOP_K;
    const uint tail_len   = valid_kv & 3u;
    const uint tail_base  = valid_kv & ~3u;
    const uint total_iter = use_sparse ? (Q4M_IDX_TOP_K + tail_len) : valid_kv;

    threadgroup half  sQ[8 * 256];      // 4 KB
    threadgroup half  sKV[8 * 256];     // 4 KB (reused for K then V)
    threadgroup float sS_sg[4 * 64];    // 1 KB
    threadgroup half  sP[64];           // 128 B
    threadgroup float sM[8];
    threadgroup float sL[8];
    threadgroup float sAlpha[8];

    // Load Q[8, 256] into TG memory once (4 half4s per thread)
    {
        const uint q_h = tid >> 4;
        const uint q_c = (tid & 15u) * 16u;
        device const half4 * q_src = (device const half4 *) ((device const half *) buf_q_gate + (ulong) t * 4096u + (h_kv * 8u + q_h) * 256u + q_c);
        threadgroup half4  * q_dst = (threadgroup half4  *) (sQ + q_h * 256u + q_c);
        q_dst[0] = q_src[0];
        q_dst[1] = q_src[1];
        q_dst[2] = q_src[2];
        q_dst[3] = q_src[3];
        if (tid < 8u) {
            sM[tid] = -1e30f;
            sL[tid] = 0.0f;
        }
    }

    // Each simdgroup accumulates 64 output dims (8 x 8x8 tiles) across all 8 Q-heads
    const uint d_sg = uint(sg_id) * 64u;
    simdgroup_float8x8 cO[8];
    #pragma unroll
    for (uint d8 = 0; d8 < 8u; ++d8) {
        cO[d8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr ulong kv_stride = KvF16 ? Q4M_KV_F16_STRIDE : Q4M_KV_Q8_STRIDE;
    device const char * k_base = state_buf + args.k_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;
    device const char * v_base = state_buf + args.v_cache_off + (ulong) h_kv * args.kv_cap * kv_stride;
    device const uint32_t * top_p = buf_top_pools + (ulong) t * Q4M_IDX_TOP_POOLS;

    const uint  kv_r    = tid >> 4;          // 0..7
    const uint  blk_sub = tid & 15u;         // 0..15 (16 elements per thread)
    const uint  q8_blk  = blk_sub >> 1;      // 0..7
    const uint  d_off   = blk_sub * 16u;
    const short fm      = q4m_mma_lane_fm(lane);
    const short fn      = q4m_mma_lane_fn(lane);

    for (uint base = 0; base < total_iter; base += 8u) {
        const uint cnt = min(8u, total_iter - base);

        // Cooperatively load/dequant 8 K rows -> sKV[8, 256]
        uint p_kv = 0u;
        threadgroup half4 * kv_dst = (threadgroup half4 *) (sKV + kv_r * 256u + d_off);
        if (kv_r < cnt) {
            const uint idx_kv = base + kv_r;
            p_kv = use_sparse
                ? ((idx_kv < Q4M_IDX_TOP_K) ? (top_p[idx_kv >> 2] * 4u + (idx_kv & 3u)) : (tail_base + (idx_kv - Q4M_IDX_TOP_K)))
                : idx_kv;
            device const char * kp = k_base + (ulong) p_kv * kv_stride;
            if constexpr (KvF16) {
                device const half4 * k4 = (device const half4 *) ((device const half *) kp + d_off);
                kv_dst[0] = k4[0];
                kv_dst[1] = k4[1];
                kv_dst[2] = k4[2];
                kv_dst[3] = k4[3];
            } else {
                device const char4 * k4 = (device const char4 *) (kp + d_off);
                const half ks = ((device const half *) (kp + 256ul))[q8_blk];
                kv_dst[0] = half4(k4[0]) * ks;
                kv_dst[1] = half4(k4[1]) * ks;
                kv_dst[2] = half4(k4[2]) * ks;
                kv_dst[3] = half4(k4[3]) * ks;
            }
        } else {
            kv_dst[0] = half4(0.0h);
            kv_dst[1] = half4(0.0h);
            kv_dst[2] = half4(0.0h);
            kv_dst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 8] = Q[8, 256] * K[8, 256]^T split across 4 simdgroups (64 dims/sg)
        simdgroup_float8x8 cS = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < 64u; dk += 8u) {
            simdgroup_half8x8 mQ, mK;
            simdgroup_load(mQ, sQ  + d_sg + dk, 256);
            simdgroup_load(mK, sKV + d_sg + dk, 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(cS, mQ, mK, cS);
        }
        simdgroup_store(cS, sS_sg + uint(sg_id) * 64u, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax (threads 0..7) overlaps with cooperative V dequant into sKV (all 128 threads)
        if (tid < 8u) {
            const uint h = tid;
            float sv[8];
            float row_max = -1e30f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const float v = (j < cnt)
                    ? (sS_sg[0u * 64u + h * 8u + j] + sS_sg[1u * 64u + h * 8u + j]
                     + sS_sg[2u * 64u + h * 8u + j] + sS_sg[3u * 64u + h * 8u + j])
                    : -1e30f;
                sv[j] = v;
                row_max = max(row_max, v);
            }
            const float m_old = sM[h];
            const float m_new = max(m_old, row_max);
            const float alpha = (base == 0u || m_old <= -1e29f) ? 0.0f : exp(m_old - m_new);
            float l_add = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const float w = (j < cnt) ? exp(sv[j] - m_new) : 0.0f;
                sP[h * 8u + j] = half(w);
                l_add += w;
            }
            sM[h]     = m_new;
            sL[h]     = sL[h] * alpha + l_add;
            sAlpha[h] = alpha;
        }

        if (kv_r < cnt) {
            device const char * vp = v_base + (ulong) p_kv * kv_stride;
            if constexpr (KvF16) {
                device const half4 * v4 = (device const half4 *) ((device const half *) vp + d_off);
                kv_dst[0] = v4[0];
                kv_dst[1] = v4[1];
                kv_dst[2] = v4[2];
                kv_dst[3] = v4[3];
            } else {
                device const char4 * v4 = (device const char4 *) (vp + d_off);
                const half vs = ((device const half *) (vp + 256ul))[q8_blk];
                kv_dst[0] = half4(v4[0]) * vs;
                kv_dst[1] = half4(v4[1]) * vs;
                kv_dst[2] = half4(v4[2]) * vs;
                kv_dst[3] = half4(v4[3]) * vs;
            }
        } else {
            kv_dst[0] = half4(0.0h);
            kv_dst[1] = half4(0.0h);
            kv_dst[2] = half4(0.0h);
            kv_dst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale cO and accumulate O[8, 64] += P[8, 8] * V[8, 64]
        simdgroup_half8x8 mP;
        simdgroup_load(mP, sP, 8);
        if (base > 0u) {
            const float a_h = sAlpha[fm];
            #pragma unroll
            for (uint d8 = 0; d8 < 8u; ++d8) {
                cO[d8].thread_elements()[0] *= a_h;
                cO[d8].thread_elements()[1] *= a_h;
            }
        }
        #pragma unroll
        for (uint d8 = 0; d8 < 8u; ++d8) {
            simdgroup_half8x8 mV;
            simdgroup_load(mV, sKV + d_sg + d8 * 8u, 256);
            simdgroup_multiply_accumulate(cO[d8], mP, mV, cO[d8]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by inv_l, apply sigmoid(gate), and store directly into dst_out_h[t, h_kv*8 + 0..7, 0..255]
    const float inv_l = sL[fm] > 0.0f ? (1.0f / sL[fm]) : 0.0f;
    device const float * g_row = buf_q_gate + (ulong) (args.n_tokens + t) * 4096u + (h_kv * 8u + uint(fm)) * 256u + d_sg;
    device half * out_base = dst_out_h + (ulong) t * 4096u + h_kv * 8u * 256u + d_sg;
    #pragma unroll
    for (uint d8 = 0; d8 < 8u; ++d8) {
        const uint col = d8 * 8u + uint(fn);
        const float g0 = q4m_sigmoid(g_row[col]);
        const float g1 = q4m_sigmoid(g_row[col + 1u]);
        simdgroup_half8x8 mO;
        mO.thread_elements()[0] = half((cO[d8].thread_elements()[0] * inv_l) * g0);
        mO.thread_elements()[1] = half((cO[d8].thread_elements()[1] * inv_l) * g1);
        simdgroup_store(mO, out_base + d8 * 8u, 256);
    }
}

template [[host_name("kernel_attn_fa_prefill_sparse_q8")]]  kernel void kernel_attn_fa_prefill_sparse_t<false>(
        constant q4m_kargs_fa &, device const float *, device const char *, device const uint32_t *,
        device half *, uint2, uint, ushort, ushort);
template [[host_name("kernel_attn_fa_prefill_sparse_f16")]] kernel void kernel_attn_fa_prefill_sparse_t<true>(
        constant q4m_kargs_fa &, device const float *, device const char *, device const uint32_t *,
        device half *, uint2, uint, ushort, ushort);

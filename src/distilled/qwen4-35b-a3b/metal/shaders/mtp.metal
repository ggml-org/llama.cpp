// Fused MTP (blk.40) prep and on-device exact greedy / top-K sampling kernels

// Fused MTP EH-prep: tok_embd(tok) + enorm || hnorm(h_in[s]) -> dst_eh[t, s, 4096]
// Grid: (4, T, 1) -> 1 TG per (hc_stream, token), Threads: (256, 1, 1)
// Output layout [T * 4, 4096] feeds directly into eh_proj GEMV/GEMM [4096 -> 2048] -> res_hc[T, 4, 2048]!
kernel void kernel_mtp_prep_eh(
        constant q4m_kargs_mtp_eh & args      [[buffer(0)]],
        device const char         * embd_buf  [[buffer(1)]],
        device const char         * trunk_buf [[buffer(2)]],
        device const int32_t      * tokens    [[buffer(3)]],
        device const float        * h_in      [[buffer(4)]], // [T, 8192]
        device       float        * dst_eh    [[buffer(5)]], // [T, 4, 4096]
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint t = tgpig.y;
    if (t >= args.n_tokens || s >= Q4M_HC_MULT) return;

    const uint token_id = uint(tokens[t]);
    threadgroup float se[Q4M_N_EMBD];
    threadgroup float sg_tmp[8];

    // 1. Dequantize tok_embd[token_id] into se[0..2047]
    float e2 = 0.0f;
    if (token_id < Q4M_N_VOCAB) {
        if (args.tok_dtype == Q4M_TYPE_Q8_0) {
            constexpr uint nb = Q4M_N_EMBD / 32u;
            device const int8_t * qs_row = (device const int8_t *) (embd_buf + args.tok_embd_off) + (ulong) token_id * Q4M_N_EMBD;
            device const half   * sc_row = (device const half   *) (embd_buf + args.tok_embd_off + (ulong) Q4M_N_VOCAB * nb * 32ul) + (ulong) token_id * nb;
            for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
                const float v = float(qs_row[i]) * float(sc_row[i >> 5]);
                se[i] = v;
                e2 += v * v;
            }
        } else {
            constexpr uint nb = Q4M_N_EMBD / 256u;
            device const block_q6_K * row = (device const block_q6_K *) (embd_buf + args.tok_embd_off) + (ulong) token_id * nb;
            for (uint blk = 0; blk < nb; ++blk) {
                const float v = dequant_q6_K_elem(row + blk, tid);
                se[blk * 256u + tid] = v;
                e2 += v * v;
            }
        }
    } else {
        for (uint i = tid; i < Q4M_N_EMBD; i += 256u) se[i] = 0.0f;
    }

    const float inv_e = rsqrt(tg_sum8(e2, sg_tmp, sg_id, lane) / float(Q4M_N_EMBD) + args.eps);

    // 2. RMSNorm h_in[t, s, 0..2047]
    device const float * hx = h_in + (ulong) t * Q4M_HC_DIM + s * Q4M_N_EMBD;
    float h2 = 0.0f;
    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        const float v = hx[i];
        h2 += v * v;
    }
    const float inv_h = rsqrt(tg_sum8(h2, sg_tmp, sg_id, lane) / float(Q4M_N_EMBD) + args.eps);

    // 3. Write [e_norm(2048) || h_norm[s](2048)]
    device const float * ew = (device const float *) (trunk_buf + args.enorm_off);
    device const float * hw = (device const float *) (trunk_buf + args.hnorm_off) + s * Q4M_N_EMBD;
    device float * out = dst_eh + ((ulong) t * Q4M_HC_MULT + s) * (Q4M_N_EMBD * 2u);

    for (uint i = tid; i < Q4M_N_EMBD; i += 256u) {
        out[i]              = se[i] * inv_e * ew[i];
        out[i + Q4M_N_EMBD] = hx[i] * inv_h * hw[i];
    }
}

inline void q4m_topk_insert_tg(
        float                   val,
        uint32_t                id,
        uint                    K,
        threadgroup float     * cv,
        threadgroup uint32_t  * ci,
        thread float          & min_k) {
    if (val > min_k) {
        uint pos = K - 1u;
        while (pos > 0u && val > cv[pos - 1u]) {
            cv[pos] = cv[pos - 1u];
            ci[pos] = ci[pos - 1u];
            --pos;
        }
        cv[pos] = val;
        ci[pos] = id;
        min_k   = cv[K - 1u];
    }
}

// Fused 1-Pass Online-Softmax Q4_0 LM Head + Exact Top-K Chunk Reduce for MTP Draft (zero buf_logits DRAM traffic!)
// Grid: (256, 1, 1) -> 256 chunks covering Q4M_N_VOCAB (~970 rows/TG), Threads: (256, 1, 1) -> 16 half-simdgroups
kernel void kernel_mtp_lm_head_q4_0_reduce(
        constant q4m_kargs_sample & args           [[buffer(0)]],
        device const char         * mtp_out_q4     [[buffer(1)]], // SoA Q4_0 [248320, 2048]
        device const float        * src_norm       [[buffer(2)]], // [2048] F32
        device       float2       * chunk_stats    [[buffer(3)]], // [256] (max, sum_exp)
        device       uint32_t     * chunk_cand_id  [[buffer(4)]], // [256 * 16]
        device       float        * chunk_cand_val [[buffer(5)]], // [256 * 16]
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg_id [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint nb = Q4M_N_EMBD / 32u; // 64
    const uint K = clamp(args.top_k, 1u, 16u);

    // Preload src_norm[0..2047] into 4 KB TG SRAM + 64 block sums ONCE per TG
    threadgroup half4    s_x[512];
    threadgroup float    s_xsum[64];
    threadgroup float    s_cand_v[16 * 16];
    threadgroup uint32_t s_cand_i[16 * 16];
    device const float4 * x4_in = (device const float4 *) src_norm;
    s_x[tid]        = half4(x4_in[tid]);
    s_x[tid + 256u] = half4(x4_in[tid + 256u]);
    s_cand_v[tid]   = -INFINITY;
    s_cand_i[tid]   = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nb) {
        threadgroup const half4 * bx = s_x + tid * 8u;
        s_xsum[tid] = sum_x8_h4_f32(bx[0], bx[1], bx[2], bx[3], bx[4], bx[5], bx[6], bx[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk_sz = (args.n_vocab + 255u) / 256u;
    const uint v_start  = tgpig * chunk_sz;
    const uint v_end    = min(v_start + chunk_sz, args.n_vocab);

    const uint hsg    = sg_id * 2u + (lane >> 4);
    const uint lane16 = lane & 15u;

    device const uint4 * qs_base = (device const uint4 *) mtp_out_q4;
    device const half  * sc_base = (device const half  *) (mtp_out_q4 + (ulong) Q4M_N_VOCAB * nb * 16ul);

    float lmax  = -INFINITY;
    float lsum  = 0.0f;
    float min_k = -INFINITY;
    threadgroup float    * my_cv = s_cand_v + hsg * 16u;
    threadgroup uint32_t * my_ci = s_cand_i + hsg * 16u;

    for (uint r0 = v_start + hsg * 2u; r0 < v_end; r0 += 32u) {
        const bool has_r1 = (r0 + 1u) < v_end;
        device const uint4 * q0 = qs_base + (ulong) r0 * nb;
        device const half  * d0 = sc_base + (ulong) r0 * nb;
        device const uint4 * q1 = has_r1 ? (q0 + nb) : q0;
        device const half  * d1 = has_r1 ? (d0 + nb) : d0;

        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint ib = lane16; ib < nb; ib += 16u) {
            threadgroup const half4 * bx = s_x + ib * 8u;
            const half4 x0 = bx[0], x1 = bx[1], x2 = bx[2], x3 = bx[3];
            const half4 x4 = bx[4], x5 = bx[5], x6 = bx[6], x7 = bx[7];
            const float xsum = s_xsum[ib];
            a0 += dot_q4_0_soa_h4(q0[ib], float(d0[ib]), x0, x1, x2, x3, x4, x5, x6, x7, xsum);
            if (has_r1) {
                a1 += dot_q4_0_soa_h4(q1[ib], float(d1[ib]), x0, x1, x2, x3, x4, x5, x6, x7, xsum);
            }
        }
        a0 = simd_sum16(a0);
        if (has_r1) a1 = simd_sum16(a1);

        if (lane16 == 0u) {
            if (lsum == 0.0f) {
                lmax = a0;
                lsum = 1.0f;
            } else if (a0 > lmax) {
                lsum = lsum * exp(lmax - a0) + 1.0f;
                lmax = a0;
            } else {
                lsum += exp(a0 - lmax);
            }
            q4m_topk_insert_tg(a0, r0, K, my_cv, my_ci, min_k);

            if (has_r1) {
                if (a1 > lmax) {
                    lsum = lsum * exp(lmax - a1) + 1.0f;
                    lmax = a1;
                } else {
                    lsum += exp(a1 - lmax);
                }
                q4m_topk_insert_tg(a1, r0 + 1u, K, my_cv, my_ci, min_k);
            }
        }
    }

    threadgroup float s_max[16];
    threadgroup float s_sum[16];
    if (lane16 == 0u) {
        s_max[hsg] = lmax;
        s_sum[hsg] = lsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float cmax = -INFINITY;
        for (uint j = 0u; j < 16u; ++j) {
            if (s_sum[j] > 0.0f) cmax = max(cmax, s_max[j]);
        }
        float csum = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            if (s_sum[j] > 0.0f) {
                csum += s_sum[j] * exp(s_max[j] - cmax);
            }
        }
        chunk_stats[tgpig] = float2(cmax, csum);

        uint32_t top_i[16];
        float    top_v[16];
        for (uint k = 0u; k < 16u; ++k) {
            top_i[k] = 0u;
            top_v[k] = -INFINITY;
        }
        for (uint j = 0u; j < 16u; ++j) {
            for (uint m = 0u; m < K; ++m) {
                const float v = s_cand_v[j * 16u + m];
                if (v <= top_v[K - 1u]) break;
                const uint32_t id = s_cand_i[j * 16u + m];
                uint pos = K - 1u;
                while (pos > 0u && v > top_v[pos - 1u]) {
                    top_v[pos] = top_v[pos - 1u];
                    top_i[pos] = top_i[pos - 1u];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = id;
            }
        }
        device uint32_t * out_i = chunk_cand_id  + tgpig * 16u;
        device float    * out_v = chunk_cand_val + tgpig * 16u;
        for (uint k = 0u; k < 16u; ++k) {
            out_i[k] = top_i[k];
            out_v[k] = top_v[k];
        }
    }
}

// On-device sampling Pass 1: 256 TGs scan logits[0..n_vocab-1], each outputting:
//   chunk_stats[tg] = float2(chunk_max, chunk_exp_sum)
//   chunk_cand_id[tg * 16 + k], chunk_cand_val[tg * 16 + k] = exact top-K candidates in this chunk
// Grid: (256, 1, 1), Threads: (256, 1, 1)
kernel void kernel_sample_reduce_chunks(
        constant q4m_kargs_sample & args           [[buffer(0)]],
        device const float        * logits         [[buffer(1)]],
        device       float2       * chunk_stats    [[buffer(2)]], // [256]
        device       uint32_t     * chunk_cand_id  [[buffer(3)]], // [256 * 16]
        device       float        * chunk_cand_val [[buffer(4)]], // [256 * 16]
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint sg_id [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    const uint n_chunks = 256u;
    const uint per_ch   = (args.n_vocab + n_chunks - 1u) / n_chunks;
    const uint v_start  = tgpig * per_ch;
    const uint v_end    = min(v_start + per_ch, args.n_vocab);
    const uint ch_len   = (v_start < v_end) ? (v_end - v_start) : 0u;
    const uint K        = clamp(args.top_k, 1u, 16u);

    device uint32_t * out_i = chunk_cand_id  + tgpig * 16u;
    device float    * out_v = chunk_cand_val + tgpig * 16u;
    if (ch_len == 0u) {
        if (tid == 0u) {
            chunk_stats[tgpig] = float2(-INFINITY, 0.0f);
            for (uint k = 0u; k < 16u; ++k) {
                out_i[k] = 0u;
                out_v[k] = -INFINITY;
            }
        }
        return;
    }

    threadgroup float    sg_tmp[8];
    threadgroup uint32_t sg_idx[8];
    threadgroup float    s_vals[1024];
    threadgroup uint32_t s_picked[16];
    const bool use_sram = (ch_len <= 1024u);

    float lmax = -INFINITY;
    for (uint idx = tid; idx < ch_len; idx += 256u) {
        const float x = logits[v_start + idx];
        if (use_sram) {
            s_vals[idx] = x;
        }
        lmax = max(lmax, x);
    }

    const float cmax = tg_max8(lmax, sg_tmp, sg_id, lane);

    float lsum = 0.0f;
    for (uint idx = tid; idx < ch_len; idx += 256u) {
        const float x = use_sram ? s_vals[idx] : logits[v_start + idx];
        lsum += exp(x - cmax);
    }
    const float csum = tg_sum8(lsum, sg_tmp, sg_id, lane);
    if (tid == 0u) {
        chunk_stats[tgpig] = float2(cmax, csum);
    }

    // Exact K-pass parallel argmax across all 256 threads
    for (uint k = 0u; k < K; ++k) {
        float    t_max = -INFINITY;
        uint32_t t_idx = 0xFFFFFFFFu;
        for (uint idx = tid; idx < ch_len; idx += 256u) {
            float x;
            if (use_sram) {
                x = s_vals[idx];
            } else {
                bool skip = false;
                for (uint p = 0u; p < k; ++p) {
                    if (s_picked[p] == idx) { skip = true; break; }
                }
                x = skip ? -INFINITY : logits[v_start + idx];
            }
            if (x > t_max || (t_idx == 0xFFFFFFFFu && x == t_max && x > -INFINITY)) {
                t_max = x;
                t_idx = idx;
            }
        }

        const float    smax   = simd_max(t_max);
        const uint     cand_l = (t_idx != 0xFFFFFFFFu && t_max == smax) ? lane : 32u;
        const uint     win_l  = simd_min(cand_l);
        const uint32_t win_i  = (win_l < 32u) ? simd_broadcast(t_idx, ushort(win_l)) : 0xFFFFFFFFu;
        if (lane == 0u) {
            sg_tmp[sg_id] = smax;
            sg_idx[sg_id] = win_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float    best_v = -INFINITY;
            uint32_t best_i = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                const float    sv = sg_tmp[s];
                const uint32_t si = sg_idx[s];
                if (si != 0xFFFFFFFFu && (sv > best_v || (sv == best_v && si < best_i))) {
                    best_v = sv;
                    best_i = si;
                }
            }
            if (best_i != 0xFFFFFFFFu) {
                out_i[k] = v_start + best_i;
                out_v[k] = best_v;
                if (use_sram) {
                    s_vals[best_i] = -INFINITY;
                } else {
                    s_picked[k] = best_i;
                }
            } else {
                out_i[k] = 0u;
                out_v[k] = -INFINITY;
                if (!use_sram) {
                    s_picked[k] = 0xFFFFFFFFu;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        for (uint k = K; k < 16u; ++k) {
            out_i[k] = 0u;
            out_v[k] = -INFINITY;
        }
    }
}

inline float philox_u01(uint64_t seed, uint32_t step) {
    uint32_t x = uint32_t(seed) ^ (step * 0x9E3779B9u);
    uint32_t y = uint32_t(seed >> 32) ^ 0x85EBCA6Bu;
    for (uint r = 0; r < 4u; ++r) {
        uint64_t p = (uint64_t) x * 0xD2511F53ull;
        x = uint32_t(p >> 32) ^ y ^ r;
        y = uint32_t(p);
    }
    return float(x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// On-device sampling Pass 2: 1 TG merges 256 chunk stats + exact top-K candidates
// Writes sampled token to next_tok_buf[0] for next autoregressive blk.40 step in the same command buffer!
// Grid: (1, 1, 1), Threads: (256, 1, 1)
kernel void kernel_sample_finalize(
        constant q4m_kargs_sample & args           [[buffer(0)]],
        device const float2       * chunk_stats    [[buffer(1)]], // [256]
        device const uint32_t     * chunk_cand_id  [[buffer(2)]], // [256 * 16]
        device const float        * chunk_cand_val [[buffer(3)]], // [256 * 16]
        device       int32_t      * next_tok_buf   [[buffer(4)]], // [1]
        device       int32_t      * out_tokens     [[buffer(5)]], // [n_draft_max]
        device       float        * out_probs      [[buffer(6)]], // [n_draft_max]
        device       int32_t      * out_topk_ids   [[buffer(7)]], // [n_draft_max * 16]
        device       float        * out_topk_probs [[buffer(8)]], // [n_draft_max * 16]
        uint tid   [[thread_index_in_threadgroup]],
        uint sg_id [[simdgroup_index_in_threadgroup]],
        uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup float sg_tmp[8];
    const float2 st = chunk_stats[tid];

    const float gmax  = tg_max8(st.y > 0.0f ? st.x : -INFINITY, sg_tmp, sg_id, lane);
    const float gsum  = tg_sum8(st.y > 0.0f ? (st.y * exp(st.x - gmax)) : 0.0f, sg_tmp, sg_id, lane);
    const float inv_z = gsum > 0.0f ? (1.0f / gsum) : 0.0f;

    if (tid == 0u) {
        const uint K = clamp(args.top_k, 1u, 16u);
        uint32_t top_id[16];
        float    top_val[16];
        for (uint k = 0; k < 16u; ++k) {
            top_id[k]  = 0u;
            top_val[k] = -INFINITY;
        }

        // Merge top-K from 256 chunks (sorted descending per chunk -> early exit!)
        for (uint c = 0; c < 256u; ++c) {
            for (uint j = 0; j < K; ++j) {
                const float v = chunk_cand_val[c * 16u + j];
                if (v <= top_val[K - 1u]) break;
                const uint32_t id = chunk_cand_id[c * 16u + j];
                uint pos = K - 1u;
                while (pos > 0u && v > top_val[pos - 1u]) {
                    top_val[pos] = top_val[pos - 1u];
                    top_id[pos]  = top_id[pos - 1u];
                    --pos;
                }
                top_val[pos] = v;
                top_id[pos]  = id;
            }
        }

        float top_p[16];
        float top_psum = 0.0f;
        for (uint k = 0; k < K; ++k) {
            top_p[k] = (gsum > 0.0f && top_val[k] > -INFINITY) ? (exp(top_val[k] - gmax) * inv_z) : 0.0f;
            top_psum += top_p[k];
            out_topk_ids[args.step * 16u + k]   = int32_t(top_id[k]);
            out_topk_probs[args.step * 16u + k] = top_p[k];
        }
        for (uint k = K; k < 16u; ++k) {
            out_topk_ids[args.step * 16u + k]   = -1;
            out_topk_probs[args.step * 16u + k] = 0.0f;
        }

        uint chosen = 0u;
        if (args.sample_mode == 1u && K > 1u && top_psum > 0.0f) {
            const float u = philox_u01(args.rng_seed, args.step) * top_psum;
            float cdf = 0.0f;
            for (uint k = 0; k < K; ++k) {
                cdf += top_p[k];
                if (u <= cdf || k + 1u == K) {
                    chosen = k;
                    break;
                }
            }
        }

        next_tok_buf[0]       = int32_t(top_id[chosen]);
        out_tokens[args.step] = int32_t(top_id[chosen]);
        out_probs[args.step]  = top_p[chosen];
    }
}

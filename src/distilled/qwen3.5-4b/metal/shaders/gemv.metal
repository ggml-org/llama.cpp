// Decode high-occupancy GEMV:
// - SoA Q4_0 / Q8_0: 2 simdgroups (64 threads) = 4 half-simdgroups x 2 rows = 8 rows/TG, half4 dot products
// - Q4_1: 2 simdgroups (64 threads) x 4 rows = 8 rows/TG

kernel void kernel_tok_embd_q6k(
        constant q35m_kargs_embd & args       [[buffer(0)]],
        device const char        * embd_buf   [[buffer(1)]],
        device const int32_t     * tokens     [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint blk = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint token_id = uint(tokens[tok]);
    if (token_id >= Q35M_N_VOCAB) {
        dst[tok * args.n_embd + blk * 256u + tid] = 0.0f;
        return;
    }
    const uint n_blocks_per_row = args.n_embd / 256u;
    device const block_q6_K * row = (device const block_q6_K *) embd_buf + (ulong) token_id * n_blocks_per_row;
    dst[tok * args.n_embd + blk * 256u + tid] = dequant_q6_K_elem(row + blk, tid);
}

template <typename OutT>
kernel void kernel_rmsnorm(
        constant q35m_kargs_rmsnorm & args       [[buffer(0)]],
        device const char           * layers_buf [[buffer(1)]],
        device const float          * src        [[buffer(2)]],
        device       OutT           * dst        [[buffer(3)]],
        uint  tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig;
    if (tok >= args.n_tokens) return;

    device const float * x = src + tok * args.n_embd;
    device const float * w = (device const float *) (layers_buf + args.w_off);
    device       OutT  * y = dst + tok * args.n_embd;

    float sum2 = 0.0f;
    for (uint i = tid; i < args.n_embd; i += 256u) {
        const float v = x[i];
        sum2 += v * v;
    }

    threadgroup float sg_sums[8];
    const float tot = tg_sum8(sum2, sg_sums, sg_id, lane);
    const float inv_rms = rsqrt(tot / float(args.n_embd) + args.eps);

    for (uint i = tid; i < args.n_embd; i += 256u) {
        y[i] = q35m_cast_from_f32<OutT>(x[i] * inv_rms * w[i]);
    }
}

template [[host_name("kernel_rmsnorm_f32")]] kernel void kernel_rmsnorm<float>(
        constant q35m_kargs_rmsnorm &, device const char *, device const float *, device float *, uint, uint, uint, uint);
template [[host_name("kernel_rmsnorm_f16")]] kernel void kernel_rmsnorm<half>(
        constant q35m_kargs_rmsnorm &, device const char *, device const float *, device half *, uint, uint, uint, uint);

// SoA Q4_0 GEMV (optional residual add via args.flags & 1)
kernel void kernel_gemv_q4_0(
        constant q35m_kargs_gemv & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const float       * src_x      [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint nb      = args.ne00 / 32u;
    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;

    device const float4 * x4 = (device const float4 *) (src_x + tok * args.ne00);
    device const uint4  * qs_base = (device const uint4 *) (layers_buf + args.w_off);
    device const half   * sc_base = (device const half  *) (layers_buf + args.w_off + (ulong) args.ne01 * nb * 16u);

    device const uint4 * q0 = qs_base + (ulong) r0 * nb;
    device const uint4 * q1 = q0 + nb;
    device const half  * d0 = sc_base + (ulong) r0 * nb;
    device const half  * d1 = d0 + nb;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = lane16; ib < nb; ib += 16u) {
        half4 x0, x1, x2, x3, x4v, x5, x6, x7;
        load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
        const float4 xs = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3))
                        + (float4(x4v) + float4(x5)) + (float4(x6) + float4(x7));
        const float xsum = xs.x + xs.y + xs.z + xs.w;
        a0 += dot_q4_0_soa_h4(q0[ib], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        a1 += dot_q4_0_soa_h4(q1[ib], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
    }
    a0 = simd_sum16(a0);
    a1 = simd_sum16(a1);

    if (lane16 == 0) {
        device float * out = dst + tok * args.dst_stride + r0;
        if (args.flags & 1u) {
            out[0] += a0; out[1] += a1;
        } else {
            out[0]  = a0; out[1]  = a1;
        }
    }
}

// SoA Q8_0 GEMV (optional residual add via args.flags & 1)
kernel void kernel_gemv_q8_0(
        constant q35m_kargs_gemv & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const float       * src_x      [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint nb      = args.ne00 / 32u;
    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 4u + half_sg * 2u;

    device const float4 * x4 = (device const float4 *) (src_x + tok * args.ne00);
    device const uint4  * qs_base = (device const uint4 *) (layers_buf + args.w_off);
    device const half   * sc_base = (device const half  *) (layers_buf + args.w_off + (ulong) args.ne01 * nb * 32u);

    device const uint4 * q0 = qs_base + (ulong) r0 * nb * 2u;
    device const uint4 * q1 = q0 + nb * 2u;
    device const half  * d0 = sc_base + (ulong) r0 * nb;
    device const half  * d1 = d0 + nb;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = lane16; ib < nb; ib += 16u) {
        half4 x0, x1, x2, x3, x4v, x5, x6, x7;
        load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
        a0 += dot_q8_0_soa_h4(q0[ib * 2u], q0[ib * 2u + 1u], float(d0[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
        a1 += dot_q8_0_soa_h4(q1[ib * 2u], q1[ib * 2u + 1u], float(d1[ib]), x0, x1, x2, x3, x4v, x5, x6, x7);
    }
    a0 = simd_sum16(a0);
    a1 = simd_sum16(a1);

    if (lane16 == 0) {
        device float * out = dst + tok * args.dst_stride + r0;
        if (args.flags & 1u) {
            out[0] += a0; out[1] += a1;
        } else {
            out[0]  = a0; out[1]  = a1;
        }
    }
}

// Q4_1 GEMV (optional residual add via args.flags & 1)
kernel void kernel_gemv_q4_1(
        constant q35m_kargs_gemv & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const float       * src_x      [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint nb  = args.ne00 / 32u;
    const uint nhb = args.ne00 / 16u;
    const uint r0  = tgpig.x * 8u + sg_id * 4u;

    device const float4 * x4 = (device const float4 *) (src_x + tok * args.ne00);
    device const block_q4_1 * w0 = (device const block_q4_1 *) (layers_buf + args.w_off) + (ulong) r0 * nb;
    device const block_q4_1 * w1 = w0 + nb;
    device const block_q4_1 * w2 = w1 + nb;
    device const block_q4_1 * w3 = w2 + nb;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ihb = lane; ihb < nhb; ihb += 32u) {
        const uint ib = ihb >> 1;
        const uint hi = ihb & 1u;
        const float4 x0 = x4[ihb * 4u + 0u];
        const float4 x1 = x4[ihb * 4u + 1u];
        const float4 x2 = x4[ihb * 4u + 2u];
        const float4 x3 = x4[ihb * 4u + 3u];
        const float4 xs4 = x0 + x1 + x2 + x3;
        const float xsum = xs4.x + xs4.y + xs4.z + xs4.w;
        a0 += dot_q4_1_hb(w0 + ib, hi, x0, x1, x2, x3, xsum);
        a1 += dot_q4_1_hb(w1 + ib, hi, x0, x1, x2, x3, xsum);
        a2 += dot_q4_1_hb(w2 + ib, hi, x0, x1, x2, x3, xsum);
        a3 += dot_q4_1_hb(w3 + ib, hi, x0, x1, x2, x3, xsum);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        device float * out = dst + tok * args.dst_stride + r0;
        if (args.flags & 1u) {
            out[0] += a0; out[1] += a1; out[2] += a2; out[3] += a3;
        } else {
            out[0]  = a0; out[1]  = a1; out[2]  = a2; out[3]  = a3;
        }
    }
}

// Fused FFN Gate & Up (SoA Q4_0, interleaved 32-row chunks) + SwiGLU:
// 128 threads = 4 simdgroups = 8 half-simdgroups -> 1 channel (gate + up) per half-simdgroup = 8 channels/TG
kernel void kernel_ffn_gu_swiglu_q4_0(
        constant q35m_kargs_gemv & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const float       * src_x      [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;

    const uint nb      = Q35M_N_EMBD / 32u;
    const uint half_sg = lane >> 4;
    const uint lane16  = lane & 15u;
    const uint r0      = tgpig.x * 8u + sg_id * 2u + half_sg;

    const uint chunk = r0 >> 5;
    const uint off_r = r0 & 31u;
    const ulong total_blocks = (ulong) (Q35M_N_FF * 2u) * nb;

    device const float4 * x4 = (device const float4 *) (src_x + tok * Q35M_N_EMBD);
    device const uint4  * qs_base = (device const uint4 *) (layers_buf + args.w_off);
    device const half   * sc_base = (device const half  *) (layers_buf + args.w_off + total_blocks * 16u);

    const ulong row_g = (ulong) (chunk * 64u + off_r) * nb;
    const ulong row_u = (ulong) (chunk * 64u + 32u + off_r) * nb;

    device const uint4 * qg = qs_base + row_g;
    device const uint4 * qu = qs_base + row_u;
    device const half  * dg = sc_base + row_g;
    device const half  * du = sc_base + row_u;

    float g = 0.0f;
    float u = 0.0f;
    for (uint ib = lane16; ib < nb; ib += 16u) {
        half4 x0, x1, x2, x3, x4v, x5, x6, x7;
        load_x8_h4(x4 + ib * 8u, x0, x1, x2, x3, x4v, x5, x6, x7);
        const float4 xs = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3))
                        + (float4(x4v) + float4(x5)) + (float4(x6) + float4(x7));
        const float xsum = xs.x + xs.y + xs.z + xs.w;
        g += dot_q4_0_soa_h4(qg[ib], float(dg[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
        u += dot_q4_0_soa_h4(qu[ib], float(du[ib]), x0, x1, x2, x3, x4v, x5, x6, x7, xsum);
    }
    g = simd_sum16(g);
    u = simd_sum16(u);

    if (lane16 == 0) {
        dst[tok * args.dst_stride + r0] = q35m_silu(g) * u;
    }
}

// High-occupancy Tied Q6_K LM Head: 2 simdgroups (64 threads) x 4 vocab rows = 8 rows/TG
kernel void kernel_lm_head_q6k(
        constant q35m_kargs_gemv & args       [[buffer(0)]],
        device const char        * embd_buf   [[buffer(1)]],
        device const float       * src_norm   [[buffer(2)]],
        device const int32_t     * out_ids    [[buffer(3)]],
        device       float       * logits     [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  sg_id [[simdgroup_index_in_threadgroup]],
        uint  lane  [[thread_index_in_simdgroup]]) {
    const uint out_idx = tgpig.y;
    if (out_idx >= args.n_tokens) return;

    const uint src_tok = uint(out_ids[out_idx]);
    device const float * sx = src_norm + src_tok * Q35M_N_EMBD;

    const uint n_blocks = Q35M_N_EMBD / 256u; // 10 superblocks
    const uint r0 = tgpig.x * 8u + sg_id * 4u;

    device const block_q6_K * w0 = (device const block_q6_K *) (embd_buf + args.w_off) + (ulong) r0 * n_blocks;
    device const block_q6_K * w1 = w0 + n_blocks;
    device const block_q6_K * w2 = w1 + n_blocks;
    device const block_q6_K * w3 = w2 + n_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint is = lane >> 4;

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
            const uint qh_off = n * 32u + lane;
            const uint ql_lo  = n * 64u + lane;
            const uint ql_hi  = ql_lo + 32u;
            const uint sc_b   = n * 8u + is;
            const uint xoff   = base_x + n * 128u + lane;

            const float x0 = sx[xoff +  0u];
            const float x1 = sx[xoff + 32u];
            const float x2 = sx[xoff + 64u];
            const float x3 = sx[xoff + 96u];

            #define Q6K_ACC(acc, b, dd) { \
                const uint8_t qh = (b)->qh[qh_off]; \
                const uint8_t qa = (b)->ql[ql_lo]; \
                const uint8_t qb = (b)->ql[ql_hi]; \
                const float s0 = (dd) * float((b)->scales[sc_b + 0u]); \
                const float s1 = (dd) * float((b)->scales[sc_b + 2u]); \
                const float s2 = (dd) * float((b)->scales[sc_b + 4u]); \
                const float s3 = (dd) * float((b)->scales[sc_b + 6u]); \
                (acc) += s0 * float(int((qa & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32) * x0 \
                       + s1 * float(int((qb & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32) * x1 \
                       + s2 * float(int((qa >> 4)    | (((qh >> 4) & 3u) << 4)) - 32) * x2 \
                       + s3 * float(int((qb >> 4)    | (((qh >> 6) & 3u) << 4)) - 32) * x3; \
            }

            Q6K_ACC(a0, b0, d0);
            Q6K_ACC(a1, b1, d1);
            Q6K_ACC(a2, b2, d2);
            Q6K_ACC(a3, b3, d3);
            #undef Q6K_ACC
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);

    if (lane == 0) {
        device float * out = logits + (ulong) out_idx * Q35M_N_VOCAB + r0;
        out[0] = a0;
        out[1] = a1;
        out[2] = a2;
        out[3] = a3;
    }
}

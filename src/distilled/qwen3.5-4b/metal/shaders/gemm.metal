// Prefill Metal 4 Tensor-Op GEMM (mpp::tensor_ops::matmul2d) with NK=64, NRB=64, 4 simdgroups (128 threads)
// Single-buffered sa[64*72] (9 KB TG memory, bank-padded) for maximum M4 Pro occupancy

inline void dequant_q4_0_soa_blk32(uint4 q, half bd, thread half4 reg[8]) {
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    const half  md = -8.0h * bd;

    reg[0] = half4(as_type<uchar4>(lo.x)) * bd + md;
    reg[1] = half4(as_type<uchar4>(lo.y)) * bd + md;
    reg[2] = half4(as_type<uchar4>(lo.z)) * bd + md;
    reg[3] = half4(as_type<uchar4>(lo.w)) * bd + md;
    reg[4] = half4(as_type<uchar4>(hi.x)) * bd + md;
    reg[5] = half4(as_type<uchar4>(hi.y)) * bd + md;
    reg[6] = half4(as_type<uchar4>(hi.z)) * bd + md;
    reg[7] = half4(as_type<uchar4>(hi.w)) * bd + md;
}

inline void dequant_q4_1_blk32(device const block_q4_1 * b, thread half4 reg[8]) {
    const float bd = float(b->d);
    const float d1_lo = bd;
    const float d2_lo = bd * (1.0f / 256.0f);
    const float d1_hi = bd * 0.0625f;
    const float d2_hi = d1_hi * (1.0f / 256.0f);
    const float m     = float(b->m);
    device const ushort * qs = (device const ushort *) b->qs;

    for (uint i = 0; i < 4u; ++i) {
        const ushort w0 = qs[2u * i + 0u];
        const ushort w1 = qs[2u * i + 1u];
        reg[i] = half4(
            d1_lo * float(w0 & 0x000Fu) + m,
            d2_lo * float(w0 & 0x0F00u) + m,
            d1_lo * float(w1 & 0x000Fu) + m,
            d2_lo * float(w1 & 0x0F00u) + m);
        reg[i + 4u] = half4(
            d1_hi * float(w0 & 0x00F0u) + m,
            d2_hi * float(w0 & 0xF000u) + m,
            d1_hi * float(w1 & 0x00F0u) + m,
            d2_hi * float(w1 & 0xF000u) + m);
    }
}

inline void dequant_q8_0_soa_blk32(uint4 q_lo, uint4 q_hi, half d, thread half4 reg[8]) {
    reg[0] = half4(as_type<char4>(q_lo.x)) * d;
    reg[1] = half4(as_type<char4>(q_lo.y)) * d;
    reg[2] = half4(as_type<char4>(q_lo.z)) * d;
    reg[3] = half4(as_type<char4>(q_lo.w)) * d;
    reg[4] = half4(as_type<char4>(q_hi.x)) * d;
    reg[5] = half4(as_type<char4>(q_hi.y)) * d;
    reg[6] = half4(as_type<char4>(q_hi.z)) * d;
    reg[7] = half4(as_type<char4>(q_hi.w)) * d;
}

template <int Dtype>
kernel void kernel_gemm(
        constant q35m_kargs_gemm & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const half        * src_x      [[buffer(2)]],
        device       float       * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint n0 = tgpig.x * 64u;
    const uint m0 = tgpig.y * 64u;
    if (n0 >= args.N || m0 >= args.M) return;

    const int tileM = int(min(64u, args.M - m0));
    const int tileN = int(min(64u, args.N - n0));
    const int K     = int(args.K);
    const uint nb   = args.K / 32u;

    threadgroup half sa[64 * 72];

    device half * ptrB = (device half *) src_x;
    auto tAv = tensor(sa, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 72}));
    using tB_t = decltype(tensor(ptrB, dextents<int32_t, 2>(64, tileN), array<int, 2>({1, K})));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<tB_t, decltype(tAv), float>();

    device float * dstTile = dst + (ulong) n0 * args.dst_stride + m0;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, int(args.dst_stride)}));

    if (args.flags & 1u) {
        cT.load(tD);
    } else {
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
    }

    const uint row     = tid >> 1;
    const uint blk_sub = tid & 1u;
    device const char * w_base = layers_buf + args.w_off;
    threadgroup half4 * sa_dst = (threadgroup half4 *) (sa + row * 72u + blk_sub * 32u);

    for (uint kb = 0; kb < nb; kb += 2u) {
        const uint kidx = kb + blk_sub;
        half4 ar[8];
        if constexpr (Dtype == 0) {
            device const uint4 * qs_row = (device const uint4 *) w_base + (ulong) (m0 + row) * nb;
            device const half  * sc_row = (device const half  *) (w_base + (ulong) args.M * nb * 16u) + (ulong) (m0 + row) * nb;
            dequant_q4_0_soa_blk32(qs_row[kidx], sc_row[kidx], ar);
        } else if constexpr (Dtype == 1) {
            device const block_q4_1 * w_row = (device const block_q4_1 *) w_base + (ulong) (m0 + row) * nb;
            dequant_q4_1_blk32(w_row + kidx, ar);
        } else {
            device const uint4 * qs_row = (device const uint4 *) w_base + (ulong) (m0 + row) * nb * 2u;
            device const half  * sc_row = (device const half  *) (w_base + (ulong) args.M * nb * 32u) + (ulong) (m0 + row) * nb;
            dequant_q8_0_soa_blk32(qs_row[kidx * 2u], qs_row[kidx * 2u + 1u], sc_row[kidx], ar);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8u; ++i) sa_dst[i] = ar[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + (ulong) n0 * args.K + kb * 32u,
                          dextents<int32_t, 2>(64, tileN), array<int, 2>({1, K}));
        mm.run(tBv, tAv, cT);
    }

    cT.store(tD);
}

template [[host_name("kernel_gemm_q4_0")]] kernel void kernel_gemm<0>(
        constant q35m_kargs_gemm &, device const char *, device const half *, device float *, uint3, uint);
template [[host_name("kernel_gemm_q4_1")]] kernel void kernel_gemm<1>(
        constant q35m_kargs_gemm &, device const char *, device const half *, device float *, uint3, uint);
template [[host_name("kernel_gemm_q8_0")]] kernel void kernel_gemm<2>(
        constant q35m_kargs_gemm &, device const char *, device const half *, device float *, uint3, uint);

// Fused FFN Gate + Up (SoA Q4_0, interleaved 32-row chunks) + SwiGLU with single 64x64x64 mm.run
kernel void kernel_gemm_ffn_gu_swiglu_q4_0(
        constant q35m_kargs_gemm & args       [[buffer(0)]],
        device const char        * layers_buf [[buffer(1)]],
        device const half        * src_x      [[buffer(2)]],
        device       half        * dst        [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint n0 = tgpig.x * 64u;
    const uint m0 = tgpig.y * 32u;
    if (n0 >= args.N || m0 >= args.M) return;

    const int tileM = int(min(32u, args.M - m0));
    const int tileN = int(min(64u, args.N - n0));
    const int K     = int(args.K);
    const uint nb   = args.K / 32u;

    threadgroup half sa[64 * 72]; // 9 KB: 0..31 = Gate, 32..63 = Up; reused as epilogue staging

    device half * ptrB = (device half *) src_x;
    auto tAv = tensor(sa, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 72}));
    using tB_t = decltype(tensor(ptrB, dextents<int32_t, 2>(64, tileN), array<int, 2>({1, K})));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<tB_t, decltype(tAv), float>();
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row     = tid >> 1;
    const uint blk_sub = tid & 1u;
    const ulong total_blocks = (ulong) (args.M * 2u) * nb;
    const ulong row_idx = (ulong) (tgpig.y * 64u + row) * nb;
    device const uint4 * qs_row = (device const uint4 *) (layers_buf + args.w_off) + row_idx;
    device const half  * sc_row = (device const half  *) (layers_buf + args.w_off + total_blocks * 16u) + row_idx;
    threadgroup half4 * sa_dst = (threadgroup half4 *) (sa + row * 72u + blk_sub * 32u);

    for (uint kb = 0; kb < nb; kb += 2u) {
        half4 ar[8];
        dequant_q4_0_soa_blk32(qs_row[kb + blk_sub], sc_row[kb + blk_sub], ar);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 8u; ++i) sa_dst[i] = ar[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + (ulong) n0 * args.K + kb * 32u,
                          dextents<int32_t, 2>(64, tileN), array<int, 2>({1, K}));
        mm.run(tBv, tAv, cT);
    }

    // Reuse sa[64*64] (8 KB) to stage Gate (0..31) and Up (32..63) outputs
    auto cH = mm.get_destination_cooperative_tensor<tB_t, decltype(tAv), half>();
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cH[i] = q35m_to_half(cT[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tSc = tensor(sa, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    cH.store(tSc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads: 32 Gate/Up pairs x 64 tokens = 2048 elements (16 elements/thread, coalesced)
    const uint r = tid & 31u;
    const uint n_start = (tid >> 5) * 16u;
    if (int(r) < tileM) {
        for (uint dn = 0; dn < 16u; ++dn) {
            const uint n = n_start + dn;
            if (int(n) < tileN) {
                const float g = float(sa[n * 64u + r]);
                const float u = float(sa[n * 64u + 32u + r]);
                dst[(ulong) (n0 + n) * args.dst_stride + m0 + r] = q35m_to_half(q35m_silu(g) * u);
            }
        }
    }
}

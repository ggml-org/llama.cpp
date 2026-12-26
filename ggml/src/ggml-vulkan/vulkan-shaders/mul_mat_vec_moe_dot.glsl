// Included for each weight binding with its buffer and function names set by mul_mat_vec_moe.comp.
#include "dequant_funcs.glsl"

#if !defined(DATA_A_Q4_K) && !defined(DATA_A_Q5_K) && !defined(DATA_A_Q6_K) && !defined(DATA_A_NVFP4) // these only use their own layouts, below
void rows_dot_generic(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    [[unroll]] for (uint step = 0; step < (K + 8 * ROW_LANES - 1) / (8 * ROW_LANES); ++step) {
        const uint col = step * 8 * ROW_LANES + 8 * lane;
        // ggml_vk_moe_vec_supported requires K to be a multiple of 8, so a lane never has a partial load.
        if (K % (8 * ROW_LANES) != 0 && col >= K) {
            continue;
        }
#if QUANT_R == 2
        // dequantize4 returns values iqs, iqs + QUANT_K/2, iqs + 1 and iqs + 1 + QUANT_K/2 of the block.
        const uint iqs = (col % QUANT_K) / 2;
        const uint iybs = col - col % QUANT_K;
        const vec4 bv02 = data_b4[b_base + (iybs + iqs) / 4];
        const vec4 bv13 = data_b4[b_base + (iybs + iqs + QUANT_K / 2) / 4];
        const vec4 bv0 = vec4(bv02.x, bv13.x, bv02.y, bv13.y);
        const vec4 bv1 = vec4(bv02.z, bv13.z, bv02.w, bv13.w);
        const uint ib0 = col / QUANT_K, ib1 = ib0;
        const uint iqs0 = iqs, iqs1 = iqs + 2;
#else
        // Values col to col + 7, in one block. For f32, f16 and bf16, QUANT_K is 1, so each value is its own block.
        const vec4 bv0 = data_b4[b_base + col / 4];
        const vec4 bv1 = data_b4[b_base + col / 4 + 1];
        const uint ib0 = col / QUANT_K, ib1 = (col + 4) / QUANT_K;
        const uint iqs0 = col % QUANT_K, iqs1 = (col + 4) % QUANT_K;
#endif
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const uint row = ib_first + i * (K / QUANT_K);
            vec4 v0 = dequantize4(row + ib0, iqs0, 0);
            vec4 v1 = dequantize4(row + ib1, iqs1, 0);
            // f32, f16 and bf16 have no block scale, and their get_dm returns 0.
            const vec2 dm = QUANT_K == 1 ? vec2(1.0, 0.0) : get_dm(row + ib0, 0);
            if (dm.y != 0) {
                v0 = v0 * dm.x + dm.y;
                v1 = v1 * dm.x + dm.y;
                acc[i] += dot(bv0, v0) + dot(bv1, v1);
            } else {
                acc[i] += (dot(bv0, v0) + dot(bv1, v1)) * dm.x;
            }
        }
    }
}

#endif

#if defined(DATA_A_NVFP4)
// With the work divided as in mul_mat_vec_nvfp4.comp: 4 lanes per block, and the 16 values of a sub-block per lane.
void rows_dot(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    const uint sub = lane % 4;
    const uint nb = K / QUANT_K;                    // blocks per row
    const uint bps = ROW_LANES / 4;                 // blocks per step
    [[unroll]] for (uint step = 0; step < (nb + bps - 1) / bps; ++step) {
        const uint bk = step * bps + lane / 4;
        if (nb % bps != 0 && bk >= nb) {
            continue;
        }
        const uint y = b_base + (bk * QUANT_K + sub * 16) / 4;
        vec2 b[8];
        [[unroll]] for (uint k = 0; k < 2; ++k) {
            nvfp4_set_b(b, k, data_b4[y + k], data_b4[y + k + 2]);
        }
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const uint ib = ib_first + i * nb + bk;
            vec2 v[8];
            [[unroll]] for (uint k = 0; k < 2; ++k) {
                nvfp4_unpack(v, k, data_a_packed32[ib].qs[sub*2 + k]);
            }
            acc[i] = fma(nvfp4_dot(b, v), ue4m3_to_fp32(data_a[ib].d[sub]), acc[i]);
        }
    }
}

#elif defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// q4_K and q5_K, with the work divided as in mul_mat_vec_q4_k.comp: 16 lanes per block and 16 values per lane. A step covers
// ROW_LANES / 16 blocks.
// q5_K has the same scales and low 4 bits as q4_K, plus a fifth bit per value in qh.
void rows_dot(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    const uint itid = lane % 16;
    const uint il = itid / 4;
    const uint ir = itid % 4;
    const uint v_im = il / 2;                       // 0: values 0..31 + 128.., 1: 64..95 + 192..
    const uint l0 = 4 * (2 * ir + il % 2);
    const uint q_offset = 32 * v_im + l0;
    const uint y_offset = 64 * v_im + l0;
    const uint nb = K / QUANT_K;                    // blocks per row
    const uint bps = ROW_LANES / 16;                // blocks per step
    [[unroll]] for (uint step = 0; step < (nb + bps - 1) / bps; ++step) {
        const uint bk = step * bps + lane / 16;
        if (nb % bps != 0 && bk >= nb) {
            continue;
        }
        const uint y = b_base + (bk * QUANT_K + y_offset) / 4;
        const vec4 by10 = data_b4[y];
        const vec4 by132 = data_b4[y + 8];
        const vec4 by20 = data_b4[y + 32];
        const vec4 by232 = data_b4[y + 40];
        const float s10 = by10.x + by10.y + by10.z + by10.w;
        const float s132 = by132.x + by132.y + by132.z + by132.w;
        const float s20 = by20.x + by20.y + by20.z + by20.w;
        const float s232 = by232.x + by232.y + by232.z + by232.w;
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const uint ib = ib_first + i * (K / QUANT_K) + bk;
            const vec2 dm = vec2(data_a[ib].dm);
            const uint scale0_u32 = data_a_packed16[ib].scales[v_im];
            const uint scale4_u32 = data_a_packed16[ib].scales[v_im + 2];
            const uint scale8_u32 = data_a_packed16[ib].scales[v_im + 4];
            const uint scale_0_4_l = (scale4_u32 << 16) | scale0_u32;
            const uint scale_0_4_h = (scale_0_4_l & 0xC0C0C0C0) >> 2;
            const vec4 sc0123 = vec4(unpack8(scale_0_4_l & 0x3F3F3F3F));
            const vec4 sc4567 = vec4(unpack8((((scale8_u32 << 12) | scale8_u32) & 0x0F0F0F0F) | scale_0_4_h));
            const uint qs0 = data_a_packed32[ib].qs[q_offset / 4];
            const uint qs64 = data_a_packed32[ib].qs[q_offset / 4 + 16];
#if defined(DATA_A_Q5_K)
            // Bit j of byte l of qh is the fifth bit of value l of the block's 32-value run j.
            // This lane's values are in runs 2 * v_im, 2 * v_im + 1, 2 * v_im + 4 and 2 * v_im + 5.
            const uint qh = data_a_packed32[ib].qh[l0 / 4] >> (2 * v_im);
            const uint h0 = (qh & 0x01010101) << 4;
            const uint h32 = (qh & 0x02020202) << 3;
            const uint h128 = qh & 0x10101010;
            const uint h160 = (qh & 0x20202020) >> 1;
#else
            const uint h0 = 0, h32 = 0, h128 = 0, h160 = 0;
#endif
            const float sx = dot(by10, vec4(unpack8((qs0 & 0x0F0F0F0F) | h0)));
            const float sy = dot(by132, vec4(unpack8(((qs0 >> 4) & 0x0F0F0F0F) | h32)));
            const float sz = dot(by20, vec4(unpack8((qs64 & 0x0F0F0F0F) | h128)));
            const float sw = dot(by232, vec4(unpack8(((qs64 >> 4) & 0x0F0F0F0F) | h160)));
            const float smin = s10 * sc0123.z + s132 * sc0123.w + s20 * sc4567.z + s232 * sc4567.w;
            acc[i] += dm.x * (sx * sc0123.x + sy * sc0123.y + sz * sc4567.x + sw * sc4567.y) - dm.y * smin;
        }
    }
}
#elif defined(DATA_A_Q6_K)
// q6_K, with the work divided as in mul_mat_vec_q6_k.comp: 16 lanes per block, and 16 values per lane in 4 groups of 4,
// 32 apart. A step covers ROW_LANES / 16 blocks.
void rows_dot(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    const uint nb = K / QUANT_K;                    // blocks per row
    const uint bps = ROW_LANES / 16;                // blocks per step
    const uint itid = lane % 16;
    const uint v_im = itid / 8;                     // 0: values 0..127, 1: 128..255
    const uint v_in = itid % 8;
    const uint l0 = 4 * v_in;
    const uint ql_offset = 64 * v_im + l0;
    const uint qh_offset = 32 * v_im + l0;
    const uint s_offset = 8 * v_im + v_in / 4;      // the group scales: bytes s_offset, +2, +4, +6
    const uint y_offset = 128 * v_im + l0;
    const int s_shift = int(8 * (s_offset % 2));
    [[unroll]] for (uint step = 0; step < (nb + bps - 1) / bps; ++step) {
        const uint bk = step * bps + lane / 16;
        if (nb % bps != 0 && bk >= nb) {
            continue;
        }
        const uint y = b_base + (bk * QUANT_K + y_offset) / 4;
        const vec4 by0 = data_b4[y];
        const vec4 by32 = data_b4[y + 8];
        const vec4 by64 = data_b4[y + 16];
        const vec4 by96 = data_b4[y + 24];
        [[unroll]] for (uint i = 0; i < ROWS; ++i) {
            const uint ib = ib_first + i * (K / QUANT_K) + bk;
            const uint ql0 = uint(data_a_packed16[ib].ql[ql_offset / 2]) | (uint(data_a_packed16[ib].ql[ql_offset / 2 + 1]) << 16);
            const uint ql32 = uint(data_a_packed16[ib].ql[ql_offset / 2 + 16]) | (uint(data_a_packed16[ib].ql[ql_offset / 2 + 17]) << 16);
            const uint qh = uint(data_a_packed16[ib].qh[qh_offset / 2]) | (uint(data_a_packed16[ib].qh[qh_offset / 2 + 1]) << 16);
            const vec4 q0 = vec4(unpack8((ql0 & 0x0F0F0F0F) | ((qh & 0x03030303) << 4))) - 32.0;
            const vec4 q1 = vec4(unpack8((ql32 & 0x0F0F0F0F) | ((qh & 0x0C0C0C0C) << 2))) - 32.0;
            const vec4 q2 = vec4(unpack8(((ql0 >> 4) & 0x0F0F0F0F) | (qh & 0x30303030))) - 32.0;
            const vec4 q3 = vec4(unpack8(((ql32 >> 4) & 0x0F0F0F0F) | ((qh & 0xC0C0C0C0) >> 2))) - 32.0;
            const float sc0 = float(bitfieldExtract(int(data_a_packed16[ib].scales[s_offset / 2]), s_shift, 8));
            const float sc1 = float(bitfieldExtract(int(data_a_packed16[ib].scales[s_offset / 2 + 1]), s_shift, 8));
            const float sc2 = float(bitfieldExtract(int(data_a_packed16[ib].scales[s_offset / 2 + 2]), s_shift, 8));
            const float sc3 = float(bitfieldExtract(int(data_a_packed16[ib].scales[s_offset / 2 + 3]), s_shift, 8));
            acc[i] += float(data_a[ib].d) * (dot(by0, q0) * sc0 + dot(by32, q1) * sc1 + dot(by64, q2) * sc2 + dot(by96, q3) * sc3);
        }
    }
}
#else
void rows_dot(const uint ib_first, const uint b_base, const uint lane, inout float acc[MAX_ROWS]) {
    rows_dot_generic(ib_first, b_base, lane, acc);
}
#endif

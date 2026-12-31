#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

// int8 dot MoE prefill GEMM over AoS iq4_xs experts (see ggml_cl_iq_moe_aos).
// Activations come from kernel_moe_reorder_quant_a_q8_1 (tokens grouped by expert
// into 32-token tiles, q8_1 per 32-block). The iq4_xs codes index a signed int8
// table, so each 32-block is 8 packed int8x4 words and the dot needs no
// zero-point term: acc += d * (ls - 32) * d_a * dot.

#define TILESIZE_M 64
#define TILESIZE_N 32
#define QK_K       256

typedef struct {
    half   d;
    ushort scales_h;
    uchar  scales_l[QK_K/64];
    uchar  qs[QK_K/2];
} block_iq4_xs;

// kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113} as bytes
#define KV_LO 0xF6EADDCFBFAD9881UL
#define KV_HI 0x7159453526190D01UL

inline uint kv_byte(uint n) {
    const ulong t = (n & 8u) ? KV_HI : KV_LO;
    return (uint)(t >> ((n & 7u) * 8u)) & 0xffu;
}

// 4 codes in the nibbles at bit offsets sh, sh+8, sh+16, sh+24 of u -> int8x4
inline uint kv_word(uint u, uint sh) {
    return  kv_byte((u >> sh) & 0xfu)
         | (kv_byte((u >> (sh +  8u)) & 0xfu) <<  8)
         | (kv_byte((u >> (sh + 16u)) & 0xfu) << 16)
         | (kv_byte((u >> (sh + 24u)) & 0xfu) << 24);
}

#define MOE_IQ4XS_DP4A_T(t) do {                                     \
        uint4 a0 = vload4(0, &sh_qa[t][0]);                          \
        uint4 a1 = vload4(0, &sh_qa[t][4]);                          \
        int raw = 0;                                                 \
        raw = dot_acc_sat_4x8packed_ss_int(qw[0], a0.s0, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[1], a0.s1, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[2], a0.s2, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[3], a0.s3, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[4], a1.s0, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[5], a1.s1, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[6], a1.s2, raw);       \
        raw = dot_acc_sat_4x8packed_ss_int(qw[7], a1.s3, raw);       \
        acc[t] += dl * (float)sh_d[t] * (float)raw;                  \
    } while (0)

__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemm_moe_iq4_xs_q8_1_dp4a(
        global char *                 src0,      // iq4_xs expert weights, AoS, [n_expert][ne01] rows of nb01 bytes
        ulong                         offset0,
        global uint *                 src1_qa,   // q8_1 activations: int8 quants (as uint, 4/elem)
        global half *                 src1_da,   // q8_1 per-block scale [tok_slot * ne00/32]
        global uint *                 src2,      // post-router (orig out positions)
        global ushort *               src2_emap, // tile -> expert id
        __write_only image1d_buffer_t dst,
        global int *                  total_tiles,
        uint                          ne00,
        uint                          ne01,
        ulong                         nb01,
        ulong                         nb02,
        int                           is_ragged  // 1: compute only real tokens per tile
) {
    const uint block_id_m = get_global_id(1); // m_tile
    const uint block_id_n = get_global_id(2); // n_tile

    if (block_id_n >= (uint)total_tiles[0]) {
        return;
    }

    const uint lid = get_local_id(0);          // 0..63, this WI's output row in the M-tile

    const ushort expert_id = src2_emap[block_id_n];
    const uint   row = block_id_m * TILESIZE_M;
    const uint   col = block_id_n * TILESIZE_N;

    const uint num_blocks = ne00 >> 5;
    const uint row_idx    = row + lid;
    const uint ne00_u     = ne00 >> 2;

    // tail lanes of a partial 64-row tile re-read the last row; their results are not stored
    const uint my_row = min(row_idx, ne01 - 1u);
    global block_iq4_xs * wrow = (global block_iq4_xs *)(src0 + offset0 + (ulong)expert_id*nb02 + (ulong)my_row*nb01);

    local uint sh_qa[TILESIZE_N][8];
    local half sh_d[TILESIZE_N];

    local uint sh_src2[TILESIZE_N];
    local int  sh_nreal;
    if (lid < TILESIZE_N) {
        sh_src2[lid] = src2[col + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int nr = TILESIZE_N;
        if (is_ragged) {
            nr = 0;
            for (int t = 0; t < TILESIZE_N; ++t) {
                if (sh_src2[t] != 0xFFFFFFFFu) ++nr;
            }
        }
        sh_nreal = nr;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_real = sh_nreal;

    float acc[TILESIZE_N];
    #pragma unroll
    for (int t = 0; t < TILESIZE_N; ++t) acc[t] = 0.0f;

    for (uint step = 0; step < ne00; step += 32) {
        const uint sub = step >> 5;
        global block_iq4_xs * xb = wrow + (step >> 8);
        const uint it = sub & 7u;

        const int   ls = ((xb->scales_l[it >> 1] >> (4u*(it & 1u))) & 0xf) | (((xb->scales_h >> (2u*it)) & 3) << 4);
        const float dl = (float)xb->d * (float)(ls - 32);

        // 16 code bytes: element j in the low nibble of byte j, element j+16 in its high nibble
        const uint4 q = vload4(0, (global uint *)(xb->qs + 16u*it));
        uint qw[8];
        qw[0] = kv_word(q.s0, 0); qw[1] = kv_word(q.s1, 0);
        qw[2] = kv_word(q.s2, 0); qw[3] = kv_word(q.s3, 0);
        qw[4] = kv_word(q.s0, 4); qw[5] = kv_word(q.s1, 4);
        qw[6] = kv_word(q.s2, 4); qw[7] = kv_word(q.s3, 4);

        const uint vlim = (uint)n_real * 2;
        for (uint idx = lid; idx < vlim; idx += 64) {
            const uint t = idx >> 1;
            const uint h = (idx & 1) << 2;
            uint4 v = vload4(0, &src1_qa[(col + t) * ne00_u + (step >> 2) + h]);
            vstore4(v, 0, &sh_qa[t][h]);
        }
        if (lid < (uint)n_real) {
            sh_d[lid] = src1_da[(col + lid) * num_blocks + sub];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (n_real == TILESIZE_N) {
            #pragma unroll
            for (int t = 0; t < TILESIZE_N; ++t) { MOE_IQ4XS_DP4A_T(t); }
        } else {
            #pragma unroll 4
            for (int t = 0; t < n_real; ++t) { MOE_IQ4XS_DP4A_T(t); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // every lane reaches the barriers; only the stores are guarded
    const bool store = row_idx < ne01;
    local uint out_idx[TILESIZE_N];
    if (lid < TILESIZE_N) {
        uint idx = sh_src2[lid];
        if (idx == 0xFFFFFFFF) {
            idx = sh_src2[0];
        }
        out_idx[lid] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (n_real == TILESIZE_N) {
        // padded slots duplicate slot 0's index: write slot 0 last
        if (store) {
            #pragma unroll
            for (int t = 1; t < TILESIZE_N; ++t) {
                write_imagef(dst, out_idx[t] + row_idx, acc[t]);
            }
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (store) {
            write_imagef(dst, out_idx[0] + row_idx, acc[0]);
        }
    } else if (store) {
        for (int t = 0; t < n_real; ++t) {
            write_imagef(dst, out_idx[t] + row_idx, acc[t]);
        }
    }
}

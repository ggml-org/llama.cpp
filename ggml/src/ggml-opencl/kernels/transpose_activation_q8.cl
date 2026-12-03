#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#define tile_size 32

kernel void kernel_transpose_activation_q8(
        __global uint * src1_qa,
        __global uint * src1_qa_trans,
        __global half * src1_sa,
        __global float * src1_sa_trans,
        __global const int * total_tiles,
        uint  K
) {
    uint row_in_tile = get_global_id(0);
    uint blk_k = get_group_id(1);
    uint col_in_tile = get_local_id(1);
    uint tile_n = get_global_id(2);

    if (blk_k >= (K / tile_size) || tile_n >= (uint)total_tiles[0]) {
        return;
    }

    uint src_idx = (tile_n * tile_size + row_in_tile) * K / 4 + blk_k * 8 + col_in_tile;
    uint dst_idx = tile_n * tile_size * K / 4 + (blk_k * 8 + col_in_tile) * tile_size + row_in_tile;

    src1_qa_trans[dst_idx] = src1_qa[src_idx];

    if (col_in_tile == 0) {
        src_idx = (tile_n * tile_size + row_in_tile) * K / 32 + blk_k;
        dst_idx = tile_n * tile_size * K / 32 + blk_k * tile_size + row_in_tile;

        src1_sa_trans[dst_idx] = (float)(src1_sa[src_idx]);
    }

}
// Transpose + permute q8_1 activations for the ldck dp4a MoE GEMMs, which use the nibbles of A as they are.
// With perm, word w of a 32-block column holds k = 8 * (w & 3) + 2 * i + (w >> 2), i = 0..3 (byte i), so w < 4 matches
// (q & 0x0F0F0F0F) and w >= 4 matches ((q >> 4) & 0x0F0F0F0F). Without perm word w holds k = 4w..4w+3.
// Also folds the sum of b into init words, so that init + sum(q * b) reinterpreted as float is
// 12582912 + sum((q - bias) * b):
//   ninit 0: no init words
//   ninit 1: init = 0x4B400000 - bias * sum(b over k 0..31)
//   ninit 3: one float word, sum(b over k 0..31) (additive min term of q4_1)
//   ninit 2: init0 / init1 = 0x4B400000 - bias * sum(b over k 0..15 / 16..31), padded to 4 x 32 words so that
//            the ldc.k source offsets stay aligned to their size
// Layout out: qa_trans [tile][blk][8 words][32 cols], da_init_trans [tile][blk][32 d_b floats][ninit x 32 init ints].
kernel void kernel_transpose_activation_q8_init(
        __global const uchar * src1_qa,
        __global uint *        src1_qa_trans,
        __global const half *  src1_da,
        __global uint *        src1_da_init_trans,
        __global const int *   total_tiles,
        uint  K,
        uint  bias,      // A is unsigned with this bias
        uint  perm,      // 1: permute for the nibbles of A, 0: keep the k order
        uint  ninit      // number of init words per column, see above
) {
    const uint  row_in_tile = get_global_id(0);
    const uint  blk_k       = get_global_id(1);
    const ulong tile_n      = get_global_id(2);
    const uint  nb          = K / tile_size;

    if (blk_k >= nb || tile_n >= (ulong)total_tiles[0]) {
        return;
    }

    const ulong tok = tile_n * tile_size + row_in_tile;
    __global const uint4 * s4 = (__global const uint4 *)(src1_qa + tok * K + (ulong)blk_k * tile_size);
    const uint4 va = s4[0];
    const uint4 vb = s4[1];
    const uint  v[8] = { va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w };

    int sum0 = 0;
    int sum1 = 0;
    #pragma unroll
    for (uint w = 0; w < 4; w++) {
        const char4 c0 = as_char4(v[w]);
        const char4 c1 = as_char4(v[w + 4]);
        sum0 += (int)c0.x + (int)c0.y + (int)c0.z + (int)c0.w;
        sum1 += (int)c1.x + (int)c1.y + (int)c1.z + (int)c1.w;
    }

    __global uint * dq = src1_qa_trans + tile_n * tile_size * (K / 4) + (ulong)blk_k * 8 * tile_size + row_in_tile;
    if (perm) {
        // word w: bytes 8 * (w & 3) + 2 * i + (w >> 2), taken from words 2 * (w & 3) + (i >> 1)
        #pragma unroll
        for (uint w = 0; w < 8; w++) {
            const uint sh = 8 * (w >> 2);   // odd k: byte 1 / 3 of the word
            const uint a  = v[2 * (w & 3)];
            const uint b  = v[2 * (w & 3) + 1];
            dq[w * tile_size] = ((a >> sh) & 0xFFu) | (((a >> (sh + 16)) & 0xFFu) << 8) | (((b >> sh) & 0xFFu) << 16) | (((b >> (sh + 16)) & 0xFFu) << 24);
        }
    } else {
        #pragma unroll
        for (uint w = 0; w < 8; w++) {
            dq[w * tile_size] = v[w];
        }
    }

    __global uint * dd = src1_da_init_trans + (tile_n * nb + blk_k) * (ninit == 2 ? 4 : ninit == 3 ? 2 : 1 + ninit) * tile_size + row_in_tile;
    dd[0] = as_uint((float)(src1_da[tok * nb + blk_k]));
    if (ninit == 1) {
        dd[tile_size] = (uint)(0x4B400000 - (int)bias * (sum0 + sum1));
    } else if (ninit == 3) {
        dd[tile_size] = as_uint((float)(sum0 + sum1));
    } else if (ninit == 2) {
        dd[tile_size]     = (uint)(0x4B400000 - (int)bias * sum0);
        dd[2 * tile_size] = (uint)(0x4B400000 - (int)bias * sum1);
    }
}

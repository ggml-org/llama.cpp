#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Pack B f32 [N][K] into f16 64x16 tiles (column-major, ld 16) at (tn * (K/16) + ks) * 1024.
// Columns >= N are zero. A workgroup (64, 4) packs 64 columns x 64 k.
#define PACK_LDS (64 + 8)

kernel void kernel_pack_b_f16_coopmat(
        global const char * src1,
        ulong               offset1,
        global half       * dst,
        int                 K,
        int                 N
) {
    local half tile[64 * PACK_LDS];

    const int l  = get_local_id(1) * 64 + get_local_id(0);
    const int tn = get_group_id(0);
    const int kt = get_group_id(1);
    const int k0 = kt * 64;

    global const float * src = (global const float *)(src1 + offset1);

    for (int j = 0; j < 4; j++) {
        const int f = j * 256 + l;
        const int r = f >> 4;
        const int c = (f & 15) * 4;
        const int n = tn * 64 + r;
        float4 v = (float4)(0.0f);
        if (n < N && k0 + c < K) {
            v = vload4(0, src + (ulong)n * K + k0 + c);
        }
        vstore_half4(v, 0, tile + r * PACK_LDS + c);
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    global half * out = dst + ((ulong)tn * (K / 16) + kt * 4) * 1024;
    for (int j = 0; j < 2; j++) {
        const int q  = j * 256 + l;
        const int ks = q >> 7;
        const int n  = (q >> 1) & 63;
        const int h  = q & 1;
        if (kt * 4 + ks < K / 16) {
            half8 v = vload8(0, tile + n * PACK_LDS + ks * 16 + h * 8);
            vstore8(v, 0, out + q * 8);
        }
    }
}

// A flat q8_0 weight (quants [M][K], scales [M][K/32]) rewritten into the transposed layout
// the q8_0 coopmat GEMM reads, with rows padded to Mp (a multiple of 64). K % 256 == 0.
kernel void kernel_q8_0_flat_to_ns_pad(
        global const uint * q,
        global       uint * qo,
        int                 K,
        int                 M,
        int                 Mp
) {
    local uint t[64][65];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int m0 = get_group_id(0) * 64;
    const int k0 = get_group_id(1) * 64;
    const int K4 = K / 4;

    for (int r = ly; r < 64; r += 4) {
        const int m = m0 + r;
        t[r][lx] = m < M ? q[(ulong)m * K4 + k0 + lx] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int c = ly; c < 64; c += 4) {
        qo[(ulong)(k0 + c) * Mp + m0 + lx] = t[lx][c];
    }
}

kernel void kernel_q8_0_flat_to_ns_pad_d(
        global const half * d,
        global       half * dout,
        int                 K,
        int                 M,
        int                 Mp
) {
    const int m  = get_global_id(0);
    const int b  = get_global_id(1);
    const int KB = K / 32;
    if (m >= Mp || b >= KB) {
        return;
    }
    dout[(ulong)b * Mp + m] = m < M ? d[(ulong)m * KB + b] : (half)0;
}

// dst [N][M] (at offsetd bytes) = src [N][Mp] minus the padded rows.
kernel void kernel_copy_rows_unpad_f32(
        global const float * src,
        global       char  * dst,
        ulong                offsetd,
        int                  M,
        int                  Mp,
        int                  N
) {
    const int m = get_global_id(0);
    const int n = get_global_id(1);
    if (m >= M || n >= N) {
        return;
    }
    ((global float *)(dst + offsetd))[(ulong)n * M + m] = src[(ulong)n * Mp + m];
}

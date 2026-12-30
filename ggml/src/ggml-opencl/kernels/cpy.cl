#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// cpy
//------------------------------------------------------------------------------

// Unflatten dst index once per work item and advance with carry to avoid
// per-element 64-bit div/mod. Use 32-bit division when the index fits
static inline uint4 cpy_dst_idx(ulong n, uint ne0, uint ne1, uint ne2) {
    if (n <= 0xFFFFFFFFul) {
        const uint m  = (uint)n;
        const uint q0 = m / ne0;
        const uint q1 = q0 / ne1;
        const uint q2 = q1 / ne2;
        return (uint4)(m - q0*ne0, q0 - q1*ne1, q1 - q2*ne2, q2);
    }
    const ulong q0 = n / ne0;
    const ulong q1 = q0 / ne1;
    const ulong q2 = q1 / ne2;
    return (uint4)((uint)(n - q0*ne0), (uint)(q0 - q1*ne1), (uint)(q1 - q2*ne2), (uint)q2);
}

static inline void cpy_dst_next(private uint4 * i, uint step, uint ne0, uint ne1, uint ne2) {
    uint c = i->s0 + step;
    if (c < ne0) { i->s0 = c; return; }
    uint q = c / ne0; i->s0 = c - q*ne0;
    c = i->s1 + q;
    if (c < ne1) { i->s1 = c; return; }
    q = c / ne1; i->s1 = c - q*ne1;
    c = i->s2 + q;
    if (c < ne2) { i->s2 = c; return; }
    q = c / ne2; i->s2 = c - q*ne2;
    i->s3 += q;
}

static inline ulong cpy_dst_off(uint4 i, ulong nb0, ulong nb1, ulong nb2, ulong nb3) {
    return (ulong)i.s0*nb0 + (ulong)i.s1*nb1 + (ulong)i.s2*nb2 + (ulong)i.s3*nb3;
}

kernel void kernel_cpy_f16_f16(
        global half * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    uint4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f16_f32(
        global half * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {

    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    uint4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f32_f16(
        global float * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    uint4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

kernel void kernel_cpy_f32_f32(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    uint4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

#ifndef GGML_CL_NO_CPY_PACK
kernel void kernel_cpy_f32_f32_pack(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int lsz = get_local_size(0);
    int tpr = min(ne00, lsz);          // threads per row
    int rpw = lsz / tpr;               // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne01*ne02*ne03;
    if (row >= nrows) {
        return;
    }

    int i01 = row % ne01;
    int t   = row / ne01;
    int i02 = t % ne02;
    int i03 = t / ne02;

    uint4 di = cpy_dst_idx((ulong)row * ne00 + lane, ne0, ne1, ne2);
    for (int i00 = lane; i00 < ne00; i00 += tpr) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, tpr, ne0, ne1, ne2);
    }
}
#endif // GGML_CL_NO_CPY_PACK

kernel void kernel_cpy_i32_i32(
        global int * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global int*)((global char*)src0 + offset0);
    dst = (global int*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    uint4 di = cpy_dst_idx((((ulong)i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (int i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const int * src = (global int *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global int * out = (global int *)((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = src[0];
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

// Contiguous f32 copy, one work item per float4 over the whole tensor. The kernels above map
// one workgroup to each row, which leaves a tensor with few long rows on a single compute unit.
// vload4/vstore4 rather than a float4 cast: these buffers carry an arbitrary 4-byte view offset.
kernel void kernel_cpy_f32_f32_flat(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        ulong ne,
        ulong n4
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst  = (global float*)((global char*)dst  + offsetd);

    const ulong i = get_global_id(0);

    if (i < n4) {
        vstore4(vload4(i, src0), i, dst);
    } else if (i == n4) {
        for (ulong t = n4 * 4; t < ne; ++t) {
            dst[t] = src0[t];
        }
    }
}

kernel void kernel_cpy_i32_f32(
        global int * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global int *) ((global char *) src0 + offset0);
    dst  = (global float *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    uint4 di = cpy_dst_idx(((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (ulong i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const int * src = (global const int *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global float * out = (global float *) ((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = convert_float(src[0]);
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}


kernel void kernel_cpy_f32_i32(
        global float * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    src0 = (global float *) ((global char *) src0 + offset0);
    dst  = (global int *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    uint4 di = cpy_dst_idx(((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0), ne0, ne1, ne2);
    for (ulong i00 = get_local_id(0); i00 < ne00; i00 += get_local_size(0)) {
        global const float * src = (global const float *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global int * out = (global int *) ((global char *) dst + cpy_dst_off(di, nb0, nb1, nb2, nb3));
        out[0] = convert_int_rtz(src[0]);
        cpy_dst_next(&di, get_local_size(0), ne0, ne1, ne2);
    }
}

// f32 -> q8_0/q4_0 with the same rounding as set_rows.cl. One work item per block of 32; source block n is dst block n (both contiguous, see supports_op).
// d and qs have separate pointers and strides, so the same kernel writes the AoS layout and the SoA layout made by set_tensor.
#define QK8_0 32
#define QK4_0 32

static inline void cpy_quantize_q8_0_block(global const float * x, global char * qs, global half * d_out) {
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; j++) {
        amax = fmax(amax, fabs(x[j]));
    }

    const float d  = amax / 127.0f;
    const float id = (d != 0.0f) ? 127.0f / amax : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK8_0; j++) {
        qs[j] = (char)((int)round(x[j] * id));
    }
}

static inline void cpy_quantize_q4_0_block(global const float * x, global uchar * qs, global half * d_out) {
    float max  = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < QK4_0; j++) {
        const float v = x[j];
        const float a = fabs(v);
        if (a > amax) {
            amax = a;
            max  = v;
        }
    }

    const float d  = max / -8.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK4_0/2; j++) {
        const int i0 = clamp((int)(x[j]           * id + 8.5f), 0, 15);
        const int i1 = clamp((int)(x[j + QK4_0/2] * id + 8.5f), 0, 15);
        qs[j] = (uchar)i0 | ((uchar)i1 << 4);
    }
}

kernel void kernel_cpy_f32_q8_0(
        global float * src0,
        ulong offset0,
        global char * dst_q,
        ulong offset_q,
        global char * dst_d,
        ulong offset_d,
        ulong q_stride,
        ulong d_stride,
        ulong blk_off,
        int ne00,
        int ne01,
        int ne02,
        ulong nb01,
        ulong nb02,
        ulong nb03
) {
    src0  = (global float *) ((global char *) src0 + offset0);
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int   nblk = ne00 / QK8_0;
    const ulong blk0 = blk_off + ((i03 * ne02 + i02) * ne01 + i01) * nblk;

    global const float * src_row = (global const float *) ((global char *) src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ib = get_local_id(0); ib < nblk; ib += get_local_size(0)) {
        const ulong b = blk0 + ib;
        cpy_quantize_q8_0_block(src_row + ib*QK8_0, dst_q + b*q_stride, (global half *) (dst_d + b*d_stride));
    }
}

kernel void kernel_cpy_f32_q4_0(
        global float * src0,
        ulong offset0,
        global uchar * dst_q,
        ulong offset_q,
        global uchar * dst_d,
        ulong offset_d,
        ulong q_stride,
        ulong d_stride,
        ulong blk_off,
        int ne00,
        int ne01,
        int ne02,
        ulong nb01,
        ulong nb02,
        ulong nb03
) {
    src0  = (global float *) ((global char *) src0 + offset0);
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int   nblk = ne00 / QK4_0;
    const ulong blk0 = blk_off + ((i03 * ne02 + i02) * ne01 + i01) * nblk;

    global const float * src_row = (global const float *) ((global char *) src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ib = get_local_id(0); ib < nblk; ib += get_local_size(0)) {
        const ulong b = blk0 + ib;
        cpy_quantize_q4_0_block(src_row + ib*QK4_0, dst_q + b*q_stride, (global half *) (dst_d + b*d_stride));
    }
}

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// relu
//------------------------------------------------------------------------------
kernel void kernel_relu(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    dst[get_global_id(0)] = fmax(0.0f, src0[get_global_id(0)]);
}

kernel void kernel_leaky_relu(
        global const uchar * src0,
        ulong offset0,
        global uchar * dst,
        ulong offsetd,
        float negative_slope
) {
    global const float * src = (global const float *)(src0 + offset0);
    global float * out = (global float *)(dst + offsetd);
    const size_t i = get_global_id(0);
    const float x = src[i];
    out[i] = (x > 0.0f ? x : 0.0f) + negative_slope * (x < 0.0f ? x : 0.0f);
}

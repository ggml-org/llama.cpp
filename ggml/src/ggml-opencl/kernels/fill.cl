#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// fill
//------------------------------------------------------------------------------
__kernel void kernel_fill_f32(
        __global float *dst,
        ulong offsetd,
        float v,
        ulong n
) {
    dst = (global float*)((global char*)dst + offsetd);
    if(get_global_id(0) < n){
        dst[get_global_id(0)] = v;
    }
}

__kernel void kernel_fill_f16(
        __global half * dst,
        ulong offsetd,
        float v,
        ulong n
) {
    dst = (__global half *) ((__global char *) dst + offsetd);
    const size_t i = get_global_id(0);
    if (i < n) {
        vstore_half_rte(v, i, dst);
    }
}

#ifndef POOL_2D_SUBGROUP_SIZE
kernel void kernel_pool_2d_f32(
        global const uchar * src, ulong src_offset,
        global       uchar * dst, ulong dst_offset,
        long src_w, long src_h, ulong dst_w,
        int k0, int k1, int s0, int s1, int p0, int p1, int is_avg) {
    const size_t ox = get_global_id(0);
    if (ox >= dst_w) {
        return;
    }
    const long oy = get_global_id(1);
    const size_t plane = get_global_id(2);
    const size_t dst_h = get_global_size(1);

    global const float * in = (global const float *) (src + src_offset) + plane * src_w * src_h;
    global       float * out = (global float *) (dst + dst_offset);

    const long ix = (long) ox * s0 - p0;
    const long iy = oy * s1 - p1;
    const long x0 = max(0L, ix);
    const long y0 = max(0L, iy);
    const long x1 = min(src_w, ix + k0);
    const long y1 = min(src_h, iy + k1);

    float value = is_avg ? 0.0f : -FLT_MAX;
    if (x0 < x1 && y0 < y1) {
        // The clipped window is no larger than k0 by k1.
        const int nx = x1 - x0;
        const int ny = y1 - y0;
        for (int y = 0; y < ny; ++y) {
            global const float * row = in + (y0 + y) * src_w + x0;
            for (int x = 0; x < nx; ++x) {
                const float sample = row[x];
                value = is_avg ? value + sample : (sample < value ? value : sample);
            }
        }
    }

    // AVG counts the full window, including padding.
    out[(plane * dst_h + oy) * dst_w + ox] = is_avg ? value / ((long) k0 * k1) : value;
}
#else

#if defined(cl_intel_subgroups)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#if POOL_2D_SUBGROUP_SIZE == 32 && defined(cl_intel_required_subgroup_size)
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
__attribute__((intel_reqd_sub_group_size(32)))
#elif POOL_2D_SUBGROUP_SIZE == 64 && defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
__attribute__((qcom_reqd_sub_group_size("half")))
#else
#error unsupported POOL_2D subgroup size
#endif
kernel void kernel_pool_2d_max_128_f32(
        global const uchar * src, ulong src_offset,
        global       uchar * dst, ulong dst_offset,
        long src_w, long src_h, ulong dst_w) {
    const size_t ox = get_group_id(0);
    const size_t oy = get_group_id(1);
    const size_t plane = get_group_id(2);
    // Only one subgroup owns the output, even if the device uses fewer lanes than requested.
    if (get_sub_group_id() != 0) {
        return;
    }
    const int lane = get_sub_group_local_id();
    const int subgroup_size = get_sub_group_size();

    global const float * in = (global const float *) (src + src_offset) + (plane * src_h + oy) * src_w + ox * 128;
    global float * out = (global float *) (dst + dst_offset);

    float value = -FLT_MAX;
    int has_nan = 0;
    for (int x = lane; x < 128; x += subgroup_size) {
        const float sample = in[x];
        has_nan |= isnan(sample);
        value = fmax(value, sample);
    }
    value = sub_group_reduce_max(value);
    has_nan = sub_group_reduce_max(has_nan);

    if (lane == 0) {
        if (has_nan || value == 0.0f) {
            // Match scalar reduction order for NaN and signed zero.
            value = -FLT_MAX;
            for (int x = 0; x < 128; ++x) {
                const float sample = in[x];
                value = sample < value ? value : sample;
            }
        }
        out[(plane * src_h + oy) * dst_w + ox] = value;
    }
}

#endif

kernel void kernel_pool_2d_f32(
        global const uchar * src, ulong src_offset,
        global       uchar * dst, ulong dst_offset,
        long src_w, long src_h,
        int k0, int k1, int s0, int s1, int p0, int p1, int is_avg) {
    const long ox = get_global_id(0);
    const long oy = get_global_id(1);
    const size_t plane = get_global_id(2);
    const size_t dst_w = get_global_size(0);
    const size_t dst_h = get_global_size(1);

    global const float * in = (global const float *) (src + src_offset) + plane * src_w * src_h;
    global       float * out = (global float *) (dst + dst_offset);

    const long ix = ox * s0 - p0;
    const long iy = oy * s1 - p1;
    const long x0 = max(0L, ix);
    const long y0 = max(0L, iy);
    const long x1 = min(src_w, ix + k0);
    const long y1 = min(src_h, iy + k1);

    float value = is_avg ? 0.0f : -FLT_MAX;
    for (long y = y0; y < y1; ++y) {
        for (long x = x0; x < x1; ++x) {
            const float sample = in[y * src_w + x];
            value = is_avg ? value + sample : (sample < value ? value : sample);
        }
    }

    // AVG counts the full window, including padding.
    out[(plane * dst_h + oy) * dst_w + ox] = is_avg ? value / ((long) k0 * k1) : value;
}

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

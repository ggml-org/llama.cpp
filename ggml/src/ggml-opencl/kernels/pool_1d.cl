kernel void kernel_pool_1d_f32(
        global const uchar * src, ulong src_offset,
        global       uchar * dst, ulong dst_offset,
        long src_w, int k0, int s0, int p0, int is_avg) {
    const size_t ox = get_global_id(0);
    const size_t row = get_global_id(1);
    const size_t dst_w = get_global_size(0);

    global const float * in = (global const float *) (src + src_offset) + row * src_w;
    global       float * out = (global float *) (dst + dst_offset);

    const long ix = (long) ox * s0 - p0;
    const long x0 = max(0L, ix);
    const long x1 = min(src_w, ix + k0);

    float value = is_avg ? 0.0f : -FLT_MAX;
    for (long x = x0; x < x1; ++x) {
        const float sample = in[x];
        value = is_avg ? value + sample : (sample < value ? value : sample);
    }

    // Unlike POOL_2D, AVG excludes padding.
    out[row * dst_w + ox] = is_avg && x1 > x0 ? value / (x1 - x0) : value;
}

#define POOL_1D_MAX_NTH 64

kernel void kernel_pool_1d_max_f32(
        global const uchar * src, ulong src_offset,
        global       uchar * dst, ulong dst_offset,
        long src_w, int k0, int s0, int p0) {
    const uint lid = get_local_id(0);
    const size_t ox = get_group_id(0);
    const size_t row = get_global_id(1);
    const size_t dst_w = get_num_groups(0);

    global const float * in = (global const float *) (src + src_offset) + row * src_w;
    global       float * out = (global float *) (dst + dst_offset);
    const long ix = (long) ox * s0 - p0;
    const long x0 = max(0L, ix);
    const long x1 = min(src_w, ix + k0);

    local float values[POOL_1D_MAX_NTH];
    local long indices[POOL_1D_MAX_NTH];
    local int has_nan[POOL_1D_MAX_NTH];

    float value = -FLT_MAX;
    long index = -1;
    int nan_seen = 0;
    for (long x = x0 + lid; x < x1; x += POOL_1D_MAX_NTH) {
        const float sample = in[x];
        nan_seen |= isnan(sample);
        if (sample > value || (sample == value && x > index)) {
            value = sample;
            index = x;
        }
    }
    values[lid] = value;
    indices[lid] = index;
    has_nan[lid] = nan_seen;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint step = POOL_1D_MAX_NTH / 2; step > 0; step /= 2) {
        if (lid < step) {
            const float rhs = values[lid + step];
            const long rhs_index = indices[lid + step];
            // CPU MAX picks the later value on equal inputs, including signed zero.
            if (rhs > values[lid] || (rhs == values[lid] && rhs_index > indices[lid])) {
                values[lid] = rhs;
                indices[lid] = rhs_index;
            }
            has_nan[lid] |= has_nan[lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        value = values[0];
        if (has_nan[0]) {
            // NaN makes the CPU comparison order-dependent. Reproduce it exactly.
            value = -FLT_MAX;
            for (long x = x0; x < x1; ++x) {
                const float sample = in[x];
                value = sample < value ? value : sample;
            }
        }
        out[row * dst_w + ox] = value;
    }
}

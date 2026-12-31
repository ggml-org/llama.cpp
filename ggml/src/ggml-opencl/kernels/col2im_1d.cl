#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Gather overlapping columns into a single output sample, without atomics.
#define COL2IM_1D_KERNEL(NAME, TYPE, STORE)                                             \
kernel void kernel_col2im_1d_##NAME(                                                     \
        global const uchar * src, ulong src_offset,                                     \
        global       uchar * dst, ulong dst_offset,                                     \
        long t_in, long t_out, long k_oc, long k, int stride, int pad) {                 \
    global const TYPE * col = (global const TYPE *)(src + src_offset);                  \
    global       TYPE * out = (global       TYPE *)(dst + dst_offset);                  \
    const long t = get_global_id(0);                                                     \
    const long oc = get_global_id(1);                                                    \
    const long pos = t + pad;                                                            \
    const long first = max(0L, (pos - k + stride) / stride);                             \
    const long last = min(t_in - 1, pos / stride);                                       \
    float sum = 0.0f;                                                                   \
    for (long i = first; i <= last; ++i) {                                               \
        sum += (float) col[i*k_oc + oc*k + pos - i*stride];                             \
    }                                                                                   \
    out[oc*t_out + t] = STORE(sum);                                                      \
}

COL2IM_1D_KERNEL(f32, float, convert_float)
COL2IM_1D_KERNEL(f16, half, convert_half_rte)

#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_op_ssm_conv_tree(ggml_backend_cuda_context & ctx, const ggml_tensor * history, const ggml_tensor * indices,
                                const ggml_tensor * weights, const ggml_tensor * bias, ggml_tensor * dst);
#endif

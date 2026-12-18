#include "common-context.cuh"
#include "conv-transpose-1d.cuh"
#include "convert.cuh"

template <typename kernel_t>
static __global__ void conv_transpose_1d_kernel(
        const int s0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2, const int src0_ne3,
        const int src1_ne0, const int src1_ne1, const int src1_ne2, const int src1_ne3,
        const int dst_ne0, const int dst_ne1, const int dst_ne2, const int dst_ne3,
        const kernel_t * src0, const float * src1, float * dst) {
    int global_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_index >= output_size) {
        return;
    }

    int out_t = global_index % dst_ne0;
    int out_ch = (global_index / dst_ne0) % dst_ne1;
    int plane = global_index / (dst_ne0 * dst_ne1);

    const int input_t_first = out_t < src0_ne0 ? 0 : (out_t - src0_ne0) / s0 + 1;
    const int input_t_last = min(out_t / s0, src1_ne0 - 1);
    float accumulator = 0;

    for (int c = 0; c < src0_ne2; c++) {
        int kernel_offset = src0_ne0 * (out_ch + src0_ne1 * c);
        int input_offset = src1_ne0 * (c + src1_ne1 * plane);

        for (int input_t = input_t_last; input_t >= input_t_first; --input_t) {
            const int k = out_t - input_t * s0;
            accumulator += ggml_cuda_cast<float>(src0[kernel_offset + k]) * src1[input_offset + input_t];
        }
    }
    dst[global_index] = accumulator;
    GGML_UNUSED_VARS(src0_ne3, src1_ne2, src1_ne3, dst_ne2, dst_ne3);
}

template <typename kernel_t>
static void conv_transpose_1d_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream) {
    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int64_t output_size = ggml_nelements(dst);
    const int num_blocks = (output_size + CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE - 1) / CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE;

    conv_transpose_1d_kernel<<<num_blocks, CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE, 0, stream>>>(
        s0, output_size,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        (const kernel_t *) src0->data, (const float *) src1->data, (float *) dst->data);
}

void ggml_cuda_op_conv_transpose_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_get_op_params_i32(dst, 0) > 0);

    if (src0->type == GGML_TYPE_F16) {
        conv_transpose_1d_cuda<half>(src0, src1, dst, ctx.stream());
    } else {
        conv_transpose_1d_cuda<float>(src0, src1, dst, ctx.stream());
    }
}

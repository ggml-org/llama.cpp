#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

template <bool relu_sqr>
static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    float v = tanhf(scale * x[i]) * softcap;
    if constexpr (relu_sqr) {
        v = fmaxf(v, 0.0f);
        v = v * v;
    }
    dst[i] = v;
}

template <bool relu_sqr>
static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int64_t k, cudaStream_t stream) {
    if (k == 0) {
        return;
    }
    const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= ((int64_t) 1 << 31) - 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((unsigned int) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32<relu_sqr>, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda<false>(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * scale1, const ggml_tensor * scale2) {
    const ggml_tensor * src0 = scale1->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const float scale   = ggml_get_op_params_f32(scale1, 0);
    const float softcap = ggml_get_op_params_f32(scale2, 0);

    softcap_f32_cuda<true>(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

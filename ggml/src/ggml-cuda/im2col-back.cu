#include "common-context.cuh"
#include "im2col-back.cuh"

// im2col_back: gradient of [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
// Each thread computes one input-gradient element by accumulating all kernel
// positions that mapped to it during the forward pass.
template <bool is_2D>
static __global__ void im2col_back_kernel(
        const float * grad, float * dst,
        int64_t IC, int64_t IW, int64_t IH, int64_t OH, int64_t OW, int64_t KW, int64_t KH,
        int64_t N, int64_t IC_KH_KW,
        int s0, int s1, int p0, int p1, int d0, int d1) {
    const int64_t total = N * IC * IH * IW;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t iiw = idx % IW;
        const int64_t rem_w = idx / IW;
        const int64_t iih = is_2D ? rem_w % IH : 0;
        const int64_t rem_h = is_2D ? rem_w / IH : rem_w;
        const int64_t iic = rem_h % IC;
        const int64_t in  = rem_h / IC;

        float sum = 0.0f;
        for (int64_t ikh = 0; ikh < (is_2D ? KH : 1); ikh++) {
            for (int64_t ikw = 0; ikw < KW; ikw++) {
                // Forward: iiw_out = iiw_in * s0 + ikw * d0 - p0, so a source input
                // position contributes only when the inverse lands on integer output.
                const int64_t tmpw = iiw + p0 - ikw * d0;
                if (tmpw % s0 != 0) {
                    continue;
                }
                const int64_t iow = tmpw / s0;

                int64_t ioh = 0;
                if (is_2D) {
                    const int64_t tmph = iih + p1 - ikh * d1;
                    if (tmph % s1 != 0) {
                        continue;
                    }
                    ioh = tmph / s1;
                }

                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                    continue;
                }

                const int64_t offset_grad = ((in * OH + ioh) * OW + iow) * IC_KH_KW + iic * (is_2D ? KH * KW : KW) + ikh * KW + ikw;
                sum += grad[offset_grad];
            }
        }
        dst[idx] = sum;
    }
}

static void im2col_back_cuda(const float * grad, float * dst,
        int64_t IW, int64_t IH, int64_t OW, int64_t OH, int64_t KW, int64_t KH, int64_t IC, int64_t N,
        int s0, int s1, int p0, int p1, int d0, int d1, bool is_2D, cudaStream_t stream) {
    const int64_t total = N * IC * IH * IW;
    const int64_t IC_KH_KW = IC * (is_2D ? KH * KW : KW);
    const int n_threads = CUDA_IM2COL_BACK_BLOCK_SIZE;
    const int n_blocks = MIN((total + n_threads - 1) / n_threads, 65535);

    if (is_2D) {
        im2col_back_kernel<true><<<n_blocks, n_threads, 0, stream>>>(
            grad, dst, IC, IW, IH, OH, OW, KW, KH, N, IC_KH_KW, s0, s1, p0, p1, d0, d1);
    } else {
        im2col_back_kernel<false><<<n_blocks, n_threads, 0, stream>>>(
            grad, dst, IC, IW, IH, OH, OW, KW, KH, N, IC_KH_KW, s0, s1, p0, p1, d0, d1);
    }
}

void ggml_cuda_op_im2col_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // gradient of the forward output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel (shape only)

    const float * grad_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int64_t IW = dst->ne[0];
    const int64_t IH = is_2D ? dst->ne[1] : 1;
    const int64_t IC = is_2D ? dst->ne[2] : dst->ne[1];
    const int64_t N  = is_2D ? dst->ne[3] : dst->ne[2];

    const int64_t KW = src1->ne[0];
    const int64_t KH = is_2D ? src1->ne[1] : 1;

    const int64_t OW = src0->ne[1];
    const int64_t OH = is_2D ? src0->ne[2] : 1;

    im2col_back_cuda(grad_d, dst_d, IW, IH, OW, OH, KW, KH, IC, N, s0, s1, p0, p1, d0, d1, is_2D, stream);
}

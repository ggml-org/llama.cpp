#include "mm-small-k.cuh"
#include "convert.cuh"

// one thread per column n of dst: dst[n, m] = sum_k x[m, k] * y[n, k]
template <typename T>
static __global__ void mul_mat_small_k(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int K, const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t sd1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? y[n*s11 + k] : 0.0f;
    }

    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
            if (k < K) {
                acc += ggml_cuda_cast<float>(x[m*s01 + k]) * yv[k];
            }
        }
        dst[n*sd1 + m] = acc;
    }
}

template <typename T>
static void mul_mat_small_k_cuda(
        const T * x, const float * y, float * dst, const int K, const int M, const int64_t N,
        const int64_t s01, const int64_t s11, const int64_t sd1, cudaStream_t stream) {
    constexpr int block_size = 256;
    const dim3 grid((N + block_size - 1) / block_size);
    mul_mat_small_k<<<grid, block_size, 0, stream>>>(x, y, dst, K, M, N, s01, s11, sd1);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K || src0->ne[1] > MM_SMALL_K_MAX_M) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // elements along K must be contiguous, rows and columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    // the weight scale is applied by the other paths
    if (ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);

    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N == 0 || M == 0) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);

    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_F32:
            mul_mat_small_k_cuda((const float *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_small_k_cuda((const half *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_BF16:
            mul_mat_small_k_cuda((const nv_bfloat16 *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

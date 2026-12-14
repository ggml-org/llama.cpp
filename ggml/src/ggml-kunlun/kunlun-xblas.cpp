#include "ggml-kunlun-ops.h"

#include <xblas_api.h>

#include <climits>

xblasContext * ggml_kunlun_xblas_init(void * stream) {
    xblasHandle_t handle = nullptr;
    if (!GGML_KUNLUN_CHECK(xblasCreate_v2(&handle))) {
        return nullptr;
    }
    if (!GGML_KUNLUN_CHECK(xblasSetStream_v2(handle, stream))) {
        ggml_kunlun_xblas_free(handle);
        return nullptr;
    }
    return handle;
}

void ggml_kunlun_xblas_free(xblasContext * handle) {
    if (handle != nullptr) {
        GGML_KUNLUN_CHECK(xblasDestroy_v2(handle));
    }
}

static bool ggml_kunlun_is_blas_matrix(const ggml_tensor * tensor, bool transposed) {
    const size_t ts = sizeof(float);
    const int    d  = transposed ? 1 : 0;
    const size_t ld = tensor->nb[1 - d] / ts;
    return tensor->ne[d] > 0 && tensor->ne[d] <= INT_MAX &&
           tensor->ne[1 - d] > 0 && tensor->ne[1 - d] <= INT_MAX &&
           tensor->nb[d] == ts && tensor->nb[1 - d] % ts == 0 &&
           ld >= (size_t) tensor->ne[d] && ld <= INT_MAX &&
           tensor->nb[2] % ts == 0 && tensor->nb[3] % ts == 0;
}

bool ggml_kunlun_supports_mul_mat(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }

    // src[2] and src[3] hold the optional input scales.
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }

    if (ggml_is_empty(src0) || ggml_is_empty(src1)) {
        return false;
    }

    return ggml_kunlun_is_blas_matrix(src0, false) &&
           (ggml_kunlun_is_blas_matrix(src1, false) || ggml_kunlun_is_blas_matrix(src1, true)) &&
           ggml_kunlun_is_blas_matrix(op, false) && ggml_is_contiguous(op);
}

bool ggml_kunlun_op_mul_mat(xblasContext * handle, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const bool transposed = !ggml_kunlun_is_blas_matrix(src1, false);
    const int  m = (int) op->ne[0];
    const int  n = (int) op->ne[1];
    const int  k = (int) src0->ne[0];

    const int lda = (int) (src0->nb[1] / sizeof(float));
    const int ldb = (int) (src1->nb[transposed ? 0 : 1] / sizeof(float));
    const int ldc = (int) (op->nb[1] / sizeof(float));

    const xblasOperation_t op_b = transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    for (int64_t i3 = 0; i3 < src1->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src1->ne[2]; ++i2) {
            const void * a = (const char *) src0->data + (i3 / r3) * src0->nb[3] + (i2 / r2) * src0->nb[2];
            const void * b = (const char *) src1->data + i3 * src1->nb[3] + i2 * src1->nb[2];
            void *       c = (char *) op->data + i3 * op->nb[3] + i2 * op->nb[2];

            if (!GGML_KUNLUN_CHECK(xblasGemmEx(handle, CUBLAS_OP_T, op_b, m, n, k, &alpha,
                    a, CUDA_R_32F, lda, b, CUDA_R_32F, ldb, &beta, c, CUDA_R_32F, ldc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT))) {
                return false;
            }
        }
    }
    return true;
}

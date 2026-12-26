#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"

// DP4A block-floating-point MUL_MAT for F16, BF16, and F8_E4M3 weights on Pascal SM 6.1.
bool ggml_cuda_mul_mat_bfp(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    const ggml_tensor * weight_scale,
    bool * scale_folded
);

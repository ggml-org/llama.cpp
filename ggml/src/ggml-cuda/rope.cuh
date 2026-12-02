#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

// the rotation of the first n_rot pairs (i, i + ne0/2) of t by the cos c and sin s of one row per token, written to dst
void ggml_cuda_op_rope_pairs_set(ggml_backend_cuda_context & ctx, const ggml_tensor * t, const ggml_tensor * c, const ggml_tensor * s,
        int n_rot, ggml_tensor * dst);

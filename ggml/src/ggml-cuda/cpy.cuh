#include "common.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

bool ggml_cuda_supports_pitched_cpy(const ggml_tensor * src, const ggml_tensor * dst, size_t max_pitch);

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

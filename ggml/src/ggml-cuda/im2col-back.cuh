#include "common-context.cuh"

#define CUDA_IM2COL_BACK_BLOCK_SIZE 256

void ggml_cuda_op_im2col_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

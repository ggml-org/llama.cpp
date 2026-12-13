#pragma once

#include "repack-cutlass-blockscaled.cuh"

#ifdef GGML_CUDA_CUTLASS
bool ggml_cuda_mul_mat_cutlass(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * glu, const ggml_tensor * tmp = nullptr);
#endif

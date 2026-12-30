#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"

// DP4A Split-K GQA FlashAttention for F16, BF16, and Q8_0 KV caches on Pascal SM 6.1.
bool ggml_cuda_flash_attn_ext_bfp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

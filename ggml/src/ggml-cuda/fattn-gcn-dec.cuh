#pragma once

#include "common.cuh"

// Flash-decoding kernel for GCN5 / Vega20 (gfx906, wave64):
// D=256, GQA ratio G in {4, 6, 8}, q8_0 K + (q8_0 or q4_0) V, nq in [1..16].
// Avoids F16 KV dequantization during decode and speculative verification.
bool ggml_cuda_gcn_fa_dec_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_gcn_fa_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

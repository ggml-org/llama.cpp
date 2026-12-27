#pragma once

#include "common-context.cuh"

// dst = rms_norm(x) * w * sigmoid(g) per row: the gated output norm of the Qwen4 gated delta net
void ggml_cuda_rms_norm_sigmoid_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
                                     const ggml_tensor * g, float eps, ggml_tensor * dst);

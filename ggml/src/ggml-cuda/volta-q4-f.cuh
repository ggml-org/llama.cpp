#pragma once

struct ggml_backend_cuda_context;
struct ggml_tensor;

bool ggml_cuda_volta_q4_f_supported(const ggml_tensor * dst, int cc);
bool ggml_cuda_should_use_volta_q4_f_mma(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_volta_q4_f(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

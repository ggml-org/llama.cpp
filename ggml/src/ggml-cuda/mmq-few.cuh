#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the weight scale of an NVFP4 (MUL_MAT) or F8_E4M3 (MUL_MAT per-tensor, MUL_MAT_ID per-expert) src0 and the requested src1 precision, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// The q8_1 fragment format that this few-row reader can reuse, or -1.
int32_t ggml_cuda_mmq_few_convert_format(const ggml_tensor * mm, int cc);

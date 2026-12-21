#pragma once

#include "common-context.cuh"

#include "ggml-backend-impl.h"

void ggml_cuda_op_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_dflash2_lattice_supported(const ggml_tensor * dst);
void ggml_cuda_op_dflash2_lattice(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Flash attention for the block of a DFlash2 drafter: at most 16 tokens, f16 cache with 4 query heads of 128 values per K/V head
bool ggml_cuda_dflash2_attn_supported(const ggml_tensor * dst);
// mm: matmul with Q4_U weights that follows, its activations are then quantized on the fly
void ggml_cuda_dflash2_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mm = nullptr);

// BF16 matrix with at most 16 columns (DRAFTOPT bit 512), act: converted activations if they exist already
struct bf16_act;
bool ggml_cuda_bf16_supported(const ggml_tensor * mm);
void ggml_cuda_bf16_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const bf16_act * act = nullptr);

// Fusion of the small operations between the matmuls (DRAFTOPT bit 1024), returns the number of nodes to skip
int  ggml_cuda_dflash2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_dflash2_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

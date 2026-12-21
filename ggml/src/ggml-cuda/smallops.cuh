#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

// Fused kernels for the non-matmul part of a transformer layer (written for muse-glimmer, few query rows, q8_0 KV cache).
// SMALLOPS bits, default all:
//   3  the attention: q/k norm -> rope -> Hadamard -> q8_0 cache store in one kernel, flash attention that reads the q8_0 cache directly,
//      and the inverse Hadamard and sigmoid gate in the kernel that adds up the parts (both bits are needed)
//   4  post-norm -> residual add -> next norm in one kernel
//   8  logit scale and soft cap in one kernel
// SMALLOPS_U4=0: no fusion with the Q4_U matmuls that follow (these kernels can write quantized activations for them)
int ggml_cuda_smallops_mode();

// returns the number of nodes to skip after node i, 0 if nothing was fused
int ggml_cuda_try_fuse_smallops(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

void ggml_cuda_op_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // see ggml_tree_mask

#define SMALLOPS_TOP_K 128

struct ggml_cuda_top_k_row { // same layout as llama_top_k_row
    int32_t n; // valid entries or -1
    int32_t id   [SMALLOPS_TOP_K];
    float   logit[SMALLOPS_TOP_K];
};

// the rows stay readable with get_row until the backend computes the next graph
void ggml_backend_cuda_top_k_async  (ggml_backend_t backend, const ggml_tensor * logits, int64_t n_rows, void * host);
void ggml_backend_cuda_top_k_get_row(ggml_backend_t backend, int64_t row, float * dst);

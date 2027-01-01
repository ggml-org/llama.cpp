#pragma once

#include "common-context.cuh"
#include "mmq-config.cuh"

// MMQ kernel for the Q4_K and Q5_K experts of MUL_MAT_ID, with an optional fused gate and GLU.

// Tile width. The kernel only works on the columns with data, so one width is enough.
static constexpr int GGML_CUDA_MMQ_MOE_J = 64;
// Threads per block, each warp has 16 weight rows and all columns of a tile.
static constexpr int GGML_CUDA_MMQ_MOE_NTHREADS = 256;

// Whether MMQ uses this kernel for the weights src0, gate: the weights of the fused gate or nullptr.
bool ggml_cuda_should_use_mmq_moe(const ggml_tensor * src0, const ggml_tensor * gate, const ggml_tensor * src1, const ggml_tensor * ids, int device);

// The src1 rows, ids_dst and tile_spec are the ones of the regular MMQ with the tile width GGML_CUDA_MMQ_MOE_J.
void ggml_cuda_launch_mmq_moe(const mmq_args & args, int nsm, cudaStream_t stream);

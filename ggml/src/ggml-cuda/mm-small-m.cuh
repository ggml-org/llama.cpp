#pragma once

#include "common-context.cuh"

// matmul with few weight rows and few columns, e.g. the GDN alpha/beta projections (M = 32), the hyper-connection
// injection (M = 4) and the MoE router (M = 256) at decode batch sizes: K is split over the SMs, one warp per weight row
// and K slice, the partial sums are added by a second kernel
#define MM_SMALL_M_MAX_N 16

bool ggml_cuda_should_use_mm_small_m(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int nsm);

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// one src1 column with BF16 weights: 16-byte loads and 1 to 8 warps per weight row; made for the skinny matrices (few
// rows or short rows) that MMVF reads with too few bytes in flight, but used for all BF16 mat-vecs (see [gemv16])
bool ggml_cuda_should_use_gemv16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_gemv16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

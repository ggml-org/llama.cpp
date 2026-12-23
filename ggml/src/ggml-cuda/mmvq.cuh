#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Max. src1 columns of an MMVQ group (decode and spec-decode verify), wider batches run each MUL_MAT alone.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized at most once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

// Two independent Q4_1 mat-vecs over the same single-token activation (e.g. attention Q and gate).
void ggml_cuda_mul_mat_vec_q_2out(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0_a, const ggml_tensor * src0_b, const ggml_tensor * src1,
    ggml_tensor * dst_a, ggml_tensor * dst_b);

// Lazily expands TQ1_58 or TQ1_0 tensors into a device-side shadow buffer (TQ2_0 on general GPUs, base-81 on RDNA3.5/RDNA4_M) so the optimized ternary MMVQ/MMQ kernels can be used.
const void * ggml_cuda_tq1_get_shadow_tq2_0(const ggml_tensor * tensor, cudaStream_t stream);
const void * ggml_cuda_tq1_get_shadow_b81(const ggml_tensor * tensor, cudaStream_t stream);

// Frees cached TQ1 shadow buffers. Call when a device buffer is freed so reused addresses never observe stale shadows.
void ggml_cuda_tq1_clear_shadow_cache_for_range(const void * base, size_t size);
void ggml_cuda_tq1_clear_shadow_cache_for_device(int device);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#ifndef GGML_SYCL_FATTN_SPARSE_HPP
#define GGML_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// Gather the K/V rows selected by a sparse mask and re-dispatch the dense
// kernels onto them. Returns false if the caller should use the dense path.
bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// K and V can be gathered by ggml_sycl_fattn_gather_rows
bool ggml_sycl_fattn_can_gather_kv(const ggml_tensor * K, const ggml_tensor * V);

// Copy rows of src into dst as [ne0, n_rows, ne2, n_slices]. Slice s reads rows[s*n_rows ... s*n_rows + n_rows - 1].
// Padding is zeroed: a row < 0, or a slot at or past *count if count is not null.
void ggml_sycl_fattn_gather_rows(dpct::queue_ptr stream, const ggml_tensor * src, uint8_t * dst,
                                 const int32_t * rows, const int32_t * count, int64_t n_rows, int64_t n_slices);

// Shallow copy of t that points to a buffer filled by ggml_sycl_fattn_gather_rows
ggml_tensor ggml_sycl_fattn_gathered_view(const ggml_tensor * t, void * data, int64_t n_rows, int64_t n_slices);

#endif // GGML_SYCL_FATTN_SPARSE_HPP

#pragma once

#include "common.cuh"

static __host__ __device__ __forceinline__ int64_t ggml_cuda_cutlass_blockscaled_scale_offset(
        int row, int scale_block, int scale_blocks_padded) {
    const int inner_k       = scale_block % 4;
    const int inner_m       = (row % 128) / 32;
    const int outer_m       = row % 32;
    const int k_tile        = scale_block / 4;
    const int m_tile        = row / 128;
    const int k_tile_stride = 512;
    const int64_t m_tile_stride = int64_t(scale_blocks_padded / 4) * k_tile_stride;
    return (int64_t) m_tile * m_tile_stride + (int64_t) k_tile * k_tile_stride +
        outer_m * 16 + inner_m * 4 + inner_k;
}

struct ggml_cuda_cutlass_weight {
    const char *    values        = nullptr;
    const uint8_t * scales        = nullptr;
    const uint8_t * scales_linear = nullptr;
    int64_t         k             = 0;
};

struct ggml_cuda_cutlass_weight_layout {
    size_t size_values;
    size_t offset_scales;
    size_t size_scales;
    size_t offset_scales_linear;
    size_t size_scales_linear;
    size_t size_allocation;

    int experts;
    int k;
    int k_padded;
    int rows_padded;
    int scale_blocks;
    int scale_blocks_padded;
    int k_blocks;
    int rows;

    __device__ int64_t tiled_offset(int row, int col) const {
        return int64_t(row / rows) * rows_padded * scale_blocks_padded +
            ggml_cuda_cutlass_blockscaled_scale_offset(row % rows, col, scale_blocks_padded);
    }
};

enum ggml_cuda_repack_type {
    GGML_CUDA_REPACK_TYPE_CUTLASS_BLOCKSCALED,
};

struct ggml_cuda_repack_metadata {
    ggml_cuda_repack_type type;
    bool packed = false;
};

bool ggml_cuda_cutlass_get_weight_layout(
        const ggml_tensor * tensor, ggml_cuda_cutlass_weight_layout & layout);

bool ggml_cuda_cutlass_weight_from_tensor(
        const ggml_tensor * tensor, ggml_cuda_cutlass_weight & weight);

#ifdef GGML_CUDA_CUTLASS
bool ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_type_t buft);

static inline bool ggml_cuda_is_repacked(const ggml_tensor * tensor) {
    return tensor && tensor->buffer && ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_get_type(tensor->buffer));
}
#else
static inline bool ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_type_t) {
    return false;
}

static inline bool ggml_cuda_is_repacked(const ggml_tensor *) {
    return false;
}
#endif

bool ggml_cuda_repack_is_cutlass_blockscaled(const ggml_tensor * tensor);

void ggml_cuda_cutlass_copy_weight(const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        size_t n_copies, size_t stride, bool upload, cudaStream_t stream);

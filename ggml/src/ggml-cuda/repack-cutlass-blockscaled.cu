#include "repack-cutlass-blockscaled.cuh"

#ifdef GGML_CUDA_CUTLASS
#include <climits>
#include <cstring>

bool ggml_cuda_repack_is_cutlass_blockscaled(const ggml_tensor * tensor) {
    return ggml_cuda_is_repacked(tensor) && tensor->extra &&
        static_cast<const ggml_cuda_repack_metadata *>(tensor->extra)->type == GGML_CUDA_REPACK_TYPE_CUTLASS_BLOCKSCALED;
}

bool ggml_cuda_cutlass_get_weight_layout(const ggml_tensor * tensor, ggml_cuda_cutlass_weight_layout & layout) {
    if (!tensor || tensor->type != GGML_TYPE_NVFP4 || !ggml_is_matrix(tensor) ||
        tensor->ne[0] <= 0 || tensor->ne[0] > INT_MAX - MATRIX_ROW_PADDING ||
        tensor->ne[1] <= 0 || tensor->ne[1] > INT_MAX - 128 || tensor->ne[0] % QK_NVFP4 != 0) {
        return false;
    }
    const ggml_tensor * src = tensor->view_src;
    if (src && (tensor->view_offs || tensor->type != src->type || !ggml_are_same_shape(tensor, src) ||
                !ggml_are_same_stride(tensor, src) || !ggml_cuda_repack_is_cutlass_blockscaled(src))) {
        return false;
    }

    layout.k_padded            = GGML_PAD(int(tensor->ne[0]), 128);
    layout.rows_padded         = GGML_PAD(int(tensor->ne[1]), 128);
    layout.scale_blocks        = int(tensor->ne[0]) / QK_NVFP4_SUB;
    layout.scale_blocks_padded = layout.k_padded / QK_NVFP4_SUB;
    layout.k_blocks            = int(tensor->ne[0]) / QK_NVFP4;
    layout.rows                = int(tensor->ne[1]);
    const int64_t n_scales = int64_t(layout.rows_padded) * layout.scale_blocks_padded;
    if (n_scales > INT_MAX || uint64_t(n_scales) > (SIZE_MAX - 127) / (QK_NVFP4_SUB / 2 + 2) || !ggml_is_contiguous(tensor)) {
        return false;
    }

    layout.size_values          = size_t(layout.rows) * (layout.k_padded / 2);
    layout.offset_scales        = GGML_PAD(layout.size_values, size_t(128));
    layout.size_scales          = size_t(n_scales);
    layout.offset_scales_linear = layout.offset_scales + layout.size_scales;
    layout.size_scales_linear   = size_t(layout.rows_padded) * layout.scale_blocks;
    layout.size_allocation      = layout.offset_scales_linear + layout.size_scales_linear;
    return true;
}

bool ggml_cuda_cutlass_weight_from_tensor(const ggml_tensor * tensor, ggml_cuda_cutlass_weight & weight) {
    ggml_cuda_cutlass_weight_layout layout;
    if (!ggml_cuda_repack_is_cutlass_blockscaled(tensor) || !tensor->data ||
        !ggml_cuda_cutlass_get_weight_layout(tensor, layout)) {
        return false;
    }
    const auto * base = static_cast<const uint8_t *>(tensor->data);
    weight = { (const char *) base, base + layout.offset_scales, base + layout.offset_scales_linear, layout.k_padded };
    return true;
}

// Both GEMM operands use the same permutation within each group of 16 values.
template <bool upload>
static __global__ void copy_nvfp4_blocks(uint8_t * base, block_nvfp4 * blocks, ggml_cuda_cutlass_weight_layout layout) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layout.rows * layout.k_blocks) {
        return;
    }
    const int row = i / layout.k_blocks;
    const int col = i % layout.k_blocks;
    const int64_t off = int64_t(row) * (layout.k_padded / 2) + col * (QK_NVFP4 / 2);
    uint8_t * linear = base + layout.offset_scales_linear + 4*i;
    uint8_t * tiled  = base + layout.offset_scales + ggml_cuda_cutlass_blockscaled_scale_offset(row, 4*col, layout.scale_blocks_padded);
    if constexpr (upload) {
        memcpy(base + off, blocks[i].qs, sizeof(blocks[i].qs));
        memcpy(linear, blocks[i].d, sizeof(blocks[i].d));
        memcpy(tiled, blocks[i].d, sizeof(blocks[i].d));
    } else {
        memcpy(blocks[i].qs, base + off, sizeof(blocks[i].qs));
        memcpy(blocks[i].d, linear, sizeof(blocks[i].d));
    }
}

static __global__ void copy_nvfp4_bytes(
        uint8_t * base, uint8_t * data, ggml_cuda_cutlass_weight_layout layout,
        size_t offset, size_t size, size_t count, size_t stride, bool upload) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const size_t pos = offset + (i / size) * stride + i % size;
    const size_t b   = pos / sizeof(block_nvfp4);
    const int byte   = pos % sizeof(block_nvfp4);
    const int row    = b / layout.k_blocks;
    const int col    = b % layout.k_blocks;
    uint8_t * ptr;
    if (byte < int(sizeof(block_nvfp4::d))) {
        ptr = base + layout.offset_scales_linear + 4*b + byte;
        if (upload) {
            base[layout.offset_scales + ggml_cuda_cutlass_blockscaled_scale_offset(row, 4*col + byte, layout.scale_blocks_padded)] = data[i];
        }
    } else {
        ptr = base + size_t(row) * (layout.k_padded / 2) + col * (QK_NVFP4 / 2) + byte - sizeof(block_nvfp4::d);
    }
    if (upload) {
        *ptr = data[i];
    } else {
        data[i] = *ptr;
    }
}

void ggml_cuda_cutlass_copy_weight(const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        size_t n_copies, size_t stride, bool upload, cudaStream_t stream) {
    ggml_cuda_cutlass_weight_layout layout;
    GGML_ASSERT(ggml_cuda_cutlass_get_weight_layout(tensor, layout));
    auto * base = static_cast<uint8_t *>(tensor->data);
    constexpr int threads = 256;
    GGML_ASSERT(size > 0 && n_copies > 0 && n_copies <= ggml_nbytes(tensor) / size);
    const size_t count = size * n_copies;
    if (offset == 0 && count == ggml_nbytes(tensor) && (n_copies == 1 || stride == size)) {
        auto * blocks = static_cast<block_nvfp4 *>(data);
        const int grid = (layout.rows * layout.k_blocks + threads - 1) / threads;
        if (upload) {
            if (layout.k_padded != tensor->ne[0] || layout.rows_padded != layout.rows) {
                CUDA_CHECK(cudaMemsetAsync(base, 0, layout.size_allocation, stream));
            }
            copy_nvfp4_blocks<true><<<grid, threads, 0, stream>>>(base, blocks, layout);
        } else {
            copy_nvfp4_blocks<false><<<grid, threads, 0, stream>>>(base, blocks, layout);
        }
    } else {
        const unsigned int grid = unsigned((count - 1) / threads + 1);
        copy_nvfp4_bytes<<<grid, threads, 0, stream>>>(base, static_cast<uint8_t *>(data), layout, offset, size, count, stride, upload);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // GGML_CUDA_CUTLASS

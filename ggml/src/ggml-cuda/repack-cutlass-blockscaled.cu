#include "repack-cutlass-blockscaled.cuh"

#ifdef GGML_CUDA_CUTLASS
#include <climits>
#include <cstring>

bool ggml_cuda_repack_is_cutlass_blockscaled(const ggml_tensor * tensor) {
    return ggml_cuda_is_repacked(tensor) && tensor->extra &&
        static_cast<const ggml_cuda_repack_metadata *>(tensor->extra)->type == GGML_CUDA_REPACK_TYPE_CUTLASS_BLOCKSCALED;
}

bool ggml_cuda_cutlass_get_weight_layout(const ggml_tensor * tensor, ggml_cuda_cutlass_weight_layout & layout) {
    if (!tensor || tensor->ne[3] != 1 || tensor->ne[2] < 1 || tensor->ne[2] > 1024 ||
        (tensor->type != GGML_TYPE_NVFP4 && (tensor->type != GGML_TYPE_MXFP4 || tensor->ne[2] == 1)) ||
        tensor->ne[0] <= 0 || tensor->ne[0] > INT_MAX - MATRIX_ROW_PADDING ||
        tensor->ne[1] <= 0 || tensor->ne[1] > INT_MAX - 128 || tensor->ne[0] % ggml_blck_size(tensor->type) != 0) {
        return false;
    }
    const ggml_tensor * src = tensor->view_src;
    if (src && (tensor->view_offs || tensor->type != src->type || !ggml_are_same_shape(tensor, src) ||
                !ggml_are_same_stride(tensor, src) || !ggml_cuda_repack_is_cutlass_blockscaled(src))) {
        return false;
    }

    const int group_size = tensor->type == GGML_TYPE_NVFP4 ? QK_NVFP4_SUB : QK_MXFP4;
    layout.experts             = int(tensor->ne[2]);
    layout.k                   = int(tensor->ne[0]);
    layout.k_padded            = GGML_PAD(layout.k, 128);
    layout.rows                = int(tensor->ne[1]);
    layout.rows_padded         = GGML_PAD(layout.rows, 128);
    layout.scale_blocks        = layout.k / group_size;
    layout.scale_blocks_padded = layout.k_padded / group_size;
    layout.k_blocks            = layout.k / ggml_blck_size(tensor->type);
    const int64_t stride = int64_t(layout.rows_padded) * layout.scale_blocks_padded;
    if (stride > INT_MAX / layout.experts || !ggml_is_contiguous(tensor)) {
        return false;
    }
    const size_t n_scales = size_t(stride) * layout.experts;
    if (n_scales > (SIZE_MAX - 127) / (group_size / 2 + 2)) {
        return false;
    }

    layout.size_values          = size_t(layout.rows) * layout.experts * (layout.k_padded / 2);
    layout.offset_scales        = GGML_PAD(layout.size_values, size_t(128));
    layout.size_scales          = size_t(n_scales);
    layout.offset_scales_linear = layout.offset_scales + layout.size_scales;
    layout.size_scales_linear   = size_t(layout.rows_padded) * layout.experts * layout.scale_blocks;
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

// Both GEMM operands use the same permutation within each scale group.
template <typename block_t, bool upload>
static __global__ void copy_fp4_blocks(uint8_t * base, block_t * blocks, ggml_cuda_cutlass_weight_layout layout) {
    constexpr int scales = offsetof(block_t, qs);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layout.rows * layout.experts * layout.k_blocks) {
        return;
    }
    const int row = i / layout.k_blocks;
    const int col = i % layout.k_blocks;
    const int64_t off = int64_t(row) * (layout.k_padded / 2) + col * sizeof(block_t::qs);
    uint8_t * linear = base + layout.offset_scales_linear + scales*i;
    uint8_t * tiled  = base + layout.offset_scales + layout.tiled_offset(row, scales*col);
    if constexpr (upload) {
        memcpy(base + off, blocks[i].qs, sizeof(blocks[i].qs));
        memcpy(linear, &blocks[i], scales);
        memcpy(tiled, &blocks[i], scales);
    } else {
        memcpy(blocks[i].qs, base + off, sizeof(blocks[i].qs));
        memcpy(&blocks[i], linear, scales);
    }
}

template <typename block_t>
static __global__ void copy_fp4_bytes(
        uint8_t * base, uint8_t * data, ggml_cuda_cutlass_weight_layout layout,
        size_t offset, size_t size, size_t count, size_t stride, bool upload) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const size_t pos = offset + (i / size) * stride + i % size;
    const size_t b   = pos / sizeof(block_t);
    const int byte   = pos % sizeof(block_t);
    const int row    = b / layout.k_blocks;
    const int col    = b % layout.k_blocks;
    uint8_t * ptr;
    if (byte < int(offsetof(block_t, qs))) {
        ptr = base + layout.offset_scales_linear + offsetof(block_t, qs)*b + byte;
        if (upload) {
            base[layout.offset_scales + layout.tiled_offset(row, offsetof(block_t, qs)*col + byte)] = data[i];
        }
    } else {
        ptr = base + size_t(row) * (layout.k_padded / 2) + col * sizeof(block_t::qs) + byte - offsetof(block_t, qs);
    }
    if (upload) {
        *ptr = data[i];
    } else {
        data[i] = *ptr;
    }
}

template <typename block_t>
static void copy_weight(const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        size_t n_copies, size_t stride, bool upload, cudaStream_t stream) {
    ggml_cuda_cutlass_weight_layout layout;
    GGML_ASSERT(ggml_cuda_cutlass_get_weight_layout(tensor, layout));
    auto * base = static_cast<uint8_t *>(tensor->data);
    constexpr int threads = 256;
    GGML_ASSERT(size > 0 && n_copies > 0 && n_copies <= ggml_nbytes(tensor) / size);
    const size_t count = size * n_copies;
    if (offset == 0 && count == ggml_nbytes(tensor) && (n_copies == 1 || stride == size)) {
        auto * blocks = static_cast<block_t *>(data);
        const int grid = (layout.rows * layout.experts * layout.k_blocks - 1) / threads + 1;
        if (upload) {
            if (layout.k_padded != tensor->ne[0] || layout.rows_padded != layout.rows) {
                CUDA_CHECK(cudaMemsetAsync(base, 0, layout.size_allocation, stream));
            }
            copy_fp4_blocks<block_t, true><<<grid, threads, 0, stream>>>(base, blocks, layout);
        } else {
            copy_fp4_blocks<block_t, false><<<grid, threads, 0, stream>>>(base, blocks, layout);
        }
    } else {
        const unsigned int grid = unsigned((count - 1) / threads + 1);
        copy_fp4_bytes<block_t><<<grid, threads, 0, stream>>>(base, static_cast<uint8_t *>(data), layout, offset, size, count, stride, upload);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_cutlass_copy_weight(const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        size_t n_copies, size_t stride, bool upload, cudaStream_t stream) {
    if (tensor->type == GGML_TYPE_MXFP4) {
        copy_weight<block_mxfp4>(tensor, data, offset, size, n_copies, stride, upload, stream);
    } else {
        copy_weight<block_nvfp4>(tensor, data, offset, size, n_copies, stride, upload, stream);
    }
}

#endif // GGML_CUDA_CUTLASS

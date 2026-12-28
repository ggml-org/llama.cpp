#include "common-context.cuh"
#include "argsort.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
    // strided_iterator was added in CCCL 3.1
#    if (CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1))
#        define STRIDED_ITERATOR_AVAILABLE
#        include <cuda/iterator>
#    endif
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

static __global__ void init_indices(int * indices, const int ncols, const int nrows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;

    if (col < ncols && row < nrows) {
        indices[row * ncols + col] = col;
    }
}

#ifndef STRIDED_ITERATOR_AVAILABLE
static __global__ void init_offsets(int * offsets, const int ncols, const int nrows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nrows) {
        offsets[idx] = idx * ncols;
    }
}
#endif  // STRIDED_ITERATOR_AVAILABLE

// returns the suggested maximum number of rows to process at once, given the temporary buffer bytes per row
int ggml_cuda_chunk_nrows(const size_t row_bytes, const int64_t nrows) {
    // process rows in chunks up to approximately this size (currently 64MB)
    // to avoid excessive temporary buffers memory usage
    const int chunk_bytes = 1 << 26;

    // calculate how many rows will fit in one chunk (must be at least one)
    const int chunk_nrows = std::max((int) (chunk_bytes / row_bytes), 1);

    // limit the resulting amount to total nrows
    return std::min((int64_t) chunk_nrows, nrows);
}

#ifdef GGML_CUDA_USE_CUB

void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream) {
    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, ncols * nrows);
    ggml_cuda_pool_alloc<float> temp_keys_alloc(pool, ncols * nrows);
    // Device*Sort algorithms currently do not allow for in-place sorting/aliasing of input/outputs
    ggml_cuda_pool_alloc<float> temp_keys_out_alloc(pool, ncols * nrows);

    int *   temp_indices = temp_indices_alloc.get();
    float * temp_keys    = temp_keys_alloc.get();
    float * temp_keys_out = temp_keys_out_alloc.get();

    static const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator(0), ncols);
#else
    // offset_iterator needs to populate nrows + 1 elements, so we also have to ceildiv nrows + 1 by block_size
    const int                 nrows_offset = nrows + 1;
    ggml_cuda_pool_alloc<int> offsets_alloc(pool, nrows_offset);
    int *                     offset_iterator = offsets_alloc.get();
    const dim3                offset_grid((nrows_offset + block_size - 1) / block_size);
    init_offsets<<<offset_grid, block_size, 0, stream>>>(offset_iterator, ncols, nrows);
#endif
    CUDA_CHECK(cudaMemcpyAsync(temp_keys, x, ncols * nrows * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    size_t temp_storage_bytes = 0;

    bool is_capturing = false;
#ifdef USE_CUDA_GRAPH
    // Currently (confirmed for CCCL <= 3.2) DeviceSegmentedSort does not support stream capture, while DeviceSegmentedRadixSort does.
    // See https://github.com/NVIDIA/cccl/issues/5661#issuecomment-3229037149
    // TODO: constrain this to the CCCL versions that have this issue once it's resolved in a future CCCL release.
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    is_capturing = (capture_status != cudaStreamCaptureStatusNone);
#endif  // USE_CUDA_GRAPH

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                temp_indices, dst,                                  // values (indices)
                ncols * nrows, nrows,                               // num items, num segments
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, // keys out
                                                      temp_indices, dst,     // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,
                                                                temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys,
                                                  temp_keys_out, // keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                           temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                           offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                      temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                      offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }
}
#endif  // GGML_CUDA_USE_CUB

// Bitonic sort implementation
template<typename T>
static inline __device__ void ggml_cuda_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// One compare-exchange of the bitonic network at (k, j) for column col.
template<ggml_sort_order order>
static inline __device__ void bitonic_step(const float * x_row, int * dst_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) {
        return;
    }
    if ((col & k) == 0) {
        if (dst_row[col] >= ncols ||
            (dst_row[ixj] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                x_row[dst_row[col]] < x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    } else {
        if (dst_row[ixj] >= ncols ||
            (dst_row[col] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                x_row[dst_row[col]] > x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    }
}

// Bitonic sort of one row per block. Each thread owns the columns
// threadIdx.x + i * blockDim.x, so rows wider than the block (up to the
// shared memory limit) sort with several columns per thread. Every
// (k, j) stage runs all owned columns before the barrier; a pair
// (col, col ^ j) is exchanged by the owner of its lower index only.
template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32(const float * x, int * dst, const int ncols, int ncols_pad) {
    const int row = blockIdx.x;

    const float * x_row = x + row * ncols;
    extern __shared__ int dst_row[];

    // initialize indices
    for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        dst_row[col] = col;
    }

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
                bitonic_step<order>(x_row, dst_row, ncols, col, k, j);
            }
            __syncthreads();
        }
    }

    // copy the result to dst without the padding
    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        dst[row * ncols + col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);

    // one thread per column up to the block limit, several columns per
    // thread beyond it; shared memory is the remaining bound
    const dim3 block_dims(ncols_pad < CUDA_ARGSORT_BLOCK_SIZE ? ncols_pad : CUDA_ARGSORT_BLOCK_SIZE, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t shared_mem = ncols_pad * sizeof(int);

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
    GGML_ASSERT(shared_mem <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    if (order == GGML_SORT_ORDER_ASC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_ASC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else if (order == GGML_SORT_ORDER_DESC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else {
        GGML_ABORT("fatal error");
    }
}

#ifndef GGML_CUDA_USE_CUB
struct argsort_kv {
    float key;
    int   idx;
};

template<ggml_sort_order order>
static __device__ __forceinline__ bool bitonic_kv_swap(const int ncols, const argsort_kv a, const argsort_kv b, const bool up) {
    return up ?
        a.idx >= ncols || (b.idx < ncols && (order == GGML_SORT_ORDER_ASC ? a.key > b.key : a.key < b.key)) :
        b.idx >= ncols || (a.idx < ncols && (order == GGML_SORT_ORDER_ASC ? a.key < b.key : a.key > b.key));
}

static __device__ __forceinline__ int bitonic_pair_col(const int p, const int j) {
    return ((p & ~(j - 1)) << 1) | (p & (j - 1));
}

template<ggml_sort_order order>
static __global__ void k_argsort_bitonic_chunk(const float * x, argsort_kv * kv, int * dst, const int ncols,
        const int ncols_pad, const int chunk, const int k0, const int k1, const bool init) {
    extern __shared__ int s_data[];
    argsort_kv * s_kv = (argsort_kv *) s_data;

    const int64_t row  = blockIdx.y;
    const int     col0 = blockIdx.x * chunk;

    argsort_kv * kv_row = kv + row * ncols_pad;

    for (int c = threadIdx.x; c < chunk; c += blockDim.x) {
        const int col = col0 + c;
        if (init) {
            s_kv[c] = { col < ncols ? x[row * ncols + col] : 0.0f, col };
        } else {
            s_kv[c] = kv_row[col];
        }
    }
    __syncthreads();

    for (int k = k0; k <= k1; k *= 2) {
        for (int j = min(k, chunk) / 2; j > 0; j /= 2) {
            for (int p = threadIdx.x; p < chunk / 2; p += blockDim.x) {
                const int        c = bitonic_pair_col(p, j);
                const argsort_kv a = s_kv[c];
                const argsort_kv b = s_kv[c + j];
                if (bitonic_kv_swap<order>(ncols, a, b, ((col0 + c) & k) == 0)) {
                    s_kv[c]     = b;
                    s_kv[c + j] = a;
                }
            }
            __syncthreads();
        }
    }

    for (int c = threadIdx.x; c < chunk; c += blockDim.x) {
        const int col = col0 + c;
        if (dst == nullptr) {
            kv_row[col] = s_kv[c];
        } else if (col < ncols) {
            dst[row * ncols + col] = s_kv[c].idx;
        }
    }
}

template<ggml_sort_order order>
static __global__ void k_argsort_bitonic_global_step(argsort_kv * kv, const int ncols, const int ncols_pad, const int k, const int j) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= ncols_pad / 2) {
        return;
    }
    const int col = bitonic_pair_col(p, j);

    argsort_kv * kv_row = kv + (int64_t) blockIdx.y * ncols_pad;
    const argsort_kv a = kv_row[col];
    const argsort_kv b = kv_row[col + j];
    if (bitonic_kv_swap<order>(ncols, a, b, (col & k) == 0)) {
        kv_row[col]     = b;
        kv_row[col + j] = a;
    }
}

template<ggml_sort_order order>
static void argsort_f32_i32_cuda_bitonic_global_impl(ggml_cuda_pool & pool, const float * x, int * dst, const int ncols,
        const int nrows, cudaStream_t stream) {
    const int ncols_pad = next_power_of_2(ncols);

    int chunk = 4096;
    while (chunk * sizeof(argsort_kv) > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        chunk /= 2;
    }
    GGML_ASSERT(chunk < ncols_pad);

    ggml_cuda_pool_alloc<argsort_kv> kv_alloc(pool, (size_t) ncols_pad * nrows);
    argsort_kv * kv = kv_alloc.get();

    const int    step_block = 256;
    const dim3   chunk_dims(std::min(chunk / 2, CUDA_ARGSORT_BLOCK_SIZE), 1, 1);
    const dim3   chunk_nums(ncols_pad / chunk, nrows, 1);
    const dim3   step_nums((ncols_pad / 2 + step_block - 1) / step_block, nrows, 1);
    const size_t shared_mem = chunk * sizeof(argsort_kv);

    k_argsort_bitonic_chunk<order><<<chunk_nums, chunk_dims, shared_mem, stream>>>(x, kv, nullptr, ncols, ncols_pad, chunk, 2, chunk, true);
    for (int k = 2 * chunk; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j >= chunk; j /= 2) {
            k_argsort_bitonic_global_step<order><<<step_nums, step_block, 0, stream>>>(kv, ncols, ncols_pad, k, j);
        }
        int * out = k == ncols_pad ? dst : nullptr;
        k_argsort_bitonic_chunk<order><<<chunk_nums, chunk_dims, shared_mem, stream>>>(x, kv, out, ncols, ncols_pad, chunk, k, k, false);
    }
}

static void argsort_f32_i32_cuda_bitonic_global(ggml_cuda_pool & pool, const float * x, int * dst, const int ncols,
        const int nrows, ggml_sort_order order, cudaStream_t stream) {
    if (order == GGML_SORT_ORDER_ASC) {
        argsort_f32_i32_cuda_bitonic_global_impl<GGML_SORT_ORDER_ASC>(pool, x, dst, ncols, nrows, stream);
    } else if (order == GGML_SORT_ORDER_DESC) {
        argsort_f32_i32_cuda_bitonic_global_impl<GGML_SORT_ORDER_DESC>(pool, x, dst, ncols, nrows, stream);
    } else {
        GGML_ABORT("fatal error");
    }
}
#endif  // GGML_CUDA_USE_CUB

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

#ifdef GGML_CUDA_USE_CUB
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    // early return if we can use bitonic argsort
    if (shared_mem <= max_shared_mem && ncols <= 1024) {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
        return;
    }

    const int chunk_nrows = ggml_cuda_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool & pool = ctx.pool();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        argsort_f32_i32_cuda_cub(pool, src0_d, (int *) dst_d, ncols, iter_nrows, order, stream);

        src0_d += ncols * iter_nrows;
        dst_d  += ncols * iter_nrows;
    }
#else
    const size_t shared_mem = next_power_of_2(ncols) * sizeof(int);
    if (shared_mem <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
        return;
    }

    // the scratch holds 8 byte (key, index) pairs per padded column, the rows go to grid.y
    const int chunk_nrows = std::min(ggml_cuda_chunk_nrows(2 * shared_mem, nrows), 65535);

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        argsort_f32_i32_cuda_bitonic_global(ctx.pool(), src0_d, (int *) dst_d, ncols, iter_nrows, order, stream);

        src0_d += ncols * iter_nrows;
        dst_d  += ncols * iter_nrows;
    }
#endif
}

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static __device__ __forceinline__ uint32_t top_k_min_u32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static __device__ __forceinline__ uint32_t top_k_max_u32(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

static __device__ __forceinline__ void top_k_cas_u32(uint32_t & a, uint32_t & b) {
    const uint32_t lo = top_k_min_u32(a, b);
    const uint32_t hi = top_k_max_u32(a, b);
    a = lo;
    b = hi;
}

static __device__ __forceinline__ uint32_t top_k_warp_cas_u32(uint32_t x, int mask, bool keep_max) {
    const uint32_t p = ggml_cuda_shfl_xor(x, mask, 32);
    return keep_max ? top_k_max_u32(x, p) : top_k_min_u32(x, p);
}

template <int M>
static __device__ __forceinline__ void top_k_warp_cas_vec(uint32_t v[M], int mask, bool keep_max) {
#pragma unroll
    for (int t = 0; t < M; ++t) {
        v[t] = top_k_warp_cas_u32(v[t], mask, keep_max);
    }
}

template <int M>
static __device__ __forceinline__ void top_k_bmerge_u32(uint32_t r[M], bool desc) {
#pragma unroll
    for (int stride = M >> 1; stride > 0; stride >>= 1) {
#pragma unroll
        for (int b = 0; b < M; b += stride * 2) {
#pragma unroll
            for (int i = 0; i < stride; ++i) {
                if (!desc) {
                    top_k_cas_u32(r[b + i], r[b + i + stride]);
                } else {
                    top_k_cas_u32(r[b + i + stride], r[b + i]);
                }
            }
        }
    }
}

template <int R>
static __device__ __forceinline__ void top_k_sort_u32(uint32_t r[R]) {
    if constexpr (R == 2) {
        top_k_cas_u32(r[0], r[1]);
    } else if constexpr (R == 4) {
        top_k_cas_u32(r[0], r[1]); top_k_cas_u32(r[2], r[3]);
        top_k_cas_u32(r[0], r[2]); top_k_cas_u32(r[1], r[3]);
        top_k_cas_u32(r[1], r[2]);
    } else if constexpr (R == 8) {
        top_k_cas_u32(r[0], r[2]); top_k_cas_u32(r[1], r[3]); top_k_cas_u32(r[4], r[6]); top_k_cas_u32(r[5], r[7]);
        top_k_cas_u32(r[0], r[4]); top_k_cas_u32(r[1], r[5]); top_k_cas_u32(r[2], r[6]); top_k_cas_u32(r[3], r[7]);
        top_k_cas_u32(r[0], r[1]); top_k_cas_u32(r[2], r[3]); top_k_cas_u32(r[4], r[5]); top_k_cas_u32(r[6], r[7]);
        top_k_cas_u32(r[2], r[4]); top_k_cas_u32(r[3], r[5]);
        top_k_cas_u32(r[1], r[4]); top_k_cas_u32(r[3], r[6]);
        top_k_cas_u32(r[1], r[2]); top_k_cas_u32(r[3], r[4]); top_k_cas_u32(r[5], r[6]);
    } else if constexpr (R == 16) {
        top_k_cas_u32(r[0],  r[1]);  top_k_cas_u32(r[2],  r[3]);  top_k_cas_u32(r[4],  r[5]);  top_k_cas_u32(r[6],  r[7]);
        top_k_cas_u32(r[8],  r[9]);  top_k_cas_u32(r[10], r[11]); top_k_cas_u32(r[12], r[13]); top_k_cas_u32(r[14], r[15]);
        top_k_cas_u32(r[0],  r[2]);  top_k_cas_u32(r[1],  r[3]);  top_k_cas_u32(r[4],  r[6]);  top_k_cas_u32(r[5],  r[7]);
        top_k_cas_u32(r[8],  r[10]); top_k_cas_u32(r[9],  r[11]); top_k_cas_u32(r[12], r[14]); top_k_cas_u32(r[13], r[15]);
        top_k_cas_u32(r[0],  r[4]);  top_k_cas_u32(r[1],  r[5]);  top_k_cas_u32(r[2],  r[6]);  top_k_cas_u32(r[3],  r[7]);
        top_k_cas_u32(r[8],  r[12]); top_k_cas_u32(r[9],  r[13]); top_k_cas_u32(r[10], r[14]); top_k_cas_u32(r[11], r[15]);
        top_k_cas_u32(r[0],  r[8]);  top_k_cas_u32(r[1],  r[9]);  top_k_cas_u32(r[2],  r[10]); top_k_cas_u32(r[3],  r[11]);
        top_k_cas_u32(r[4],  r[12]); top_k_cas_u32(r[5],  r[13]); top_k_cas_u32(r[6],  r[14]); top_k_cas_u32(r[7],  r[15]);
        top_k_cas_u32(r[5],  r[10]); top_k_cas_u32(r[6],  r[9]);  top_k_cas_u32(r[3],  r[12]); top_k_cas_u32(r[13], r[14]);
        top_k_cas_u32(r[7],  r[11]); top_k_cas_u32(r[1],  r[2]);  top_k_cas_u32(r[4],  r[8]);
        top_k_cas_u32(r[1],  r[4]);  top_k_cas_u32(r[7],  r[13]); top_k_cas_u32(r[2],  r[8]);  top_k_cas_u32(r[11], r[14]);
        top_k_cas_u32(r[2],  r[4]);  top_k_cas_u32(r[5],  r[6]);  top_k_cas_u32(r[9],  r[10]); top_k_cas_u32(r[11], r[13]);
        top_k_cas_u32(r[3],  r[8]);  top_k_cas_u32(r[7],  r[12]);
        top_k_cas_u32(r[6],  r[8]);  top_k_cas_u32(r[10], r[12]); top_k_cas_u32(r[3],  r[5]);  top_k_cas_u32(r[7],  r[9]);
        top_k_cas_u32(r[3],  r[4]);  top_k_cas_u32(r[5],  r[6]);  top_k_cas_u32(r[7],  r[8]);  top_k_cas_u32(r[9],  r[10]);
        top_k_cas_u32(r[11], r[12]);
        top_k_cas_u32(r[6],  r[7]);  top_k_cas_u32(r[8],  r[9]);
    }
}

static constexpr __device__ int top_k_log2_pow2(int x) {
    return x <= 1 ? 0 : 1 + top_k_log2_pow2(x >> 1);
}

// Recursive register-halving merge of opposing sorted K_CAP-blocks across warp lanes.
// At stage H, blocks pair across xor (1 << H), keeping only the max half and halving registers M -> M / 2.
template <int M, int H, int L, int K_BITS>
static __device__ __forceinline__ uint32_t top_k_warp_halve_rec(int lane, const uint32_t v[M]) {
    if constexpr (H == 5) {
        uint32_t w = v[0];
#pragma unroll
        for (int i = 0; i < K_BITS; ++i) {
            const int b = i < L ? (L - 1 - i) : i;
            w = top_k_warp_cas_u32(w, 1 << b, ((lane >> b) & 1) == 0);
        }
        return w;
    } else if constexpr (M > 1) {
        constexpr int M2 = M / 2;
        const bool    odd = ((lane >> H) & 1) != 0;
        uint32_t      next[M2];
#pragma unroll
        for (int t = 0; t < M2; ++t) {
            const uint32_t send = odd ? v[t] : v[M2 + t];
            const uint32_t mine = odd ? v[M2 + t] : v[t];
            next[t] = top_k_max_u32(mine, ggml_cuda_shfl_xor(send, 1 << H, 32));
        }
        if constexpr (H < 4) {
            const bool desc = ((lane >> (H + 1)) & 1) != 0;
#pragma unroll
            for (int i = 0; i <= H; ++i) {
                const int b = i < L ? (L - 1 - i) : i;
                top_k_warp_cas_vec<M2>(next, 1 << b, (((lane >> b) & 1) != 0) ^ desc);
            }
            top_k_bmerge_u32<M2>(next, desc);
        }
        return top_k_warp_halve_rec<M2, H + 1, L, K_BITS>(lane, next);
    } else {
        uint32_t next[1];
        next[0] = top_k_max_u32(v[0], ggml_cuda_shfl_xor(v[0], 1 << H, 32));
        if constexpr (H < 4) {
            const bool desc = ((lane >> (H + 1)) & 1) != 0;
#pragma unroll
            for (int i = 0; i < K_BITS; ++i) {
                const int b = i < L ? (L - 1 - i) : i;
                next[0] = top_k_warp_cas_u32(next[0], 1 << b, (((lane >> b) & 1) != 0) ^ desc);
            }
        }
        return top_k_warp_halve_rec<1, H + 1, L, K_BITS>(lane, next);
    }
}

template <int R, int K_CAP>
static __device__ __forceinline__ uint32_t top_k_warp_kth_largest_u32(int lane, const uint32_t orig[R], int k) {
    constexpr int L      = top_k_log2_pow2(K_CAP / R);
    constexpr int K_BITS = top_k_log2_pow2(K_CAP);
    const int     p      = k - 1;

    uint32_t v[R];
#pragma unroll
    for (int t = 0; t < R; ++t) {
        v[t] = orig[t];
    }

    top_k_sort_u32<R>(v);
    if constexpr (R > 1) {
        if ((lane & 1) != 0) {
#pragma unroll
            for (int i = 0; i < R / 2; ++i) {
                const uint32_t tmp = v[i];
                v[i] = v[R - 1 - i];
                v[R - 1 - i] = tmp;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < L; ++s) {
        const bool desc = (s + 1 < 5) ? (((lane >> (s + 1)) & 1) != 0) : true;
#pragma unroll
        for (int b = s; b >= 0; --b) {
            top_k_warp_cas_vec<R>(v, 1 << b, (((lane >> b) & 1) != 0) ^ desc);
        }
        top_k_bmerge_u32<R>(v, desc);
    }

    if constexpr (L == 5) {
        return ggml_cuda_shfl(v[0], p, 32);
    } else {
        const uint32_t w = top_k_warp_halve_rec<R, L, L, K_BITS>(lane, v);
        int src_lane = 0;
#pragma unroll
        for (int i = 0; i < K_BITS; ++i) {
            const int b = i < L ? (L - 1 - i) : i;
            src_lane |= ((p >> (K_BITS - 1 - i)) & 1) << b;
        }
        return ggml_cuda_shfl(w, src_lane, 32);
    }
}

template <int R, int K_CAP>
static __global__ void top_k_warp_kernel(
        const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int64_t nrows, const int k) {
    if constexpr (ggml_cuda_get_physical_warp_size() != 32) {
        NO_DEVICE_CODE;
    } else {
        const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= nrows) {
            return;
        }

        const int     lane    = threadIdx.x;
        const float * row_src = src + (size_t) row * ncols;
        int *         row_dst = dst + (size_t) row * k;

        uint32_t orig[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int col = r * 32 + lane;
            orig[r] = col < ncols ? top_k_float_to_ordered(row_src[col]) : 0u;
        }

        uint32_t threshold;
        if (k == 1) {
            uint32_t mx = orig[0];
#pragma unroll
            for (int r = 1; r < R; ++r) {
                mx = top_k_max_u32(mx, orig[r]);
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                mx = top_k_max_u32(mx, ggml_cuda_shfl_xor(mx, m, 32));
            }
            threshold = mx;
        } else {
            threshold = top_k_warp_kth_largest_u32<R, K_CAP>(lane, orig, k);
        }

        // emit strictly greater elements first, then fill ties in ascending column order
        int pos = 0;
        const ggml_cuda_thread_mask_t lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int col = r * 32 + lane;
            const bool gt = col < ncols && orig[r] > threshold;
            const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot(gt);
            if (gt) {
                row_dst[pos + ggml_cuda_popc(mask & lt_mask)] = col;
            }
            pos += ggml_cuda_popc(mask);
        }
        if (pos < k) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int col = r * 32 + lane;
                const bool eq = col < ncols && orig[r] == threshold;
                const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot(eq);
                const int idx = pos + ggml_cuda_popc(mask & lt_mask);
                if (eq && idx < k) {
                    row_dst[idx] = col;
                }
                pos += ggml_cuda_popc(mask);
                if (pos >= k) {
                    break;
                }
            }
        }
    }
}

static void top_k_warp_cuda(
        const float * src, int * dst, const int ncols, const int64_t nrows, const int k, cudaStream_t stream) {
    constexpr int     rows_per_block = 4;
    constexpr int64_t max_chunk_rows = (int64_t) INT32_MAX * rows_per_block;

    for (int64_t row_off = 0; row_off < nrows; row_off += max_chunk_rows) {
        const int64_t chunk_rows = std::min(max_chunk_rows, nrows - row_off);
        const dim3    block_dims(32, rows_per_block, 1);
        const dim3    grid_dims((unsigned int) ((chunk_rows + rows_per_block - 1) / rows_per_block), 1, 1);
        const float * src_chunk = src + (size_t) row_off * ncols;
        int *         dst_chunk = dst + (size_t) row_off * k;

        if (ncols <= 32) {
            top_k_warp_kernel<1, 32><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
        } else if (ncols <= 64) {
            top_k_warp_kernel<2, 32><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
        } else if (ncols <= 128) {
            if (k <= 16) {
                top_k_warp_kernel<4, 16><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            } else {
                top_k_warp_kernel<4, 32><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            }
        } else if (ncols <= 256) {
            if (k <= 8) {
                top_k_warp_kernel<8, 8><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            } else if (k <= 16) {
                top_k_warp_kernel<8, 16><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            } else {
                top_k_warp_kernel<8, 32><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            }
        } else {
            if (k <= 16) {
                top_k_warp_kernel<16, 16><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            } else {
                top_k_warp_kernel<16, 32><<<grid_dims, block_dims, 0, stream>>>(src_chunk, dst_chunk, ncols, chunk_rows, k);
            }
        }
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    if (ggml_cuda_info().devices[device].warp_size == 32 &&
        nrows > 0 && ncols > 0 && ncols <= 512 && k > 0 && k <= 32 && k <= ncols) {
        top_k_warp_cuda(src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

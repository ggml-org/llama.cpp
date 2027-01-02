#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

#include <cstdint>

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
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 0
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HGGC)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

// single-block fused radix select width limits (0 disables; not yet tuned on HIP/MUSA/HGGC)
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED 9216
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED_MANY_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED_MANY_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED_MANY_ROWS 65536
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED_MANY_ROWS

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

template<bool FIRST_PASS>
static __device__ __forceinline__ void top_k_radix_hist_acc(
        const float value,
        const uint32_t prefix,
        const uint32_t pmask,
        const int shift,
        const uint32_t bin_mask,
        int * __restrict__ hist) {
    const uint32_t key = top_k_float_to_ordered(value);
    if constexpr (FIRST_PASS) {
        atomicAdd(&hist[(key >> shift) & bin_mask], 1);
    } else if ((key & pmask) == prefix) {
        atomicAdd(&hist[(key >> shift) & bin_mask], 1);
    }
}

template<int BLOCK_SIZE, bool FIRST_PASS>
static __device__ __forceinline__ void top_k_radix_hist_pass(
        const float * __restrict__ row_src,
        const float4 * __restrict__ row_src4,
        const int head,
        const int ncols4,
        const int tail_beg,
        const int ncols,
        const uint32_t prefix,
        const uint32_t pmask,
        const int shift,
        const uint32_t bin_mask,
        int * __restrict__ hist) {
    const int tid = threadIdx.x;
    if (tid < head) {
        top_k_radix_hist_acc<FIRST_PASS>(row_src[tid], prefix, pmask, shift, bin_mask, hist);
    }
    for (int i = tid; i < ncols4; i += BLOCK_SIZE) {
        const float4 v = row_src4[i];
        top_k_radix_hist_acc<FIRST_PASS>(v.x, prefix, pmask, shift, bin_mask, hist);
        top_k_radix_hist_acc<FIRST_PASS>(v.y, prefix, pmask, shift, bin_mask, hist);
        top_k_radix_hist_acc<FIRST_PASS>(v.z, prefix, pmask, shift, bin_mask, hist);
        top_k_radix_hist_acc<FIRST_PASS>(v.w, prefix, pmask, shift, bin_mask, hist);
    }
    if (tid < ncols - tail_beg) {
        top_k_radix_hist_acc<FIRST_PASS>(row_src[tail_beg + tid], prefix, pmask, shift, bin_mask, hist);
    }
}

template<int width>
static __device__ __forceinline__ void top_k_radix_emit_warp(
        const bool match,
        const int col,
        const int lane,
        const ggml_cuda_thread_mask_t lane_mask_lt,
        int * s_greater,
        int * __restrict__ row_dst) {
    const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot(match);
    if (mask != 0) {
        int base_pos = 0;
        if (lane == 0) {
            base_pos = atomicAdd(s_greater, ggml_cuda_popc(mask));
        }
        base_pos = ggml_cuda_shfl(base_pos, 0, width);
        if (match) {
            row_dst[base_pos + ggml_cuda_popc(mask & lane_mask_lt)] = col;
        }
    }
}

// Single-block-per-row 3-pass (11+11+10-bit) radix select in shared memory.
// Eliminates temporary global histogram buffers and collapses 10 launches into 1.
template<int BLOCK_SIZE>
static __global__ void top_k_radix_fused_row(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    constexpr int MAX_BINS  = 2048;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE % warp_size == 0, "BLOCK_SIZE must be a multiple of warp_size");
    static_assert(MAX_BINS % BLOCK_SIZE == 0, "MAX_BINS must be a multiple of BLOCK_SIZE");
    static_assert(nwarps <= warp_size, "nwarps must not exceed warp_size");

    __shared__ int      hist[MAX_BINS];
    __shared__ int      warp_sums[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int      s_rank;
    __shared__ int      s_exact;
    __shared__ int      s_greater;

    const int64_t row  = blockIdx.x;
    const int     tid  = threadIdx.x;
    const int     lane = tid % warp_size;
    const int     warp = tid / warp_size;

    const float * row_src = src + row * ncols;
    int *         row_dst = dst + row * k;

    if (tid == 0) {
        s_greater = 0;
    }

    // Peel leading/trailing elements so the main histogram/gather loop uses aligned float4 loads.
    const int      misalign = (int) (((uintptr_t) row_src >> 2) & 3);
    const int      head     = misalign == 0 ? 0 : min(ncols, 4 - misalign);
    const int      ncols4   = (ncols - head) >> 2;
    const int      tail_beg = head + (ncols4 << 2);
    const float4 * row_src4 = (const float4 *) (row_src + head);

    constexpr int PASS_SHIFT[3] = { 21, 10,  0 };
    constexpr int PASS_BITS[3]  = { 11, 11, 10 };

    uint32_t prefix = 0;
    uint32_t pmask  = 0;
    int      rank   = k;
    bool     exact  = false;

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift    = PASS_SHIFT[pass];
        const int      nbins    = 1 << PASS_BITS[pass];
        const uint32_t bin_mask = (uint32_t) (nbins - 1);

        for (int b = tid; b < nbins; b += BLOCK_SIZE) {
            hist[b] = 0;
        }
        __syncthreads();

        if (pass == 0) {
            top_k_radix_hist_pass<BLOCK_SIZE, true>(
                row_src, row_src4, head, ncols4, tail_beg, ncols, prefix, pmask, shift, bin_mask, hist);
        } else {
            top_k_radix_hist_pass<BLOCK_SIZE, false>(
                row_src, row_src4, head, ncols4, tail_beg, ncols, prefix, pmask, shift, bin_mask, hist);
        }
        __syncthreads();

        // Parallel descending suffix scan over hist[nbins - 1 .. 0]
        const int bpt = nbins / BLOCK_SIZE;
        int tsum = 0;
        for (int j = 0; j < bpt; ++j) {
            tsum += hist[nbins - 1 - (tid * bpt + j)];
        }

        const int w_incl = warp_prefix_inclusive_sum<int, warp_size>(tsum);
        if (lane == warp_size - 1) {
            warp_sums[warp] = w_incl;
        }
        __syncthreads();

        if (warp == 0) {
            int ws = (lane < nwarps) ? warp_sums[lane] : 0;
            ws = warp_prefix_inclusive_sum<int, warp_size>(ws);
            if (lane < nwarps) {
                warp_sums[lane] = ws;
            }
        }
        __syncthreads();

        const int before_warp = (warp > 0) ? warp_sums[warp - 1] : 0;
        const int excl = before_warp + w_incl - tsum;
        const int incl = before_warp + w_incl;

        if (excl < rank && rank <= incl) {
            int rem = rank - excl;
            int bin = nbins - 1 - tid * bpt;
            for (int j = 0; j < bpt; ++j) {
                const int c = hist[bin];
                if (c >= rem) {
                    s_prefix = prefix | ((uint32_t) bin << shift);
                    s_pmask  = pmask  | (bin_mask << shift);
                    s_rank   = rem;
                    s_exact  = (c == rem) ? 1 : 0;
                    break;
                }
                rem -= c;
                --bin;
            }
        }
        __syncthreads();

        prefix = s_prefix;
        pmask  = s_pmask;
        rank   = s_rank;
        exact  = s_exact != 0;
        if (exact) {
            break;
        }
    }

    const uint32_t threshold = prefix;
    const ggml_cuda_thread_mask_t lane_mask_lt = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    // Exact bin: exactly k elements satisfy key >= threshold, no tie breaking needed.
    if (exact) {
        if (head > 0) {
            const bool m = tid < head && top_k_float_to_ordered(row_src[tid]) >= threshold;
            top_k_radix_emit_warp<warp_size>(m, tid, lane, lane_mask_lt, &s_greater, row_dst);
        }
        const int n_quad_iters = (ncols4 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (int iter = 0; iter < n_quad_iters; ++iter) {
            const int  i     = iter * BLOCK_SIZE + tid;
            const bool valid = i < ncols4;
            bool m0 = false, m1 = false, m2 = false, m3 = false;
            if (valid) {
                const float4 v = row_src4[i];
                m0 = top_k_float_to_ordered(v.x) >= threshold;
                m1 = top_k_float_to_ordered(v.y) >= threshold;
                m2 = top_k_float_to_ordered(v.z) >= threshold;
                m3 = top_k_float_to_ordered(v.w) >= threshold;
            }
            const int cnt = (int) m0 + (int) m1 + (int) m2 + (int) m3;
            if (ggml_cuda_any(cnt)) {
                const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
                int base_pos = 0;
                if (lane == warp_size - 1) {
                    base_pos = atomicAdd(&s_greater, incl);
                }
                base_pos = ggml_cuda_shfl(base_pos, warp_size - 1, warp_size);
                int pos = base_pos + incl - cnt;
                const int col0 = valid ? head + (i << 2) : 0;
                if (m0) { row_dst[pos++] = col0;     }
                if (m1) { row_dst[pos++] = col0 + 1; }
                if (m2) { row_dst[pos++] = col0 + 2; }
                if (m3) { row_dst[pos++] = col0 + 3; }
            }
        }
        if (tail_beg < ncols) {
            const bool valid = tid < ncols - tail_beg;
            const int  col   = valid ? tail_beg + tid : 0;
            const bool m     = valid && top_k_float_to_ordered(row_src[col]) >= threshold;
            top_k_radix_emit_warp<warp_size>(m, col, lane, lane_mask_lt, &s_greater, row_dst);
        }
        return;
    }

    // Ties at threshold: each warp owns a contiguous slice so ties are written in column order.
    const int64_t warp_cols  = ((int64_t) ncols + BLOCK_SIZE - 1) / BLOCK_SIZE * warp_size;
    const int64_t warp_begin = warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
        const int64_t  col   = tile + lane;
        const bool     valid = col < warp_end;
        const uint32_t key   = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
        top_k_radix_emit_warp<warp_size>(valid && key > threshold, (int) col, lane, lane_mask_lt, &s_greater, row_dst);
        if (valid && key == threshold) {
            nties++;
        }
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_sums[warp] = nties;
    }
    __syncthreads();

    int pos = 0;
    for (int w = 0; w < warp; ++w) {
        pos += warp_sums[w];
    }
    if (pos >= rank || nties == 0) {
        return;
    }

    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;
        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & lane_mask_lt);
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = (int) col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_fused_cuda(
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    if (nrows <= 0 || k <= 0) {
        return;
    }
    constexpr int     BLOCK_SIZE = 256;
    // HIP requires gridDim.x * blockDim.x < 2^32
    constexpr int64_t max_rows   = (int64_t) UINT32_MAX / BLOCK_SIZE;
    for (int64_t i = 0; i < nrows; i += max_rows) {
        const int iter_nrows = (int) std::min(max_rows, nrows - i);
        top_k_radix_fused_row<BLOCK_SIZE><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, k);
        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int nsm    = ggml_cuda_info().devices[device].nsm;
    constexpr size_t fused_smem = 2048 * sizeof(int) + 64;
    const bool use_fused = fused_smem <= ggml_cuda_info().devices[device].smpb &&
                           (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED ||
                            (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_RADIX_FUSED_MANY_ROWS &&
                             nrows >= 2 * (int64_t) nsm));
    if (use_fused) {
        top_k_radix_fused_cuda(src, dst, ncols, nrows, k, stream);
        return;
    }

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

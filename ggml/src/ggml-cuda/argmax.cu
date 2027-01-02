#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

// reduces (maxval, argmax) over the block, the result is valid in thread 0
static __device__ __forceinline__ void argmax_block_reduce(float & maxval, int & argmax) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }
}

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
    }
}

// long rows with few rows: the block (blockIdx.x, blockIdx.y) finds the maximum of the chunk blockIdx.x of the row blockIdx.y
static __global__ void argmax_f32_chunk(
        const float * __restrict__ x, float * __restrict__ chunk_max, int32_t * __restrict__ chunk_arg,
        const int32_t ncols, const int64_t s00, const int64_t s01, const int32_t chunk) {
    const int64_t row  = blockIdx.y;
    const int32_t col0 = blockIdx.x * chunk;
    const int32_t col1 = min(ncols, col0 + chunk);

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = col0 + threadIdx.x; col < col1; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        chunk_max[row * gridDim.x + blockIdx.x] = maxval;
        chunk_arg[row * gridDim.x + blockIdx.x] = argmax;
    }
}

// the maximum of the nchunks chunk maxima of the row blockIdx.x
static __global__ void argmax_f32_combine(
        const float * __restrict__ chunk_max, const int32_t * __restrict__ chunk_arg, int32_t * __restrict__ dst,
        const int32_t nchunks) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;

    for (int32_t i = threadIdx.x; i < nchunks; i += blockDim.x) {
        const float val = chunk_max[row * nchunks + i];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = chunk_arg[row * nchunks + i];
        }
    }

    argmax_block_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // with fewer rows than SMs one block per row leaves the GPU mostly idle: split long rows into chunks, for about 16 blocks per SM
    const int     nsm         = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int     chunk_block = 256;
    const int64_t min_chunk   = 4*chunk_block;
    const int64_t nchunks_max = std::min<int64_t>((ne00 + min_chunk - 1) / min_chunk, (16*nsm + nrows - 1) / nrows);
    if (nchunks_max > 1 && nrows < nsm && nrows <= 65535) {
        const int64_t chunk   = ((ne00 + nchunks_max - 1) / nchunks_max + chunk_block - 1) / chunk_block * chunk_block;
        const int64_t nchunks = (ne00 + chunk - 1) / chunk;
        GGML_ASSERT(ne00 <= INT32_MAX - chunk);
        ggml_cuda_pool_alloc<float>   max_alloc(ctx.pool(), nchunks * nrows);
        ggml_cuda_pool_alloc<int32_t> arg_alloc(ctx.pool(), nchunks * nrows);

        argmax_f32_chunk<<<dim3(nchunks, nrows, 1), chunk_block, 0, stream>>>(
            src0_d, max_alloc.get(), arg_alloc.get(), ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float), chunk);

        const int combine_threads = std::min<int64_t>(1024, (nchunks + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
        argmax_f32_combine<<<nrows, combine_threads, 0, stream>>>(max_alloc.get(), arg_alloc.get(), dst_d, nchunks);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}

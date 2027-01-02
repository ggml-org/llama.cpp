#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"
#include "sumrows.cuh"

#ifdef GGML_CUDA_USE_CUB
#include <cub/cub.cuh>
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

#include <algorithm>
#include <climits>
#include <cstdint>

void sum_f32_cuda(ggml_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream) {
#ifdef GGML_CUDA_USE_CUB
    size_t tmp_size = 0;
    DeviceReduce::Sum(nullptr,       tmp_size, x, dst, ne, stream);
    ggml_cuda_pool_alloc<uint8_t> tmp_alloc(pool, tmp_size);
    DeviceReduce::Sum(tmp_alloc.ptr, tmp_size, x, dst, ne, stream);
#else
    // Use (inefficient) sum_rows implementation as a fallback.
    // For AMD there is rocPRIM which could be used as a drop-in replacement via hipcub but this would require C++11 -> C++14.
    sum_rows_f32_cuda(x, dst, ne, 1, stream);
    GGML_UNUSED(pool);
#endif // GGML_CUDA_USE_CUB
}

static constexpr int CUDA_SUM_BLOCK_SIZE = 256;

static __global__ void sum_f32_strided(const char * x, float * dst, const uint32_t ne,
        const uint3 ne0, const uint3 ne1, const uint3 ne2,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3) {
    float sum = 0.0f;
    ggml_cuda_pdl_sync();
    for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < ne; i += gridDim.x*blockDim.x) {
        const uint2 dm0 = fast_div_modulo(i,     ne0);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2);
        const size_t offset = dm0.y*nb0 + dm1.y*nb1 + dm2.y*nb2 + dm2.x*nb3;
        sum += *(const float *) (x + offset);
    }

    __shared__ float shared[CUDA_SUM_BLOCK_SIZE / WARP_SIZE];
    sum = block_reduce<block_reduce_method::SUM, CUDA_SUM_BLOCK_SIZE>(sum, shared);
    if (threadIdx.x == 0) {
        dst[blockIdx.x] = sum;
    }
}

void ggml_cuda_op_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;

    const int64_t ne = ggml_nelements(src0);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    if (ggml_is_contiguously_allocated(src0)) {
        sum_f32_cuda(pool, src0_d, dst_d, ne, stream);
        return;
    }

    GGML_ASSERT(ne > 0 && ne <= INT_MAX);

    // At most 8 KiB of partial sums and 4096 values per thread at INT_MAX.
    constexpr int max_blocks = 2048;
    constexpr int chunk      = 4*CUDA_SUM_BLOCK_SIZE;
    const int blocks = std::min<int64_t>(max_blocks, (ne + chunk - 1)/chunk);
    ggml_cuda_pool_alloc<float> partials(pool);
    float * sums = blocks == 1 ? dst_d : partials.alloc(blocks);

    // Reduce in memory order to coalesce reads from permuted views.
    int dim[] = { 0, 1, 2, 3 };
    std::sort(dim, dim + 4, [src0](int a, int b) { return src0->nb[a] < src0->nb[b]; });

    const ggml_cuda_kernel_launch_params launch_params(blocks, CUDA_SUM_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(sum_f32_strided, launch_params, (const char *) src0_d, sums, (uint32_t) ne,
            init_fastdiv_values(src0->ne[dim[0]]), init_fastdiv_values(src0->ne[dim[1]]), init_fastdiv_values(src0->ne[dim[2]]),
            src0->nb[dim[0]], src0->nb[dim[1]], src0->nb[dim[2]], src0->nb[dim[3]]);

    if (blocks > 1) {
        sum_f32_cuda(pool, sums, dst_d, blocks, stream);
    }
}

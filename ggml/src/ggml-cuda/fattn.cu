#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#include <atomic>

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

static std::atomic<size_t> g_mapped_fa_max_scratch_override{0};

void ggml_cuda_set_mapped_fa_max_scratch(size_t max_bytes) {
    g_mapped_fa_max_scratch_override.store(max_bytes, std::memory_order_relaxed);
}

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, neither is an indexed bias
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !ggml_flash_attn_ext_bias_is_indexed(dst);
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // without Q head grouping tensor cores are only faster for sufficiently large matrices
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1] >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

#if !defined(GGML_USE_MUSA)
static bool ggml_cuda_mapped_prefill_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static bool ggml_cuda_mapped_prefill_layout_supported(const ggml_tensor * t) {
    if (!ggml_cuda_mapped_prefill_type_supported(t->type)) {
        return false;
    }
    const size_t bs = ggml_blck_size(t->type);
    const size_t ts = ggml_type_size(t->type);
    return t->nb[2] * bs == (size_t)t->ne[0] * ts &&
           t->nb[1] == (size_t)t->ne[2] * t->nb[2] &&
           (t->ne[0] * t->ne[2]) % 4 == 0;
}

static bool ggml_cuda_mapped_prefill_supported(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!K || !V || dst->src[6] != nullptr) {
        return false;
    }
    if (!ggml_cuda_tensor_is_mapped(K) && !ggml_cuda_tensor_is_mapped(V)) {
        return false;
    }
    const bool v_is_k_view = V->view_src &&
        (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs)) &&
        V->type == K->type && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2];
    return ggml_cuda_mapped_prefill_layout_supported(K) &&
           (v_is_k_view || ggml_cuda_mapped_prefill_layout_supported(V));
}

static bool ggml_cuda_mapped_kv_rows_use_multi_slice(const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    if (kv_rows == nullptr || mask == nullptr) {
        return false;
    }
    const int64_t n_seq = Q->ne[3];
    return n_seq > 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
           kv_rows->ne[1] == n_seq && kv_rows->nb[1] == (size_t)kv_rows->ne[0] * sizeof(int32_t);
}

static bool ggml_cuda_flash_attn_ext_uses_mapped_prefill(const ggml_tensor * dst, const best_fattn_kernel kernel) {
    return ggml_cuda_mapped_prefill_supported(dst) &&
           (dst->src[5] == nullptr || dst->src[0]->ne[1] > 1 || dst->src[0]->ne[3] > 1 || kernel != BEST_FATTN_KERNEL_VEC);
}
#endif // !defined(GGML_USE_MUSA)

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

#if !defined(GGML_USE_MUSA)
    // skip permanent full-cache F16 scratch reservation when mapped prefill or compact vec decode handles the op
    if (ggml_cuda_mapped_prefill_supported(dst)) {
        return ggml_nbytes(dst);
    }
#endif // !defined(GGML_USE_MUSA)

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

static void ggml_cuda_flash_attn_ext_dispatch_kernel(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const best_fattn_kernel kernel) {
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

#if !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void dequantize_V_f32_4(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const float * x = (const float *) vx + i0;
    float * d = (float *) dst;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        d[l] = x[l];
    }
}

template <dequantize_V_t dequant_fn>
static __global__ void gather_dequant_rows_to_f16(
        const char * __restrict__ src,
        half * __restrict__ dst,
        const int32_t * __restrict__ indices,
        const int n_live,
        const int n_live_pad,
        const int n_elems,
        const size_t src_row_bytes) {
#ifdef FP16_AVAILABLE
    const int r = blockIdx.x;
    if (r >= n_live_pad) {
        return;
    }
    half2 * drow = (half2 *)(dst + (size_t)r * n_elems);
    const int n_quads = n_elems / 4;
    const int32_t src_row = (r < n_live) ? (indices ? indices[r] : r) : -1;
    if (src_row < 0) {
        const half2 zero = __float22half2_rn(make_float2(0.0f, 0.0f));
        for (int q = threadIdx.x; q < n_quads; q += blockDim.x) {
            drow[2*q + 0] = zero;
            drow[2*q + 1] = zero;
        }
        return;
    }
    const void * srow = src + (size_t)src_row * src_row_bytes;
    for (int q = threadIdx.x; q < n_quads; q += blockDim.x) {
        float tmp[4];
        dequant_fn(srow, tmp, (int64_t)q * 4);
        drow[2*q + 0] = __float22half2_rn(make_float2(tmp[0], tmp[1]));
        drow[2*q + 1] = __float22half2_rn(make_float2(tmp[2], tmp[3]));
    }
#else
    GGML_UNUSED_VARS(src, dst, indices, n_live, n_live_pad, n_elems, src_row_bytes);
    NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
}

static __global__ void gather_mask_rows_f16(
        const half * __restrict__ mask_base,
        half * __restrict__ dst_mask,
        const int32_t * __restrict__ indices,
        const int n_live,
        const int n_live_pad,
        const int nq_cur,
        const int64_t s31,
        const int64_t s32) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    const int h = blockIdx.z;
    if (r >= n_live_pad || q >= nq_cur) {
        return;
    }
    const size_t dst_idx = ((size_t)h * nq_cur + q) * n_live_pad + r;
    if (r >= n_live) {
        dst_mask[dst_idx] = __float2half(-INFINITY);
    } else {
        const int32_t src_col = indices ? indices[r] : r;
        dst_mask[dst_idx] = mask_base[h * s32 + q * s31 + src_col];
    }
}

static __global__ void flash_attn_mask_mark_live_cols(
        const half * __restrict__ mask_base,
        uint8_t * __restrict__ live_flags,
        int32_t * __restrict__ block_counts,
        const int n_kv,
        const int nq_cur,
        const int64_t s31) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    const int col = blockIdx.x * blockDim.x + tid;
    bool live = false;
    if (col < n_kv) {
        for (int q = 0; q < nq_cur; ++q) {
            if (isfinite(__half2float(mask_base[q * s31 + col]))) {
                live = true;
                break;
            }
        }
        live_flags[col] = live ? 1 : 0;
    }
    const ggml_cuda_thread_mask_t mask_w = ggml_cuda_ballot((int) live);
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    __shared__ int warp_counts[256 / warp_size];
    if (lane == 0) {
        warp_counts[warp] = ggml_cuda_popc(mask_w);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int w = 0; w < 256 / warp_size; ++w) {
            sum += warp_counts[w];
        }
        block_counts[blockIdx.x] = sum;
    }
}

static __global__ void flash_attn_prefix_sum_blocks(
        const int32_t * __restrict__ block_counts,
        int32_t * __restrict__ block_offsets,
        int32_t * __restrict__ total_count,
        const int n_blocks) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int b = 0; b < n_blocks; ++b) {
            block_offsets[b] = acc;
            acc += block_counts[b];
        }
        total_count[0] = acc;
    }
}

static __global__ void flash_attn_mask_compact_live_cols(
        const uint8_t * __restrict__ live_flags,
        const int32_t * __restrict__ block_offsets,
        int32_t * __restrict__ indices,
        int32_t * __restrict__ row_remap,
        const int n_kv) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int col  = blockIdx.x * blockDim.x + tid;

    const bool live = (col < n_kv) && (live_flags[col] != 0);
    const ggml_cuda_thread_mask_t mask_w = ggml_cuda_ballot((int) live);
    __shared__ int warp_offsets[256 / warp_size];
    if (lane == 0) {
        warp_offsets[warp] = ggml_cuda_popc(mask_w);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = block_offsets[blockIdx.x];
        for (int w = 0; w < 256 / warp_size; ++w) {
            const int c = warp_offsets[w];
            warp_offsets[w] = acc;
            acc += c;
        }
    }
    __syncthreads();
    if (live) {
        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        const int dst = warp_offsets[warp] + ggml_cuda_popc(mask_w & lane_mask);
        indices[dst] = col;
        if (row_remap != nullptr) {
            row_remap[col] = dst;
        }
    }
}

static __global__ void flash_attn_kv_rows_mark_live(
        const int32_t * __restrict__ kv_rows,
        uint8_t * __restrict__ live_flags,
        const int64_t total,
        const int32_t n_kv) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int32_t r = kv_rows[idx];
    if (r >= 0 && r < n_kv) {
        live_flags[r] = 1;
    }
}

static __global__ void flash_attn_flags_count_blocks(
        const uint8_t * __restrict__ live_flags,
        int32_t * __restrict__ block_counts,
        const int n_kv) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int col  = blockIdx.x * blockDim.x + tid;

    const bool live = (col < n_kv) && (live_flags[col] != 0);
    const ggml_cuda_thread_mask_t mask_w = ggml_cuda_ballot((int) live);
    __shared__ int warp_counts[256 / warp_size];
    if (lane == 0) {
        warp_counts[warp] = ggml_cuda_popc(mask_w);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int w = 0; w < 256 / warp_size; ++w) {
            sum += warp_counts[w];
        }
        block_counts[blockIdx.x] = sum;
    }
}

static __global__ void flash_attn_kv_rows_remap(
        const int32_t * __restrict__ src_rows,
        const int32_t * __restrict__ row_remap,
        int32_t * __restrict__ dst_rows,
        const int64_t total,
        const int32_t n_kv) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int32_t r = src_rows[idx];
    dst_rows[idx] = (r >= 0 && r < n_kv) ? row_remap[r] : -1;
}

struct mapped_scratch_budget {
    int64_t max_kv_rows      = 256;
    size_t  max_kv_scratch   = 0;
    size_t  max_mask_scratch = 0;
    size_t  avail_vram       = 0;
    bool    is_override      = false;
};

static mapped_scratch_budget compute_mapped_scratch_budget(
        ggml_cuda_pool & pool,
        size_t kv_f16_row_bytes) {
    mapped_scratch_budget res;
    const size_t override_bytes = g_mapped_fa_max_scratch_override.load(std::memory_order_relaxed);
    if (override_bytes > 0) {
        res.max_kv_scratch   = override_bytes;
        res.max_mask_scratch = std::max<size_t>(1ULL << 20, override_bytes / 4);
        res.avail_vram       = override_bytes;
        res.is_override      = true;
    } else {
        size_t free_vram = 0;
        size_t total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
            (void)cudaGetLastError();
            free_vram = 256ULL << 20;
        }
        // scale transient scratch from available VRAM (including reusable pool pages) while keeping >= 256 MiB headroom
        const size_t avail_vram = free_vram + pool.get_free_size();
        const size_t headroom   = std::max<size_t>(256ULL << 20, avail_vram / 5);
        const size_t budget     = avail_vram > headroom ? (avail_vram - headroom) : (avail_vram / 8);
        res.max_kv_scratch      = std::min<size_t>(1024ULL << 20, std::max<size_t>(16ULL << 20, budget));
        res.max_mask_scratch    = std::min<size_t>(64ULL << 20,   std::max<size_t>(4ULL << 20,  res.max_kv_scratch / 4));
        res.avail_vram          = avail_vram;
    }
    res.max_kv_rows = std::max<int64_t>(256, (int64_t)((res.max_kv_scratch / std::max<size_t>(1, kv_f16_row_bytes)) & ~255ULL));
    return res;
}

static void log_mapped_prefill_split(
        int device,
        const mapped_scratch_budget & budget,
        int32_t n_live,
        int64_t group_before,
        int64_t group_after) {
    static std::atomic<bool> warned_split{false};
    if (!budget.is_override && !warned_split.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN(GGML_CUDA_NAME "%d: mapped KV prefill splitting macro-group (%lld -> %lld) due to tight VRAM "
                      "(need %d rows, scratch cap %lld rows / %.1f MiB, avail %.1f MiB); freeing VRAM avoids repeated PCIe gathers\n",
                      device, (long long)group_before, (long long)group_after, n_live,
                      (long long)budget.max_kv_rows, budget.max_kv_scratch / 1048576.0, budget.avail_vram / 1048576.0);
    } else {
        GGML_LOG_DEBUG(GGML_CUDA_NAME "%d: mapped KV prefill splitting macro-group (%lld -> %lld, need %d rows, cap %lld rows / %.1f MiB, avail %.1f MiB)\n",
                       device, (long long)group_before, (long long)group_after, n_live,
                       (long long)budget.max_kv_rows, budget.max_kv_scratch / 1048576.0, budget.avail_vram / 1048576.0);
    }
}

static constexpr int32_t MAPPED_RAW_STAGE_CHUNK = 16384;

static void launch_dequant_rows_to_f16(
        ggml_type type,
        const char * dequant_src,
        half * dst_f16,
        const int32_t * dequant_indices,
        int n_live,
        int n_live_pad,
        int n_elems,
        size_t row_bytes,
        cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_F32:
            gather_dequant_rows_to_f16<dequantize_V_f32_4><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_BF16:
            gather_dequant_rows_to_f16<dequantize_V_bf16<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_F8_E4M3:
            gather_dequant_rows_to_f16<dequantize_V_f8_e4m3<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_Q4_0:
            gather_dequant_rows_to_f16<dequantize_V_q4_0<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_Q4_1:
            gather_dequant_rows_to_f16<dequantize_V_q4_1<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_Q5_0:
            gather_dequant_rows_to_f16<dequantize_V_q5_0<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_Q5_1:
            gather_dequant_rows_to_f16<dequantize_V_q5_1<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        case GGML_TYPE_Q8_0:
            gather_dequant_rows_to_f16<dequantize_V_q8_0<float, 4>><<<n_live_pad, 128, 0, stream>>>(
                dequant_src, dst_f16, dequant_indices, n_live, n_live_pad, n_elems, row_bytes);
            break;
        default:
            GGML_ABORT("mapped KV gather_dequant_to_f16: unsupported KV type %s", ggml_type_name(type));
    }
    CUDA_CHECK(cudaGetLastError());
}

static void launch_gather_dequant_to_f16(
        const ggml_tensor * src,
        const char * src_base,
        half * dst_f16,
        char * raw_scratch,
        const int32_t * indices,
        int n_live,
        int n_live_pad,
        cudaStream_t stream) {
    const int n_elems = (int)(src->ne[0] * src->ne[2]);
    const size_t row_bytes = src->nb[1];
    GGML_ASSERT(n_elems % 4 == 0);
    GGML_ASSERT(row_bytes == (size_t)src->ne[2] * src->nb[2]);

    // F16 KV: direct DMA copy when contiguous, or coalesced 16-byte gather when sparse
    if (src->type == GGML_TYPE_F16) {
        if (indices == nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(dst_f16, src_base, (size_t)n_live * row_bytes, cudaMemcpyDefault, stream));
        } else {
            launch_gather_kv_rows_raw(src_base, (char *)dst_f16, indices, n_live, row_bytes, stream);
        }
        if (n_live_pad > n_live) {
            CUDA_CHECK(cudaMemsetAsync(dst_f16 + (size_t)n_live * n_elems, 0, (size_t)(n_live_pad - n_live) * n_elems * sizeof(half), stream));
        }
        return;
    }

    // stage raw quantized rows into VRAM in fixed-size chunks before dequantizing from VRAM
    if (raw_scratch != nullptr) {
        for (int r0 = 0; r0 < n_live; r0 += MAPPED_RAW_STAGE_CHUNK) {
            const int n_cur = std::min<int>(MAPPED_RAW_STAGE_CHUNK, n_live - r0);
            if (indices == nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(raw_scratch, src_base + (size_t)r0 * row_bytes, (size_t)n_cur * row_bytes, cudaMemcpyDefault, stream));
            } else {
                launch_gather_kv_rows_raw(src_base, raw_scratch, indices + r0, n_cur, row_bytes, stream);
            }
            launch_dequant_rows_to_f16(src->type, raw_scratch, dst_f16 + (size_t)r0 * n_elems, nullptr, n_cur, n_cur, n_elems, row_bytes, stream);
        }
        if (n_live_pad > n_live) {
            CUDA_CHECK(cudaMemsetAsync(dst_f16 + (size_t)n_live * n_elems, 0, (size_t)(n_live_pad - n_live) * n_elems * sizeof(half), stream));
        }
        return;
    }

    launch_dequant_rows_to_f16(src->type, src_base, dst_f16, indices, n_live, n_live_pad, n_elems, row_bytes, stream);
}

static void ggml_cuda_flash_attn_ext_mapped_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs)) &&
                             V->type == K->type && V->nb[1] == K->nb[1] && V->nb[2] == K->nb[2];

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    const int64_t n_q       = Q->ne[1];
    const int64_t n_seq     = Q->ne[3];
    const int64_t n_kv      = K->ne[1];
    const int64_t n_k_elems = K->ne[0] * K->ne[2];
    const int64_t n_v_elems = V->ne[0] * V->ne[2];
    const int64_t n_mask_h  = mask ? mask->ne[2] : 1;
    const size_t max_raw_row = std::max(
        K->type != GGML_TYPE_F16 ? K->nb[1] : (size_t)0,
        (!V_is_K_view && V->type != GGML_TYPE_F16) ? V->nb[1] : (size_t)0);

    const size_t kv_f16_row_bytes = (size_t)(n_k_elems + (V_is_K_view ? 0 : n_v_elems)) * sizeof(half);
    const int32_t n_blocks        = (int32_t)((n_kv + 255) / 256);

    if (kv_rows != nullptr) {
        const int32_t n_live_in = (int32_t)kv_rows->ne[0];

        // Multi-slice shared-KV kv_rows (e.g. grouped QSA prefill): deduplicate across slices and DMA or remap once per macro-group
        if (ggml_cuda_mapped_kv_rows_use_multi_slice(dst)) {
            const mapped_scratch_budget budget = compute_mapped_scratch_budget(pool, kv_f16_row_bytes);
            const int64_t max_kv_rows = budget.max_kv_rows;

            ggml_cuda_pool_alloc<uint8_t> live_flags(pool, (size_t)n_kv);
            ggml_cuda_pool_alloc<int32_t> block_meta(pool, (size_t)n_blocks * 2 + 1);
            ggml_cuda_pool_alloc<int32_t> indices_buf(pool, (size_t)n_kv);

            int64_t s0 = 0;
            int64_t g_macro = n_seq;
            while (s0 < n_seq) {
                const int64_t ns_cur = std::min<int64_t>(g_macro, n_seq - s0);
                const int64_t total_rows = ns_cur * n_live_in;
                const int32_t * src_rows = (const int32_t *)kv_rows->data + s0 * n_live_in;

                int32_t * d_block_counts  = block_meta.ptr;
                int32_t * d_block_offsets = d_block_counts + n_blocks;
                int32_t * d_total_count   = d_block_offsets + n_blocks;

                CUDA_CHECK(cudaMemsetAsync(live_flags.ptr, 0, (size_t)n_kv * sizeof(uint8_t), stream));
                if (total_rows > 0) {
                    flash_attn_kv_rows_mark_live<<<(unsigned int)((total_rows + 255) / 256), 256, 0, stream>>>(
                        src_rows, live_flags.ptr, total_rows, (int32_t)n_kv);
                    CUDA_CHECK(cudaGetLastError());
                }
                flash_attn_flags_count_blocks<<<n_blocks, 256, 0, stream>>>(
                    live_flags.ptr, d_block_counts, (int)n_kv);
                CUDA_CHECK(cudaGetLastError());
                flash_attn_prefix_sum_blocks<<<1, 1, 0, stream>>>(
                    d_block_counts, d_block_offsets, d_total_count, n_blocks);
                CUDA_CHECK(cudaGetLastError());

                int32_t n_unique = 0;
                CUDA_CHECK(cudaMemcpyAsync(&n_unique, d_total_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (n_unique > max_kv_rows && ns_cur > 1) {
                    const int64_t next_macro = std::max<int64_t>(1, ns_cur / 2);
                    log_mapped_prefill_split(ctx.device, budget, n_unique, ns_cur, next_macro);
                    g_macro = next_macro;
                    continue;
                }

                if (n_unique == 0) {
                    char * dst_ptr = (char *)dst->data + s0 * dst->nb[3];
                    CUDA_CHECK(cudaMemsetAsync(dst_ptr, 0, (size_t)ns_cur * dst->nb[3], stream));
                    s0 += ns_cur;
                    continue;
                }

                // when most of the window is live and fits in scratch, DMA contiguously and keep original kv_rows
                const bool dense_dma = ((int64_t)n_unique * 2 >= n_kv && n_kv <= max_kv_rows);
                const int32_t n_tile_rows = dense_dma ? (int32_t)n_kv : n_unique;

                {
                    ggml_cuda_pool_alloc<half> K_tile_f16(pool, (size_t)n_tile_rows * n_k_elems);
                    ggml_cuda_pool_alloc<half> V_tile_f16(pool);
                    if (!V_is_K_view) {
                        V_tile_f16.alloc((size_t)n_tile_rows * n_v_elems);
                    }

                    ggml_cuda_pool_alloc<int32_t> remapped_rows(pool);
                    if (!dense_dma) {
                        remapped_rows.alloc((size_t)total_rows);
                        ggml_cuda_pool_alloc<int32_t> row_remap(pool, (size_t)n_kv);
                        flash_attn_mask_compact_live_cols<<<n_blocks, 256, 0, stream>>>(
                            live_flags.ptr, d_block_offsets, indices_buf.ptr, row_remap.ptr, (int)n_kv);
                        CUDA_CHECK(cudaGetLastError());

                        if (total_rows > 0) {
                            flash_attn_kv_rows_remap<<<(unsigned int)((total_rows + 255) / 256), 256, 0, stream>>>(
                                src_rows, row_remap.ptr, remapped_rows.ptr, total_rows, (int32_t)n_kv);
                            CUDA_CHECK(cudaGetLastError());
                        }
                    }

                    const int32_t * gather_indices = dense_dma ? nullptr : indices_buf.ptr;
                    {
                        ggml_cuda_pool_alloc<char> raw_scratch(pool);
                        if (max_raw_row > 0) {
                            raw_scratch.alloc((size_t)std::min<int32_t>(n_tile_rows, MAPPED_RAW_STAGE_CHUNK) * max_raw_row);
                        }
                        launch_gather_dequant_to_f16(K, (const char *)K->data, K_tile_f16.ptr, raw_scratch.ptr, gather_indices, n_tile_rows, n_tile_rows, stream);
                        if (!V_is_K_view) {
                            launch_gather_dequant_to_f16(V, (const char *)V->data, V_tile_f16.ptr, raw_scratch.ptr, gather_indices, n_tile_rows, n_tile_rows, stream);
                        }
                    }

                    ggml_tensor sub_Q = *Q;
                    sub_Q.ne[3]    = ns_cur;
                    sub_Q.data     = (char *)Q->data + s0 * Q->nb[3];
                    sub_Q.view_src = nullptr;

                    ggml_tensor sub_K = *K;
                    sub_K.type     = GGML_TYPE_F16;
                    sub_K.ne[1]    = n_tile_rows;
                    sub_K.ne[3]    = 1;
                    sub_K.nb[0]    = sizeof(half);
                    sub_K.nb[2]    = (size_t)K->ne[0] * sizeof(half);
                    sub_K.nb[1]    = (size_t)K->ne[2] * sub_K.nb[2];
                    sub_K.nb[3]    = (size_t)n_tile_rows * sub_K.nb[1];
                    sub_K.data     = K_tile_f16.ptr;
                    sub_K.view_src = nullptr;
                    sub_K.buffer   = nullptr;

                    ggml_tensor sub_V = *V;
                    sub_V.type      = GGML_TYPE_F16;
                    sub_V.ne[1]     = n_tile_rows;
                    sub_V.ne[3]     = 1;
                    sub_V.nb[0]     = sizeof(half);
                    if (V_is_K_view) {
                        sub_V.nb[2] = sub_K.nb[2];
                        sub_V.nb[1] = sub_K.nb[1];
                        sub_V.nb[3] = sub_K.nb[3];
                    } else {
                        sub_V.nb[2] = (size_t)V->ne[0] * sizeof(half);
                        sub_V.nb[1] = (size_t)V->ne[2] * sub_V.nb[2];
                        sub_V.nb[3] = (size_t)n_tile_rows * sub_V.nb[1];
                    }
                    sub_V.data      = V_is_K_view ? K_tile_f16.ptr : V_tile_f16.ptr;
                    sub_V.view_src  = V_is_K_view ? &sub_K : nullptr;
                    sub_V.view_offs = 0;
                    sub_V.buffer    = nullptr;

                    ggml_tensor sub_mask = *mask;
                    sub_mask.ne[3]    = mask->ne[3] == 1 ? 1 : ns_cur;
                    sub_mask.data     = (char *)mask->data + (mask->ne[3] == 1 ? 0 : s0 * mask->nb[3]);
                    sub_mask.view_src = nullptr;
                    sub_mask.buffer   = nullptr;

                    ggml_tensor sub_kv_rows = *kv_rows;
                    sub_kv_rows.ne[1]    = ns_cur;
                    sub_kv_rows.data     = dense_dma ? (void *)src_rows : (void *)remapped_rows.ptr;
                    sub_kv_rows.view_src = nullptr;
                    sub_kv_rows.buffer   = nullptr;

                    ggml_tensor sub_dst = *dst;
                    sub_dst.ne[3]  = ns_cur;
                    sub_dst.data   = (char *)dst->data + s0 * dst->nb[3];
                    sub_dst.src[0] = &sub_Q;
                    sub_dst.src[1] = &sub_K;
                    sub_dst.src[2] = &sub_V;
                    sub_dst.src[3] = &sub_mask;
                    sub_dst.src[5] = &sub_kv_rows;
                    int32_t zero_n_kv_max = 0;
                    memcpy((char *)sub_dst.op_params + 4 * sizeof(int32_t), &zero_n_kv_max, sizeof(int32_t));

                    ggml_cuda_flash_attn_ext_dispatch_kernel(ctx, &sub_dst, ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), &sub_dst));
                }

                s0 += ns_cur;
            }
            return;
        }

        // Single-slice or non-shared kv_rows compact path (zero D2H sync, CUDA-graph safe)
        const int32_t n_live     = n_live_in;
        const int32_t n_live_pad = std::max<int32_t>(256, (n_live + 255) & ~255);
        ggml_cuda_pool_alloc<half> K_tile_f16(pool, (size_t)n_live_pad * n_k_elems);
        ggml_cuda_pool_alloc<half> V_tile_f16(pool);
        if (!V_is_K_view) {
            V_tile_f16.alloc((size_t)n_live_pad * n_v_elems);
        }
        ggml_cuda_pool_alloc<half> mask_tile(pool);
        if (mask != nullptr && n_live_pad != n_live) {
            mask_tile.alloc((size_t)n_live_pad * n_q * n_mask_h);
        }
        ggml_cuda_pool_alloc<char> raw_scratch(pool);
        if (max_raw_row > 0) {
            raw_scratch.alloc((size_t)std::min<int32_t>(n_live, MAPPED_RAW_STAGE_CHUNK) * max_raw_row);
        }
        const int64_t s31 = mask ? (mask->nb[1] / sizeof(half)) : 0;
        const int64_t s32 = mask ? (mask->nb[2] / sizeof(half)) : 0;
        const int64_t s33 = mask ? (mask->nb[3] / sizeof(half)) : 0;

        for (int64_t seq = 0; seq < n_seq; ++seq) {
            const char * K_seq = (const char *)K->data + (seq % K->ne[3]) * K->nb[3];
            const char * V_seq = (const char *)V->data + (seq % V->ne[3]) * V->nb[3];
            const int32_t * rows_seq = (const int32_t *)((const char *)kv_rows->data + (seq % kv_rows->ne[1]) * kv_rows->nb[1]);
            launch_gather_dequant_to_f16(K, K_seq, K_tile_f16.ptr, raw_scratch.ptr, rows_seq, n_live, n_live_pad, stream);
            if (!V_is_K_view) {
                launch_gather_dequant_to_f16(V, V_seq, V_tile_f16.ptr, raw_scratch.ptr, rows_seq, n_live, n_live_pad, stream);
            }

            ggml_tensor sub_Q = *Q;
            sub_Q.ne[3]    = 1;
            sub_Q.data     = (char *)Q->data + seq * Q->nb[3];
            sub_Q.view_src = nullptr;

            ggml_tensor sub_K = *K;
            sub_K.type     = GGML_TYPE_F16;
            sub_K.ne[1]    = n_live_pad;
            sub_K.ne[3]    = 1;
            sub_K.nb[0]    = sizeof(half);
            sub_K.nb[2]    = (size_t)K->ne[0] * sizeof(half);
            sub_K.nb[1]    = (size_t)K->ne[2] * sub_K.nb[2];
            sub_K.nb[3]    = (size_t)n_live_pad * sub_K.nb[1];
            sub_K.data     = K_tile_f16.ptr;
            sub_K.view_src = nullptr;
            sub_K.buffer   = nullptr;

            ggml_tensor sub_V = *V;
            sub_V.type      = GGML_TYPE_F16;
            sub_V.ne[1]     = n_live_pad;
            sub_V.ne[3]     = 1;
            sub_V.nb[0]     = sizeof(half);
            if (V_is_K_view) {
                sub_V.nb[2] = sub_K.nb[2];
                sub_V.nb[1] = sub_K.nb[1];
                sub_V.nb[3] = sub_K.nb[3];
            } else {
                sub_V.nb[2] = (size_t)V->ne[0] * sizeof(half);
                sub_V.nb[1] = (size_t)V->ne[2] * sub_V.nb[2];
                sub_V.nb[3] = (size_t)n_live_pad * sub_V.nb[1];
            }
            sub_V.data      = V_is_K_view ? K_tile_f16.ptr : V_tile_f16.ptr;
            sub_V.view_src  = V_is_K_view ? &sub_K : nullptr;
            sub_V.view_offs = 0;
            sub_V.buffer    = nullptr;

            ggml_tensor sub_mask;
            if (mask != nullptr) {
                sub_mask = *mask;
                sub_mask.ne[0] = n_live_pad;
                sub_mask.ne[1] = n_q;
                sub_mask.ne[2] = n_mask_h;
                sub_mask.ne[3] = 1;
                if (n_live_pad != n_live) {
                    const half * mask_base = (const half *)mask->data + (seq % mask->ne[3]) * s33;
                    const dim3 grid((n_live_pad + 255) / 256, (int)n_q, (int)n_mask_h);
                    gather_mask_rows_f16<<<grid, 256, 0, stream>>>(
                        mask_base, mask_tile.ptr, nullptr, n_live, n_live_pad, (int)n_q, s31, s32);
                    CUDA_CHECK(cudaGetLastError());
                    sub_mask.nb[0] = sizeof(half);
                    sub_mask.nb[1] = (size_t)n_live_pad * sizeof(half);
                    sub_mask.nb[2] = (size_t)n_q * sub_mask.nb[1];
                    sub_mask.nb[3] = (size_t)n_mask_h * sub_mask.nb[2];
                    sub_mask.data  = mask_tile.ptr;
                } else {
                    sub_mask.data = (char *)mask->data + (seq % mask->ne[3]) * mask->nb[3];
                }
                sub_mask.view_src = nullptr;
                sub_mask.buffer   = nullptr;
            }

            ggml_tensor sub_dst = *dst;
            sub_dst.ne[3]  = 1;
            sub_dst.data   = (char *)dst->data + seq * dst->nb[3];
            sub_dst.src[0] = &sub_Q;
            sub_dst.src[1] = &sub_K;
            sub_dst.src[2] = &sub_V;
            sub_dst.src[3] = mask ? &sub_mask : nullptr;
            sub_dst.src[5] = nullptr;
            int32_t zero_n_kv_max = 0;
            memcpy((char *)sub_dst.op_params + 4 * sizeof(int32_t), &zero_n_kv_max, sizeof(int32_t));

            ggml_cuda_flash_attn_ext_dispatch_kernel(ctx, &sub_dst, ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), &sub_dst));
        }
        return;
    }

    // gather each distinct live KV row once per ubatch (or macro-group if bounded by transient VRAM cap)
    const int32_t n_kv_max_query = ggml_get_op_params_i32(dst, 4);
    const bool can_compact_mask  = (mask != nullptr) && (mask->ne[2] == 1) && (mask->ne[0] == n_kv);

    const mapped_scratch_budget budget = compute_mapped_scratch_budget(pool, kv_f16_row_bytes);
    const int64_t max_kv_rows          = budget.max_kv_rows;
    const size_t  max_mask_scratch     = budget.max_mask_scratch;

    ggml_cuda_pool_alloc<uint8_t> live_flags(pool);
    ggml_cuda_pool_alloc<int32_t> block_meta(pool);
    ggml_cuda_pool_alloc<int32_t> indices_buf(pool);
    if (can_compact_mask) {
        live_flags.alloc((size_t)n_kv);
        block_meta.alloc((size_t)n_blocks * 2 + 1);
        indices_buf.alloc((size_t)n_kv);
    }

    const int64_t s31 = mask ? (mask->nb[1] / sizeof(half)) : 0;
    const int64_t s32 = mask ? (mask->nb[2] / sizeof(half)) : 0;
    const int64_t s33 = mask ? (mask->nb[3] / sizeof(half)) : 0;

    for (int64_t seq = 0; seq < n_seq; ++seq) {
        const char * K_seq = (const char *)K->data + (seq % K->ne[3]) * K->nb[3];
        const char * V_seq = (const char *)V->data + (seq % V->ne[3]) * V->nb[3];

        int64_t q0 = 0;
        int64_t g_macro = n_q;
        while (q0 < n_q) {
            int64_t nq_cur = std::min<int64_t>(g_macro, n_q - q0);
            int32_t n_live = (int32_t)n_kv;

            if (can_compact_mask) {
                int32_t * d_block_counts  = block_meta.ptr;
                int32_t * d_block_offsets = d_block_counts + n_blocks;
                int32_t * d_total_count   = d_block_offsets + n_blocks;
                const half * mask_base    = (const half *)mask->data + (seq % mask->ne[3]) * s33 + q0 * s31;

                flash_attn_mask_mark_live_cols<<<n_blocks, 256, 0, stream>>>(
                    mask_base, live_flags.ptr, d_block_counts, (int)n_kv, (int)nq_cur, s31);
                CUDA_CHECK(cudaGetLastError());
                flash_attn_prefix_sum_blocks<<<1, 1, 0, stream>>>(
                    d_block_counts, d_block_offsets, d_total_count, n_blocks);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpyAsync(&n_live, d_total_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                if (n_live > max_kv_rows && nq_cur > 8) {
                    const int64_t next_macro = std::max<int64_t>(8, nq_cur / 2);
                    log_mapped_prefill_split(ctx.device, budget, n_live, nq_cur, next_macro);
                    g_macro = next_macro;
                    continue;
                }
            }

            if (n_live == 0) {
                char * dst_ptr = (char *)dst->data + seq * dst->nb[3] + q0 * dst->nb[2];
                CUDA_CHECK(cudaMemsetAsync(dst_ptr, 0, (size_t)nq_cur * dst->nb[2], stream));
                q0 += nq_cur;
                continue;
            }

            // when most of the window is live and fits in scratch, copy contiguously via DMA and reuse the original mask
            const bool dense_dma = !can_compact_mask || ((int64_t)n_live * 2 >= n_kv && n_kv <= max_kv_rows);
            if (dense_dma) {
                n_live = (int32_t)n_kv;
            }
            const bool use_indices = can_compact_mask && !dense_dma && (n_live < n_kv);
            if (use_indices) {
                const int32_t * d_block_offsets = block_meta.ptr + n_blocks;
                flash_attn_mask_compact_live_cols<<<n_blocks, 256, 0, stream>>>(
                    live_flags.ptr, d_block_offsets, indices_buf.ptr, nullptr, (int)n_kv);
                CUDA_CHECK(cudaGetLastError());
            }

            const int32_t n_live_pad    = std::max<int32_t>(256, (n_live + 255) & ~255);
            const int32_t * grp_indices = use_indices ? indices_buf.ptr : nullptr;
            const bool need_mask_gather = (mask != nullptr) && (use_indices || n_live_pad != n_live);
            const int64_t q_chunk       = need_mask_gather
                ? std::max<int64_t>(1, std::min<int64_t>(nq_cur, (int64_t)(max_mask_scratch / ((size_t)n_live_pad * n_mask_h * sizeof(half)))))
                : nq_cur;

            {
                ggml_cuda_pool_alloc<half> K_tile_f16(pool, (size_t)n_live_pad * n_k_elems);
                ggml_cuda_pool_alloc<half> V_tile_f16(pool);
                if (!V_is_K_view) {
                    V_tile_f16.alloc((size_t)n_live_pad * n_v_elems);
                }

                {
                    ggml_cuda_pool_alloc<char> raw_scratch(pool);
                    if (max_raw_row > 0) {
                        raw_scratch.alloc((size_t)std::min<int32_t>(n_live, MAPPED_RAW_STAGE_CHUNK) * max_raw_row);
                    }
                    launch_gather_dequant_to_f16(K, K_seq, K_tile_f16.ptr, raw_scratch.ptr, grp_indices, n_live, n_live_pad, stream);
                    if (!V_is_K_view) {
                        launch_gather_dequant_to_f16(V, V_seq, V_tile_f16.ptr, raw_scratch.ptr, grp_indices, n_live, n_live_pad, stream);
                    }
                }

                ggml_cuda_pool_alloc<half> mask_tile(pool);
                if (need_mask_gather) {
                    mask_tile.alloc((size_t)n_live_pad * q_chunk * n_mask_h);
                }

                ggml_tensor sub_K = *K;
                sub_K.type     = GGML_TYPE_F16;
                sub_K.ne[1]    = n_live_pad;
                sub_K.ne[3]    = 1;
                sub_K.nb[0]    = sizeof(half);
                sub_K.nb[2]    = (size_t)K->ne[0] * sizeof(half);
                sub_K.nb[1]    = (size_t)K->ne[2] * sub_K.nb[2];
                sub_K.nb[3]    = (size_t)n_live_pad * sub_K.nb[1];
                sub_K.data     = K_tile_f16.ptr;
                sub_K.view_src = nullptr;
                sub_K.buffer   = nullptr;

                ggml_tensor sub_V = *V;
                sub_V.type      = GGML_TYPE_F16;
                sub_V.ne[1]     = n_live_pad;
                sub_V.ne[3]     = 1;
                sub_V.nb[0]     = sizeof(half);
                if (V_is_K_view) {
                    sub_V.nb[2] = sub_K.nb[2];
                    sub_V.nb[1] = sub_K.nb[1];
                    sub_V.nb[3] = sub_K.nb[3];
                } else {
                    sub_V.nb[2] = (size_t)V->ne[0] * sizeof(half);
                    sub_V.nb[1] = (size_t)V->ne[2] * sub_V.nb[2];
                    sub_V.nb[3] = (size_t)n_live_pad * sub_V.nb[1];
                }
                sub_V.data      = V_is_K_view ? K_tile_f16.ptr : V_tile_f16.ptr;
                sub_V.view_src  = V_is_K_view ? &sub_K : nullptr;
                sub_V.view_offs = 0;
                sub_V.buffer    = nullptr;

                for (int64_t qs = 0; qs < nq_cur; qs += q_chunk) {
                    const int32_t nq_sub = (int32_t)std::min<int64_t>(q_chunk, nq_cur - qs);
                    const int64_t q_abs  = q0 + qs;

                    ggml_tensor sub_Q = *Q;
                    sub_Q.ne[1]    = nq_sub;
                    sub_Q.ne[3]    = 1;
                    sub_Q.data     = (char *)Q->data + seq * Q->nb[3] + q_abs * Q->nb[1];
                    sub_Q.view_src = nullptr;

                    ggml_tensor sub_mask;
                    if (mask != nullptr) {
                        sub_mask = *mask;
                        sub_mask.type     = GGML_TYPE_F16;
                        sub_mask.ne[0]    = n_live_pad;
                        sub_mask.ne[1]    = nq_sub;
                        sub_mask.ne[2]    = n_mask_h;
                        sub_mask.ne[3]    = 1;
                        if (need_mask_gather) {
                            const half * mask_base = (const half *)mask->data + (seq % mask->ne[3]) * s33 + q_abs * s31;
                            const dim3 grid((n_live_pad + 255) / 256, nq_sub, (int)n_mask_h);
                            gather_mask_rows_f16<<<grid, 256, 0, stream>>>(
                                mask_base, mask_tile.ptr, grp_indices, n_live, n_live_pad, nq_sub, s31, s32);
                            CUDA_CHECK(cudaGetLastError());
                            sub_mask.nb[0] = sizeof(half);
                            sub_mask.nb[1] = (size_t)n_live_pad * sizeof(half);
                            sub_mask.nb[2] = (size_t)nq_sub * sub_mask.nb[1];
                            sub_mask.nb[3] = (size_t)n_mask_h * sub_mask.nb[2];
                            sub_mask.data  = mask_tile.ptr;
                        } else {
                            sub_mask.data  = (char *)mask->data + (seq % mask->ne[3]) * mask->nb[3] + q_abs * mask->nb[1];
                        }
                        sub_mask.view_src = nullptr;
                        sub_mask.buffer   = nullptr;
                    }

                    ggml_tensor sub_dst = *dst;
                    sub_dst.ne[2]  = nq_sub;
                    sub_dst.ne[3]  = 1;
                    sub_dst.nb[3]  = (size_t)nq_sub * sub_dst.nb[2];
                    sub_dst.data   = (char *)dst->data + seq * dst->nb[3] + q_abs * dst->nb[2];
                    sub_dst.src[0] = &sub_Q;
                    sub_dst.src[1] = &sub_K;
                    sub_dst.src[2] = &sub_V;
                    sub_dst.src[3] = mask ? &sub_mask : nullptr;
                    sub_dst.src[5] = nullptr;
                    int32_t sub_n_kv_max = (mask != nullptr && n_kv_max_query > 0) ? std::min<int32_t>(n_kv_max_query, n_live_pad) : 0;
                    memcpy((char *)sub_dst.op_params + 4 * sizeof(int32_t), &sub_n_kv_max, sizeof(int32_t));

                    ggml_cuda_flash_attn_ext_dispatch_kernel(ctx, &sub_dst, ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), &sub_dst));
                }
            }

            q0 += nq_cur;
        }
    }
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
#if !defined(GGML_USE_MUSA)
    if (ggml_cuda_flash_attn_ext_uses_mapped_prefill(dst, kernel)) {
        ggml_cuda_flash_attn_ext_mapped_prefill(ctx, dst);
        return;
    }
#endif // !defined(GGML_USE_MUSA)
    ggml_cuda_flash_attn_ext_dispatch_kernel(ctx, dst, kernel);
}

bool ggml_cuda_flash_attn_ext_needs_sync(int device, const ggml_tensor * dst) {
#if !defined(GGML_USE_MUSA)
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);
    if (!ggml_cuda_flash_attn_ext_uses_mapped_prefill(dst, kernel)) {
        return false;
    }
    return dst->src[5] == nullptr || ggml_cuda_mapped_kv_rows_use_multi_slice(dst);
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif // !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

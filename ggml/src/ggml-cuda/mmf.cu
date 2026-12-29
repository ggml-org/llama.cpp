#include "common-arch.cuh"
#include "common-context.cuh"
#include "ggml.h"
#include "mmf.cuh"
#include "mmid.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The usual 32-row MMF tile leaves most SMs idle on short router projections.
// Use one 16x8 MMA tile per CTA and stage four adjacent floats per thread.
// Keep the original K stripe assigned to each warp and reduce in warp order.
static __global__ void mul_mat_f_router_8(const float * __restrict__ x, const float * __restrict__ y,
                                          float * __restrict__ dst, const int rows) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int nw = 8;
    constexpr int ld = 36;
    __shared__ __align__(16) float panel[nw][24][ld];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = blockIdx.x * 16;
    const int g = lane / 8;
    const int offset = 4 * (lane % 8);

    tile<16, 8, float> c;
#pragma unroll 2
    for (int col = warp * 32; col < 4096; col += nw * 32) {
        float4 a[4], b[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = *(const float4 *) (x + (row0 + 4*i + g)*4096 + col + offset);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            b[j] = *(const float4 *) (y + (4*j + g)*4096 + col + offset);
        }
        ggml_cuda_syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(float4 *) &panel[warp][4*i + g][offset] = a[i];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            *(float4 *) &panel[warp][16 + 4*j + g][offset] = b[j];
        }
        ggml_cuda_syncwarp();
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            tile<16, 8, float> ta;
            tile< 8, 8, float> tb;
            load_ldmatrix(ta, &panel[warp][ 0][k], ld);
            load_ldmatrix(tb, &panel[warp][16][k], ld);
            mma(c, ta, tb);
        }
    }

    // One warp per fragment element. Each lane sums its eight partials
    // in the same order as the generic MMF kernel.
    __shared__ float partial[nw][4][32];
#pragma unroll
    for (int l = 0; l < c.ne; ++l) {
        partial[warp][l][lane] = c.x[l];
    }
    __syncthreads();
    if (warp < 4) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < nw; ++w) {
            sum += partial[w][warp][lane];
        }
        dst[c.get_j(warp)*rows + row0 + c.get_i(warp)] = sum;
    }
#else
    GGML_UNUSED_VARS(x, y, dst, rows);
    NO_DEVICE_CODE;
#endif
}
#endif

static __forceinline__ int mmf_get_rows_per_block(const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMF_ROWS_PER_BLOCK_CDNA;
    } else {
        return MMF_ROWS_PER_BLOCK;
    }
}

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);


    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t ids_s1 = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mmf_ids_data ids_info{};
    mmf_ids_data * ids_info_ptr = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src_compact_dev;
    ggml_cuda_pool_alloc<int32_t> ids_dst_compact_dev;

    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_dev;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_dst      = ids ? ne1 : ne2;

    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1 : s2;

    int64_t stride_channel_y         = ids ? s11  : s12;
    int64_t nchannels_y              = ids ? ne11 : ne12;

    //mul_mat_id: handle broadcast
    if (ids && nchannels_y == 1) {
        stride_channel_y = 0;
        nchannels_y      = ids->ne[0];
    }

    if (ids) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t ne_get_rows   = n_tokens * n_expert_used;
        const int64_t max_tiles     = ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, 16);

        ids_src_compact_dev.alloc(ctx.pool(), ne_get_rows);
        ids_dst_compact_dev.alloc(ctx.pool(), ne_get_rows);
        tile_spec_dev.alloc(ctx.pool(), max_tiles);

        const int si1  = static_cast<int>(ids_s1);
        const int sis1 = static_cast<int>(src1->nb[2] / src1->nb[1]);

        GGML_ASSERT(sis1 > 0);

        ggml_cuda_launch_mm_ids_helper(ids_d, ids_src_compact_dev.get(), ids_dst_compact_dev.get(), tile_spec_dev.get(),
            static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used), static_cast<int>(ne11), 16,
            si1, sis1, /*write_inverse =*/ false, dst_d, static_cast<int>(ne0), stride_channel_dst, stride_col_dst, GGML_TYPE_F32, ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        ids_info.ids_src_compact = ids_src_compact_dev.get();
        ids_info.ids_dst_compact = ids_dst_compact_dev.get();
        ids_info.tile_spec_dev   = tile_spec_dev.get();
        ids_info.n_experts       = static_cast<int>(n_experts);
        ids_info.max_tiles       = static_cast<int>(max_tiles);
        ids_info.sis1            = sis1;
        ids_info_ptr = &ids_info;
    }

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int rows_per_block = mmf_get_rows_per_block(cc);

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (cc == GGML_CUDA_CC_GB10 && !ids && ne00 == 4096 && ne01 >= 128 && ne01 <= 512 &&
                    ne01 % 32 == 0 && ne1 == 8 && ne2 == 1 && ne3 == 1 && ne02 == 1 && ne03 == 1 &&
                    s01 == ne00 && s11 == ne00 && s1 == ne01 &&
                    (uintptr_t(src0_d) | uintptr_t(src1_d)) % 16 == 0) {
                mul_mat_f_router_8<<<ne01/16, dim3(32, 8), 0, ctx.stream()>>>(src0_d, src1_d, dst_d, ne01);
                return;
            }
#endif
            constexpr int vals_per_T = 1;
            mul_mat_f_switch_rows_per_block<float>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_F16: {
            const half2 * src0_d = (const half2 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<half2>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat162 * src0_d = (const nv_bfloat162 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<nv_bfloat162>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne,
        const size_t * src0_nb, const int src1_ncols, bool mul_mat_id) {
    if (ggml_is_quantized(type)) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_ne[0] % (warp_size * (4/ts)) != 0) {
        return false;
    }

    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }
    if (src0_ne[1] % mmf_get_rows_per_block(cc) != 0) {
        return false;
    }

    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        if (src0_ne[1] <= 1024 && src1_ncols > 512) {
            return false;
        } else if(src0_ne[1] > 1024 && src1_ncols > 128) {
            return false;
        }
    } else {
        if (GGML_CUDA_CC_IS_RDNA3_0(cc) && src1_ncols > 14) {
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA2(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available.
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA1(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            return false;
        } else if (src1_ncols > 16) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            return ampere_mma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_F16:
            return volta_mma_available(cc) || turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_BF16:
            return ampere_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        default:
            return false;
    }
}

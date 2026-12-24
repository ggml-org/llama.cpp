#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"

template <ggml_type type>
static constexpr __device__ int ggml_cuda_fattn_dp4a_row_bytes(const int D) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        return (D / QK8_0) * sizeof(block_q8_0);
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        return (D / QK4_0) * sizeof(block_q4_0);
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        return (D / QK4_1) * sizeof(block_q4_1);
    } else {
        return 0;
    }
}

template <int row_bytes, int stride_smem, int nthreads, bool use_sparse = false>
static __device__ __forceinline__ void ggml_cuda_fattn_dp4a_load_rows_to_smem(
        const char * GGML_CUDA_RESTRICT src,
        const int64_t s_row,
        char * GGML_CUDA_RESTRICT dst_smem,
        const int k_sup,
        const int tid,
        const bool aligned8,
        const int32_t * GGML_CUDA_RESTRICT tile_rows = nullptr) {
    static_assert(row_bytes % 8 == 0, "row_bytes must be a multiple of 8");
    static_assert(stride_smem % 16 == 0, "stride_smem must be 16-byte aligned");

    if (aligned8) {
        constexpr int chunks8 = row_bytes / 8;
        const int total8 = k_sup * chunks8;
        for (int idx = tid; idx < total8; idx += nthreads) {
            const int r  = idx / chunks8;
            const int c8 = idx % chunks8;
            const int64_t r_src = use_sparse ? int64_t(tile_rows[r]) : int64_t(r);
            ((int2 *) (dst_smem + r * stride_smem))[c8] =
                ((const int2 *) (src + r_src * s_row))[c8];
        }
    } else {
        constexpr int chunks2 = row_bytes / 2;
        const int total2 = k_sup * chunks2;
        for (int idx = tid; idx < total2; idx += nthreads) {
            const int r  = idx / chunks2;
            const int c2 = idx % chunks2;
            const int64_t r_src = use_sparse ? int64_t(tile_rows[r]) : int64_t(r);
            ((uint16_t *) (dst_smem + r * stride_smem))[c2] =
                ((const uint16_t *) (src + r_src * s_row))[c2];
        }
    }
}

template <int D, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool use_sparse>
__launch_bounds__(128, 2)
static __global__ void flash_attn_ext_dp4a_sm61(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    GGML_UNUSED_VARS(KV_rows_ptr, ne00, ne03, ne10, ne13, ne31, bias);

    static_assert(D == 128 || D == 256, "dp4a sm_61 FA requires D in {128, 256}");
    static_assert(ncols1 >= 1 && ncols1 <= 4, "ncols1 must satisfy tokens_per_warp == 1");
    static_assert(ncols2 >= 1 && ncols2 <= 4, "ncols2 in {1, 2, 4}");
    constexpr int ncols    = ncols1 * ncols2;
    constexpr int nwarps   = 4;
    constexpr int nthreads = nwarps * WARP_SIZE;
    static_assert(ncols >= nwarps && ncols % nwarps == 0, "ncols must be a multiple of nwarps");
    constexpr int cpw      = ncols / nwarps;
    static_assert(cpw <= ncols2, "warp must map to a single query token index");
    constexpr int nbatch_fa = WARP_SIZE; // 32

    constexpr int K_row_bytes    = ggml_cuda_fattn_dp4a_row_bytes<type_K>(D);
    constexpr int V_row_bytes    = ggml_cuda_fattn_dp4a_row_bytes<type_V>(D);
    constexpr int K_stride_smem  = (K_row_bytes + 15) & ~15;
    constexpr int V_stride_smem  = (V_row_bytes + 15) & ~15;
    constexpr int KV_stride_smem = K_stride_smem > V_stride_smem ? K_stride_smem : V_stride_smem;

    constexpr int q_q8_words    = D / int(sizeof(int));
    constexpr int q_q8_blocks   = D / QK8_1;
    constexpr int q_smem_stride = ((q_q8_words * int(sizeof(int)) + q_q8_blocks * int(sizeof(float2))) + 15) & ~15;
    constexpr int kv_smem_bytes = nbatch_fa * KV_stride_smem;
    static_assert(kv_smem_bytes >= nwarps * q_smem_stride, "KV_smem must cover Q workspace");

    constexpr vec_dot_KQ_t vec_dot_KQ     = get_vec_dot_KQ<type_K, D, WARP_SIZE>();
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, 4>();

    const int tid    = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int j_warp = (threadIdx.y * cpw) / ncols2;
    __builtin_assume(tid < nthreads);

    const int col_Q_0   = blockIdx.x * ncols1;
    const int sequence  = blockIdx.z / (ne02 / ncols2);
    const int head0     = blockIdx.z * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;

    const float2 * GGML_CUDA_RESTRICT Q_f2 = Q_ptr + int64_t(s03) * sequence + int64_t(s02) * head0;
    const char   * GGML_CUDA_RESTRICT K_c  = K_ptr + int64_t(s13) * sequence + int64_t(s12) * (head0 / gqa_ratio);
    const char   * GGML_CUDA_RESTRICT V_c  = V_ptr + int64_t(s23) * sequence + int64_t(s22) * (head0 / gqa_ratio);
    const half   * GGML_CUDA_RESTRICT maskh = mask_ptr ? mask_ptr + s33 * (sequence % ne33) + s32 * (head0 % ne32) : nullptr;
    const float  * GGML_CUDA_RESTRICT sinks = sinks_ptr;
    const int    * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;
    float        * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2       * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;
    const bool q_valid = (ncols1 == 1) || (col_Q_0 + j_warp < int(ne01.z));
    const bool has_mask = mask_ptr != nullptr;

    __shared__ __align__(16) char KV_smem[kv_smem_bytes];

    int    Q_i32[cpw][D / (int(sizeof(int)) * WARP_SIZE)];
    float2 Q_ds [cpw][D / (int(sizeof(int)) * WARP_SIZE)];
    float2 VKQ  [cpw][D / (2 * WARP_SIZE)] = {};

    float KQ_max[cpw];
    float KQ_sum[cpw];
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max[jc0] = -FLT_MAX / 2.0f;
        KQ_sum[jc0] = 0.0f;
    }

    // Quantize warp's Q columns to Q8_1 and hold directly in registers:
    {
        int    * tmp_q_i32 = (int    *) (KV_smem + threadIdx.y * q_smem_stride);
        float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + q_q8_words);

#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = threadIdx.y * cpw + jc0;
            const int c  = jc % ncols2;

            if (!q_valid) {
#pragma unroll
                for (int i0 = 0; i0 < q_q8_words; i0 += WARP_SIZE) {
                    Q_i32[jc0][i0 / WARP_SIZE] = 0;
                    Q_ds [jc0][i0 / WARP_SIZE] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q_f2 + int64_t(c) * s02 + int64_t(col_Q_0 + j_warp) * s01);
#pragma unroll
                for (int i0 = 0; i0 < q_q8_words; i0 += WARP_SIZE) {
                    quantize_q8_1_to_shared<float2, WARP_SIZE>(
                        Q_f + i0 * int(sizeof(int)), scale, tmp_q_i32 + i0, tmp_q_ds + i0 / QI8_1);
                }
                __syncwarp();
#pragma unroll
                for (int i0 = 0; i0 < q_q8_words; i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;
                    Q_i32[jc0][i0 / WARP_SIZE] = tmp_q_i32[i];
                    Q_ds [jc0][i0 / WARP_SIZE] = tmp_q_ds [i / QI8_1];
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();

    // For sparse attention, ne11 holds the compacted index list capacity per query tile, not KV cache length.
    const int64_t sparse_list = use_sparse ? int64_t(sequence % ne33) * gridDim.x + blockIdx.x : 0;
    const int32_t * GGML_CUDA_RESTRICT sparse_rows = use_sparse ? KV_max + sparse_list * ne11 : nullptr;
    const int k_VKQ_max = use_sparse
        ? KV_max[int64_t(gridDim.x) * ne33 * ne11 + sparse_list]
        : (KV_max ? KV_max[sequence * gridDim.x + blockIdx.x] : ne11);
    const bool k_aligned8 = (((uintptr_t) K_c | (uintptr_t) s11) & 7ULL) == 0;
    const bool v_aligned8 = (((uintptr_t) V_c | (uintptr_t) s21) & 7ULL) == 0;
    const bool same_kv    = (type_K == type_V) && (K_c == V_c) && (s11 == s21);

    const char * K_tile = use_sparse ? K_c : (K_c + int64_t(blockIdx.y) * nbatch_fa * s11);
    const char * V_tile = use_sparse ? V_c : (V_c + int64_t(blockIdx.y) * nbatch_fa * s21);
    const int64_t k_step_bytes = use_sparse ? 0 : int64_t(gridDim.y) * nbatch_fa * s11;
    const int64_t v_step_bytes = use_sparse ? 0 : int64_t(gridDim.y) * nbatch_fa * s21;

    float2 dummy_Q_reg[1];

    auto process_tile = [&](const int k_VKQ_0, const int k_sup, const bool full_tile) {
        const bool in_bounds = full_tile || int(threadIdx.x) < k_sup;
        const int32_t * tile_rows = use_sparse ? (sparse_rows + k_VKQ_0) : nullptr;
        const int kv_col = use_sparse ? (in_bounds ? tile_rows[threadIdx.x] : -1) : (k_VKQ_0 + int(threadIdx.x));
        const bool lane_active = q_valid && in_bounds && (!use_sparse || kv_col >= 0);
        const float mask_lane = !has_mask ? 0.0f :
            (lane_active ? slope * __half2float(maskh[int64_t(col_Q_0 + j_warp) * s31 + kv_col]) : -INFINITY);

        ggml_cuda_fattn_dp4a_load_rows_to_smem<K_row_bytes, K_stride_smem, nthreads, use_sparse>(
            K_tile, s11, KV_smem, k_sup, tid, k_aligned8, tile_rows);
        __syncthreads();

        float kq_lane[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            kq_lane[jc0] = -FLT_MAX / 2.0f;
        }

        if (full_tile) {
#pragma unroll 4
            for (int r = 0; r < nbatch_fa; ++r) {
                const char * K_row = KV_smem + r * K_stride_smem;
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    float sum = vec_dot_KQ(K_row, dummy_Q_reg, Q_i32[jc0], Q_ds[jc0]);
                    sum = warp_reduce_sum<WARP_SIZE>(sum);
                    if (int(threadIdx.x) == r) {
                        if constexpr (use_logit_softcap) {
                            sum = logit_softcap * tanhf(sum);
                        }
                        kq_lane[jc0] = sum;
                    }
                }
            }
        } else {
            for (int r = 0; r < k_sup; ++r) {
                const char * K_row = KV_smem + r * K_stride_smem;
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    float sum = vec_dot_KQ(K_row, dummy_Q_reg, Q_i32[jc0], Q_ds[jc0]);
                    sum = warp_reduce_sum<WARP_SIZE>(sum);
                    if (int(threadIdx.x) == r) {
                        if constexpr (use_logit_softcap) {
                            sum = logit_softcap * tanhf(sum);
                        }
                        kq_lane[jc0] = sum;
                    }
                }
            }
        }

        float p_lane[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            float kq_max_new = KQ_max[jc0];
            if (full_tile || int(threadIdx.x) < k_sup) {
                kq_lane[jc0] += mask_lane;
                kq_max_new = fmaxf(kq_max_new, kq_lane[jc0] + FATTN_KQ_MAX_OFFSET);
            }
            kq_max_new = warp_reduce_max<WARP_SIZE>(kq_max_new);

            const float kq_max_scale = expf(KQ_max[jc0] - kq_max_new);
            KQ_max[jc0] = kq_max_new;

            const float p_val = (full_tile || int(threadIdx.x) < k_sup) ? expf(kq_lane[jc0] - KQ_max[jc0]) : 0.0f;
            p_lane[jc0] = p_val;
            KQ_sum[jc0] = KQ_sum[jc0] * kq_max_scale + warp_reduce_sum<WARP_SIZE>(p_val);

#pragma unroll
            for (int i = 0; i < D / 64; ++i) {
                VKQ[jc0][i].x *= kq_max_scale;
                VKQ[jc0][i].y *= kq_max_scale;
            }
        }

        if (has_mask && __syncthreads_and(!lane_active || mask_lane == -INFINITY)) {
            return;
        }

        if (!same_kv) {
            if (!has_mask) {
                __syncthreads();
            }
            ggml_cuda_fattn_dp4a_load_rows_to_smem<V_row_bytes, V_stride_smem, nthreads, use_sparse>(
                V_tile, s21, KV_smem, k_sup, tid, v_aligned8, tile_rows);
            __syncthreads();
        }

        auto accum_v_row = [&](const int r) {
            const char * V_row = KV_smem + r * V_stride_smem;
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += 2 * WARP_SIZE) {
                float2 tmp_v[2];
                dequantize_V(V_row, tmp_v, 2 * i_VKQ_0 + int(threadIdx.x) * 4);
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const float p = ggml_cuda_shfl(p_lane[jc0], r, WARP_SIZE);
                    VKQ[jc0][i_VKQ_0 / WARP_SIZE + 0].x += tmp_v[0].x * p;
                    VKQ[jc0][i_VKQ_0 / WARP_SIZE + 0].y += tmp_v[0].y * p;
                    VKQ[jc0][i_VKQ_0 / WARP_SIZE + 1].x += tmp_v[1].x * p;
                    VKQ[jc0][i_VKQ_0 / WARP_SIZE + 1].y += tmp_v[1].y * p;
                }
            }
        };

        if (full_tile) {
#pragma unroll 4
            for (int r = 0; r < nbatch_fa; ++r) {
                accum_v_row(r);
            }
        } else {
            for (int r = 0; r < k_sup; ++r) {
                accum_v_row(r);
            }
        }
        __syncthreads();
    };

    for (int k_VKQ_0 = blockIdx.y * nbatch_fa; k_VKQ_0 < k_VKQ_max;
            k_VKQ_0 += gridDim.y * nbatch_fa, K_tile += k_step_bytes, V_tile += v_step_bytes) {
        const int rem = k_VKQ_max - k_VKQ_0;
        if (rem >= nbatch_fa) {
            process_tile(k_VKQ_0, nbatch_fa, true);
        } else {
            process_tile(k_VKQ_0, rem, false);
        }
    }

    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc   = threadIdx.y * cpw + jc0;
            const int c    = jc % ncols2;
            const float sink = sinks[head0 + c];

            const float kq_max_new   = fmaxf(KQ_max[jc0], sink);
            const float kq_max_scale = expf(KQ_max[jc0] - kq_max_new);
            KQ_max[jc0] = kq_max_new;
            KQ_sum[jc0] = KQ_sum[jc0] * kq_max_scale + expf(sink - KQ_max[jc0]);

#pragma unroll
            for (int i = 0; i < D / 64; ++i) {
                VKQ[jc0][i].x *= kq_max_scale;
                VKQ[jc0][i].y *= kq_max_scale;
            }
        }
    }

    if (!q_valid) {
        return;
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = threadIdx.y * cpw + jc0;
        const int c  = jc % ncols2;

        const float rowsum = gridDim.y == 1 ? KQ_sum[jc0] : 1.0f;
        const int64_t j_dst_unrolled = ((int64_t(sequence) * int64_t(ne01.z) + col_Q_0 + j_warp) * ne02 + head0 + c) * gridDim.y + blockIdx.y;

#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D / 2; i_VKQ_0 += 2 * WARP_SIZE) {
            const float2 v0 = VKQ[jc0][i_VKQ_0 / WARP_SIZE + 0];
            const float2 v1 = VKQ[jc0][i_VKQ_0 / WARP_SIZE + 1];
            const float4 out4 = make_float4(
                fattn_normalize(v0.x, rowsum),
                fattn_normalize(v0.y, rowsum),
                fattn_normalize(v1.x, rowsum),
                fattn_normalize(v1.y, rowsum));
            *((float4 *) (&dst[j_dst_unrolled * D + 2 * i_VKQ_0 + int(threadIdx.x) * 4])) = out4;
        }

        if (gridDim.y != 1 && threadIdx.x == 0) {
            dst_meta[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

template <int D, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_dp4a_sm61_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float logit_softcap) {
    const int nwarps = 4;
    constexpr size_t nbytes_shared = 0;

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int32_t n_kv_max_query = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const bool use_sparse = logit_softcap == 0.0f && mask &&
        mask->ne[0] == n_kv && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        !dst->src[5] && max_bias == 0.0f && n_kv_max_query > 0 &&
        int64_t(ncols1) * n_kv_max_query <= n_kv / 2;

    fattn_kernel_t fattn_kernel = nullptr;
    if (logit_softcap == 0.0f) {
        fattn_kernel = use_sparse
            ? flash_attn_ext_dp4a_sm61<D, ncols1, ncols2, type_K, type_V, false, true>
            : flash_attn_ext_dp4a_sm61<D, ncols1, ncols2, type_K, type_V, false, false>;
    } else {
        fattn_kernel = flash_attn_ext_dp4a_sm61<D, ncols1, ncols2, type_K, type_V, true, false>;
    }
    launch_fattn<D, ncols1, ncols2, char, char>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, WARP_SIZE, false, false, false, use_sparse);
}

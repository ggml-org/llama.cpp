#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq-config.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"

#include <cstdint>
#include <type_traits>

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details
int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type, int cc) {
    for (int J = MMVQ_MAX_BATCH_SIZE; J >= 1; --J) {
        if (ggml_cuda_mmvq_get_config_moe(type, J, GGML_CUDA_MMVQ_K_DEFAULT, cc).type != GGML_TYPE_COUNT) {
            return J;
        }
    }
    return 0;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type) || ne11 > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    return ggml_cuda_mmvq_get_config(type, ne11, GGML_CUDA_MMVQ_K_DEFAULT, cc).type != GGML_TYPE_COUNT;
}

static constexpr __device__ int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type) {
    for (int J = MMVQ_MAX_BATCH_SIZE; J >= 1; --J) {
        if (ggml_cuda_mmvq_get_config_moe(type, J, GGML_CUDA_MMVQ_K_DEFAULT).type != GGML_TYPE_COUNT) {
            return J;
        }
    }
    return 0;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct ggml_cuda_mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const ggml_cuda_mmvq_group_args & ggml_cuda_mmvq_get_group_args(const ggml_cuda_mmvq_group_args & group) {
    return group;
}

template <ggml_type type, typename dst_t>
static __device__ __forceinline__ dst_t mmvq_cast_result(float result, const void * scale, uint32_t expert) {
    if constexpr (ggml_cuda_is_prq(type)) {
        if (scale) {
            // Match the separate scale pass, which reads the already rounded destination.
            result = ggml_cuda_cast<float>(ggml_cuda_cast<dst_t>(result)) * ((const float *) scale)[expert];
        }
    }
    return ggml_cuda_cast<dst_t>(result);
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the ggml_cuda_mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, ggml_cuda_mmvq_k_mode k_mode = GGML_CUDA_MMVQ_K_DEFAULT, typename... group_t>
__launch_bounds__(ggml_cuda_mmvq_get_nthreads(type, ncols_dst, k_mode), ggml_cuda_mmvq_get_occupancy(type, ncols_dst, k_mode))
static __global__ void ggml_cuda_mmvq_kernel(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one ggml_cuda_mmvq_group_args and no fusion");
    constexpr ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config(type, ncols_dst, k_mode);
    if constexpr (config.type == GGML_TYPE_COUNT) {
        NO_DEVICE_CODE;
        return;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int  qk                  = ggml_cuda_type_traits<type>::qk;
    constexpr int  qi                  = ggml_cuda_type_traits<type>::qi;
    constexpr int  vdr                 = config.vdr;
    constexpr int  warp_size           = ggml_cuda_get_physical_warp_size();
    constexpr int  nthreads            = config.nthreads;
    constexpr int  nwarps              = nthreads / warp_size;
    constexpr int  rows_per_cuda_block = config.I;
    constexpr int  prefetch_dist       = config.prefetch_dist;
    constexpr bool small_k             = k_mode == GGML_CUDA_MMVQ_K_SMALL;
    static_assert(nthreads % warp_size == 0, "MMVQ nthreads must be a multiple of the physical warp size");

    constexpr ggml_cuda_mmvq_vec_dot_t vec_dot_q_cuda = config.get_vec_dot();
    static_assert(config.type == GGML_TYPE_COUNT || vec_dot_q_cuda != nullptr, "unsupported vdr");

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const ggml_cuda_mmvq_group_args & args = ggml_cuda_mmvq_get_group_args(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // The host selects small K using the default block's coverage. Keep the loop if the small block covers less.
    constexpr auto config_default = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_DEFAULT);
    constexpr bool single_iter = small_k && blocks_per_iter >= config_default.vdr * config_default.nthreads / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    // A partial tile reuses its last valid weight row for the lanes whose results are discarded.
    int row_offsets[rows_per_cuda_block];
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
        row_offsets[i] = min(uint32_t(i), nrows_dst - 1 - row0)*stride_row_x;
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        // start the next iterations' weight loads early
        if constexpr (prefetch_dist > 0) {
            const int kbx_pf = kbx + prefetch_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)((is_group ? row_offset[i] : kbx_offset + row_offsets[i]) + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
        (void) 0; // Workaround for nvcc <= 12.6 bug: a discarded if constexpr branch drops a #pragma unroll immediately afterwards.

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + row_offsets[i]) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + row_offsets[i] + kbx, kqs);
                    }
                }
            }
        }
        if constexpr (single_iter) {
            break;
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + row_offsets[i] + kbx, kqs);
                    }
                }
                if constexpr (single_iter) {
                    break;
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (!has_fusion && ncols_dst == 8 && rows_per_cuda_block == 2 && nwarps == 2 &&
                (ggml_cuda_is_prq(type) || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_NVFP4)) {
            float work[ncols_dst*rows_per_cuda_block];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    work[2*j + i] = tmp[j][i] + tmp_shared[0][j][i][threadIdx.x];
                }
            }
            const float value = warp_reduce_scatter(work, threadIdx.x);
            // Two lanes per result. Keep the same final XOR operand order
            // as the original output lanes zero and one.
            const unsigned col = threadIdx.x >> 2;
            const unsigned row = (threadIdx.x >> 1) & 1;
            if ((threadIdx.x & 1) == row && uint32_t(row0) + row < nrows_dst) {
                dst_row0[col*stride_col_dst + row] = mmvq_cast_result<type, dst_t>(value, fusion.x_scale, ids ? channel_x : 0);
            }
        } else
#endif
        {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                    for (int l = 0; l < nwarps-1; ++l) {
                        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                            }
                        }
                    }

                    tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                        }
                    }

                    if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                        float result = tmp[j][i];
                        if constexpr (has_fusion) {
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                result *= x_scales;
                            }
                            result += x_biases[j];
                            if (use_gate) {
                                float gate_value = tmp_gate[j][i];
                                if constexpr (type == GGML_TYPE_NVFP4) {
                                    gate_value *= gate_scales;
                                }
                                gate_value += gate_biases[j];
                                switch (active_glu) {
                                    case GGML_GLU_OP_SWIGLU:
                                        result *= ggml_cuda_op_silu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_GEGLU:
                                        result *= ggml_cuda_op_gelu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_OAI:
                                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_CLAMP:
                                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                        break;
                                    default:
                                        result = result * gate_value;
                                        break;
                                }
                            }
                        }
                        dst_row0[j*stride_col_dst + i] = mmvq_cast_result<type, dst_t>(result, fusion.x_scale, ids ? channel_x : 0);
                    }
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst,
          bool prq_up = false, bool ordered_ids = false, bool ordered_tail = false>
__launch_bounds__(ggml_cuda_mmvq_get_mmid_max_batch(type)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void ggml_cuda_mmvq_moe_kernel(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t src_row_stride, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config_moe(type, 1, GGML_CUDA_MMVQ_K_DEFAULT);
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    const uint32_t stride_row_x = prq_up ? 1024/qk : src_row_stride;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = config.vdr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(qi % vdr == 0 && (vdr * warp_size) % qi == 0, "bad vdr");

    constexpr ggml_cuda_mmvq_vec_dot_t vec_dot_q_cuda = config.get_vec_dot();
    static_assert(vec_dot_q_cuda != nullptr, "unsupported vdr");

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    // The four-row PRQ paths cover complete output tiles. Ordered down
    // projections can additionally accept an arbitrary output height.
    constexpr bool full_tile = c_rows_per_block == 4 && !ordered_tail;
    uint32_t row_block = blockIdx.x;
    if constexpr (ggml_cuda_is_prq(type) && ggml_cuda_prq_bits(type) == 2) {
        row_block += gridDim.x*blockIdx.z;
    }
    uint32_t       token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*row_block;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    int32_t id;
    if constexpr (ordered_ids) {
        const uint32_t route = uint32_t(ids[blockIdx.y*PRQ_ROUTE_TOKENS + threadIdx.y]);
        const uint32_t expert = route >> 8;
        id = expert == PRQ_ROUTE_SKIP ? -1 : int32_t(expert);
        token_idx = (route >> 5) & 7;
        channel_dst = route & 31;
    } else {
        id = shared_expert ? 0 : ids[channel_dst + token_idx*ids_stride];
    }
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    // Both four-row down paths have one activation channel per routed rank.
    const uint32_t channel_y = prq_up ? 0 : c_rows_per_block == 4 ? channel_dst : fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    int row_offsets[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        row_offsets[i] = (full_tile ? uint32_t(i) : min(uint32_t(i), nrows_x - 1 - row0))*stride_row_x;
    }

    auto accumulate = [&](int kbx) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + row_offsets[i] + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + row_offsets[i] + kbx, kqs);
                }
            }
        }
    };
    const int first_block = threadIdx.x / (qi/vdr);
    if constexpr (prq_up) {
        // One warp covers all eight source blocks of a 1024-channel PRQ2 up projection.
        static_assert(blocks_per_iter >= 1024/qk);
        if (first_block < 1024/qk) {
            accumulate(first_block);
        }
    } else {
        const int blocks_per_row_x = ncols_x / qk;
        for (int kbx = first_block; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            accumulate(kbx);
        }
    }
    ggml_cuda_pdl_lc();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (c_rows_per_block == 4 && !has_fusion && type_dst == GGML_TYPE_F32 && ggml_cuda_is_prq(type)) {
        static_assert(warp_size == 32);
        const unsigned lane = threadIdx.x;
        const float result = warp_reduce_scatter(tmp, lane);
        const unsigned row = lane >> 3;
        // Preserve the low three bits of the original output lane so even
        // the order of the last three additions agrees with the dense tree.
        if ((lane & 7u) == row && (full_tile || uint32_t(row0) + row < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + row] =
                    mmvq_cast_result<type, dst_t>(result, fusion.x_scale, channel_x);
        }
    } else
#endif
    {
        // Warp-level reduction only - no shared memory needed
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
                }
            }
        }

        // Write results
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float result = tmp[threadIdx.x];
            if constexpr (has_fusion) {
                const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (x_scale) {
                        result *= x_scale[channel_x];
                    }
                }
                if (x_bias) {
                    result += x_bias[bias_idx];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[threadIdx.x];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (gate_scale) {
                            gate_value *= gate_scale[channel_x];
                        }
                    }
                    if (gate_bias) {
                        gate_value += gate_bias[bias_idx];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = mmvq_cast_result<type, dst_t>(result, fusion.x_scale, channel_x);
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template <ggml_type type>
static bool ggml_cuda_mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           (!ggml_cuda_is_prq(type) && fusion.x_scale != nullptr) || fusion.gate_scale != nullptr;
}

template <ggml_type type>
static void ggml_cuda_mmvq_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const int cc, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // default for the generic kernel
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    if constexpr (ggml_cuda_is_prq(type) && ggml_cuda_prq_bits(type) == 2) {
        // Interleave ranks within 32 output rows so repeated expert selections can reuse weights in L2.
        constexpr int row_blocks_per_group = 16;
        if (cc == GGML_CUDA_CC_GB10 && ncols_dst == 8 && nchannels_dst >= 20 && nchannels_dst <= 24 &&
                !fusion.shared_up && nblocks_rows % row_blocks_per_group == 0 && nblocks_rows / row_blocks_per_group <= 65535) {
            block_nums.x = row_blocks_per_group;
            block_nums.z = nblocks_rows / row_blocks_per_group;
        }
    }
    const dim3 block_dims(warp_size, ncols_dst);

    const bool has_fusion = ggml_cuda_mmvq_has_fusion<type>(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    if constexpr (type == GGML_TYPE_PRQ2 || type == GGML_TYPE_PRQ2_G32 || type == GGML_TYPE_PRQ2_G16 || type == GGML_TYPE_PRQ1) {
        const auto expert_width = [](uint32_t n) {
            return n == 2048 || n == 2304 || n == 2560 || (type == GGML_TYPE_PRQ1 && (n == 1280 || n == 1536));
        };
        const bool up   = ncols_x == 1024 && nchannels_y.z == 1               && expert_width(nrows_x);
        const bool down = nrows_x == 1024 && nchannels_y.z == PRQ_ROUTE_RANKS && expert_width(ncols_x);
        if (cc == GGML_CUDA_CC_GB10 && type_dst == GGML_TYPE_F32 && (up || down) &&
                ncols_dst == PRQ_ROUTE_TOKENS && nchannels_dst == PRQ_ROUTE_RANKS && !has_fusion && !fusion.shared_up &&
                stride_row_x == ncols_x/ggml_cuda_type_traits<type>::qk) {
            // Four rows amortize activation loads and address calculation across the selected expert.
            // For two-bit weights, group ranks within 128 output rows to retain expert tiles in L2.
            constexpr int rows = 4;
            block_nums = dim3(nrows_x/rows, nchannels_dst);
            if constexpr (ggml_cuda_prq_bits(type) == 2) {
                block_nums = dim3(128/rows, nchannels_dst, nrows_x/128);
            }
            if (up) {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows, false, GGML_TYPE_F32, true>, (float *) dst);
            } else {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows, false, GGML_TYPE_F32>, (float *) dst);
            }
            return;
        }
    }
    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(ggml_cuda_mmvq_moe_kernel<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The 8-column, K=4096 dense PRQ2 products can share each Q8 row
// between four weight rows. Keep the original two-warp reduction order.
template <ggml_type type>
__launch_bounds__(64, 1)
static __global__ void mul_mat_vec_q_prq2_8(
        const void * x, const block_q8_1 * y, float * dst, const float * scale, const int nrows) {
    constexpr int rows = 4;
    constexpr int cols = 8;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int row  = blockIdx.x * rows;
    ggml_cuda_pdl_sync();
    float sums[cols][rows] = {};
#pragma unroll 1
    for (int k = tid; k < 128; k += 64) {
#pragma unroll
        for (int j = 0; j < cols; ++j) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                sums[j][i] += vec_dot_prq_q8_1<type>(x, y + j*128 + (k & ~3), (row + i)*32 + k/4, (k % 4)*2);
            }
        }
    }
    __shared__ float partial[cols][rows][WARP_SIZE];
    if (tid >= WARP_SIZE) {
#pragma unroll
        for (int j = 0; j < cols; ++j) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                partial[j][i][lane] = sums[j][i];
            }
        }
    }
    __syncthreads();
    if (tid >= WARP_SIZE) {
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // One lane per output. Each XOR step halves both the reduction group
    // and the number of outputs held by each lane, in the original sum order.
    static_assert(cols*rows == WARP_SIZE);
    float work[cols*rows];
#pragma unroll
    for (int j = 0; j < cols; ++j) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            work[j*rows + i] = sums[j][i] + partial[j][i][lane];
        }
    }
    const float value = warp_reduce_scatter(work, lane);
    dst[(lane/rows)*nrows + row + lane%rows] = value * scale[0];
#else
#pragma unroll
    for (int j = 0; j < cols; ++j) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const float value = warp_reduce_sum<WARP_SIZE, true>(sums[j][i] + partial[j][i][lane]);
            if (lane == 0) {
                dst[j*nrows + row + i] = value * scale[0];
            }
        }
    }
#endif
}

// Keep a launch if any target can select this configuration.
static constexpr bool ggml_cuda_mmvq_has_config(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int archs[] = { __CUDA_ARCH_LIST__ };
    for (int cc : archs) {
        if (ggml_cuda_mmvq_get_config(type, J, k_mode, cc).type != GGML_TYPE_COUNT) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(type, J, k_mode);
    return true;
#endif
}

template <ggml_type type>
static ggml_cuda_mmvq_k_mode ggml_cuda_mmvq_get_k_mode(const int cc, const int ncols_x, const bool has_ids) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;

    const ggml_cuda_mmvq_config config_default = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_DEFAULT, cc);
    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_iter  = config_default.vdr * config_default.nthreads / qi;

    // Trigger small-K when the default thread block covers all K blocks in a single loop iteration.
    // The kernel relies on this bound to stop the up and gate loops after one iteration.
    const ggml_cuda_mmvq_config config_small = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_SMALL, cc);
    if (config_small.type != GGML_TYPE_COUNT && blocks_per_row_x <= blocks_per_iter) {
        return GGML_CUDA_MMVQ_K_SMALL;
    }

    // For dense mat-vec, use the large-K config if available and the loop is long enough to dilute tail idleness.
    if (!has_ids) {
        const ggml_cuda_mmvq_config config_large = ggml_cuda_mmvq_get_config(type, 1, GGML_CUDA_MMVQ_K_LARGE, cc);
        if (config_large.type != GGML_TYPE_COUNT) {
            const int blocks_per_iter_wide = config_large.vdr * config_large.nthreads / qi;
            const int iters      = (blocks_per_row_x + blocks_per_iter      - 1) / blocks_per_iter;
            const int iters_wide = (blocks_per_row_x + blocks_per_iter_wide - 1) / blocks_per_iter_wide;
            const int work       = iters      * blocks_per_iter;
            const int work_wide  = iters_wide * blocks_per_iter_wide;
            const int idle       = work_wide - work;
            if (idle * 8 <= work_wide) {
                return GGML_CUDA_MMVQ_K_LARGE;
            }
        }
    }

    return GGML_CUDA_MMVQ_K_DEFAULT;
}

template <ggml_type type>
static void ggml_cuda_mmvq_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    const bool has_ids = ids != nullptr;

    if constexpr (type == GGML_TYPE_PRQ2 || type == GGML_TYPE_PRQ2_G16) {
        if (cc == GGML_CUDA_CC_GB10 && !has_ids && ncols_dst == 8 && ncols_x == 4096 &&
                (nrows_x == 8192 || nrows_x == 12288) && nchannels_dst == 1 && nsamples_dst == 1 &&
                type_dst == GGML_TYPE_F32 && stride_row_x == 32 && stride_col_y == 128 && stride_col_dst == nrows_x &&
                fusion.x_scale && !fusion.gate && !fusion.x_bias && !fusion.gate_bias && !fusion.shared_up) {
            const ggml_cuda_kernel_launch_params params(dim3(nrows_x/4), dim3(64), 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_prq2_8<type>, params, vx, (const block_q8_1 *) vy,
                    (float *) dst, (const float *) fusion.x_scale, nrows_x);
            return;
        }
    }

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        ggml_cuda_mmvq_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, cc, stream);
        return;
    }

    const bool has_fusion = ggml_cuda_mmvq_has_fusion<type>(fusion);
    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    const ggml_cuda_mmvq_k_mode k_mode = ncols_dst == 1 ? ggml_cuda_mmvq_get_k_mode<type>(cc, ncols_x, has_ids) : GGML_CUDA_MMVQ_K_DEFAULT;
    const ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config(type, ncols_dst, k_mode, cc);
    GGML_ASSERT(config.type != GGML_TYPE_COUNT);
    GGML_ASSERT(config.nthreads % warp_size == 0);

    const int nwarps = config.nthreads / warp_size;
    const int rpb    = config.I;
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    if (ncols_dst == 1) {
        const auto launch_single = [&](auto fusion_tag) {
            constexpr bool fused = decltype(fusion_tag)::value;
            switch (k_mode) {
                case GGML_CUDA_MMVQ_K_SMALL:
                    if constexpr (ggml_cuda_mmvq_has_config(type, 1, GGML_CUDA_MMVQ_K_SMALL)) {
                        launch(ggml_cuda_mmvq_kernel<type, 1, fused, GGML_CUDA_MMVQ_K_SMALL>);
                    } else {
                        GGML_ABORT("unsupported MMVQ small-K config");
                    }
                    break;
                case GGML_CUDA_MMVQ_K_LARGE:
                    if constexpr (ggml_cuda_mmvq_has_config(type, 1, GGML_CUDA_MMVQ_K_LARGE)) {
                        launch(ggml_cuda_mmvq_kernel<type, 1, fused, GGML_CUDA_MMVQ_K_LARGE>);
                    } else {
                        GGML_ABORT("unsupported MMVQ large-K config");
                    }
                    break;
                case GGML_CUDA_MMVQ_K_DEFAULT:
                    launch(ggml_cuda_mmvq_kernel<type, 1, fused, GGML_CUDA_MMVQ_K_DEFAULT>);
                    break;
                default:
                    GGML_ABORT("fatal error");
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    const auto launch_batch = [&](auto j_tag) {
        constexpr int J = decltype(j_tag)::value;
        if constexpr (ggml_cuda_mmvq_has_config(type, J, GGML_CUDA_MMVQ_K_DEFAULT)) {
            launch(ggml_cuda_mmvq_kernel<type, J, false>);
        } else {
            GGML_ABORT("unsupported MMVQ config");
        }
    };

    switch (ncols_dst) {
        case 2: launch_batch(std::integral_constant<int, 2>{}); break;
        case 3: launch_batch(std::integral_constant<int, 3>{}); break;
        case 4: launch_batch(std::integral_constant<int, 4>{}); break;
        case 5: launch_batch(std::integral_constant<int, 5>{}); break;
        case 6: launch_batch(std::integral_constant<int, 6>{}); break;
        case 7: launch_batch(std::integral_constant<int, 7>{}); break;
        case 8: launch_batch(std::integral_constant<int, 8>{}); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_mmvq_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
#define CASE(type_)                                                                                                 \
        case (type_):                                                                                               \
            ggml_cuda_mmvq_switch_ncols_dst<(type_)>                                                                \
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x,          \
                 stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst, stride_channel_x,           \
                 stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y,  \
                 stride_sample_dst, ids_stride, stream);                                                            \
            break

    switch (type_x) {
        CASE(GGML_TYPE_Q1_0);
        CASE(GGML_TYPE_Q2_0);
        CASE(GGML_TYPE_TQ1_0);
        CASE(GGML_TYPE_TQ2_0);
        CASE(GGML_TYPE_Q4_0);
        CASE(GGML_TYPE_Q4_1);
        CASE(GGML_TYPE_Q5_0);
        CASE(GGML_TYPE_Q5_1);
        CASE(GGML_TYPE_Q8_0);
// ---------------------------------------------------------------------------------------------
        CASE(GGML_TYPE_Q2_K);
        CASE(GGML_TYPE_Q3_K);
        CASE(GGML_TYPE_Q4_K);
        CASE(GGML_TYPE_Q5_K);
        CASE(GGML_TYPE_Q6_K);
// ---------------------------------------------------------------------------------------------
        CASE(GGML_TYPE_IQ1_S);
        CASE(GGML_TYPE_IQ1_M);
        CASE(GGML_TYPE_IQ2_XXS);
        CASE(GGML_TYPE_IQ2_XS);
        CASE(GGML_TYPE_IQ2_S);
        CASE(GGML_TYPE_IQ3_XXS);
        CASE(GGML_TYPE_IQ3_S);
        CASE(GGML_TYPE_IQ4_XS);
        CASE(GGML_TYPE_IQ4_NL);
// ---------------------------------------------------------------------------------------------
        CASE(GGML_TYPE_MXFP4);
        CASE(GGML_TYPE_NVFP4);
        CASE(GGML_TYPE_PRQ2);
        CASE(GGML_TYPE_PRQ2_G32);
        CASE(GGML_TYPE_PRQ2_G16);
        CASE(GGML_TYPE_PRQ1);
        CASE(GGML_TYPE_PRQ3);
        CASE(GGML_TYPE_PRQ3_G16);
        default:
            GGML_ABORT("fatal error");
    }

#undef CASE
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * ggml_cuda_mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    src1_q8_1.alloc(src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return src1_q8_1.get();
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, ggml_cuda_mmvq_k_mode k_mode = GGML_CUDA_MMVQ_K_DEFAULT>
static void ggml_cuda_mmvq_group_launch(
        ggml_cuda_mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int cc, const int warp_size, cudaStream_t stream) {
    if constexpr (ggml_cuda_mmvq_has_config(type, c_ncols_dst, k_mode)) {
        const ggml_cuda_mmvq_config config = ggml_cuda_mmvq_get_config(type, c_ncols_dst, k_mode, cc);
        GGML_ASSERT(config.type != GGML_TYPE_COUNT);
        GGML_ASSERT(config.nthreads % warp_size == 0);
        const int nwarps = config.nthreads / warp_size;
        const int rpb    = config.I;
        uint32_t nblocks = 0;
        for (int m = 0; m < args.n; ++m) {
            nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
            args.block_end[m] = nblocks;
        }

        const dim3 block_nums(nblocks, 1, 1);
        const dim3 block_dims(warp_size, nwarps);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
        // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
        const uint3 one = init_fastdiv_values(1);
        ggml_cuda_kernel_launch(ggml_cuda_mmvq_kernel<type, c_ncols_dst, false, k_mode, ggml_cuda_mmvq_group_args>, launch_params,
            nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
            one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
    } else {
        GGML_UNUSED_VARS(args, vy, ncols_x, stride_col_y, cc, warp_size, stream);
        GGML_ABORT("unsupported MMVQ group config");
    }
}

template <ggml_type type>
static void ggml_cuda_mmvq_group_switch_ncols_dst(
        const ggml_cuda_mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small-K as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; large-K is GB10-only, which groups never get
            if (ggml_cuda_mmvq_get_k_mode<type>(cc, ncols_x, /*has_ids =*/ false) == GGML_CUDA_MMVQ_K_SMALL) {
                ggml_cuda_mmvq_group_launch<type, 1, GGML_CUDA_MMVQ_K_SMALL>(args, vy, ncols_x, stride_col_y, cc, warp_size, stream);
            } else {
                ggml_cuda_mmvq_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, cc, warp_size, stream);
            }
            break;
        case 2: ggml_cuda_mmvq_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, cc, warp_size, stream); break;
        case 3: ggml_cuda_mmvq_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, cc, warp_size, stream); break;
        case 4: ggml_cuda_mmvq_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, cc, warp_size, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool ggml_cuda_mmvq_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return ggml_cuda_mmvq_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = ggml_cuda_mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        ggml_cuda_mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = ggml_cuda_mmvq_group_switch_type(type, [&](auto type_tag) {
            ggml_cuda_mmvq_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static bool ggml_cuda_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool relu_sqr) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    } else if (ggml_cuda_is_prq(src0->type)) {
        // PRQ scales are applied at writeback by the regular MMVQ kernels at every column count.
        const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
        if (scale && ggml_is_contiguous(scale) && ggml_nelements(scale) == (ids ? src0->ne[2] : 1)) {
            fusion_local.x_scale = scale->data;
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = relu_sqr ? nullptr : ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    int32_t * order = nullptr;
    if (src1_q8_1_d == nullptr) {
        const bool order_down = ids && !fusion && (src0->type == GGML_TYPE_PRQ2 || src0->type == GGML_TYPE_PRQ2_G32) &&
                src1->type == GGML_TYPE_F32 &&
                dst->type == GGML_TYPE_F32 && ids->ne[0] == PRQ_ROUTE_RANKS && ids->ne[1] == PRQ_ROUTE_TOKENS &&
                ids->nb[1]/sizeof(int32_t) <= UINT32_MAX/PRQ_ROUTE_TOKENS && ne11 == PRQ_ROUTE_RANKS && ne12 == PRQ_ROUTE_TOKENS &&
                ne1 == ne11 && ne2 == ne12 && ne03 == 1 && ne13 == 1 && ne3 == 1 && ne02 > 0 && ne02 <= 512 &&
                ne10 == ne00 && (ne10 == 2048 || ne10 == 2304 || ne10 == 2560) && ggml_is_contiguous(src1) &&
                ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_GB10;
        const size_t q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
        src1_q8_1.alloc(q8_bytes + (order_down ? PRQ_ROUTE_TOKENS*PRQ_ROUTE_RANKS*sizeof(int32_t) : 0));
        if (order_down) {
            order = reinterpret_cast<int32_t *>(src1_q8_1.get() + q8_bytes);
            quantize_row_q8_1_prq_ordered_cuda((const float *) src1->data, src1_q8_1.get(), ids_d,
                    ids->nb[1]/sizeof(int32_t), order, ne10, ne10_padded, relu_sqr, stream);
        } else if (relu_sqr) {
            quantize_row_q8_1_relu_sqr_cuda((const float *) src1->data, src1_q8_1.get(), ne10, ne10_padded, ne11, ne12, stream);
        } else {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        }
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (order) {
        constexpr int rows = 4;
        const ggml_cuda_kernel_launch_params params(dim3((ne01 + rows - 1)/rows, PRQ_ROUTE_RANKS), dim3(WARP_SIZE, PRQ_ROUTE_TOKENS), 0, stream);
        const auto launch_ordered = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params,
                src0->data, src1_q8_1_d, order, fusion_local, (float *) dst_d, uint32_t(ne00), init_fastdiv_values(ne11),
                uint32_t(ne01), uint32_t(s01), uint32_t(stride_col_y), uint32_t(stride_col_dst), uint32_t(s02),
                uint32_t(stride_channel_y), uint32_t(stride_channel_dst), uint32_t(ncols_dst), uint32_t(ids_stride));
        };
        if (ne01 % rows != 0) {
            if (src0->type == GGML_TYPE_PRQ2_G32) {
                launch_ordered(ggml_cuda_mmvq_moe_kernel<GGML_TYPE_PRQ2_G32, rows, false, GGML_TYPE_F32, false, true, true>);
            } else {
                launch_ordered(ggml_cuda_mmvq_moe_kernel<GGML_TYPE_PRQ2, rows, false, GGML_TYPE_F32, false, true, true>);
            }
        } else if (src0->type == GGML_TYPE_PRQ2_G32) {
            launch_ordered(ggml_cuda_mmvq_moe_kernel<GGML_TYPE_PRQ2_G32, rows, false, GGML_TYPE_F32, false, true>);
        } else {
            launch_ordered(ggml_cuda_mmvq_moe_kernel<GGML_TYPE_PRQ2, rows, false, GGML_TYPE_F32, false, true>);
        }
        return fusion_local.x_scale != nullptr;
    }
    ggml_cuda_mmvq_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
    return fusion_local.x_scale != nullptr;
}

bool ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                             const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    return ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, false);
}

void ggml_cuda_mul_mat_vec_q_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * input, ggml_tensor * dst) {
    const bool folded = ggml_cuda_mul_mat_vec_q_impl(ctx, dst->src[0], input, dst->src[2], dst, nullptr, true);
    GGML_ASSERT(folded || !ggml_get_src_scale(dst, 0));
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    ggml_cuda_mmvq_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

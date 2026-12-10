#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"

#include "convert.cuh"
#include "cp-async.cuh"
#include "mmq-config.cuh"
#include "unary.cuh"

#include <climits>
#include <cstdint>

typedef void (*ggml_cuda_mmq_load_tiles_t)(const char * __restrict__ x, const char * __restrict__ x_gate, int * x_tile,
    const int kbx0, const int i_max, const int stride);
typedef void (*ggml_cuda_mmq_vec_dot_t)(const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00);

#include "mmq-load-tiles.cuh"
#include "mmq-vec-dot.cuh"

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, ggml_type type_dst> static __device__ __forceinline__ void ggml_cuda_mmq_write_back_dp4a(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    GGML_UNUSED_VARS(glu_op, glu_limit, gate_scale);
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    // NVFP4 weight scale (per tensor, or of the expert of this tile), 1 without.
    const float scale = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    static_assert(I % warp_size == 0, "DP4A MMQ tile height must be a multiple of the physical warp size");

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += warp_size) {
            const int i = i0 + threadIdx.x;

            if (fallback && i > i_max) {
                continue;
            }

            float value = sum[(j0/nwarps) * (I/warp_size) + i0/warp_size];
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (y_scale_used) {
                    value *= y_scale[j];
                }
            } else {
                GGML_UNUSED(y_scale_used);
            }
            dst[ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(value * scale);
        }
    }
}

// has_fusion: accumulators l and l + ne/2 hold the up and gate values of one output element, the GLU of the two is written.
// x_scale/gate_scale: optional NVFP4 scales of the up and gate weights (per tensor, or of the expert of this tile).
template<ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back_mma(
            const float * __restrict__ sum, const int * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
            const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
            const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
#else
    typedef tile<16,  8, int> tile_C;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    static_assert(!has_fusion || tile_C::I == 2*GGML_CUDA_MMQ_FUSION_ROWS, "each C tile must hold one chunk of up rows and one of gate rows");

    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_C::I);

    const bool y_scale_used = type == GGML_TYPE_NVFP4 && y_scale != nullptr;

    // NVFP4: load the weight scales once, 1 without scales. Without fusion x_scale is the weight scale attached to the MUL_MAT.
    constexpr bool fused_nvfp4 = has_fusion && type == GGML_TYPE_NVFP4;
    const float scale_up   = type == GGML_TYPE_NVFP4 && x_scale ? *x_scale : 1.0f;
    const float scale_gate = fused_nvfp4 && gate_scale ? *gate_scale : 1.0f;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < (has_fusion ? tile_C::ne/2 : tile_C::ne); ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);

                if (j >= j_sup) {
                    continue;
                }

                const int i = (i0 + n*tile_C::I)/(has_fusion ? 2 : 1) + tile_C::get_i(l);

                if (fallback && i > i_max) {
                    continue;
                }

                if (has_fusion) {
                    const int sum_index = (j0/tile_C::J + n)*tile_C::ne + l;
                    float up   = sum[sum_index];
                    float gate = sum[sum_index + tile_C::ne/2];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            up   *= y_scale[j];
                            gate *= y_scale[j];
                        }
                        up   *= scale_up;
                        gate *= scale_gate;
                    }
                    dst[ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(ggml_cuda_op_glu_single(glu_op, gate, up, glu_limit));
                } else {
                    float value = sum[(j0/tile_C::J + n)*tile_C::ne + l];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (y_scale_used) {
                            value *= y_scale[j];
                        }
                    } else {
                        GGML_UNUSED(y_scale_used);
                    }
                    dst[ids_dst[j]*stride + i] = ggml_cuda_cast<dst_t>(value * scale_up);
                }
            }
        }
    }

    GGML_UNUSED_VARS(y_scale_used, glu_op, glu_limit, x_scale, gate_scale, scale_up, scale_gate);
}

// -------------------------------------------------------------------------------------------------------------------------------------

// TODO remove this struct and use ggml_cuda_mmq_sram_layout instead.
struct ggml_cuda_mmq_util_funcs {
    int              vdr;
    ggml_cuda_mmq_load_tiles_t load_tiles;
    ggml_cuda_mmq_vec_dot_t    vec_dot;

    constexpr __host__ __device__ ggml_cuda_mmq_util_funcs(
            int vdr, ggml_cuda_mmq_load_tiles_t load_tiles, ggml_cuda_mmq_vec_dot_t vec_dot) :
        vdr(vdr), load_tiles(load_tiles), vec_dot(vec_dot) {}
};

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_util_funcs ggml_cuda_mmq_get_util_funcs() {
    static_assert(!has_fusion || ggml_cuda_mmq_fusion_supported(type), "no fused loader for this type");
    if (!ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma_data_layout()) {
        switch (type) {
            case GGML_TYPE_Q1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q4_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_1:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_1_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q8_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q8_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_TQ1_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ1_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_TQ2_0:
                return ggml_cuda_mmq_util_funcs(
                    VDR_TQ2_0_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_Q2_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q2_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q2_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q3_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q3_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q3_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q4_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q4_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q5_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q5_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q5_K_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_Q6_K:
                return ggml_cuda_mmq_util_funcs(
                    VDR_Q6_K_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_IQ1_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ1_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_1_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ2_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ2_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ3_XXS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_XXS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ3_S:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ3_S_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ4_XS:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_XS_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_IQ4_NL:
                return ggml_cuda_mmq_util_funcs(
                    VDR_IQ4_NL_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_MXFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_MXFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a<type, J, fallback>);
            case GGML_TYPE_NVFP4:
                return ggml_cuda_mmq_util_funcs(
                    VDR_NVFP4_Q8_1_MMQ,
                    ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, false>,
                    ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_dp4a<type, J, fallback>);
            default:
                return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr);
        }
    }

// ---------------------------------------------------------------------------------------------

#ifdef BLACKWELL_MMA_AVAILABLE
    switch (type) {
        case GGML_TYPE_MXFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_mxfp4_fp4<type, J, fallback>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>);
            }
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                return ggml_cuda_mmq_util_funcs(
                    -1,
                    ggml_cuda_mmq_load_tiles_nvfp4_nvfp4<type, J, fallback, has_fusion>,
                    ggml_cuda_mmq_vec_dot_fp4_fp4_mma<type, J, fallback>);
            }
            break;
        default:
            break;
    }
#endif // BLACKWELL_MMA_AVAILABLE

// ---------------------------------------------------------------------------------------------

    switch (type) {
        case GGML_TYPE_Q1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_Q2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_Q4_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_DS4>);
        case GGML_TYPE_Q4_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q5_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_Q5_1:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_1<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q8_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q8_0<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_TQ1_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq1_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_TQ2_0:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_tq2_0<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_Q3_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>,
#if defined(AMD_WMMA_AVAILABLE)
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
#else
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
#endif // defined(AMD_WMMA_AVAILABLE)
        case GGML_TYPE_Q4_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q4_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q5_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q5_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_Q6_K:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma<type, J, fallback>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma<type, J, fallback>);
        case GGML_TYPE_IQ2_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ2_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
        case GGML_TYPE_IQ2_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
        case GGML_TYPE_IQ3_XXS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ3_S:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ4_XS:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_xs<type, J, fallback, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_IQ4_NL:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_iq4_nl<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
// ---------------------------------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_mxfp4<type, J, fallback>,
                ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<type, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>);
        case GGML_TYPE_NVFP4:
            return ggml_cuda_mmq_util_funcs(
                -1,
                ggml_cuda_mmq_load_tiles_nvfp4<type, J, fallback, prec_src1, has_fusion>,
                ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma<type, J, fallback, prec_src1>);
        default:
            return ggml_cuda_mmq_util_funcs(1, nullptr, nullptr);
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int ggml_cuda_mmq_get_vdr() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vdr;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static constexpr __device__ ggml_cuda_mmq_load_tiles_t ggml_cuda_mmq_get_load_tiles() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, has_fusion>().load_tiles;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ ggml_cuda_mmq_vec_dot_t ggml_cuda_mmq_get_vec_dot() {
    return ggml_cuda_mmq_get_util_funcs<type, J, fallback, prec_src1, false>().vec_dot;
}

// Writes the sums of a tile to dst, a tensor of type type_dst, with the write-back of the data layout of the config.
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void ggml_cuda_mmq_write_back(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    if constexpr (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).use_mma_data_layout()) {
        ggml_cuda_mmq_write_back_mma<type, J, fallback, prec_src1, has_fusion, type_dst>(
            sum, ids_dst, dst, y_scale, stride, i_max, j_sup, glu_op, glu_limit, x_scale, gate_scale);
    } else {
        ggml_cuda_mmq_write_back_dp4a<type, J, fallback, prec_src1, type_dst>(
            sum, ids_dst, dst, y_scale, stride, i_max, j_sup, glu_op, glu_limit, x_scale, gate_scale);
    }
}

// ---------------------------------------------------------------------------------------------

// MoE x q8_1 for Q4_K, Q5_K and IQ4_XS on sm_12x (GB10, RTX PRO 6000, RTX 50): a persistent grid (one block per SM)
// streams the K steps of 256 values of its tiles (raw weight blocks + q8_1 columns) through a cp.async ring, so the loads
// overlap the MMAs. Each stage uses the type's load_tiles and vec_dot, so the result is bitwise equal to mul_mat_q.
#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN
#define GGML_CUDA_MMQ_KQ_PIPE_AVAILABLE
#endif // defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL && __CUDA_ARCH__ < GGML_CUDA_CC_RUBIN

// Issues the copies of one stage: the I raw weight rows of K step x_off and its 2 x J block_q8_1_mmq of y.
template <ggml_type type, int J>
static __device__ __forceinline__ void ggml_cuda_mmq_kq_pipe_load(
        const unsigned int dst_stage, const char * const * x_src, const int * x_dst, const int x_off,
        const char * __restrict__ y_src, const int64_t y_stride_half) {
    constexpr int ROW_B    = ggml_cuda_mmq_kq_pipe_row_nbytes(type);
    constexpr int CP_B     = ggml_cuda_mmq_kq_pipe_copy_nbytes(type);
    constexpr int X_CHUNKS = GGML_CUDA_MMQ_KQ_PIPE_I*(ROW_B/CP_B);
    constexpr int X_ITERS  = (X_CHUNKS + 255)/256;
    constexpr int Y_HALF   = J*(int) sizeof(block_q8_1_mmq)/16; // 16 B chunks per half
    constexpr int Y_ITERS  = (2*Y_HALF + 255)/256;
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
        if (X_CHUNKS % 256 == 0 || tid + it*256 < X_CHUNKS) {
            if constexpr (CP_B == 16) {
                cp_async_cg_16<0>(dst_stage + x_dst[it], x_src[it] + x_off);
            } else {
                cp_async_ca_8(dst_stage + x_dst[it], x_src[it] + x_off);
            }
        }
    }
    const unsigned int dst_y = dst_stage + GGML_CUDA_MMQ_KQ_PIPE_I*ROW_B;
#pragma unroll
    for (int it = 0; it < Y_ITERS; ++it) {
        const int c = tid + it*256;
        if ((2*Y_HALF) % 256 == 0 || c < 2*Y_HALF) {
            const int h = c >= Y_HALF;
            cp_async_cg_16<0>(dst_y + 16*c, y_src + h*y_stride_half + 16*(c - h*Y_HALF));
        }
    }
}

// has_fusion: x and x_gate are the up and gate weights. Tile u is row tile u % nti of the (u / nti)-th non-empty entry
// of tile_spec, block b runs the tiles b, b + gridDim.x, ... With the expert-major tile_spec neighbouring blocks share
// the expert's weights in L2. The weight rows of a tile are prefetched into L2 in one piece (the stages read one block
// of every row at a time, which streams DRAM slower).
template <ggml_type type, int J, bool has_fusion>
__launch_bounds__(256, 1)
static __global__ void mul_mat_q_kq_pipe_moe(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        void * __restrict__ dst, const ggml_type type_dst, const ggml_glu_op glu_op, const float glu_limit,
        const int nst_tile, const int stride_row_x, const int stride_expert_x, const int ncols_y, const int stride_col_dst,
        const uint3 nti, const int ntj) {
#ifdef GGML_CUDA_MMQ_KQ_PIPE_AVAILABLE
    constexpr int I        = GGML_CUDA_MMQ_KQ_PIPE_I;
    constexpr int I_dst    = has_fusion ? I/2 : I;
    constexpr int NST      = GGML_CUDA_MMQ_KQ_PIPE_NST;
    constexpr int ROW_B    = ggml_cuda_mmq_kq_pipe_row_nbytes(type);
    constexpr int CP_B     = ggml_cuda_mmq_kq_pipe_copy_nbytes(type);
    constexpr int CPR      = ROW_B/CP_B;
    constexpr int X_CHUNKS = I*CPR;
    constexpr int X_ITERS  = (X_CHUNKS + 255)/256;
    constexpr int STAGE_W  = ggml_cuda_mmq_kq_pipe_stage_nbytes(type, J)/4;
    constexpr int TILE_X_W = ggml_cuda_mmq_kq_pipe_tile_x_nbytes(type, J)/4;
    static_assert(NST >= 2, "need at least 2 stages");
    static_assert(ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8) == 256 && ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8) == I,
        "the pipe keeps the 256 thread, 128 row tiles of the regular kernel");
    static_assert(ROW_B % CP_B == 0 && (I*ROW_B) % 16 == 0, "bad stage layout");

    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, false, GGML_PREC_Q8, false>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, J, false, GGML_PREC_Q8>();

    extern __shared__ int data_mul_mat_q[];
    int4 * tinfo  = (int4 *) data_mul_mat_q;   // NST x {it, expert, col_low, col_high}, it < 0: no more tiles
    int  * ids_sh = data_mul_mat_q + 4*NST;     // NST x J ids_dst
    int  * tile_x = ids_sh + NST*J;
    int  * stages = tile_x + TILE_X_W;

    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int lane = threadIdx.x;
    const unsigned int smem_stages = ggml_cuda_cvta_generic_to_shared(stages);
    const unsigned int smem_ids    = ggml_cuda_cvta_generic_to_shared(ids_sh);
    const int64_t y_stride_half = (int64_t) ncols_y*sizeof(block_q8_1_mmq);

    // Producer: tile p_u (row tile p_spec.w of the tile_spec entry p_jt, the p_m-th non-empty one; p_done: no more
    // tiles), K step p_k of that tile, ring slot p_s, tile slot p_q. Every warp runs the producer redundantly.
    // la_spec: in lane k the tile_spec entry p_jt + 1 + k, loaded one tile ahead.
    int  p_u    = blockIdx.x;
    int  p_m    = -1;
    int  p_jt   = -1;
    bool p_done = false;
    int4 p_spec = make_int4(0, 0, 0, 0);
    int4 la_spec;
    auto window = [&]() {
        const int jt = p_jt + 1 + lane;
        la_spec = jt < ntj ? *((const int4 *) tile_spec + jt) : make_int4(0, 0, 0, 0);
    };
    // Go to tile p_u: skip to the (p_u / nti)-th non-empty tile_spec entry.
    auto next_tile = [&]() {
        const uint2 dm = fast_div_modulo(p_u, nti);
        int delta = dm.x - p_m; // >= 0 non-empty entries to skip
        if (delta > 0) {
            while (true) {
                const bool         nonempty = la_spec.y < la_spec.z;
                const unsigned int mask     = __ballot_sync(0xFFFFFFFF, nonempty);
                const int          n        = __popc(mask);
                if (n >= delta) {
                    const unsigned int hit = __ballot_sync(0xFFFFFFFF, nonempty && __popc(mask & ((1u << lane) - 1)) == delta - 1);
                    const int k = __ffs(hit) - 1;
                    p_spec.x = __shfl_sync(0xFFFFFFFF, la_spec.x, k);
                    p_spec.y = __shfl_sync(0xFFFFFFFF, la_spec.y, k);
                    p_spec.z = __shfl_sync(0xFFFFFFFF, la_spec.z, k);
                    p_jt += k + 1;
                    break;
                }
                if (p_jt + WARP_SIZE >= ntj - 1) {
                    p_done = true; // the window reached the end of tile_spec
                    return;
                }
                delta -= n;
                p_jt  += WARP_SIZE;
                window();
            }
            p_m = dm.x;
            window();
        }
        p_spec.w = dm.y;
    };
    window();
    next_tile();
    int p_k = 0, p_s = 0, p_q = 0;

    // Per thread copies of the x part of a stage: chunk c = tid + it*256 is piece c % CPR of tile row c / CPR.
    const char * x_src[X_ITERS];
    int          x_dst[X_ITERS];
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
        const int c = min(tid + it*256, X_CHUNKS - 1);
        x_dst[it] = (c / CPR)*ROW_B + (c % CPR)*CP_B;
    }
    const char * y_src = nullptr;

    // Start loading tile p_u: sources, tile info and ids_dst (the ids are copied with the first stage of the tile).
    auto begin_tile = [&]() {
        if (!p_done) {
            const int it = p_spec.w, expert = p_spec.x, col_low = p_spec.y, col_high = p_spec.z;
            const int offset_x = expert*stride_expert_x + it*I_dst*stride_row_x; // in blocks
#pragma unroll
            for (int k = 0; k < X_ITERS; ++k) {
                const int c = min(tid + k*256, X_CHUNKS - 1);
                const int i = c / CPR;
                const char * xs = x;
                int          r  = i;
                if constexpr (has_fusion) {
                    constexpr int R = GGML_CUDA_MMQ_FUSION_ROWS;
                    xs = (i / R) % 2 == 0 ? x : x_gate;
                    r  = (i / (2*R))*R + i % R;
                }
                x_src[k] = xs + ((int64_t) offset_x + (int64_t) r*stride_row_x)*ROW_B + (c % CPR)*CP_B;
            }
            y_src = (const char *) (y + col_low*(int) (sizeof(block_q8_1_mmq)/sizeof(int)));
            if (tid == 0) {
                tinfo[p_q] = make_int4(it, expert, col_low, col_high);
            }
            if (tid < J && col_low + tid < col_high) {
                cp_async_ca_4(smem_ids + 4*(p_q*J + tid), ids_dst + col_low + tid);
            }
            // The weight rows of the tile are contiguous (I_dst rows of x, and of x_gate).
            if (tid == 0 || (has_fusion && tid == WARP_SIZE)) {
                const char * xp = has_fusion && tid == WARP_SIZE ? x_gate : x;
                cp_async_bulk_prefetch_l2(xp + (int64_t) offset_x*ROW_B, I_dst*stride_row_x*(uint32_t) ROW_B);
            }
        } else if (tid == 0) {
            tinfo[p_q] = make_int4(-1, 0, 0, 0);
        }
    };
    // Load K step p_k of tile p_u and advance; past the last K step of a tile go to the next tile.
    auto load_next = [&]() {
        ggml_cuda_mmq_kq_pipe_load<type, J>(smem_stages + p_s*(STAGE_W*4), x_src, x_dst, p_k*ROW_B,
            y_src + 2*p_k*y_stride_half, y_stride_half);
        p_s = p_s == NST - 1 ? 0 : p_s + 1;
        if (++p_k < nst_tile) {
            return;
        }
        p_k = 0;
        p_q = p_q == NST - 1 ? 0 : p_q + 1;
        p_u += gridDim.x;
        next_tile();
        begin_tile();
    };

    begin_tile();
#pragma unroll 1
    for (int s = 0; s < NST - 1; ++s) {
        if (!p_done) {
            load_next();
        }
        cp_async_commit_group();
    }

    // Consumer: K step c_k of the tile in tile slot c_q, ring slot c_s.
    int  c_k = 0, c_s = 0, c_q = 0;
    int4 c_info = make_int4(0, 0, 0, 0);
    float sum[J*I/256] = {0.0f};

    while (true) {
        cp_async_wait_group<NST - 2>();
        __syncthreads(); // stage c_s is visible, all warps are done with tile_x and the previous stage and write-back

        if (c_k == 0) {
            // Written when the producer began the tile, >= 1 iteration (__syncthreads) ago.
            c_info = tinfo[c_q];
            if (c_info.x < 0) {
                break;
            }
        }

        if (!p_done) {
            load_next();
        }
        cp_async_commit_group();

        const int * stage = stages + c_s*STAGE_W;
        load_tiles((const char *) stage, nullptr, tile_x, 0, I - 1, 1);
        c_s = c_s == NST - 1 ? 0 : c_s + 1;

        __syncthreads(); // tile_x is complete

        const int * ys = stage + I*ROW_B/4;
        vec_dot(tile_x, ys,                   sum, 0);
        vec_dot(tile_x, ys + J*MMQ_TILE_Y_K,  sum, MMQ_TILE_NE_K);

        if (++c_k == nst_tile) {
            const int it = c_info.x, col_low = c_info.z, col_high = c_info.w;
            if (type_dst == GGML_TYPE_BF16) {
                ggml_cuda_mmq_write_back<type, J, false, GGML_PREC_Q8, has_fusion, GGML_TYPE_BF16>(sum, ids_sh + c_q*J,
                    (nv_bfloat16 *) dst + it*I_dst, nullptr, stride_col_dst, I - 1, col_high - col_low, glu_op, glu_limit, nullptr, nullptr);
            } else {
                ggml_cuda_mmq_write_back<type, J, false, GGML_PREC_Q8, has_fusion, GGML_TYPE_F32>(sum, ids_sh + c_q*J,
                    (float *) dst + it*I_dst, nullptr, stride_col_dst, I - 1, col_high - col_low, glu_op, glu_limit, nullptr, nullptr);
            }
#pragma unroll
            for (int l = 0; l < J*I/256; ++l) {
                sum[l] = 0.0f;
            }
            c_k = 0;
            c_q = c_q == NST - 1 ? 0 : c_q + 1;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, type_dst, glu_op, glu_limit,
        nst_tile, stride_row_x, stride_expert_x, ncols_y, stride_col_dst, nti, ntj);
    NO_DEVICE_CODE;
#endif // GGML_CUDA_MMQ_KQ_PIPE_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

// has_fusion: x and x_gate are the up and gate weights.
// dst is a tensor of type type_dst, offset_dst is the offset of the tile in its values.
template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>
static __device__ __forceinline__ void mul_mat_q_process_tile(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int offset_x, const int * __restrict__ y,
        const int * __restrict__ ids_dst, void * __restrict__ dst, const int64_t offset_dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int tile_x_i_max, const int tile_y_j_sup, const int kb0_start, const int kb0_stop, const ggml_type type_dst) {
    static_assert(!(fixup && has_fusion), "the fused gate/up path does not split K");
    static_assert(!(fallback && has_fusion), "the fused gate/up path needs nrows_x % 128 == 0");

    constexpr int              warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int              nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int              qk         = ggml_cuda_type_traits<type>::qk;
    constexpr int              I          = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr ggml_cuda_mmq_load_tiles_t load_tiles = ggml_cuda_mmq_get_load_tiles<type, J, fallback, prec_src1, has_fusion>();
    constexpr ggml_cuda_mmq_vec_dot_t    vec_dot    = ggml_cuda_mmq_get_vec_dot<type, J, fallback, prec_src1>();

    extern __shared__ int data_mul_mat_q[];
    int * tile_y = data_mul_mat_q + J;
    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);

#if defined(BLACKWELL_MMA_AVAILABLE)
    // FP4 tile stores 8 blocks. src1 above Q4 uses the generic
    // Q8_1 tile layout instead of the packed FP4 tile.
    constexpr int ne_block = ((type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) && prec_src1 == GGML_PREC_Q4) ?
        QK_FP4_MMQ : QK8_1_MMQ;
#else
    constexpr int ne_block = QK8_1_MMQ;
#endif  // defined(BLACKWELL_MMA_AVAILABLE)

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J*I / (nwarps*warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }

    if (fixup) {
        ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_F32>(
            sum, ids_dst, tmp_fixup + blockIdx.x*(J*I), y_scale, I, I, J, glu_op, glu_limit, x_scale, gate_scale);
        return;
    }

    // The type of dst is a runtime value: as a template parameter it would double the number of compiled MMQ kernels.
    switch (type_dst) {
        case GGML_TYPE_F32:
            ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_F32>(
                sum, ids_dst, (float *) dst + offset_dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup,
                glu_op, glu_limit, x_scale, gate_scale);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mmq_write_back<type, J, fallback, prec_src1, has_fusion, GGML_TYPE_BF16>(
                sum, ids_dst, (nv_bfloat16 *) dst + offset_dst, y_scale, stride_col_dst, tile_x_i_max, tile_y_j_sup,
                glu_op, glu_limit, x_scale, gate_scale);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
}


// Output tile index t -> tile indices it, wt, zt, jt.
enum mmq_iter_order {
    MMQ_ITER_ORDER_IWZJ = 0,
    MMQ_ITER_ORDER_JIWZ = 1,
};

template <mmq_iter_order iter_order>
static __device__ __forceinline__ void mmq_get_tile_indices(
        const int t, const uint3 ntj, const uint3 nchannels_y, const uint3 nsamples_y, const uint3 ntizw, int & it, int & wt, int & zt, int & jt) {
    uint2 tmp2;
    if constexpr (iter_order == MMQ_ITER_ORDER_JIWZ) {
        tmp2 = fast_div_modulo(t, ntizw);
        jt   = tmp2.x;
        tmp2 = fast_div_modulo(tmp2.y, nchannels_y);
    } else {
        static_assert(iter_order == MMQ_ITER_ORDER_IWZJ, "unsupported iteration order");
        tmp2 = fast_div_modulo(t, ntj);
        jt   = tmp2.y;
        tmp2 = fast_div_modulo(tmp2.x, nchannels_y);
    }
    zt   = tmp2.y;
    tmp2 = fast_div_modulo(tmp2.x, nsamples_y);
    wt   = tmp2.y;
    it   = tmp2.x;
}

// The mul_mat_q kernel implements "stream-k" work partitioning as described in https://arxiv.org/abs/2301.03598
// force_tiling lets the host use the native tiled path for configs that normally use Stream-K.

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, bool force_tiling = false, mmq_iter_order iter_order = MMQ_ITER_ORDER_IWZJ>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1), ggml_cuda_mmq_get_occupancy(type, J, fallback, prec_src1))
static __global__ void mul_mat_q(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, void * __restrict__ dst, float * __restrict__ tmp_fixup,
        const float * __restrict__ y_scale, const ggml_glu_op glu_op, const float glu_limit,
        const float * __restrict__ x_scale, const float * __restrict__ gate_scale,
        const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const uint3 channel_ratio, const uint3 nchannels_y, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const uint3 nsamples_y, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 ntj, const uint3 ntizw, const ggml_type type_dst) {

#ifdef TURING_MMA_AVAILABLE
    constexpr bool fusion_available = true;
#else
    constexpr bool fusion_available = false;
#endif // TURING_MMA_AVAILABLE
#ifdef BLACKWELL_MMA_AVAILABLE
    constexpr bool native_fp4_available = true;
#else
    constexpr bool native_fp4_available = false;
#endif // BLACKWELL_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = true;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    // Skip unused template specializations for faster compilation (the host only uses 4-bit src1 with native FP4
    // and the JIWZ order on GB10):
    if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT ||
            (has_fusion && (!fusion_available || (prec_src1 == GGML_PREC_Q4 && !native_fp4_available))) ||
            (iter_order == MMQ_ITER_ORDER_JIWZ && !jiwz_available)) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    const uint32_t nti = (nrows_x + I - 1) / I; // Number of tiles in I direction

    // Initialize the ids for writing back data with just the index.
    // For regular matrix multiplications this is never changed.
    // For MoE the correct indices are loaded from ids_dst.
    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
        const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

        if (j0 + nwarps*warp_size > J && j >= J) {
            break;
        }

        ids_dst_shared[j] = j;
    }
    __syncthreads();

    // The fused kernel needs the whole K range of a tile in one block, so it always uses tiling.
    if constexpr (has_fusion || force_tiling || !ggml_cuda_mmq_get_stream_k(type, J, fallback, prec_src1)) {
        // The fused kernel writes the GLU of I/2 up rows and I/2 gate rows per tile.
        constexpr int I_dst = has_fusion ? I/2 : I;

        const uint2 tmp2 = fast_div_modulo(blockIdx.z, nchannels_y);
        const int wt = tmp2.x;
        int       zt = tmp2.y;
#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const int jt = ids_dst ? blockIdx.y : blockIdx.x;
        const int it = ids_dst ? blockIdx.x : blockIdx.y;
#else
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                return;
            }

            // __syncthreads(); // There is no previous tile that could cause a race condition.
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq)/sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I_dst;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I_dst - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I_dst*stride_row_x;

        // With ids the NVFP4 weight scales are per expert.
        const float * x_scale_tile    = x_scale    && ids_dst ? x_scale    + zt : x_scale;
        const float * gate_scale_tile = gate_scale && ids_dst ? gate_scale + zt : gate_scale;

        constexpr bool fixup = false;
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, has_fusion>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale_tile, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, 0, blocks_per_ne00.z, type_dst);
        return;
    }

    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc      -= fastmodulo(kbc,      blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

    // kb0 == k index when doing the matrix multiplication for an output tile.
    int kb0_start = fastmodulo(kbc, blocks_per_ne00);
    int kb0_stop  = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
    while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
        int it, wt, zt, jt;
        mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

        // Defaults for regular matrix multiplication:
        int col_low        = jt*J;
        int col_high       = min(col_low + J, ncols_dst);
        int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
        int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
        int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

        if (ids_dst) {
            const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
            zt       = tsj.expert;
            col_low  = tsj.col_low;
            col_high = tsj.col_high;

            offset_y       = 0;
            offset_y_scale = 0;
            offset_dst     = 0;

            if (col_low == col_high) {
                kbc += blocks_per_ne00.z;
                kbc -= fastmodulo(kbc, blocks_per_ne00);

                kb0_start = 0;
                kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                continue;
            }

            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
                const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

                if (j0 + nwarps*warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = ids_dst[col_low + j];
            }
            __syncthreads();
        }

        offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_y_scale += col_low;
        offset_dst     += it*I;

        const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

        const int tile_x_i_max = nrows_x - it*I - 1;

        const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

        const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

        constexpr bool fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
             glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
             tile_x_i_max, col_high - col_low, kb0_start, kb0_stop, type_dst);

        kbc += blocks_per_ne00.z;
        kbc -= fastmodulo(kbc, blocks_per_ne00);

        kb0_start = 0;
        kb0_stop  = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop) {
        return;
    }

    int it, wt, zt, jt;
    mmq_get_tile_indices<iter_order>(fastdiv(kbc, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);

    // Defaults for regular matrix multiplication:
    int col_low        = jt*J;
    int col_high       = min(col_low + J, ncols_dst);
    int offset_y       = wt*stride_sample_y   + zt*stride_channel_y;
    int offset_y_scale = wt*nchannels_y.z*ncols_y + zt*ncols_y;
    int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

    if (ids_dst) {
        const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
        zt       = tsj.expert;
        col_low  = tsj.col_low;
        col_high = tsj.col_high;

        offset_y       = 0;
        offset_y_scale = 0;
        offset_dst     = 0;

        if (col_low == col_high) {
            return;
        }

        // The memory layout for the fixup buffer is always contiguous, therefore reset ids:
        __syncthreads();
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps*warp_size) {
            const int j = j0 + threadIdx.y*warp_size + threadIdx.x;

            if (j0 + nwarps*warp_size > J && j >= J) {
                break;
            }

            ids_dst_shared[j] = j;
        }
        __syncthreads();
    }

    offset_y       += col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
    offset_y_scale += col_low;
    offset_dst     += it*I;

    const float * y_scale_tile = type == GGML_TYPE_NVFP4 && y_scale ? y_scale + offset_y_scale : nullptr;

    const int tile_x_i_max = nrows_x - it*I - 1;

    const int offset_x = fastdiv(wt, sample_ratio)*stride_sample_x + fastdiv(zt, channel_ratio)*stride_channel_x + it*I*stride_row_x;

    const float * x_scale_tile = x_scale && ids_dst ? x_scale + zt : x_scale;

    constexpr bool fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, false>
        (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst, offset_dst, tmp_fixup, y_scale_tile,
         glu_op, glu_limit, x_scale_tile, gate_scale, stride_row_x, ncols_y, stride_col_dst,
         tile_x_i_max, col_high - col_low, kb0_start, kb0_stop, type_dst);
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>
static constexpr __device__ int mul_mat_q_stream_k_fixup_nthreads() {
#ifdef GCN
    // With NVIDIA warp32, the half-sized fixup launch has nthreads/64 warps.
    // GCN wave64 needs the full MMQ thread count to keep the same nthreads/64 wavefronts.
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1);
#else
    return ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / 2;
#endif // GCN
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, ggml_type type_dst>
__launch_bounds__((mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>()), 1)
static __global__ void mul_mat_q_stream_k_fixup(
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        float * __restrict__ tmp_last_tile, const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
        const int stride_col_dst, const uint3 nchannels_y, const int stride_channel_dst, const uint3 nsamples_y,
        const int stride_sample_dst, const uint3 ntj, const uint3 ntizw) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = mul_mat_q_stream_k_fixup_nthreads<type, J, fallback, prec_src1>() / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int ITER_K          = ggml_cuda_mmq_get_K_vram(type, J, fallback, prec_src1);
    constexpr int blocks_per_iter = ITER_K / qk;

    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y*warp_size + threadIdx.x;

    const int nti = (nrows_x + I - 1) / I;

    const int bidx0 = blockIdx.x;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc0      = int64_t(blockIdx.x)    *(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
    int kbc0_stop = int64_t(blockIdx.x + 1)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;

    kbc0      -= fastmodulo(kbc0,      blocks_per_ne00) % blocks_per_iter;
    kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) && fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    bool any_fixup = false;

    // Iterate over previous blocks and sum up partial sums written to fixup buffer.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        int kbc = int64_t(bidx)*(nsamples_y.z*nchannels_y.z*ntj.z*nti*blocks_per_ne00.z) / gridDim.x;
        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;


#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            sum[j0/nwarps] += tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    // Only GB10 with J == 128 selects the tile order at runtime.
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    constexpr bool jiwz_available = J == 128;
#else
    constexpr bool jiwz_available = false;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    int it, wt, zt, jt;
    if (jiwz_available && ntizw.z != 0) {
        mmq_get_tile_indices<MMQ_ITER_ORDER_JIWZ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    } else {
        mmq_get_tile_indices<MMQ_ITER_ORDER_IWZJ>(fastdiv(kbc0, blocks_per_ne00), ntj, nchannels_y, nsamples_y, ntizw, it, wt, zt, jt);
    }

    if (!ids_dst) {
        const int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst + it*I;
        dst += offset_dst;

        const int i_max = nrows_x   - it*I - 1;
        const int j_sup = ncols_dst - jt*J;
        if (fallback && i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j >= j_sup) {
                return;
            }

            // dst holds the partial sum of this block in the type of dst: a BF16 dst rounds it before the other partial sums are added.
            dst[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[j*stride_col_dst + i]) + sum[j0/nwarps]);
        }
        return;
    }

    __shared__ int ids_dst_shared[J];
    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    zt                 = tsj.expert;
    const int col_low  = tsj.col_low;
    const int col_high = tsj.col_high;
    const int j_sup    = col_high - col_low;

    if (j_sup <= 0) {
        return;
    }

    for (int j = threadIdx.y*warp_size + threadIdx.x; j < J; j += nwarps*warp_size) {
        ids_dst_shared[j] = ids_dst[col_low + j];
    }
    __syncthreads();

    const int offset_dst = it*I;
    dst += offset_dst;

    const int i_max = nrows_x  - it*I - 1;
    if (fallback && i > i_max) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

        dst[ids_dst_shared[j]*stride_col_dst + i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[ids_dst_shared[j]*stride_col_dst + i]) + sum[j0/nwarps]);
    }
}

// The pipelined MoE kernel where the tiled kernel runs without a K split (fused gate/up, or >= 90% tile efficiency).
// Returns false if the launch does not qualify.
template <ggml_type type, int J, bool has_fusion>
static bool ggml_cuda_mmq_moe_pipe_launch(const mmq_args & args, const int cc, const int nsm, const size_t smpbo, cudaStream_t stream) {
    if constexpr (!ggml_cuda_mmq_kq_pipe_type(type)) {
        GGML_UNUSED_VARS(args, cc, nsm, smpbo, stream);
        return false;
    } else {
        constexpr int CP_B   = ggml_cuda_mmq_kq_pipe_copy_nbytes(type);
        constexpr int I_dst  = has_fusion ? GGML_CUDA_MMQ_KQ_PIPE_I/2 : GGML_CUDA_MMQ_KQ_PIPE_I;
        constexpr int nbytes = ggml_cuda_mmq_kq_pipe_nbytes_shared(type, J);
        if (!args.ids_dst || !args.tile_spec_expert_major || !ggml_cuda_mmq_kq_pipe_cc(cc) || (size_t) nbytes > smpbo ||
                args.nchannels_y*args.nsamples_y != 1 || args.nrows_x % GGML_CUDA_MMQ_KQ_PIPE_I != 0 ||
                args.ncols_x % 256 != 0 || args.ncols_x/256 < 2 ||
                args.ncols_dst < (int64_t) GGML_CUDA_MMQ_KQ_PIPE_J_MIN*args.nchannels_x) {
            return false;
        }
        if (((uintptr_t) args.x | (uintptr_t) args.fusion.gate) % CP_B != 0 || (uintptr_t) args.y % 16 != 0) {
            return false;
        }
        const int64_t nti    = args.nrows_x / I_dst;
        const int64_t ntiles = args.ntj*nti;
        const int64_t nwaves = (ntiles + nsm - 1)/nsm;
        if (!(has_fusion || 100*ntiles >= 90*nsm*nwaves) || ntiles >= INT_MAX/2) {
            return false;
        }
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_kq_pipe_moe<type, J, has_fusion>), nbytes);
        const int nblocks = std::min<int64_t>(ntiles, nsm);
        mul_mat_q_kq_pipe_moe<type, J, has_fusion><<<nblocks, dim3(WARP_SIZE, 8, 1), nbytes, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec_expert_major, args.dst, args.type_dst,
             args.fusion.glu_op, args.fusion.glu_limit, (int) (args.ncols_x/256), (int) args.stride_row_x,
             (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst, init_fastdiv_values(nti), (int) args.ntj);
        return true;
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static void launch_mul_mat_q_impl(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
    GGML_ASSERT(config.nthreads % warp_size == 0);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = mmq_get_nbytes_shared(config, cc);

    const dim3 block_dims(warp_size, nwarps, 1);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion>), nbytes_shared);

    const int I_dst = has_fusion ? config.I/2 : config.I; // Rows of dst per tile, see mul_mat_q.
    const int nti   = (args.nrows_x + I_dst - 1) / I_dst;
    const int ntzw  = args.nchannels_y * args.nsamples_y;
#if defined(GGML_USE_HIP)
    // For MoE the column tiles are tied to experts, so the column-innermost order does not improve the reuse of x in L2.
    // It also groups blocks with very different runtimes which schedules poorly on AMD GPUs, see #31599.
    // Therefore the row tiles are innermost for MoE. The column-innermost order is kept for dense multiplication.
    const bool rows_innermost = args.ids_dst != nullptr;
#else
    constexpr bool rows_innermost = false;
#endif // defined(GGML_USE_HIP)
    const dim3 block_nums_xy_tiling = rows_innermost ? dim3(nti, args.ntj, ntzw) : dim3(args.ntj, nti, ntzw);

    GGML_ASSERT(args.ids_dst || args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(                args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.ids_dst ? 1 : args.nchannels_y / args.nchannels_x;
    const int sample_ratio  =                    args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(args.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntj_fd             = init_fastdiv_values(args.ntj);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

#ifndef GGML_USE_HIP
    if constexpr (!fallback && prec_src1 == GGML_PREC_Q8 && ggml_cuda_mmq_kq_pipe_type(type)) {
        if (ggml_cuda_mmq_moe_pipe_launch<type, J, has_fusion>(args, cc, nsm, ggml_cuda_info().devices[id].smpbo, stream)) {
            return;
        }
    }
#endif // GGML_USE_HIP

    if (has_fusion || !config.stream_k) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit
        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0), args.type_dst);
        return;
    }

    // Stream-K adds scheduling and fixup overhead when regular tiling already provides enough parallel work.
    const int ntiles_dst = args.ntj * nti * ntzw;
    const int64_t tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = int64_t(100) * ntiles_dst / (nsm*tiles_nwaves);
    // GCN and CDNA configs run several blocks per CU, so stream-k uses one block per occupancy slot.
    const bool multi_block_cu = GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    const int stream_k_blocks = multi_block_cu ? nsm * config.occupancy : nsm;
    // Empty tiles in the per-column layout can cause poor load balancing with Stream-K.
    const bool tiles_by_col = args.ids_dst && ggml_cuda_mm_ids_tiles_by_col(args.nchannels_x, args.ncols_dst, J);

    const int k_chunks = (args.ncols_x + config.K_vram - 1) / config.K_vram;
#ifdef GGML_USE_HIP
    // Use tiling when Stream-K is unlikely to improve performance:
    // Prefer tiling after one full wave for per-column tiles and two waves for other layouts.
    // With few K chunks per tile, the extra parallelism of Stream-K is not needed.
    const bool force_tiling = multi_block_cu &&
        ((tiles_by_col && ntiles_dst >= stream_k_blocks) ||
         tiles_efficiency_percent >= 90 || ntiles_dst >= 2*stream_k_blocks ||
         k_chunks <= config.occupancy * tiles_nwaves);

    if (force_tiling && block_nums_xy_tiling.y <= 65535) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, true>), nbytes_shared);
        mul_mat_q<type, J, fallback, prec_src1, has_fusion, true><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd, make_uint3(0, 0, 0), args.type_dst);
        return;
    }
#endif // GGML_USE_HIP

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    const int nwork = ntiles_dst * k_chunks; // Maximum number of CUDA blocks that can do useful work.
    int nblocks_stream_k = GGML_CUDA_CC_IS_NVIDIA(cc) && (tiles_by_col || tiles_efficiency_percent >= 90) ? ntiles_dst : std::min(stream_k_blocks, nwork);
    if (multi_block_cu && ntiles_dst < nsm) {
        // Use a 512-thread budget per CU when the tiles do not fill the device.
        nblocks_stream_k = std::min(nwork, nsm * std::max(1, 512 / config.nthreads));
    }
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);

    // If a block works on several tiles, the column tiles go outermost.
    // Then the blocks that work on the same rows of x run at the same time and share x in L2.
    // This only helped on GB10. Only the widest tiles get this kernel variant, to limit the compile time.
    const bool use_jiwz = J == 128 && cc == GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10 &&
        args.ids_dst == nullptr && ntiles_dst > nblocks_stream_k;
    const mmq_iter_order iter_order = use_jiwz ? MMQ_ITER_ORDER_JIWZ : MMQ_ITER_ORDER_IWZJ;
    const uint3 ntizw_fd = (iter_order == MMQ_ITER_ORDER_JIWZ) ? init_fastdiv_values(nti*ntzw) : make_uint3(0, 0, 0);

    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;

    ggml_cuda_pool & pool = ctx.pool(id);
    ggml_cuda_pool_alloc<float> tmp_fixup(pool);
    if (fixup_needed) {
        tmp_fixup.alloc(block_nums_stream_k.x * config.J*config.I);
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, config.I/warp_size, 1);

    // GCN wave64 already halves the warp count relative to NVIDIA warp32, so halving nwarps again would halve fixup parallelism.
    const int nwarps_fixup = GGML_CUDA_CC_IS_GCN(cc) ? nwarps : nwarps/2;
    const dim3 block_dims_fixup(block_dims.x, nwarps_fixup, block_dims.z);

    auto kernel = mul_mat_q<type, J, fallback, prec_src1, has_fusion>;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#ifdef __CUDA_ARCH_LIST__
    constexpr bool has_gb10 = ggml_cuda_has_arch(GGML_CUDA_CC_GB10);
#else
    constexpr bool has_gb10 = true;
#endif
    if constexpr (has_gb10 && !has_fusion && J == 128) {
        if (iter_order == MMQ_ITER_ORDER_JIWZ) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_JIWZ>), nbytes_shared);
            kernel = mul_mat_q<type, J, fallback, prec_src1, false, false, MMQ_ITER_ORDER_JIWZ>;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    kernel<<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>
        (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, tmp_fixup.ptr,
         args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
         blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
         channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
         sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
         ntj_fd, ntizw_fd, args.type_dst);

    if (!fixup_needed) {
        return;
    }

    CUDA_CHECK(cudaGetLastError());
    switch (args.type_dst) {
        case GGML_TYPE_F32:
            mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1, GGML_TYPE_F32><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
                (args.ids_dst, args.tile_spec, (float *) args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
                 args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst, ntj_fd, ntizw_fd);
            break;
        case GGML_TYPE_BF16:
            mul_mat_q_stream_k_fixup<type, J, fallback, prec_src1, GGML_TYPE_BF16><<<block_nums_fixup, block_dims_fixup, 0, stream>>>
                (args.ids_dst, args.tile_spec, (nv_bfloat16 *) args.dst, tmp_fixup.ptr, blocks_per_ne00_fd, args.nrows_x, args.ncols_dst,
                 args.nrows_dst, nchannels_y_fd, args.stride_channel_dst, nsamples_y_fd, args.stride_sample_dst, ntj_fd, ntizw_fd);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Keep a launch if any target can select this configuration in ggml_cuda_mmq_get_J_best.
static constexpr bool mmq_has_config(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int archs[] = { __CUDA_ARCH_LIST__ };
    for (int cc : archs) {
        if (ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1).type != GGML_TYPE_COUNT) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(type, J, fallback, prec_src1);
    return true;
#endif
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>
static void launch_mul_mat_q(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (mmq_has_config(type, J, fallback, prec_src1)) {
        launch_mul_mat_q_impl<type, J, fallback, prec_src1, has_fusion>(ctx, args, stream);
    } else {
        GGML_ABORT("unsupported MMQ tile width: %d", J);
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1, bool has_fusion>
void mul_mat_q_switch_J(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.J_best) {
        case   8:
            launch_mul_mat_q<type,   8, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128, fallback, prec_src1, has_fusion>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "J_best=%d\n", args.J_best);
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool fallback, ggml_prec prec_src1>
static void mul_mat_q_switch_fusion(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if constexpr (!fallback && ggml_cuda_mmq_fusion_supported(type)) {
        if (args.fusion.gate) {
            mul_mat_q_switch_J<type, fallback, prec_src1, true>(ctx, args, stream);
            return;
        }
    }
    GGML_ASSERT(!args.fusion.gate);
    mul_mat_q_switch_J<type, fallback, prec_src1, false>(ctx, args, stream);
}

template <ggml_type type, ggml_prec prec_src1>
void mul_mat_q_case(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    if (ggml_cuda_mmq_needs_fallback(args.nrows_x)) {
        constexpr bool fallback = true;
        mul_mat_q_switch_fusion<type, fallback, prec_src1>(ctx, args, stream);
    } else {
        constexpr bool fallback = false;
        mul_mat_q_switch_fusion<type, fallback, prec_src1>(ctx, args, stream);
    }
}

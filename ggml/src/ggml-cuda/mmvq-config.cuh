#pragma once

#include "common-arch.cuh"
#include "mmvq.cuh"
#include "quantize-types.cuh"
#include "vecdotq.cuh"

typedef float (*ggml_cuda_mmvq_vec_dot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

enum ggml_cuda_mmvq_k_mode {
    GGML_CUDA_MMVQ_K_DEFAULT,
    GGML_CUDA_MMVQ_K_SMALL,
    GGML_CUDA_MMVQ_K_LARGE,
};

// Config options for the MMVQ kernel.
// Should not affect results, only speed/register pressure.
struct ggml_cuda_mmvq_config {
    ggml_type             type;          // src0->type
    int                   nthreads;      // Number of threads per CUDA block.
    int                   occupancy;     // Targeted occupancy for the MMVQ kernel.
    int                   I;             // Number of rows per CUDA block (src0->ne[1]/dst->ne[0] direction).
    int                   J;             // Number of columns per CUDA block (src1->ne[1]/dst->ne[1] direction).
    int                   vdr;           // Vec dot ratio: number of contiguous 32-bit quant ints per thread per vec_dot call.
    int                   prefetch_dist; // L2 prefetch distance in K-loop iterations (0 disables prefetch).
    ggml_cuda_mmvq_k_mode k_mode;        // K-dimension specialization (default, small K, large K).

    constexpr __host__ __device__ ggml_cuda_mmvq_config() :
        type(GGML_TYPE_COUNT), nthreads(128), occupancy(1), I(1), J(1), vdr(1), prefetch_dist(0), k_mode(GGML_CUDA_MMVQ_K_DEFAULT) {}

    constexpr __host__ __device__ ggml_cuda_mmvq_config(
            ggml_type type, int nthreads, int occupancy, int I, int J, int vdr, int prefetch_dist, ggml_cuda_mmvq_k_mode k_mode) :
        type(type), nthreads(nthreads), occupancy(occupancy), I(I), J(J), vdr(vdr), prefetch_dist(prefetch_dist), k_mode(k_mode) {}

    constexpr __device__ ggml_cuda_mmvq_vec_dot_t get_vec_dot() const {
        switch (type) {
            case GGML_TYPE_Q1_0: switch (vdr) {
                case 1:  return vec_dot_q1_0_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_Q2_0: switch (vdr) {
                case 1:  return vec_dot_q2_0_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_TQ1_0: switch (vdr) {
                case 1:  return vec_dot_tq1_0_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_TQ2_0: switch (vdr) {
                case 1:  return vec_dot_tq2_0_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_Q4_0: switch (vdr) {
                case 1:  return vec_dot_q4_0_q8_1<1>;
                case 2:  return vec_dot_q4_0_q8_1<2>;
                case 4:  return vec_dot_q4_0_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q4_1: switch (vdr) {
                case 1:  return vec_dot_q4_1_q8_1<1>;
                case 2:  return vec_dot_q4_1_q8_1<2>;
                case 4:  return vec_dot_q4_1_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q5_0: switch (vdr) {
                case 1:  return vec_dot_q5_0_q8_1<1>;
                case 2:  return vec_dot_q5_0_q8_1<2>;
                case 4:  return vec_dot_q5_0_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q5_1: switch (vdr) {
                case 1:  return vec_dot_q5_1_q8_1<1>;
                case 2:  return vec_dot_q5_1_q8_1<2>;
                case 4:  return vec_dot_q5_1_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q8_0: switch (vdr) {
                case 1:  return vec_dot_q8_0_q8_1<1>;
                case 2:  return vec_dot_q8_0_q8_1<2>;
                case 4:  return vec_dot_q8_0_q8_1<4>;
                case 8:  return vec_dot_q8_0_q8_1<8>;
                default: return nullptr;
            }
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_Q2_K: switch (vdr) {
                case 1:  return vec_dot_q2_K_q8_1<1>;
                case 2:  return vec_dot_q2_K_q8_1<2>;
                case 4:  return vec_dot_q2_K_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q3_K: switch (vdr) {
                case 1:  return vec_dot_q3_K_q8_1<1>;
                case 2:  return vec_dot_q3_K_q8_1<2>;
                case 4:  return vec_dot_q3_K_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_Q4_K: switch (vdr) {
                case 2:  return vec_dot_q4_K_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_Q5_K: switch (vdr) {
                case 2:  return vec_dot_q5_K_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_Q6_K: switch (vdr) {
                case 1:  return vec_dot_q6_K_q8_1<1>;
                case 2:  return vec_dot_q6_K_q8_1<2>;
                case 4:  return vec_dot_q6_K_q8_1<4>;
                default: return nullptr;
            }
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_IQ1_S: switch (vdr) {
                case 1:  return vec_dot_iq1_s_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ1_M: switch (vdr) {
                case 1:  return vec_dot_iq1_m_q8_1<1>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ2_XXS: switch (vdr) {
                case 2:  return vec_dot_iq2_xxs_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ2_XS: switch (vdr) {
                case 2:  return vec_dot_iq2_xs_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ2_S: switch (vdr) {
                case 2:  return vec_dot_iq2_s_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ3_XXS: switch (vdr) {
                case 2:  return vec_dot_iq3_xxs_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ3_S: switch (vdr) {
                case 2:  return vec_dot_iq3_s_q8_1<2>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ4_XS: switch (vdr) {
                case 4:  return vec_dot_iq4_xs_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_IQ4_NL: switch (vdr) {
                case 1:  return vec_dot_iq4_nl_q8_1<1>;
                case 2:  return vec_dot_iq4_nl_q8_1<2>;
                case 4:  return vec_dot_iq4_nl_q8_1<4>;
                default: return nullptr;
            }
// ---------------------------------------------------------------------------------------------
            case GGML_TYPE_MXFP4: switch (vdr) {
                case 1:  return vec_dot_mxfp4_q8_1<1>;
                case 2:  return vec_dot_mxfp4_q8_1<2>;
                case 4:  return vec_dot_mxfp4_q8_1<4>;
                default: return nullptr;
            }
            case GGML_TYPE_NVFP4: switch (vdr) {
                case 2:  return vec_dot_nvfp4_q8_1<2>;
                case 4:  return vec_dot_nvfp4_q8_1<4>;
                case 8:  return vec_dot_nvfp4_q8_1<8>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ2: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ2>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ2_G32: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ2_G32>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ2_G16: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ2_G16>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ1: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ1>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ3: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ3>;
                default: return nullptr;
            }
            case GGML_TYPE_PRQ3_G16: switch (vdr) {
                case 2:  return vec_dot_prq_q8_1<GGML_TYPE_PRQ3_G16>;
                default: return nullptr;
            }
            default:
                return nullptr;
        }
    }
};

#define CASE(type_, nthreads_, occupancy_, I_, J_, vdr_, prefetch_dist_, k_mode_)                                               \
    if (type == (type_) && J == (J_) && k_mode == (k_mode_)) {                                                                  \
        static_assert((nthreads_)      % 32 == 0 && (nthreads_)      >= 32 && (nthreads_) <= 512, "bad nthreads");              \
        static_assert((occupancy_)     >= 1      && (occupancy_)     <=  8, "bad occupancy");                                   \
        static_assert((I_)             >= 1      && (I_)             <=  8, "bad I");                                           \
        static_assert((J_)             >= 1      && (J_)             <= MMVQ_MAX_BATCH_SIZE, "bad J");                          \
        static_assert((vdr_)           >= 1      && ((vdr_) & ((vdr_) - 1)) == 0 &&                                             \
            ggml_cuda_type_traits<(type_)>::qi % (vdr_) == 0 &&                                                                 \
            ((vdr_) * (nthreads_)) % ggml_cuda_type_traits<(type_)>::qi == 0, "bad vdr");                                       \
        static_assert((prefetch_dist_) >= 0      && (prefetch_dist_) <=  8, "bad prefetch_dist");                               \
        static_assert((k_mode_) == GGML_CUDA_MMVQ_K_DEFAULT || (J_) == 1, "k_mode only supported for J == 1");                  \
        return ggml_cuda_mmvq_config((type_), (nthreads_), (occupancy_), (I_), (J_), (vdr_), (prefetch_dist_), (k_mode_));      \
    }

#include "mmvq-config-pascal-older.cuh"
#include "mmvq-config-pascal-dp4a.cuh"
#include "mmvq-config-volta.cuh"
#include "mmvq-config-turing.cuh"
#include "mmvq-config-ampere.cuh"
#include "mmvq-config-orin.cuh"
#include "mmvq-config-ada.cuh"
#include "mmvq-config-blackwell.cuh"
#include "mmvq-config-gb10.cuh"

#ifdef GGML_USE_HIP
#include "mmvq-config-gcn.cuh"
#include "mmvq-config-vega20.cuh"
#include "mmvq-config-cdna1.cuh"
#include "mmvq-config-cdna.cuh"
#include "mmvq-config-rdna1.cuh"
#include "mmvq-config-rdna2.cuh"
#include "mmvq-config-rdna3.cuh"
#include "mmvq-config-rdna3-5.cuh"
#include "mmvq-config-rdna4-m.cuh"
#include "mmvq-config-rdna4.cuh"
#endif // GGML_USE_HIP

#undef CASE

// All PRQ layouts process one Q8_1 block per thread.
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_prq(
        ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    if (k_mode == GGML_CUDA_MMVQ_K_SMALL && J == 1) {
        return ggml_cuda_mmvq_config(type, 128, 1, 4, 1, 2, 0, k_mode);
    }
    if (k_mode == GGML_CUDA_MMVQ_K_DEFAULT && J >= 1 && J <= MMVQ_MAX_BATCH_SIZE) {
        return ggml_cuda_mmvq_config(type, J <= 4 ? 128 : 64, 1, J == 1 ? 1 : 2, J, 2, 0, k_mode);
    }
    return ggml_cuda_mmvq_config();
}

static constexpr __host__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config(
        const ggml_type type, const int J, const ggml_cuda_mmvq_k_mode k_mode, const int cc) {
    if (ggml_cuda_is_prq(type)) {
        return ggml_cuda_mmvq_get_config_prq(type, J, k_mode);
    }
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            return ggml_cuda_mmvq_get_config_cdna1(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return ggml_cuda_mmvq_get_config_cdna(type, J, k_mode);
        }
        if (cc == GGML_CUDA_CC_VEGA20) {
            return ggml_cuda_mmvq_get_config_vega20(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return ggml_cuda_mmvq_get_config_gcn(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return ggml_cuda_mmvq_get_config_rdna4(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return ggml_cuda_mmvq_get_config_rdna4_m(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            return ggml_cuda_mmvq_get_config_rdna3_5(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            return ggml_cuda_mmvq_get_config_rdna3(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA2(cc)) {
            return ggml_cuda_mmvq_get_config_rdna2(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc)) {
            return ggml_cuda_mmvq_get_config_rdna1(type, J, k_mode);
        }
        return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
    }
#endif // GGML_USE_HIP
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        const int arch = ggml_cuda_highest_compiled_arch(cc);
        if (arch == GGML_CUDA_CC_GB10) {
            return ggml_cuda_mmvq_get_config_gb10(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_BLACKWELL) {
            return ggml_cuda_mmvq_get_config_blackwell(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_ADA_LOVELACE) {
            return ggml_cuda_mmvq_get_config_ada(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_ORIN) {
            return ggml_cuda_mmvq_get_config_orin(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_AMPERE) {
            return ggml_cuda_mmvq_get_config_ampere(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_TURING) {
            return ggml_cuda_mmvq_get_config_turing(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_VOLTA) {
            return ggml_cuda_mmvq_get_config_volta(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_DP4A) {
            return ggml_cuda_mmvq_get_config_pascal_dp4a(type, J, k_mode);
        }
    }
    return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
}

static constexpr __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config(
        ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    if (ggml_cuda_is_prq(type)) {
        return ggml_cuda_mmvq_get_config_prq(type, J, k_mode);
    }
#ifdef GGML_USE_HIP
#if defined(CDNA1)
    return ggml_cuda_mmvq_get_config_cdna1(type, J, k_mode);
#elif defined(CDNA)
    return ggml_cuda_mmvq_get_config_cdna(type, J, k_mode);
#elif defined(__gfx906__)
    return ggml_cuda_mmvq_get_config_vega20(type, J, k_mode);
#elif defined(GCN)
    return ggml_cuda_mmvq_get_config_gcn(type, J, k_mode);
#elif defined(RDNA4)
    return ggml_cuda_mmvq_get_config_rdna4(type, J, k_mode);
#elif defined(RDNA4_M)
    return ggml_cuda_mmvq_get_config_rdna4_m(type, J, k_mode);
#elif defined(RDNA3_5)
    return ggml_cuda_mmvq_get_config_rdna3_5(type, J, k_mode);
#elif defined(RDNA3_0)
    return ggml_cuda_mmvq_get_config_rdna3(type, J, k_mode);
#elif defined(RDNA2)
    return ggml_cuda_mmvq_get_config_rdna2(type, J, k_mode);
#elif defined(RDNA1)
    return ggml_cuda_mmvq_get_config_rdna1(type, J, k_mode);
#else
    return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
#endif // defined(CDNA1)
#else
#if !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return ggml_cuda_mmvq_get_config_gb10(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    return ggml_cuda_mmvq_get_config_blackwell(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
    return ggml_cuda_mmvq_get_config_ada(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return ggml_cuda_mmvq_get_config_orin(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return ggml_cuda_mmvq_get_config_ampere(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return ggml_cuda_mmvq_get_config_turing(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return ggml_cuda_mmvq_get_config_volta(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return ggml_cuda_mmvq_get_config_pascal_dp4a(type, J, k_mode);
#else
    return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
#endif // !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
#endif // GGML_USE_HIP
}

static constexpr __device__ int ggml_cuda_mmvq_get_nthreads(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    return ggml_cuda_mmvq_get_config(type, J, k_mode).nthreads;
}

static constexpr __device__ int ggml_cuda_mmvq_get_occupancy(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    return ggml_cuda_mmvq_get_config(type, J, k_mode).occupancy;
}

static constexpr __device__ int ggml_cuda_mmvq_get_I(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    return ggml_cuda_mmvq_get_config(type, J, k_mode).I;
}

static constexpr __device__ int ggml_cuda_mmvq_get_vdr(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    return ggml_cuda_mmvq_get_config(type, J, k_mode).vdr;
}

static constexpr __device__ int ggml_cuda_mmvq_get_prefetch_dist(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    return ggml_cuda_mmvq_get_config(type, J, k_mode).prefetch_dist;
}

static constexpr __host__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_moe(
        const ggml_type type, const int J, const ggml_cuda_mmvq_k_mode k_mode, const int cc) {
    if (ggml_cuda_is_prq(type)) {
        return ggml_cuda_mmvq_get_config_prq(type, J, k_mode);
    }
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            return ggml_cuda_mmvq_get_config_moe_cdna1(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return ggml_cuda_mmvq_get_config_moe_cdna(type, J, k_mode);
        }
        if (cc == GGML_CUDA_CC_VEGA20) {
            return ggml_cuda_mmvq_get_config_moe_vega20(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return ggml_cuda_mmvq_get_config_moe_gcn(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna4(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna4_m(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna3_5(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna3(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA2(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna2(type, J, k_mode);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc)) {
            return ggml_cuda_mmvq_get_config_moe_rdna1(type, J, k_mode);
        }
        return ggml_cuda_mmvq_get_config_moe_pascal_older(type, J, k_mode);
    }
#endif // GGML_USE_HIP
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        const int arch = ggml_cuda_highest_compiled_arch(cc);
        if (arch == GGML_CUDA_CC_GB10) {
            return ggml_cuda_mmvq_get_config_moe_gb10(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_BLACKWELL) {
            return ggml_cuda_mmvq_get_config_moe_blackwell(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_ADA_LOVELACE) {
            return ggml_cuda_mmvq_get_config_moe_ada(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_ADA_LOVELACE) {
            return ggml_cuda_mmvq_get_config_ampere(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_ORIN) {
            return ggml_cuda_mmvq_get_config_moe_orin(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_AMPERE) {
            return ggml_cuda_mmvq_get_config_moe_ampere(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_TURING) {
            return ggml_cuda_mmvq_get_config_moe_turing(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_VOLTA) {
            return ggml_cuda_mmvq_get_config_moe_volta(type, J, k_mode);
        }
        if (arch >= GGML_CUDA_CC_DP4A) {
            return ggml_cuda_mmvq_get_config_moe_pascal_dp4a(type, J, k_mode);
        }
        if (arch == GGML_CUDA_CC_PASCAL) {
            return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
        }
    }
    return ggml_cuda_mmvq_get_config_moe_pascal_older(type, J, k_mode);
}

static constexpr __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_moe(
        ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    if (ggml_cuda_is_prq(type)) {
        return ggml_cuda_mmvq_get_config_prq(type, J, k_mode);
    }
#ifdef GGML_USE_HIP
#if defined(CDNA1)
    return ggml_cuda_mmvq_get_config_moe_cdna1(type, J, k_mode);
#elif defined(CDNA)
    return ggml_cuda_mmvq_get_config_moe_cdna(type, J, k_mode);
#elif defined(__gfx906__)
    return ggml_cuda_mmvq_get_config_moe_vega20(type, J, k_mode);
#elif defined(GCN)
    return ggml_cuda_mmvq_get_config_moe_gcn(type, J, k_mode);
#elif defined(RDNA4)
    return ggml_cuda_mmvq_get_config_moe_rdna4(type, J, k_mode);
#elif defined(RDNA4_M)
    return ggml_cuda_mmvq_get_config_moe_rdna4_m(type, J, k_mode);
#elif defined(RDNA3_5)
    return ggml_cuda_mmvq_get_config_moe_rdna3_5(type, J, k_mode);
#elif defined(RDNA3_0)
    return ggml_cuda_mmvq_get_config_moe_rdna3(type, J, k_mode);
#elif defined(RDNA2)
    return ggml_cuda_mmvq_get_config_moe_rdna2(type, J, k_mode);
#elif defined(RDNA1)
    return ggml_cuda_mmvq_get_config_moe_rdna1(type, J, k_mode);
#else
    return ggml_cuda_mmvq_get_config_moe_pascal_older(type, J, k_mode);
#endif // defined(CDNA1)
#else
#if !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return ggml_cuda_mmvq_get_config_moe_gb10(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_BLACKWELL
    return ggml_cuda_mmvq_get_config_moe_blackwell(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
    return ggml_cuda_mmvq_get_config_moe_ada(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE
    return ggml_cuda_mmvq_get_config_ampere(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return ggml_cuda_mmvq_get_config_moe_orin(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return ggml_cuda_mmvq_get_config_moe_ampere(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return ggml_cuda_mmvq_get_config_moe_turing(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return ggml_cuda_mmvq_get_config_moe_volta(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return ggml_cuda_mmvq_get_config_moe_pascal_dp4a(type, J, k_mode);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
#else
    return ggml_cuda_mmvq_get_config_moe_pascal_older(type, J, k_mode);
#endif // !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_GB10
#endif // GGML_USE_HIP
}

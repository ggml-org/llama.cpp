#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "dequantize.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <mutex>
#include <map>
#include <tuple>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_TQ1_58:  return vec_dot_tq1_58_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_58:  return VDR_TQ1_58_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q4_1:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1 || table_id == MMVQ_PARAMETERS_RDNA3_5) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                if (table_id == MMVQ_PARAMETERS_RDNA3_5 &&
                    (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_TQ1_0)) {
                    return 2;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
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

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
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

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (!is_group && ncols_dst == 1 && rows_per_cuda_block == 2 && !small_k &&
                      (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
            const int kbx0 = kbx_offset + kbx;
            const int kbx1 = kbx0 + stride_row_x;
            if constexpr (type == GGML_TYPE_Q4_1) {
                float d0, d1;
                vec_dot_q4_1_q8_1_2rows(vx, vx, &y[kby], kbx0, kbx1, kqs, d0, d1);
                tmp[0][0] += d0;
                tmp[0][1] += d1;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        vec_dot_q4_1_q8_1_2rows(vgate, vgate, &y[kby], kbx0, kbx1, kqs, d0, d1);
                        tmp_gate[0][0] += d0;
                        tmp_gate[0][1] += d1;
                    }
                }
            } else if constexpr (type == GGML_TYPE_TQ1_0) {
                float d0, d1;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float g0, g1;
                        vec_dot_tq1_0_q8_1_2rows_2weights(
                            vx, vx, vgate, vgate, &y[kby], kbx0, kbx1, kqs,
                            d0, d1, g0, g1);
                        tmp[0][0] += d0;
                        tmp[0][1] += d1;
                        tmp_gate[0][0] += g0;
                        tmp_gate[0][1] += g1;
                    } else {
                        vec_dot_tq1_0_q8_1_2rows(vx, vx, &y[kby], kbx0, kbx1, kqs, d0, d1);
                        tmp[0][0] += d0;
                        tmp[0][1] += d1;
                    }
                } else {
                    vec_dot_tq1_0_q8_1_2rows(vx, vx, &y[kby], kbx0, kbx1, kqs, d0, d1);
                    tmp[0][0] += d0;
                    tmp[0][1] += d1;
                }
            } else {
                float d0, d1;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float g0, g1;
                        vec_dot_tq2_0_q8_1_2rows_2weights(
                            vx, vx, vgate, vgate, &y[kby], kbx0, kbx1, kqs,
                            d0, d1, g0, g1);
                        tmp[0][0] += d0;
                        tmp[0][1] += d1;
                        tmp_gate[0][0] += g0;
                        tmp_gate[0][1] += g1;
                    } else {
                        vec_dot_tq2_0_q8_1_2rows(vx, vx, &y[kby], kbx0, kbx1, kqs, d0, d1);
                        tmp[0][0] += d0;
                        tmp[0][1] += d1;
                    }
                } else {
                    vec_dot_tq2_0_q8_1_2rows(vx, vx, &y[kby], kbx0, kbx1, kqs, d0, d1);
                    tmp[0][0] += d0;
                    tmp[0][1] += d1;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
                    if constexpr (has_fusion && !small_k) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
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
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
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
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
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
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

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

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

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
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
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

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    const bool has_fusion = mmvq_has_fusion(fusion);
    GGML_ASSERT((ncols_dst == 1 || !has_fusion) && "fusion only supported for ncols_dst=1");

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const auto flags = ncols_dst == 1 ? mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids) : std::pair<bool, bool>{};
    const bool small_k     = flags.first;
    const bool halve_iters = can_halve_iters && flags.second;

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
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
            if (small_k) {
                launch(mul_mat_vec_q<type, 1, fused, true>);
            } else if (halve_iters) {
                launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
            } else {
                launch(mul_mat_vec_q<type, 1, fused>);
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    switch (ncols_dst) {
        case 2: launch(mul_mat_vec_q<type, 2, false>); break;
        case 3: launch(mul_mat_vec_q<type, 3, false>); break;
        case 4: launch(mul_mat_vec_q<type, 4, false>); break;
        case 5: launch(mul_mat_vec_q<type, 5, false>); break;
        case 6: launch(mul_mat_vec_q<type, 6, false>); break;
        case 7: launch(mul_mat_vec_q<type, 7, false>); break;
        case 8: launch(mul_mat_vec_q<type, 8, false>); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_58:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_58>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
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

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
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
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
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
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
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

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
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

static __device__ __forceinline__ block_tq2_0 tq1_pack_tq2_0(const int8_t * q, const ggml_half d) {
    block_tq2_0 out;
    for (int c = 0; c < 2; ++c) {
        for (int m = 0; m < 32; ++m) {
            uint8_t packed = 0;
            for (int n = 0; n < 4; ++n) {
                const int idx = c*128 + n*32 + m;
                packed |= (uint8_t) ((q[idx] + 1) & 3) << (2*n);
            }
            out.qs[c*32 + m] = packed;
        }
    }
    out.d = d;
    return out;
}

// Compact decode shadow: 64 base-81 codes (7 bits each, 4 trits per code) in 56 bytes plus the fp16 scale.
// This is 58 bytes/block instead of 66 for TQ2_0 and decodes with a shared 81-entry LUT plus dp4a.
struct block_tq1_b81 {
    uint8_t qs[56];
    ggml_half d;
};
static_assert(sizeof(block_tq1_b81) == 58, "wrong block_tq1_b81 size");

static __device__ __constant__ uint32_t k_tq1_b81_lut[81] = {
    0xFFFFFFFFu, 0xFFFFFF00u, 0xFFFFFF01u, 0xFFFF00FFu, 0xFFFF0000u, 0xFFFF0001u,
    0xFFFF01FFu, 0xFFFF0100u, 0xFFFF0101u, 0xFF00FFFFu, 0xFF00FF00u, 0xFF00FF01u,
    0xFF0000FFu, 0xFF000000u, 0xFF000001u, 0xFF0001FFu, 0xFF000100u, 0xFF000101u,
    0xFF01FFFFu, 0xFF01FF00u, 0xFF01FF01u, 0xFF0100FFu, 0xFF010000u, 0xFF010001u,
    0xFF0101FFu, 0xFF010100u, 0xFF010101u, 0x00FFFFFFu, 0x00FFFF00u, 0x00FFFF01u,
    0x00FF00FFu, 0x00FF0000u, 0x00FF0001u, 0x00FF01FFu, 0x00FF0100u, 0x00FF0101u,
    0x0000FFFFu, 0x0000FF00u, 0x0000FF01u, 0x000000FFu, 0x00000000u, 0x00000001u,
    0x000001FFu, 0x00000100u, 0x00000101u, 0x0001FFFFu, 0x0001FF00u, 0x0001FF01u,
    0x000100FFu, 0x00010000u, 0x00010001u, 0x000101FFu, 0x00010100u, 0x00010101u,
    0x01FFFFFFu, 0x01FFFF00u, 0x01FFFF01u, 0x01FF00FFu, 0x01FF0000u, 0x01FF0001u,
    0x01FF01FFu, 0x01FF0100u, 0x01FF0101u, 0x0100FFFFu, 0x0100FF00u, 0x0100FF01u,
    0x010000FFu, 0x01000000u, 0x01000001u, 0x010001FFu, 0x01000100u, 0x01000101u,
    0x0101FFFFu, 0x0101FF00u, 0x0101FF01u, 0x010100FFu, 0x01010000u, 0x01010001u,
    0x010101FFu, 0x01010100u, 0x01010101u,
};

static __device__ __forceinline__ block_tq1_b81 tq1_pack_b81(const int8_t * q, const ggml_half d) {
    block_tq1_b81 out;
    out.d = d;
    for (int c = 0; c < 8; ++c) {
        uint64_t bits = 0;
        for (int k = 0; k < 8; ++k) {
            const int idx = c*32 + k*4;
            const uint32_t code = (uint32_t)(q[idx + 0] + 1) + 3u*(uint32_t)(q[idx + 1] + 1) +
                                  9u*(uint32_t)(q[idx + 2] + 1) + 27u*(uint32_t)(q[idx + 3] + 1);
            bits |= ((uint64_t) code) << (7*k);
        }
        for (int b = 0; b < 7; ++b) {
            out.qs[c*7 + b] = (uint8_t) (bits >> (8*b));
        }
    }
    return out;
}

// TQ1_58 -> TQ2_0 device shadow conversion: same trits and fp16 scales, repacked from base-3 (53 bytes) to TQ2_0's 2-bit layout (66 bytes).
static __global__ void tq1_58_to_tq2_0_kernel(
        const block_tq1_58 * __restrict__ src, block_tq2_0 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t q[QK_TQ1_58];
        tq1_58_decode_block_dev(&src[i], q);
        dst[i] = tq1_pack_tq2_0(q, src[i].d);
    }
}

// TQ1_0 -> TQ2_0 device shadow conversion: same trits and fp16 scales, repacked from the 5/4-trit byte layout to TQ2_0's 2-bit layout.
static __global__ void tq1_0_to_tq2_0_kernel(
        const block_tq1_0 * __restrict__ src, block_tq2_0 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t q[QK_K];
#pragma unroll
        for (int e = 0; e < QK_K; ++e) {
            q[e] = (int8_t) tq1_0_symbol(&src[i], e);
        }
        dst[i] = tq1_pack_tq2_0(q, src[i].d);
    }
}

static std::mutex g_tq1_shadow_mutex;
static std::map<std::tuple<int, const void *, size_t, int>, void *> g_tq1_shadow_cache;
static std::map<std::tuple<int, const void *, const void *, size_t, int>, void *> g_tq1_pair_shadow_cache;
static std::map<std::tuple<int, const void *, size_t, int>, void *> g_tq1_b81_cache;
static std::map<std::tuple<int, const void *, const void *, size_t, int>, void *> g_tq1_pair_b81_cache;

void ggml_cuda_tq1_clear_shadow_cache_for_range(const void * base, size_t size) {
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    if (g_tq1_shadow_cache.empty() && g_tq1_pair_shadow_cache.empty() && g_tq1_b81_cache.empty() && g_tq1_pair_b81_cache.empty()) {
        return;
    }
    const std::uintptr_t lo = (std::uintptr_t) base;
    const std::uintptr_t hi = lo + size;
    int cur = -1;
    CUDA_CHECK(cudaGetDevice(&cur));
    for (auto it = g_tq1_shadow_cache.begin(); it != g_tq1_shadow_cache.end();) {
        const std::uintptr_t p = (std::uintptr_t) std::get<1>(it->first);
        if (p >= lo && p < hi) {
            CUDA_CHECK(cudaSetDevice(std::get<0>(it->first)));
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_shadow_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_pair_shadow_cache.begin(); it != g_tq1_pair_shadow_cache.end();) {
        const std::uintptr_t p0 = (std::uintptr_t) std::get<1>(it->first);
        const std::uintptr_t p1 = (std::uintptr_t) std::get<2>(it->first);
        if ((p0 >= lo && p0 < hi) || (p1 >= lo && p1 < hi)) {
            CUDA_CHECK(cudaSetDevice(std::get<0>(it->first)));
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_pair_shadow_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_b81_cache.begin(); it != g_tq1_b81_cache.end();) {
        const std::uintptr_t p = (std::uintptr_t) std::get<1>(it->first);
        if (p >= lo && p < hi) {
            CUDA_CHECK(cudaSetDevice(std::get<0>(it->first)));
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_b81_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_pair_b81_cache.begin(); it != g_tq1_pair_b81_cache.end();) {
        const std::uintptr_t p0 = (std::uintptr_t) std::get<1>(it->first);
        const std::uintptr_t p1 = (std::uintptr_t) std::get<2>(it->first);
        if ((p0 >= lo && p0 < hi) || (p1 >= lo && p1 < hi)) {
            CUDA_CHECK(cudaSetDevice(std::get<0>(it->first)));
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_pair_b81_cache.erase(it);
        } else {
            ++it;
        }
    }
    if (cur >= 0) {
        CUDA_CHECK(cudaSetDevice(cur));
    }
}

void ggml_cuda_tq1_clear_shadow_cache_for_device(int device) {
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    if (g_tq1_shadow_cache.empty() && g_tq1_pair_shadow_cache.empty() && g_tq1_b81_cache.empty() && g_tq1_pair_b81_cache.empty()) {
        return;
    }
    int cur = -1;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(device));
    for (auto it = g_tq1_shadow_cache.begin(); it != g_tq1_shadow_cache.end();) {
        if (std::get<0>(it->first) == device) {
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_shadow_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_pair_shadow_cache.begin(); it != g_tq1_pair_shadow_cache.end();) {
        if (std::get<0>(it->first) == device) {
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_pair_shadow_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_b81_cache.begin(); it != g_tq1_b81_cache.end();) {
        if (std::get<0>(it->first) == device) {
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_b81_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_tq1_pair_b81_cache.begin(); it != g_tq1_pair_b81_cache.end();) {
        if (std::get<0>(it->first) == device) {
            CUDA_CHECK(cudaFree(it->second));
            it = g_tq1_pair_b81_cache.erase(it);
        } else {
            ++it;
        }
    }
    if (cur >= 0) {
        CUDA_CHECK(cudaSetDevice(cur));
    }
}

const void * ggml_cuda_tq1_get_shadow_tq2_0(const ggml_tensor * tensor, cudaStream_t stream) {
    GGML_ASSERT((tensor->type == GGML_TYPE_TQ1_58 || tensor->type == GGML_TYPE_TQ1_0) && ggml_is_contiguous(tensor));
    const int device = ggml_cuda_get_device();
    const auto key = std::make_tuple(device, (const void *) tensor->data, (size_t) ggml_nbytes(tensor), (int) tensor->type);
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    const auto it = g_tq1_shadow_cache.find(key);
    if (it != g_tq1_shadow_cache.end()) {
        return it->second;
    }

    const int64_t n_blocks = ggml_nelements(tensor) / QK_K;
    void * dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, (size_t) n_blocks * sizeof(block_tq2_0)));
    const int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_blocks + threads - 1) / threads, 65535);
    if (tensor->type == GGML_TYPE_TQ1_58) {
        tq1_58_to_tq2_0_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_58 *) tensor->data, (block_tq2_0 *) dst, n_blocks);
    } else {
        tq1_0_to_tq2_0_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_0 *) tensor->data, (block_tq2_0 *) dst, n_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    g_tq1_shadow_cache.emplace(key, dst);
    return dst;
}

static __global__ void tq1_58_pair_to_tq2_0_kernel(
        const block_tq1_58 * __restrict__ gate, const block_tq1_58 * __restrict__ up,
        block_tq2_0 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t qg[QK_TQ1_58];
        int8_t qu[QK_TQ1_58];
        tq1_58_decode_block_dev(&gate[i], qg);
        tq1_58_decode_block_dev(&up[i], qu);
        dst[2*i + 0] = tq1_pack_tq2_0(qg, gate[i].d);
        dst[2*i + 1] = tq1_pack_tq2_0(qu, up[i].d);
    }
}

static __global__ void tq1_0_pair_to_tq2_0_kernel(
        const block_tq1_0 * __restrict__ gate, const block_tq1_0 * __restrict__ up,
        block_tq2_0 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t qg[QK_K];
        int8_t qu[QK_K];
#pragma unroll
        for (int e = 0; e < QK_K; ++e) {
            qg[e] = (int8_t) tq1_0_symbol(&gate[i], e);
            qu[e] = (int8_t) tq1_0_symbol(&up[i], e);
        }
        dst[2*i + 0] = tq1_pack_tq2_0(qg, gate[i].d);
        dst[2*i + 1] = tq1_pack_tq2_0(qu, up[i].d);
    }
}

static const void * ggml_cuda_tq1_get_shadow_pair_tq2_0(const ggml_tensor * gate, const ggml_tensor * up, cudaStream_t stream) {
    GGML_ASSERT((gate->type == GGML_TYPE_TQ1_58 || gate->type == GGML_TYPE_TQ1_0) && up->type == gate->type);
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(up));
    const int device = ggml_cuda_get_device();
    const auto key = std::make_tuple(device, (const void *) gate->data, (const void *) up->data, (size_t) ggml_nbytes(gate), (int) gate->type);
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    const auto it = g_tq1_pair_shadow_cache.find(key);
    if (it != g_tq1_pair_shadow_cache.end()) {
        return it->second;
    }

    GGML_ASSERT(ggml_nelements(gate) == ggml_nelements(up));
    const int64_t n_blocks = ggml_nelements(gate) / QK_K;
    void * dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, (size_t) n_blocks * 2 * sizeof(block_tq2_0)));
    const int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_blocks + threads - 1) / threads, 65535);
    if (gate->type == GGML_TYPE_TQ1_58) {
        tq1_58_pair_to_tq2_0_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_58 *) gate->data, (const block_tq1_58 *) up->data, (block_tq2_0 *) dst, n_blocks);
    } else {
        tq1_0_pair_to_tq2_0_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_0 *) gate->data, (const block_tq1_0 *) up->data, (block_tq2_0 *) dst, n_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    g_tq1_pair_shadow_cache.emplace(key, dst);
    return dst;
}

static __global__ void tq1_58_to_b81_kernel(
        const block_tq1_58 * __restrict__ src, block_tq1_b81 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t q[QK_TQ1_58];
        tq1_58_decode_block_dev(&src[i], q);
        dst[i] = tq1_pack_b81(q, src[i].d);
    }
}

static __global__ void tq1_0_to_b81_kernel(
        const block_tq1_0 * __restrict__ src, block_tq1_b81 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t q[QK_K];
#pragma unroll
        for (int e = 0; e < QK_K; ++e) {
            q[e] = (int8_t) tq1_0_symbol(&src[i], e);
        }
        dst[i] = tq1_pack_b81(q, src[i].d);
    }
}

static __global__ void tq1_58_pair_to_b81_kernel(
        const block_tq1_58 * __restrict__ gate, const block_tq1_58 * __restrict__ up,
        block_tq1_b81 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t qg[QK_TQ1_58];
        int8_t qu[QK_TQ1_58];
        tq1_58_decode_block_dev(&gate[i], qg);
        tq1_58_decode_block_dev(&up[i], qu);
        dst[2*i + 0] = tq1_pack_b81(qg, gate[i].d);
        dst[2*i + 1] = tq1_pack_b81(qu, up[i].d);
    }
}

static __global__ void tq1_0_pair_to_b81_kernel(
        const block_tq1_0 * __restrict__ gate, const block_tq1_0 * __restrict__ up,
        block_tq1_b81 * __restrict__ dst, const int64_t n_blocks) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n_blocks;
            i += (int64_t) gridDim.x * blockDim.x) {
        int8_t qg[QK_K];
        int8_t qu[QK_K];
#pragma unroll
        for (int e = 0; e < QK_K; ++e) {
            qg[e] = (int8_t) tq1_0_symbol(&gate[i], e);
            qu[e] = (int8_t) tq1_0_symbol(&up[i], e);
        }
        dst[2*i + 0] = tq1_pack_b81(qg, gate[i].d);
        dst[2*i + 1] = tq1_pack_b81(qu, up[i].d);
    }
}

static const void * ggml_cuda_tq1_get_shadow_b81(const ggml_tensor * tensor, cudaStream_t stream) {
    GGML_ASSERT((tensor->type == GGML_TYPE_TQ1_58 || tensor->type == GGML_TYPE_TQ1_0) && ggml_is_contiguous(tensor));
    const int device = ggml_cuda_get_device();
    const auto key = std::make_tuple(device, (const void *) tensor->data, (size_t) ggml_nbytes(tensor), (int) tensor->type);
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    const auto it = g_tq1_b81_cache.find(key);
    if (it != g_tq1_b81_cache.end()) {
        return it->second;
    }
    const int64_t n_blocks = ggml_nelements(tensor) / QK_K;
    void * dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, (size_t) n_blocks * sizeof(block_tq1_b81)));
    const int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_blocks + threads - 1) / threads, 65535);
    if (tensor->type == GGML_TYPE_TQ1_58) {
        tq1_58_to_b81_kernel<<<blocks, threads, 0, stream>>>((const block_tq1_58 *) tensor->data, (block_tq1_b81 *) dst, n_blocks);
    } else {
        tq1_0_to_b81_kernel<<<blocks, threads, 0, stream>>>((const block_tq1_0 *) tensor->data, (block_tq1_b81 *) dst, n_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    g_tq1_b81_cache.emplace(key, dst);
    return dst;
}

static const void * ggml_cuda_tq1_get_shadow_pair_b81(const ggml_tensor * gate, const ggml_tensor * up, cudaStream_t stream) {
    GGML_ASSERT((gate->type == GGML_TYPE_TQ1_58 || gate->type == GGML_TYPE_TQ1_0) && up->type == gate->type);
    GGML_ASSERT(ggml_is_contiguous(gate) && ggml_is_contiguous(up));
    const int device = ggml_cuda_get_device();
    const auto key = std::make_tuple(device, (const void *) gate->data, (const void *) up->data, (size_t) ggml_nbytes(gate), (int) gate->type);
    std::lock_guard<std::mutex> lock(g_tq1_shadow_mutex);
    const auto it = g_tq1_pair_b81_cache.find(key);
    if (it != g_tq1_pair_b81_cache.end()) {
        return it->second;
    }
    GGML_ASSERT(ggml_nelements(gate) == ggml_nelements(up));
    const int64_t n_blocks = ggml_nelements(gate) / QK_K;
    void * dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, (size_t) n_blocks * 2 * sizeof(block_tq1_b81)));
    const int threads = 256;
    const int blocks = (int) std::min<int64_t>((n_blocks + threads - 1) / threads, 65535);
    if (gate->type == GGML_TYPE_TQ1_58) {
        tq1_58_pair_to_b81_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_58 *) gate->data, (const block_tq1_58 *) up->data, (block_tq1_b81 *) dst, n_blocks);
    } else {
        tq1_0_pair_to_b81_kernel<<<blocks, threads, 0, stream>>>(
            (const block_tq1_0 *) gate->data, (const block_tq1_0 *) up->data, (block_tq1_b81 *) dst, n_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    g_tq1_pair_b81_cache.emplace(key, dst);
    return dst;
}

static __device__ __forceinline__ uint64_t tq1_b81_load7(const uint8_t * p) {
    uint64_t v = 0;
#pragma unroll
    for (int b = 0; b < 7; ++b) {
        v |= ((uint64_t) p[b]) << (8*b);
    }
    return v;
}

static __device__ __forceinline__ float vec_dot_tq1_b81_q8_1(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs, const uint32_t * lut) {
    const block_tq1_b81 * bq = (const block_tq1_b81 *) vbq + kbx;
    const uint64_t bits = tq1_b81_load7(bq->qs + 7*iqs);
    const block_q8_1 * q8 = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t code = (uint32_t) ((bits >> (7*k)) & 0x7F);
        sumi = ggml_cuda_dp4a((int) lut[code], get_int_b4(q8->qs, k), sumi);
    }
    return (float) bq->d * __low2float(q8->ds) * (float) sumi;
}

static __device__ __forceinline__ void vec_dot_tq1_b81_q8_1_2weights(
        const void * __restrict__ vbq0, const void * __restrict__ vbq1, const block_q8_1 * __restrict__ bq8_1,
        const int kbx0, const int kbx1, const int iqs, const uint32_t * lut, float & out0, float & out1) {
    const block_tq1_b81 * bq0 = (const block_tq1_b81 *) vbq0 + kbx0;
    const block_tq1_b81 * bq1 = (const block_tq1_b81 *) vbq1 + kbx1;
    const uint64_t bits0 = tq1_b81_load7(bq0->qs + 7*iqs);
    const uint64_t bits1 = tq1_b81_load7(bq1->qs + 7*iqs);
    const block_q8_1 * q8 = bq8_1 + iqs;
    int sum0 = 0;
    int sum1 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int u = get_int_b4(q8->qs, k);
        const uint32_t code0 = (uint32_t) ((bits0 >> (7*k)) & 0x7F);
        const uint32_t code1 = (uint32_t) ((bits1 >> (7*k)) & 0x7F);
        sum0 = ggml_cuda_dp4a((int) lut[code0], u, sum0);
        sum1 = ggml_cuda_dp4a((int) lut[code1], u, sum1);
    }
    const float d8 = __low2float(q8->ds);
    out0 = (float) bq0->d * d8 * (float) sum0;
    out1 = (float) bq1->d * d8 * (float) sum1;
}

static __global__ void mul_mat_vec_tq1_b81_1out(
        const void * __restrict__ vx_ptr, const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst_ptr, const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    __shared__ uint32_t lut[81];
    for (int i = threadIdx.x; i < 81; i += blockDim.x) {
        lut[i] = k_tq1_b81_lut[i];
    }
    __syncthreads();
    constexpr int qk = QK_K;
    constexpr int qi = QI_TQ2_0;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = warp_size / qi;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    float sum = 0.0f;
    for (int kbx = tid / qi; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int iqs = tid % qi;
        const int kbx0 = row0 * stride_row_x + kbx;
        sum += vec_dot_tq1_b81_q8_1(vx_ptr, &vy[kby], kbx0, iqs, lut);
    }
    sum = warp_reduce_sum<warp_size>(sum);
    if (tid == 0 && row0 < nrows_dst) {
        if (type_dst == GGML_TYPE_F32) {
            ((float *) dst_ptr)[row0] = sum;
        } else {
            ((nv_bfloat16 *) dst_ptr)[row0] = ggml_cuda_cast<nv_bfloat16>(sum);
        }
    }
}

static __global__ void mul_mat_vec_tq1_b81_2out_pair(
        const void * __restrict__ pair_ptr, const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst_ptr, const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    __shared__ uint32_t lut[81];
    for (int i = threadIdx.x; i < 81; i += blockDim.x) {
        lut[i] = k_tq1_b81_lut[i];
    }
    __syncthreads();
    constexpr int qk = QK_K;
    constexpr int qi = QI_TQ2_0;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = warp_size / qi;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    float sum_gate = 0.0f;
    float sum_up = 0.0f;
    for (int kbx = tid / qi; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int iqs = tid % qi;
        const int idx = row0 * stride_row_x + kbx;
        float dg, du;
        vec_dot_tq1_b81_q8_1_2weights(pair_ptr, pair_ptr, &vy[kby], 2*idx, 2*idx + 1, iqs, lut, dg, du);
        sum_gate += dg;
        sum_up += du;
    }
    sum_gate = warp_reduce_sum<warp_size>(sum_gate);
    sum_up = warp_reduce_sum<warp_size>(sum_up);
    if (tid == 0 && row0 < nrows_dst) {
        const float result = sum_up * ggml_cuda_op_silu_single(sum_gate);
        if (type_dst == GGML_TYPE_F32) {
            ((float *) dst_ptr)[row0] = result;
        } else {
            ((nv_bfloat16 *) dst_ptr)[row0] = ggml_cuda_cast<nv_bfloat16>(result);
        }
    }
}

// Single Q4_1 mat-vec for a single token: one warp per output row, matching the paired Q4_1 kernel's layout.
static __global__ void mul_mat_vec_q_q4_1_1out(
        const void * __restrict__ vx_ptr, const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst_ptr, const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    constexpr int qk = QK4_1;
    constexpr int qi = QI4_1;
    constexpr int vdr = VDR_Q4_1_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    float sum = 0.0f;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
        const int kbx0 = row0 * stride_row_x + kbx;

        sum += vec_dot_q4_1_q8_1(vx_ptr, &vy[kby], kbx0, kqs);
    }

    sum = warp_reduce_sum<warp_size>(sum);

    if (tid == 0 && row0 < nrows_dst) {
        if (type_dst == GGML_TYPE_F32) {
            ((float *) dst_ptr)[row0] = sum;
        } else {
            ((nv_bfloat16 *) dst_ptr)[row0] = ggml_cuda_cast<nv_bfloat16>(sum);
        }
    }
}

// Two Q4_1 mat-vecs with the same single-token activation: each warp handles one row of both weights and loads the activation q8_1 blocks once.
static __global__ void mul_mat_vec_q_q4_1_2out(
        const void * __restrict__ vx0_ptr, const void * __restrict__ vx1_ptr,
        const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst0_ptr, void * __restrict__ dst1_ptr,
        const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    constexpr int qk = QK4_1;
    constexpr int qi = QI4_1;
    constexpr int vdr = VDR_Q4_1_Q8_1_MMVQ;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
        const int kbx0 = row0 * stride_row_x + kbx;

        float d0, d1;
        vec_dot_q4_1_q8_1_2weights(vx0_ptr, vx1_ptr, &vy[kby], kbx0, kqs, d0, d1);
        sum0 += d0;
        sum1 += d1;
    }

    sum0 = warp_reduce_sum<warp_size>(sum0);
    sum1 = warp_reduce_sum<warp_size>(sum1);

    if (tid == 0 && row0 < nrows_dst) {
        if (type_dst == GGML_TYPE_F32) {
            float * dst0 = (float *) dst0_ptr;
            float * dst1 = (float *) dst1_ptr;
            dst0[row0] = sum0;
            dst1[row0] = sum1;
        } else {
            nv_bfloat16 * dst0 = (nv_bfloat16 *) dst0_ptr;
            nv_bfloat16 * dst1 = (nv_bfloat16 *) dst1_ptr;
            dst0[row0] = ggml_cuda_cast<nv_bfloat16>(sum0);
            dst1[row0] = ggml_cuda_cast<nv_bfloat16>(sum1);
        }
    }
}

// Single-output TQ2_0 mat-vec for a single token: one warp per output row.
static __global__ void mul_mat_vec_tq2_0_1out(
        const void * __restrict__ vx_ptr, const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst_ptr, const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    constexpr int qk = QK_K;
    constexpr int qi = QI_TQ2_0;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = warp_size / qi;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    float sum = 0.0f;

    for (int kbx = tid / qi; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int iqs = tid % qi;
        const int kbx0 = row0 * stride_row_x + kbx;
        sum += vec_dot_tq2_0_q8_1(vx_ptr, &vy[kby], kbx0, iqs);
    }

    sum = warp_reduce_sum<warp_size>(sum);

    if (tid == 0 && row0 < nrows_dst) {
        if (type_dst == GGML_TYPE_F32) {
            ((float *) dst_ptr)[row0] = sum;
        } else {
            ((nv_bfloat16 *) dst_ptr)[row0] = ggml_cuda_cast<nv_bfloat16>(sum);
        }
    }
}

// Fused TQ2_0 gate/up mat-vec reading a pair shadow where each gate block is followed by its up block.
static __global__ void mul_mat_vec_tq2_0_2out_pair(
        const void * __restrict__ pair_ptr, const block_q8_1 * __restrict__ vy,
        void * __restrict__ dst_ptr, const uint32_t ncols_x, const int nrows_dst,
        const uint32_t stride_row_x, const ggml_type type_dst) {
    constexpr int qk = QK_K;
    constexpr int qi = QI_TQ2_0;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = warp_size / qi;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;

    float sum_gate = 0.0f;
    float sum_up   = 0.0f;

    for (int kbx = tid / qi; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int iqs = tid % qi;
        const int idx = row0 * stride_row_x + kbx;

        float dg, du;
        vec_dot_tq2_0_q8_1_2weights(pair_ptr, pair_ptr, &vy[kby], 2*idx, 2*idx + 1, iqs, dg, du);
        sum_gate += dg;
        sum_up   += du;
    }

    sum_gate = warp_reduce_sum<warp_size>(sum_gate);
    sum_up   = warp_reduce_sum<warp_size>(sum_up);

    if (tid == 0 && row0 < nrows_dst) {
        const float result = sum_up * ggml_cuda_op_silu_single(sum_gate);
        if (type_dst == GGML_TYPE_F32) {
            ((float *) dst_ptr)[row0] = result;
        } else {
            ((nv_bfloat16 *) dst_ptr)[row0] = ggml_cuda_cast<nv_bfloat16>(result);
        }
    }
}

void ggml_cuda_mul_mat_vec_q_2out(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_a, const ggml_tensor * src0_b, const ggml_tensor * src1,
        ggml_tensor * dst_a, ggml_tensor * dst_b) {
    GGML_ASSERT(src0_a->type == GGML_TYPE_Q4_1 && src0_b->type == GGML_TYPE_Q4_1);
    GGML_ASSERT(src0_a->ne[0] == src0_b->ne[0] && src0_a->ne[1] == src0_b->ne[1]);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1);
    GGML_ASSERT(dst_a->type == dst_b->type && (dst_a->type == GGML_TYPE_F32 || dst_a->type == GGML_TYPE_BF16));
    GGML_ASSERT(ggml_is_contiguous(src0_a) && ggml_is_contiguous(src0_b));

    cudaStream_t stream = ctx.stream();

    const int64_t ne10 = src1->ne[0];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        src1_q8_1.alloc(ne10_padded * sizeof(block_q8_1) / QK8_1);
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, 1, 1, 1, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t ts_src0 = ggml_type_size(src0_a->type);
    const int64_t stride_row_x = src0_a->nb[1] / ts_src0;
    const int nrows = src0_a->ne[1];
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    mul_mat_vec_q_q4_1_2out<<<dim3(nrows), dim3(warp_size), 0, stream>>>(
        src0_a->data, src0_b->data, (const block_q8_1 *) src1_q8_1_d,
        dst_a->data, dst_b->data, (uint32_t) src0_a->ne[0], nrows,
        (uint32_t) stride_row_x, dst_a->type);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const auto tq1_shadow_ok = [cc](const ggml_type type) {
        return type == GGML_TYPE_TQ1_58 ||
            (type == GGML_TYPE_TQ1_0 && (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)));
    };

    if (tq1_shadow_ok(src0->type) && fusion && fusion->gate && !ids &&
        fusion->glu_op == GGML_GLU_OP_SWIGLU && !fusion->x_bias && !fusion->gate_bias &&
        !fusion->x_scale && !fusion->gate_scale &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
        fusion->gate->type == src0->type && ggml_is_contiguous(fusion->gate) &&
        fusion->gate->ne[0] == src0->ne[0] && fusion->gate->ne[1] == src0->ne[1] &&
        fusion->gate->nb[1] == src0->nb[1] &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) && ggml_is_contiguous(dst)) {
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

        const uint32_t stride_row_x = (uint32_t) (src0->nb[1] / ggml_type_size(src0->type));
        const int nrows = (int) src0->ne[1];
        const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

        const void * pair_shadow = ggml_cuda_tq1_get_shadow_pair_b81(fusion->gate, src0, stream);
        mul_mat_vec_tq1_b81_2out_pair<<<dim3(nrows), dim3(warp_size), 0, stream>>>(
            pair_shadow, (const block_q8_1 *) src1_q8_1_d,
            dst->data, (uint32_t) src0->ne[0], nrows, stride_row_x, dst->type);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (tq1_shadow_ok(src0->type) && !ids && !fusion &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) && ggml_is_contiguous(dst)) {
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);
        const void * shadow = ggml_cuda_tq1_get_shadow_b81(src0, stream);
        const uint32_t stride_row_x = (uint32_t) (src0->nb[1] / ggml_type_size(src0->type));
        const int nrows = (int) src0->ne[1];
        const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

        mul_mat_vec_tq1_b81_1out<<<dim3(nrows), dim3(warp_size), 0, stream>>>(
            shadow, (const block_q8_1 *) src1_q8_1_d, dst->data,
            (uint32_t) src0->ne[0], nrows, stride_row_x, dst->type);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (src0->type == GGML_TYPE_Q4_1 && !ids && !fusion &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const int64_t ne10 = src1->ne[0];
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        if (src1_q8_1_d == nullptr) {
            const size_t ts_src1 = ggml_type_size(src1->type);
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            src1_q8_1.alloc(ne10_padded * sizeof(block_q8_1) / QK8_1);
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, 1, 1, 1, stream);
            src1_q8_1_d = src1_q8_1.get();
        }

        const size_t ts_src0 = ggml_type_size(src0->type);
        const int64_t stride_row_x = src0->nb[1] / ts_src0;
        const int nrows = (int) src0->ne[1];
        const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
        mul_mat_vec_q_q4_1_1out<<<dim3(nrows), dim3(warp_size), 0, stream>>>(
            src0->data, (const block_q8_1 *) src1_q8_1_d, dst->data,
            (uint32_t) src0->ne[0], nrows, (uint32_t) stride_row_x, dst->type);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool src0_is_tq1_58 = src0->type == GGML_TYPE_TQ1_58 && ggml_is_contiguous(src0);
    const ggml_type type_x = src0_is_tq1_58 ? GGML_TYPE_TQ2_0 : src0->type;
    const void * src0_data = src0_is_tq1_58 ? ggml_cuda_tq1_get_shadow_tq2_0(src0, stream) : src0->data;
    const auto data_for_type = [&](const ggml_tensor * t) -> const void * {
        if (t == nullptr) {
            return nullptr;
        }
        return t->type == GGML_TYPE_TQ1_58 && ggml_is_contiguous(t) ? ggml_cuda_tq1_get_shadow_tq2_0(t, stream) : t->data;
    };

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
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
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
            fusion_local.shared_up   = data_for_type(fusion->shared_up);
            fusion_local.shared_gate = data_for_type(fusion->shared_gate);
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
            fusion_local.gate = data_for_type(fusion->gate);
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
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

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

    mul_mat_vec_q_switch_type(
        src0_data, type_x, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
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

    const bool src0_is_tq1_58 = src0->type == GGML_TYPE_TQ1_58 && ggml_is_contiguous(src0);
    const ggml_type type_x = src0_is_tq1_58 ? GGML_TYPE_TQ2_0 : src0->type;
    const void * src0_data = src0_is_tq1_58
        ? (const char *) ggml_cuda_tq1_get_shadow_tq2_0(src0, stream) + (size_t) row_low * stride_row_x * sizeof(block_tq2_0)
        : (const void *) src0_dd_i;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_data, type_x, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

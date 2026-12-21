#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "mmid.cuh"
#include "quantize-types.cuh"

#include <climits>

#define MMQ_DP4A_MAX_BATCH_SIZE 64 // Max. batch size to use for dp4a MMQ kernels when FP16 tensor cores are available.
#define MMQ_ITER_K             256
#define MMQ_ITER_K_FP4         512
#define MMQ_ITER_K_F32          32
#define MMQ_ITER_K_F16          64
#define MMQ_NWARPS               8

// Decouple shared memory tile sizes from WARP_SIZE to allow for different warp sizes.
// The K dimension of the tiles has either,
// 1*MMQ_TILE_NE_K==32 (always for TILE_Y_K) or 2*MMQ_TILE_NE_K==64 (typically for TILE_X_K),
// 32 bit elements for the quantized data (does not include scales).
// In other words, the size of the quantized data in the K dimension is a multiple of MMQ_TILE_NE_K.
// The final tile size in K direction is padded to avoid shared memory bank conflicts,
// in terms of 32 bit elements that means K % 2 == 1 for dp4a or K % 8 == 4 for mma.
#define MMQ_TILE_NE_K 32

// block_q8_1_mmq has (128 8-bit ints == 32 32-bit ints + 4 32-bit scales)
#define MMQ_TILE_Y_K     (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)
#define MMQ_TILE_Y_FP4_K MMQ_TILE_Y_K

struct block_f32_mmq {
    float qs[MMQ_ITER_K_F32];
};

struct block_f16_mmq {
    half qs[MMQ_ITER_K_F16];
};

struct block_bf16_mmq {
    nv_bfloat16 qs[MMQ_ITER_K_F16];
};

static_assert(sizeof(block_f32_mmq)  == MMQ_TILE_NE_K * sizeof(int), "Unexpected block_f32_mmq size");
static_assert(sizeof(block_f16_mmq)  == MMQ_TILE_NE_K * sizeof(int), "Unexpected block_f16_mmq size");
static_assert(sizeof(block_bf16_mmq) == MMQ_TILE_NE_K * sizeof(int), "Unexpected block_bf16_mmq size");

enum ggml_cuda_mmq_sram_layout {
    GGML_CUDA_MMQ_SRAM_LAYOUT_F32,
    GGML_CUDA_MMQ_SRAM_LAYOUT_F16,
    GGML_CUDA_MMQ_SRAM_LAYOUT_BF16,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_1,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_FP4,   // MXFP4 and NVFP4 on Blackwell.
    GGML_CUDA_MMQ_SRAM_LAYOUT_NVFP4, // Generic NVFP4
};

static constexpr __host__ __device__ int ggml_cuda_mmq_get_sram_stride_base(ggml_cuda_mmq_sram_layout sram_layout) {
    switch (sram_layout) {
        case GGML_CUDA_MMQ_SRAM_LAYOUT_F32:
        case GGML_CUDA_MMQ_SRAM_LAYOUT_F16:
        case GGML_CUDA_MMQ_SRAM_LAYOUT_BF16:
            return MMQ_TILE_NE_K;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0:
            return MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI4_0;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_1:
            return MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI4_1;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1:
            return 2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_1;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K   + MMQ_TILE_NE_K/8;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_FP4:
            return 2*MMQ_TILE_NE_K + 8;
        case GGML_CUDA_MMQ_SRAM_LAYOUT_NVFP4:
            return 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2;
        default:
            return -1;
    }
}

static constexpr __host__ __device__ int ggml_cuda_mmq_calc_sram_stride(ggml_cuda_mmq_sram_layout sram_layout, int padding) {
    if (padding == 0) {
        return ggml_cuda_mmq_get_sram_stride_base(sram_layout);
    }
    return ((ggml_cuda_mmq_get_sram_stride_base(sram_layout) + padding - 1) / (2*padding)) * (2*padding) + padding;
}

static_assert(ggml_cuda_mmq_calc_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_FP4, 4) == ggml_cuda_mmq_calc_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, 4), "Wrong tile size for MXFP4");

// Config options for the MMQ kernel.
// Should not affect results, only speed/register pressure/shared memory use.
struct ggml_cuda_mmq_config {
    ggml_type                 type;          // src0->type
    ggml_prec                 prec_acc;      // Precision of the accumulators.
    int                       nthreads;      // Number of threads per CUDA block.
    int                       occupancy;     // Targeted occupancy for the MMA kernel.
    int                       I;             // SRAM tile width in src0->ne[1]/dst->ne[0] direction.
    int                       J;             // SRAM tile width in src1->ne[1]/dst->ne[1] direction.
    int                       rows_per_warp; // Number of rows per warp in src0->ne[1] direction (MMA kernels, 0 if unused).
    ggml_cuda_mmq_sram_layout sram_layout;   // SRAM tile length in src0->ne[0]/src1->ne[0] direction (physical 32 bit elements).
    int                       sram_padding;  // SRAM padding in 32 bit elements (0 = swizzling).
    int                       K_vram;        // VRAM tile length in src0->ne[0]/src1->ne[0] direction (logical elements).
    bool                      stream_k;      // Whether or not to use stream-k decomposition.
    bool                      fallback;      // Whether a fallback for out-of-bounds check in src0->ne[1] direction is needed.
    int                       nstages;       // Number of cp.async pipeline stages, 0 for the regular kernel.

    constexpr __host__ __device__ ggml_cuda_mmq_config(
            ggml_type type, ggml_prec prec_acc, int nthreads, int occupancy, int I, int J, int rows_per_warp,
            ggml_cuda_mmq_sram_layout sram_layout, int sram_padding, int K_vram, bool stream_k, bool fallback,
            int nstages = 0) :
        type(type), prec_acc(prec_acc), nthreads(nthreads), occupancy(occupancy), I(I), J(J), rows_per_warp(rows_per_warp),
        sram_layout(sram_layout), sram_padding(sram_padding), K_vram(K_vram), stream_k(stream_k), fallback(fallback),
        nstages(nstages) {}

    __host__ bool use_mma(const int cc) const {
        if (type == GGML_TYPE_F32) {
            return amd_mfma_available(cc) || ampere_mma_available(cc);
        }
        if (type == GGML_TYPE_F16) {
            return amd_mfma_available(cc) || amd_wmma_available(cc) || volta_mma_available(cc) || turing_mma_available(cc);
        }
        if (type == GGML_TYPE_BF16) {
            return amd_mfma_available(cc) || amd_wmma_available(cc) || ampere_mma_available(cc);
        }
        return amd_mfma_available(cc) || amd_wmma_available(cc) || turing_mma_available(cc);
    }

    constexpr __device__ bool use_mma() const {
        if (type == GGML_TYPE_F32) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMPERE_MMA_AVAILABLE)
            return true;
#else
            return false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMPERE_MMA_AVAILABLE)
        }
        if (type == GGML_TYPE_F16) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
            return true;
#else
            return false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
        }
        if (type == GGML_TYPE_BF16) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMPERE_MMA_AVAILABLE)
            return true;
#else
            return false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMPERE_MMA_AVAILABLE)
        }
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
        return true;
#else
        return false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
    }
};

#define CASE(type_, prec_acc_, nthreads_, occupancy_, I_, J_, rows_per_warp_, sram_layout_, sram_padding_, K_vram_, stream_k_, fallback_, nstages_) \
    if (type == (type_) && prec_acc == (prec_acc_) && J == (J_) && fallback == (fallback_)) {                                                       \
        static_assert((prec_acc_)      == GGML_PREC_F32 || (prec_acc_) == GGML_PREC_F16 || (prec_acc_) == GGML_PREC_BF16, "bad prec_acc");          \
        static_assert((nthreads_)      %  32 == 0 && (nthreads_)      <= 512, "bad nthreads");                                                      \
        static_assert(                               (occupancy_)     <=   8, "bad occupancy");                                                     \
        static_assert((I_)             %  32 == 0,                            "bad I");                                                             \
        static_assert((J_)             %   8 == 0 && (J_)             <= 128, "bad J");                                                             \
        static_assert((rows_per_warp_) ==  0 || (rows_per_warp_) == 16 || (rows_per_warp_) == 32 || (rows_per_warp_) == 64, "bad rows_per_warp");   \
        static_assert((sram_padding_)  ==  0 || (sram_padding_)  ==  1 || (sram_padding_)  ==  4, "bad sram_padding");                              \
        static_assert((sram_padding_)  !=  0 || (sram_layout_) == GGML_CUDA_MMQ_SRAM_LAYOUT_F32 || (sram_layout_) == GGML_CUDA_MMQ_SRAM_LAYOUT_F16 || (sram_layout_) == GGML_CUDA_MMQ_SRAM_LAYOUT_BF16, "swizzling only supported for float layouts"); \
        static_assert((type_) == GGML_TYPE_F32 ? (K_vram_) % 32 == 0 : (((type_) == GGML_TYPE_F16 || (type_) == GGML_TYPE_BF16) ? (K_vram_) % 64 == 0 : (K_vram_) % 256 == 0), "bad K_vram"); \
        static_assert((nstages_)       ==  0 || (nstages_)       >=   2,      "bad nstages");                                                       \
        static_assert((nstages_)       ==  0 || (sram_padding_)  %    4 == 0, "cp.async requires 16-byte aligned rows");                            \
        return ggml_cuda_mmq_config((type_), (prec_acc_), (nthreads_), (occupancy_), (I_), (J_), (rows_per_warp_), (sram_layout_), (sram_padding_), (K_vram_), (stream_k_), (fallback_), (nstages_)); \
    }                                                                                                                                               \

#include "mmq-config-pascal-older.cuh"
#include "mmq-config-pascal-dp4a.cuh"
#include "mmq-config-volta.cuh"
#include "mmq-config-ampere.cuh"
#include "mmq-config-ada.cuh"
#include "mmq-config-blackwell.cuh"

#ifdef GGML_USE_HIP
#include "mmq-config-gcn.cuh"
#include "mmq-config-cdna.cuh"
#include "mmq-config-rdna2.cuh"
#include "mmq-config-rdna3.cuh"
#include "mmq-config-rdna3-5.cuh"
#include "mmq-config-rdna4.cuh"
#endif // GGML_USE_HIP

#undef CASE

static constexpr __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(
        const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1, const int nstages) {
    if (nstages != 0) {
        if (blackwell_mma_available(cc) && prec_src1 == GGML_PREC_Q8) {
            return ggml_cuda_mmq_get_config_blackwell_nstages(type, J, fallback, nstages);
        }
        return ggml_cuda_mmq_config(GGML_TYPE_COUNT, GGML_PREC_F32, 256, 1, 128, 64, 0, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, 4, 256, false, true);
    }
#ifdef GGML_USE_HGGC
    if (GGML_CUDA_CC_IS_HGGC(cc)) {
        return ggml_cuda_mmq_get_config_pascal_older(type, J, fallback, GGML_PREC_F32);
    }
#endif // GGML_USE_HGGC
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return ggml_cuda_mmq_get_config_gcn(type, J, fallback, GGML_PREC_F32);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return ggml_cuda_mmq_get_config_cdna(type, J, fallback, GGML_PREC_F32);
        }
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return ggml_cuda_mmq_get_config_rdna4(type, J, fallback, GGML_PREC_F32);
        }
        if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return ggml_cuda_mmq_get_config_rdna3_5(type, J, fallback, GGML_PREC_F32);
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            return ggml_cuda_mmq_get_config_rdna3_5(type, J, fallback, GGML_PREC_F32);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {  // covers RDNA 3.0
            return ggml_cuda_mmq_get_config_rdna3(type, J, fallback, GGML_PREC_F32);
        }
        return ggml_cuda_mmq_get_config_rdna2(type, J, fallback, GGML_PREC_F32);
    }
#endif // GGML_USE_HIP
    if (blackwell_mma_available(cc)) {
        // only src1 at Q4 uses the native FP4 config, higher precisions keep src1 at Q8_1
        if (prec_src1 != GGML_PREC_Q4 && (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4)) {
            return ggml_cuda_mmq_get_config_ampere(type, J, fallback, GGML_PREC_F32);
        }
        const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
        return ggml_cuda_mmq_get_config_blackwell(type, J, fallback, prec_acc);
    }
    if (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ADA_LOVELACE) {
        const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
        return ggml_cuda_mmq_get_config_ada(type, J, fallback, prec_acc);
    }
    if (ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING) {
        const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
        return ggml_cuda_mmq_get_config_ampere(type, J, fallback, prec_acc);
    }
    if (ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA) {
        return ggml_cuda_mmq_get_config_volta(type, J, fallback, GGML_PREC_F32);
    }
    if (ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A) {
        return ggml_cuda_mmq_get_config_pascal_dp4a(type, J, fallback, GGML_PREC_F32);
    }
    return ggml_cuda_mmq_get_config_pascal_older(type, J, fallback, GGML_PREC_F32);
}

static constexpr __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
#ifdef GGML_USE_HIP
#ifdef GCN
    return ggml_cuda_mmq_get_config_gcn(type, J, fallback, GGML_PREC_F32);
#elif defined(CDNA)
    return ggml_cuda_mmq_get_config_cdna(type, J, fallback, GGML_PREC_F32);
#elif defined(RDNA4)
    return ggml_cuda_mmq_get_config_rdna4(type, J, fallback, GGML_PREC_F32);
#elif defined(RDNA4_M)
    return ggml_cuda_mmq_get_config_rdna3_5(type, J, fallback, GGML_PREC_F32);
#elif defined(RDNA3_5)
    return ggml_cuda_mmq_get_config_rdna3_5(type, J, fallback, GGML_PREC_F32);
#elif defined(RDNA3)
    return ggml_cuda_mmq_get_config_rdna3(type, J, fallback, GGML_PREC_F32);
#else
    return ggml_cuda_mmq_get_config_rdna2(type, J, fallback, GGML_PREC_F32);
#endif // CDNA
#else
#ifdef BLACKWELL_MMA_AVAILABLE
    // only src1 at Q4 uses the native FP4 config, higher precisions keep src1 at Q8_1
    if (prec_src1 != GGML_PREC_Q4 && (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4)) {
        return ggml_cuda_mmq_get_config_ampere(type, J, fallback, GGML_PREC_F32);
    }
    const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
    return ggml_cuda_mmq_get_config_blackwell(type, J, fallback, prec_acc);
#elif !defined(GGML_USE_HGGC) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
    const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
    return ggml_cuda_mmq_get_config_ada(type, J, fallback, prec_acc);
#elif defined(TURING_MMA_AVAILABLE)
    const ggml_prec prec_acc = type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_F32;
    return ggml_cuda_mmq_get_config_ampere(type, J, fallback, prec_acc);
#elif !defined(GGML_USE_HGGC) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    return ggml_cuda_mmq_get_config_volta(type, J, fallback, GGML_PREC_F32);
#elif !defined(GGML_USE_HGGC) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    return ggml_cuda_mmq_get_config_pascal_dp4a(type, J, fallback, GGML_PREC_F32);
#else
    return ggml_cuda_mmq_get_config_pascal_older(type, J, fallback, GGML_PREC_F32);
#endif // BLACKWELL_MMA_AVAILABLE
#endif // GGML_USE_HIP
    GGML_UNUSED_VARS(type, J, fallback, prec_src1);
}

static __host__ int ggml_cuda_mmq_get_type(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).type;
}

static constexpr __device__ int ggml_cuda_mmq_get_type(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type;
}

static constexpr __device__ ggml_prec ggml_cuda_mmq_get_prec_acc(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).prec_acc;
}

static constexpr __device__ int ggml_cuda_mmq_get_nthreads(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).nthreads;
}

static constexpr __device__ int ggml_cuda_mmq_get_occupancy(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).occupancy;
}

static __host__ int ggml_cuda_mmq_get_I(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).I;
}

static constexpr __device__ int ggml_cuda_mmq_get_I(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).I;
}

static __host__ int ggml_cuda_mmq_get_J(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).J;
}

static constexpr __device__ int ggml_cuda_mmq_get_J(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).J;
}

static constexpr __device__ int ggml_cuda_mmq_get_rows_per_warp(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).rows_per_warp;
}

static __host__ ggml_cuda_mmq_sram_layout ggml_cuda_mmq_get_sram_layout(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).sram_layout;
}

static constexpr __device__ ggml_cuda_mmq_sram_layout ggml_cuda_mmq_get_sram_layout(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).sram_layout;
}

static constexpr __device__ int ggml_cuda_mmq_get_sram_padding(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).sram_padding;
}

static __host__ int ggml_cuda_mmq_get_K_vram(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).K_vram;
}

static constexpr __device__ int ggml_cuda_mmq_get_K_vram(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).K_vram;
}

static __host__ bool ggml_cuda_mmq_get_stream_k(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).stream_k;
}

static constexpr __device__ bool ggml_cuda_mmq_get_stream_k(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).stream_k;
}

static __host__ int ggml_cuda_mmq_get_fallback(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0).fallback;
}

static constexpr __device__ int ggml_cuda_mmq_get_fallback(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).fallback;
}

static constexpr __device__ int ggml_cuda_mmq_get_nstages(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
#ifdef CP_ASYNC_AVAILABLE
    return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).nstages;
#else
    GGML_UNUSED_VARS(type, J, fallback, prec_src1);
    return 0;
#endif // CP_ASYNC_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

static __host__ int ggml_cuda_mmq_get_sram_stride(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0);
    return ggml_cuda_mmq_calc_sram_stride(config.sram_layout, config.sram_padding);
}

static constexpr __device__ int ggml_cuda_mmq_get_sram_stride(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, prec_src1);
    return ggml_cuda_mmq_calc_sram_stride(config.sram_layout, config.sram_padding);
}

static constexpr __device__ bool ggml_cuda_mmq_get_sram_staggered(ggml_type type, int J, bool fallback, ggml_prec prec_src1) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, prec_src1);
    return !config.use_mma() && config.sram_padding == 4;
}

static __host__ int ggml_cuda_mmq_get_nbytes_shared_x(const ggml_cuda_mmq_config & config) {
    return config.I * ggml_cuda_mmq_calc_sram_stride(config.sram_layout, config.sram_padding) * 4;
}

struct mmq_args {
    const char * x; ggml_type type_x; const int * y; const int32_t * ids_dst;
    const ggml_cuda_mm_id_tile_spec * tile_spec; void * dst; ggml_type type_dst; const float * y_scale;
    int64_t ncols_x; int64_t nrows_x; int64_t ncols_dst; int64_t stride_row_x; int64_t ncols_y; int64_t nrows_dst;
    int64_t nchannels_x; int64_t nchannels_y; int64_t stride_channel_x; int64_t stride_channel_y; int64_t stride_channel_dst;
    int64_t nsamples_x; int64_t nsamples_y; int64_t stride_sample_x; int64_t stride_sample_y; int64_t stride_sample_dst;
    int64_t ntj;
    int J_best; // Tile width in ne11(dense)/ne12(MoE) direction to use for optimal performance.
    ggml_cuda_mm_fusion_args_device fusion = {}; // gate != nullptr selects the fused gate/up/GLU path
    int nstages = 0; // Number of pipeline stages of the selected config.
    int64_t stride_col_y = 0; // Column stride of float src1 in ints (used for F32/F16/BF16).
};

static size_t mmq_get_nbytes_shared(const ggml_cuda_mmq_config & config, const int cc) {
    const size_t nbs_ids = config.J*sizeof(int);
    const size_t nbs_x = ggml_cuda_mmq_get_nbytes_shared_x(config);
    if (config.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_F32 ||
        config.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_F16 ||
        config.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_BF16) {
        const size_t nbs_y = config.J * ggml_cuda_mmq_calc_sram_stride(config.sram_layout, config.sram_padding) * sizeof(int);
        const int nstages = cp_async_available(cc) ? config.nstages : 0;
        return nbs_ids + (nstages >= 2 ? nstages : 1) * (nbs_x + nbs_y);
    }
    const size_t nbs_y = config.J * sizeof(block_q8_1_mmq);
    return nbs_ids + nbs_x + GGML_PAD(nbs_y, config.nthreads*sizeof(int));
}

// Pipelined MoE kernel, see mul_mat_q_kq_pipe_moe.
static constexpr int GGML_CUDA_MMQ_KQ_PIPE_I = 128;
// Smallest mean number of tokens per expert for the pipelined MoE kernel.
static constexpr int GGML_CUDA_MMQ_KQ_PIPE_J_MIN = 8;

// Bytes of one weight row per K step of 256 values, and the copy width.
static constexpr __host__ __device__ int ggml_cuda_mmq_kq_pipe_row_nbytes(const ggml_type type) {
    return type == GGML_TYPE_Q4_K   ? (int) sizeof(block_q4_K)   :
           type == GGML_TYPE_Q5_K   ? (int) sizeof(block_q5_K)   :
           type == GGML_TYPE_IQ4_XS ? (int) sizeof(block_iq4_xs) : 0;
}

static constexpr __host__ __device__ int ggml_cuda_mmq_kq_pipe_copy_nbytes(const ggml_type type) {
    return ggml_cuda_mmq_kq_pipe_row_nbytes(type) % 16 == 0 ? 16 : 8;
}

static constexpr __host__ __device__ int ggml_cuda_mmq_kq_pipe_stage_nbytes(const ggml_type type, const int J) {
    return GGML_CUDA_MMQ_KQ_PIPE_I*ggml_cuda_mmq_kq_pipe_row_nbytes(type) + 2*J*(int) sizeof(block_q8_1_mmq);
}

static constexpr __host__ __device__ int ggml_cuda_mmq_kq_pipe_tile_x_nbytes(const ggml_cuda_mmq_config & config) {
    return config.I*ggml_cuda_mmq_calc_sram_stride(config.sram_layout, config.sram_padding)*4;
}

// Tile slots, ids_dst, the weight tile and the stages.
static constexpr __host__ __device__ int ggml_cuda_mmq_kq_pipe_nbytes_shared(const ggml_cuda_mmq_config & config) {
    return config.nstages*(16 + 4*config.J) + ggml_cuda_mmq_kq_pipe_tile_x_nbytes(config) +
        config.nstages*ggml_cuda_mmq_kq_pipe_stage_nbytes(config.type, config.J);
}

// Whether a MoE matmul can use the pipelined config.
static __host__ bool ggml_cuda_mmq_moe_pipe_ok(
        const ggml_cuda_mmq_config & config, const bool has_fusion, const void * x, const void * gate,
        const int64_t nrows_x, const int64_t ncols_x, const int64_t ncols_dst, const int64_t nchannels_x, const int nsm) {
    const int J = config.J;
    if (nrows_x % config.I != 0 || ncols_x % 256 != 0 || ncols_x/256 < 2 ||
            ncols_dst < (int64_t) GGML_CUDA_MMQ_KQ_PIPE_J_MIN*nchannels_x) {
        return false;
    }
    if (((uintptr_t) x | (uintptr_t) gate) % ggml_cuda_mmq_kq_pipe_copy_nbytes(config.type) != 0) {
        return false;
    }
    const int64_t ntj    = (ncols_dst + J - 1)/J + nchannels_x;
    const int64_t nti    = nrows_x / (has_fusion ? config.I/2 : config.I);
    const int64_t ntiles = ntj*nti;
    const int64_t nwaves = (ntiles + nsm - 1)/nsm;
    return (has_fusion || 100*ntiles >= 90*nsm*nwaves) && ntiles < INT_MAX/2;
}

template <ggml_type type, ggml_prec prec_src1>
void mul_mat_q_case(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

#define DECL_MMQ_CASE(type, prec_src1)                                             \
    template void mul_mat_q_case<type, prec_src1>(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream)

extern DECL_MMQ_CASE(GGML_TYPE_F32,     GGML_PREC_F32);
extern DECL_MMQ_CASE(GGML_TYPE_F16,     GGML_PREC_F16);
extern DECL_MMQ_CASE(GGML_TYPE_BF16,    GGML_PREC_BF16);

extern DECL_MMQ_CASE(GGML_TYPE_Q1_0,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q2_0,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_TQ1_0,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_TQ2_0,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q4_0,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q4_1,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q5_0,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q5_1,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q8_0,    GGML_PREC_Q8);
// -----------------------------------------
extern DECL_MMQ_CASE(GGML_TYPE_Q2_K,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q3_K,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q4_K,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q5_K,    GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_Q6_K,    GGML_PREC_Q8);
// -----------------------------------------
extern DECL_MMQ_CASE(GGML_TYPE_IQ1_S,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ2_XXS, GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ2_XS,  GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ2_S,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ3_XXS, GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ3_S,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ4_NL,  GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_IQ4_XS,  GGML_PREC_Q8);
// -----------------------------------------
extern DECL_MMQ_CASE(GGML_TYPE_MXFP4,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_NVFP4,   GGML_PREC_Q8);
extern DECL_MMQ_CASE(GGML_TYPE_MXFP4,   GGML_PREC_Q4);
extern DECL_MMQ_CASE(GGML_TYPE_NVFP4,   GGML_PREC_Q4);

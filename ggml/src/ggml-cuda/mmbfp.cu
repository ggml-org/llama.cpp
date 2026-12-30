#include "mmbfp.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace mmbfp {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
static __device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
    int32_t res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

static __device__ __forceinline__ uint32_t f32_to_s8_fast(float x) {
    float xc = fminf(fmaxf(x, -127.0f), 127.0f);
    int32_t q;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(xc));
    return (uint32_t) q;
}

static __device__ __forceinline__ int32_t pack4_s8(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    uint32_t p01 = __byte_perm(q0, q1, 0x7740);
    uint32_t p23 = __byte_perm(q2, q3, 0x7740);
    return (int32_t) __byte_perm(p01, p23, 0x5410);
}
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A

// Quantize F32 rows [M, K] into int8 [M, K] and power-of-2 block scales [K/BK, M_pad].
template <int BK>
static __global__ void quantize_f32_bfp_kernel(
    const float * __restrict__ X,
    int8_t      * __restrict__ Q,
    float       * __restrict__ S,
    int M, int M_pad, int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int T_PER_BLK = BK / 8;
    const size_t total = (size_t) M * (size_t) (K >> 3);
    const size_t tid   = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int vecs_per_row = K >> 3;
    const int row          = (int) (tid / vecs_per_row);
    const int vc           = (int) (tid - (size_t) row * vecs_per_row);
    const int k_blk        = vc / T_PER_BLK;
    const int lane_in_blk  = vc % T_PER_BLK;

    const float * ptr = X + (size_t) row * K + (vc << 3);
    float4 v0 = __ldg(reinterpret_cast<const float4 *>(ptr));
    float4 v1 = __ldg(reinterpret_cast<const float4 *>(ptr + 4));

    auto fexp = [](float f) -> uint32_t { return (__float_as_uint(f) >> 23) & 0xFFu; };
    uint32_t emax = max(
        max(max(fexp(v0.x), fexp(v0.y)), max(fexp(v0.z), fexp(v0.w))),
        max(max(fexp(v1.x), fexp(v1.y)), max(fexp(v1.z), fexp(v1.w)))
    );
    if constexpr (T_PER_BLK >= 2) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
    if constexpr (T_PER_BLK >= 4) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
    if constexpr (T_PER_BLK >= 8) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 4));

    uint32_t inv_exp = (emax == 0 || emax >= 255) ? 0u : min(260u - emax, 254u);
    uint32_t fwd_exp = (inv_exp == 0) ? 0u : (254u - inv_exp);
    float inv_s = __uint_as_float(inv_exp << 23);
    if (lane_in_blk == 0) {
        S[(size_t) k_blk * M_pad + row] = __uint_as_float(fwd_exp << 23);
    }

    int2 packed = make_int2(
        pack4_s8(f32_to_s8_fast(v0.x * inv_s), f32_to_s8_fast(v0.y * inv_s),
                 f32_to_s8_fast(v0.z * inv_s), f32_to_s8_fast(v0.w * inv_s)),
        pack4_s8(f32_to_s8_fast(v1.x * inv_s), f32_to_s8_fast(v1.y * inv_s),
                 f32_to_s8_fast(v1.z * inv_s), f32_to_s8_fast(v1.w * inv_s))
    );
    *reinterpret_cast<int2 *>(&Q[(size_t) row * K + (vc << 3)]) = packed;
#else
    GGML_UNUSED_VARS(X, Q, S, M, M_pad, K);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

// Quantize BF16 rows [M, K] into int8 [M, K] and power-of-2 block scales [K/BK, M_pad].
template <int BK>
static __global__ void quantize_bf16_bfp_kernel(
    const uint16_t * __restrict__ X,
    int8_t         * __restrict__ Q,
    float          * __restrict__ S,
    int M, int M_pad, int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int T_PER_BLK = BK / 8;
    const size_t total = (size_t) M * (size_t) (K >> 3);
    const size_t tid   = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int vecs_per_row = K >> 3;
    const int row          = (int) (tid / vecs_per_row);
    const int vc           = (int) (tid - (size_t) row * vecs_per_row);
    const int k_blk        = vc / T_PER_BLK;
    const int lane_in_blk  = vc % T_PER_BLK;

    uint4 raw = __ldg(reinterpret_cast<const uint4 *>(&X[(size_t) row * K + (vc << 3)]));
    uint32_t m0 = max(raw.x & 0x7F80u, (raw.x >> 16) & 0x7F80u);
    uint32_t m1 = max(raw.y & 0x7F80u, (raw.y >> 16) & 0x7F80u);
    uint32_t m2 = max(raw.z & 0x7F80u, (raw.z >> 16) & 0x7F80u);
    uint32_t m3 = max(raw.w & 0x7F80u, (raw.w >> 16) & 0x7F80u);
    uint32_t emax_sh7 = max(max(m0, m1), max(m2, m3));

    if constexpr (T_PER_BLK >= 2) emax_sh7 = max(emax_sh7, __shfl_xor_sync(0xffffffffu, emax_sh7, 1));
    if constexpr (T_PER_BLK >= 4) emax_sh7 = max(emax_sh7, __shfl_xor_sync(0xffffffffu, emax_sh7, 2));
    if constexpr (T_PER_BLK >= 8) emax_sh7 = max(emax_sh7, __shfl_xor_sync(0xffffffffu, emax_sh7, 4));

    uint32_t emax    = emax_sh7 >> 7;
    uint32_t inv_exp = (emax == 0 || emax >= 255) ? 0u : min(260u - emax, 254u);
    uint32_t fwd_exp = (inv_exp == 0) ? 0u : (254u - inv_exp);
    float inv_s = __uint_as_float(inv_exp << 23);
    if (lane_in_blk == 0) {
        S[(size_t) k_blk * M_pad + row] = __uint_as_float(fwd_exp << 23);
    }

    int2 packed = make_int2(
        pack4_s8(f32_to_s8_fast(__uint_as_float(raw.x << 16) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.x & 0xFFFF0000u) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.y << 16) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.y & 0xFFFF0000u) * inv_s)),
        pack4_s8(f32_to_s8_fast(__uint_as_float(raw.z << 16) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.z & 0xFFFF0000u) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.w << 16) * inv_s),
                 f32_to_s8_fast(__uint_as_float(raw.w & 0xFFFF0000u) * inv_s))
    );
    *reinterpret_cast<int2 *>(&Q[(size_t) row * K + (vc << 3)]) = packed;
#else
    GGML_UNUSED_VARS(X, Q, S, M, M_pad, K);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

// Quantize F16 rows [M, K] into int8 [M, K] and power-of-2 block scales [K/BK, M_pad].
template <int BK>
static __global__ void quantize_f16_bfp_kernel(
    const half * __restrict__ X,
    int8_t     * __restrict__ Q,
    float      * __restrict__ S,
    int M, int M_pad, int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int T_PER_BLK = BK / 8;
    const size_t total = (size_t) M * (size_t) (K >> 3);
    const size_t tid   = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int vecs_per_row = K >> 3;
    const int row          = (int) (tid / vecs_per_row);
    const int vc           = (int) (tid - (size_t) row * vecs_per_row);
    const int k_blk        = vc / T_PER_BLK;
    const int lane_in_blk  = vc % T_PER_BLK;

    uint4 raw = __ldg(reinterpret_cast<const uint4 *>(&X[(size_t) row * K + (vc << 3)]));
    float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));

    auto fexp = [](float f) -> uint32_t { return (__float_as_uint(f) >> 23) & 0xFFu; };
    uint32_t emax = max(
        max(max(fexp(f0.x), fexp(f0.y)), max(fexp(f1.x), fexp(f1.y))),
        max(max(fexp(f2.x), fexp(f2.y)), max(fexp(f3.x), fexp(f3.y)))
    );
    if constexpr (T_PER_BLK >= 2) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
    if constexpr (T_PER_BLK >= 4) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
    if constexpr (T_PER_BLK >= 8) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 4));

    uint32_t inv_exp = (emax == 0 || emax >= 255) ? 0u : min(260u - emax, 254u);
    uint32_t fwd_exp = (inv_exp == 0) ? 0u : (254u - inv_exp);
    float inv_s = __uint_as_float(inv_exp << 23);
    if (lane_in_blk == 0) {
        S[(size_t) k_blk * M_pad + row] = __uint_as_float(fwd_exp << 23);
    }

    int2 packed = make_int2(
        pack4_s8(f32_to_s8_fast(f0.x * inv_s), f32_to_s8_fast(f0.y * inv_s),
                 f32_to_s8_fast(f1.x * inv_s), f32_to_s8_fast(f1.y * inv_s)),
        pack4_s8(f32_to_s8_fast(f2.x * inv_s), f32_to_s8_fast(f2.y * inv_s),
                 f32_to_s8_fast(f3.x * inv_s), f32_to_s8_fast(f3.y * inv_s))
    );
    *reinterpret_cast<int2 *>(&Q[(size_t) row * K + (vc << 3)]) = packed;
#else
    GGML_UNUSED_VARS(X, Q, S, M, M_pad, K);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

// Convert F8_E4M3 rows [M, K] into int8 [M, K] via integer shifts and optional scalar weight scale.
template <int BK>
static __global__ void quantize_f8e4m3_bfp_kernel(
    const uint8_t * __restrict__ X,
    const float   * __restrict__ ext_scale,
    int8_t        * __restrict__ Q,
    float         * __restrict__ S,
    int M, int M_pad, int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int T_PER_BLK = BK / 8;
    const size_t total = (size_t) M * (size_t) (K >> 3);
    const size_t tid   = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int vecs_per_row = K >> 3;
    const int row          = (int) (tid / vecs_per_row);
    const int vc           = (int) (tid - (size_t) row * vecs_per_row);
    const int k_blk        = vc / T_PER_BLK;
    const int lane_in_blk  = vc % T_PER_BLK;

    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(&X[(size_t) row * K + (vc << 3)]));
    auto e_eff = [](uint32_t u) -> uint32_t {
        if ((u & 0x7Fu) == 0x7Fu) return 0u;
        uint32_t e = (u >> 3) & 0xFu;
        return (e != 0u) ? e : ((u & 0x7u) ? 1u : 0u);
    };
    auto to_s8 = [](uint32_t u, uint32_t emax) -> uint32_t {
        uint32_t sign = (u >> 7) & 1u;
        uint32_t mag  = 0u;
        if ((u & 0x7Fu) != 0x7Fu) {
            uint32_t e   = (u >> 3) & 0xFu;
            uint32_t m   = u & 0x7u;
            uint32_t ee  = (e != 0u) ? e : (m ? 1u : 0u);
            uint32_t sig = (e != 0u) ? (8u | m) : m;
            mag = (((sig << 4) >> (emax - ee)) + 1u) >> 1;
        }
        int32_t s = sign ? -(int32_t) mag : (int32_t) mag;
        return (uint32_t) (s & 0xFF);
    };

    uint32_t u0 = (raw.x      ) & 0xFFu, u1 = (raw.x >>  8) & 0xFFu;
    uint32_t u2 = (raw.x >> 16) & 0xFFu, u3 = (raw.x >> 24) & 0xFFu;
    uint32_t u4 = (raw.y      ) & 0xFFu, u5 = (raw.y >>  8) & 0xFFu;
    uint32_t u6 = (raw.y >> 16) & 0xFFu, u7 = (raw.y >> 24) & 0xFFu;

    uint32_t emax = max(
        max(max(e_eff(u0), e_eff(u1)), max(e_eff(u2), e_eff(u3))),
        max(max(e_eff(u4), e_eff(u5)), max(e_eff(u6), e_eff(u7)))
    );
    if constexpr (T_PER_BLK >= 2) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
    if constexpr (T_PER_BLK >= 4) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
    if constexpr (T_PER_BLK >= 8) emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 4));

    if (lane_in_blk == 0) {
        float bfp_s = (emax == 0u) ? 0.0f : __uint_as_float((emax + 114u) << 23);
        float ext_s = ext_scale ? __ldg(ext_scale) : 1.0f;
        S[(size_t) k_blk * M_pad + row] = bfp_s * ext_s;
    }

    int32_t p0 = (int32_t) (to_s8(u0, emax) | (to_s8(u1, emax) << 8) | (to_s8(u2, emax) << 16) | (to_s8(u3, emax) << 24));
    int32_t p1 = (int32_t) (to_s8(u4, emax) | (to_s8(u5, emax) << 8) | (to_s8(u6, emax) << 16) | (to_s8(u7, emax) << 24));
    *reinterpret_cast<int2 *>(&Q[(size_t) row * K + (vc << 3)]) = make_int2(p0, p1);
#else
    GGML_UNUSED_VARS(X, ext_scale, Q, S, M, M_pad, K);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
static __device__ __forceinline__ void swizzle_2d(int grid_m, int grid_n, int & bm, int & bn) {
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int tpg    = GROUP_M * grid_n;
    const int gid    = linear / tpg;
    const int fm     = gid * GROUP_M;
    const int gm     = min(grid_m - fm, GROUP_M);
    const int ig     = linear - gid * tpg;
    bm = fm + (ig % gm);
    bn = ig / gm;
}
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A

#define MMBFP_DP4A_FWD(A_VAL, FB0, IQ0, IQ1, IQ2, IQ3, Z) \
    IQ0 = dp4a_s8((A_VAL), (FB0).x, (Z) ? 0 : IQ0);       \
    IQ1 = dp4a_s8((A_VAL), (FB0).y, (Z) ? 0 : IQ1);       \
    IQ2 = dp4a_s8((A_VAL), (FB0).z, (Z) ? 0 : IQ2);       \
    IQ3 = dp4a_s8((A_VAL), (FB0).w, (Z) ? 0 : IQ3);

#define MMBFP_DP4A_REV(A_VAL, FB0, IQ0, IQ1, IQ2, IQ3, Z) \
    IQ3 = dp4a_s8((A_VAL), (FB0).w, (Z) ? 0 : IQ3);       \
    IQ2 = dp4a_s8((A_VAL), (FB0).z, (Z) ? 0 : IQ2);       \
    IQ1 = dp4a_s8((A_VAL), (FB0).y, (Z) ? 0 : IQ1);       \
    IQ0 = dp4a_s8((A_VAL), (FB0).x, (Z) ? 0 : IQ0);

#define MMBFP_RESC_ROW(ACC, SAR, SB0, IQ0, IQ1, IQ2, IQ3) \
    (ACC).x = fmaf((float) (IQ0), (SAR) * (SB0).x, (ACC).x); \
    (ACC).y = fmaf((float) (IQ1), (SAR) * (SB0).y, (ACC).y); \
    (ACC).z = fmaf((float) (IQ2), (SAR) * (SB0).z, (ACC).z); \
    (ACC).w = fmaf((float) (IQ3), (SAR) * (SB0).w, (ACC).w);

template <typename OutT>
static __device__ __forceinline__ void store_row4(OutT * C, int gr, int gc, int M, int N, float4 v) {
    if (gr >= M) return;
    if constexpr (sizeof(OutT) == 4) {
        if (gc + 3 < N) {
            *reinterpret_cast<float4 *>(&C[(size_t) gr * N + gc]) = v;
        } else {
            if (gc + 0 < N) C[(size_t) gr * N + gc + 0] = v.x;
            if (gc + 1 < N) C[(size_t) gr * N + gc + 1] = v.y;
            if (gc + 2 < N) C[(size_t) gr * N + gc + 2] = v.z;
            if (gc + 3 < N) C[(size_t) gr * N + gc + 3] = v.w;
        }
    } else {
        if (gc + 3 < N) {
            uint2 p = make_uint2(
                (uint32_t) __bfloat16_as_ushort(__float2bfloat16(v.x)) | ((uint32_t) __bfloat16_as_ushort(__float2bfloat16(v.y)) << 16),
                (uint32_t) __bfloat16_as_ushort(__float2bfloat16(v.z)) | ((uint32_t) __bfloat16_as_ushort(__float2bfloat16(v.w)) << 16));
            *reinterpret_cast<uint2 *>(&C[(size_t) gr * N + gc]) = p;
        } else {
            if (gc + 0 < N) C[(size_t) gr * N + gc + 0] = __float2bfloat16(v.x);
            if (gc + 1 < N) C[(size_t) gr * N + gc + 1] = __float2bfloat16(v.y);
            if (gc + 2 < N) C[(size_t) gr * N + gc + 2] = __float2bfloat16(v.z);
            if (gc + 3 < N) C[(size_t) gr * N + gc + 3] = __float2bfloat16(v.w);
        }
    }
}

// 128x64xBK DP4A block-floating-point GEMM: C[M, N] = A[M, K] @ B[N, K]^T.
template <int BK, typename OutT>
static __global__ void __launch_bounds__(256, 2)
bfp_gemm_nt_128x64_kernel(
    const int8_t * __restrict__ QA,
    const float  * __restrict__ SA,
    const int8_t * __restrict__ QB,
    const float  * __restrict__ SB,
    OutT         * __restrict__ C,
    int M, int N, int K, int M_pad, int N_pad
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int K_PACKS      = BK / 4;
    constexpr int SA_STRIDE    = 132;
    constexpr int SB_STRIDE    = 68;
    constexpr int STAGE_A_INTS = K_PACKS * SA_STRIDE;
    constexpr int STAGE_B_INTS = K_PACKS * SB_STRIDE;

    __shared__ int32_t smemA[2 * STAGE_A_INTS];
    __shared__ int32_t smemB[2 * STAGE_B_INTS];

    const int tid = threadIdx.x;
    int bm_idx, bn_idx;
    swizzle_2d(gridDim.y, gridDim.x, bm_idx, bn_idx);
    const int block_m = bm_idx * 128;
    const int block_n = bn_idx * 64;

    constexpr int T_PER_ROW = BK / 16;
    const int l_row = tid / T_PER_ROW;
    const int l_grp = tid % T_PER_ROW;
    const int l_kp  = l_grp * 4;

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tm0     = (warp_id >> 1) * 32 + (lane_id >> 3) * 4;
    const int tm1     = tm0 + 16;
    const int tn0     = (warp_id & 1) * 32 + (lane_id & 7) * 4;

    float4 acc0 = make_float4(0, 0, 0, 0), acc1 = make_float4(0, 0, 0, 0);
    float4 acc2 = make_float4(0, 0, 0, 0), acc3 = make_float4(0, 0, 0, 0);
    float4 acc4 = make_float4(0, 0, 0, 0), acc5 = make_float4(0, 0, 0, 0);
    float4 acc6 = make_float4(0, 0, 0, 0), acc7 = make_float4(0, 0, 0, 0);

    const int num_stages = K / BK;
    if (num_stages == 0) return;

    const int ga_r0 = block_m + l_row;
    const int ga_r1 = ga_r0 + 64;
    const int gb_r0 = block_n + l_row;
    const int8_t * ptrA0 = QA + (size_t) min(ga_r0, M - 1) * K + (l_grp << 4);
    const int8_t * ptrA1 = QA + (size_t) min(ga_r1, M - 1) * K + (l_grp << 4);
    const int8_t * ptrB0 = QB + (size_t) min(gb_r0, N - 1) * K + (l_grp << 4);
    const bool vA0 = (ga_r0 < M);
    const bool vA1 = (ga_r1 < M);
    const bool vB0 = (BK == 32) ? (l_row < 64 && gb_r0 < N) : (gb_r0 < N);

    const float * ptrSA0 = SA + block_m + tm0;
    const float * ptrSA1 = SA + block_m + tm1;
    const float * ptrSB0 = SB + block_n + tn0;
    const int wr_off_a = l_kp * SA_STRIDE + l_row;
    const int wr_off_b = l_kp * SB_STRIDE + l_row;

    {
        uint4 a0 = vA0 ? __ldg(reinterpret_cast<const uint4 *>(ptrA0)) : make_uint4(0, 0, 0, 0);
        smemA[wr_off_a + 0 * SA_STRIDE] = (int32_t) a0.x;
        smemA[wr_off_a + 1 * SA_STRIDE] = (int32_t) a0.y;
        smemA[wr_off_a + 2 * SA_STRIDE] = (int32_t) a0.z;
        smemA[wr_off_a + 3 * SA_STRIDE] = (int32_t) a0.w;
        if constexpr (BK == 64) {
            uint4 a1 = vA1 ? __ldg(reinterpret_cast<const uint4 *>(ptrA1)) : make_uint4(0, 0, 0, 0);
            smemA[wr_off_a + 64 + 0 * SA_STRIDE] = (int32_t) a1.x;
            smemA[wr_off_a + 64 + 1 * SA_STRIDE] = (int32_t) a1.y;
            smemA[wr_off_a + 64 + 2 * SA_STRIDE] = (int32_t) a1.z;
            smemA[wr_off_a + 64 + 3 * SA_STRIDE] = (int32_t) a1.w;
        }
        if (l_row < 64) {
            uint4 b0 = vB0 ? __ldg(reinterpret_cast<const uint4 *>(ptrB0)) : make_uint4(0, 0, 0, 0);
            smemB[wr_off_b + 0 * SB_STRIDE] = (int32_t) b0.x;
            smemB[wr_off_b + 1 * SB_STRIDE] = (int32_t) b0.y;
            smemB[wr_off_b + 2 * SB_STRIDE] = (int32_t) b0.z;
            smemB[wr_off_b + 3 * SB_STRIDE] = (int32_t) b0.w;
        }
        __syncthreads();
    }

    int rd_a = 0;
    int rd_b = 0;
    #pragma unroll 1
    for (int st = 0; st < num_stages; st++) {
        const int wr_a      = STAGE_A_INTS - rd_a;
        const int wr_b      = STAGE_B_INTS - rd_b;
        const bool has_next = (st + 1 < num_stages);
        ptrA0 += BK;
        ptrA1 += BK;
        ptrB0 += BK;

        uint4 na0 = make_uint4(0, 0, 0, 0);
        uint4 na1 = make_uint4(0, 0, 0, 0);
        uint4 nb0 = make_uint4(0, 0, 0, 0);
        if (has_next) {
            if (vA0) na0 = __ldg(reinterpret_cast<const uint4 *>(ptrA0));
            if constexpr (BK == 64) {
                if (vA1) na1 = __ldg(reinterpret_cast<const uint4 *>(ptrA1));
            }
            if (vB0) nb0 = __ldg(reinterpret_cast<const uint4 *>(ptrB0));
        }

        float4 sa0 = __ldg(reinterpret_cast<const float4 *>(ptrSA0));
        float4 sa1 = __ldg(reinterpret_cast<const float4 *>(ptrSA1));
        float4 sb0 = __ldg(reinterpret_cast<const float4 *>(ptrSB0));
        ptrSA0 += M_pad;
        ptrSA1 += M_pad;
        ptrSB0 += N_pad;

        const int32_t * smA = smemA + rd_a + tm0;
        const int32_t * smB = smemB + rd_b + tn0;

        int32_t iq00, iq01, iq02, iq03, iq10, iq11, iq12, iq13;
        int32_t iq20, iq21, iq22, iq23, iq30, iq31, iq32, iq33;
        int32_t iq40, iq41, iq42, iq43, iq50, iq51, iq52, iq53;
        int32_t iq60, iq61, iq62, iq63, iq70, iq71, iq72, iq73;

        int4 fa0[2], fa1[2], fb0[2];
        fa0[0] = *reinterpret_cast<const int4 *>(smA);
        fa1[0] = *reinterpret_cast<const int4 *>(smA + 16);
        fb0[0] = *reinterpret_cast<const int4 *>(smB);

        #pragma unroll
        for (int kp = 0; kp < K_PACKS - 1; kp++) {
            const int bc = kp & 1;
            const int bn = bc ^ 1;
            fa0[bn] = *reinterpret_cast<const int4 *>(smA + (kp + 1) * SA_STRIDE);
            fa1[bn] = *reinterpret_cast<const int4 *>(smA + (kp + 1) * SA_STRIDE + 16);
            fb0[bn] = *reinterpret_cast<const int4 *>(smB + (kp + 1) * SB_STRIDE);

            MMBFP_DP4A_FWD(fa0[bc].x, fb0[bc], iq00, iq01, iq02, iq03, (kp == 0));
            MMBFP_DP4A_REV(fa0[bc].y, fb0[bc], iq10, iq11, iq12, iq13, (kp == 0));
            MMBFP_DP4A_FWD(fa0[bc].z, fb0[bc], iq20, iq21, iq22, iq23, (kp == 0));
            MMBFP_DP4A_REV(fa0[bc].w, fb0[bc], iq30, iq31, iq32, iq33, (kp == 0));
            MMBFP_DP4A_FWD(fa1[bc].x, fb0[bc], iq40, iq41, iq42, iq43, (kp == 0));
            MMBFP_DP4A_REV(fa1[bc].y, fb0[bc], iq50, iq51, iq52, iq53, (kp == 0));
            MMBFP_DP4A_FWD(fa1[bc].z, fb0[bc], iq60, iq61, iq62, iq63, (kp == 0));
            MMBFP_DP4A_REV(fa1[bc].w, fb0[bc], iq70, iq71, iq72, iq73, (kp == 0));
        }

        if (has_next) {
            int32_t * dstA = smemA + wr_a + wr_off_a;
            dstA[0 * SA_STRIDE] = (int32_t) na0.x;
            dstA[1 * SA_STRIDE] = (int32_t) na0.y;
            dstA[2 * SA_STRIDE] = (int32_t) na0.z;
            dstA[3 * SA_STRIDE] = (int32_t) na0.w;
            if constexpr (BK == 64) {
                dstA[64 + 0 * SA_STRIDE] = (int32_t) na1.x;
                dstA[64 + 1 * SA_STRIDE] = (int32_t) na1.y;
                dstA[64 + 2 * SA_STRIDE] = (int32_t) na1.z;
                dstA[64 + 3 * SA_STRIDE] = (int32_t) na1.w;
            }
            if (l_row < 64) {
                int32_t * dstB = smemB + wr_b + wr_off_b;
                dstB[0 * SB_STRIDE] = (int32_t) nb0.x;
                dstB[1 * SB_STRIDE] = (int32_t) nb0.y;
                dstB[2 * SB_STRIDE] = (int32_t) nb0.z;
                dstB[3 * SB_STRIDE] = (int32_t) nb0.w;
            }
        }

        // Interleave last DP4A wave with I2F + FFMA rescaling to dual-issue across INT and XU pipes.
        constexpr int LB = (K_PACKS - 1) & 1;
        MMBFP_DP4A_FWD(fa0[LB].x, fb0[LB], iq00, iq01, iq02, iq03, false);
        MMBFP_DP4A_REV(fa0[LB].y, fb0[LB], iq10, iq11, iq12, iq13, false);
        MMBFP_RESC_ROW(acc0, sa0.x, sb0, iq00, iq01, iq02, iq03);
        MMBFP_DP4A_FWD(fa0[LB].z, fb0[LB], iq20, iq21, iq22, iq23, false);
        MMBFP_RESC_ROW(acc1, sa0.y, sb0, iq10, iq11, iq12, iq13);
        MMBFP_DP4A_REV(fa0[LB].w, fb0[LB], iq30, iq31, iq32, iq33, false);
        MMBFP_RESC_ROW(acc2, sa0.z, sb0, iq20, iq21, iq22, iq23);
        MMBFP_DP4A_FWD(fa1[LB].x, fb0[LB], iq40, iq41, iq42, iq43, false);
        MMBFP_RESC_ROW(acc3, sa0.w, sb0, iq30, iq31, iq32, iq33);
        MMBFP_DP4A_REV(fa1[LB].y, fb0[LB], iq50, iq51, iq52, iq53, false);
        MMBFP_RESC_ROW(acc4, sa1.x, sb0, iq40, iq41, iq42, iq43);
        MMBFP_DP4A_FWD(fa1[LB].z, fb0[LB], iq60, iq61, iq62, iq63, false);
        MMBFP_RESC_ROW(acc5, sa1.y, sb0, iq50, iq51, iq52, iq53);
        MMBFP_DP4A_REV(fa1[LB].w, fb0[LB], iq70, iq71, iq72, iq73, false);
        MMBFP_RESC_ROW(acc6, sa1.z, sb0, iq60, iq61, iq62, iq63);
        MMBFP_RESC_ROW(acc7, sa1.w, sb0, iq70, iq71, iq72, iq73);

        if (has_next) __syncthreads();
        rd_a = wr_a;
        rd_b = wr_b;
    }

    store_row4(C, block_m + tm0 + 0, block_n + tn0, M, N, acc0);
    store_row4(C, block_m + tm0 + 1, block_n + tn0, M, N, acc1);
    store_row4(C, block_m + tm0 + 2, block_n + tn0, M, N, acc2);
    store_row4(C, block_m + tm0 + 3, block_n + tn0, M, N, acc3);
    store_row4(C, block_m + tm1 + 0, block_n + tn0, M, N, acc4);
    store_row4(C, block_m + tm1 + 1, block_n + tn0, M, N, acc5);
    store_row4(C, block_m + tm1 + 2, block_n + tn0, M, N, acc6);
    store_row4(C, block_m + tm1 + 3, block_n + tn0, M, N, acc7);
#else
    GGML_UNUSED_VARS(QA, SA, QB, SB, C, M, N, K, M_pad, N_pad);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

#undef MMBFP_DP4A_FWD
#undef MMBFP_DP4A_REV
#undef MMBFP_RESC_ROW

} // namespace mmbfp

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_mul_mat_bfp(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    const ggml_tensor * weight_scale,
    bool * scale_folded
) {
    *scale_folded = false;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale);
    return false;
#else
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_BFP_MM");
        if (!env) env = getenv("GGML_CUDA_P40_BFP");
        return !(env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F'));
    }();
    if (!enabled) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }

    // Require vectorized load alignment for quantizer kernels.
    const size_t src0_align = (src0->type == GGML_TYPE_F8_E4M3) ? 8u : 16u;
    if ((((uintptr_t) src0->data) & (src0_align - 1u)) != 0 || (((uintptr_t) src1->data) & 15u) != 0) {
        return false;
    }

    if (src0->ne[0] > INT32_MAX - 128 || src0->ne[1] > INT32_MAX - 128 || src1->ne[1] > INT32_MAX - 128) {
        return false;
    }
    const int K = (int) src0->ne[0];
    const int N = (int) src0->ne[1];
    const int M = (int) src1->ne[1];
    if (M < 32 || N < 64 || K < 64) {
        return false;
    }
    if ((M + 127) / 128 > 65535) {
        return false;
    }

    const int bk = ((K % 64) == 0) ? 64 : (((K % 32) == 0) ? 32 : 0);
    if (bk == 0) {
        return false;
    }
    if ((int64_t) M * N * K < 256LL * 256LL * 256LL) {
        return false;
    }

    cudaStream_t stream   = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const int M_pad      = (M + 127) & ~127;
    const int N_pad      = (N + 127) & ~127;
    const size_t n_kblks = (size_t) (K / bk);

    ggml_cuda_pool_alloc<int8_t> qa(pool, (size_t) M * (size_t) K);
    ggml_cuda_pool_alloc<int8_t> qb(pool, (size_t) N * (size_t) K);
    ggml_cuda_pool_alloc<float>  sa(pool, n_kblks * (size_t) M_pad);
    ggml_cuda_pool_alloc<float>  sb(pool, n_kblks * (size_t) N_pad);

    if (M_pad != M) {
        CUDA_CHECK(cudaMemsetAsync(sa.ptr, 0, n_kblks * (size_t) M_pad * sizeof(float), stream));
    }
    if (N_pad != N) {
        CUDA_CHECK(cudaMemsetAsync(sb.ptr, 0, n_kblks * (size_t) N_pad * sizeof(float), stream));
    }

    // Quantize A = src1 [M, K].
    {
        const int blocks = (int) (((size_t) M * (size_t) (K >> 3) + 255u) / 256u);
        if (src1->type == GGML_TYPE_F32) {
            if (bk == 64) mmbfp::quantize_f32_bfp_kernel<64><<<blocks, 256, 0, stream>>>((const float *) src1->data, qa.ptr, sa.ptr, M, M_pad, K);
            else          mmbfp::quantize_f32_bfp_kernel<32><<<blocks, 256, 0, stream>>>((const float *) src1->data, qa.ptr, sa.ptr, M, M_pad, K);
        } else {
            if (bk == 64) mmbfp::quantize_bf16_bfp_kernel<64><<<blocks, 256, 0, stream>>>((const uint16_t *) src1->data, qa.ptr, sa.ptr, M, M_pad, K);
            else          mmbfp::quantize_bf16_bfp_kernel<32><<<blocks, 256, 0, stream>>>((const uint16_t *) src1->data, qa.ptr, sa.ptr, M, M_pad, K);
        }
    }

    // Quantize B = src0 [N, K].
    {
        const int blocks = (int) (((size_t) N * (size_t) (K >> 3) + 255u) / 256u);
        if (src0->type == GGML_TYPE_BF16) {
            if (bk == 64) mmbfp::quantize_bf16_bfp_kernel<64><<<blocks, 256, 0, stream>>>((const uint16_t *) src0->data, qb.ptr, sb.ptr, N, N_pad, K);
            else          mmbfp::quantize_bf16_bfp_kernel<32><<<blocks, 256, 0, stream>>>((const uint16_t *) src0->data, qb.ptr, sb.ptr, N, N_pad, K);
        } else if (src0->type == GGML_TYPE_F16) {
            if (bk == 64) mmbfp::quantize_f16_bfp_kernel<64><<<blocks, 256, 0, stream>>>((const half *) src0->data, qb.ptr, sb.ptr, N, N_pad, K);
            else          mmbfp::quantize_f16_bfp_kernel<32><<<blocks, 256, 0, stream>>>((const half *) src0->data, qb.ptr, sb.ptr, N, N_pad, K);
        } else {
            const float * ext_s = (weight_scale && ggml_nelements(weight_scale) == 1 && weight_scale->type == GGML_TYPE_F32)
                ? (const float *) weight_scale->data : nullptr;
            if (ext_s) {
                *scale_folded = true;
            }
            if (bk == 64) mmbfp::quantize_f8e4m3_bfp_kernel<64><<<blocks, 256, 0, stream>>>((const uint8_t *) src0->data, ext_s, qb.ptr, sb.ptr, N, N_pad, K);
            else          mmbfp::quantize_f8e4m3_bfp_kernel<32><<<blocks, 256, 0, stream>>>((const uint8_t *) src0->data, ext_s, qb.ptr, sb.ptr, N, N_pad, K);
        }
    }

    dim3 grid((N + 63) / 64, (M + 127) / 128);
    dim3 block(256);
    if (dst->type == GGML_TYPE_F32) {
        if (bk == 64) mmbfp::bfp_gemm_nt_128x64_kernel<64, float><<<grid, block, 0, stream>>>(qa.ptr, sa.ptr, qb.ptr, sb.ptr, (float *) dst->data, M, N, K, M_pad, N_pad);
        else          mmbfp::bfp_gemm_nt_128x64_kernel<32, float><<<grid, block, 0, stream>>>(qa.ptr, sa.ptr, qb.ptr, sb.ptr, (float *) dst->data, M, N, K, M_pad, N_pad);
    } else {
        if (bk == 64) mmbfp::bfp_gemm_nt_128x64_kernel<64, __nv_bfloat16><<<grid, block, 0, stream>>>(qa.ptr, sa.ptr, qb.ptr, sb.ptr, (__nv_bfloat16 *) dst->data, M, N, K, M_pad, N_pad);
        else          mmbfp::bfp_gemm_nt_128x64_kernel<32, __nv_bfloat16><<<grid, block, 0, stream>>>(qa.ptr, sa.ptr, qb.ptr, sb.ptr, (__nv_bfloat16 *) dst->data, M, N, K, M_pad, N_pad);
    }
    return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

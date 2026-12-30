#include "fattn-bfp.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "fattn-common.cuh"
#include "ggml-common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace fattn_bfp {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
static __device__ __forceinline__ int32_t dp4a_s8s8(int32_t a, int32_t b, int32_t c) {
    int32_t res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

static __device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
    int32_t res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a_u8), "r"(b_s8), "r"(c));
    return res;
}

static __device__ __forceinline__ uint32_t f32_to_s8(float x) {
    float xc = fminf(fmaxf(x, -127.0f), 127.0f);
    int32_t q;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(xc));
    return (uint32_t) q;
}

static __device__ __forceinline__ uint32_t f32_to_u8(float x) {
    float xc = fminf(fmaxf(x, 0.0f), 255.0f);
    uint32_t q;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(q) : "f"(xc));
    return q;
}

static __device__ __forceinline__ uint32_t pack4(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    uint32_t p01 = __byte_perm(q0, q1, 0x7740);
    uint32_t p23 = __byte_perm(q2, q3, 0x7740);
    return __byte_perm(p01, p23, 0x5410);
}

static __device__ __forceinline__ void amax_to_s8_scales(float amax, float & inv_s, float & fwd_s) {
    if (amax > 1e-30f) {
        inv_s = 127.0f / amax;
        fwd_s = amax * (1.0f / 127.0f);
    } else {
        inv_s = 0.0f;
        fwd_s = 0.0f;
    }
}
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A

// Split-K GQA-grouped DP4A FlashAttention for D in {64, 128, 256} and F16/BF16/Q8_0 KV caches.
template <int D, int KV_TYPE, bool HAS_MASK, bool SPLIT_K>
static __global__ void __launch_bounds__((D >= 128 ? 256 : 128), 2)
fattn_bfp_gqa_kernel(
    const char * __restrict__ Q_ptr,
    const char * __restrict__ K_ptr,
    const char * __restrict__ V_ptr,
    const half * __restrict__ mask_ptr,
    float      * __restrict__ dst_ptr,
    float      * __restrict__ partial_O,
    float2     * __restrict__ partial_ml,
    int nb, int n_kv, int H_q, int H_kv, int B,
    int gqa_grp,
    int n_splits,
    int tiles_per_split,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb11, size_t nb12, size_t nb13,
    size_t nb21, size_t nb22, size_t nb23,
    int mask_ne2, int mask_ne3, size_t mask_s1, size_t mask_s2, size_t mask_s3,
    float scale,
    float logit_softcap
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int NTHREADS    = (D >= 128) ? 256 : 128;
    constexpr int BR          = 64;
    constexpr int R_T         = (D >= 128) ? 2 : 4;
    constexpr int DP          = D / 4;
    constexpr int D_CHUNKS    = D / 32;
    constexpr int STAGE_D     = (D <= 128) ? D : 128;
    constexpr int K_T_PER_ROW = (NTHREADS == 256) ? 8 : 4;

    __shared__ int32_t smemQ[DP][BR + 4];
    __shared__ float   scaleQ[BR];
    __shared__ half    smemMask[BR][32];

    union KVShared {
        struct {
            int32_t k[DP][36];
            float   scale[D_CHUNKS][32];
        } K;
        struct {
            int32_t  v[8][D + 4];
            float    scale[D];
            uint16_t stage[32][STAGE_D + 8];
        } V;
    };
    __shared__ KVShared kv_smem;

    const int gqa_ratio   = H_q / H_kv;
    const int gqa_sub_cnt = gqa_ratio / gqa_grp;
    const int q_per_blk   = BR / gqa_grp;

    const int blk_y   = blockIdx.y;
    const int gqa_sub = blk_y % gqa_sub_cnt;
    const int bh_kv   = blk_y / gqa_sub_cnt;
    const int b       = bh_kv / H_kv;
    const int hkv     = bh_kv - b * H_kv;
    const int hq_base = hkv * gqa_ratio + gqa_sub * gqa_grp;
    const int q_start = blockIdx.x * q_per_blk;

    const int split_id = SPLIT_K ? (int) blockIdx.z : 0;
    const int k_begin  = SPLIT_K ? (split_id * tiles_per_split * 32) : 0;
    const int k_end    = SPLIT_K ? min(n_kv, (split_id + 1) * tiles_per_split * 32) : n_kv;

    const int tid           = threadIdx.x;
    const int r_grp         = tid >> 3;
    const int lane          = tid & 7;
    const int r0            = r_grp * R_T;
    const int c0            = lane * 4;
    const int grp_base_lane = (tid & ~7) & 31;

    const char * Q_batch = Q_ptr + (size_t) b * nb03;
    const char * K_head  = K_ptr + (size_t) b * nb13 + (size_t) hkv * nb12;
    const char * V_head  = V_ptr + (size_t) b * nb23 + (size_t) hkv * nb22;
    const half * M_batch = HAS_MASK ? (mask_ptr + (size_t) (b % mask_ne3) * mask_s3) : nullptr;
    const bool mask_shared_head = (mask_ne2 == 1);
    const bool mask_u4_aligned  = HAS_MASK && mask_shared_head && ((mask_s1 & 7) == 0) && (((uintptr_t) M_batch & 15) == 0);

    // Load and quantize BR = 64 resident Q rows once per block.
    {
        constexpr int ROWS_PER_PASS = NTHREADS / 4;
        constexpr int F4_PER_T      = D / 16;
        const int r_in_p = tid >> 2;
        const int l4     = tid & 3;
        #pragma unroll
        for (int pass = 0; pass < BR / ROWS_PER_PASS; pass++) {
            const int r  = pass * ROWS_PER_PASS + r_in_p;
            const int gq = q_start + (r / gqa_grp);
            const int hq = hq_base + (r % gqa_grp);
            const bool rv = (gq < nb);
            const float * qp = reinterpret_cast<const float *>(Q_batch + (size_t) hq * nb02 + (size_t) gq * nb01);
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < F4_PER_T; i++) {
                int col = (l4 * F4_PER_T + i) * 4;
                float4 fv = rv ? __ldg(reinterpret_cast<const float4 *>(qp + col)) : make_float4(0, 0, 0, 0);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            float inv_s, fwd_s;
            amax_to_s8_scales(amax, inv_s, fwd_s);
            if (l4 == 0) {
                scaleQ[r] = fwd_s * scale;
            }
            #pragma unroll
            for (int i = 0; i < F4_PER_T; i++) {
                int col = (l4 * F4_PER_T + i) * 4;
                float4 fv = rv ? __ldg(reinterpret_cast<const float4 *>(qp + col)) : make_float4(0, 0, 0, 0);
                int kp = l4 * F4_PER_T + i;
                smemQ[kp][r] = (int32_t) pack4(
                    f32_to_s8(fv.x * inv_s), f32_to_s8(fv.y * inv_s),
                    f32_to_s8(fv.z * inv_s), f32_to_s8(fv.w * inv_s)
                );
            }
        }
    }
    __syncthreads();

    float q_sc[R_T];
    #pragma unroll
    for (int r = 0; r < R_T; r++) {
        q_sc[r] = scaleQ[r0 + r];
    }

    float4 o_acc[R_T][D_CHUNKS];
    #pragma unroll
    for (int r = 0; r < R_T; r++) {
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; dc++) {
            o_acc[r][dc] = make_float4(0, 0, 0, 0);
        }
    }

    float m_i[R_T], l_i[R_T];
    #pragma unroll
    for (int r = 0; r < R_T; r++) {
        m_i[r] = -FLT_MAX;
        l_i[r] = 0.0f;
    }

    const half neg_inf_h = __float2half(-INFINITY);

    for (int k_start = k_begin; k_start < k_end; k_start += 32) {
        // Load F16 mask into shared memory and skip fully masked KV tiles.
        if constexpr (HAS_MASK) {
            int local_vis = 0;
            if (mask_u4_aligned && k_start + 32 <= n_kv) {
                const int n_vecs = q_per_blk * 4;
                for (int idx = tid; idx < n_vecs; idx += NTHREADS) {
                    const int qr = idx >> 2;
                    const int c8 = (idx & 3) << 3;
                    const int gq = q_start + qr;
                    if (gq < nb) {
                        const uint4 mv = __ldg(reinterpret_cast<const uint4 *>(M_batch + (size_t) gq * mask_s1 + k_start + c8));
                        *reinterpret_cast<uint4 *>(&smemMask[qr][c8]) = mv;
                        const half2 * h2p = reinterpret_cast<const half2 *>(&mv);
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            float2 fv = __half22float2(h2p[j]);
                            if ((fv.x > -1e4f && !isinf(fv.x)) || (fv.y > -1e4f && !isinf(fv.y))) {
                                local_vis = 1;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            smemMask[qr][c8 + j] = neg_inf_h;
                        }
                    }
                }
            } else {
                const int n_mrows = mask_shared_head ? q_per_blk : BR;
                const int total_m = n_mrows * 32;
                for (int idx = tid; idx < total_m; idx += NTHREADS) {
                    const int mr = idx >> 5;
                    const int mc = idx & 31;
                    const int gq = mask_shared_head ? (q_start + mr) : (q_start + (mr / gqa_grp));
                    const int gk = k_start + mc;
                    half mh = neg_inf_h;
                    if (gq < nb && gk < n_kv) {
                        const int hm = mask_shared_head ? 0 : ((hq_base + (mr % gqa_grp)) % mask_ne2);
                        mh = __ldg(M_batch + (size_t) hm * mask_s2 + (size_t) gq * mask_s1 + gk);
                        float mv = __half2float(mh);
                        if (mv > -1e4f && !isinf(mv)) {
                            local_vis = 1;
                        }
                    }
                    smemMask[mr][mc] = mh;
                }
            }
            if (!__syncthreads_or(local_vis)) continue;
        }

        // Load and quantize K[32, D] into kv_smem.K.
        {
            const int kr  = tid / K_T_PER_ROW;
            const int lk  = tid - kr * K_T_PER_ROW;
            const int gk  = k_start + kr;
            const bool rv = (gk < n_kv);
            constexpr int ELEMS_PER_T = D / K_T_PER_ROW;
            constexpr int U4_PER_T    = ELEMS_PER_T / 8;

            if constexpr (KV_TYPE == 0) {
                const half * kp_row = reinterpret_cast<const half *>(K_head + (size_t) gk * nb11);
                uint4 raw[U4_PER_T];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < U4_PER_T; i++) {
                    int col = lk * ELEMS_PER_T + i * 8;
                    raw[i] = rv ? __ldg(reinterpret_cast<const uint4 *>(kp_row + col)) : make_uint4(0, 0, 0, 0);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].w));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if constexpr (K_T_PER_ROW == 8) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                }
                float inv_s, fwd_s;
                amax_to_s8_scales(amax, inv_s, fwd_s);
                if (lk == 0) {
                    kv_smem.K.scale[0][kr] = fwd_s;
                }
                #pragma unroll
                for (int i = 0; i < U4_PER_T; i++) {
                    int kp = (lk * ELEMS_PER_T + i * 8) >> 2;
                    float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&raw[i].w));
                    kv_smem.K.k[kp + 0][kr] = (int32_t) pack4(
                        f32_to_s8(f0.x * inv_s), f32_to_s8(f0.y * inv_s),
                        f32_to_s8(f1.x * inv_s), f32_to_s8(f1.y * inv_s));
                    kv_smem.K.k[kp + 1][kr] = (int32_t) pack4(
                        f32_to_s8(f2.x * inv_s), f32_to_s8(f2.y * inv_s),
                        f32_to_s8(f3.x * inv_s), f32_to_s8(f3.y * inv_s));
                }
            } else if constexpr (KV_TYPE == 1) {
                const uint16_t * kp_row = reinterpret_cast<const uint16_t *>(K_head + (size_t) gk * nb11);
                uint4 raw[U4_PER_T];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < U4_PER_T; i++) {
                    int col = lk * ELEMS_PER_T + i * 8;
                    raw[i] = rv ? __ldg(reinterpret_cast<const uint4 *>(kp_row + col)) : make_uint4(0, 0, 0, 0);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__uint_as_float(raw[i].x << 16)), fabsf(__uint_as_float(raw[i].x & 0xFFFF0000u))),
                                             fmaxf(fabsf(__uint_as_float(raw[i].y << 16)), fabsf(__uint_as_float(raw[i].y & 0xFFFF0000u)))));
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(__uint_as_float(raw[i].z << 16)), fabsf(__uint_as_float(raw[i].z & 0xFFFF0000u))),
                                             fmaxf(fabsf(__uint_as_float(raw[i].w << 16)), fabsf(__uint_as_float(raw[i].w & 0xFFFF0000u)))));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if constexpr (K_T_PER_ROW == 8) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                }
                float inv_s, fwd_s;
                amax_to_s8_scales(amax, inv_s, fwd_s);
                if (lk == 0) {
                    kv_smem.K.scale[0][kr] = fwd_s;
                }
                #pragma unroll
                for (int i = 0; i < U4_PER_T; i++) {
                    int kp = (lk * ELEMS_PER_T + i * 8) >> 2;
                    kv_smem.K.k[kp + 0][kr] = (int32_t) pack4(
                        f32_to_s8(__uint_as_float(raw[i].x << 16) * inv_s), f32_to_s8(__uint_as_float(raw[i].x & 0xFFFF0000u) * inv_s),
                        f32_to_s8(__uint_as_float(raw[i].y << 16) * inv_s), f32_to_s8(__uint_as_float(raw[i].y & 0xFFFF0000u) * inv_s));
                    kv_smem.K.k[kp + 1][kr] = (int32_t) pack4(
                        f32_to_s8(__uint_as_float(raw[i].z << 16) * inv_s), f32_to_s8(__uint_as_float(raw[i].z & 0xFFFF0000u) * inv_s),
                        f32_to_s8(__uint_as_float(raw[i].w << 16) * inv_s), f32_to_s8(__uint_as_float(raw[i].w & 0xFFFF0000u) * inv_s));
                }
            } else {
                const block_q8_0 * blks = reinterpret_cast<const block_q8_0 *>(K_head + (size_t) gk * nb11);
                const int col0 = lk * ELEMS_PER_T;
                const int b_id = col0 >> 5;
                const int in_b = col0 & 31;
                if (in_b == 0) {
                    kv_smem.K.scale[b_id][kr] = rv ? __half2float(__ldg(&blks[b_id].d)) : 0.0f;
                }
                const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(&blks[b_id].qs[in_b]);
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_T / 4; i++) {
                    int kp = (col0 >> 2) + i;
                    int32_t packed = 0;
                    if (rv) {
                        uint32_t lo = __ldg(&qs16[i * 2 + 0]);
                        uint32_t hi = __ldg(&qs16[i * 2 + 1]);
                        packed = (int32_t) (lo | (hi << 16));
                    }
                    kv_smem.K.k[kp][kr] = packed;
                }
            }
        }
        __syncthreads();

        // Compute S = Q @ K^T via DP4A before overwriting the shared union with V.
        float s_acc[R_T][4];
        if constexpr (KV_TYPE == 2) {
            #pragma unroll
            for (int r = 0; r < R_T; r++) {
                s_acc[r][0] = 0.0f;
                s_acc[r][1] = 0.0f;
                s_acc[r][2] = 0.0f;
                s_acc[r][3] = 0.0f;
            }
            #pragma unroll
            for (int blk = 0; blk < D_CHUNKS; blk++) {
                int32_t dot[R_T][4] = {{0}};
                #pragma unroll
                for (int kp_in = 0; kp_in < 8; kp_in++) {
                    const int kp = blk * 8 + kp_in;
                    int32_t qv[R_T];
                    if constexpr (R_T == 4) {
                        int4 q4 = *reinterpret_cast<const int4 *>(&smemQ[kp][r0]);
                        qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
                    } else {
                        int2 q2 = *reinterpret_cast<const int2 *>(&smemQ[kp][r0]);
                        qv[0] = q2.x; qv[1] = q2.y;
                    }
                    int4 k4 = *reinterpret_cast<const int4 *>(&kv_smem.K.k[kp][c0]);
                    #pragma unroll
                    for (int r = 0; r < R_T; r++) {
                        if ((r & 1) == 0) {
                            dot[r][0] = dp4a_s8s8(qv[r], k4.x, dot[r][0]);
                            dot[r][1] = dp4a_s8s8(qv[r], k4.y, dot[r][1]);
                            dot[r][2] = dp4a_s8s8(qv[r], k4.z, dot[r][2]);
                            dot[r][3] = dp4a_s8s8(qv[r], k4.w, dot[r][3]);
                        } else {
                            dot[r][3] = dp4a_s8s8(qv[r], k4.w, dot[r][3]);
                            dot[r][2] = dp4a_s8s8(qv[r], k4.z, dot[r][2]);
                            dot[r][1] = dp4a_s8s8(qv[r], k4.y, dot[r][1]);
                            dot[r][0] = dp4a_s8s8(qv[r], k4.x, dot[r][0]);
                        }
                    }
                }
                float4 ks4 = *reinterpret_cast<const float4 *>(&kv_smem.K.scale[blk][c0]);
                #pragma unroll
                for (int r = 0; r < R_T; r++) {
                    s_acc[r][0] = fmaf((float) dot[r][0], ks4.x, s_acc[r][0]);
                    s_acc[r][1] = fmaf((float) dot[r][1], ks4.y, s_acc[r][1]);
                    s_acc[r][2] = fmaf((float) dot[r][2], ks4.z, s_acc[r][2]);
                    s_acc[r][3] = fmaf((float) dot[r][3], ks4.w, s_acc[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R_T; r++) {
                s_acc[r][0] *= q_sc[r];
                s_acc[r][1] *= q_sc[r];
                s_acc[r][2] *= q_sc[r];
                s_acc[r][3] *= q_sc[r];
            }
        } else {
            int32_t dot[R_T][4] = {{0}};
            #pragma unroll
            for (int kp = 0; kp < DP; kp++) {
                int32_t qv[R_T];
                if constexpr (R_T == 4) {
                    int4 q4 = *reinterpret_cast<const int4 *>(&smemQ[kp][r0]);
                    qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
                } else {
                    int2 q2 = *reinterpret_cast<const int2 *>(&smemQ[kp][r0]);
                    qv[0] = q2.x; qv[1] = q2.y;
                }
                int4 k4 = *reinterpret_cast<const int4 *>(&kv_smem.K.k[kp][c0]);
                #pragma unroll
                for (int r = 0; r < R_T; r++) {
                    if ((r & 1) == 0) {
                        dot[r][0] = dp4a_s8s8(qv[r], k4.x, dot[r][0]);
                        dot[r][1] = dp4a_s8s8(qv[r], k4.y, dot[r][1]);
                        dot[r][2] = dp4a_s8s8(qv[r], k4.z, dot[r][2]);
                        dot[r][3] = dp4a_s8s8(qv[r], k4.w, dot[r][3]);
                    } else {
                        dot[r][3] = dp4a_s8s8(qv[r], k4.w, dot[r][3]);
                        dot[r][2] = dp4a_s8s8(qv[r], k4.z, dot[r][2]);
                        dot[r][1] = dp4a_s8s8(qv[r], k4.y, dot[r][1]);
                        dot[r][0] = dp4a_s8s8(qv[r], k4.x, dot[r][0]);
                    }
                }
            }
            float4 ks4 = *reinterpret_cast<const float4 *>(&kv_smem.K.scale[0][c0]);
            #pragma unroll
            for (int r = 0; r < R_T; r++) {
                s_acc[r][0] = (float) dot[r][0] * (q_sc[r] * ks4.x);
                s_acc[r][1] = (float) dot[r][1] * (q_sc[r] * ks4.y);
                s_acc[r][2] = (float) dot[r][2] * (q_sc[r] * ks4.z);
                s_acc[r][3] = (float) dot[r][3] * (q_sc[r] * ks4.w);
            }
        }

        // Tile-local online softmax quantized to uint8 [0..255] relative to tile max ml.
        uint32_t p_packed[R_T][8];
        float alpha[R_T];
        float beta[R_T];
        #pragma unroll
        for (int r = 0; r < R_T; r++) {
            const int rr = r0 + r;
            const int gq = q_start + (rr / gqa_grp);
            const int mr = mask_shared_head ? (rr / gqa_grp) : rr;
            float s[4];
            float ml = -FLT_MAX;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                float sv = s_acc[r][c];
                if (logit_softcap != 0.0f) {
                    sv = logit_softcap * tanhf(sv / logit_softcap);
                }
                if constexpr (HAS_MASK) {
                    float mv = __half2float(smemMask[mr][c0 + c]);
                    if (mv <= -1e4f || isinf(mv)) {
                        s[c] = -FLT_MAX;
                    } else {
                        s[c] = sv + mv;
                        ml = fmaxf(ml, s[c]);
                    }
                } else {
                    if (gq < nb && k_start + c0 + c < n_kv) {
                        s[c] = sv;
                        ml = fmaxf(ml, s[c]);
                    } else {
                        s[c] = -FLT_MAX;
                    }
                }
            }
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 1));
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 2));
            ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 4));

            uint32_t my_p = 0u;
            if (ml == -FLT_MAX) {
                alpha[r] = 1.0f;
                beta[r]  = 0.0f;
            } else {
                float m_new = fmaxf(m_i[r], ml);
                float al    = (m_i[r] == -FLT_MAX) ? 0.0f : __expf(m_i[r] - m_new);
                float bt    = __expf(ml - m_new);
                alpha[r]    = al;
                beta[r]     = bt;

                float p0 = (s[0] == -FLT_MAX) ? 0.0f : __expf(s[0] - ml);
                float p1 = (s[1] == -FLT_MAX) ? 0.0f : __expf(s[1] - ml);
                float p2 = (s[2] == -FLT_MAX) ? 0.0f : __expf(s[2] - ml);
                float p3 = (s[3] == -FLT_MAX) ? 0.0f : __expf(s[3] - ml);
                float lt = p0 + p1 + p2 + p3;
                lt += __shfl_xor_sync(0xffffffffu, lt, 1);
                lt += __shfl_xor_sync(0xffffffffu, lt, 2);
                lt += __shfl_xor_sync(0xffffffffu, lt, 4);
                l_i[r] = l_i[r] * al + lt * bt;
                m_i[r] = m_new;

                my_p = pack4(f32_to_u8(p0 * 255.0f), f32_to_u8(p1 * 255.0f),
                             f32_to_u8(p2 * 255.0f), f32_to_u8(p3 * 255.0f));
            }
            #pragma unroll
            for (int src = 0; src < 8; src++) {
                p_packed[r][src] = __shfl_sync(0xffffffffu, my_p, grp_base_lane + src);
            }
        }
        __syncthreads();

        // Stage and column-wise quantize V[32, D] into kv_smem.V.
        {
            constexpr int N_CH         = D / STAGE_D;
            constexpr int VECS_PER_ROW = STAGE_D / 8;
            constexpr int PASSES       = (32 * VECS_PER_ROW) / NTHREADS;
            #pragma unroll
            for (int ch = 0; ch < N_CH; ch++) {
                const int d_off = ch * STAGE_D;
                #pragma unroll
                for (int pass = 0; pass < PASSES; pass++) {
                    int vid = pass * NTHREADS + tid;
                    int r   = vid / VECS_PER_ROW;
                    int c8  = (vid - r * VECS_PER_ROW) << 3;
                    int gk  = k_start + r;
                    bool rv = (gk < n_kv);
                    if constexpr (KV_TYPE == 0 || KV_TYPE == 1) {
                        uint4 v = rv ? __ldg(reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(V_head + (size_t) gk * nb21) + d_off + c8)) : make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4 *>(&kv_smem.V.stage[r][c8]) = v;
                    } else {
                        const block_q8_0 * blks = reinterpret_cast<const block_q8_0 *>(V_head + (size_t) gk * nb21);
                        int col  = d_off + c8;
                        int b_id = col >> 5;
                        int in_b = col & 31;
                        float d_val = rv ? __half2float(__ldg(&blks[b_id].d)) : 0.0f;
                        const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(&blks[b_id].qs[in_b]);
                        uint16_t tmp[8];
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            uint16_t w = rv ? __ldg(&qs16[j]) : 0u;
                            int8_t q0 = (int8_t) (w & 0xFF);
                            int8_t q1 = (int8_t) (w >> 8);
                            tmp[j * 2 + 0] = rv ? __half_as_ushort(__float2half_rn(d_val * (float) q0)) : 0u;
                            tmp[j * 2 + 1] = rv ? __half_as_ushort(__float2half_rn(d_val * (float) q1)) : 0u;
                        }
                        *reinterpret_cast<uint4 *>(&kv_smem.V.stage[r][c8]) = *reinterpret_cast<uint4 *>(tmp);
                    }
                }
                __syncthreads();

                const int d       = tid >> 1;
                const int half_id = tid & 1;
                const int r_base  = half_id * 16;
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    uint16_t raw16 = kv_smem.V.stage[r_base + i][d];
                    float v = (KV_TYPE == 1) ? __uint_as_float((uint32_t) raw16 << 16)
                                             : __half2float(__ushort_as_half(raw16));
                    amax = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                float inv_s, fwd_s;
                amax_to_s8_scales(amax, inv_s, fwd_s);
                if (half_id == 0) {
                    kv_smem.V.scale[d_off + d] = fwd_s;
                }
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    uint16_t r0v = kv_smem.V.stage[r_base + g * 4 + 0][d];
                    uint16_t r1v = kv_smem.V.stage[r_base + g * 4 + 1][d];
                    uint16_t r2v = kv_smem.V.stage[r_base + g * 4 + 2][d];
                    uint16_t r3v = kv_smem.V.stage[r_base + g * 4 + 3][d];
                    float f0 = (KV_TYPE == 1) ? __uint_as_float((uint32_t) r0v << 16) : __half2float(__ushort_as_half(r0v));
                    float f1 = (KV_TYPE == 1) ? __uint_as_float((uint32_t) r1v << 16) : __half2float(__ushort_as_half(r1v));
                    float f2 = (KV_TYPE == 1) ? __uint_as_float((uint32_t) r2v << 16) : __half2float(__ushort_as_half(r2v));
                    float f3 = (KV_TYPE == 1) ? __uint_as_float((uint32_t) r3v << 16) : __half2float(__ushort_as_half(r3v));
                    kv_smem.V.v[half_id * 4 + g][d_off + d] = (int32_t) pack4(
                        f32_to_s8(f0 * inv_s), f32_to_s8(f1 * inv_s),
                        f32_to_s8(f2 * inv_s), f32_to_s8(f3 * inv_s));
                }
                if constexpr (N_CH > 1) {
                    if (ch + 1 < N_CH) __syncthreads();
                }
            }
        }
        __syncthreads();

        // Accumulate O = O * alpha + (beta / 255) * (P_u8 @ V_s8) via DP4A.U8.S8.
        constexpr float INV_255 = 1.0f / 255.0f;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; dc++) {
            const int d0 = dc * 32 + lane * 4;
            int32_t pv[R_T][4] = {{0}};
            #pragma unroll
            for (int kp = 0; kp < 8; kp++) {
                int4 v4 = *reinterpret_cast<const int4 *>(&kv_smem.V.v[kp][d0]);
                #pragma unroll
                for (int r = 0; r < R_T; r++) {
                    if ((r & 1) == 0) {
                        pv[r][0] = dp4a_u8s8(p_packed[r][kp], v4.x, pv[r][0]);
                        pv[r][1] = dp4a_u8s8(p_packed[r][kp], v4.y, pv[r][1]);
                        pv[r][2] = dp4a_u8s8(p_packed[r][kp], v4.z, pv[r][2]);
                        pv[r][3] = dp4a_u8s8(p_packed[r][kp], v4.w, pv[r][3]);
                    } else {
                        pv[r][3] = dp4a_u8s8(p_packed[r][kp], v4.w, pv[r][3]);
                        pv[r][2] = dp4a_u8s8(p_packed[r][kp], v4.z, pv[r][2]);
                        pv[r][1] = dp4a_u8s8(p_packed[r][kp], v4.y, pv[r][1]);
                        pv[r][0] = dp4a_u8s8(p_packed[r][kp], v4.x, pv[r][0]);
                    }
                }
            }
            float4 vs4 = *reinterpret_cast<const float4 *>(&kv_smem.V.scale[d0]);
            #pragma unroll
            for (int r = 0; r < R_T; r++) {
                float al = alpha[r];
                float bt = beta[r] * INV_255;
                o_acc[r][dc].x = fmaf((float) pv[r][0], vs4.x * bt, o_acc[r][dc].x * al);
                o_acc[r][dc].y = fmaf((float) pv[r][1], vs4.y * bt, o_acc[r][dc].y * al);
                o_acc[r][dc].z = fmaf((float) pv[r][2], vs4.z * bt, o_acc[r][dc].z * al);
                o_acc[r][dc].w = fmaf((float) pv[r][3], vs4.w * bt, o_acc[r][dc].w * al);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R_T; r++) {
        const int rr = r0 + r;
        const int gq = q_start + (rr / gqa_grp);
        if (gq >= nb) continue;
        const int hq = hq_base + (rr % gqa_grp);
        const size_t row_idx = ((size_t) b * nb + gq) * H_q + hq;
        if constexpr (SPLIT_K) {
            const size_t split_row = (size_t) split_id * ((size_t) B * nb * H_q) + row_idx;
            float * out_row = partial_O + split_row * D;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; dc++) {
                const int d0 = dc * 32 + lane * 4;
                *reinterpret_cast<float4 *>(out_row + d0) = o_acc[r][dc];
            }
            if (lane == 0) {
                partial_ml[split_row] = make_float2(m_i[r], l_i[r]);
            }
        } else {
            float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            float * out_row = dst_ptr + row_idx * D;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; dc++) {
                const int d0 = dc * 32 + lane * 4;
                float4 v = o_acc[r][dc];
                *reinterpret_cast<float4 *>(out_row + d0) = make_float4(v.x * inv_l, v.y * inv_l, v.z * inv_l, v.w * inv_l);
            }
        }
    }
#else
    GGML_UNUSED_VARS(
        Q_ptr, K_ptr, V_ptr, mask_ptr, dst_ptr, partial_O, partial_ml,
        nb, n_kv, H_q, H_kv, B, gqa_grp, n_splits, tiles_per_split,
        nb01, nb02, nb03, nb11, nb12, nb13, nb21, nb22, nb23,
        mask_ne2, mask_ne3, mask_s1, mask_s2, mask_s3, scale, logit_softcap);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

template <int D>
static __global__ void fattn_bfp_splitk_combine_kernel(
    const float  * __restrict__ partial_O,
    const float2 * __restrict__ partial_ml,
    float        * __restrict__ dst_ptr,
    size_t n_rows,
    int n_splits
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    const size_t row = (size_t) blockIdx.x;
    const int d0     = threadIdx.x * 4;
    if (row >= n_rows || d0 >= D) return;

    float m_max = -FLT_MAX;
    for (int s = 0; s < n_splits; s++) {
        float2 ml = partial_ml[(size_t) s * n_rows + row];
        if (ml.y > 0.0f) {
            m_max = fmaxf(m_max, ml.x);
        }
    }

    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float l_sum = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int s = 0; s < n_splits; s++) {
            const size_t srow = (size_t) s * n_rows + row;
            float2 ml = partial_ml[srow];
            if (ml.y > 0.0f) {
                float w   = __expf(ml.x - m_max);
                float4 ov = *reinterpret_cast<const float4 *>(partial_O + srow * D + d0);
                acc.x = fmaf(ov.x, w, acc.x);
                acc.y = fmaf(ov.y, w, acc.y);
                acc.z = fmaf(ov.z, w, acc.z);
                acc.w = fmaf(ov.w, w, acc.w);
                l_sum = fmaf(ml.y, w, l_sum);
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    *reinterpret_cast<float4 *>(dst_ptr + row * D + d0) =
        make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
#else
    GGML_UNUSED_VARS(partial_O, partial_ml, dst_ptr, n_rows, n_splits);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
}

template <int D, int KT>
static void dispatch_gqa(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V,
    const ggml_tensor * mask, ggml_tensor * dst,
    float scale, float logit_softcap, cudaStream_t stream
) {
    constexpr int NTHREADS = (D >= 128) ? 256 : 128;
    const int nb        = (int) Q->ne[1];
    const int H_q       = (int) Q->ne[2];
    const int B         = (int) Q->ne[3];
    const int n_kv      = (int) K->ne[1];
    const int H_kv      = (int) K->ne[2];
    const int gqa_ratio = H_q / H_kv;

    int gqa_grp = 1;
    for (int g : {16, 8, 4, 2}) {
        if ((gqa_ratio % g) == 0) {
            gqa_grp = g;
            break;
        }
    }
    const int q_per_blk   = 64 / gqa_grp;
    const int grid_x      = (nb + q_per_blk - 1) / q_per_blk;
    const int grid_y      = B * H_kv * (gqa_ratio / gqa_grp);
    const int base_blocks = grid_x * grid_y;
    const int n_tiles_kv  = (n_kv + 31) / 32;

    const int n_sm         = ggml_cuda_info().devices[ctx.device].nsm;
    const int wave_size    = n_sm * 2;
    const size_t row_bytes = (size_t) B * (size_t) nb * (size_t) H_q * (size_t) (D + 2) * sizeof(float);
    const int max_by_mem   = (row_bytes > 0) ? (int) ((64ull << 20) / row_bytes) : 1;
    const int max_splits   = max(1, min(min(n_tiles_kv / 4, max_by_mem), 128));

    int n_splits = 1;
    if (n_tiles_kv >= 8 && max_splits > 1) {
        float best_score     = 0.0f;
        int   best_s         = 1;
        const int search_max = min(max_splits, max(16, (wave_size * 4 + base_blocks - 1) / base_blocks));
        for (int s = 1; s <= search_max; s++) {
            int tot     = base_blocks * s;
            int waves   = (tot + wave_size - 1) / wave_size;
            float eff   = (float) tot / (float) (waves * wave_size);
            float score = eff * (s == 1 ? 1.0f : (1.0f - 0.002f * s));
            if (score > best_score + 0.02f) {
                best_score = score;
                best_s     = s;
            }
            if (eff >= 0.96f && tot >= wave_size * 2) break;
        }
        n_splits = best_s;
    }

    const int tiles_per_split = (n_tiles_kv + n_splits - 1) / n_splits;
    n_splits = (n_tiles_kv + tiles_per_split - 1) / tiles_per_split;

    dim3 block(NTHREADS);
    dim3 grid(grid_x, grid_y, n_splits);

    const half * mask_data = mask ? (const half *) mask->data : nullptr;
    const int    mask_ne2  = mask ? (int) mask->ne[2] : 1;
    const int    mask_ne3  = mask ? (int) mask->ne[3] : 1;
    const size_t mask_s1   = mask ? mask->nb[1] / sizeof(half) : 0;
    const size_t mask_s2   = mask ? mask->nb[2] / sizeof(half) : 0;
    const size_t mask_s3   = mask ? mask->nb[3] / sizeof(half) : 0;

    if (n_splits == 1) {
        if (mask) {
            fattn_bfp_gqa_kernel<D, KT, true, false><<<grid, block, 0, stream>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data,
                mask_data, (float *) dst->data, nullptr, nullptr,
                nb, n_kv, H_q, H_kv, B, gqa_grp, 1, n_tiles_kv,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3],
                mask_ne2, mask_ne3, mask_s1, mask_s2, mask_s3, scale, logit_softcap);
        } else {
            fattn_bfp_gqa_kernel<D, KT, false, false><<<grid, block, 0, stream>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data,
                nullptr, (float *) dst->data, nullptr, nullptr,
                nb, n_kv, H_q, H_kv, B, gqa_grp, 1, n_tiles_kv,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3],
                1, 1, 0, 0, 0, scale, logit_softcap);
        }
    } else {
        const size_t n_rows = (size_t) B * (size_t) nb * (size_t) H_q;
        ggml_cuda_pool_alloc<float>  buf_O(ctx.pool(), (size_t) n_splits * n_rows * D);
        ggml_cuda_pool_alloc<float2> buf_ml(ctx.pool(), (size_t) n_splits * n_rows);

        if (mask) {
            fattn_bfp_gqa_kernel<D, KT, true, true><<<grid, block, 0, stream>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data,
                mask_data, (float *) dst->data, buf_O.get(), buf_ml.get(),
                nb, n_kv, H_q, H_kv, B, gqa_grp, n_splits, tiles_per_split,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3],
                mask_ne2, mask_ne3, mask_s1, mask_s2, mask_s3, scale, logit_softcap);
        } else {
            fattn_bfp_gqa_kernel<D, KT, false, true><<<grid, block, 0, stream>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data,
                nullptr, (float *) dst->data, buf_O.get(), buf_ml.get(),
                nb, n_kv, H_q, H_kv, B, gqa_grp, n_splits, tiles_per_split,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3],
                1, 1, 0, 0, 0, scale, logit_softcap);
        }

        fattn_bfp_splitk_combine_kernel<D><<<(unsigned int) n_rows, D / 4, 0, stream>>>(
            buf_O.get(), buf_ml.get(), (float *) dst->data, n_rows, n_splits);
    }
}

} // namespace fattn_bfp

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_flash_attn_ext_bfp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#else
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_BFP_FA");
        if (!env) env = getenv("GGML_CUDA_P40_FA");
        return !(env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F'));
    }();
    if (!enabled) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_DP4A) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (sinks != nullptr || kv_rows != nullptr) {
        return false;
    }
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    if (mask && mask->type != GGML_TYPE_F16) {
        return false;
    }

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }

    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }
    if (mask && mask->nb[0] != sizeof(half)) {
        return false;
    }

    // Require 16-byte alignment for vectorized Q/K/V loads.
    if ((((uintptr_t) Q->data) & 15u) != 0 || (((uintptr_t) dst->data) & 15u) != 0) {
        return false;
    }
    if ((Q->nb[1] & 15u) != 0 || (Q->nb[2] & 15u) != 0 || (Q->nb[3] & 15u) != 0) {
        return false;
    }
    if (K->type != GGML_TYPE_Q8_0) {
        if ((((uintptr_t) K->data) & 15u) != 0 || (((uintptr_t) V->data) & 15u) != 0) {
            return false;
        }
        if ((K->nb[1] & 15u) != 0 || (K->nb[2] & 15u) != 0 || (K->nb[3] & 15u) != 0 ||
            (V->nb[1] & 15u) != 0 || (V->nb[2] & 15u) != 0 || (V->nb[3] & 15u) != 0) {
            return false;
        }
    }

    if (Q->ne[1] < 8 || K->ne[0] != V->ne[0] || K->type != V->type) {
        return false;
    }
    if (K->ne[1] <= 0 || K->ne[2] <= 0 || Q->ne[2] <= 0 || Q->ne[3] <= 0) {
        return false;
    }
    if (K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] || K->ne[3] != V->ne[3]) {
        return false;
    }
    if (mask && (mask->ne[2] <= 0 || mask->ne[3] <= 0)) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (Q->ne[1] > INT32_MAX || K->ne[1] > INT32_MAX - 32 || Q->ne[2] > INT32_MAX || Q->ne[3] > INT32_MAX) {
        return false;
    }
    const int64_t total_rows = Q->ne[1] * Q->ne[2] * Q->ne[3];
    if (total_rows > INT32_MAX || Q->ne[2] * Q->ne[3] > 65535) {
        return false;
    }

    const int D = (int) Q->ne[0];
    if (D != 64 && D != 128 && D != 256) {
        return false;
    }

    int kt = -1;
    if (K->type == GGML_TYPE_F16)       kt = 0;
    else if (K->type == GGML_TYPE_BF16) kt = 1;
    else if (K->type == GGML_TYPE_Q8_0) kt = 2;
    else return false;

    cudaStream_t stream = ctx.stream();
    if (D == 64) {
        if (kt == 0)      fattn_bfp::dispatch_gqa<64,  0>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else if (kt == 1) fattn_bfp::dispatch_gqa<64,  1>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else              fattn_bfp::dispatch_gqa<64,  2>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
    } else if (D == 128) {
        if (kt == 0)      fattn_bfp::dispatch_gqa<128, 0>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else if (kt == 1) fattn_bfp::dispatch_gqa<128, 1>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else              fattn_bfp::dispatch_gqa<128, 2>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
    } else {
        if (kt == 0)      fattn_bfp::dispatch_gqa<256, 0>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else if (kt == 1) fattn_bfp::dispatch_gqa<256, 1>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
        else              fattn_bfp::dispatch_gqa<256, 2>(ctx, Q, K, V, mask, dst, scale, logit_softcap, stream);
    }
    return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

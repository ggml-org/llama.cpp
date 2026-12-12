#include "quantize.cuh"
#include "repack-cutlass-blockscaled.cuh"
#include "convert.cuh"
#include "moe-cutlass.cuh"
#include "unary.cuh"
#include <cstdint>

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename src_t>
static __device__ __forceinline__ float4 quantize_load4(const src_t * x, const int64_t i) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

// 2 consecutive values of x as float2, x is aligned to 2 values
template <typename src_t>
static __device__ __forceinline__ float2 quantize_load2(const src_t * x) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(4) nv_bfloat162 v;
        ggml_cuda_memcpy_1<sizeof(v)>(&v, x);
        return ggml_cuda_cast<float2>(v);
    } else {
        return *(const float2 *) x;
    }
}

#if defined(BLACKWELL_MMA_AVAILABLE)
// this maps to 256-bit loads in PTX on supported devices,
// and otherwise falls back to 2 128-bit loads
struct __builtin_align__(32) float8 {
    float x; float y; float z; float w;
    float p; float q; float r; float s;
};

// 8 consecutive values of x as float8, x is aligned to 8 values
// for float it returns a reference like a direct load, a copy changes the register allocation of the kernels
template <typename src_t>
static __device__ __forceinline__ decltype(auto) quantize_load8(const src_t * x) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(16) nv_bfloat162 v[4];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x);
        const float2 a = ggml_cuda_cast<float2>(v[0]);
        const float2 b = ggml_cuda_cast<float2>(v[1]);
        const float2 c = ggml_cuda_cast<float2>(v[2]);
        const float2 d = ggml_cuda_cast<float2>(v[3]);
        return float8{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
    } else {
        return reinterpret_cast<const float8 *>(x)[0];
    }
}

#if CUDART_VERSION >= 12080
// The squared errors of the 16 values (times inv_col_scale) for each of the n scales. The n sums do not depend on each other, so they run in parallel.
template <int n>
static __device__ __forceinline__ void nvfp4_native_scale_error(
        const float vals[QK_NVFP4_SUB], const float inv_col_scale, const float (&inv_scale)[n], const float (&scale)[n], float (&err)[n]) {
#pragma unroll
    for (int c = 0; c < n; ++c) {
        err[c] = 0.0f;
    }

#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
        const float v0 = vals[k + 0] * inv_col_scale;
        const float v1 = vals[k + 1] * inv_col_scale;
        const float v2 = vals[k + 2] * inv_col_scale;
        const float v3 = vals[k + 3] * inv_col_scale;

#pragma unroll
        for (int c = 0; c < n; ++c) {
            const float scale_dequant = 2.0f * scale[c];

            const __nv_fp4x4_e2m1 q(make_float4(v0 * inv_scale[c], v1 * inv_scale[c], v2 * inv_scale[c], v3 * inv_scale[c]));
            const __nv_fp4x4_storage_t q_storage = q.__x;
            const __nv_fp4x2_storage_t q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
            const __nv_fp4x2_storage_t q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);

            const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
            const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
            const __half2 h2_lo = static_cast<__half2>(hraw2_lo);
            const __half2 h2_hi = static_cast<__half2>(hraw2_hi);
            const float2 dq_lo = __half22float2(h2_lo);
            const float2 dq_hi = __half22float2(h2_hi);

            const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
            const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
            const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
            const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;

            err[c] = fmaf(err0, err0, err[c]);
            err[c] = fmaf(err1, err1, err[c]);
            err[c] = fmaf(err2, err2, err[c]);
            err[c] = fmaf(err3, err3, err[c]);
        }
    }
}
#endif // CUDART_VERSION >= 12080
#endif // defined(BLACKWELL_MMA_AVAILABLE)

template <typename src_t>
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const src_t * x_ptr, void * vy_ptr,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    void        * GGML_CUDA_RESTRICT vy = vy_ptr;
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    ggml_cuda_pdl_sync();
    const float xi = i0 < ne00 ? ggml_cuda_cast<float>(x[i03*s03 + i02*s02 + i01*s01 + i00]) : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

__device__ __forceinline__ uint8_t compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0;
    }

    // FP4 E2M1: max exponent (unbiased) is 2.
    constexpr int FP4_E2M1_EMAX = 2;

    const float e = log2f(amax);

    // "even" -> round-to-nearest integer, ties-to-even
    const int e_int = __float2int_rn(e);

    const int shared_exp = e_int - FP4_E2M1_EMAX;

    int biased = shared_exp + 127;

    biased = max(biased, 0);
    biased = min(biased, 254);

    return static_cast<uint8_t>(biased);
}

#if defined(BLACKWELL_MMA_AVAILABLE)
// Quantizes 16 values divided by col_scale to E2M1 with the UE4M3 scale of the lowest squared error of 5 candidates, returns the scale code.
// q0 and q1 get the 8 bytes of block_nvfp4: byte i holds the values i and i + 8 in its low and high nibble.
static __device__ __forceinline__ uint8_t quantize_nvfp4_subblock(
        const float (&vals)[QK_NVFP4_SUB], const float col_scale, uint32_t & q0, uint32_t & q1) {
    const float inv_col_scale = col_scale > 0.0f ? 1.0f / col_scale : 0.0f;
    q0 = 0;
    q1 = 0;

    float amax_sub = 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; ++k) {
        amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
    }

    static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
    const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

    uint8_t fp8_code = (uint8_t) first_fp8_code;
    float subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
#if CUDART_VERSION >= 12080
    // the errors of all candidates at once, then compared in order; codes out of range are skipped
    bool  valid[5];
    float test_scale[5];
    float test_inv_scale[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int test_code = first_fp8_code + test_offsets[i];
        valid[i]          = i == 0 || (test_code >= 0 && test_code <= 0x7e);
        test_scale[i]     = ggml_cuda_ue4m3_to_fp32((uint8_t) (valid[i] ? test_code : first_fp8_code));
        test_inv_scale[i] = test_scale[i] > 0.0f ? 0.5f / test_scale[i] : 0.0f;
    }
    float err[5];
    nvfp4_native_scale_error(vals, inv_col_scale, test_inv_scale, test_scale, err);

    float best_err = err[0];
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        if (valid[i] && err[i] < best_err) {
            best_err       = err[i];
            fp8_code       = (uint8_t) (first_fp8_code + test_offsets[i]);
            subblock_scale = test_scale[i];
        }
    }
#else
    float inv_scale_err = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
    float best_err = 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; ++k) {
        const float v = vals[k] * inv_col_scale;
        const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, inv_scale_err);
        const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * subblock_scale;
        best_err = fmaf(err_diff, err_diff, best_err);
    }

#pragma unroll
    for (int i = 1; i < 5; ++i) {
        const int test_code = first_fp8_code + test_offsets[i];
        if (test_code < 0 || test_code > 0x7e) {
            continue;
        }

        const float test_scale = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
        const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
        float cur_err = 0.0f;
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; ++k) {
            const float v = vals[k] * inv_col_scale;
            const uint8_t q = ggml_cuda_float_to_fp4_e2m1(v, test_inv_scale);
            const float err_diff = fabsf(v) - fabsf(kvalues_fp4[q & 0x7]) * test_scale;
            cur_err = fmaf(err_diff, err_diff, cur_err);
        }

        if (cur_err < best_err) {
            best_err = cur_err;
            fp8_code = (uint8_t) test_code;
            subblock_scale = test_scale;
        }
    }
#endif // CUDART_VERSION >= 12080
#if CUDART_VERSION >= 12080
    const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
    const float s = inv_col_scale * inv_scale;

    __nv_fp4x4_e2m1 q0_lo(make_float4(vals[0] * s, vals[8]  * s, vals[1] * s, vals[9]  * s));
    __nv_fp4x4_e2m1 q0_hi(make_float4(vals[2] * s, vals[10] * s, vals[3] * s, vals[11] * s));
    __nv_fp4x4_e2m1 q1_lo(make_float4(vals[4] * s, vals[12] * s, vals[5] * s, vals[13] * s));
    __nv_fp4x4_e2m1 q1_hi(make_float4(vals[6] * s, vals[14] * s, vals[7] * s, vals[15] * s));

    const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
    const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
    const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
    const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

    q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
        (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
    q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
        (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);
#else
    const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB / 4; ++k) {
        q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 0] * inv_col_scale, inv_scale)) << (8 * k);
        q0 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 8] * inv_col_scale, inv_scale)) << (8 * k + 4);
        q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 4] * inv_col_scale, inv_scale)) << (8 * k);
        q1 |= uint32_t(ggml_cuda_float_to_fp4_e2m1(vals[k + 12] * inv_col_scale, inv_scale)) << (8 * k + 4);
    }
#endif // CUDART_VERSION >= 12080

    return fp8_code;
}
#endif // defined(BLACKWELL_MMA_AVAILABLE)

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, bool scatter, bool use_aligned_float8, bool blockscaled = false>
static __global__ void quantize_mmq_nvfp4(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy, float * __restrict__ scale,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int n_expert_used) {
#if defined(BLACKWELL_MMA_AVAILABLE)

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.y % ne2;
        const int64_t i3  = blockIdx.y / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3 * s03 + i2 * s02 + i01 * s01;
    }
    const src_t * __restrict__  x_row = x + base_idx;

    float amax = 0.0f;
    if constexpr (use_aligned_float8) {
        for (int64_t i0 = 8 * threadIdx.x; i0 < ne00; i0 += 8 * blockDim.x) {
            const float8 v = quantize_load8(x_row + i0);
            amax = fmaxf(amax, fabsf(v.x));
            amax = fmaxf(amax, fabsf(v.y));
            amax = fmaxf(amax, fabsf(v.z));
            amax = fmaxf(amax, fabsf(v.w));
            amax = fmaxf(amax, fabsf(v.p));
            amax = fmaxf(amax, fabsf(v.q));
            amax = fmaxf(amax, fabsf(v.r));
            amax = fmaxf(amax, fabsf(v.s));
        }
    } else {
        for (int64_t i0 = threadIdx.x; i0 < ne00; i0 += blockDim.x) {
            amax = fmaxf(amax, fabsf(ggml_cuda_cast<float>(x_row[i0])));
        }
    }

    amax = warp_reduce_max<WARP_SIZE>(amax);

    __shared__ float warp_amax[CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        amax = threadIdx.x < int(CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            warp_amax[0] = amax / (6.0f * 448.0f);
            if constexpr (scatter) {
#pragma unroll
                for (int slot = 0; slot < n_expert_used; ++slot) {
                    const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                    scale[i] = warp_amax[0];
                }
            } else {
                scale[blockIdx.y * ne1 + blockIdx.x] = warp_amax[0];
            }
        }
    }
    __syncthreads();

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    const int64_t n_subblocks = (ne0 + QK_NVFP4_SUB - 1) / QK_NVFP4_SUB;

    for (int64_t isb = threadIdx.x; isb < n_subblocks; isb += blockDim.x) {
        const int64_t i0_base = isb * QK_NVFP4_SUB;
        const int64_t k_block = i0_base / QK_FP4_MMQ;
        const int sub = (i0_base % QK_FP4_MMQ) / QK_NVFP4_SUB;

        const float row_scale = warp_amax[0];

        float vals[QK_NVFP4_SUB];
        if constexpr (use_aligned_float8) {
            const src_t * x_base = x_row + i0_base;
            const float8 v0 = i0_base +  7 < ne00 ? quantize_load8(x_base)     : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const float8 v1 = i0_base + 15 < ne00 ? quantize_load8(x_base + 8) : float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            vals[0] = v0.x; vals[1] = v0.y; vals[2] = v0.z; vals[3] = v0.w;
            vals[4] = v0.p; vals[5] = v0.q; vals[6] = v0.r; vals[7] = v0.s;
            vals[8] = v1.x; vals[9] = v1.y; vals[10] = v1.z; vals[11] = v1.w;
            vals[12] = v1.p; vals[13] = v1.q; vals[14] = v1.r; vals[15] = v1.s;
        } else {
#pragma unroll
            for (int k = 0; k < QK_NVFP4_SUB; ++k) {
                const int64_t i00 = i0_base + k;
                vals[k] = i00 < ne00 ? ggml_cuda_cast<float>(x_row[i00]) : 0.0f;
            }
        }

        uint32_t q0;
        uint32_t q1;
        const uint8_t fp8_code = quantize_nvfp4_subblock(vals, row_scale, q0, q1);

        if constexpr (blockscaled) {
            static_assert(!scatter);
            uint32_t * qs = (uint32_t *) vy + 2 * (blockIdx.x * n_subblocks + isb);
            qs[0] = q0;
            qs[1] = q1;
            uint8_t * scales = (uint8_t *) vy + GGML_PAD(ne1 * (ne0 / 2), 128);
            scales[ggml_cuda_cutlass_blockscaled_scale_offset(blockIdx.x, isb, n_subblocks)] = fp8_code;
        } else if constexpr (scatter) {
#pragma unroll
            for (int slot = 0; slot < n_expert_used; ++slot) {
                const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
                block_fp4_mmq * yb = y + (k_block * ne1 + i);
                uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
                yqs[2 * sub + 0] = q0;
                yqs[2 * sub + 1] = q1;
                reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
            }
        } else {
            const int64_t blocks_per_col = (ne0 + QK_FP4_MMQ - 1) / QK_FP4_MMQ;
            block_fp4_mmq * yb = y + (blockIdx.y * (blocks_per_col * ne1) + k_block * ne1 + blockIdx.x);
            uint32_t * yqs = reinterpret_cast<uint32_t *>(yb->qs);
            yqs[2 * sub + 0] = q0;
            yqs[2 * sub + 1] = q1;
            reinterpret_cast<uint8_t *>(yb->d4)[sub] = fp8_code;
        }
    }
#else
    GGML_UNUSED_VARS(x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, n_expert_used);
    NO_DEVICE_CODE; // This is for Blackwell NVFP4 activations only.
#endif // defined(BLACKWELL_MMA_AVAILABLE)

}

// quantize values in the format mxfp4 is stored which is interleaved nibbles
// i.e. a block a0-a31 is represented as a0a16,a1a17 ...a15a31
// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, bool scatter>
static __global__ void quantize_mmq_mxfp4(const src_t * __restrict__ x,
                                          const int32_t * __restrict__ ids,
                                          void * __restrict__ vy,
                                          const int64_t ne00,
                                          const int64_t s01,
                                          const int64_t s02,
                                          const int64_t s03,
                                          const int64_t ne0,
                                          const int     ne1,
                                          const int     ne2,
                                          const int     n_expert_used) {
    constexpr int vals_per_scale = 32;
    constexpr int vals_per_warp  = 2 * vals_per_scale;  // Each warp processes 2 blocks of 32 = 64 values

    const int warp_id = threadIdx.y;
    const int lane_id_32 = threadIdx.x;

    const int nwarps = blockDim.y;

    const int64_t warp_start_offset = (blockIdx.y * nwarps + warp_id) * vals_per_warp;

    if (warp_start_offset >= ne0) {
        return;
    }

    const int64_t block_fp4_mmq_size = QK_FP4_MMQ;
    const int64_t k_block            = warp_start_offset / block_fp4_mmq_size;
    const int64_t quad_idx_in_block  = (warp_start_offset % block_fp4_mmq_size) / vals_per_warp;

    const int group_id = lane_id_32 / 4;
    const int lane_in_group = lane_id_32 % 4;
    const int base = group_id * 2;

    ggml_cuda_pdl_sync();
    int64_t base_pos;
    if constexpr (scatter) {
        base_pos = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_pos = i3 * s03 + i2 * s02 + i01 * s01;
    }

    uint8_t scales[2];
    char2   packed[2];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int64_t i0 = warp_start_offset + b * vals_per_scale + lane_id_32;
        const float xi = (i0 < ne00) ? ggml_cuda_cast<float>(x[base_pos + i0]) : 0.0f;

        float amax = fabsf(xi);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, WARP_SIZE));
        }

        const uint8_t e = compute_e8m0_scale(amax);
        scales[b] = e;
        const float inv_s = (amax == 0.0f) ? 0.0f : __frcp_rn(ggml_cuda_e8m0_to_fp32(e));

#if CUDART_VERSION >= 12080
        const float scaled_val = xi * inv_s;

        const float val0 = ggml_cuda_shfl(scaled_val, base, WARP_SIZE);
        const float val1 = ggml_cuda_shfl(scaled_val, base + 16, WARP_SIZE);
        const float val2 = ggml_cuda_shfl(scaled_val, base + 1, WARP_SIZE);
        const float val3 = ggml_cuda_shfl(scaled_val, base + 17, WARP_SIZE);

        __nv_fp4x4_e2m1 fp4_packed(make_float4(val0, val1, val2, val3));
        packed[b] = *(char2 *) &fp4_packed;
#else
        // Fallback: manual FP4 conversion using LUT
        const uint8_t q_val = ggml_cuda_float_to_fp4_e2m1(xi, inv_s);

        const uint8_t q_lo_0 = ggml_cuda_shfl(q_val, base,      WARP_SIZE);
        const uint8_t q_lo_1 = ggml_cuda_shfl(q_val, base + 1,  WARP_SIZE);
        const uint8_t q_hi_0 = ggml_cuda_shfl(q_val, base + 16, WARP_SIZE);
        const uint8_t q_hi_1 = ggml_cuda_shfl(q_val, base + 17, WARP_SIZE);

        char2 q;
        q.x = (q_hi_0 << 4) | q_lo_0;
        q.y = (q_hi_1 << 4) | q_lo_1;
        packed[b] = q;
#endif // CUDART_VERSION >= 12080
    }

    block_fp4_mmq * y = (block_fp4_mmq *) vy;
    if constexpr (scatter) {
#pragma unroll
        for (int slot = 0; slot < n_expert_used; ++slot) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            block_fp4_mmq * yb = y + (k_block * ne1 + i);
            char2 * yqs2 = (char2 *) yb->qs;
            if (lane_in_group == 0) {
                yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
                yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
            }
            if (lane_id_32 == 0) {
                yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
            }
        }
    } else {
        const int64_t ib0 = blockIdx.z * ((int64_t) ne1 * (ne0 / block_fp4_mmq_size));
        block_fp4_mmq * yb = y + (ib0 + k_block * ne1 + blockIdx.x);
        char2 * yqs2 = (char2 *) yb->qs;
        if (lane_in_group == 0) {
            yqs2[quad_idx_in_block * 16 + 0 * 8 + group_id] = packed[0];
            yqs2[quad_idx_in_block * 16 + 1 * 8 + group_id] = packed[1];
        }
        if (lane_id_32 == 0) {
            yb->d4[quad_idx_in_block] = (scales[1] << 8) | scales[0];
        }
    }
    GGML_UNUSED(n_expert_used);
}

// scatter: grid over tokens, quantize once, write to all the token's compact rows
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool scatter>
static __global__ void quantize_mmq_q8_1(
        const src_t * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const int n_expert_used) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i00 = i0;
    ggml_cuda_pdl_sync();

    int64_t base_idx;
    if constexpr (scatter) {
        base_idx = (int64_t) blockIdx.x * s02; // one physical row per token
    } else {
        const int64_t i2  = blockIdx.z % ne2;
        const int64_t i3  = blockIdx.z / ne2;
        const int64_t i01 = ids ? ids[blockIdx.x] : blockIdx.x;
        base_idx = i3*s03 + i2*s02 + i01*s01;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t k_block = i0 / QK8_1_MMQ; // column block in the channel
    const int64_t iqs     = i0 % QK8_1_MMQ; // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? quantize_load4(x, (base_idx + i00)/4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = 1.0f / d_inv;

    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }

        sum = d * float(sum_q);
    }

    // write the block once (normal) or to each of the token's compact rows (scatter)
    const int nwrite = scatter ? n_expert_used : 1;
#pragma unroll
    for (int slot = 0; slot < nwrite; ++slot) {
        int64_t ib;
        if constexpr (scatter) {
            const int64_t i = ids[(int64_t) blockIdx.x * n_expert_used + slot];
            ib = k_block*ne1 + i;
        } else {
            const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
            ib = ib0 + k_block*ne1 + blockIdx.x;
        }

        // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
        char4 * yqs4 = (char4 *) y[ib].qs;
        yqs4[iqs/4] = q;

        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                y[ib].d2s6[2 + iqs/16] = sum;
                if (iqs % 64 == 0) {
                    y[ib].d2s6[iqs/64] = d;
                }
            }
        } else if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                y[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                y[ib].d4[iqs/32]  = d;
            }
        }
    }
    GGML_UNUSED(n_expert_used);
}

// calls launch with x as const float * or const nv_bfloat16 *, the src1 types that the quantize kernels read
template <typename F>
static void quantize_launch_typed(const void * x, const ggml_type type_src1, const F & launch) {
    if (type_src1 == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) x);
    } else {
        GGML_ASSERT(type_src1 == GGML_TYPE_F32);
        launch((const float *) x);
    }
}

template <typename src_t>
static void quantize_row_q8_1_cuda(
        const src_t * x, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const uint3 ne2_fastdiv = init_fastdiv_values(ne2);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    ggml_cuda_kernel_launch(quantize_q8_1<src_t>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
}

void quantize_row_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_row_q8_1_cuda(x_t, vy, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

template <typename src_t>
static void quantize_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D2S6, false>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_q8_1_cuda(x_t, ids, vy, type_src0, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg of the unit, see quantize.cuh for the layouts.
template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    if constexpr (wmma) {
        ((int *) yg)[(s*MMQ_FEW_WMMA_NCOLS + g)*8 + k/4] = *(const int *) &q;
        if (k == 0) {
            int * ds = (int *) (yg + 8*MMQ_FEW_WMMA_NCOLS*2) + (s*2 + g % 2)*8 + g/2;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                *(float *) ds = d;
            } else {
                *(half2 *) ds = make_half2(d, sum);
            }
        }
        return;
    }

    ((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4))[2*(s % 2) + k/16] = *(const int *) &q;
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// Each thread quantizes 4 values of one column, see quantize.cuh for the layouts.
// nvfp4_order: the 4 values of a thread are 2m, 2m + 8, 2m + 1, 2m + 9 of 16 values, the values of 2 bytes of block_nvfp4.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool wmma, bool nvfp4_order>
static __global__ void quantize_mmq_few_q8_1(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne00) {
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    static_assert(!(wmma && nvfp4_order), "the WMMA layout has no nvfp4 order");
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        if constexpr (nvfp4_order) {
            const int64_t i16 = i0 - i0 % 16 + 2*((i0 % 16)/4);
            const float2  lo  = quantize_load2(xc + i16);
            const float2  hi  = quantize_load2(xc + i16 + 8);
            xi = make_float4(lo.x, hi.x, lo.y, hi.y);
        } else {
            xi = quantize_load4(xc + i0, 0);
        }
    }

    if constexpr (wmma) {
        const int m = blockIdx.x % MMQ_FEW_WMMA_NCOLS; // column in group
        int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_WMMA_NCOLS) + blockIdx.x/MMQ_FEW_WMMA_NCOLS)*MMQ_FEW_WMMA_Q8_1_INT4;
        quantize_mmq_few_store<ds_layout, true>(xi, yg, i0 % QK_K, m);
        return;
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, g);
}

// MUL_MAT_ID: block x is the (token, slot) entry, ids are as in mm_ids_helper. Each block finds the pair of its entry in shared memory, block (0, 0) also writes all pairs.
// A skipped slot has no pair, its dst row is zeroed here.
// Entry rank r = number of earlier tokens with the same expert, pair = first pair of the expert + r/MMQ_FEW_NCOLS, column = r % MMQ_FEW_NCOLS.
template <typename src_t, mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_few_id_q8_1(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const int n_expert_used, const int64_t si1, const int npairs_max,
        float * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    // per expert: bit t set if token t uses it and the index of its first pair; then the total number of pairs
    extern __shared__ unsigned int data_mmq_few_id[];
    unsigned int * tokens = data_mmq_few_id;
    int          * pair0  = (int *) (tokens + n_experts);
    int          & npairs = pair0[n_experts];

    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    ggml_cuda_pdl_sync();

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const int e = ids[(i / n_expert_used)*si1 + i % n_expert_used];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        tokens[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
        const int e = expert_of(i);
        if (e >= 0) {
            atomicOr(&tokens[e], 1u << (i / n_expert_used));
        }
    }
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        const int per_lane = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
        const int e0       = min(int(threadIdx.x)*per_lane, n_experts);
        const int e1       = min(e0 + per_lane, n_experts);
        int n = 0;
        for (int e = e0; e < e1; ++e) {
            n += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        int p = warp_prefix_inclusive_sum<int>(n) - n;
        for (int e = e0; e < e1; ++e) {
            pair0[e] = p;
            p += (__popc(tokens[e]) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
        }
        if (threadIdx.x == WARP_SIZE - 1) {
            npairs = p;
        }
    }
    __syncthreads();

    auto rank = [&](const int i, const int e) {
        return __popc(tokens[e] & ((1u << (i / n_expert_used)) - 1u));
    };

    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < nentries; i += blockDim.x) {
            const int e = expert_of(i);
            if (e < 0) {
                continue;
            }
            const int r = rank(i, e);
            int * pair = pairs + (pair0[e] + r/MMQ_FEW_NCOLS)*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = i;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(__popc(tokens[e]) - r, MMQ_FEW_NCOLS);
            }
        }
        for (int p = npairs + threadIdx.x; p < npairs_max; p += blockDim.x) {
            pairs[p*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    const int     e  = expert_of(blockIdx.x);
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    const int     it = blockIdx.x / n_expert_used;
    const int     is = blockIdx.x % n_expert_used;
    if (e < 0 && blockIdx.y == 0) {
        float * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = 0.0f;
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    const float4 xi = quantize_load4(x + it*s12 + (is % ne11)*s11 + i0, 0);

    const int r = rank(blockIdx.x, e);
    int4 * yg = vy + (int64_t(pair0[e] + r/MMQ_FEW_NCOLS)*(ne00/QK_K) + i0/QK_K)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
}

template <bool wmma, typename src_t>
static void quantize_mmq_few_q8_1_launch(
        const src_t * x, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);
    GGML_ASSERT(!nvfp4_order || (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 && !wmma));

    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, wmma ? MMQ_FEW_WMMA_NCOLS : MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if constexpr (!wmma) {
        if (nvfp4_order) {
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false, true>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            return;
        }
    }
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, wmma, false>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, wmma, false>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Each thread quantizes one sub-block of 16 values like quantize_mmq_nvfp4, columns beyond ne1 are zero.
// A CUDA block takes a chunk of the sub-blocks of one column, so each CUDA block first reads the whole column for the column scale.
template <typename src_t>
static __global__ void quantize_mmq_few_nvfp4(
        const src_t * x_ptr, void * vy_ptr, float * y_scale_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x       = x_ptr;
    int         * GGML_CUDA_RESTRICT vy      = (int *) vy_ptr;
    float       * GGML_CUDA_RESTRICT y_scale = y_scale_ptr;

    const int     col = blockIdx.x;
    const int64_t i2  = blockIdx.z % ne2;
    const int64_t i3  = blockIdx.z / ne2;
    const src_t * x_row = x + i3*s03 + i2*s02 + int64_t(col)*s01;

    ggml_cuda_pdl_sync();

    float amax = 0.0f;
    if (col < ne1) {
        for (int64_t i0 = 4*threadIdx.x; i0 < ne00; i0 += 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) {
            const float4 v = quantize_load4(x_row + i0, 0);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    __shared__ float amax_warp[CUDA_QUANTIZE_BLOCK_SIZE_MMQ/WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, CUDA_QUANTIZE_BLOCK_SIZE_MMQ>(amax, amax_warp);

    const float col_scale = amax / (6.0f * 448.0f);
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        y_scale[blockIdx.z*gridDim.x + col] = col_scale;
    }

    const int64_t isb = int64_t(blockIdx.y)*CUDA_QUANTIZE_BLOCK_SIZE_MMQ + threadIdx.x;
    if (isb >= ne00/QK_NVFP4_SUB) {
        return;
    }

    float vals[QK_NVFP4_SUB] = {0.0f};
    if (col < ne1) {
#pragma unroll
        for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
            const float4 v = quantize_load4(x_row + isb*QK_NVFP4_SUB + k, 0);
            vals[k + 0] = v.x;
            vals[k + 1] = v.y;
            vals[k + 2] = v.z;
            vals[k + 3] = v.w;
        }
    }

    uint32_t q[2];
    const uint8_t code = quantize_nvfp4_subblock(vals, col_scale, q[0], q[1]);

    const int64_t kb  = isb / (QK_NVFP4/QK_NVFP4_SUB); // block of 64 values
    const int     sub = isb % (QK_NVFP4/QK_NVFP4_SUB);
    const int     ib  = kb % (QK_K/QK_NVFP4);           // block in the unit of 256 values
    const int     g   = col % MMQ_FEW_NCOLS;
    int * yg = vy + 4*(((blockIdx.z*(ne00/QK_K) + kb/(QK_K/QK_NVFP4))*(gridDim.x/MMQ_FEW_NCOLS) + col/MMQ_FEW_NCOLS)*MMQ_FEW_FP4_INT4);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = 2*sub + h; // int of the block
        yg[4*((ib/2)*WARP_SIZE + 4*g + i % 4) + 2*(ib % 2) + i/4] = q[h];
    }
    ((uint8_t *) (yg + 4*(2*WARP_SIZE + g) + ib))[sub] = code;
#else
    GGML_UNUSED_VARS(x_ptr, vy_ptr, y_scale_ptr, ne00, s01, s02, s03, ne1, ne2);
    NO_DEVICE_CODE;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

void quantize_mmq_few_nvfp4_cuda(
        const void * x, const ggml_type type_src1, void * vy, float * y_scale, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t nsub = ne00 / QK_NVFP4_SUB;
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), (nsub + CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / CUDA_QUANTIZE_BLOCK_SIZE_MMQ, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        using src_t = std::remove_cv_t<std::remove_pointer_t<decltype(x_t)>>;
        ggml_cuda_kernel_launch(quantize_mmq_few_nvfp4<src_t>, launch_params, x_t, vy, y_scale, ne00, s01, s02, s03, (int) ne1, (int) ne2);
    });
}

// A warp converts one unit of 256 values of one column, each thread 8 values. Columns beyond ne1 are zero.
// The scale is a power of 2, so the FP16 values are the src1 values rounded to 11 bits, without overflow.
template <typename src_t>
static __global__ void quantize_mmq_few_f16(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*8;

    if (i0 >= ne00) { // ne00 % QK_K == 0, so all threads of a warp return
        return;
    }
    ggml_cuda_pdl_sync();

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        lo = quantize_load4(xc + i0, 0);
        hi = quantize_load4(xc + i0, 1);
    }

    float amax = fmaxf(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))),
                       fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
    amax = warp_reduce_max<WARP_SIZE>(amax);

    // amax/d in [2^14, 2^15) for amax in [2^-110, 2^128), e is the exponent of amax
    const int   e     = min(max((__float_as_int(amax) >> 23) - 127, -110), 127);
    const float d_inv = amax > 0.0f ? __int_as_float((127 + 14 - e) << 23) : 0.0f;
    const float d     = amax > 0.0f ? __int_as_float((127 - 14 + e) << 23) : 0.0f;

    __align__(16) half2 h[4];
    h[0] = __floats2half2_rn(lo.x*d_inv, lo.y*d_inv);
    h[1] = __floats2half2_rn(lo.z*d_inv, lo.w*d_inv);
    h[2] = __floats2half2_rn(hi.x*d_inv, hi.y*d_inv);
    h[3] = __floats2half2_rn(hi.z*d_inv, hi.w*d_inv);

    const int g  = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    const int iv = threadIdx.x % WARP_SIZE;    // the values [8iv, 8iv + 8) of the unit
    const int b  = iv / 8;                     // block of 64 values
    const int t  = (iv % 8) / 2;
    const int q  = iv % 2;
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_F16_INT4;
    yg[(2*b + q)*WARP_SIZE + 4*g + t] = *(const int4 *) h;
    if (iv == 0) {
        ((float *) (yg + 8*WARP_SIZE))[g] = d;
    }
}

void quantize_mmq_few_f16_cuda(
        const void * x, const ggml_type type_src1, void * vy, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    const int64_t block_num_y = (ne00 + 8*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (8*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        using src_t = std::remove_cv_t<std::remove_pointer_t<decltype(x_t)>>;
        ggml_cuda_kernel_launch(quantize_mmq_few_f16<src_t>, launch_params, x_t, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
    });
}

void quantize_mmq_few_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_q8_1_launch<false>(x_t, vy, ds_layout, nvfp4_order, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

void quantize_mmq_few_wmma_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_q8_1_launch<true>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

template <typename src_t>
static void quantize_mmq_few_id_q8_1_cuda(
        const src_t * x, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        float * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);
    GGML_ASSERT(n_tokens <= 32); // one bit per token

    const int64_t block_num_y   = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const size_t  nbytes_shared = (2*n_experts + 1)*sizeof(int);
    GGML_ASSERT(nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
    const dim3 num_blocks(n_tokens*n_expert_used, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_id_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_mmq_few_id_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        float * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_few_id_q8_1_cuda(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens, si1, npairs_max,
            dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
    });
}

// scatter=true reuses the quant kernel: grid over tokens, ids = inverse map (token slot -> compact row)
template <typename src_t>
static void quantize_scatter_mmq_q8_1_cuda(
        const src_t * x, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);

    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(n_tokens, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D2S6, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void quantize_scatter_mmq_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids_src1_inv, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_scatter_mmq_q8_1_cuda(x_t, ids_src1_inv, vy, type_src0, ne00, stride_token, ne0, n_tokens, nrows_dst, n_expert_used, stream);
    });
}

// scatter=true reuses the quant kernels: grid over tokens, ids = inverse map (token slot -> compact row)
template <typename src_t>
static void quantize_scatter_mmq_fp4_cuda(
        const src_t * x, const int32_t * ids_src1_inv, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    GGML_ASSERT(ne0 > 0);
    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        const dim3 num_blocks(n_tokens, 1, 1);
        if (use_aligned_float8) {
            quantize_mmq_nvfp4<src_t, true, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
        } else {
            quantize_mmq_nvfp4<src_t, true, false><<<num_blocks, block_size, 0, stream>>>(
                x, ids_src1_inv, vy, scale, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/nrows_dst, /*ne2=*/1, n_expert_used);
        }
    } else {
        GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4);
        constexpr int nwarps = 8;
        constexpr int vals_per_block = nwarps * 2 * QK_MXFP4;
        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3 block_size(WARP_SIZE, nwarps, 1);
        const dim3 num_blocks(n_tokens, block_num_y, 1);
        quantize_mmq_mxfp4<src_t, true><<<num_blocks, block_size, 0, stream>>>(
            x, ids_src1_inv, vy, ne00, /*s01=*/0, /*s02=*/stride_token, /*s03=*/0, ne0, /*ne1=*/(int) nrows_dst, /*ne2=*/1, n_expert_used);
    }
}

void quantize_scatter_mmq_fp4_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids_src1_inv, void * vy, float * scale, const ggml_type type_src0,
        const bool use_aligned_float8, const int64_t ne00, const int64_t stride_token, const int64_t ne0,
        const int64_t n_tokens, const int64_t nrows_dst, const int n_expert_used, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_scatter_mmq_fp4_cuda(x_t, ids_src1_inv, vy, scale, type_src0, use_aligned_float8, ne00, stride_token, ne0,
            n_tokens, nrows_dst, n_expert_used, stream);
    });
}

template <typename src_t>
static void quantize_mmq_fp4_cuda(
        const src_t * x, const int32_t * ids, void * vy, float * scale, const ggml_type type_src0, const bool use_aligned_float8,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(type_src0 == GGML_TYPE_MXFP4 || type_src0 == GGML_TYPE_NVFP4);
    GGML_ASSERT(ne0 > 0);

    if (type_src0 == GGML_TYPE_NVFP4) {
        GGML_ASSERT(scale);
        GGML_ASSERT(ne00 % QK_NVFP4 == 0);
        const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        const dim3 num_blocks(ne1, ne2 * ne3, 1);
        if (use_aligned_float8) {
            quantize_mmq_nvfp4<src_t, false, true><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        } else {
            quantize_mmq_nvfp4<src_t, false, false><<<num_blocks, block_size, 0, stream>>>(
                x, ids, vy, scale, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
        }
    } else {
        GGML_ASSERT(ne0 % (2 * QK_MXFP4) == 0);

        constexpr int nwarps = 8;
        constexpr int vals_per_warp  = 2 * QK_MXFP4;
        constexpr int vals_per_block = nwarps * vals_per_warp;

        const int64_t block_num_y = (ne0 + vals_per_block - 1) / vals_per_block;
        const dim3    num_blocks(ne1, block_num_y, ne2 * ne3);
        const dim3    block_size(WARP_SIZE, nwarps, 1);

        quantize_mmq_mxfp4<src_t, false><<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, /*n_expert_used=*/0);
    }
}

void quantize_mmq_fp4_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, float * scale, const ggml_type type_src0,
        const bool use_aligned_float8, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        quantize_mmq_fp4_cuda(x_t, ids, vy, scale, type_src0, use_aligned_float8, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
    });
}

#ifdef GGML_CUDA_CUTLASS
void quantize_cutlass_nvfp4_cuda(const ggml_tensor * src, void * dst, float * row_scale, int64_t k_padded, cudaStream_t stream) {
    const int64_t k = src->ne[0];
    const int64_t rows = src->ne[1];
    quantize_launch_typed(src->data, src->type, [&](auto * x) {
        using src_t = std::remove_cv_t<std::remove_pointer_t<decltype(x)>>;
        const dim3 grid(rows, 1, 1);
        const dim3 block(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
        if (ggml_cuda_is_aligned(src, 32)) {
            quantize_mmq_nvfp4<src_t, false, true, true><<<grid, block, 0, stream>>>(
                x, nullptr, dst, row_scale, k, k, 0, 0, k_padded, rows, 1, 0);
        } else {
            quantize_mmq_nvfp4<src_t, false, false, true><<<grid, block, 0, stream>>>(
                x, nullptr, dst, row_scale, k, k, 0, 0, k_padded, rows, 1, 0);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

struct moe_projection_params {
    const float * scale;
    const float * bias;
    int channels;
    int scale_stride;

    __device__ float apply(float value, int e, int col) const {
        if (scale) {
            value *= scale[e * scale_stride + (scale_stride > 1 ? col : 0)];
        }
        if (bias) {
            value += bias[e * channels + col];
        }
        return value;
    }
};

static moe_projection_params moe_params(const ggml_cuda_moe_projection & proj) {
    const ggml_tensor * scale = ggml_get_src_scale(proj.mm, 0);
    const int n = proj.mm->ne[0];
    return {
        scale ? (const float *) scale->data : nullptr,
        proj.bias ? (const float *) proj.bias->data : nullptr,
        n, !scale || ggml_is_scalar(scale) ? 0 : ggml_is_vector(scale) ? 1 : n,
    };
}

static constexpr int moe_threads = 128;

#if defined(BLACKWELL_MMA_AVAILABLE)
template <bool mx, typename T>
static __device__ void quantize_moe_row(const T * x, int k, ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes,
        int start, int end, int step, float amax) {
    constexpr int group = mx ? QK_MXFP4 : QK_NVFP4_SUB;
    const int blocks = dst.k / group;
    float row_scale = 1.0f;
    if constexpr (!mx) {
        __shared__ float maxima[moe_threads / WARP_SIZE];
        row_scale = block_reduce<block_reduce_method::MAX, moe_threads>(amax, maxima) / (6.0f * 448.0f);
    }

    for (int b = threadIdx.x; b < blocks; b += moe_threads) {
        float vals[group];
#pragma unroll
        for (int i = 0; i < group; ++i) {
            vals[i] = b * group < k ? ggml_cuda_cast<float>(x[b * group + i]) : 0.0f;
        }

        uint8_t code;
        uint32_t q[mx ? 8 : 2];
        if constexpr (mx) {
            float max_val = 0.0f;
#pragma unroll
            for (int i = 0; i < group; ++i) {
                max_val = fmaxf(max_val, fabsf(vals[i]));
            }
            const int exponent = max_val > 0.0f ? __float2int_ru(log2f(max_val / 448.0f)) : 0;
            code = max(1, min(254, exponent + 127));
            const float inv = 1.0f / ggml_cuda_e8m0_to_fp32(code);
            // GGUF stores the low and high nibbles of each byte 16 columns apart.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_fp8x4_e4m3 v(make_float4(vals[2*i] * inv, vals[16 + 2*i] * inv,
                                                    vals[2*i + 1] * inv, vals[17 + 2*i] * inv));
                q[i] = v.__x;
            }
        } else {
            code = quantize_nvfp4_subblock(vals, row_scale, q[0], q[1]);
        }

        for (int route = start; route < end; route += step) {
            const int row = routes.rows[route];
            if (row < 0) {
                continue;
            }
            const int e = routes.expert(route);
            const int64_t off = routes.scale_row(e) * blocks +
                ggml_cuda_cutlass_blockscaled_scale_offset(row - routes.bounds[e], b, blocks);
            dst.scales[off] = code;
            memcpy(dst.values + (int64_t(row) * blocks + b) * sizeof(q), q, sizeof(q));
            if (b == 0) {
                dst.row_scale[row] = row_scale;
            }
        }
    }
}
#endif

template <bool mx, typename T>
static __global__ void quantize_moe_input(const T * x, int k, int channels, ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    const int token = blockIdx.x / channels;
    const int channel = blockIdx.x % channels;
    const T * row = x + int64_t(blockIdx.x) * k;
    float amax = 0.0f;
    if constexpr (!mx) {
        for (int i = threadIdx.x; i < k; i += moe_threads) {
            amax = fmaxf(amax, fabsf(ggml_cuda_cast<float>(row[i])));
        }
    }
    quantize_moe_row<mx>(row, k, dst, routes, token * routes.slots + channel,
                         (token + 1) * routes.slots, channels, amax);
#else
    GGML_UNUSED_VARS(x, k, channels, dst, routes);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_quantize_moe_input(const ggml_tensor * x, ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes,
        bool mx, cudaStream_t stream) {
    quantize_launch_typed(x->data, x->type, [&](auto * src) {
        const int grid = x->ne[1] * x->ne[2];
        if (mx) {
            quantize_moe_input<true><<<grid, moe_threads, 0, stream>>>(src, x->ne[0], x->ne[1], dst, routes);
        } else {
            quantize_moe_input<false><<<grid, moe_threads, 0, stream>>>(src, x->ne[0], x->ne[1], dst, routes);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

struct moe_glu_params {
    moe_projection_params gate;
    moe_projection_params up;
    ggml_glu_op op;
    float alpha;
    float limit;
    int width;
};

template <bool mx>
static __global__ void quantize_moe_glu(moe_glu_params p, const float * acc, const float * row_scale,
        ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    const int route = blockIdx.x;
    const int row = routes.rows[route];
    if (row < 0) {
        return;
    }
    extern __shared__ float values[];
    const int e = routes.expert(route);
    const bool merged = p.gate.channels == 2 * p.width;
    const float * gate = acc + int64_t(row) * p.gate.channels;
    const float * up = gate + (merged ? 1 : routes.count) * int64_t(p.width);
    const float scale = row_scale[row];
    float amax = 0.0f;
    for (int col = threadIdx.x; col < p.width; col += moe_threads) {
        const float g = p.gate.apply(gate[col] * scale, e, col);
        const float u = p.up.apply(up[col] * scale, e, col + (merged ? p.width : 0));
        const float v = p.op == GGML_GLU_OP_SWIGLU_OAI ? ggml_cuda_op_swiglu_oai_single(g, u, p.alpha, p.limit) :
                                                         ggml_cuda_op_glu_single(p.op, g, u, p.limit);
        values[col] = v;
        if constexpr (!mx) {
            amax = fmaxf(amax, fabsf(v));
        }
    }
    __syncthreads();
    quantize_moe_row<mx>(values, p.width, dst, routes, route, route + 1, 1, amax);
#else
    GGML_UNUSED_VARS(p, acc, row_scale, dst, routes);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_quantize_moe_glu(const ggml_cuda_moe_ffn & ffn, const float * acc, const float * row_scale,
        ggml_cuda_moe_input dst, ggml_cuda_moe_routes routes, bool mx, cudaStream_t stream) {
    const moe_glu_params params = {
        moe_params(ffn.gate), moe_params(ffn.up.mm ? ffn.up : ffn.gate), ggml_get_glu_op(ffn.glu),
        ggml_get_op_params_f32(ffn.glu, 2), ggml_get_op_params_f32(ffn.glu, 3), int(ffn.glu->ne[0]),
    };
    const size_t shared = params.width * sizeof(float);
    if (mx) {
        quantize_moe_glu<true><<<routes.count, moe_threads, shared, stream>>>(params, acc, row_scale, dst, routes);
    } else {
        quantize_moe_glu<false><<<routes.count, moe_threads, shared, stream>>>(params, acc, row_scale, dst, routes);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool reduce>
static __global__ void moe_scatter(moe_projection_params p, const float * acc, const float * row_scale,
        ggml_cuda_moe_routes routes, const float * weights, float * dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int slots = reduce ? routes.slots : 1;
    if (i >= routes.count / slots * p.channels) {
        return;
    }
    const int col = i % p.channels;
    const int first = i / p.channels * slots;
    float sum = 0.0f;
    for (int route = first; route < first + slots; ++route) {
        const int row = routes.rows[route];
        if (row >= 0) {
            const float value = acc[row * p.channels + col] * row_scale[row];
            const float out = p.apply(value, routes.expert(route), col);
            sum += reduce ? out * weights[route] : out;
        }
    }
    dst[i] = sum;
}

void ggml_cuda_moe_scatter(const ggml_cuda_moe_projection & proj, const float * acc, const float * row_scale,
        ggml_cuda_moe_routes routes, const ggml_tensor * weights, ggml_tensor * dst, cudaStream_t stream) {
    const int grid = (ggml_nelements(dst) - 1) / moe_threads + 1;
    if (weights) {
        moe_scatter<true><<<grid, moe_threads, 0, stream>>>(moe_params(proj), acc, row_scale, routes,
                                                          (const float *) weights->data, (float *) dst->data);
    } else {
        moe_scatter<false><<<grid, moe_threads, 0, stream>>>(moe_params(proj), acc, row_scale, routes, nullptr, (float *) dst->data);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif // GGML_CUDA_CUTLASS

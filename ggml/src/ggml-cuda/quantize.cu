#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "quantize.cuh"
#include "convert.cuh"
#include <cstdint>

// HIP char4 can contain unsigned plain char. Q8_1 codes must be signed.
struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

static mmq_q8_1_ds_layout mmq_get_q8_1_ds_layout(const ggml_type type_x) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q5_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q5_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q8_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_MXFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_NVFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_PRQ2:
        case GGML_TYPE_PRQ2_G32:
        case GGML_TYPE_PRQ2_G16:
        case GGML_TYPE_PRQ1:
        case GGML_TYPE_PRQ3:
        case GGML_TYPE_PRQ3_G16:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q2_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q3_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_IQ1_S:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        default:
            GGML_ABORT("fatal error");
    }
}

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

template <bool relu_sqr>
static __device__ __forceinline__ void store_q8_1_value(block_q8_1 * y, int64_t ib, int64_t iqs, float xi) {
    if constexpr (relu_sqr) {
        const float r = fmaxf(xi, 0.0f);
        xi = r * r;
    }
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

template <typename src_t, bool relu_sqr>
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
    float xi = i0 < ne00 ? ggml_cuda_cast<float>(x[i03*s03 + i02*s02 + i01*s01 + i00]) : 0.0f;
    store_q8_1_value<relu_sqr>(y, ib, iqs, xi);
}

// Stable two-pass radix order for one 8-token verifier block. The packed low byte
// retains the original token and rank for MMVQ output and negative expert IDs.
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void order_prq_routes(const int32_t * ids, uint32_t stride, int32_t * order) {
    constexpr unsigned nwarps = CUDA_QUANTIZE_BLOCK_SIZE/WARP_SIZE;
    __shared__ unsigned counts[nwarps][WARP_SIZE];
    __shared__ unsigned keys[CUDA_QUANTIZE_BLOCK_SIZE];
    const unsigned i = threadIdx.x, lane = i % WARP_SIZE, warp = i / WARP_SIZE;
    unsigned key = UINT32_MAX;
    if (i < PRQ_ROUTE_TOKENS*PRQ_ROUTE_RANKS) {
        const unsigned token = i/PRQ_ROUTE_RANKS, rank = i%PRQ_ROUTE_RANKS;
        const int32_t id = ids[token*stride + rank];
        key = ((id < 0 ? PRQ_ROUTE_SKIP : uint32_t(id)) << 8) | (token << 5) | rank;
    }
#pragma unroll
    for (int shift = 8; shift <= 13; shift += 5) {
        const unsigned bin = (key >> shift) & 31;
        counts[warp][lane] = 0;
        __syncwarp();
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(~0u, bin);
#else
        // CUDA toolkits can JIT an older PTX image on GB10.
        unsigned peers = ~0u;
#pragma unroll
        for (int bit = 0; bit < 5; ++bit) {
            const bool set = (bin & (1u << bit)) != 0;
            const unsigned mask = __ballot_sync(~0u, set);
            peers &= set ? mask : ~mask;
        }
#endif
        if (int(lane) == __ffs(peers) - 1) {
            counts[warp][bin] = __popc(peers);
        }
        __syncthreads();
        unsigned prior = 0, total = 0;
#pragma unroll
        for (unsigned w = 0; w < nwarps; ++w) {
            const unsigned n = counts[w][lane];
            total += n;
            prior += w < warp ? n : 0;
        }
        unsigned end = total;
#pragma unroll
        for (unsigned step = 1; step < WARP_SIZE; step *= 2) {
            const unsigned value = __shfl_up_sync(~0u, end, step);
            if (lane >= step) {
                end += value;
            }
        }
        const unsigned base = __shfl_sync(~0u, end - total + prior, bin);
        keys[base + __popc(peers & ((1u << lane) - 1))] = key;
        __syncthreads();
        key = keys[i];
        __syncthreads();
    }
    if (i < PRQ_ROUTE_TOKENS*PRQ_ROUTE_RANKS) {
        order[i] = key;
    }
}
#endif

template <bool relu_sqr>
static __global__ void quantize_q8_1_prq_ordered(const float * x, block_q8_1 * y, const int32_t * ids,
        uint32_t ids_stride, int32_t * order, uint32_t k, uint32_t padded_k) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    if (blockIdx.x == 0) {
        order_prq_routes(ids, ids_stride, order);
    }
    const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
    const uint32_t col = i % padded_k;
    const float val = col < k ? x[(i/padded_k)*k + col] : 0.0f;
    store_q8_1_value<relu_sqr>(y, i/QK8_1, i%QK8_1, val);
#endif
}

void quantize_row_q8_1_prq_ordered_cuda(const float * x, void * q8, const int32_t * ids, uint32_t ids_stride,
                                       int32_t * order, uint32_t k, uint32_t padded_k, bool relu_sqr, cudaStream_t stream) {
    const dim3 blocks(PRQ_ROUTE_TOKENS*PRQ_ROUTE_RANKS*padded_k/CUDA_QUANTIZE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params params(blocks, dim3(CUDA_QUANTIZE_BLOCK_SIZE), 0, stream);
    auto kernel = relu_sqr ? quantize_q8_1_prq_ordered<true> : quantize_q8_1_prq_ordered<false>;
    ggml_cuda_kernel_launch(kernel, params, x, (block_q8_1 *) q8, ids, ids_stride, order, k, padded_k);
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
template <typename src_t, bool scatter, bool use_aligned_float8>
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

        if constexpr (scatter) {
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

    constexpr int vals_per_scale = 32;
    constexpr int vals_per_sum   = 32;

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
    mmq_i8x4 q;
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
        ggml_cuda_memcpy_1<4>(y[ib].qs + iqs, &q);

        if (iqs % 32 == 0) {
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

template <bool relu_sqr = false, typename src_t>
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
    ggml_cuda_kernel_launch(quantize_q8_1<src_t, relu_sqr>, launch_params, x, vy, ne00, s01, s02, s03, ne0, ne1, ne2_fastdiv);
}

void quantize_row_q8_1_relu_sqr_cuda(const float * x, void * vy, int64_t ncols, int64_t ncols_padded,
                                     int64_t n_expert_used, int64_t n_tokens, cudaStream_t stream) {
    quantize_row_q8_1_cuda<true>(x, vy, ncols, ncols, ncols*n_expert_used, ncols*n_expert_used*n_tokens,
                                 ncols_padded, n_expert_used, n_tokens, 1, stream);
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
template <mmq_q8_1_ds_layout ds_layout, bool hip, int order = 0>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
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

    if constexpr (hip) {
        constexpr bool q6_K = order & MMQ_FEW_HIP_ORDER_Q6_K;
#if defined(AMD_MFMA_AVAILABLE)
        constexpr bool narrow = order & MMQ_FEW_HIP_ORDER_NARROW;
        const int sl = q6_K ? 2*(s/4) + s % 2 : s/2;   // lane group
        const int c  = q6_K ? (s/2) % 2      : s % 2; // chain
        if constexpr (narrow) {
            const int i = k/4; // int of the chain
            ggml_cuda_memcpy_1<4>((int *) yg + (((((g/4)*2 + c)*2 + i/4)*4 + sl)*4 + g % 4)*4 + i % 4, &q);
        } else {
            const int i = 8*c + k/4; // int of the lane
            ggml_cuda_memcpy_1<4>((int *) yg + ((i/4)*64 + 16*sl + g)*4 + i % 4, &q);
        }
        const int pos = g;
#else
        const int i = k/4; // int of the sub-block
#if defined(AMD_WMMA_256B_AVAILABLE)
        GGML_UNUSED(q6_K);
        const int il  = i;
        const int pos = (g % 2)*8 + g/2; // C.x[v] of half h is the column 2v + h
#else
        // Q6_K: the ints [2h, 2h + 2) and [4 + 2h, 4 + 2h + 2) for half h, the WMMAs do not mix the halves of the sub-block with their own scales
        const int il  = q6_K ? 4*((i % 4)/2) + 2*(i/4) + i % 2 : i;
        const int pos = g;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
        ggml_cuda_memcpy_1<4>((int *) yg + (s*MMQ_FEW_HIP_NCOLS + g)*8 + il, &q);
#endif // defined(AMD_MFMA_AVAILABLE)
        if (k == 0) {
            float * ds = (float *) (yg + 8*MMQ_FEW_HIP_NCOLS*2) + s*MMQ_FEW_HIP_NCOLS + pos;
            ds[0] = d;
            ds[8*MMQ_FEW_HIP_NCOLS] = sum;
        }
        return;
    }

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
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
template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool hip, int order, bool nvfp4_order>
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
    static_assert(!(hip && nvfp4_order), "the HIP layout has no nvfp4 order");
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

    if constexpr (hip) {
        const int m = blockIdx.x % MMQ_FEW_HIP_NCOLS; // column in group
        int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_HIP_NCOLS) + blockIdx.x/MMQ_FEW_HIP_NCOLS)*MMQ_FEW_HIP_Q8_1_INT4;
        quantize_mmq_few_store<ds_layout, true, order>(xi, yg, i0 % QK_K, m);
        return;
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout, false>(xi, yg, i0 % QK_K, g);
}

// MUL_MAT_ID: block x is the (token, slot) entry, ids are as in mm_ids_helper. Each block finds the pair of its entry in shared memory, block (0, 0) also writes all pairs.
// A warp converts one unit of 256 values of one column, each thread 8 values, into the layout of MMQ_FEW_F16_INT4.
// The scale is a power of 2, so the FP16 values are the src1 values rounded to 11 bits, without overflow.
static __device__ __forceinline__ void quantize_mmq_few_f16_store(const float4 lo, const float4 hi, int4 * yg, const int g) {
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

    const int iv = threadIdx.x % WARP_SIZE; // the values [8iv, 8iv + 8) of the unit
    const int b  = iv / 8;                  // block of 64 values
    const int t  = (iv % 8) / 2;
    const int q  = iv % 2;
    yg[(2*b + q)*WARP_SIZE + 4*g + t] = *(const int4 *) h;
    if (iv == 0) {
        ((float *) (yg + 8*WARP_SIZE))[g] = d;
    }
}

// A skipped slot has no pair, its dst row is zeroed here.
// Entry rank r = number of earlier tokens with the same expert, pair = first pair of the expert + r/MMQ_FEW_NCOLS, column = r % MMQ_FEW_NCOLS.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst, bool f16 = false>
static __global__ void quantize_mmq_few_id(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const int n_expert_used, const int64_t si1, const int npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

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

    constexpr int nvals  = f16 ? 8 : 4;
    constexpr int y_int4 = f16 ? MMQ_FEW_F16_INT4 : MMQ_FEW_Q8_1_INT4;
    const int     e      = expert_of(blockIdx.x);
    const int64_t i0     = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*nvals;
    const int     it     = blockIdx.x / n_expert_used;
    const int     is     = blockIdx.x % n_expert_used;
    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    const src_t * xc = x + it*s12 + (is % ne11)*s11 + i0;

    const int r = rank(blockIdx.x, e);
    int4 * yg = vy + (int64_t(pair0[e] + r/MMQ_FEW_NCOLS)*(ne00/QK_K) + i0/QK_K)*y_int4;
    if constexpr (f16) {
        quantize_mmq_few_f16_store(quantize_load4(xc, 0), quantize_load4(xc, 1), yg, r % MMQ_FEW_NCOLS);
    } else {
        quantize_mmq_few_store<ds_layout, false>(quantize_load4(xc, 0), yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
    }
}

// MUL_MAT_ID with the layout of quantize_mmq_few_id, but the rank r of an entry is the number of earlier entries with the same expert, so repeated ids in a token are allowed.
// Each block counts the entries per expert in a hash table in shared memory, its size does not depend on n_experts. Block (x, 0) writes the pair data of entry x.
template <typename src_t, mmq_q8_1_ds_layout ds_layout, ggml_type type_dst, bool f16 = false>
static __global__ void quantize_mmq_few_id_hash(
        const src_t * x_ptr, const int32_t * ids, void * vy_ptr, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int ne11, const int n_experts, const uint3 n_expert_used, const int64_t si1, const int npairs_max, const int table_bits,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int nwarps = CUDA_QUANTIZE_BLOCK_SIZE_MMQ / WARP_SIZE;
    constexpr int nload  = 2;
    extern __shared__ unsigned int table[]; // (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | number of entries, 0 for an empty slot
    __shared__ int2 partial[nwarps];

    ggml_cuda_pdl_lc();
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    ggml_cuda_pdl_sync();

    const int nentries = gridDim.x;
    auto expert_of = [&](const int i) {
        const uint2 ts = fast_div_modulo(i, n_expert_used); // token, slot
        const int   e  = ids[ts.x*si1 + ts.y];
        return e >= 0 && e < n_experts ? e : -1; // other ids skip the slot
    };

    constexpr int nvals  = f16 ? 8 : 4;
    constexpr int y_int4 = f16 ? MMQ_FEW_F16_INT4 : MMQ_FEW_Q8_1_INT4;
    const int     e      = expert_of(blockIdx.x);
    const int64_t i0     = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*nvals;
    const uint2   ts     = fast_div_modulo(blockIdx.x, n_expert_used);
    const int     it     = ts.x;
    const int     is     = ts.y;
    const src_t * xc     = x + it*s12 + (is % ne11)*s11 + i0;
    const float4  lo     = e >= 0 && i0 < ne00 ? quantize_load4(xc, 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] float4 hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (f16) {
        if (e >= 0 && i0 < ne00) {
            hi = quantize_load4(xc, 1);
        }
    }

    // the experts of the first entries are loaded before the table is cleared
    int ej[nload];
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        const int j = k*blockDim.x + threadIdx.x;
        ej[k] = j < nentries ? expert_of(j) : -1;
    }

    const int table_size = 1 << table_bits;
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        table[s] = 0;
    }
    __syncthreads();

    int rank_count = 0; // entries of expert e: earlier ones in the low 16 bits, all in the high 16 bits
    auto insert = [&](const int j, const int ex) {
        if (ex < 0) {
            return;
        }
        rank_count += ex == e ? (1 << 16) + (j < (int) blockIdx.x) : 0;

        const unsigned int key = unsigned(ex + 1) << MMQ_FEW_ID_KEY_SHIFT;
        unsigned int s = (unsigned(ex)*2654435761u) >> (32 - table_bits); // multiplicative hash, then linear probing
        while (true) {
            const unsigned int old = atomicCAS(&table[s], 0u, key | 1u);
            if (old == 0u) {
                break;
            }
            if ((old & ~MMQ_FEW_ID_COUNT_MASK) == key) {
                atomicAdd(&table[s], 1u);
                break;
            }
            s = (s + 1) & (table_size - 1);
        }
    };
#pragma unroll
    for (int k = 0; k < nload; ++k) {
        insert(k*blockDim.x + threadIdx.x, ej[k]);
    }
    for (int j = nload*blockDim.x + threadIdx.x; j < nentries; j += blockDim.x) {
        insert(j, expert_of(j));
    }
    __syncthreads();

    int below_all = 0; // pairs of the experts below e in the low 16 bits, all pairs in the high 16 bits
    for (int s = threadIdx.x; s < table_size; s += blockDim.x) {
        const unsigned int v = table[s];
        if (v != 0u) {
            const int np = ((v & MMQ_FEW_ID_COUNT_MASK) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
            below_all += (np << 16) + (int(v >> MMQ_FEW_ID_KEY_SHIFT) - 1 < e ? np : 0);
        }
    }
    int2 sums = make_int2(warp_reduce_sum(below_all), warp_reduce_sum(rank_count));
    if (threadIdx.x % WARP_SIZE == 0) {
        partial[threadIdx.x / WARP_SIZE] = sums;
    }
    __syncthreads();
    sums = partial[0];
#pragma unroll
    for (int w = 1; w < nwarps; ++w) {
        sums.x += partial[w].x;
        sums.y += partial[w].y;
    }
    const int below    = sums.x & 0xFFFF;
    const int npairs   = sums.x >> 16;
    const int r        = sums.y & 0xFFFF;
    const int count    = sums.y >> 16;
    const int pair_idx = below + r/MMQ_FEW_NCOLS;

    if (blockIdx.y == 0 && threadIdx.x == 0) {
        if (e >= 0) {
            int * pair = pairs + pair_idx*MMQ_FEW_PAIR_INTS;
            pair[2 + r % MMQ_FEW_NCOLS] = blockIdx.x;
            if (r % MMQ_FEW_NCOLS == 0) {
                pair[0] = e;
                pair[1] = min(count - r, MMQ_FEW_NCOLS);
            }
        }
        // npairs_max <= nentries, so the unused pairs are covered
        if (npairs + (int) blockIdx.x < npairs_max) {
            pairs[(npairs + blockIdx.x)*MMQ_FEW_PAIR_INTS + 1] = 0;
        }
    }

    if (e < 0 && blockIdx.y == 0) {
        dst_t * dst_row = dst + it*stride_col_dst + is*stride_channel_dst;
        for (int i = threadIdx.x; i < nrows_dst; i += blockDim.x) {
            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
        }
    }
    if (e < 0 || i0 >= ne00) {
        return;
    }
    int4 * yg = vy + (int64_t(pair_idx)*(ne00/QK_K) + i0/QK_K)*y_int4;
    if constexpr (f16) {
        quantize_mmq_few_f16_store(lo, hi, yg, r % MMQ_FEW_NCOLS);
    } else {
        quantize_mmq_few_store<ds_layout, false>(lo, yg, i0 % QK_K, r % MMQ_FEW_NCOLS);
    }
}

template <bool hip, int order, typename src_t>
static void quantize_mmq_few_q8_1_launch(
        const src_t * x, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);
    GGML_ASSERT(!nvfp4_order || (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 && !hip));

    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, hip ? MMQ_FEW_HIP_NCOLS : MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, 0, stream);
    if constexpr (!hip) {
        if (nvfp4_order) {
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, false, 0, true>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            return;
        }
    }
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_D4, hip, order, false>, launch_params,
                x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            ggml_cuda_kernel_launch(quantize_mmq_few_q8_1<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, hip, order, false>, launch_params,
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

    const int g = blockIdx.x % MMQ_FEW_NCOLS; // column in group
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_F16_INT4;
    quantize_mmq_few_f16_store(lo, hi, yg, g);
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
        quantize_mmq_few_q8_1_launch<false, 0>(x_t, vy, ds_layout, nvfp4_order, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
    });
}

void quantize_mmq_few_hip_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const ggml_type type_src0, const bool narrow, const mmq_q8_1_ds_layout ds_layout,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    const bool q6_K = type_src0 == GGML_TYPE_Q6_K;
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        if (narrow) {
            if (q6_K) {
                quantize_mmq_few_q8_1_launch<true, MMQ_FEW_HIP_ORDER_NARROW | MMQ_FEW_HIP_ORDER_Q6_K>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
            } else {
                quantize_mmq_few_q8_1_launch<true, MMQ_FEW_HIP_ORDER_NARROW>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
            }
        } else {
            if (q6_K) {
                quantize_mmq_few_q8_1_launch<true, MMQ_FEW_HIP_ORDER_Q6_K>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
            } else {
                quantize_mmq_few_q8_1_launch<true, 0>(x_t, vy, ds_layout, /*nvfp4_order =*/ false, ne00, s01, s02, s03, ne1, ne2, ne3, stream);
            }
        }
    });
}

template <ggml_type type_dst, bool f16, typename src_t>
static void quantize_mmq_few_id_launch(
        const src_t * x, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        ggml_cuda_float_type_t<type_dst> * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0);

    constexpr int nvals       = f16 ? 8 : 4;
    const int64_t nentries    = n_tokens*n_expert_used;
    const int64_t block_num_y = (ne00 + nvals*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (nvals*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(nentries, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);

    if (quantize_mmq_few_id_use_hash(n_experts, n_expert_used, n_tokens)) {
        // at least 2 hash table slots per entry
        int table_bits = 1;
        while ((int64_t(1) << table_bits) < 2*nentries) {
            ++table_bits;
        }
        const size_t nbytes_shared    = (size_t(1) << table_bits)*sizeof(unsigned int);
        GGML_ASSERT(nbytes_shared + sizeof(int2)*(CUDA_QUANTIZE_BLOCK_SIZE_MMQ/WARP_SIZE) <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
        const uint3  n_expert_used_fd = init_fastdiv_values(n_expert_used);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
        if constexpr (f16) {
            ggml_cuda_kernel_launch(quantize_mmq_few_id_hash<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst, true>, launch_params,
                x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
        } else {
            switch (ds_layout) {
                case MMQ_Q8_1_DS_LAYOUT_D4:
                    ggml_cuda_kernel_launch(quantize_mmq_few_id_hash<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst, false>, launch_params,
                        x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                        dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                    break;
                case MMQ_Q8_1_DS_LAYOUT_DS4:
                    ggml_cuda_kernel_launch(quantize_mmq_few_id_hash<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst, false>, launch_params,
                        x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, n_expert_used_fd, si1, (int) npairs_max, table_bits,
                        dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                    break;
                default:
                    GGML_ABORT("fatal error");
            }
        }
        return;
    }

    GGML_ASSERT(n_tokens <= 32); // one bit per token
    const size_t nbytes_shared = (2*n_experts + 1)*sizeof(int);
    GGML_ASSERT(nbytes_shared <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, block_size, nbytes_shared, stream);
    if constexpr (f16) {
        ggml_cuda_kernel_launch(quantize_mmq_few_id<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst, true>, launch_params,
            x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
            dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
    } else {
        switch (ds_layout) {
            case MMQ_Q8_1_DS_LAYOUT_D4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id<src_t, MMQ_Q8_1_DS_LAYOUT_D4, type_dst, false>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            case MMQ_Q8_1_DS_LAYOUT_DS4:
                ggml_cuda_kernel_launch(quantize_mmq_few_id<src_t, MMQ_Q8_1_DS_LAYOUT_DS4, type_dst, false>, launch_params,
                    x, ids, vy, pairs, ne00, s11, s12, (int) ne11, (int) n_experts, (int) n_expert_used, si1, (int) npairs_max,
                    dst, (int) nrows_dst, stride_channel_dst, stride_col_dst);
                break;
            default:
                GGML_ABORT("fatal error");
        }
    }
}

template <bool f16>
static void quantize_mmq_few_id_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        void * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst, cudaStream_t stream) {
    quantize_launch_typed(x, type_src1, [&](auto * x_t) {
        switch (type_dst) {
            case GGML_TYPE_F32:
                quantize_mmq_few_id_launch<GGML_TYPE_F32, f16>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (float *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            case GGML_TYPE_BF16:
                quantize_mmq_few_id_launch<GGML_TYPE_BF16, f16>(x_t, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
                    si1, npairs_max, (nv_bfloat16 *) dst, nrows_dst, stride_channel_dst, stride_col_dst, stream);
                break;
            default:
                GGML_ABORT("fatal error");
        }
    });
}

void quantize_mmq_few_id_q8_1_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const mmq_q8_1_ds_layout ds_layout, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        void * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst, cudaStream_t stream) {
    quantize_mmq_few_id_cuda<false>(x, type_src1, ids, vy, pairs, ds_layout, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
        si1, npairs_max, dst, nrows_dst, stride_channel_dst, stride_col_dst, type_dst, stream);
}

void quantize_mmq_few_id_f16_cuda(
        const void * x, const ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, const int64_t ne00, const int64_t s11, const int64_t s12,
        const int64_t ne11, const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens, const int64_t si1, const int64_t npairs_max,
        void * dst, const int64_t nrows_dst, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst, cudaStream_t stream) {
    quantize_mmq_few_id_cuda<true>(x, type_src1, ids, vy, pairs, MMQ_Q8_1_DS_LAYOUT_D4, ne00, s11, s12, ne11, n_experts, n_expert_used, n_tokens,
        si1, npairs_max, dst, nrows_dst, stride_channel_dst, stride_col_dst, type_dst, stream);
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

#include "mm-small-m.cuh"
#include "convert.cuh"
#include "common-reduce.cuh"
#include "common-launch.cuh"

// NVIDIA only (32-lane warps, BF16 intrinsics): mm.cu and fusion.cu call these only for NVIDIA devices
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int mm_small_m_rows = 4; // warps per block, one weight row per warp

template <typename T> struct mm_small_m_pair;
template <> struct mm_small_m_pair<float>       { using t = float2; };
template <> struct mm_small_m_pair<half>        { using t = half2; };
template <> struct mm_small_m_pair<nv_bfloat16> { using t = nv_bfloat162; };

template <typename T>
static __device__ __forceinline__ float2 mm_small_m_load2(const T * p) {
    const typename mm_small_m_pair<T>::t v = *(const typename mm_small_m_pair<T>::t *) p;
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, half>) {
        return __half22float2(v);
    } else {
        return make_float2(__bfloat162float(v.x), __bfloat162float(v.y));
    }
}

// block (r, ks): the warps of the block take consecutive weight rows and share the activation reads of K slice ks in L1
// ksplit == 1 writes dst, otherwise F32 partials [ks][n][m] that mul_mat_small_m_reduce sums
template <typename TW, typename TX, typename TD, int NC>
static __global__ void mul_mat_small_m(
        const TW * __restrict__ w, const TX * __restrict__ x, TD * __restrict__ dst, float * __restrict__ part,
        const int K, const int M, const int N, const int kslice, const int64_t s01, const int64_t s11, const int64_t sd1) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int m    = blockIdx.x*mm_small_m_rows + threadIdx.x / WARP_SIZE;
    const int ks   = blockIdx.y;
    if (m >= M) {
        return;
    }
    const int k0 = ks*kslice;
    const int k1 = min(K, k0 + kslice);

    const TW * wr = w + m*s01;

    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }

    // columns past N read column N-1 and are dropped: no branch between the loads
    const TX * xc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        xc[j] = x + min(j, N - 1)*s11;
    }

    // K is even (checked on the host): two elements per lane and step
#pragma unroll 2
    for (int k = k0 + 2*lane; k < k1; k += 2*WARP_SIZE) {
        const float2 wv = mm_small_m_load2(wr + k);
        float2 xv[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            xv[j] = mm_small_m_load2(xc[j] + k);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            acc[j] += wv.x*xv[j].x + wv.y*xv[j].y;
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = warp_reduce_sum(acc[j]);
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (lane == j && j < N) {
            if (part) {
                part[((int64_t) ks*N + j)*M + m] = acc[j];
            } else {
                dst[j*sd1 + m] = ggml_cuda_cast<TD>(acc[j]);
            }
        }
    }
}

// one warp per element of dst, the lanes sum the K slices
template <typename TD>
static __global__ void mul_mat_small_m_reduce(const float * __restrict__ part, TD * __restrict__ dst,
        const int M, const int N, const int ksplit, const int64_t sd1) {
    const int i    = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (i >= M*N) {
        return;
    }
    float v = 0.0f;
    for (int ks = lane; ks < ksplit; ks += WARP_SIZE) {
        v += part[(int64_t) ks*M*N + i];
    }
    v = warp_reduce_sum(v);
    if (lane == 0) {
        dst[(i / M)*sd1 + i % M] = ggml_cuda_cast<TD>(v);
    }
}

template <typename TW, typename TX, typename TD>
static void mul_mat_small_m_cuda(ggml_backend_cuda_context & ctx,
        const TW * w, const TX * x, TD * dst, const int K, const int M, const int N,
        const int64_t s01, const int64_t s11, const int64_t sd1) {
    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    // about 4 blocks per SM, K slices of at least one step of a warp
    const int nrb   = (M + mm_small_m_rows - 1)/mm_small_m_rows;
    const int kmin  = 2*WARP_SIZE;
    int ksplit = std::max(1, std::min((K + kmin - 1)/kmin, (4*nsm + nrb - 1)/nrb));
    int kslice = (K + ksplit - 1)/ksplit;
    kslice = (kslice + 2*WARP_SIZE - 1) / (2*WARP_SIZE) * (2*WARP_SIZE);
    ksplit = (K + kslice - 1)/kslice;

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    float * p = nullptr;
    if (ksplit > 1) {
        p = part.alloc((size_t) ksplit*M*N);
    }

    const dim3 grid(nrb, ksplit);
#define MM_SMALL_M_LAUNCH(NC) mul_mat_small_m<TW, TX, TD, NC><<<grid, mm_small_m_rows*WARP_SIZE, 0, stream>>>(w, x, dst, p, K, M, N, kslice, s01, s11, sd1)
    if (N <= 1) {
        MM_SMALL_M_LAUNCH(1);
    } else if (N <= 2) {
        MM_SMALL_M_LAUNCH(2);
    } else if (N <= 4) {
        MM_SMALL_M_LAUNCH(4);
    } else if (N <= 8) {
        MM_SMALL_M_LAUNCH(8);
    } else {
        MM_SMALL_M_LAUNCH(16);
    }
#undef MM_SMALL_M_LAUNCH
    CUDA_CHECK(cudaGetLastError());

    if (ksplit > 1) {
        const int nel = M*N;
        mul_mat_small_m_reduce<<<(nel + 3)/4, 4*WARP_SIZE, 0, stream>>>(p, dst, M, N, ksplit, sd1);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_should_use_mm_small_m(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int nsm) {
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K % 2 != 0 || N < 1 || N > MM_SMALL_M_MAX_N) {
        return false;
    }
    // elements along K must be contiguous, rows and columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type) || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if (src0->nb[1] % (2*ggml_type_size(src0->type)) != 0 || src1->nb[1] % (2*ggml_type_size(src1->type)) != 0 ||
            dst->nb[1] % ggml_type_size(dst->type) != 0) {
        return false;
    }
    // the other kernels use one block per row (MMVF) or per 32 rows (MMF, cuBLAS tiles): too few blocks for the SMs
    // this one is latency bound per step of a warp (64 elements of K), so only take matrices that need few steps per warp
    const int64_t nrb   = (M + 3)/4;
    const int64_t steps = (K*nrb + (int64_t) 4*nsm*64 - 1) / ((int64_t) 4*nsm*64);
    // up to 8 columns MMVF is as fast, except for a handful of rows (one block per row)
    return M <= 256 && K >= 512 && steps <= 3 && (N > 8 || (M <= 16 && N > 1));
}

template <typename TW, typename TX>
static void mul_mat_small_m_dst(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / ggml_type_size(src1->type);
    const int64_t sd1 = dst->nb[1]  / ggml_type_size(dst->type);
    const TW * w = (const TW *) src0->data;
    const TX * x = (const TX *) src1->data;
    if (dst->type == GGML_TYPE_F32) {
        mul_mat_small_m_cuda(ctx, w, x, (float *) dst->data, K, M, N, s01, s11, sd1);
    } else {
        mul_mat_small_m_cuda(ctx, w, x, (nv_bfloat16 *) dst->data, K, M, N, s01, s11, sd1);
    }
}

template <typename TW>
static void mul_mat_small_m_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src1->type == GGML_TYPE_F32) {
        mul_mat_small_m_dst<TW, float>(ctx, src0, src1, dst);
    } else {
        mul_mat_small_m_dst<TW, nv_bfloat16>(ctx, src0, src1, dst);
    }
}

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);
    if (src1->ne[1] == 0 || src0->ne[1] == 0) {
        return;
    }
    switch (src0->type) {
        case GGML_TYPE_F32:  mul_mat_small_m_src1<float>(ctx, src0, src1, dst);       break;
        case GGML_TYPE_F16:  mul_mat_small_m_src1<half>(ctx, src0, src1, dst);        break;
        case GGML_TYPE_BF16: mul_mat_small_m_src1<nv_bfloat16>(ctx, src0, src1, dst); break;
        default: GGML_ABORT("fatal error");
    }
}

// [gemv16] one src1 column, BF16 weights: 16-byte loads (8 weights per lane and step), wpr warps per row
// MMVF loads 4 bytes per thread and step, which leaves too few bytes in flight for skinny matrices (few rows or short rows)
template <typename TX>
static __device__ __forceinline__ void gemv16_load_x(const TX * x, int64_t k8, float (&v)[8]) {
    if constexpr (std::is_same_v<TX, float>) {
        const float4 a = ((const float4 *) x)[2*k8 + 0];
        const float4 b = ((const float4 *) x)[2*k8 + 1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const int4 a = ((const int4 *) x)[k8];
        const nv_bfloat162 * p = (const nv_bfloat162 *) &a;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            v[2*i + 0] = f.x; v[2*i + 1] = f.y;
        }
    }
}

template <typename TX, typename TD, int wpr, bool silu_x>
static __global__ void __launch_bounds__(256) mul_mat_gemv16(
        const nv_bfloat16 * __restrict__ w, const TX * __restrict__ x, TD * __restrict__ dst,
        const int K8, const int M, const int64_t s01, const float scale) {
    constexpr int rpb = 8/wpr;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row  = blockIdx.x*rpb + warp/wpr;
    const int tid  = (warp % wpr)*WARP_SIZE + lane; // thread within the row

    ggml_cuda_pdl_sync();

    float sum = 0.0f;
    if (row < M) {
        const int4 * wr = (const int4 *) (w + row*s01);
#pragma unroll 4
        for (int k8 = tid; k8 < K8; k8 += wpr*WARP_SIZE) {
            const int4 a = __ldg(wr + k8);
            float xv[8];
            gemv16_load_x(x, k8, xv);
            if constexpr (silu_x) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // rounded to the src1 type as the separate SILU writes it
                    xv[i] = ggml_cuda_cast<float>(ggml_cuda_cast<TX>(xv[i]/(1.0f + expf(-xv[i]))));
                }
            }
            const nv_bfloat162 * p = (const nv_bfloat162 *) &a;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                sum = fmaf(f.x, xv[2*i + 0], sum);
                sum = fmaf(f.y, xv[2*i + 1], sum);
            }
        }
    }
    ggml_cuda_pdl_lc();
    sum = warp_reduce_sum(sum);

    if constexpr (wpr > 1) {
        __shared__ float buf[8];
        if (lane == 0) {
            buf[warp] = sum;
        }
        __syncthreads();
        if (warp % wpr != 0 || lane != 0) {
            return;
        }
#pragma unroll
        for (int i = 1; i < wpr; ++i) {
            sum += buf[warp + i];
        }
    } else if (lane != 0) {
        return;
    }
    if (row < M) {
        dst[row] = ggml_cuda_cast<TD>(sum*scale);
    }
}

bool ggml_cuda_should_use_gemv16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src1->ne[1] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    if (K % 8 != 0 || M > INT32_MAX || src0->nb[0] != 2 || src0->nb[1] % 16 != 0 || src1->nb[0] != ggml_type_size(src1->type) ||
            dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }
    if ((uintptr_t) src0->data % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr || ggml_get_src_scale(dst, 1) != nullptr) {
        return false;
    }
    return K >= 256;
}

template <typename TX, typename TD, bool silu_x>
static void mul_mat_gemv16_cuda(ggml_backend_cuda_context & ctx, const nv_bfloat16 * w, const TX * x, TD * dst,
        int K, int M, int64_t s01, float scale) {
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int K8  = K/8;
    // fewest warps per row that still gives 2 blocks per SM, never more warps than 16-byte steps in a row
    int wpr = 1;
    while (wpr < 8 && (int64_t) (M + 8/wpr - 1)/(8/wpr) < 2*nsm && 2*wpr*WARP_SIZE <= K8) {
        wpr *= 2;
    }
    const int rpb = 8/wpr;
    const ggml_cuda_kernel_launch_params lp = { dim3((M + rpb - 1)/rpb), dim3(256), 0, ctx.stream() };
    switch (wpr) {
        case 1: ggml_cuda_kernel_launch(mul_mat_gemv16<TX, TD, 1, silu_x>, lp, w, x, dst, K8, M, s01, scale); break;
        case 2: ggml_cuda_kernel_launch(mul_mat_gemv16<TX, TD, 2, silu_x>, lp, w, x, dst, K8, M, s01, scale); break;
        case 4: ggml_cuda_kernel_launch(mul_mat_gemv16<TX, TD, 4, silu_x>, lp, w, x, dst, K8, M, s01, scale); break;
        default: ggml_cuda_kernel_launch(mul_mat_gemv16<TX, TD, 8, silu_x>, lp, w, x, dst, K8, M, s01, scale); break;
    }
}

template <bool silu_x>
static void mul_mat_gemv16_types(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, float scale) {
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int64_t s01 = src0->nb[1]/2;
    const nv_bfloat16 * w = (const nv_bfloat16 *) src0->data;
    if (src1->type == GGML_TYPE_F32) {
        if (dst->type == GGML_TYPE_F32) {
            mul_mat_gemv16_cuda<float, float, silu_x>(ctx, w, (const float *) src1->data, (float *) dst->data, K, M, s01, scale);
        } else {
            mul_mat_gemv16_cuda<float, nv_bfloat16, silu_x>(ctx, w, (const float *) src1->data, (nv_bfloat16 *) dst->data, K, M, s01, scale);
        }
    } else {
        if (dst->type == GGML_TYPE_F32) {
            mul_mat_gemv16_cuda<nv_bfloat16, float, silu_x>(ctx, w, (const nv_bfloat16 *) src1->data, (float *) dst->data, K, M, s01, scale);
        } else {
            mul_mat_gemv16_cuda<nv_bfloat16, nv_bfloat16, silu_x>(ctx, w, (const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data, K, M, s01, scale);
        }
    }
}

void ggml_cuda_mul_mat_gemv16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        float scale, bool silu_src1) {
    if (silu_src1) {
        mul_mat_gemv16_types<true>(ctx, src0, src1, dst, scale);
    } else {
        mul_mat_gemv16_types<false>(ctx, src0, src1, dst, scale);
    }
}

// [shexp gate] dst = a + sigmoid(w . x) * b, one gate value per column: one kernel for the gate matmul, the sigmoid, the
// MUL and the ADD of the shared expert
template <typename TW, typename TX, typename TA, typename TB, typename TD>
static __global__ void __launch_bounds__(256) shexp_gate_kernel(
        const TW * __restrict__ w, const TX * __restrict__ x, const TA * __restrict__ a, const TB * __restrict__ b, TD * __restrict__ dst,
        const int K, const int n, const int64_t sx1, const int64_t sa1, const int64_t sb1, const int64_t sd1) {
    const int t = blockIdx.y;
    const TX * xt = x + t*sx1;

    ggml_cuda_pdl_sync();

    float sum = 0.0f;
    if constexpr (std::is_same_v<TW, nv_bfloat16> && std::is_same_v<TX, nv_bfloat16>) {
        // 16-byte loads, K % 8 == 0 and 16-byte aligned rows (checked by the caller)
        const int4 * w8 = (const int4 *) w;
        const int4 * x8 = (const int4 *) xt;
        for (int k8 = threadIdx.x; k8 < K/8; k8 += blockDim.x) {
            const int4 wa = __ldg(w8 + k8);
            const int4 xa = x8[k8];
            const nv_bfloat162 * wp = (const nv_bfloat162 *) &wa;
            const nv_bfloat162 * xp = (const nv_bfloat162 *) &xa;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(wp[j]);
                const float2 xf = __bfloat1622float2(xp[j]);
                sum = fmaf(wf.x, xf.x, sum);
                sum = fmaf(wf.y, xf.y, sum);
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            sum = fmaf(ggml_cuda_cast<float>(w[k]), ggml_cuda_cast<float>(xt[k]), sum);
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float buf[8];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        buf[warp] = sum;
    }
    __syncthreads();
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dot += buf[i];
    }
    ggml_cuda_pdl_lc();
    // the gate rounds to the type of the matmul and sigmoid results, as the unfused graph
    const float g = ggml_cuda_cast<float>(ggml_cuda_cast<TB>(1.0f/(1.0f + expf(-ggml_cuda_cast<float>(ggml_cuda_cast<TB>(dot))))));

    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        const float m = ggml_cuda_cast<float>(ggml_cuda_cast<TB>(ggml_cuda_cast<float>(b[t*sb1 + i])*g));
        dst[t*sd1 + i] = ggml_cuda_cast<TD>(ggml_cuda_cast<float>(a[t*sa1 + i]) + m);
    }
}

template <typename TW, typename TX, typename TA, typename TB, typename TD>
static void shexp_gate_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * a,
        const ggml_tensor * b, ggml_tensor * dst) {
    const int K = w->ne[0];
    const int n = dst->ne[0];
    const int T = dst->ne[1];
    const ggml_cuda_kernel_launch_params lp = { dim3((n + 255)/256, T), dim3(256), 0, ctx.stream() };
    ggml_cuda_kernel_launch(shexp_gate_kernel<TW, TX, TA, TB, TD>, lp,
        (const TW *) w->data, (const TX *) x->data, (const TA *) a->data, (const TB *) b->data, (TD *) dst->data, K, n,
        (int64_t) (x->nb[1]/ggml_type_size(x->type)), (int64_t) (a->nb[1]/ggml_type_size(a->type)),
        (int64_t) (b->nb[1]/ggml_type_size(b->type)), (int64_t) (dst->nb[1]/ggml_type_size(dst->type)));
}

bool ggml_cuda_shexp_gate_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * a, const ggml_tensor * b,
        const ggml_tensor * dst) {
    // one type per role keeps the instantiations few: the BF16 activation path (all BF16) and the F32 path (all F32, BF16 or F32 w)
    const bool bf = x->type == GGML_TYPE_BF16 && a->type == GGML_TYPE_BF16 && b->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16;
    const bool f  = x->type == GGML_TYPE_F32  && a->type == GGML_TYPE_F32  && b->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32;
    if (bf && w->type == GGML_TYPE_BF16 && (w->ne[0] % 8 != 0 || (uintptr_t) w->data % 16 != 0 || (uintptr_t) x->data % 16 != 0 || x->nb[1] % 16 != 0)) {
        return false;
    }
    return (bf || f) && (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32);
}

void ggml_cuda_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * a,
        const ggml_tensor * b, ggml_tensor * dst) {
    const bool bf = x->type == GGML_TYPE_BF16;
    if (w->type == GGML_TYPE_BF16) {
        GGML_ASSERT(!bf || (w->ne[0] % 8 == 0 && (uintptr_t) w->data % 16 == 0 && (uintptr_t) x->data % 16 == 0 && x->nb[1] % 16 == 0));
        if (bf) { shexp_gate_cuda<nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16>(ctx, w, x, a, b, dst); }
        else    { shexp_gate_cuda<nv_bfloat16, float, float, float, float>(ctx, w, x, a, b, dst); }
    } else {
        if (bf) { shexp_gate_cuda<float, nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16>(ctx, w, x, a, b, dst); }
        else    { shexp_gate_cuda<float, float, float, float, float>(ctx, w, x, a, b, dst); }
    }
}

#else

bool ggml_cuda_should_use_mm_small_m(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("not supported");
}

bool ggml_cuda_should_use_gemv16(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_mul_mat_gemv16(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, float, bool) {
    GGML_ABORT("not supported");
}

bool ggml_cuda_shexp_gate_supported(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_shexp_gate(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("not supported");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

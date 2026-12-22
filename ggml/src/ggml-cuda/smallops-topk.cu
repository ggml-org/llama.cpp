#include "smallops.cuh"
#include "ggml-backend-impl.h"

// The SMALLOPS_TOP_K largest logits of each row in the order (logit descending, id ascending), and a copy of all rows.
// The copy stays in scratch memory for callers that need a whole row later, when the compute buffer has been reused.
//
// One block per part of a row finds the top K of its part, smallops_top_k_merge then joins the sorted lists of a row.
// Each thread remembers the largest logit of each of its steps.
// The second scan only loads the few steps that matter.
// A bisection over the largest logits seen by the 1024 threads gives a value that at least K reach.
// The second scan keeps everything from that value on and ranks it by counting.
// n is -1 if more than n_cand logits are left, then the caller reads the whole row.
#define SO_PARTS 5
#define SO_STEPS 16 // steps of 4 logits per thread, for up to SO_PARTS*64k logits

__launch_bounds__(1024, 1)
static __global__ void smallops_top_k(const float * logits, float * copy, ggml_cuda_top_k_row * out, const int n_vocab) {
    constexpr int K      = SMALLOPS_TOP_K;
    constexpr int n_cand = 1024;
    const int tid  = threadIdx.x;
    const int lane = tid % 32;

    __shared__ float val[n_cand];
    __shared__ int   id[n_cand];
    __shared__ int   n;

    const float4 * x = (const float4 *) (logits + (int64_t) blockIdx.x*n_vocab);
    float4       * y = (float4 *)       (copy   + (int64_t) blockIdx.x*n_vocab);
    out += blockIdx.x*SO_PARTS + blockIdx.y;
    const int n4    = n_vocab/4;
    const int i_beg = n4* blockIdx.y     /SO_PARTS;
    const int i_end = n4*(blockIdx.y + 1)/SO_PARTS;

    float top = -INFINITY, step[SO_STEPS];
#pragma unroll
    for (int k = 0; k < SO_STEPS; ++k) {
        step[k] = -INFINITY;
        if (const int i = i_beg + tid + 1024*k; i < i_end) {
            const float4 v = x[i];
            y[i] = v;
            step[k] = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            top     = fmaxf(top, step[k]);
        }
    }
    float bound = -INFINITY;
    if (__syncthreads_count(top > -INFINITY) >= K) {
        // at least K threads reach lo, less than K reach hi or it is the maximum
        float lo = top, hi = top;
        for (int o = 16; o > 0; o /= 2) {
            lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFF, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFF, hi, o));
        }
        val[tid/32]      = lo;
        val[tid/32 + 32] = hi;
        __syncthreads();
        lo = val[lane];
        hi = val[lane + 32];
        for (int o = 16; o > 0; o /= 2) {
            lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFF, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFF, hi, o));
        }
        for (int i = 0; i < 12; ++i) {
            const float mid = 0.5f*(lo + hi);
            if (__syncthreads_count(top >= mid) >= K) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        bound = lo;
    }
    if (tid == 0) {
        n = 0;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < SO_STEPS; ++k) {
        const int i = i_beg + tid + 1024*k;
        if (i >= i_end || step[k] < bound) {
            continue;
        }
        const float4 v4 = x[i];
        const float v[4] = { v4.x, v4.y, v4.z, v4.w };
        for (int j = 0; j < 4; ++j) {
            if (v[j] >= bound) {
                const int at = atomicAdd(&n, 1);
                if (at < n_cand) {
                    val[at] = v[j];
                    id[at]  = 4*i + j;
                }
            }
        }
    }
    __syncthreads();

    const int n_all = n;
    if (tid < n_all && n_all <= n_cand) {
        const float v = val[tid];
        const int   k = id[tid];
        int rank = 0;
#pragma unroll 8
        for (int i = 0; i < n_all; ++i) {
            rank += val[i] > v || (val[i] == v && id[i] < k);
        }
        if (rank < K) {
            out->id[rank]    = k;
            out->logit[rank] = v;
        }
    }
    if (tid == 0) {
        out->n = n_all >= K && n_all <= n_cand ? K : -1;
    }
}

__launch_bounds__(SO_PARTS*SMALLOPS_TOP_K, 1)
static __global__ void smallops_top_k_merge(const ggml_cuda_top_k_row * parts, ggml_cuda_top_k_row * out) {
    constexpr int K = SMALLOPS_TOP_K;
    __shared__ float val[SO_PARTS*K];
    __shared__ int   id [SO_PARTS*K];
    const int tid = threadIdx.x;
    parts += blockIdx.x*SO_PARTS;
    out   += blockIdx.x;

    const float v = parts[tid/K].logit[tid%K];
    const int   k = parts[tid/K].id   [tid%K];
    val[tid] = v;
    id [tid] = k;
    __syncthreads();
    int rank = tid%K;
#pragma unroll
    for (int p = 1; p < SO_PARTS; ++p) {
        const int beg = K*((tid/K + p) % SO_PARTS);
        int lo = 0, hi = K; // entries of the other list in front of (v, k)
        while (lo < hi) {
            const int mid = (lo + hi)/2;
            if (val[beg + mid] > v || (val[beg + mid] == v && id[beg + mid] < k)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        rank += lo;
    }
    if (rank < K) {
        out->id[rank]    = k;
        out->logit[rank] = v;
    }
    if (tid == 0) {
        int n = K;
        for (int p = 0; p < SO_PARTS; ++p) {
            n = min(n, parts[p].n);
        }
        out->n = n;
    }
}

// host must be pinned and stay valid until the backend is synchronized
void ggml_backend_cuda_top_k_async(ggml_backend_t backend, const ggml_tensor * logits, const int64_t n_rows, void * host) {
    // The backend may be a meta wrapper (tensor-split target).
    // The caller already replaced logits with the rank0 simple tensor.
    // Unwrap to the rank0 CUDA sub-backend, so the kernel runs on that sub-backend's stream.
    // This is the same stream as the subgraph that produced the logits.
    if (ggml_backend_is_meta(backend)) {
        backend = ggml_backend_meta_simple_backend(backend, 0);
        GGML_ASSERT(backend != nullptr);
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits) && n_rows <= ggml_nrows(logits) && logits->ne[0] % 4 == 0 &&
        logits->ne[0] <= SO_PARTS*SO_STEPS*4096);
    ggml_cuda_set_device(ctx.device);

    ctx.top_k_rows.free();
    ctx.top_k_rows.alloc(ctx.pool(), n_rows*logits->ne[0]);
    ctx.top_k_ncols = logits->ne[0];

    ggml_cuda_pool_alloc<ggml_cuda_top_k_row> parts(ctx.pool(), n_rows*SO_PARTS);
    ggml_cuda_pool_alloc<ggml_cuda_top_k_row> out  (ctx.pool(), n_rows);
    smallops_top_k<<<dim3(n_rows, SO_PARTS), 1024, 0, ctx.stream()>>>((const float *) logits->data, ctx.top_k_rows.ptr, parts.ptr, logits->ne[0]);
    smallops_top_k_merge<<<n_rows, SO_PARTS*SMALLOPS_TOP_K, 0, ctx.stream()>>>(parts.ptr, out.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host, out.ptr, n_rows*sizeof(ggml_cuda_top_k_row), cudaMemcpyDeviceToHost, ctx.stream()));
}

void ggml_backend_cuda_top_k_get_row(ggml_backend_t backend, const int64_t row, float * dst) {
    // Symmetric to top_k_async: also allow a meta wrapper.
    // topk.backend stores the rank0 sub-backend, so this path is not normally taken.
    if (ggml_backend_is_meta(backend)) {
        backend = ggml_backend_meta_simple_backend(backend, 0);
        GGML_ASSERT(backend != nullptr);
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(ctx.top_k_rows.ptr != nullptr); // a graph ran since, the caller must fetch what it needs before that
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaMemcpyAsync(dst, ctx.top_k_rows.ptr + row*ctx.top_k_ncols, ctx.top_k_ncols*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
}

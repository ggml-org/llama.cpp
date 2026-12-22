#include "common-launch.cuh"
#include "dflash2.cuh"
#include "u4-kernels.cuh"
#include "u4.cuh"

#include <cmath>
#include <vector>

// __fmul_rn/__fadd_rn: keep the rounding of the separate MUL and ADD nodes that this replaces
static __global__ void dflash2_conv_f32(
        const float * x, const float * dyn, const float * base, const float * res, float * dst,
        const int n, const int kernel, const int group, const int64_t dyn_s1, const int block) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n) {
        return;
    }

    float sum = 0.0f;
    for (int tap = 0; tap < min(kernel, t % block + 1); ++tap) {
        const float w = __fadd_rn(dyn[t*dyn_s1 + tap*(n/group) + i/group], base[tap*n + i]);
        sum = __fadd_rn(sum, __fmul_rn(w, x[(t - tap)*n + i]));
    }
    dst[t*n + i] = res ? __fadd_rn(sum, res[t*n + i]) : sum;
}

void ggml_cuda_op_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * dyn  = dst->src[1];
    const ggml_tensor * base = dst->src[2];
    const ggml_tensor * res  = dst->src[3];

    const int n      = x->ne[0];
    const int kernel = base->ne[1];
    const int groups = dyn->ne[0]/(2*kernel);
    const int block  = ggml_get_op_params_i32(dst, 0);
    const int side   = ggml_get_op_params_i32(dst, 1);

    constexpr int block_size = 256;
    dflash2_conv_f32<<<dim3((n + block_size - 1)/block_size, x->ne[1]), block_size, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) dyn->data + side*kernel*groups, (const float *) base->data + (int64_t) side*kernel*n,
            res ? (const float *) res->data : nullptr, (float *) dst->data, n, kernel, n/groups, dyn->ne[0], block);
    CUDA_CHECK(cudaGetLastError());
}

// top-k of a row: the k largest values are in the k groups with the largest maxima, so only those are read again
static constexpr int DFLASH2_GROUP   = 256;
static constexpr int DFLASH2_GROUP_P = 64;   // group size of ggml_cuda_u4_mul_mat_part
static constexpr int DFLASH2_MAX_GROUPS = 4096;
static constexpr int DFLASH2_REST    = 14;   // units of 256 columns that it leaves out
static constexpr int DFLASH2_MAX_K   = 16;
static constexpr int DFLASH2_THREADS = 256;

using dflash2_best = u4_max;

static __device__ __forceinline__ dflash2_best dflash2_warp_max(dflash2_best b) {
    for (int o = 16; o > 0; o >>= 1) {
        const dflash2_best c = { __shfl_xor_sync(0xffffffff, b.v, o), __shfl_xor_sync(0xffffffff, b.id, o) };
        b = u4_greater(c, b) ? c : b;
    }
    return b;
}

static __global__ void dflash2_group_max(const float * logits, dflash2_best * maxima, const int n_vocab, const int n_groups, const int n_total) {
    for (int g = blockIdx.x*(blockDim.x/32) + threadIdx.x/32; g < n_total; g += gridDim.x*(blockDim.x/32)) {
        const float * row = logits + (int64_t) (g/n_groups)*n_vocab;
        dflash2_best b = { -INFINITY, INT_MAX };
        for (int i = (g % n_groups)*DFLASH2_GROUP + threadIdx.x % 32, n = 0; n < DFLASH2_GROUP/32; i += 32, ++n) {
            const dflash2_best c = { i < n_vocab ? row[i] : -INFINITY, i };
            b = u4_greater(c, b) ? c : b;
        }
        b = dflash2_warp_max(b);
        if (threadIdx.x % 32 == 0) {
            maxima[g] = b;
        }
    }
}

// maximum over the block, tmp: one value per warp
static __device__ __forceinline__ float dflash2_block_max(float v, float * tmp) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = max(v, __shfl_xor_sync(0xffffffff, v, o));
    }
    tmp[threadIdx.x/32] = v;
    __syncthreads();
    for (int w = 0; w < DFLASH2_THREADS/32; ++w) {
        v = max(v, tmp[w]);
    }
    __syncthreads();
    return v;
}

// writes the k largest of the N values of each thread to out, in descending order
template <int N>
static __device__ __forceinline__ void dflash2_select(const dflash2_best (&cur)[N], dflash2_best * out, dflash2_best * list, int & n_list, const int k) {
    float top = cur[0].v;
#pragma unroll
    for (int i = 1; i < N; ++i) {
        top = max(top, cur[i].v);
    }
    // bisection for a bound that at least k threads reach, so at least k values do
    float lo = -INFINITY;
    if (threadIdx.x == 0) {
        n_list = 0;
    }
    if (__syncthreads_count(top > -INFINITY) >= k) {
        float hi = dflash2_block_max(top, (float *) list);
        lo = -dflash2_block_max(top > -INFINITY ? -top : -INFINITY, (float *) list);
        for (int i = 0; i < 14; ++i) {
            const float mid = 0.5f*(lo + hi);
            (__syncthreads_count(top >= mid) >= k ? lo : hi) = mid;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (cur[i].v >= lo && cur[i].id != INT_MAX) {
            const int j = atomicAdd(&n_list, 1);
            if (j < DFLASH2_THREADS) {
                list[j] = cur[i];
            }
        }
    }
    __syncthreads();
    const int n   = min(n_list, DFLASH2_THREADS);
    const int tid = threadIdx.x;
    if (tid >= n && tid < k) {
        out[tid] = { -INFINITY, 0 };
    }
    if (tid < n) {
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            rank += u4_greater(list[j], list[tid]);
        }
        if (rank < k) {
            out[rank] = list[tid];
        }
    }
    __syncthreads();
}

static __global__ void dflash2_top_k(const float * logits, const dflash2_best * maxima, dflash2_best * top, const int n_vocab, const int n_groups, const int k) {
    __shared__ dflash2_best list[DFLASH2_THREADS];
    __shared__ int n_list;
    __shared__ dflash2_best sel[DFLASH2_MAX_K];

    const int t = blockIdx.x;
    {
        dflash2_best cur[4]; // up to 1024 groups
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g = i*DFLASH2_THREADS + threadIdx.x;
            cur[i] = { -INFINITY, INT_MAX };
            if (g < n_groups) {
                cur[i] = maxima[t*n_groups + g];
            }
        }
        dflash2_select(cur, sel, list, n_list, k);
    }
    {
        dflash2_best cur[DFLASH2_MAX_K];
#pragma unroll
        for (int i = 0; i < DFLASH2_MAX_K; ++i) {
            cur[i] = { -INFINITY, INT_MAX };
            if (i < k) {
                const int id = sel[i].id/DFLASH2_GROUP*DFLASH2_GROUP + threadIdx.x;
                if (id < n_vocab) {
                    cur[i] = { logits[(int64_t) t*n_vocab + id], id };
                }
            }
        }
        __syncthreads();
        dflash2_select(cur, sel, list, n_list, k);
    }
    if (threadIdx.x < k) {
        top[t*k + threadIdx.x] = sel[threadIdx.x];
    }
}

// Partial logits: the rows at or above the n-th largest group maximum get the exact product.
// n depends on the position in the block. The later ones are rarely reached by an accepted draft.
static __device__ __forceinline__ int dflash2_min_groups(const int pos) {
    return pos <= 3 ? 384 : pos <= 6 ? 256 : pos <= 10 ? 192 : 128;
}
// Blocks per position, each takes every 48th group: frequent tokens are neighbors.
static constexpr int DFLASH2_SPREAD     = 48;
// Rows that one block can complete, about 17 are expected, 54 was the maximum.
static constexpr int DFLASH2_LIST       = 96;

static __global__ void dflash2_threshold(const dflash2_best * maxima, float * threshold, const int n_groups, const int block) {
    constexpr int bins = DFLASH2_THREADS;
    __shared__ int   hist[bins];
    __shared__ float range[2][DFLASH2_THREADS/32];

    const int tid = threadIdx.x;
    maxima += (int64_t) blockIdx.x*n_groups;

    const int pos = blockIdx.x % block;
    if (pos == 0) { // the anchor has no candidates
        threshold[blockIdx.x] = INFINITY;
        return;
    }
    const int min_groups = dflash2_min_groups(pos);

    float v[DFLASH2_MAX_GROUPS/DFLASH2_THREADS];
    float lo = INFINITY, hi = -INFINITY;
#pragma unroll
    for (int i = 0; i < DFLASH2_MAX_GROUPS/DFLASH2_THREADS; ++i) {
        const int g = i*DFLASH2_THREADS + tid;
        if (g < n_groups) {
            v[i] = maxima[g].v;
            lo = min(lo, v[i]);
            hi = max(hi, v[i]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffff, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffff, hi, o));
    }
    range[0][tid/32] = lo;
    range[1][tid/32] = hi;
    hist[tid] = 0;
    __syncthreads();
    for (int w = 0; w < DFLASH2_THREADS/32; ++w) {
        lo = min(lo, range[0][w]);
        hi = max(hi, range[1][w]);
    }
    const float scale = bins/max(hi - lo, 1e-6f);
#pragma unroll
    for (int i = 0; i < DFLASH2_MAX_GROUPS/DFLASH2_THREADS; ++i) {
        if (i*DFLASH2_THREADS + tid < n_groups) {
            atomicAdd(&hist[min((int) ((v[i] - lo)*scale), bins - 1)], 1);
        }
    }
    __syncthreads();

    // sums from the top: n = number of maxima in the bins >= tid
    int n   = hist[tid];
    for (int o = 1; o < bins; o *= 2) {
        hist[tid] = n;
        __syncthreads();
        n += tid + o < bins ? hist[tid + o] : 0;
        __syncthreads();
    }
    hist[tid] = n;
    __syncthreads();
    if (n >= min_groups && (tid == bins - 1 || hist[tid + 1] < min_groups)) {
        threshold[blockIdx.x] = tid == 0 ? -INFINITY : lo + (tid - 0.01f)/scale; // some slack for the rounding
    }
}

struct dflash2_shortlist {
    const void * w = nullptr; // the matrix that this belongs to
    u4_row                     * rows    = nullptr;
    const ggml_dflash2_column  * columns = nullptr;
    float scale[6];

    ~dflash2_shortlist() {
        cudaFree(rows);
        cudaFree((void *) columns);
    }
};

// Product of w with the mean and the directions.
// This can run while a graph is captured, so it has a stream and memory of its own.
static std::shared_ptr<dflash2_shortlist> dflash2_make_shortlist(const ggml_tensor * w, const std::vector<int> & rest, const ggml_dflash2_column * columns) {
    const int64_t n = w->ne[0], n_rows = w->ne[1];
    auto res = std::make_shared<dflash2_shortlist>();
    res->w = w->data;

    cudaStream_t stream;
    float * x_dev, * y_dev;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaMalloc(&x_dev, n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y_dev, n_rows*sizeof(float)));

    std::vector<u4_row> rows(n_rows);
    std::vector<float>  x(n, 0.0f), y(n_rows);
    for (int i = -1; i < 6; ++i) {
        float norm = 0.0f;
        for (size_t c = 0; c < rest.size()*256; ++c) {
            const float v = i < 0 ? columns[c].mean : columns[c].dir[i];
            x[rest[c/256]*256 + c%256] = v;
            norm += v*v;
        }
        CUDA_CHECK(cudaMemcpyAsync(x_dev, x.data(), n*sizeof(float), cudaMemcpyHostToDevice, stream));
        ggml_cuda_u4_mul_vec(stream, w, x_dev, y_dev);
        CUDA_CHECK(cudaMemcpyAsync(y.data(), y_dev, n_rows*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        float y_max = 1e-30f;
        for (const float v : y) {
            y_max = std::max(y_max, std::fabs(v));
        }
        for (int64_t r = 0; r < n_rows; ++r) {
            if (i < 0) {
                rows[r].bias = __float2half(y[r]);
            } else {
                rows[r].dir[i] = (int8_t) std::lround(y[r]/y_max*127.0f);
            }
        }
        if (i >= 0) {
            res->scale[i] = y_max/127.0f/norm;
        }
    }
    const auto upload = [&](auto *& dst, const auto * src, const size_t count) {
        void * p;
        CUDA_CHECK(cudaMalloc(&p, count*sizeof(*src)));
        CUDA_CHECK(cudaMemcpyAsync(p, src, count*sizeof(*src), cudaMemcpyHostToDevice, stream));
        dst = (std::remove_reference_t<decltype(dst)>) p;
    };
    upload(res->rows,    rows.data(), n_rows);
    upload(res->columns, columns,     rest.size()*256);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(x_dev));
    CUDA_CHECK(cudaFree(y_dev));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return res;
}

struct dflash2_rest_args {
    const char  * w; // Q4_U
    const float * h;
    const u4_row              * rows;
    const ggml_dflash2_column * columns;
    const float               * coef;
    float   scale[6];
    int     nu;      // units per row
    int     units[DFLASH2_REST];
    int64_t n_rows;
};

// the part of h in each direction, one block per position
static __global__ void dflash2_project(const __grid_constant__ dflash2_rest_args a, float * coef) {
    __shared__ float part[DFLASH2_THREADS/32][6];
    const int tid = threadIdx.x;

    float sum[6] = {};
#pragma unroll
    for (int i = 0; i < DFLASH2_REST; ++i) {
        const ggml_dflash2_column c = a.columns[i*256 + tid];
        const float v = a.h[((int64_t) blockIdx.x*a.nu + a.units[i])*256 + tid] - c.mean;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            sum[j] += v*c.dir[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 6; ++j) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[j] += __shfl_xor_sync(0xffffffff, sum[j], o);
        }
        if (tid%32 == 0) {
            part[tid/32][j] = sum[j];
        }
    }
    __syncthreads();
    if (tid < 6) {
        float s = 0.0f;
        for (int w = 0; w < DFLASH2_THREADS/32; ++w) {
            s += part[w][tid];
        }
        coef[blockIdx.x*8 + tid] = s*a.scale[tid];
    }
}

// one warp per row: the product of the units that the partial logits left out, x: h in these units
static __device__ __forceinline__ float dflash2_rest(const dflash2_rest_args & a, const int row, const float4 * x) {
    const int lane = threadIdx.x%32, r = row%16;
    const int64_t size = a.n_rows*a.nu, i0 = (int64_t) (row/16)*a.nu;
    const uint32_t * xq = (const uint32_t *) a.w + (i0*128 + lane/8*32 + r%8*4 + lane%4)*4 + lane/4%2*2 + r/8;
    const half2    * xd = (const half2    *) (a.w + size*128) + i0*16 + r;
    const uint8_t  * xm = (const uint8_t  *) (a.w + size*132) + i0*16 + r;

    uint32_t q[DFLASH2_REST];
    float2   d[DFLASH2_REST];
    float    m[DFLASH2_REST];
#pragma unroll
    for (int i = 0; i < DFLASH2_REST; ++i) {
        const int u = a.units[i];
        q[i] = xq[u*512];
        d[i] = __half22float2(xd[u*16]);
        m[i] = xm[u*16];
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < DFLASH2_REST; ++i) {
        const auto nib = [&](const int k) { return (float) ((int) (q[i] << (28 - 4*k)) >> 28); }; // q - 8
        const float4 x0 = x[i*64 + u4_offset(lane)/4];
        const float4 x1 = x[i*64 + u4_offset(lane)/4 + 8];
        const float qx = nib(0)*x0.x + nib(2)*x0.y + nib(4)*x0.z + nib(6)*x0.w + nib(1)*x1.x + nib(3)*x1.y + nib(5)*x1.z + nib(7)*x1.w;
        const float sx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        sum += d[i].x*qx + (8.0f*d[i].x - d[i].y*m[i])*sx;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    return sum;
}

// writes the completed rows of every 48th group of a position
static __global__ void dflash2_complete(
        const float * logits, const dflash2_best * maxima, const float * threshold, const __grid_constant__ dflash2_rest_args a, dflash2_best * best,
        const int n_vocab, const int n_groups) {
    __shared__ float4 x[DFLASH2_REST*64];
    __shared__ dflash2_best list[DFLASH2_LIST];
    __shared__ int n_list;

    const int   tid   = threadIdx.x;
    const int   t     = blockIdx.y;
    const float thold = threshold[t];

    best += (int64_t) (t*DFLASH2_SPREAD + blockIdx.x)*DFLASH2_LIST;
    if (tid < DFLASH2_LIST) {
        best[tid] = { -INFINITY, INT_MAX };
    }
    if (thold == INFINITY) {
        return;
    }

#pragma unroll
    for (int i = tid; i < DFLASH2_REST*64; i += DFLASH2_THREADS) {
        x[i] = ((const float4 *) a.h)[((int64_t) t*a.nu + a.units[i/64])*64 + i%64];
    }
    if (tid == 0) {
        n_list = 0;
    }
    float coef[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        coef[i] = a.coef[t*8 + i];
    }
    __syncthreads();

    for (int g = blockIdx.x + tid/DFLASH2_GROUP_P*DFLASH2_SPREAD; g < n_groups; g += DFLASH2_THREADS/DFLASH2_GROUP_P*DFLASH2_SPREAD) {
        const int id = g*DFLASH2_GROUP_P + tid%DFLASH2_GROUP_P;
        if (maxima[(int64_t) t*n_groups + g].v < thold || id >= n_vocab) {
            continue;
        }
        const float v = logits[(int64_t) t*n_vocab + id];
        if (v >= thold) {
            const int i = atomicAdd(&n_list, 1);
            if (i < DFLASH2_LIST) {
                list[i] = { v, id };
            }
        }
    }
    __syncthreads();

    const int n = min(n_list, DFLASH2_LIST);
    for (int i = tid/32; i < n; i += DFLASH2_THREADS/32) {
        dflash2_best b = list[i];
        b.v += dflash2_rest(a, b.id, x) - u4_estimate(a.rows[b.id], coef);
        if (tid % 32 == 0) {
            best[i] = b;
        }
    }
}

static __global__ void dflash2_merge(const dflash2_best * best, dflash2_best * top, const int k) {
    __shared__ dflash2_best list[DFLASH2_THREADS];
    __shared__ int n_list;
    __shared__ dflash2_best sel[DFLASH2_MAX_K];

    dflash2_best cur[DFLASH2_SPREAD*DFLASH2_LIST/DFLASH2_THREADS];
#pragma unroll
    for (int i = 0; i < DFLASH2_SPREAD*DFLASH2_LIST/DFLASH2_THREADS; ++i) {
        cur[i] = best[blockIdx.x*DFLASH2_SPREAD*DFLASH2_LIST + i*DFLASH2_THREADS + threadIdx.x];
    }
    dflash2_select(cur, sel, list, n_list, k);
    if (threadIdx.x < k) {
        top[blockIdx.x*k + threadIdx.x] = sel[threadIdx.x];
    }
}

// one thread per (predecessor, candidate) pair. Only the first k*(k + 1) values of a row are written
static __global__ void dflash2_score(
        const dflash2_best * top, const float * gate, const nv_bfloat16 * prev, const nv_bfloat16 * next, const int * tokens, float * dst,
        const int rank, const int k, const int block, const int n_out, const float cap) {
    extern __shared__ float4 smem[];
    float4 * s_prev = smem;
    float4 * s_next = smem + k*rank/4;

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    float   * row = dst + (int64_t) t*n_out;

    if (t % block == 0) {
        for (int i = tid; i < k*(k + 1); i += blockDim.x) {
            row[i] = 0.0f;
        }
        return;
    }

    const auto load = [](const nv_bfloat16 * p, const float4 & g) {
        const float2 a = __bfloat1622float2(((const nv_bfloat162 *) p)[0]);
        const float2 b = __bfloat1622float2(((const nv_bfloat162 *) p)[1]);
        return make_float4(a.x*g.x, a.y*g.y, b.x*g.z, b.y*g.w);
    };
#pragma unroll 4
    for (int i = tid; i < k*rank/4; i += blockDim.x) {
        const int j = i/(rank/4);
        const int r = i%(rank/4)*4;
        const int p = t % block == 1 ? tokens[t - 1] : top[(t - 1)*k + j].id;
        s_prev[i] = load(prev + (int64_t) p*rank + r, *(const float4 *) (gate + t*rank + r));
        s_next[r/4*k + j] = load(next + (int64_t) top[t*k + j].id*rank + r, { 1.0f, 1.0f, 1.0f, 1.0f });
    }
    __syncthreads();

    if (tid >= k*k) {
        return;
    }
    const int i = tid/k;
    const int j = tid%k;
    float s = 0.0f;
    for (int r = 0; r < rank/4; ++r) {
        const float4 a = s_prev[i*(rank/4) + r];
        const float4 b = s_next[r*k + j]; // the lanes of a warp read neighbors
        s += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    const dflash2_best c = top[t*k + j];
    s += c.v;
    row[k + tid] = cap > 0.0f ? cap*tanhf(s/cap) : s;
    if (i == 0) {
        row[j] = (float) c.id;
    }
}

bool ggml_cuda_op_dflash2_lattice_supported(const ggml_tensor * dst) {
    const int64_t k = ggml_get_op_params_i32(dst, 1);
    return k <= DFLASH2_MAX_K && k*dst->src[1]->ne[0] <= 4096 && dst->src[1]->ne[0] % 4 == 0 && dst->src[0]->ne[0] <= 1024*DFLASH2_GROUP;
}

void ggml_cuda_op_dflash2_lattice(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * gate   = dst->src[1];

    const int   n_vocab  = logits->ne[0];
    const int   n_tokens = logits->ne[1];
    const int   rank     = gate->ne[0];
    const int   block    = ggml_get_op_params_i32(dst, 0);
    const int   k        = ggml_get_op_params_i32(dst, 1);
    const float cap      = ggml_get_op_params_f32(dst, 2);

    ggml_cuda_pool_alloc<dflash2_best> top(ctx.pool(), n_tokens*k);

    if (dst->src[5]) { // partial logits
        const ggml_tensor * w = dst->src[5];
        const uint32_t units  = ggml_get_op_params_i32(dst, 3);
        const int n_groups    = (n_vocab + DFLASH2_GROUP_P - 1)/DFLASH2_GROUP_P;

        ggml_cuda_pool_alloc<dflash2_best> maxima(ctx.pool(), n_groups*n_tokens);
        ggml_cuda_pool_alloc<dflash2_best> best(ctx.pool(), n_tokens*DFLASH2_SPREAD*DFLASH2_LIST);
        ggml_cuda_pool_alloc<float>        threshold(ctx.pool(), n_tokens);

        std::vector<int> rest;
        for (int u = 0; u < w->ne[0]/256; ++u) {
            if (!(units >> u & 1)) {
                rest.push_back(u);
            }
        }
        GGML_ASSERT(rest.size() == DFLASH2_REST && n_groups <= DFLASH2_MAX_GROUPS);
        if (!ctx.dflash2_rows || ctx.dflash2_rows->w != w->data) {
            const ggml_dflash2_column * columns;
            memcpy(&columns, dst->op_params + 4, sizeof(columns));
            ctx.dflash2_rows = dflash2_make_shortlist(w, rest, columns);
        }
        ggml_cuda_pool_alloc<float> coef(ctx.pool(), n_tokens*8);

        const dflash2_shortlist & sl = *ctx.dflash2_rows;
        dflash2_rest_args args = { (const char *) w->data, (const float *) dst->src[6]->data, sl.rows, sl.columns, coef.get(), {}, (int) w->ne[0]/256, {}, w->ne[1] };
        std::copy(sl.scale, sl.scale + 6, args.scale);
        std::copy(rest.begin(), rest.end(), args.units);

        dflash2_project<<<n_tokens, DFLASH2_THREADS, 0, ctx.stream()>>>(args, coef.get());
        ggml_cuda_u4_mul_mat_part(ctx, dst->src[0], units, sl.rows, coef.get(), maxima.get());
        dflash2_threshold<<<n_tokens, DFLASH2_THREADS, 0, ctx.stream()>>>(maxima.get(), threshold.get(), n_groups, block);
        dflash2_complete<<<dim3(DFLASH2_SPREAD, n_tokens), DFLASH2_THREADS, 0, ctx.stream()>>>(
                (const float *) logits->data, maxima.get(), threshold.get(), args, best.get(), n_vocab, n_groups);
        dflash2_merge<<<n_tokens, DFLASH2_THREADS, 0, ctx.stream()>>>(best.get(), top.get(), k);
    } else {
        const int n_groups = (n_vocab + DFLASH2_GROUP - 1)/DFLASH2_GROUP;
        const int n_total  = n_groups*n_tokens;
        const int warps    = DFLASH2_THREADS/32;

        ggml_cuda_pool_alloc<dflash2_best> maxima(ctx.pool(), n_total);
        dflash2_group_max<<<std::min(512, (n_total + warps - 1)/warps), DFLASH2_THREADS, 0, ctx.stream()>>>(
                (const float *) logits->data, maxima.get(), n_vocab, n_groups, n_total);
        dflash2_top_k<<<n_tokens, DFLASH2_THREADS, 0, ctx.stream()>>>(
                (const float *) logits->data, maxima.get(), top.get(), n_vocab, n_groups, k);
    }
    dflash2_score<<<n_tokens, DFLASH2_THREADS, 2*k*rank*sizeof(float), ctx.stream()>>>(
            top.get(), (const float *) gate->data, (const nv_bfloat16 *) dst->src[2]->data, (const nv_bfloat16 *) dst->src[3]->data,
            (const int *) dst->src[4]->data, (float *) dst->data, rank, k, block, (int) dst->ne[0], cap);
    CUDA_CHECK(cudaGetLastError());
}

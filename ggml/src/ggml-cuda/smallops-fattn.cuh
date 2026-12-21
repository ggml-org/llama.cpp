#pragma once

// Flash attention on a q8_0 KV cache: 2 K/V heads per row of 256 values, 16 query heads per K/V head, head size 128.
// The cache is read as q8_0 (no separate pass to f16), one warp owns one query row with its 16 heads.
// A block handles W query rows on one chunk of the cache and writes partial sums, smallops_attn_combine adds them up.

#include "common.cuh"
#include "cp-async.cuh"

#include <algorithm>
#include <cfloat>

#define SO_D      128              // head size
#define SO_ROT_K  128              // width of the Hadamard rotation of Q and K
#define SO_ROT_V  64               // and of V
#define SO_HEADS  16               // query heads per K/V head
#define SO_ROW    272              // bytes per cache row: 2 heads * 4 q8_0 blocks * 34
#define SO_RAW    144              // bytes copied per head row: 136 bytes padded to 16 byte units
#define SO_NB     64               // cache rows per softmax batch
#define SO_STRIDE_K (SO_D + 16)      // values per K tile row, 16 bytes off a multiple of 128 so that the rows of one load hit different memory banks
#define SO_STRIDE_V (SO_D + 8)     // values per V tile row
#define SO_LOG2E  1.4426950408889634f // KQ is kept in units of log2, exp2f is a single instruction
#define SO_W      4                // query rows per block

// K is used as stored (int8) against Q as 16 bit integers in two int8 planes, so KQ has no error besides the rounding of Q and the f32 sums.
static __device__ __forceinline__ void so_mma_s8(int * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// f16 sums have twice the throughput of f32 sums here, they only span one batch
static __device__ __forceinline__ void so_mma_f16(uint32_t * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool trans>
static __device__ __forceinline__ void so_ldmatrix(uint32_t * b, const void * p) {
    const unsigned int ptr = ggml_cuda_cvta_generic_to_shared((void *) p);
    if constexpr (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ptr));
    }
}

static __device__ __forceinline__ uint32_t so_pack(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ float2 so_unpack(const uint32_t x) {
    return __half22float2(*(const half2 *) &x);
}

// Hadamard transform of each N consecutive values, N = 64 or 128; thread l holds the values 4*l .. 4*l + 3
template <int N>
static __device__ __forceinline__ void so_fwht(float * r, const int lane) {
    const float a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
    constexpr float scale = N == 64 ? 0.125f : 0.08838834764831845f; // 1/sqrt(N)
    r[0] = scale*(a + c);
    r[1] = scale*(b + d);
    r[2] = scale*(a - c);
    r[3] = scale*(b - d);
#pragma unroll
    for (int h = 1; h < N/4; h *= 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, r[k], h);
            r[k] = (lane & h) == 0 ? r[k] + o : o - r[k];
        }
    }
}

struct so_tile {
    __align__(16) int8_t K[SO_NB*SO_STRIDE_K];
    __align__(16) half   V[SO_NB*SO_STRIDE_V];
    __align__(16) float  d[4][SO_NB]; // scales of K per block of 32 values
};

// The 16 query heads of one row and K/V head as integers in two int8 planes: value = 256*q[0] + q[1], times s.
// Each thread reads its MMA fragments: thread l has the heads l/4 and l/4 + 8 and of each 16 values 4*(l%4) .. 4*(l%4) + 3.
struct so_query {
    uint4 q[2][4][32]; // plane, 32 values of K, thread
    float s[16];
};

// one batch of q8_0 head rows -> aligned int8 values and scales of K, f16 values of V
// All loads come first: the compiler cannot move a load over a store that may alias, and one after the other they take several times longer.
template <int W>
static __device__ __forceinline__ void so_unpack_rows(const char * raw_K, const char * raw_V, const int off, so_tile & tile) {
    constexpr int n = SO_NB/(8*W);
    const int j = threadIdx.x % 4, row0 = threadIdx.x/4;
    uint32_t w[2][n][4][3];
    uint16_t d[2][n][4];
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
        for (int r = 0; r < n; ++r) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const char * blk = (kv ? raw_V : raw_K) + (row0 + r*8*W)*SO_RAW + off + 34*b;
                const uint32_t * p = (const uint32_t *) (blk + 2*(b%2) + 8*j); // the values of even blocks start in the middle of a word
                w[kv][r][b][0] = p[0];
                w[kv][r][b][1] = p[1];
                w[kv][r][b][2] = b%2 ? 0 : p[2];
                d[kv][r][b]    = *(const uint16_t *) blk;
            }
        }
    }
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
#pragma unroll
        for (int r = 0; r < n; ++r) {
            const int row = row0 + r*8*W;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t * p = w[kv][r][b];
                const uint32_t q[2] = { b%2 ? p[0] : __funnelshift_r(p[0], p[1], 16), b%2 ? p[1] : __funnelshift_r(p[1], p[2], 16) };
                const uint32_t dd = d[kv][r][b]*0x10001u;
                if (kv == 0) {
                    *(uint2 *) (tile.K + row*SO_STRIDE_K + 32*b + 8*j) = make_uint2(q[0], q[1]);
                    if (j == 0) {
                        tile.d[b][row] = __half2float(__low2half(*(const half2 *) &dd));
                    }
                    continue;
                }
                // 0x6400 + x is 1024 + x as f16 for 0 <= x < 256, so the values become f16 without a conversion; the product is rounded once
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t x = __byte_perm(q[k/2] ^ 0x80808080u, 0x64646464u, k%2 ? 0x7372 : 0x7170);
                    const half2    y = __hmul2(__hsub2(*(const half2 *) &x, __float2half2_rn(1152.0f)), *(const half2 *) &dd);
                    h[k] = *(const uint32_t *) &y;
                }
                *(uint4 *) (tile.V + row*SO_STRIDE_V + 32*b + 8*j) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

// copies the 9 units of 16 bytes of each head row of a batch: the first 8 by 8 threads next to each other, the last ones in an extra round
// (constant trip counts and offsets, because this runs between the MMAs of every batch)
template <int W>
static __device__ __forceinline__ void so_fetch(const char * src, char * raw) {
    const int tid = threadIdx.x;
    const unsigned int dst0 = ggml_cuda_cvta_generic_to_shared(raw);
    const unsigned int dst  = dst0 + (tid/8)*SO_RAW + 16*(tid%8);
    const char       * src1 = src  + (tid/8)*SO_ROW + 16*(tid%8);
#pragma unroll
    for (int k = 0; k < SO_NB/(4*W); ++k) {
        cp_async_cg_16<0>(dst + k*4*W*SO_RAW, src1 + k*4*W*SO_ROW);
    }
    if (tid < SO_NB) {
        cp_async_cg_16<0>(dst0 + tid*SO_RAW + 128, src + tid*SO_ROW + 128);
    }
}

// grid: x = chunk of the cache, y = group of W query rows, z = K/V head
// parts: [chunk][query row][32 heads][128], meta: (max, sum) per [chunk][query row][32 heads]
template <int W>
__launch_bounds__(32*W, 8/W)
static __global__ void smallops_attn(
        const so_query * Q, const char * K, const char * V, const half * mask, const int64_t mask_stride,
        float * parts, float2 * meta, const int n_rows, const int n_batches, const float scale) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x % 32;
    const int head = blockIdx.z;
    const int row  = blockIdx.y*W + threadIdx.x/32;
    const bool active = row < n_rows;

    __shared__ __align__(16) char raw_K[SO_NB*SO_RAW];
    __shared__ __align__(16) char raw_V[SO_NB*SO_RAW];
    __shared__ so_tile tile;

    const int off   = 8*head;  // head 1 starts 136 bytes into the row, its 16 byte units at 128
    const int k_beg = (int64_t) n_batches* blockIdx.x     /gridDim.x;
    const int k_end = (int64_t) n_batches*(blockIdx.x + 1)/gridDim.x;

    K    += 128*head;
    V    += 128*head;
    mask += (active ? row : 0)*mask_stride;

    so_fetch<W>(K + (int64_t) k_beg*SO_NB*SO_ROW, raw_K);
    so_fetch<W>(V + (int64_t) k_beg*SO_NB*SO_ROW, raw_V);

    half2 m[SO_NB/8];
    const auto load_mask = [&](const int kb) {
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            m[t] = *(const half2 *) (mask + kb*SO_NB + 8*t + 2*(lane%4));
        }
    };
    load_mask(k_beg);

    uint32_t q_hi[4][4];
    uint32_t q_lo[4][4];
    float    q_scale[2];
    {
        const so_query & Qr = Q[(active ? row : 0)*2 + head];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            *(uint4 *) q_hi[b] = Qr.q[0][b][lane];
            *(uint4 *) q_lo[b] = Qr.q[1][b][lane];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            q_scale[i] = scale*SO_LOG2E*Qr.s[lane/4 + 8*i];
        }
    }

    float acc[SO_D/8][4] = {};
    float vmax[2] = { -INFINITY, -INFINITY };
    float vsum[2] = { 0.0f, 0.0f };

    for (int kb = k_beg; kb < k_end; ++kb) {
        cp_async_wait_all();
        __syncthreads();
        so_unpack_rows<W>(raw_K, raw_V, off, tile);
        __syncthreads();

        float c[SO_NB/8][4] = {};
        if (kb + 1 < k_end) {
            so_fetch<W>(K + (int64_t) (kb + 1)*SO_NB*SO_ROW, raw_K);
            so_fetch<W>(V + (int64_t) (kb + 1)*SO_NB*SO_ROW, raw_V);
        }
        if (!active) {
            continue;
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int t0 = 0; t0 < SO_NB/8; t0 += 2) { // rows 8*t0 .. 8*t0 + 15
                int hi[2][4] = {}, lo[2][4] = {};
                uint32_t k[4];
                so_ldmatrix<false>(k, tile.K + (8*t0 + lane%8 + 8*(lane/16))*SO_STRIDE_K + 32*b + 16*((lane/8)%2));
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    so_mma_s8(hi[t], q_hi[b], k + 2*t);
                    so_mma_s8(lo[t], q_lo[b], k + 2*t);
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float2 d = *(const float2 *) (tile.d[b] + 8*(t0 + t) + 2*(lane%4));
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        c[t0 + t][e] += (e%2 ? d.y : d.x)*(float) ((hi[t][e] << 8) + lo[t][e]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            const float2 mf = __half22float2(m[t]);
            c[t][0] = c[t][0]*q_scale[0] + SO_LOG2E*mf.x;
            c[t][1] = c[t][1]*q_scale[0] + SO_LOG2E*mf.y;
            c[t][2] = c[t][2]*q_scale[1] + SO_LOG2E*mf.x;
            c[t][3] = c[t][3]*q_scale[1] + SO_LOG2E*mf.y;
        }
        if (kb + 1 < k_end) {
            load_mask(kb + 1);
        }

        float mx[2] = { vmax[0], vmax[1] };
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
            mx[0] = fmaxf(mx[0], fmaxf(c[t][0], c[t][1]));
            mx[1] = fmaxf(mx[1], fmaxf(c[t][2], c[t][3]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xFFFFFFFF, mx[i], 2));
            const float s = vmax[i] > -INFINITY ? exp2f(vmax[i] - mx[i]) : 0.0f;
            vmax[i] = mx[i];
            // nothing visible yet: exp(-inf) = 0; the weights go up to 16 to lose less at the lower end of the f16 range
            mx[i]   = mx[i] > -INFINITY ? mx[i] - 4.0f : 0.0f;
            if (s != 1.0f) { // new maximum, rare after the first batches
                vsum[i] *= s;
#pragma unroll
                for (int n = 0; n < SO_D/8; ++n) {
                    acc[n][2*i + 0] *= s;
                    acc[n][2*i + 1] *= s;
                }
            }
        }

        uint32_t p[SO_NB/16][4];
#pragma unroll
        for (int t = 0; t < SO_NB/8; ++t) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float x = exp2f(c[t][2*i + 0] - mx[i]);
                const float y = exp2f(c[t][2*i + 1] - mx[i]);
                vsum[i] += x + y;
                p[t/2][2*(t%2) + i] = so_pack(x, y);
            }
        }

#pragma unroll
        for (int n = 0; n < SO_D/8; n += 2) {
            uint32_t s[2][2] = {};
#pragma unroll
            for (int k = 0; k < SO_NB/16; ++k) {
                uint32_t v[4];
                so_ldmatrix<true>(v, tile.V + (16*k + lane%16)*SO_STRIDE_V + 8*(n + lane/16));
                so_mma_f16(s[0], p[k], v);
                so_mma_f16(s[1], p[k], v + 2);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 x = so_unpack(s[u][i]);
                    acc[n + u][2*i + 0] += x.x;
                    acc[n + u][2*i + 1] += x.y;
                }
            }
        }
    }

    if (!active) {
        return;
    }
    const int64_t i0 = ((int64_t) blockIdx.x*n_rows + row)*2*SO_HEADS + head*SO_HEADS + lane/4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float sum = vsum[i] + __shfl_xor_sync(0xFFFFFFFF, vsum[i], 1);
        const float all = sum     + __shfl_xor_sync(0xFFFFFFFF, sum,     2);
        if (lane % 4 == 0) {
            meta[i0 + 8*i] = make_float2(vmax[i], all);
        }
#pragma unroll
        for (int n = 0; n < SO_D/8; ++n) {
            *(float2 *) (parts + (i0 + 8*i)*SO_D + 8*n + 2*(lane%4)) = make_float2(acc[n][2*i], acc[n][2*i + 1]);
        }
    }
}

// sums the parts of head i, undoes the Hadamard rotation of V and applies the sigmoid gate: r = H(VKQ)*sigmoid(gate)
template <bool gated>
static __device__ __forceinline__ void so_combine(
        const float4 * parts, const float2 * meta, const float4 * gate, const int i, const int n_heads, const int n_chunks, const int lane, float * r) {
    float4 g = {};
    if constexpr (gated) {
        g = gate[i*32 + lane];
    }
    // sums relative to the largest KQ so far
    float mx  = -FLT_MAX;
    float sum = 0.0f;
    r[0] = r[1] = r[2] = r[3] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < n_chunks; ++c) {
        const float2 ms = meta [ (int64_t) c*n_heads + i];
        const float4 x  = parts[((int64_t) c*n_heads + i)*32 + lane];
        const float  m1 = fmaxf(mx, ms.x);
        const float  s0 = exp2f(mx   - m1);
        const float  s1 = exp2f(ms.x - m1);
        mx   = m1;
        sum  = s0*sum  + s1*ms.y;
        r[0] = s0*r[0] + s1*x.x;
        r[1] = s0*r[1] + s1*x.y;
        r[2] = s0*r[2] + s1*x.z;
        r[3] = s0*r[3] + s1*x.w;
    }
    const float scale = 1.0f/(sum != 0.0f ? sum : 1.0f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        r[k] *= scale;
    }
    so_fwht<SO_ROT_V>(r, lane);
    if constexpr (gated) {
        r[0] *= 1.0f/(1.0f + expf(-g.x));
        r[1] *= 1.0f/(1.0f + expf(-g.y));
        r[2] *= 1.0f/(1.0f + expf(-g.z));
        r[3] *= 1.0f/(1.0f + expf(-g.w));
    }
}

// one head per warp
template <bool gated>
__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine(
        const float4 * parts, const float2 * meta, const float4 * gate, float4 * dst, const int n_heads, const int n_chunks) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x % 32;
    const int i    = blockIdx.x*8 + threadIdx.x/32;
    if (i < n_heads) {
        float r[4];
        so_combine<gated>(parts, meta, gate, i, n_heads, n_chunks, lane, r);
        dst[i*32 + lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
}

static int so_attn_chunks(const int n_rows, const int n_batches) {
    const int groups = 2*((n_rows + SO_W - 1)/SO_W);
    // two blocks fit on an SM, but more chunks also mean more partial sums to write and add up
    const int blocks = groups*n_batches >= 480 ? 160 : 80;
    return std::max(1, std::min(n_batches, blocks/groups));
}

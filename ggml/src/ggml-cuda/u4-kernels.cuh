#pragma once

// Kernels for GGML_TYPE_Q4_U (layout: see ggml.h), self-contained so that the lab programs can include them.
// The weight nibbles are stored as A fragments of the INT4 m16n8k64 MMA. Activations become integers of 4*P bits (12 or 16)
// with one scale per 256 values and are split into P nibble planes, which are the B fragments. All int32 sums are exact: |sum| <= 256*8*32768.
// Rounding noise: at 12 bits its variance is at most 8*(127/2047)^2 = 3% of that of q8_0 activations (a scale per 32 values, 8 bits),
// whatever the activations are, because the largest value of a unit is also the largest of one of its 8 blocks.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

static constexpr int U4_MAX_MATS = 10;

// 256 values of 8 columns as P nibble planes
template <int P>
struct u4_act {
    int4   q[P][2][32]; // B fragments: plane, values 0-127 or 128-255, lane
    float4 s[4];        // lane % 4, for the columns 2t and 2t + 1: both scales, both sums of the values
    float2 la[4];       // and the dot products with the LoRA A vector
};

// matrices with the same activations: the rows of all of them are one index space
struct u4_mats {
    const char * w[U4_MAX_MATS];
    float      * dst[U4_MAX_MATS];
    int          tiles[U4_MAX_MATS]; // rows/16
    int          n;

    // part: the product of some units plus an estimate of the others, and the largest result of each block (64 rows) for each column
    struct u4_max       * maxima; // [blocks, ncol]
    const struct u4_row * rows;
    const float         * coef;   // [8, ncol]
    int                   n_units;
    uint8_t               units[32];
};

// estimate for a row: bias + sum_i dir[i]*coef[i]
struct __align__(8) u4_row {
    half   bias;
    int8_t dir[6];
};

static __device__ __forceinline__ float u4_estimate(const u4_row & r, const float (&coef)[6]) {
    float f = __half2float(r.bias);
#pragma unroll
    for (int i = 0; i < 6; i++) {
        f += r.dir[i]*coef[i];
    }
    return f;
}

struct u4_max {
    float v;
    int   id;
};

// the same strict order everywhere, or a tie could drop a group that holds a top-k value
static __device__ __forceinline__ bool u4_greater(const u4_max a, const u4_max b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
}

// sum over the lanes with the same lane % N
template <int N>
static __device__ __forceinline__ float u4_lane_sum(float x) {
#pragma unroll
    for (int o = N; o < 32; o <<= 1) {
        x += __shfl_xor_sync(0xFFFFFFFF, x, o);
    }
    return x;
}

// One warp quantizes 256 values of one column. Lane (j, word, t) packs one word of each plane:
// v[0..3] are the values 64j + 16word + 4t + {0..3} and v[4..7] the 4 values 32 further. The column becomes v*scale.
static __device__ __forceinline__ int u4_offset(const int lane) {
    return (lane/8)*64 + ((lane/4)%2)*16 + (lane%4)*4;
}

template <int P>
static __device__ __forceinline__ void u4_quant(const float (&v)[8], const float scale, const float * lora_a, u4_act<P> & y, const int n) {
    const int lane = threadIdx.x, j = lane/8, word = (lane/4)%2, t = lane%4;
    float amax = 0.0f, la = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    constexpr float qmax = (1 << (4*P - 1)) - 1;
    const float s = amax/qmax, is = amax > 0.0f ? qmax/amax : 0.0f;
    int q[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        q[i] = (int) rintf(v[i]*is);
        sum += q[i];
    }
    if (lora_a) {
        const float4 a = *(const float4 *) (lora_a + u4_offset(lane)), b = *(const float4 *) (lora_a + u4_offset(lane) + 32);
        la = v[0]*a.x + v[1]*a.y + v[2]*a.z + v[3]*a.w + v[4]*b.x + v[5]*b.y + v[6]*b.z + v[7]*b.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
        la  += __shfl_xor_sync(0xFFFFFFFF, la,  o);
    }
    // byte i of word p: plane p of q[i] (low) and q[i + 4] (high)
    uint32_t even[4], odd[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t lo = q[i], hi = q[i + 4];
        even[i] = (lo & 0x0F0F)        | ((hi & 0x0F0F) << 4); // planes 0 and 2
        odd[i]  = ((lo >> 4) & 0x0F0F) | (hi & 0xF0F0);        // planes 1 and 3
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
        const uint32_t * w = p%2 ? odd : even;
        ((uint32_t *) &y.q[p][j/2][n*4 + t])[2*(j%2) + word] =
            __byte_perm(w[0] | w[1] << 16, w[2] | w[3] << 16, p/2 ? 0x7531 : 0x6420);
    }
    if (lane == 0) {
        float * s01 = (float *) &y.s[n/2] + n%2;
        s01[0] = scale*s;
        s01[2] = scale*s*(float) sum;
        ((float *) y.la)[n] = scale*la;
    }
}

// act: [set of ncg column groups][unit][column group], a set is what one block of the mul_mat kernel reads.
template <int P>
static __device__ __forceinline__ void u4_store(const float (&v)[8], const float * lora_a, u4_act<P> * act, const int u, const int c, const int nu, const int ncg) {
    const int cg = c/8;
    u4_quant(v, 1.0f, lora_a ? lora_a + u*256 : nullptr, act[((int64_t) (cg/ncg)*nu + u)*ncg + cg%ncg], c%8);
}

template <int P>
static __global__ void __launch_bounds__(256) u4_quantize(
        const float * x, const int64_t stride, const float * lora_a, u4_act<P> * act, const int nu, const int ncg, const int ncol) {
    const int u = blockIdx.x, c = blockIdx.y*8 + threadIdx.y;
    float v[8] = {};
    if (c < ncol) {
        x += c*stride + u*256 + u4_offset(threadIdx.x);
        ((float4 *) v)[0] = *(const float4 *) x;
        ((float4 *) v)[1] = *(const float4 *) (x + 32);
    }
    u4_store(v, lora_a, act, u, c, nu, ncg);
}

// The first weights a matmul loads: units 0 .. units - 1 of the first tiles. The kernel in front of it brings them into L2,
// because it leaves the memory idle.
struct u4_first {
    u4_mats mats;
    bool    swiglu;
    int     tiles;
    int     units;
    int     nu;
};

static constexpr int U4_LINE = 128; // bytes per prefetch

static __device__ __forceinline__ void u4_prefetch(const u4_first & f, const int line) {
    const int per = f.units*(2048/U4_LINE);
    int im = 0, tile = line/per;
    if (tile >= f.tiles) {
        return;
    }
    if (f.swiglu) {
        im    = tile % 2;
        tile /= 2;
    } else {
        while (tile >= f.mats.tiles[im]) {
            tile -= f.mats.tiles[im++];
        }
    }
    asm volatile("prefetch.global.L2 [%0];" :: "l"(f.mats.w[im] + (int64_t) tile*f.nu*2048 + line%per*U4_LINE));
}

static __device__ __forceinline__ int4 u4_load(const int4 * p) { // bypasses L1: the weights are read once
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// c += a*b, only the plane with the sign bits is signed
template <bool b_signed>
static __device__ __forceinline__ void u4_mma(int (&c)[4], const int4 & a, const int b0, const int b1) {
    if constexpr (b_signed) {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
}

// Block: ncg column groups and nv*nt tiles of 16 rows, nt tiles per warp share the activation loads. The nw warps of a tile group split the units.
// swiglu: dst = silu(mat 0)*(mat 1), half of the nt tiles belong to each matrix.
// lora:   dst += lora_b*(lora_a*x), only with one matrix.
// clamp:  no effect on the result. It stops the compiler from keeping a pointer per load, which decides how many blocks fit into an SM.
template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu, bool lora, bool part = false>
static __global__ void __launch_bounds__(nw*nv*32) u4_mul_mat(
        const __grid_constant__ u4_mats mats, const u4_act<P> * act, const float * lora_b, const float lora_scale, const int nu, const int ncol) {
    extern __shared__ float shmem[];
    constexpr int nr = swiglu ? nt/2 : nt;
    constexpr int ns = nt*ncg*4;

    const int lane = threadIdx.x, g = lane/4, t = lane%4, iw = threadIdx.y%nw, iv = threadIdx.y/nw;

    int im = 0, tile0 = blockIdx.y;
    while (tile0 >= (mats.tiles[im] + nr*nv - 1)/(nr*nv)) {
        tile0 -= (mats.tiles[im++] + nr*nv - 1)/(nr*nv);
    }
    tile0 = (tile0*nv + iv)*nr;
    const int tiles = mats.tiles[im];

    act += (int64_t) blockIdx.x*nu*ncg;

    const int4     * xq[nt];
    const uint32_t * xd[nt];
    const uint8_t  * xm[nt];
    float lb[nt][2];
#pragma unroll
    for (int k = 0; k < nt; k++) {
        const int     tile = min(tile0 + k%nr, tiles - 1);
        const char  * w    = mats.w[swiglu ? k/nr : im];
        const int64_t size = (int64_t) tiles*nu*16;
        const int64_t i    = (int64_t) tile*nu*16 + g;
        xq[k] = (const int4     *) w + (int64_t) tile*nu*128 + lane;
        xd[k] = (const uint32_t *) (w + size*128) + i;
        xm[k] = (const uint8_t  *) (w + size*132) + i;
        if constexpr (lora) {
            lb[k][0] = lora_scale*lora_b[tile*16 + g];
            lb[k][1] = lora_scale*lora_b[tile*16 + g + 8];
        }
    }

    float sum[nt][ncg][4];
    float * fsum = &sum[0][0][0];
#pragma unroll
    for (int i = 0; i < ns; i++) {
        fsum[i] = 0.0f;
    }

    for (int iu = iw; iu < (part ? mats.n_units : nu); iu += nw) {
        const int u = part ? mats.units[iu] : iu;
        int4 x[nt][4];
#pragma unroll
        for (int k = 0; k < nt; k++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[k][j] = u4_load(xq[k] + (int64_t) (clamp ? min(u, nu - 1) : u)*128 + j*32);
            }
        }

        // w = d*q - dmin*m = d*(q - 8) + (8*d - dmin*m), the stored nibbles are q - 8
        float d[nt][2], m[nt][2];
#pragma unroll
        for (int k = 0; k < nt; k++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const half2 dm = *(const half2 *) (xd[k] + u*16 + 8*r);
                d[k][r] = __low2float(dm);
                m[k][r] = fmaf(8.0f, d[k][r], -__high2float(dm)*(float) xm[k][u*16 + 8*r]);
            }
        }

#pragma unroll
        for (int c = 0; c < ncg; c++) {
            const u4_act<P> & y = act[(int64_t) u*ncg + c];
            int4 b[P][2];
#pragma unroll
            for (int p = 0; p < P; p++) {
                b[p][0] = y.q[p][0][lane];
                b[p][1] = y.q[p][1][lane];
            }
            const float4 s = y.s[t];
            float2 la;
            if constexpr (lora) {
                la = y.la[t];
            }
#pragma unroll
            for (int k = 0; k < nt; k++) {
                int q[4] = {0, 0, 0, 0};
#pragma unroll
                for (int p = P - 1; p >= 0; p--) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        q[i] <<= 4;
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int4 & bj = b[p][j/2];
                        if (p == P - 1) {
                            u4_mma<true >(q, x[k][j], j%2 ? bj.z : bj.x, j%2 ? bj.w : bj.y);
                        } else {
                            u4_mma<false>(q, x[k][j], j%2 ? bj.z : bj.x, j%2 ? bj.w : bj.y);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float & f = sum[k][c][i];
                    f += d[k][i/2]*((i%2 ? s.y : s.x)*(float) q[i]) + m[k][i/2]*(i%2 ? s.w : s.z);
                    if constexpr (lora) {
                        f += lb[k][i/2]*(i%2 ? la.y : la.x);
                    }
                }
            }
        }
    }

    if (iw > 0) {
#pragma unroll
        for (int i = 0; i < ns; i++) {
            shmem[((iv*(nw - 1) + iw - 1)*ns + i)*32 + lane] = fsum[i];
        }
    }
    if (nw > 1) {
        __syncthreads();
    }
    if (iw > 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ns*(nw - 1); i++) {
        fsum[i%ns] += shmem[(iv*(nw - 1)*ns + i)*32 + lane];
    }

    if constexpr (part) {
#pragma unroll
        for (int c = 0; c < ncg*2; c++) {
            const int col = min(8*(blockIdx.x*ncg + c/2) + 2*t + c%2, ncol - 1);
            float coef[6];
            *(float4 *) coef       = *(const float4 *) (mats.coef + col*8);
            *(float2 *) (coef + 4) = *(const float2 *) (mats.coef + col*8 + 4);
#pragma unroll
            for (int k = 0; k < nr*2; k++) {
                sum[k/2][c/2][k%2*2 + c%2] += u4_estimate(mats.rows[min(tile0 + k/2, tiles - 1)*16 + g + 8*(k%2)], coef);
            }
        }
    }

    float * dst = mats.dst[im];
#pragma unroll
    for (int k = 0; k < nr; k++) {
#pragma unroll
        for (int c = 0; c < ncg; c++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = 8*(blockIdx.x*ncg + c) + 2*t + i%2;
                if (col < ncol && tile0 + k < tiles) {
                    float f = sum[k][c][i];
                    if constexpr (swiglu) {
                        f = f/(1.0f + expf(-f))*sum[nr + k][c][i];
                    }
                    dst[(int64_t) col*tiles*16 + (tile0 + k)*16 + g + 8*(i/2)] = f;
                }
            }
        }
    }

    if constexpr (part) {
#pragma unroll
        for (int c = 0; c < ncg; c++) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                u4_max m = { -INFINITY, 0x7fffffff };
#pragma unroll
                for (int k = 0; k < 2*nr; k++) {
                    const u4_max x = { sum[k/2][c][k%2*2 + i], (tile0 + k/2)*16 + g + 8*(k%2) };
                    m = tile0 + k/2 < tiles && u4_greater(x, m) ? x : m;
                }
#pragma unroll
                for (int o = 4; o < 32; o *= 2) {
                    const u4_max x = { __shfl_xor_sync(0xFFFFFFFF, m.v, o), __shfl_xor_sync(0xFFFFFFFF, m.id, o) };
                    m = u4_greater(x, m) ? x : m;
                }
                const int col = 8*(blockIdx.x*ncg + c) + 2*t + i;
                if (g == 0 && col < ncol) {
                    mats.maxima[col*gridDim.y + blockIdx.y] = m;
                }
            }
        }
    }
}

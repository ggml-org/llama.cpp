#pragma once

// BF16 matrix times up to 16 columns for the projections of a DFlash2 drafter, self-contained so that the lab programs can include it.
// Each lane reads 8 neighboring weights of a row. That permutes the columns that the MMA sees, and the activations are permuted alike.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct bf16_act { // 64 values of 16 columns: the B fragments [columns 0-7 or 8-15][values 0-31 or 32-63][lane]
    int4 x[2][2][32];
};

static __device__ __forceinline__ int4 bf16_pack(const float4 & a, const float4 & b) {
    const nv_bfloat162 v[4] = {
        __floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w), __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w) };
    return *(const int4 *) v;
}

// values i .. i + 3 of column c
static __device__ __forceinline__ void bf16_store(bf16_act * act, const int c, const int i, const float4 & v) {
    const nv_bfloat162 p[2] = { __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w) };
    ((int2 *) &act[i/64].x[c/8][i/32%2][c%8*4 + i%32/8])[i%8/4] = *(const int2 *) p;
}

// one warp per 8 columns and 32 values
static __global__ void __launch_bounds__(256) bf16_convert(const float * x, const int64_t stride, bf16_act * act, const int nu, const int ncol) {
    const int i = blockIdx.x*8 + threadIdx.y, lane = threadIdx.x;
    const int u = i/2, half = i%2, cg = blockIdx.y, c = cg*8 + lane/4;
    if (u >= nu) {
        return;
    }
    int4 v = {};
    if (c < ncol) {
        const float4 * p = (const float4 *) (x + c*stride + u*64 + half*32 + lane%4*8);
        v = bf16_pack(p[0], p[1]);
    }
    act[u].x[cg][half][lane] = v;
}

static __device__ __forceinline__ int4 bf16_load(const int4 * p) { // bypasses L1: the weights are read once
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void bf16_mma(float (&c)[4], const int a0, const int a1, const int a2, const int a3, const int b0, const int b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Block: nt tiles of 16 rows, the nw warps split the columns. w: [nu*64, n_rows], dst: [n_rows, ncol]
template <int nt, int nw>
static __global__ void __launch_bounds__(nw*32) bf16_mul_mat(const char * w, const bf16_act * act, float * dst, const int nu, const int n_rows, const int ncol) {
    extern __shared__ float shmem[];
    constexpr int ns = nt*2*4;
    const int lane = threadIdx.x, g = lane/4, t = lane%4, iw = threadIdx.y;
    const int64_t row_size = (int64_t) nu*8; // in int4

    const int4 * wr = (const int4 *) w + (blockIdx.x*nt*16 + g)*row_size + t;

    float sum[nt][2][4] = {};
    float * fsum = &sum[0][0][0];

    for (int u = iw; u < nu; u += nw) {
        int4 a[nt][4];
#pragma unroll
        for (int k = 0; k < nt; k++) {
#pragma unroll
            for (int i = 0; i < 4; i++) { // rows g and g + 8, values 0-31 and 32-63
                a[k][i] = bf16_load(wr + (k*16 + i%2*8)*row_size + u*8 + i/2*4);
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int4 b0 = act[u].x[c][0][lane];
            const int4 b1 = act[u].x[c][1][lane];
#pragma unroll
            for (int k = 0; k < nt; k++) {
                bf16_mma(sum[k][c], a[k][0].x, a[k][1].x, a[k][2].x, a[k][3].x, b0.x, b1.x);
                bf16_mma(sum[k][c], a[k][0].y, a[k][1].y, a[k][2].y, a[k][3].y, b0.y, b1.y);
                bf16_mma(sum[k][c], a[k][0].z, a[k][1].z, a[k][2].z, a[k][3].z, b0.z, b1.z);
                bf16_mma(sum[k][c], a[k][0].w, a[k][1].w, a[k][2].w, a[k][3].w, b0.w, b1.w);
            }
        }
    }

    if (iw > 0) {
#pragma unroll
        for (int i = 0; i < ns; i++) {
            shmem[((iw - 1)*ns + i)*32 + lane] = fsum[i];
        }
    }
    __syncthreads();
    if (iw > 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < ns*(nw - 1); i++) {
        fsum[i%ns] += shmem[i*32 + lane];
    }
#pragma unroll
    for (int i = 0; i < ns; i++) {
        const int col = (i/4%2)*8 + t*2 + i%2;
        if (col < ncol) {
            dst[(int64_t) col*n_rows + (blockIdx.x*nt + i/8)*16 + g + i%4/2*8] = fsum[i];
        }
    }
}

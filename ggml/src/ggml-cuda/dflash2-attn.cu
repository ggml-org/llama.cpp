// A block holds the 4 query heads of one K/V head (one warp each, 16 tokens = one MMA tile) and a part of the cache.
// Both matmuls then use the same 32 cells in shared memory, loaded one step ahead. A second kernel adds up the parts.

#include "common-launch.cuh"
#include "cp-async.cuh"
#include "dflash2.cuh"
#include "u4-kernels.cuh"
#include "u4.cuh"

#include <algorithm>

static constexpr int DA_D     = 128; // head size
static constexpr int DA_T     = 16;  // tokens
static constexpr int DA_H     = 4;   // query heads per K/V head
static constexpr int DA_C     = 32;  // cells per step
static constexpr int DA_PARTS = 10;  // blocks per K/V head: 80 blocks for 8 K/V heads, one per SM of an RTX 3090

// smallest running maximum: finite, so that a fully masked step gives exp(-inf) = 0
static constexpr float DA_MIN = -1e30f;

struct da_tile { // one step, 16 bytes of padding per row: the 8 rows of an ldmatrix hit different memory banks
    half  k[DA_C][DA_D + 8];
    half  v[DA_C][DA_D + 8];
    half2 mask[DA_T][DA_C/2];
};

static __device__ __forceinline__ void da_mma(float * c, const uint32_t * a, const uint32_t * b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ uint32_t da_pack(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ float da_warp4_max(float x) {
    x = max(x, __shfl_xor_sync(0xffffffff, x, 1));
    return max(x, __shfl_xor_sync(0xffffffff, x, 2));
}

static __device__ __forceinline__ float da_warp4_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

struct da_args {
    const char * q; int64_t q1, q2;
    const char * k; int64_t k1, k2;
    const char * v; int64_t v1, v2;
    const char * mask; int64_t m1;
    float4 * parts; // [32 threads, DA_D/8, n_parts, n_head]: the MMA fragments of the sums, so that each store of a warp is contiguous
    float2 * meta;  // [n_parts, DA_T, n_head]: maximum and sum of the weights
    float   scale;
    int     n_tokens;
    int     n_steps;
    int     n_parts;
};

static __device__ __forceinline__ void da_load(da_tile * t, const da_args & a, const int h, const int step) {
    const int tid = threadIdx.x;
    const char * k = a.k + h*a.k2 + (int64_t) step*DA_C*a.k1;
    const char * v = a.v + h*a.v2 + (int64_t) step*DA_C*a.v1;
#pragma unroll
    for (int i = 0; i < DA_C*DA_D/8/128; ++i) {
        const int c = i*8 + tid/16; // 16 threads copy the 256 bytes of a row
        const int o = tid%16*8;
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&t->k[c][o]), k + c*a.k1 + o*2);
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&t->v[c][o]), v + c*a.v1 + o*2);
    }
#pragma unroll
    for (int i = tid; i < DA_T*DA_C/8; i += 128) {
        const int r = i/(DA_C/8);
        if (r < a.n_tokens) {
            const int o = i%(DA_C/8)*8;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&t->mask[r][o/2]), a.mask + r*a.m1 + ((int64_t) step*DA_C + o)*2);
        }
    }
}

static __global__ void __launch_bounds__(128, 1) dflash2_attn(const da_args a) {
    extern __shared__ char smem[];
    da_tile * tiles = (da_tile *) smem;

    const int part = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x%32;
    const int head = h*DA_H + threadIdx.x/32;
    const int row  = lane/4;
    const int col  = lane%4*2;

    const int step0 = part*a.n_steps/a.n_parts;
    const int step1 = (part + 1)*a.n_steps/a.n_parts;

    if (step0 < step1) {
        da_load(&tiles[0], a, h, step0);
    }

    uint32_t Q[DA_D/16][4];
#pragma unroll
    for (int i = 0; i < DA_D/16; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = row + j%2*8;
            const float * q = (const float *) (a.q + head*a.q2 + t*a.q1) + i*16 + j/2*8 + col;
            Q[i][j] = t < a.n_tokens ? da_pack(q[0], q[1]) : 0;
        }
    }

    float O[DA_D/8][4] = {};
    float m[2] = { DA_MIN, DA_MIN };
    float s[2] = { 0.0f, 0.0f };

    for (int step = step0; step < step1; ++step) {
        const da_tile * t = &tiles[(step - step0)%2];
        cp_async_wait_all();
        __syncthreads();
        if (step + 1 < step1) {
            da_load(&tiles[(step + 1 - step0)%2], a, h, step + 1);
        }

        // S = Q*K^T, 16 x 32
        float S[DA_C/8][4] = {};
#pragma unroll
        for (int i = 0; i < DA_D/16; i += 2) {
#pragma unroll
            for (int j = 0; j < DA_C/8; ++j) {
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                    : "r"(ggml_cuda_cvta_generic_to_shared((void *) &t->k[j*8 + lane%8][i*16 + lane/8*8])));
                da_mma(S[j], Q[i],     b);
                da_mma(S[j], Q[i + 1], b + 2);
            }
        }

        float mn[2] = { m[0], m[1] };
#pragma unroll
        for (int j = 0; j < DA_C/8; ++j) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 mask = __half22float2(t->mask[row + r*8][(j*8 + col)/2]);
                float * x = &S[j][r*2];
                x[0] = x[0]*a.scale + mask.x;
                x[1] = x[1]*a.scale + mask.y;
                if (row + r*8 >= a.n_tokens) {
                    x[0] = x[1] = 0.0f;
                }
                mn[r] = max(mn[r], max(x[0], x[1]));
            }
        }
        float f[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mn[r] = da_warp4_max(mn[r]);
            f[r]  = expf(m[r] - mn[r]);
            m[r]  = mn[r];
            s[r] *= f[r];
        }
#pragma unroll
        for (int i = 0; i < DA_D/8; ++i) {
            O[i][0] *= f[0];
            O[i][1] *= f[0];
            O[i][2] *= f[1];
            O[i][3] *= f[1];
        }

        uint32_t P[DA_C/16][4]; // the fragments of two 16 x 8 results are the fragment of a 16 x 16 input
#pragma unroll
        for (int j = 0; j < DA_C/8; ++j) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float p0 = expf(S[j][r*2]     - m[r]);
                const float p1 = expf(S[j][r*2 + 1] - m[r]);
                s[r] += p0 + p1;
                P[j/2][j%2*2 + r] = da_pack(p0, p1);
            }
        }

        // O += P*V, 16 x 128
#pragma unroll
        for (int j = 0; j < DA_C/16; ++j) {
#pragma unroll
            for (int i = 0; i < DA_D/8; i += 2) {
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                    : "r"(ggml_cuda_cvta_generic_to_shared((void *) &t->v[j*16 + lane%16][i*8 + lane/16*8])));
                da_mma(O[i],     P[j], b);
                da_mma(O[i + 1], P[j], b + 2);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < DA_D/8; ++i) {
        a.parts[((head*a.n_parts + part)*(DA_D/8) + i)*32 + lane] = { O[i][0], O[i][1], O[i][2], O[i][3] };
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        s[r] = da_warp4_sum(s[r]);
        if (col == 0) {
            a.meta[(head*DA_T + row + r*8)*a.n_parts + part] = { m[r], s[r] };
        }
    }
}

// dst [DA_D, n_head, n_tokens]
static __global__ void dflash2_attn_combine(const float4 * parts, const float2 * meta, float * dst, const int n_parts, const int n_head) {
    const int head  = blockIdx.x;
    const int token = blockIdx.y;
    const int i     = threadIdx.x;

    // position of value i of this row in the fragments
    const int lane = token%8*4 + i%8/2;
    const int reg  = token/8*2 + i%2;

    __shared__ float2 sm[DA_PARTS];
    if (i < n_parts) {
        sm[i] = meta[(head*DA_T + token)*n_parts + i];
    }
    __syncthreads();
    float m = DA_MIN;
    for (int p = 0; p < n_parts; ++p) {
        m = max(m, sm[p].x);
    }
    float o = 0.0f;
    float s = 0.0f;
    for (int p = 0; p < n_parts; ++p) {
        const float f = expf(sm[p].x - m);
        o += f*((const float *) &parts[((head*n_parts + p)*(DA_D/8) + i/8)*32 + lane])[reg];
        s += f*sm[p].y;
    }
    dst[(token*n_head + head)*DA_D + i] = o/s;
}

// the same, and the quantized activations of the matmul that follows: one warp per token and 256 values (2 heads)
template <int P>
static __global__ void __launch_bounds__(256) dflash2_attn_combine_quantize(
        const float4 * parts, const float2 * meta, float * dst, const int n_parts, const int n_head, u4_act<P> * act, const int nu, const int ncg, const int n_tokens) {
    const int u = blockIdx.x, token = blockIdx.y*8 + threadIdx.y;
    float v[8] = {};
    if (token < n_tokens) {
        const int off  = u4_offset(threadIdx.x);
        const int head = 2*u + off/DA_D;
        const int i    = off%DA_D;
        float2 mt[DA_PARTS], x[DA_PARTS][4]; // the values i + {0..3} and i + 32 + {0..3}
#pragma unroll
        for (int p = 0; p < DA_PARTS; ++p) {
            mt[p] = { DA_MIN, 0.0f };
            if (p < n_parts) {
                mt[p] = meta[(head*DA_T + token)*n_parts + p];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = i + j%2*2 + j/2*32;
                    x[p][j] = ((const float2 *) &parts[((head*n_parts + p)*(DA_D/8) + k/8)*32 + token%8*4 + k%8/2])[token/8];
                }
            }
        }
        float m = DA_MIN;
#pragma unroll
        for (int p = 0; p < DA_PARTS; ++p) {
            m = max(m, mt[p].x);
        }
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < DA_PARTS; ++p) {
            if (p < n_parts) {
                const float f = expf(mt[p].x - m);
                s += f*mt[p].y;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[2*j]     += f*x[p][j].x;
                    v[2*j + 1] += f*x[p][j].y;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = v[j]/s;
        }
        dst += (token*n_head + head)*DA_D + i;
        *(float4 *) dst        = ((const float4 *) v)[0];
        *(float4 *) (dst + 32) = ((const float4 *) v)[1];
    }
    u4_store(v, nullptr, act, u, token, nu, ncg);
}

bool ggml_cuda_dflash2_attn_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * m = dst->src[3];
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    const auto aligned = [](const ggml_tensor * t) { return (size_t) t->data % 16 == 0 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0; };
    return m && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && m->type == GGML_TYPE_F16 &&
        q->ne[0] == DA_D && k->ne[0] == DA_D && v->ne[0] == DA_D && q->ne[1] <= DA_T && q->ne[2] == DA_H*k->ne[2] && v->ne[2] == k->ne[2] &&
        q->ne[3] == 1 && k->ne[3] == 1 && m->ne[2]*m->ne[3] == 1 && k->ne[1] % DA_C == 0 && k->ne[1] <= 4096 && m->ne[0] == k->ne[1] &&
        q->nb[0] == sizeof(float) && aligned(k) && aligned(v) && aligned(m) && ggml_is_contiguous(dst) &&
        ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
}

void ggml_cuda_dflash2_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mm) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_tokens = q->ne[1];
    const int n_head   = q->ne[2];
    const int n_steps  = k->ne[1]/DA_C;
    const int n_parts  = std::min(DA_PARTS, n_steps);

    ggml_cuda_pool_alloc<float4> parts(ctx.pool(), (size_t) n_head*n_parts*DA_D/8*32);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_head*n_parts*DA_T);

    const da_args args = {
        (const char *) q->data, (int64_t) q->nb[1], (int64_t) q->nb[2], (const char *) k->data, (int64_t) k->nb[1], (int64_t) k->nb[2],
        (const char *) v->data, (int64_t) v->nb[1], (int64_t) v->nb[2], (const char *) m->data, (int64_t) m->nb[1],
        parts.get(), meta.get(), ggml_get_op_params_f32(dst, 0), n_tokens, n_steps, n_parts,
    };
    dflash2_attn<<<dim3(n_parts, k->ne[2]), 128, 2*sizeof(da_tile), ctx.stream()>>>(args);
    if (mm) {
        const ggml_cuda_u4_source source = [&](void * act, const int nu, const int ncg, const int n_groups) {
            ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
                dflash2_attn_combine_quantize<planes()><<<dim3(nu, n_groups), dim3(32, 8), 0, ctx.stream()>>>(
                    parts.get(), meta.get(), (float *) dst->data, n_parts, n_head, a, nu, ncg, n_tokens);
            });
        };
        ggml_cuda_u4_mul_mat(ctx, mm, &source);
    } else {
        dflash2_attn_combine<<<dim3(n_head, n_tokens), DA_D, 0, ctx.stream()>>>(parts.get(), meta.get(), (float *) dst->data, n_parts, n_head);
    }
    CUDA_CHECK(cudaGetLastError());
}

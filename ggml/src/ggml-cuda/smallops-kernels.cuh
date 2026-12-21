#pragma once

#include "smallops-fattn.cuh"
#include "u4-kernels.cuh"

struct so_rope_params {
    const int32_t * pos; // nullptr: no rope
    float theta_scale;
    float freq_scale;
    float attn_factor;
};

// x -> one q8_0 head row of 4 blocks, thread l holds the values 4*l .. 4*l + 3, same bits as quantize_f32_q8_0_block
static __device__ __forceinline__ void so_store_q8_0(const float * x, char * dst, const int lane) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int h = 1; h < 8; h *= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, h));
    }
    const float d  = amax/127;
    const float id = d ? 1.0f/d : 0.0f;

    char * blk = dst + 34*(lane/8);
    const int j = lane % 8;
    uint32_t q = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        q |= (uint32_t) ((int) roundf(x[k]*id) & 0xFF) << (8*k);
    }
    ((uint16_t *) (blk + 2 + 4*j))[0] = q;
    ((uint16_t *) (blk + 2 + 4*j))[1] = q >> 16;
    if (j == 0) {
        *(half *) blk = __float2half(d);
    }
}

// x -> the MMA fragments of one query head, thread l holds the values 4*l .. 4*l + 3
static __device__ __forceinline__ void so_store_query(const float * x, so_query & q, const int head, const int lane) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    const float inv = amax > 0.0f ? 32512.0f/amax : 0.0f;
    uint32_t hi = 0, lo = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int n = __float2int_rn(x[e]*inv);
        const int h = (n + 128) >> 8;
        hi |= (uint32_t) (h & 0xFF) << (8*e);
        lo |= (uint32_t) (n & 0xFF) << (8*e); // n - 256*h
    }
    const int k = lane/4, thread = (head%8)*4 + lane%4, word = 2*(k%2) + head/8;
    ((uint32_t *) &q.q[0][k/2][thread])[word] = hi;
    ((uint32_t *) &q.q[1][k/2][thread])[word] = lo;
    if (lane == 0) {
        q.s[head] = amax*(1.0f/32512.0f);
    }
}

// One warp per head vector of 128 values, 36 per query row: 32 of Q, 2 of K, 2 of V.
// Q: RMS norm * wq, rope, Hadamard -> integers; K: the same with wk -> q8_0 cache; V: Hadamard -> q8_0 cache
__launch_bounds__(256, 1)
static __global__ void smallops_qkv(
        const float4 * q, const float4 * k, const float4 * v, const float4 * wq, const float4 * wk,
        so_query * q_out, char * k_cache, char * v_cache, const int64_t * k_idxs, const int64_t * v_idxs,
        const so_rope_params rope, const float eps, const int n_vec) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x % 32;
    const int i    = blockIdx.x*8 + threadIdx.x/32;
    if (i >= n_vec) {
        return;
    }
    const int  row  = i / (2*SO_HEADS + 4);
    const int  h    = i % (2*SO_HEADS + 4);
    const bool is_v = h >= 2*SO_HEADS + 2;
    const bool is_k = h >= 2*SO_HEADS && !is_v;
    const int  head = is_v ? h - 2*SO_HEADS - 2 : is_k ? h - 2*SO_HEADS : h;

    const float4 * src = (is_v ? v : is_k ? k : q) + (row*(is_v || is_k ? 2 : 2*SO_HEADS) + head)*32 + lane;
    const float4  x4  = *src;
    const float4  w   = (is_k ? wk : wq)[lane];
    const int64_t idx = (is_v ? v_idxs : k_idxs)[row];
    const int32_t pos = rope.pos ? rope.pos[row] : 0;
    float x[4] = { x4.x, x4.y, x4.z, x4.w };

    if (is_v) {
        so_fwht<SO_ROT_V>(x, lane);
        so_store_q8_0(x, v_cache + idx*SO_ROW + head*(SO_ROW/2), lane);
        return;
    }

    float sum = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
    }
    const float s = rsqrtf(sum/SO_D + eps);
    x[0] = s*x[0]*w.x;
    x[1] = s*x[1]*w.y;
    x[2] = s*x[2]*w.z;
    x[3] = s*x[3]*w.w;

    if (rope.pos) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float theta = rope.freq_scale*(pos*powf(rope.theta_scale, (float) (2*lane + j/2)));
            const float c  = cosf(theta)*rope.attn_factor;
            const float sn = sinf(theta)*rope.attn_factor;
            const float x0 = x[j], x1 = x[j + 1];
            x[j]     = x0*c  - x1*sn;
            x[j + 1] = x0*sn + x1*c;
        }
    }
    so_fwht<SO_ROT_K>(x, lane);
    if (is_k) {
        so_store_q8_0(x, k_cache + idx*SO_ROW + head*(SO_ROW/2), lane);
    } else {
        so_store_query(x, q_out[row*2 + head/SO_HEADS], head%SO_HEADS, lane);
    }
}

// dst = tanh(x*s1*s2)*s3: logit scale and soft cap of the output
static __global__ void smallops_softcap(const float4 * x, float4 * dst, const float s1, const float s2, const float s3, const int n4) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        dst[i] = make_float4(tanhf(v.x*s1*s2)*s3, tanhf(v.y*s1*s2)*s3, tanhf(v.z*s1*s2)*s3, tanhf(v.w*s1*s2)*s3);
    }
}

// sum = rms_norm(x)*w1 + res, out = rms_norm(sum)*w2, one block per row
__launch_bounds__(1024, 1)
static __global__ void smallops_norm_add_norm(
        const float4 * x, const float4 * w1, const float4 * res, const float4 * w2, float4 * sum, float4 * out,
        const float eps1, const float eps2, const int n4) {
    ggml_cuda_pdl_sync();
    constexpr int vpt = 2;
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x*n4;
    __shared__ float s_sum[2][32];

    const auto sqr = [](const float4 & a) { return a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w; };

    float4 a[vpt], r[vpt], f1[vpt], f2[vpt];
    float  t = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            a[k] = x[row + i];
            r[k] = res[row + i];
            f1[k] = w1[i]; // the weights are loaded one step ahead of their use
            t += sqr(a[k]);
        }
    }
    t = block_reduce<block_reduce_method::SUM, 1024>(t, s_sum[0]);
    const float s1 = rsqrtf(t/(4*n4) + eps1);

    t = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            const float4 w = f1[k];
            f2[k] = w2[i];
            a[k] = make_float4(s1*a[k].x*w.x + r[k].x, s1*a[k].y*w.y + r[k].y, s1*a[k].z*w.z + r[k].z, s1*a[k].w*w.w + r[k].w);
            sum[row + i] = a[k];
            t += sqr(a[k]);
        }
    }
    t = block_reduce<block_reduce_method::SUM, 1024>(t, s_sum[1]);
    const float s2 = rsqrtf(t/(4*n4) + eps2);
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            const float4 w = f2[k];
            out[row + i] = make_float4(s2*a[k].x*w.x, s2*a[k].y*w.y, s2*a[k].z*w.z, s2*a[k].w*w.w);
        }
    }
}

// The same with the second output as activations of Q4_U matmuls. One block per row, one warp per unit of 256 values.
// The scale of the second norm goes into the scales of the units.
template <int P>
static __global__ void __launch_bounds__(1024) smallops_norm_add_norm_u4(
        const float * x, const float * w1, const float * res, const float * w2, float * sum, u4_act<P> * act,
        const float eps1, const float eps2, const int nu, const int ncg, const int n_rows, const __grid_constant__ u4_first first) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x, u = threadIdx.y, row = blockIdx.x;
    if (row >= n_rows) {
        u4_prefetch(first, ((row - n_rows)*nu + u)*32 + lane);
        return;
    }
    const int off = u*256 + u4_offset(lane);
    __shared__ float s_sum[2][32];

    const auto scale = [&](const float (&v)[8], float * sh, const float eps) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            t += v[i]*v[i];
        }
        t = u4_lane_sum<1>(t);
        if (lane == 0) {
            sh[u] = t;
        }
        __syncthreads();
        return rsqrtf(u4_lane_sum<1>(lane < nu ? sh[lane] : 0.0f)/(nu*256) + eps);
    };
    float a[8], r[8], f1[8], f2[8];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = off + 32*k;
        ((float4 *) a) [k] = *(const float4 *) (x   + row*nu*256 + i);
        ((float4 *) r) [k] = *(const float4 *) (res + row*nu*256 + i);
        ((float4 *) f1)[k] = *(const float4 *) (w1 + i);
        ((float4 *) f2)[k] = *(const float4 *) (w2 + i);
    }
    const float s1 = scale(a, s_sum[0], eps1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = s1*a[i]*f1[i] + r[i];
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        *(float4 *) (sum + row*nu*256 + off + 32*k) = ((float4 *) a)[k];
    }
    const float s2 = scale(a, s_sum[1], eps2);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] *= f2[i];
    }
    u4_quant(a, s2, nullptr, act[u*ncg + row/8], row%8);
}

// smallops_attn_combine for a matmul with Q4_U weights that reads the result: one warp per head, then one per unit of 256 values = 2 heads
template <int P>
__launch_bounds__(256, 1)
static __global__ void smallops_attn_combine_u4(
        const float4 * parts, const float2 * meta, const float4 * gate, const float * lora_a, u4_act<P> * act,
        const int n_rows, const int n_chunks, const int ncg) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x, warp = threadIdx.y, head0 = blockIdx.x*8;
    __shared__ float4 x[8][32];
    if (head0 + warp < n_rows*2*SO_HEADS) {
        float r[4];
        so_combine<true>(parts, meta, gate, head0 + warp, n_rows*2*SO_HEADS, n_chunks, lane, r);
        x[warp][lane] = make_float4(r[0], r[1], r[2], r[3]);
    }
    __syncthreads();
    const int row = (head0 + 2*warp)/(2*SO_HEADS), u = (head0 + 2*warp)/2 % SO_HEADS;
    if (warp < 4 && row < n_rows) {
        const float4 * y = x[2*warp] + u4_offset(lane)/4; // in the first or the second head
        float v[8];
        ((float4 *) v)[0] = y[0];
        ((float4 *) v)[1] = y[8];
        u4_quant(v, 1.0f, lora_a ? lora_a + u*256 : nullptr, act[u*ncg + row/8], row%8);
    }
}

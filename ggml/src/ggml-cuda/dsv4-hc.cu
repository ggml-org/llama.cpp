#include <climits>
#include <algorithm>
#include <initializer_list>
#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}


// 16-byte vector paths for prompts (32 tokens and more): dim 0 contiguous, n_embd and the row strides multiples of the vector width.
// One thread per 16 bytes of a row; the per-element math and its order match the scalar kernels above.
template <typename T> struct hc_vec { static constexpr int n = 16 / sizeof(T); using type = int4; };

template <typename T>
static __device__ __forceinline__ void hc_load(const T * p, float (&v)[hc_vec<T>::n]) {
    const int4 raw = *reinterpret_cast<const int4 *>(p);
    const T * e = reinterpret_cast<const T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        v[j] = ggml_cuda_cast<float>(e[j]);
    }
}

template <typename T>
static __device__ __forceinline__ void hc_store(T * p, const float (&v)[hc_vec<T>::n]) {
    int4 raw;
    T * e = reinterpret_cast<T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        e[j] = ggml_cuda_cast<T>(v[j]);
    }
    *reinterpret_cast<int4 *>(p) = raw;
}

// grid.x = token, grid.y = chunk of n_embd/V
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre_vec(
        const T * x, const T * weights, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sx2, int64_t sw0, int64_t sw1, int64_t sw2, int64_t sd1, float scale,
        const float * w_scale_in, const float * w_base, float w_scale_out, float w_bias_out) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0 = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t it = blockIdx.x;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float sum[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = 0.0f;
    }
    for (int ih = 0; ih < hc; ++ih) {
        float xv[V];
        hc_load(x + i0 + ih*sx1 + it*sx2, xv);
        if constexpr (gated) {
            float wv[V];
            hc_load(weights + i0 + ih*sw1 + it*sw2, wv);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += xv[j] * (1.0f / (1.0f + expf(-wv[j])));
            }
        } else if constexpr (affine) {
            const float v  = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            const float wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += xv[j] * wv;
            }
        } else {
            const float wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += xv[j] * wv;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = scale * sum[j];
    }
    hc_store(dst + i0 + it*sd1, sum);
}

// grid.x = token*hc + stream, grid.y = chunk of n_embd/V
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post_vec(
        const T * x, const T * residual, const T * post, const T * comb, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2, int64_t sd1, int64_t sd2,
        float gate_scale_in, float gate_scale_out) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0   = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t idst = blockIdx.x % hc;
    const int64_t it   = blockIdx.x / hc;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float xv[V], sum[V];
    hc_load(x + i0 + it*sx1, xv);
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = xv[j] * p;
    }
    if constexpr (has_comb) {
        for (int isrc = 0; isrc < hc; ++isrc) {
            const float c = ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
            float rv[V];
            hc_load(residual + i0 + isrc*sr1 + it*sr2, rv);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += rv[j] * c;
            }
        }
    } else {
        float rv[V];
        hc_load(residual + i0 + idst*sr1 + it*sr2, rv);
#pragma unroll
        for (int j = 0; j < V; ++j) {
            sum[j] += rv[j];
        }
    }
    hc_store(dst + i0 + idst*sd1 + it*sd2, sum);
}

static bool hc_vec_ok(int64_t n_embd, std::initializer_list<const void *> ptrs, std::initializer_list<int64_t> strides, int V) {
    if (n_embd % V != 0) {
        return false;
    }
    for (const void * p : ptrs) {
        if ((uintptr_t) p % 16 != 0) {
            return false;
        }
    }
    for (int64_t st : strides) {
        if (st % V != 0) {
            return false;
        }
    }
    return true;
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T), sx2 = nbx2 / sizeof(T);
        const int64_t sw0 = nbw0 / sizeof(T), sw1 = nbw1 / sizeof(T), sw2 = nbw2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T);
        const bool w_ok = gated ? (sw0 == 1 && sw1 % V == 0 && sw2 % V == 0 && (uintptr_t) weights->data % 16 == 0) : true;
        // small token counts are latency bound: the scalar kernel spreads them over more blocks
        if (n_tokens >= 32 && sx0 == 1 && sd0 == 1 && w_ok && n_embd <= INT_MAX && hc <= INT_MAX && n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, dst->data }, { sx1, sx2, sd1 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) n_tokens, (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = gated ? dsv4_hc_pre_vec<true, false, T> : (affine ? dsv4_hc_pre_vec<false, true, T> : dsv4_hc_pre_vec<false, false, T>);
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) weights->data, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sx2, sw0, sw1, sw2, sd1, scale,
                    affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
                    affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
            return;
        }
    }

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T);
        const int64_t sr0 = nbr0 / sizeof(T), sr1 = nbr1 / sizeof(T), sr2 = nbr2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T), sd2 = nbd2 / sizeof(T);
        if (n_tokens >= 32 && sx0 == 1 && sr0 == 1 && sd0 == 1 && n_embd <= INT_MAX && hc <= INT_MAX && hc * n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, residual->data, dst->data }, { sx1, sr1, sr2, sd1, sd2 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) (hc * n_tokens), (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = comb ? (gated ? dsv4_hc_post_vec<true,  true, T> : dsv4_hc_post_vec<true,  false, T>)
                           : (gated ? dsv4_hc_post_vec<false, true, T> : dsv4_hc_post_vec<false, false, T>);
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) residual->data,
                    (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sr1, sr2, nbp0 / sizeof(T), nbp1 / sizeof(T),
                    nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T), sd1, sd2, gate_in, gate_out);
            return;
        }
    }

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

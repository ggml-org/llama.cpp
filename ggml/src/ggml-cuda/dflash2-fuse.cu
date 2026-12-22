// Small ops between the matmuls of a DFlash2 drafter layer, fused with each other.
// They are also fused with the conversion of the activations.

#include "bf16.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "dflash2.cuh"
#include "fusion.cuh"
#include "ggml-lprof.h"
#include "u4-kernels.cuh"
#include "u4.cuh"

#include <cstring>

struct d2_conv {
    const float * x, * dyn, * base, * res; // res: x if there is none
    int     n;
    int     group;
    int     block;
    int64_t stride_dyn;
};

static d2_conv d2_conv_args(const ggml_tensor * t) {
    const ggml_tensor * dyn  = t->src[1];
    const int side     = ggml_get_op_params_i32(t, 1);
    const int n_groups = dyn->ne[0]/4;
    return { (const float *) t->src[0]->data, (const float *) dyn->data + side*2*n_groups, (const float *) t->src[2]->data + side*2*t->ne[0],
        (const float *) (t->src[3] ? t->src[3] : t->src[0])->data, (int) t->ne[0], (int) t->ne[0]/n_groups, ggml_get_op_params_i32(t, 0), dyn->ne[0] };
}

static bool d2_conv_supported(const ggml_tensor * t) {
    return t->op == GGML_OP_DFLASH2_CONV && t->src[2]->ne[1] == 2 && t->ne[0] % 256 == 0 && 4*t->ne[0] % (4*t->src[1]->ne[0]) == 0;
}

// Values i .. i + 3 of position t, with the rounding of dflash2_conv_f32.
// The loads come first and without branches, or each would wait for the one before.
struct d2_conv_in {
    float  c[2];
    float4 b[2], x[2], r;
};

static __device__ __forceinline__ void d2_conv_load(d2_conv_in & v, const d2_conv & a, const int t, const int i) {
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        v.c[tap] = a.dyn[t*a.stride_dyn + tap*(a.n/a.group) + i/a.group];
        v.b[tap] = *(const float4 *) (a.base + tap*a.n + i);
        v.x[tap] = *(const float4 *) (a.x + (int64_t) max(t - tap, 0)*a.n + i);
    }
    v.r = *(const float4 *) (a.res + (int64_t) t*a.n + i);
}

static __device__ __forceinline__ float4 d2_conv_eval(const d2_conv_in & v, const d2_conv & a, const int t, const bool res) {
    const bool two = t % a.block > 0;
    const auto eval = [&](const float b0, const float x0, const float b1, const float x1, const float r) {
        float sum = __fmul_rn(__fadd_rn(v.c[0], b0), x0);
        sum = two ? __fadd_rn(sum, __fmul_rn(__fadd_rn(v.c[1], b1), x1)) : sum;
        return res ? __fadd_rn(sum, r) : sum;
    };
    return make_float4(eval(v.b[0].x, v.x[0].x, v.b[1].x, v.x[1].x, v.r.x), eval(v.b[0].y, v.x[0].y, v.b[1].y, v.x[1].y, v.r.y),
        eval(v.b[0].z, v.x[0].z, v.b[1].z, v.x[1].z, v.r.z), eval(v.b[0].w, v.x[0].w, v.b[1].w, v.x[1].w, v.r.w));
}

// [sum = conv(..) + res,] out = rms_norm(sum or x)*w [and its BF16 fragments], one block per position
template <bool is_conv, bool is_res>
static __global__ void __launch_bounds__(1024, 1) d2_norm(
        const d2_conv a, const float4 * x, const float4 * w, float4 * sum, float4 * out, bf16_act * act, const float eps, const int n4) {
    ggml_cuda_pdl_sync();
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_sum[32];

    d2_conv_in in[2];
    float4 v[2], f[2];
    float  total = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            if constexpr (is_conv) {
                d2_conv_load(in[k], a, t, 4*i);
            } else {
                v[k] = x[(int64_t) t*n4 + i];
            }
            f[k] = w[i];
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            if constexpr (is_conv) {
                v[k] = d2_conv_eval(in[k], a, t, is_res);
                if (sum) {
                    sum[(int64_t) t*n4 + i] = v[k];
                }
            }
            total += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
        }
    }
    total = block_reduce<block_reduce_method::SUM, 1024>(total, s_sum);
    const float s = rsqrtf(total/(4*n4) + eps);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (const int i = tid + 1024*k; i < n4) {
            const float4 y = make_float4(s*v[k].x*f[k].x, s*v[k].y*f[k].y, s*v[k].z*f[k].z, s*v[k].w*f[k].w);
            out[(int64_t) t*n4 + i] = y;
            if (act) {
                bf16_store(act, t, 4*i, y);
            }
        }
    }
}

// dst = conv(..) and its quantized activations, one warp per position and 256 values
template <bool is_res, int P>
static __global__ void __launch_bounds__(256) d2_conv_quantize(const d2_conv a, float * dst, u4_act<P> * act, const int nu, const int ncg, const int ncol) {
    ggml_cuda_pdl_sync();
    const int u = blockIdx.x, c = blockIdx.y*8 + threadIdx.y;
    float4 v[2] = {};
    if (c < ncol) {
        const int i = u*256 + u4_offset(threadIdx.x);
        d2_conv_in in[2];
        d2_conv_load(in[0], a, c, i);
        d2_conv_load(in[1], a, c, i + 32);
        dst += (int64_t) c*a.n + i;
        *(float4 *) dst        = v[0] = d2_conv_eval(in[0], a, c, is_res);
        *(float4 *) (dst + 32) = v[1] = d2_conv_eval(in[1], a, c, is_res);
    }
    u4_store(*(const float (*)[8]) v, nullptr, act, u, c, nu, ncg);
}

static constexpr int D2_LAYERS = 8;
static constexpr int D2_HEAD   = 128;

struct d2_kv_args {
    struct {
        const float4 * q, * k, * v, * wq, * wk;
        float4 * q_out;
        half   * k_cache, * v_cache;
    } layer[D2_LAYERS];
    const int64_t * k_idxs, * v_idxs;
    const int32_t * pos;
    float   eps, theta_scale, freq_scale, attn_factor;
    int     n_q, n_kv; // heads, n_q = 0: no queries
    int64_t stride;    // values per cache cell
};

// One warp per head vector of 128 values. Q: RMS norm*wq, rope -> F32; K: the same with wk -> F16 cache; V -> F16 cache
static __global__ void __launch_bounds__(256, 1) d2_kv(const __grid_constant__ d2_kv_args a, const int n_vec, const int n_vec_layer) {
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x%32;
    const int i    = blockIdx.x*8 + threadIdx.x/32;
    if (i >= n_vec) {
        return;
    }
    const auto & l   = a.layer[i/n_vec_layer];
    const int n_row  = a.n_q + 2*a.n_kv;
    const int row    = i%n_vec_layer/n_row;
    const int h      = i%n_vec_layer%n_row;
    const bool is_q  = h < a.n_q, is_v = h >= a.n_q + a.n_kv;
    const int head   = is_q ? h : is_v ? h - a.n_q - a.n_kv : h - a.n_q;

    float4 x = (is_q ? l.q : is_v ? l.v : l.k)[(row*(is_q ? a.n_q : a.n_kv) + head)*32 + lane];
    if (!is_v) {
        const float4 w = (is_q ? l.wq : l.wk)[lane];
        const int  pos = a.pos[row];
        float sum = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
#pragma unroll
        for (int o = 16; o > 0; o /= 2) {
            sum += __shfl_xor_sync(0xffffffff, sum, o);
        }
        const float s = rsqrtf(sum/D2_HEAD + a.eps);
        const float v[4] = { s*x.x*w.x, s*x.y*w.y, s*x.z*w.z, s*x.w*w.w };
        float y[4];
        // rotates the pairs (i, i + 64): the other half is in the lane 16 further
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float theta = a.freq_scale*(pos*powf(a.theta_scale, (float) (lane%16*4 + j)));
            const float c  = cosf(theta)*a.attn_factor;
            const float sn = sinf(theta)*a.attn_factor;
            const float o  = __shfl_xor_sync(0xffffffff, v[j], 16);
            y[j] = lane < 16 ? v[j]*c - o*sn : o*sn + v[j]*c;
        }
        x = make_float4(y[0], y[1], y[2], y[3]);
    }
    if (is_q) {
        l.q_out[(row*a.n_q + head)*32 + lane] = x;
    } else {
        half2 * c = (half2 *) ((is_v ? l.v_cache : l.k_cache) + (is_v ? a.v_idxs : a.k_idxs)[row]*a.stride + head*D2_HEAD) + 2*lane;
        c[0] = __floats2half2_rn(x.x, x.y);
        c[1] = __floats2half2_rn(x.z, x.w);
    }
}

//
// matching
//

// the next node that computes something
static int d2_next(const ggml_cgraph * g, int i) {
    do {
        ++i;
    } while (i < g->n_nodes && ggml_cuda_is_view_or_noop(g->nodes[i]));
    return i;
}

static bool d2_is(const ggml_cgraph * g, const int i, const ggml_op op) {
    return i < g->n_nodes && g->nodes[i]->op == op;
}

static const ggml_tensor * d2_root(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE || ((t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE) && t->view_offs == 0)) {
        t = t->src[0];
    }
    return t;
}

// the nodes i .. user - 1 are read once: together with the checks of the sources nobody else needs their values
static bool d2_elidable(const ggml_cgraph * g, int i, const int user) {
    for (; i < user; ++i) {
        if ((g->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, i) != 1) {
            return false;
        }
    }
    return true;
}

static bool d2_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// RMS_NORM -> MUL at node i, returns the weight
static const ggml_tensor * d2_norm_weight(const ggml_cgraph * g, const int i, const int64_t n) {
    if (!d2_is(g, i, GGML_OP_RMS_NORM) || !d2_is(g, i + 1, GGML_OP_MUL) || !d2_elidable(g, i, i + 1)) {
        return nullptr;
    }
    const ggml_tensor * norm = g->nodes[i], * mul = g->nodes[i + 1];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[1] == norm ? mul->src[0] : nullptr;
    return w && norm->ne[0] == n && d2_f32(norm->src[0]) && d2_f32(mul) && ggml_are_same_shape(mul, norm) && d2_f32(w) && ggml_nelements(w) == n ? w : nullptr;
}

static int d2_fuse_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    const ggml_tensor * conv = g->nodes[i]->op == GGML_OP_DFLASH2_CONV ? g->nodes[i] : nullptr;
    const int in = conv ? i + 1 : i;
    const int64_t n = g->nodes[i]->ne[0];
    const ggml_tensor * w = n % 64 == 0 && n >= 1024 && n <= 8192 && ggml_nrows(g->nodes[i]) <= 16 ? d2_norm_weight(g, in, n) : nullptr;
    if (!w) {
        return 0;
    }
    const ggml_tensor * x   = g->nodes[in]->src[0];
    ggml_tensor       * out = g->nodes[in + 1];
    bool write_sum = false;
    if (conv) {
        if (x != conv || !d2_conv_supported(conv)) {
            return 0;
        }
        // other positions are read while this one is written, see ggml_cuda_dflash2_alloc_deps
        for (const ggml_tensor * s : { conv->src[0], conv->src[1], conv->src[3] }) {
            if (s && ggml_cuda_tensors_overlap(out, s)) {
                return 0;
            }
        }
        write_sum = out->data != conv->data;
    }
    if (x->data != out->data && ggml_cuda_tensors_overlap(x, out)) {
        return 0;
    }
    int im = d2_next(g, in + 1);
    if (im < g->n_nodes && g->nodes[im]->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(g->nodes[im], 2) != 0) {
        im = d2_next(g, im); // computed by the lattice op
    }
    ggml_tensor * mm = d2_is(g, im, GGML_OP_MUL_MAT) && g->nodes[im]->src[1] == out && ggml_cuda_bf16_supported(g->nodes[im]) ? g->nodes[im] : nullptr;
    if (!conv && !mm) {
        return 0;
    }
    float eps;
    memcpy(&eps, g->nodes[in]->op_params, sizeof(float));

    ggml_cuda_pool_alloc<bf16_act> act(ctx.pool());
    if (mm) {
        act.alloc(n/64);
    }
    const ggml_cuda_kernel_launch_params params(dim3(ggml_nrows(out), 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    const auto launch = [&](auto kernel, const d2_conv & a) {
        ggml_cuda_kernel_launch(kernel, params, a, (const float4 *) x->data, (const float4 *) w->data,
            write_sum ? (float4 *) conv->data : (float4 *) nullptr, (float4 *) out->data, act.ptr, eps, (int) n/4);
    };
    if (conv) {
        launch(conv->src[3] ? d2_norm<true, true> : d2_norm<true, false>, d2_conv_args(conv));
    } else {
        launch(d2_norm<false, false>, d2_conv{});
    }
    if (mm) {
        ggml_cuda_bf16_mul_mat(ctx, mm, act.ptr);
    }
    return (mm ? im : in + 1) - i;
}

// convolution -> matmuls with Q4_U weights
static int d2_fuse_conv(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    const ggml_tensor * conv = g->nodes[i];
    const int im = d2_next(g, i);
    if (!d2_conv_supported(conv) || im >= g->n_nodes || !ggml_cuda_u4_is_mm(g->nodes[im]) || g->nodes[im]->src[1] != conv) {
        return 0;
    }
    const ggml_cuda_u4_source source = [&](void * act, const int nu, const int ncg, const int n_groups) {
        ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
            const auto kernel = conv->src[3] ? d2_conv_quantize<true, planes()> : d2_conv_quantize<false, planes()>;
            kernel<<<dim3(nu, n_groups), dim3(32, 8), 0, ctx.stream()>>>(d2_conv_args(conv), (float *) conv->data, a, nu, ncg, (int) ggml_nrows(conv));
        });
    };
    const int n = ggml_cuda_u4_try_fuse(ctx, g, im, &source);
    if (n == 0) {
        ggml_cuda_u4_mul_mat(ctx, g->nodes[im], &source);
    }
    return im + n - i;
}

// attention -> matmul with Q4_U weights
static int d2_fuse_attn(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    ggml_tensor * fa = g->nodes[i];
    const int im = d2_next(g, i);
    if (!ggml_cuda_dflash2_attn_supported(fa) || im >= g->n_nodes || !ggml_cuda_u4_is_mm(g->nodes[im])) {
        return 0;
    }
    const ggml_tensor * x = g->nodes[im]->src[1];
    if (d2_root(x) != fa || x->data != fa->data || !ggml_is_contiguous(x) || x->ne[0] != fa->ne[0]*fa->ne[1] || x->ne[0] % 256 != 0) {
        return 0;
    }
    ggml_cuda_dflash2_attn(ctx, fa, g->nodes[im]);
    return im - i;
}

// Op sequence: [RMS_NORM, MUL, ROPE (Q),] RMS_NORM, MUL, ROPE, SET_ROWS (K), SET_ROWS (V),
// also for several layers without Q in a row (injection)
static int d2_fuse_kv(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, const int i) {
    d2_kv_args a = {};
    const ggml_tensor * rope0 = nullptr, * k0 = nullptr, * v0 = nullptr;
    int n_layers = 0, last = i;

    const auto match_rope = [&](int & j, const ggml_tensor *& x, const ggml_tensor *& w) -> const ggml_tensor * {
        w = d2_norm_weight(g, j, D2_HEAD);
        const int ir = j + 2;
        if (!w || !d2_is(g, ir, GGML_OP_ROPE) || g->nodes[ir]->src[0] != g->nodes[j + 1] || !d2_elidable(g, j + 1, ir)) {
            return nullptr;
        }
        const ggml_tensor * rope = g->nodes[ir];
        const int32_t * p = (const int32_t *) rope->op_params;
        float ext_factor;
        memcpy(&ext_factor, p + 7, sizeof(float));
        if (p[1] != D2_HEAD || p[2] != GGML_ROPE_TYPE_NEOX || ext_factor != 0.0f || rope->src[2] || rope->ne[3] != 1 || !d2_f32(rope) ||
                (rope0 && (rope->src[1] != rope0->src[1] || memcmp(p, rope0->op_params, sizeof(rope->op_params)) != 0))) {
            return nullptr;
        }
        float eps;
        memcpy(&eps, g->nodes[j]->op_params, sizeof(float));
        if (rope0 && eps != a.eps) {
            return nullptr;
        }
        a.eps = eps;
        rope0 = rope;
        x     = g->nodes[j]->src[0];
        j     = ir;
        return rope;
    };
    const auto match_store = [&](const int j, const ggml_tensor * x) {
        const ggml_tensor * s = g->nodes[j];
        return d2_is(g, j, GGML_OP_SET_ROWS) && d2_root(s->src[0]) == x && s->type == GGML_TYPE_F16 && s->src[1]->type == GGML_TYPE_I64 &&
            s->ne[0] == x->ne[0]*x->ne[1] && s->ne[2]*s->ne[3] == 1 && s->src[1]->ne[0] == x->ne[2] && ggml_nrows(s->src[0]) == x->ne[2] && ggml_is_contiguous(s->src[0]);
    };

    for (int j = i; j < g->n_nodes && n_layers < D2_LAYERS; j = d2_next(g, last)) {
        auto & l = a.layer[n_layers];
        const ggml_tensor * q = nullptr, * q_rope = nullptr, * k, * wq = nullptr, * wk;
        const ggml_tensor * k_rope = match_rope(j, k, wk);
        if (!k_rope) {
            break;
        }
        int js = d2_next(g, j);
        if (n_layers == 0 && d2_is(g, js, GGML_OP_RMS_NORM)) {
            q = k, wq = wk, q_rope = k_rope;
            j = js;
            if (!(k_rope = match_rope(j, k, wk))) {
                break;
            }
            js = d2_next(g, j);
        }
        const int jv = d2_next(g, js);
        if (!match_store(js, k_rope) || !d2_elidable(g, j, js) || jv >= g->n_nodes || g->nodes[jv]->op != GGML_OP_SET_ROWS) {
            break;
        }
        const ggml_tensor * ks = g->nodes[js], * vs = g->nodes[jv], * v = d2_root(vs->src[0]);
        if (v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) || ggml_nelements(v) != ggml_nelements(k) || vs->type != GGML_TYPE_F16 || vs->ne[0] != ks->ne[0] ||
                vs->ne[2]*vs->ne[3] != 1 || vs->nb[1] != ks->nb[1] || vs->src[1]->type != GGML_TYPE_I64 || vs->src[1]->ne[0] != k->ne[2] ||
                ggml_nrows(vs->src[0]) != k->ne[2] || !ggml_is_contiguous(vs->src[0]) ||
                (k0 && (ks->src[1] != k0->src[1] || vs->src[1] != v0->src[1] || ks->nb[1] != k0->nb[1] || ks->ne[0] != k0->ne[0]))) {
            break;
        }
        if (q && ((q_rope->data != q->data && ggml_cuda_tensors_overlap(q_rope, q)) || ggml_cuda_tensors_overlap(q_rope, k) ||
                ggml_cuda_tensors_overlap(q_rope, v) || q->ne[2] != k->ne[2])) {
            break;
        }
        l = { q ? (const float4 *) q->data : nullptr, (const float4 *) k->data, (const float4 *) v->data, q ? (const float4 *) wq->data : nullptr,
            (const float4 *) wk->data, q ? (float4 *) q_rope->data : nullptr, (half *) ks->data, (half *) vs->data };
        a.n_q  = q ? q->ne[1] : 0;
        a.n_kv = k->ne[1];
        k0 = ks, v0 = vs;
        last = jv;
        n_layers++;
        if (q) {
            break;
        }
    }
    if (n_layers == 0) {
        return 0;
    }
    float freq_base;
    memcpy(&freq_base,     (const int32_t *) rope0->op_params + 5, sizeof(float));
    memcpy(&a.freq_scale,  (const int32_t *) rope0->op_params + 6, sizeof(float));
    memcpy(&a.attn_factor, (const int32_t *) rope0->op_params + 8, sizeof(float));
    a.theta_scale = powf(freq_base, -2.0f/D2_HEAD);
    a.pos    = (const int32_t *) rope0->src[1]->data;
    a.k_idxs = (const int64_t *) k0->src[1]->data;
    a.v_idxs = (const int64_t *) v0->src[1]->data;
    a.stride = k0->nb[1]/sizeof(half);

    const int n_vec_layer = (a.n_q + 2*a.n_kv)*k0->src[1]->ne[0];
    const int n_vec       = n_layers*n_vec_layer;
    d2_kv<<<(n_vec + 7)/8, 256, 0, ctx.stream()>>>(a, n_vec, n_vec_layer);
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

int ggml_cuda_dflash2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (!(ggml_draftopt() & 1024)) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_DFLASH2_CONV:
            if (const int n = d2_fuse_norm(ctx, cgraph, i)) {
                return n;
            }
            return d2_fuse_conv(ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            if (const int n = d2_fuse_norm(ctx, cgraph, i)) {
                return n;
            }
            return d2_fuse_kv(ctx, cgraph, i);
        case GGML_OP_FLASH_ATTN_EXT:
            return d2_fuse_attn(ctx, cgraph, i);
        default:
            return 0;
    }
}

void ggml_cuda_dflash2_alloc_deps(const ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        ggml_tensor * conv = cgraph->nodes[i];
        if (conv->op == GGML_OP_DFLASH2_CONV && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 1]->src[0] == conv) {
            for (ggml_tensor * s : { conv->src[0], conv->src[1], conv->src[3] }) {
                if (s) {
                    params->add_alloc_dep(params->user_data, s, cgraph->nodes[i + 2]);
                }
            }
        }
    }
}

#include "smallops.cuh"
#include "fusion.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "smallops-fattn.cuh"
#include "smallops-kernels.cuh"
#include "u4.cuh"

#include <algorithm>
#include <climits>
#include <cstring>

int ggml_cuda_smallops_mode() {
    static const int mode = [] { const char * e = getenv("SMALLOPS"); return e ? atoi(e) : 15; }();
    return mode;
}

// Walks the nodes from i on, views and reshapes are skipped.
struct so_matcher {
    const ggml_cgraph * cgraph;
    int                 idx;  // next node
    int                 n = 0;
    ggml_tensor *       nodes[16] = {};
    int                 at[16]    = {};

    ggml_tensor * peek(int & j) const {
        for (j = idx; j < cgraph->n_nodes; ++j) {
            if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                return cgraph->nodes[j];
            }
        }
        return nullptr;
    }

    // src: required source (through views), optional
    ggml_tensor * next(const ggml_op op, const ggml_tensor * src = nullptr) {
        int j;
        ggml_tensor * t = peek(j);
        if (!t || t->op != op || n == 16 || (src && root(t->src[0]) != src && root(t->src[1]) != src)) {
            return nullptr;
        }
        nodes[n] = t;
        at[n++]  = j;
        idx = j + 1;
        return t;
    }

    // partial: also go through views that start inside of their source
    static const ggml_tensor * root(const ggml_tensor * t, const bool partial = false) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE) && (partial || t->view_offs == 0)) {
            t = t->src[0];
        }
        return t;
    }

    // true if nodes other than outs are only read inside of the group
    bool elidable(const int first, std::initializer_list<const ggml_tensor *> outs) const {
        for (int j = first; j < idx; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            const ggml_tensor * r = root(t, true);
            const bool inner = std::find(nodes, nodes + n, r) != nodes + n;
            if (!inner || std::find(outs.begin(), outs.end(), r) != outs.end() || t->op == GGML_OP_SET_ROWS) {
                continue;
            }
            int uses = 0;
            for (int k = j + 1; k < idx; ++k) {
                for (const ggml_tensor * s : cgraph->nodes[k]->src) {
                    uses += s == t;
                }
            }
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || uses != ggml_node_get_use_count(cgraph, j)) {
                return false;
            }
        }
        return true;
    }
};

// out may be exactly the memory of same, which the kernel reads before it writes there
static bool so_disjoint(const ggml_tensor * out, std::initializer_list<const ggml_tensor *> ins, const ggml_tensor * same = nullptr) {
    for (const ggml_tensor * in : ins) {
        if (in && ggml_cuda_tensors_overlap(out, in) && !(same && in->data == same->data && out->data == same->data)) {
            return false;
        }
    }
    return true;
}

static bool so_f32_cont(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool so_is_hadamard(const ggml_tensor * t, const int n) {
    return t && t->type == GGML_TYPE_F32 && ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD && t->src[0]->ne[0] == n && so_f32_cont(t->src[1]);
}

static const ggml_tensor * so_other(const ggml_tensor * t, const ggml_tensor * a) {
    return t->src[0] == a ? t->src[1] : t->src[0];
}

//
// 1: attention inputs
//

struct so_qkv {
    const ggml_tensor * q, * k, * v;    // projections, F32
    const ggml_tensor * wq, * wk;       // norm weights
    const ggml_tensor * rope;           // or nullptr
    ggml_tensor       * q_out;
    const ggml_tensor * k_set, * v_set;
    float               eps;
    int64_t             n_rows;
    int                 last;
};

static bool so_match_qkv(const ggml_cgraph * cgraph, const int i, so_qkv & m) {
    so_matcher g{cgraph, i};

    // RMS_NORM -> MUL [-> ROPE] -> Hadamard
    const auto side = [&](const ggml_tensor *& x, const ggml_tensor *& w, ggml_tensor *& rope, ggml_tensor *& out) {
        const ggml_tensor * norm = g.next(GGML_OP_RMS_NORM);
        const ggml_tensor * mul  = norm ? g.next(GGML_OP_MUL, norm) : nullptr;
        if (!mul) {
            return false;
        }
        x    = norm->src[0];
        w    = so_other(mul, norm);
        rope = g.next(GGML_OP_ROPE, mul);
        out  = g.next(GGML_OP_MUL_MAT, rope ? rope : mul);
        return so_is_hadamard(out, SO_ROT_K) && x->ne[0] == SO_D && x->ne[3] == 1 && so_f32_cont(x) && so_f32_cont(w) &&
            w->ne[0] == SO_D && ggml_nelements(w) == SO_D && mul->type == GGML_TYPE_F32;
    };

    ggml_tensor * rope_q, * rope_k, * k_out;
    const ggml_tensor * norm_q = cgraph->nodes[i];
    if (norm_q->op != GGML_OP_RMS_NORM || norm_q->ne[0] != SO_D || !side(m.q, m.wq, rope_q, m.q_out)) {
        return false;
    }
    if (!side(m.k, m.wk, rope_k, k_out)) {
        return false;
    }
    const ggml_tensor * v_out = g.next(GGML_OP_MUL_MAT);
    if (!so_is_hadamard(v_out, SO_ROT_V)) {
        return false;
    }
    m.v      = so_matcher::root(v_out->src[1]);
    m.k_set  = g.next(GGML_OP_SET_ROWS, k_out);
    m.v_set  = m.k_set ? g.next(GGML_OP_SET_ROWS, v_out) : nullptr;
    m.n_rows = m.q->ne[2];
    m.rope   = rope_q;
    if (!m.v_set || m.q->ne[1] != 2*SO_HEADS || m.k->ne[1] != 2 || m.k->ne[2] != m.n_rows ||
            !so_f32_cont(m.v) || ggml_nelements(m.v) != 2*SO_D*m.n_rows || !g.elidable(i, { m.q_out })) {
        return false;
    }
    for (const ggml_tensor * s : { m.k_set, m.v_set }) {
        if (s->type != GGML_TYPE_Q8_0 || s->ne[0] != 2*SO_D || s->ne[2] != 1 || s->nb[1] != SO_ROW ||
                s->src[1]->type != GGML_TYPE_I64 || s->src[1]->ne[0] != m.n_rows || ggml_nrows(s->src[0]) != m.n_rows) {
            return false;
        }
    }
    if ((rope_q == nullptr) != (rope_k == nullptr)) {
        return false;
    }
    if (rope_q) {
        const int32_t * p = (const int32_t *) rope_q->op_params;
        float ext_factor;
        memcpy(&ext_factor, p + 7, sizeof(float));
        if (p[1] != SO_D || p[2] != GGML_ROPE_TYPE_NORMAL || ext_factor != 0.0f || rope_q->src[2] || rope_k->src[2] ||
                rope_q->src[1] != rope_k->src[1] || memcmp(rope_q->op_params, rope_k->op_params, sizeof(rope_q->op_params)) != 0) {
            return false;
        }
    }
    float eps_k;
    memcpy(&m.eps, norm_q->op_params, sizeof(float));
    for (int j = 0; j < g.n; ++j) {
        if (g.nodes[j]->op == GGML_OP_RMS_NORM) {
            memcpy(&eps_k, g.nodes[j]->op_params, sizeof(float));
            if (eps_k != m.eps) {
                return false;
            }
        }
    }
    m.last = g.at[g.n - 1];
    return true;
}

//
// 2: attention
//

struct so_attn {
    const ggml_tensor * fa;
    const ggml_tensor * gate; // input of the sigmoid or nullptr
    ggml_tensor       * out;
    int                 last;
};

static bool so_match_attn(const ggml_cgraph * cgraph, const int i, so_attn & m) {
    so_matcher g{cgraph, i};
    m.fa = g.next(GGML_OP_FLASH_ATTN_EXT);
    const ggml_tensor * Q = m.fa->src[0], * K = m.fa->src[1], * V = m.fa->src[2], * mask = m.fa->src[3];
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) m.fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) m.fa->op_params + 2, sizeof(float));
    if (!mask || m.fa->src[4] || m.fa->src[5] || max_bias != 0.0f || softcap != 0.0f || ggml_flash_attn_ext_has_bias(m.fa) ||
            Q->type != GGML_TYPE_F32 || Q->ne[0] != SO_D || Q->ne[2] != 2*SO_HEADS || Q->ne[3] != 1 ||
            Q->nb[2] != SO_D*sizeof(float) || Q->nb[1] != 2*SO_HEADS*SO_D*sizeof(float) ||
            mask->type != GGML_TYPE_F16 || mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            K->ne[1] % SO_NB != 0) {
        return false;
    }
    for (const ggml_tensor * t : { K, V }) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != SO_D || t->ne[2] != 2 || t->ne[3] != 1 || t->nb[1] != SO_ROW || t->nb[2] != SO_ROW/2) {
            return false;
        }
    }
    ggml_tensor * rot = g.next(GGML_OP_MUL_MAT, m.fa);
    if (!so_is_hadamard(rot, SO_ROT_V) || !g.elidable(i, { rot })) {
        return false;
    }
    m.out  = rot;
    m.gate = nullptr;
    m.last = g.at[g.n - 1];

    const ggml_tensor * sig = g.next(GGML_OP_UNARY);
    ggml_tensor *       mul = sig ? g.next(GGML_OP_MUL, sig) : nullptr;
    if (mul && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && so_matcher::root(so_other(mul, sig)) == rot &&
            so_f32_cont(sig->src[0]) && so_f32_cont(mul) && ggml_are_same_shape(mul, sig) && ggml_nelements(mul) == ggml_nelements(rot) &&
            g.elidable(i, { mul })) {
        m.out  = mul;
        m.gate = sig->src[0];
        m.last = g.at[g.n - 1];
    }
    return true;
}

//
// 4: norm -> add -> norm
//

struct so_norms {
    const ggml_tensor * x, * w1, * res, * w2;
    ggml_tensor       * sum, * out;
    float               eps1, eps2;
    int                 last;
};

static bool so_match_norms(const ggml_cgraph * cgraph, const int i, so_norms & m) {
    so_matcher g{cgraph, i};
    const ggml_tensor * n1 = g.next(GGML_OP_RMS_NORM);
    const ggml_tensor * m1 = g.next(GGML_OP_MUL, n1);
    m.sum                  = m1    ? g.next(GGML_OP_ADD, m1)         : nullptr;
    const ggml_tensor * n2 = m.sum ? g.next(GGML_OP_RMS_NORM, m.sum) : nullptr;
    m.out                  = n2    ? g.next(GGML_OP_MUL, n2)         : nullptr;
    if (!m.out) {
        return false;
    }
    m.x   = n1->src[0];
    m.w1  = so_other(m1, n1);
    m.res = so_other(m.sum, m1);
    m.w2  = so_other(m.out, n2);
    const int64_t n = m.x->ne[0];
    if (n % 4 != 0 || n > 8192 || n < 1024 || !so_f32_cont(m.x) || !so_f32_cont(m.sum) || !so_f32_cont(m.out) || n2->src[0] != m.sum ||
            !so_f32_cont(m.res) || !ggml_are_same_shape(m.res, m.x) || !ggml_are_same_shape(m.sum, m.x) || !ggml_are_same_shape(m.out, m.x) ||
            !so_f32_cont(m.w1) || ggml_nelements(m.w1) != n || !so_f32_cont(m.w2) || ggml_nelements(m.w2) != n || !g.elidable(i, { m.sum, m.out })) {
        return false;
    }
    memcpy(&m.eps1, n1->op_params, sizeof(float));
    memcpy(&m.eps2, n2->op_params, sizeof(float));
    m.last = g.at[g.n - 1];
    // the kernels read a row (or unit) completely before they write it, so outputs may replace inputs in place
    return so_disjoint(m.sum, { m.x, m.res }, m.sum) && so_disjoint(m.out, { m.x, m.res }, m.out) && !ggml_cuda_tensors_overlap(m.sum, m.out);
}

//
// Q4_U matmuls for up to 32 rows after these kernels
//

static bool so_u4_enabled() {
    static const bool enabled = [] { const char * e = getenv("SMALLOPS_U4"); return !e || atoi(e) != 0; }();
    return enabled;
}

static int so_next(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    return j;
}

// Plan for the Q4_U matmuls after node last if they are all that reads x:
// then x itself is not written, only its quantized form.
static bool so_plan_weights(const ggml_cgraph * cgraph, const int last, const ggml_tensor * x, ggml_cuda_u4_plan & plan) {
    const int j = so_next(cgraph, last + 1);
    if (!so_u4_enabled() || j == cgraph->n_nodes || !ggml_cuda_u4_make_plan(cgraph, j, plan) || plan.ncol > 32 ||
            so_matcher::root(plan.x) != x || plan.x->data != x->data || !ggml_is_contiguous(plan.x) || (x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    int uses = 0;
    for (int k = last; k < j; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t == plan.x) {
            uses = ggml_node_get_use_count(cgraph, k);
        } else if (so_matcher::root(t, true) == x && ggml_node_get_use_count(cgraph, k) != 1) {
            return false;
        }
    }
    return uses == plan.n_reads;
}

//
// attention
//

// q/k norm -> ... -> attention -> gate (-> matmul of the output). Returns the last node or 0.
static int so_fuse_attn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_qkv qkv;
    so_attn m;
    if (!so_match_qkv(cgraph, i, qkv)) {
        return 0;
    }
    const int i_fa = so_next(cgraph, qkv.last + 1);
    if (i_fa == cgraph->n_nodes || cgraph->nodes[i_fa]->op != GGML_OP_FLASH_ATTN_EXT || !so_match_attn(cgraph, i_fa, m) ||
            so_matcher::root(m.fa->src[0]) != qkv.q_out || (m.gate && !so_disjoint(m.out, { m.gate }, m.gate))) {
        return 0;
    }
    for (int j = i; j < i_fa; ++j) { // only the attention reads Q
        if (so_matcher::root(cgraph->nodes[j], true) == qkv.q_out && ggml_node_get_use_count(cgraph, j) != 1) {
            return 0;
        }
    }
    const ggml_tensor * K = m.fa->src[1], * V = m.fa->src[2], * mask = m.fa->src[3];
    if ((uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0 || (uintptr_t) mask->data % 16 != 0 || mask->nb[1] % 16 != 0) {
        return 0;
    }
    so_rope_params rope = { nullptr, 0.0f, 1.0f, 1.0f };
    if (qkv.rope) {
        float freq_base;
        memcpy(&freq_base,        (const int32_t *) qkv.rope->op_params + 5, sizeof(float));
        memcpy(&rope.freq_scale,  (const int32_t *) qkv.rope->op_params + 6, sizeof(float));
        memcpy(&rope.attn_factor, (const int32_t *) qkv.rope->op_params + 8, sizeof(float));
        rope.pos         = (const int32_t *) qkv.rope->src[1]->data;
        rope.theta_scale = powf(freq_base, -2.0f/SO_D);
    }
    const cudaStream_t stream = ctx.stream();
    const int n_rows    = qkv.n_rows;
    const int n_batches = K->ne[1]/SO_NB;
    // Long-context: 8 query rows per block halve K/V loads/unpack when the old schedule filled 160
    // blocks (n_chunks kept from SO_W=4; per-row arithmetic unchanged -> bit-identical). Short and
    // SWA regimes keep W=4 where W=8 would use only half the SMs.
    static const bool w8_enabled = [] { const char * e = getenv("GLIMMER_ATTN_W8"); return e && atoi(e) != 0; }();
    const int  ref_groups = 2*((n_rows + SO_W - 1)/SO_W);
    const bool attn_w8 = w8_enabled && n_rows % 8 == 0 && n_batches >= 120 && ref_groups*n_batches >= 480;
    const int  attn_w  = attn_w8 ? 8 : SO_W;
    const int n_groups  = (n_rows + attn_w - 1)/attn_w;
    const int n_chunks  = so_attn_chunks(n_rows, n_batches);
    const int n_heads   = 2*SO_HEADS*n_rows;
    const int n_vec     = (2*SO_HEADS + 4)*n_rows;

    const int64_t mask_stride = mask->nb[1]/sizeof(half);
    float scale;
    memcpy(&scale, m.fa->op_params, sizeof(float));

    ggml_cuda_pool_alloc<so_query>   query(ctx.pool(), (size_t) 2*n_rows);
    ggml_cuda_pool_alloc<float>      parts(ctx.pool(), (size_t) n_chunks*n_heads*SO_D);
    ggml_cuda_pool_alloc<float2>     meta (ctx.pool(), (size_t) n_chunks*n_heads);

    const ggml_cuda_kernel_launch_params params(dim3((n_vec + 7)/8, 1, 1), dim3(256, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(smallops_qkv, params,
        (const float4 *) qkv.q->data, (const float4 *) qkv.k->data, (const float4 *) qkv.v->data, (const float4 *) qkv.wq->data, (const float4 *) qkv.wk->data,
        query.ptr, (char *) qkv.k_set->data, (char *) qkv.v_set->data,
        (const int64_t *) qkv.k_set->src[1]->data, (const int64_t *) qkv.v_set->src[1]->data, rope, qkv.eps, n_vec);

    if (attn_w8) {
        const ggml_cuda_kernel_launch_params params_a(dim3(n_chunks, n_groups, 2), dim3(32*8, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(smallops_attn<8>, params_a,
            query.ptr, (const char *) K->data, (const char *) V->data, (const half *) mask->data, mask_stride,
            parts.ptr, meta.ptr, n_rows, n_batches, scale);
    } else {
        const ggml_cuda_kernel_launch_params params_a(dim3(n_chunks, n_groups, 2), dim3(32*SO_W, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(smallops_attn<SO_W>, params_a,
            query.ptr, (const char *) K->data, (const char *) V->data, (const half *) mask->data, mask_stride,
            parts.ptr, meta.ptr, n_rows, n_batches, scale);
    }

    ggml_cuda_u4_plan plan;
    if (m.gate && so_plan_weights(cgraph, m.last, m.out, plan) && plan.nu == SO_HEADS) {
        ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
        const ggml_cuda_kernel_launch_params params_c(dim3((n_heads + 7)/8, 1, 1), dim3(32, 8, 1), 0, stream);
        ggml_cuda_u4_dispatch(act.ptr, [&](auto * a, auto planes) {
            ggml_cuda_kernel_launch(smallops_attn_combine_u4<planes()>, params_c,
                (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, plan.lora_a, a, n_rows, n_chunks, plan.ncg);
        });
        ggml_cuda_u4_launch(ctx, plan, act.ptr);
        return plan.last;
    }
    const ggml_cuda_kernel_launch_params params_c(dim3((n_heads + 7)/8, 1, 1), dim3(256, 1, 1), 0, stream);
    if (m.gate) {
        ggml_cuda_kernel_launch(smallops_attn_combine<true>,  params_c, (const float4 *) parts.ptr, meta.ptr, (const float4 *) m.gate->data, (float4 *) m.out->data, n_heads, n_chunks);
    } else {
        ggml_cuda_kernel_launch(smallops_attn_combine<false>, params_c, (const float4 *) parts.ptr, meta.ptr, (const float4 *) nullptr,      (float4 *) m.out->data, n_heads, n_chunks);
    }
    return m.last;
}

static int so_fuse_norms(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_norms m;
    if (!so_match_norms(cgraph, i, m)) {
        return 0;
    }
    ggml_cuda_u4_plan plan;
    if (so_plan_weights(cgraph, m.last, m.out, plan) && !plan.lora_a) {
        ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
        int lines;
        const u4_first first = ggml_cuda_u4_first(plan, lines);
        const ggml_cuda_kernel_launch_params params(dim3(plan.ncol + (lines + 32*plan.nu - 1)/(32*plan.nu), 1, 1), dim3(32, plan.nu, 1), 0, ctx.stream());
        ggml_cuda_u4_dispatch(act.ptr, [&](auto * a, auto planes) {
            ggml_cuda_kernel_launch(smallops_norm_add_norm_u4<planes()>, params,
                (const float *) m.x->data, (const float *) m.w1->data, (const float *) m.res->data, (const float *) m.w2->data,
                (float *) m.sum->data, a, m.eps1, m.eps2, plan.nu, plan.ncg, plan.ncol, first);
        });
        ggml_cuda_u4_launch(ctx, plan, act.ptr);
        return plan.last - i;
    }
    if (ggml_nrows(m.x) < 5) { // the matmuls use the q8_1 copy of the unfused norm
        return 0;
    }
    const ggml_cuda_kernel_launch_params params(dim3(ggml_nrows(m.x), 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(smallops_norm_add_norm, params,
        (const float4 *) m.x->data, (const float4 *) m.w1->data, (const float4 *) m.res->data, (const float4 *) m.w2->data,
        (float4 *) m.sum->data, (float4 *) m.out->data, m.eps1, m.eps2, (int) m.x->ne[0]/4);
    return m.last - i;
}

//
// 8: scale -> scale -> tanh -> scale
//

static int so_fuse_softcap(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    so_matcher g{cgraph, i};
    const ggml_tensor * s1  = g.next(GGML_OP_SCALE);
    const ggml_tensor * s2  = g.next(GGML_OP_SCALE, s1);
    const ggml_tensor * t   = s2 ? g.next(GGML_OP_UNARY, s2) : nullptr;
    const ggml_tensor * out = t && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH ? g.next(GGML_OP_SCALE, t) : nullptr;
    if (!out || !so_f32_cont(s1->src[0]) || !so_f32_cont(out) || ggml_nelements(out) % 4 != 0 || ggml_nelements(out) > INT_MAX ||
            ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f || ggml_get_op_params_f32(out, 1) != 0.0f ||
            !g.elidable(i, { out }) || !so_disjoint(out, { s1->src[0] }, out)) {
        return 0;
    }
    const int n4 = ggml_nelements(out)/4;
    smallops_softcap<<<(n4 + 255)/256, 256, 0, ctx.stream()>>>((const float4 *) s1->src[0]->data, (float4 *) out->data,
        ggml_get_op_params_f32(s1, 0), ggml_get_op_params_f32(s2, 0), ggml_get_op_params_f32(out, 0), n4);
    CUDA_CHECK(cudaGetLastError());
    return g.at[g.n - 1] - i;
}

static __global__ void smallops_tree_mask(const int * __restrict__ pos, half * __restrict__ out, const int64_t ld, const int n_kv, const int n_swa) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x, i = blockIdx.y, N = gridDim.y;
    if (c >= n_kv) {
        return;
    }
    const int4 * tok = (const int4 *) (pos + n_kv); // position, cell, ancestor bits
    const int4 t = tok[i];
    bool keep = pos[c] >= 0 && pos[c] <= t.x && (n_swa <= 0 || t.x - pos[c] < n_swa);
    // The cells before the root belong to no token of the tree.
    for (int k = 0; keep && pos[c] >= tok[0].x && k < N; k++) {
        keep = tok[k].y != c || ((unsigned) (k < 32 ? t.z : t.w) >> (k & 31) & 1);
    }
    out[i*ld + c] = keep ? 0.0f : -INFINITY;
}

void ggml_cuda_op_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_kv = dst->ne[0];
    smallops_tree_mask<<<dim3((n_kv + 255)/256, dst->ne[1]), 256, 0, ctx.stream()>>>((const int *) dst->src[0]->data, (half *) dst->data,
        dst->nb[1]/sizeof(half), n_kv, ggml_get_op_params_i32(dst, 0));
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_try_fuse_smallops(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const int mode = ggml_cuda_smallops_mode();
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM:
            if ((mode & 3) == 3) {
                if (const int last = so_fuse_attn(ctx, cgraph, i)) {
                    return last - i;
                }
            }
            return mode & 4 ? so_fuse_norms(ctx, cgraph, i) : 0;
        case GGML_OP_SCALE:
            return mode & 8 ? so_fuse_softcap(ctx, cgraph, i) : 0;
        default:
            return 0;
    }
}

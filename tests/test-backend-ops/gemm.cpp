#include "common.h"


// The persistent SYCL weight reorder installs on the first small-batch mul_mat; a
// later >8-column mul_mat on the same weight goes through the fused-dequant GEMM /
// conversion routes, which must decode the reordered layout (regression test for the
// #29107 crash: the plain fused-dequant GEMM decoded standard layout unconditionally).
struct test_mul_mat_reorder_then_big_batch : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const int n; // cols of the big batch
    const int m; // rows

    std::string vars() override {
        return VARS_TO_STR3(type, n, m);
    }

    test_mul_mat_reorder_then_big_batch(ggml_type type = GGML_TYPE_IQ3_S, int n = 64, int m = 64)
        : type(type), n(n), m(m) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 1*256, m);
        ggml_set_name(w, "w");

        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, 1);
        ggml_set_name(x1, "x1");

        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, n);
        ggml_set_name(x2, "x2");

        ggml_tensor * mm1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(mm1, "mm1");

        ggml_tensor * mm2 = ggml_mul_mat(ctx, w, x2);
        ggml_set_name(mm2, "mm2");

        // mm1 is the first source of the final ADD, so the reorder-installing
        // small-batch mul_mat is computed before the big-batch one
        return ggml_add(ctx, ggml_repeat(ctx, mm1, mm2), mm2);
    }
};

// the depth mix of Inkling 2 as mix() builds it: states = [stack; rms_norm(cur)], softmax of the scores against Q queries,
// the weighted sum as [Q, n, T]; shared_norm: the norm of cur also has another use, so it is computed before the mix
struct test_depth_mix : public test_case {
    const int64_t n, B, Q, T;
    const bool    shared_norm;
    const int64_t cur_pad;
    const int64_t cur_off;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DEPTH_MIX";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR7(n, B, Q, T, shared_norm, cur_pad, cur_off);
    }

    test_depth_mix(int64_t n = 2304, int64_t B = 8, int64_t Q = 1, int64_t T = 1, bool shared_norm = false, int64_t cur_pad = 0,
                    int64_t cur_off = 0)
        : n(n), B(B), Q(Q), T(T), shared_norm(shared_norm), cur_pad(cur_pad), cur_off(cur_off) {}

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        ggml_tensor * stack = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, B, T);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n + cur_pad, T);
        ggml_tensor * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, Q);
        ggml_set_name(stack, "stack");
        ggml_set_name(cur, "cur");

        // the rows of cur are cur_pad elements apart and start cur_off elements into the row (cur_off <= cur_pad)
        ggml_tensor * cur_rows = cur_pad == 0 ? ggml_reshape_3d(ctx, cur, n, 1, T) :
            ggml_view_3d(ctx, cur, n, 1, T, cur->nb[1], cur->nb[1], cur_off * sizeof(float));

        ggml_tensor * norm = ggml_rms_norm(ctx, cur_rows, 1e-6f);
        if (shared_norm) {
            ggml_tensor * other = ggml_scale(ctx, norm, 2.0f);
            if (gf) {
                ggml_build_forward_expand(gf, other);
            }
            verify.push_back(other);
        }

        ggml_tensor * states  = ggml_concat(ctx, stack, norm, 1);
        ggml_tensor * queries = T == 1 ? query : ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, Q, T));
        ggml_tensor * scores  = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, states, queries), nullptr, 1.0f/sqrtf((float) n), 0.0f);
        ggml_tensor * out     = ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -3.0f, 3.0f);
        }
    }
};

static int32_t test_get_op_params_i32(const ggml_tensor * tensor, uint32_t i) {
    GGML_ASSERT(i < GGML_MAX_OP_PARAMS / sizeof(int32_t));
    return tensor->op_params[i];
}

// true if any node of the given op requests 8-bit src1 (GGML_PREC_Q8)
static bool graph_mul_mat_hi_prec_act(ggml_cgraph * gf, ggml_op op) {
    if (gf == nullptr) {
        return false;
    }

    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (nodes[i]->op == op && test_get_op_params_i32(nodes[i], 3) == GGML_PREC_Q8) {
            return true;
        }
    }

    return false;
}

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs
    const bool src_overlap; // a and b are overlapping views of the same tensor
    const int64_t m_v; // rows of a in memory, the batches of a are strided for m_v > m, no view for m_v == 0
    const int64_t pad; // bytes after the m_v rows of each batch of a, so nb[2] of a is not a multiple of nb[1]
    const size_t offset_a; // byte offset of the a view when k_v > k or m_v > m
    const bool weights; // a in a weights buffer (CUDA with PDL reads weights early)
    const int scale_gran; // weight scale granularity: 0=default, 1=per-tensor, 2=per-output-channel
    const bool scale_view;

    std::string vars() override {
        std::string s = VARS_TO_STR16(type_a, type_b, m, n, k, bs, nr, per, k_v, o, src_overlap, m_v, pad, offset_a, scale_gran, scale_view);
        if (weights) {
            s += ",weights=1";
        }
        return s;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1, bool src_overlap = false, int64_t m_v = 0, int64_t pad = 0, size_t offset_a = 0, bool weights = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o), src_overlap(src_overlap), m_v(m_v), pad(pad), offset_a(offset_a), weights(weights), scale_gran(scale_gran), scale_view(scale_view) {}

    bool use_weight_context() override {
        return weights;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_a = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_a);

        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(m_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx_a, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else if (src_overlap) {
            GGML_ASSERT(type_a == type_b);
            GGML_ASSERT(k_v == 0);
            GGML_ASSERT(m_v == 0);
            GGML_ASSERT(ctx_a == ctx); // not handled: b is a view of the same tensor

            // a and b are interleaved views of the same tensor: (e.g. fused QKV in MiniMax-01)
            ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, 2*k, std::max(m, n), bs[0]*nr[0], bs[1]*nr[1]);
            ggml_set_name(base, "base");

            a = ggml_view_4d(ctx, base, k, m, bs[0],       bs[1],       base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_view_4d(ctx, base, k, n, bs[0]*nr[0], bs[1]*nr[1], base->nb[1], base->nb[2], base->nb[3], k*ggml_type_size(type_a));
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            const int64_t m_physical = m_v == 0 ? m : m_v + (pad != 0);
            a = ggml_new_tensor_4d(ctx_a, type_a, k_physical, m_physical, bs[0], bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n,          bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                GGML_ASSERT(offset_a <= ggml_row_size(type_a, k_v) - ggml_row_size(type_a, k));
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], offset_a);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            if (m_v != 0) {
                GGML_ASSERT(m_v > m);
                GGML_ASSERT(pad < (int64_t) a->nb[1]);
                GGML_ASSERT(k_v != 0 || offset_a <= (m_v - m)*a->nb[1]);
                a = ggml_view_4d(ctx, a, k, m, bs[0], bs[1], a->nb[1], m_v*a->nb[1] + pad, a->nb[3], k_v == 0 ? offset_a : 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MUL_MAT with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_compute_type : public test_mul_mat {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1}, int scale_gran = 0,
            ggml_type set_type = GGML_TYPE_COUNT)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    using test_mul_mat::build_graph;
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    const ggml_type type_dst;

    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_type type_dst = GGML_TYPE_F32)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), type_dst(type_dst) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    std::string vars() override {
        std::string s = test_mul_mat::vars();
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations), or with prec = GGML_PREC_Q4 the W4A4 path requested by the graph
struct test_mul_mat_w4a8 : public test_mul_mat {
    const ggml_prec prec;

    test_mul_mat_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_prec prec = GGML_PREC_Q8)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), prec(prec) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, prec, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return prec == GGML_PREC_Q4 ? "MUL_MAT_W4A4_REQ" : "MUL_MAT_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16,
// which cannot hold the src1 values that the BF16 range allows
struct test_mul_mat_prec_src1_bf16 : public test_mul_mat {
    test_mul_mat_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16";
    }
};

// src1 GGML_PREC_F32: the implementation can not convert src1 or the F32 src0 tiles down to F16 or TF32
struct test_mul_mat_prec_src1_f32 : public test_mul_mat {
    test_mul_mat_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    double max_nmse_err() override {
        return 1e-10;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_F32";
    }
};

// src1 GGML_PREC_BF16 with src0 values outside the F16 range: the F32 src0 tiles must not be downcast to F16
struct test_mul_mat_prec_src1_bf16_src0 : public test_mul_mat_prec_src1_bf16 {
    test_mul_mat_prec_src1_bf16_src0(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat_prec_src1_bf16(type_a, m, n, k, bs, nr) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16_SRC0";
    }
};

// FP4 native W4A4 path (default precision)
struct test_mul_mat_w4a4 : public test_mul_mat {
    test_mul_mat_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_W4A4";
    }
};

static void init_mul_mat_id_ids(ggml_context * ctx, int n_mats, bool skip = false) {

    std::random_device rd;
    std::default_random_engine rng(rd());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) {
            continue;
        }
        for (int64_t r = 0; r < ggml_nrows(t); r++) {
            std::vector<int32_t> data(t->ne[0]);
            for (int i = 0; i < t->ne[0]; i++) {
                data[i] = i % n_mats;
            }
            std::shuffle(data.begin(), data.end(), rng);
            if (skip) {
                mask_skipped_ids(data, r);
            }
            ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
        }
    }
}

static void init_mul_mat_id_tensors(ggml_context * ctx, int n_mats, bool skip = false) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (skip && t->op != GGML_OP_NONE && !ggml_is_view_op(t->op) && t->type == GGML_TYPE_F32) {
            // a result row of a skipped slot that is not written stays NaN
            std::vector<float> data(ggml_nelements(t), NAN);
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else if (skip && t->op != GGML_OP_NONE && !ggml_is_view_op(t->op) && t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> data(ggml_nelements(t), ggml_fp32_to_bf16(NAN));
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else if (t->type != GGML_TYPE_I32) {
            init_tensor_uniform(t);
        }
    }
    init_mul_mat_id_ids(ctx, n_mats, skip);
}

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value
    const int scale_gran; // weight scale granularity: 0=default, 1=per-expert scalar, 2=per-channel-per-expert, 3=per-tensor +inf
    const bool scale_view;

    std::string vars() override {
        return VARS_TO_STR13(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip, scale_gran, scale_view);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT_ID) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), m_v(m_v), ids_offset(ids_offset), skip(skip), scale_gran(scale_gran), scale_view(scale_view) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * s = nullptr;
        if (scale_gran == 3) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_gran == 2) {
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        }
        if (s && skip && !scale_view && scale_gran != 3) {
            const int64_t n_channels = scale_gran == 2 ? m : 1;
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_channels, n_mats + 1);
            ggml_set_name(storage, "scale_storage");
            s = scale_gran == 2 ? ggml_view_2d(ctx, storage, m, n_mats, storage->nb[1], storage->nb[1]) :
                ggml_view_1d(ctx, storage, n_mats, sizeof(float));
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
        if (ggml_tensor * storage = ggml_get_tensor(ctx, "scale_storage")) {
            // A skipped expert must not read the scale row before the view.
            std::vector<float> prefix(storage->ne[0], NAN);
            ggml_backend_tensor_set(storage, prefix.data(), 0, prefix.size()*sizeof(float));
        }
        if (scale_gran == 3) {
            // skipped slots stay zero with an infinite scale, positive inputs keep the other slots at +inf
            for (const char * name : {"as", "b"}) {
                init_tensor_uniform(ggml_get_tensor(ctx, name), 0.1f, 1.0f);
            }
            const float inf = INFINITY;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), &inf, 0, sizeof(float));
        }
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
};

// MUL_MAT_ID with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_id_compute_type : public test_mul_mat_id {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_id_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b,
            int64_t m, int64_t n, int64_t k, int scale_gran = 0, ggml_type set_type = GGML_TYPE_COUNT, bool skip = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, 0, false, skip, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat_id::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// MUL_MAT_ID with expert ids repeated within a token's row
struct test_mul_mat_id_dup : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        std::default_random_engine rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (rng() % 4 == 0) ? (int32_t) (rng() % n_mats) : 0;   // repeated ids, mostly expert 0
                    }
                    if (r == ggml_nrows(t) - 1) {
                        data[ids_offset ? 1 : 0] = n_mats - 1;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with weights beyond the f16 range (|w| up to 1e5), which a BF16 weight can hold
struct test_mul_mat_id_wide_range : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",wide_range=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "as"), -1e5f, 1e5f);
    }
};

// MUL_MAT_ID with all slots skipped, the result is all zeros
struct test_mul_mat_id_skip_all : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",skip_all=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32 && !ggml_is_view_op(t->op)) {
                std::vector<int32_t> data(ggml_nelements(t), -1);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

// FP4 W4A8 path on the MoE path (GGML_PREC_Q8 on src1 disallows 4-bit activations)
struct test_mul_mat_id_w4a8 : public test_mul_mat_id {
    test_mul_mat_id_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16
struct test_mul_mat_id_prec_src1_bf16 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_BF16";
    }
};

struct test_mul_mat_id_prec_src1_f32 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    double max_nmse_err() override {
        if (type_a == GGML_TYPE_F32 || type_a == GGML_TYPE_F16) {
            return 1e-10;
        }
        return test_mul_mat_id::max_nmse_err();
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_F32";
    }
};

// FP4 native W4A4 path on the MoE path (default precision)
struct test_mul_mat_id_w4a4 : public test_mul_mat_id {
    test_mul_mat_id_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A4";
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const uint32_t o; // number of outputs
    const bool mul;
    const bool skip; // set some ids to a negative value

    std::string vars() override {
        return VARS_TO_STR11(type_a, type_b, n_mats, n_used, b, m, n, k, o, mul, skip);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id_fusion(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, uint32_t o = 1, bool mul = false, bool skip = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), o(o), mul(mul), skip(skip) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        auto build_mul_mat_id = [&](ggml_tensor * a) {
            ggml_tensor * s = ggml_needs_scale(type_a) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats) : nullptr;
            return ggml_mul_mat_id_ext(ctx, a, b, ids, s, nullptr);
        };

        ggml_tensor * out = build_mul_mat_id(as);
        ggml_set_name(out, "out");

        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * a2 = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
            ggml_tensor * out2 = build_mul_mat_id(a2);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        if (mul) {
            std::array<int64_t, 4> ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ne[0] = 1;
            ggml_tensor * m = ggml_new_tensor(ctx, out->type, 4, ne.data());
            out = ggml_mul(ctx, out, m);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_FUSION";
    }
};

struct test_mul_mat_id_shared : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const int64_t n;
    const bool skip; // set some ids to a negative value
    const ggml_type type_dst;
    ggml_tensor * routed = nullptr;
    ggml_tensor * shared = nullptr;

    test_mul_mat_id_shared(ggml_type type, int64_t n, bool skip = false, ggml_type type_dst = GGML_TYPE_F32) :
        type(type), n(n), skip(skip), type_dst(type_dst) {}

    std::string vars() override {
        std::string s = VARS_TO_STR3(type, n, skip);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_ID_SHARED"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { routed, shared }; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, n);
        ggml_tensor * input_ids = ggml_reshape_3d(ctx, input, 512, 1, n);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n);
        ggml_set_name(ids, "ids");
        ggml_tensor * up = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * shared_up = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_tensor * shared_gate = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_set_compute_type(ctx, type_dst);
        routed = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate, input_ids, ids), ggml_mul_mat_id(ctx, up, input_ids, ids));
        shared = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, shared_gate, input), ggml_mul_mat(ctx, shared_up, input));
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return ggml_add(ctx, routed, ggml_reshape_3d(ctx, shared, 128, 1, n));
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, 8, skip);
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;
    const bool view_a;

    std::string vars() override {
        return VARS_TO_STR9(type_a, type_b, m, n, k, bs, nr, trans_b, view_a);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false, bool view_a = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b), view_a(view_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m + (view_a ? 1 : 0), k, bs[0], bs[1]);
        if (view_a) {
            a = ggml_view_4d(ctx, a, m, k, bs[0], bs[1], a->nb[1], a->nb[2], a->nb[3], ggml_type_size(type_a));
        }
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// mul_mat with 4-bit src1 requested by the graph (GGML_PREC_Q4): the FP4 W4A4 path also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_src1_q4 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=q4";
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }
};

// mul_mat with 4-bit src1 and the src1 rows scaled by 1, 5, ..., 25 (period 7): with a src1 scale per row (FP4 W4A4) the scale of a wrong row changes the result.
// Period 7 does not divide the row offsets of other channels and samples for the shapes used here, so a wrong channel or sample also changes it.
struct test_mul_mat_rows_scaled : public test_mul_mat_src1_q4 {
    using test_mul_mat_src1_q4::test_mul_mat_src1_q4;

    std::string vars() override {
        return test_mul_mat_src1_q4::vars() + ",src1_rows=x1..x25";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] *= 1.0f + 4.0f*((int64_t) i / t->ne[0] % 7);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

// mul_mat with the default src1 precision and at most 8 columns: CUDA keeps 8-bit src1 there (MMVQ or few-row MMQ W4A8), so the W4A8 tolerance applies also on Blackwell.
// Checks that the default does not switch to 4-bit src1.
struct test_mul_mat_8bit_default : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=default_8bit";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        GGML_ASSERT(n <= 8);
        return test_mul_mat::max_nmse_err();
    }
};

// mul_mat with the src1 values scaled by 2^(r % 3 + u % 3), r the src1 row and u the block of 256 values in the row.
// CUDA few-row MMQ for F8_E4M3 converts src1 to F16 with a power of 2 scale per 256 values and src1 row. With these values the scales differ, so a wrong or missing scale changes the result.
struct test_mul_mat_src1_pow2 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                const int64_t r = (int64_t) i / t->ne[0];
                const int64_t u = (int64_t) i % t->ne[0] / 256;
                data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

enum mul_mat_add_mode {
    MUL_MAT_ADD_MM_RES,     // mm + res
    MUL_MAT_ADD_RES_MM,     // res + mm
    MUL_MAT_ADD_ROW,        // mm + a one-row res, which a same-shape fusion must leave alone
    MUL_MAT_ADD_RES_INPLACE, // res += mm
    MUL_MAT_ADD_B_INPLACE,   // b += mm: the sum overwrites the mat-mul input (m == k)
    MUL_MAT_ADD_MM_MM,       // mm2 + mm: the residual is itself a mat-mul output, so both operands are MUL_MAT
};

static std::string var_to_str(mul_mat_add_mode mode) {
    switch (mode) {
        case MUL_MAT_ADD_MM_RES:      return "mm+res";
        case MUL_MAT_ADD_RES_MM:      return "res+mm";
        case MUL_MAT_ADD_ROW:         return "mm+row";
        case MUL_MAT_ADD_RES_INPLACE: return "res+=mm";
        case MUL_MAT_ADD_B_INPLACE:   return "b+=mm";
        case MUL_MAT_ADD_MM_MM:       return "mm2+mm";
    }
    return "unknown";
}

// mul_mat followed by an add of a residual, which backends may fuse into the mat-mul
struct test_mul_mat_add : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const mul_mat_add_mode mode;
    const ggml_type type_dst; // type of the mat-mul results
    const ggml_type type_res; // type of the residual

    test_mul_mat_add(ggml_type type_a, int64_t m, int64_t n, int64_t k, mul_mat_add_mode mode = MUL_MAT_ADD_MM_RES,
            ggml_type type_dst = GGML_TYPE_F32, ggml_type type_res = GGML_TYPE_F32)
        : type_a(type_a), m(m), n(n), k(k), mode(mode), type_dst(type_dst), type_res(type_res) {
        GGML_ASSERT(mode != MUL_MAT_ADD_B_INPLACE || m == k);
    }

    std::string vars() override {
        std::string s = VARS_TO_STR5(type_a, m, n, k, mode);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        if (type_res != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_res);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ADD";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, type_a,        k, m);
        ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, type_res, m, mode == MUL_MAT_ADD_ROW ? 1 : n);

        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * mm  = ggml_mul_mat(ctx, a, b);
        ggml_tensor * out = nullptr;
        switch (mode) {
            case MUL_MAT_ADD_MM_RES:
            case MUL_MAT_ADD_ROW:         out = ggml_add(ctx, mm, res);         break;
            case MUL_MAT_ADD_RES_MM:      out = ggml_add(ctx, res, mm);         break;
            case MUL_MAT_ADD_RES_INPLACE: out = ggml_add_inplace(ctx, res, mm); break;
            case MUL_MAT_ADD_B_INPLACE:   out = ggml_add_inplace(ctx, b, mm);   break;
            case MUL_MAT_ADD_MM_MM:
                {
                    ggml_tensor * a2  = ggml_new_tensor_2d(ctx, type_a, k, m);
                    ggml_tensor * mm2 = ggml_mul_mat(ctx, a2, b);
                    out = ggml_add(ctx, mm2, mm);
                } break;
        }
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        ggml_set_name(out, "out");

        return out;
    }
};

// A mul_mat followed by a chain of elementwise ops (bias, activation, gate, ...), which a backend
// may fuse into the mat-mul. Each entry of ops is one of:
// - add, sub, mul, div: x op o, with a new operand o; rsub and rdiv compute o - x and o / x
// - scale, reshape, or the name of a unary op
// - the name of a GLU op (split form), with x as the activated input, or with a "b:" prefix as
//   the multiplier
// - set_rows or set_rows_f32 (last): store the columns of x as rows of an f16 or f32 tensor
struct test_mul_mat_epilogue : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::vector<std::string> ops;
    const ggml_type type_operand;
    const bool broadcast; // the operands have one column, which is broadcast to all n
    // The weight scale: 0 none, 1 one value, 2 one per row, 3 one per row in a strided view. The
    // mat-vec applies 1 and 2 before the epilogue; 3 is applied by a later dispatch.
    const int weight_scale;

    test_mul_mat_epilogue(ggml_type type_a, int64_t m, int64_t n, int64_t k, std::vector<std::string> ops,
                          ggml_type type_operand = GGML_TYPE_F32, bool broadcast = false, int weight_scale = 0)
        : type_a(type_a), m(m), n(n), k(k), ops(std::move(ops)), type_operand(type_operand), broadcast(broadcast),
          weight_scale(weight_scale) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        return VARS_TO_STR8(type_a, m, n, k, chain, type_operand, broadcast, weight_scale);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // The rounding error of the mat-mul (e.g. of f16 weights) grows with the size of its results,
        // and exp turns it into a relative error of the same size. So with exp the inputs are smaller,
        // which keeps the results near 1.
        const float range = std::find(ops.begin(), ops.end(), "exp") != ops.end() ? 0.25f : 1.0f;
        const bool rdiv = std::find(ops.begin(), ops.end(), "rdiv") != ops.end();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                // distinct destination rows for set_rows
                std::vector<int64_t> rows(ggml_nelements(t));
                for (size_t i = 0; i < rows.size(); ++i) {
                    rows[i] = 2 * i + 1;
                }
                ggml_backend_tensor_set(t, rows.data(), 0, ggml_nbytes(t));
                continue;
            }
            // keep the operands away from zero, since some ops divide by them
            if (strncmp(t->name, "operand", 7) == 0) {
                init_tensor_uniform(t, 0.5f, 1.0f);
            } else if (rdiv) {
                // The matmul is the denominator. Positive inputs prevent cancellation.
                init_tensor_uniform(t, 0.125f, 0.25f);
            } else {
                init_tensor_uniform(t, -range, range);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * s = nullptr;
        if (weight_scale == 1) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (weight_scale == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (weight_scale == 3) {
            // every other float of a [2, m] tensor (from the start, since Vulkan binds the scale unaligned)
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, m);
            s = ggml_view_2d(ctx, s, 1, m, s->nb[1], 0);
            s = ggml_permute(ctx, s, 1, 0, 2, 3);
        }
        ggml_tensor * x = ggml_mul_mat_ext(ctx, a, b, s, nullptr);

        for (const std::string & op : ops) {
            if (op == "reshape") {
                // [m, n] -> [m, 1, n], like the GDN gate projections
                x = ggml_reshape_3d(ctx, x, x->ne[0], 1, ggml_nelements(x) / x->ne[0]);
                continue;
            }
            if (op == "sqr") {
                x = ggml_sqr(ctx, x);
                continue;
            }
            if (op == "scale") {
                x = ggml_scale_bias(ctx, x, 0.75f, 0.25f);
                continue;
            }
            if (op == "set_rows" || op == "set_rows_f32") {
                ggml_tensor * dst  = ggml_new_tensor_4d(ctx, op == "set_rows" ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                                        x->ne[0], 2 * x->ne[1] + 1, x->ne[2], x->ne[3]);
                ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, x->ne[1], x->ne[2], x->ne[3]);
                x = ggml_set_rows(ctx, dst, x, rows);
                continue;
            }
            ggml_unary_op unary = GGML_UNARY_OP_COUNT;
            for (int u = 0; u < GGML_UNARY_OP_COUNT; ++u) {
                std::string name = ggml_unary_op_name((ggml_unary_op) u);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == op) {
                    unary = (ggml_unary_op) u;
                }
            }
            if (unary != GGML_UNARY_OP_COUNT) {
                x = ggml_unary(ctx, x, unary);
                continue;
            }
            const bool x_is_b = op.rfind("b:", 0) == 0;
            const std::string glu_name = x_is_b ? op.substr(2) : op;
            ggml_glu_op glu = GGML_GLU_OP_COUNT;
            for (int g = 0; g < GGML_GLU_OP_COUNT; ++g) {
                std::string name = ggml_glu_op_name((ggml_glu_op) g);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == glu_name) {
                    glu = (ggml_glu_op) g;
                }
            }
            if (glu != GGML_GLU_OP_COUNT) {
                ggml_tensor * o = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, x->ne);
                ggml_set_name(o, "glu_operand");
                ggml_tensor * a = x_is_b ? o : x;
                ggml_tensor * b = x_is_b ? x : o;
                x = glu == GGML_GLU_OP_SWIGLU_OAI ? ggml_swiglu_oai(ctx, a, b, 1.702f, 7.0f) : ggml_glu_split(ctx, a, b, glu);
                continue;
            }
            int64_t ne[GGML_MAX_DIMS] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
            if (broadcast) {
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    ne[d] = 1;
                }
            }
            ggml_tensor * o = ggml_new_tensor(ctx, type_operand, GGML_MAX_DIMS, ne);
            ggml_set_name(o, "operand");
            if      (op == "add")  { x = ggml_add(ctx, x, o); }
            else if (op == "sub")  { x = ggml_sub(ctx, x, o); }
            else if (op == "mul")  { x = ggml_mul(ctx, x, o); }
            else if (op == "div")  { x = ggml_div(ctx, x, o); }
            else if (op == "rsub") { x = ggml_sub(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else if (op == "rdiv") { x = ggml_div(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else { GGML_ABORT("unknown op %s", op.c_str()); }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// Mat-vecs whose result is split into parts (slices, permutations) that are processed and stored
// separately, as when a fused projection is split up afterwards. A backend may fuse each part's ops
// into the mat-vec.
struct test_mul_mat_branches : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type_a;
    const int64_t n;
    const std::string pattern;
    std::vector<ggml_tensor *> outputs;

    test_mul_mat_branches(ggml_type type_a, int64_t n, std::string pattern)
        : type_a(type_a), n(n), pattern(std::move(pattern)) {}

    std::string vars() override { return VARS_TO_STR3(type_a, n, pattern); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_BRANCHES";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    double max_nmse_err() override {
        // with a quantized a, the CPU also quantizes b, which shows with k = 256 (also unfused)
        return ggml_is_quantized(type_a) ? 2e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t k = 256;
        outputs.clear();
        auto output = [&](ggml_tensor * t, const char * name) {
            ggml_set_name(t, name);
            outputs.push_back(t);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        if (pattern == "permute") {
            // per-head projections [m, n, h] made contiguous as [m, h, n] (MLA)
            const int64_t m = 64, h = 6;
            ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, k, m, h);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, h);
            ggml_tensor * x = ggml_mul_mat(ctx, a, b);
            return output(ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), "out");
        }
        const int64_t m = 160;
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * x = ggml_mul_mat(ctx, a, b);
        const size_t f = sizeof(float);
        if (pattern == "slices") {
            // split like Mamba-2's in_proj into z | xbc | dt, where xbc is read by an op that
            // can't be fused
            output(ggml_cont(ctx, ggml_view_2d(ctx, x, 64, n, x->nb[1], 0)), "z");
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            output(ggml_add(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, 16, n, x->nb[1], 144 * f)), bias), "dt");
            return output(ggml_sin(ctx, ggml_view_2d(ctx, x, 80, n, x->nb[1], 64 * f)), "out");
        }
        if (pattern == "heads") {
            // per-head slices of a [128 + 32, n] projection, viewed as strided [32, 4, n] and made contiguous
            output(ggml_cont(ctx, ggml_view_3d(ctx, x, 32, 4, n, 32 * f, x->nb[1], 0)), "q");
            return output(ggml_cont(ctx, ggml_view_2d(ctx, x, 32, n, x->nb[1], 128 * f)), "out");
        }
        if (pattern == "cpy") {
            // copied into a strided f16 view of a bigger tensor, like a cache
            ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * m, n + 1);
            ggml_tensor * view  = ggml_view_2d(ctx, cache, m, n, cache->nb[1], m * ggml_type_size(GGML_TYPE_F16));
            ggml_tensor * o     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_cpy(ctx, ggml_add(ctx, x, o), view), "out");
        }
        if (pattern == "inplace") {
            // an in-place op, whose output is a view of x
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_add_inplace(ctx, ggml_scale(ctx, x, 0.5f), o), "out");
        }
        if (pattern == "cpy_transposed") {
            // copied into a transposed view
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m);
            return output(ggml_cpy(ctx, x, ggml_transpose(ctx, dst)), "out");
        }
        if (pattern == "concat_conv") {
            // the conv input of a Mamba or GDN layer: the state, followed by xbc transposed, along dim 0
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 128);
            ggml_tensor * xbc   = ggml_transpose(ctx, ggml_view_2d(ctx, x, 128, n, x->nb[1], 0));
            return output(ggml_concat(ctx, state, xbc, 0), "out");
        }
        if (pattern == "concat_rows") {
            // x first, then the other rows; x is the bigger part, so some threads copy nothing
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, 2);
            ggml_tensor * o    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_concat(ctx, ggml_add(ctx, x, o), rows, 1), "out");
        }
        if (pattern == "multi_use") {
            // a value that is also read by another node, so it is stored and also processed further
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            ggml_tensor * y = ggml_add(ctx, x, o);
            output(ggml_mul(ctx, y, o), "z");
            return output(ggml_sin(ctx, y), "out");
        }
        GGML_ABORT("unknown pattern %s", pattern.c_str());
    }
};

struct test_mul_mat_fusion : public test_case {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    const ggml_type type;
    const ggml_glu_op glu_op;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool use_id;
    const int n_mats;
    const int n_used;
    const bool b;        // broadcast b matrix (only for use_id)
    const bool with_bias;
    const bool with_gate;
    const bool with_lane_scale;
    std::array<int64_t, 2> batch_dims;
    const bool skip; // set some ids to a negative value (only for use_id)
    const ggml_type type_b; // type of the input
    const ggml_type type_dst; // type of the mat-mul results

    test_mul_mat_fusion(ggml_type type, ggml_glu_op op, int64_t m, int64_t n, int64_t k,
                        bool use_id = false, int n_mats = 1, int n_used = 1, bool b = false, bool with_bias = false, bool with_gate = true,
                        bool with_lane_scale = false, std::array<int64_t, 2> batch_dims = {4, 2}, bool skip = false,
                        ggml_type type_b = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32)
    : type(type), glu_op(op), m(m), n(n), k(k), use_id(use_id), n_mats(n_mats), n_used(n_used), b(b), with_bias(with_bias),
        with_gate(with_gate), with_lane_scale(with_lane_scale), batch_dims(batch_dims), skip(skip), type_b(type_b), type_dst(type_dst) {
        if (use_id) {
            GGML_ASSERT(n_used <= n_mats);
        }
    }

    std::string vars() override {
        std::string s = VARS_TO_STR14(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims, skip);
        if (type_b != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_b);
        }
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return use_id && (with_lane_scale || ggml_needs_scale(type)); }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
                constexpr float limit = 10.0f;
                out                   = ggml_swiglu_clamp(ctx, ffn_gate, ffn_up, limit);
            } else {
                out = ggml_glu_split(ctx, ffn_gate, ffn_up, glu_op);
            }
        }
        return out;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = build_graph_impl(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return out;
    }

    ggml_tensor * build_graph_impl(ggml_context * ctx, ggml_context * ctx_weights) {
        if (!use_id) {
            const int              channels = batch_dims[0];
            const int              samples  = batch_dims[1];
            std::array<int64_t, 4> ne       = { k, m, channels, samples };
            std::array<int64_t, 4> ne0      = { k, n, channels, samples };

            ggml_tensor * cur  = ggml_new_tensor(ctx, type_b, 4, ne.data());
            ggml_tensor * gate = with_gate ? ggml_new_tensor(ctx, type, 4, ne0.data()) : nullptr;
            ggml_tensor * up   = ggml_new_tensor(ctx, type, 4, ne0.data());

            auto build_lane_up = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(up->type))
                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_tensor * ffn_up = ggml_mul_mat_ext(ctx, up, cur, scale, nullptr);
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne = { ffn_up->ne[0], 1, channels, samples };
                    ggml_tensor * up_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_up = ggml_add(ctx, ffn_up, up_bias);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(gate->type))
                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_tensor * ffn_gate = ggml_mul_mat_ext(ctx, gate, cur, scale, nullptr);
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne   = { ffn_gate->ne[0], 1, channels, samples };
                    ggml_tensor * gate_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_gate = ggml_add(ctx, ffn_gate, gate_bias);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> bias2_ne   = { out->ne[0], 1, channels, samples };
            ggml_tensor * bias2 = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias2_ne.data());
            out = ggml_add(ctx, out, bias2);

            ggml_set_name(out, "out");
            return out;
        } else {
            ggml_tensor * gates = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ups   = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);

            if (n_used != n_mats) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }

            ggml_tensor * cur = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");

            auto build_lane_up = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(ups->type))
                    ? ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats) : nullptr;
                ggml_tensor * ffn_up = ggml_mul_mat_id_ext(ctx, ups, cur, ids, scale, nullptr);
                if (with_bias) {
                    ggml_tensor * up_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_up->ne[0], n_mats);
                    ffn_up = ggml_add_id(ctx, ffn_up, up_bias_param, ids);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(gates->type))
                    ? ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats) : nullptr;
                ggml_tensor * ffn_gate = ggml_mul_mat_id_ext(ctx, gates, cur, ids, scale, nullptr);
                if (with_bias) {
                    ggml_tensor * gate_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_gate->ne[0], n_mats);
                    ffn_gate = ggml_add_id(ctx, ffn_gate, gate_bias_param, ids);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> scale_ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ggml_tensor * scale = ggml_new_tensor(ctx, out->type, 4, scale_ne.data());
            out = ggml_mul(ctx, out, scale);

            ggml_set_name(out, "out");
            return out;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats, skip);
        }
    }

    double max_nmse_err() override {
        return 5e-3;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // 4-bit activations on Blackwell, see test_mul_mat
        if (type == GGML_TYPE_NVFP4 && !graph_mul_mat_hi_prec_act(gf, use_id ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }
};

// Fused gate/up/GLU with GGML_PREC_Q8 on src1, e.g. a W4A16 NVFP4 checkpoint (W4A8, see test_mul_mat_w4a8)
struct test_mul_mat_fusion_w4a8 : public test_mul_mat_fusion {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A8";
    }
};

// FP4 W4A4 path requested by the graph (GGML_PREC_Q4 on src1), also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_fusion_w4a4_req : public test_mul_mat_fusion {
    // lives in gemm.cpp, also when the output op belongs to another group
    test_group group(ggml_tensor *) override { return TEST_GROUP_GEMM; }

    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A4_REQ";
    }
};

static const ggml_type base_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16,
    GGML_TYPE_Q8_0, // for I8MM tests
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1, // for I8MM tests
    GGML_TYPE_Q4_K,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, // TODO: or "other"
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_IQ2_XXS
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

void add_eval_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    std::default_random_engine rng(0);
    for (int64_t T : { 1, 3 }) {
        for (int64_t Q : { 1, 3, 4 }) {
            for (int64_t B : { 1, 3, 12, 16 }) {
                test_cases.emplace_back(new test_depth_mix(2304, B, Q, T));
            }
        }
        test_cases.emplace_back(new test_depth_mix(2304, 5, 3, T, true));
        test_cases.emplace_back(new test_depth_mix(100, 2, 2, T));
        // around one block of elements, with and without n % 4 == 0
        for (int64_t n : { 256, 257, 1001 }) {
            test_cases.emplace_back(new test_depth_mix(n, 4, 1, T));
            test_cases.emplace_back(new test_depth_mix(n, 4, 3, T));
        }
    }
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 1, true));
    // rows of cur that are not 16 byte aligned
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 1));
    // rows of cur that are 16 byte apart but start 4 bytes off a 16 byte boundary: the scalar fallback on the base address
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 1));
    test_cases.emplace_back(new test_depth_mix(2304, 4, 3, 3, false, 4, 1));
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type));
    }
    // past the fused dequant GEMM's column limit the reordered weight goes through the conversion kernels
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type, 128));
    }

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(
        new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 16384, 1, 16384));               // too big (N>8192)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 7, 1024));  // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024));  // many rows

    // src1 precision: few-row paths, aligned tiles, partial tiles (K and output), broadcast batches
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        // Q8_0 requires K to be a multiple of its block size (32)
        const int64_t k_partial = type_a == GGML_TYPE_Q8_0 ? 96 : 100;
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  67,  33, k_partial));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src1 precision: same shapes with GGML_PREC_F32, which the backends must not round down to F16 or TF32
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  67,  33, 100));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src0 range: an F32 src0 must not be downcast to F16 when src1 requests BF16
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   1, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   8, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32, 128, 512, 512));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  67,  33, 100));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256, {2, 3}, {2, 1}));

    // src1 precision on the MoE path: mm_id (n >= 32) and mv_id (n < 32), broadcast and partial K
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  4, 2, false,  67, 100, 256));
    }

    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  4, 2, false,  67, 100, 256));
    }

    // FP4 activation precision (default = native W4A4, src1 GGML_PREC_Q8 = W4A8)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    // stream-k fixup with a partial column tile
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 4, false, 32, 17, 1024));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));

    // small K at batch > 8, e.g. LoRA B matrices with K = rank
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {16, 32, 48}) {
            for (int64_t n : {9, 33, 128}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        for (int64_t n : {1, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, n, 32, 0, false, true, 3));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, 3));
    }

    for (int scale_gran : {1, 2}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 1, 1, false, 32, 4, 32, 0, false, false, scale_gran));
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 64, n, 256, 0, false, true, scale_gran));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 4, 32, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 4, 32, 0, false, false, scale_gran, true));
            // misaligned ids view
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, scale_gran));
        }
        for (int64_t n : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 32, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
        }
    }
    // per-tensor weight scale applied by cuBLAS as alpha (strided batched GEMM)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, 64, 1024, {2, 3}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));

    for (int64_t n : {1, 16}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 32, n, 256, 0, false, false, 0, true));
    }

#if 0
    // > 2^31-element dst (8.9 GB), about 45 GB peak memory. Too large to be enabled by default.
    // kernel_mul_mm dst offset of the last batch is past INT32_MAX: rows 0-31 use full tiles, rows 32-39 use edge tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1048576, 40, 64, {1, 1}, {53, 1}));
    // CUDA mul_mat_q: > 2^31-element dst (8.9 GB), the dst offset of column tiles starting past column 8648 does not fit in 32 bits
    // (same shape class as a 248k-vocab output head with a 16k ubatch of outputs)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));

    // kernel_mul_mm_id: the index of tokens 32768-33791 does not fit in 16 bits (about 0.3 GB peak memory).
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 64, 33792, 64));
    // kernel_mul_mm_id: > 2^31-element dst (8.7 GB), about 45 GB peak memory. Tokens 32514+ have a dst offset past INT32_MAX, tokens 32768+ also need a 32-bit token index.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64));
    // CUDA mul_mat_f_ids: 160 F16 experts of 4096 x 7168 (9.4 GB), about 36 GB peak memory. Experts 147-159 start past INT32_MAX half2 values, 32 tokens x 8 random experts.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 160, 8, true, 4096, 32, 7168));
#endif

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
        // mat-vec shaders split k across lanes and loop over the blocks in strides. k must be
        // long enough that the loop wraps, else the stride is never exercised
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  1, 16*256, { 1,  1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  8, 16*256, { 1,  1}, {1, 1}));
    }

    // Multi-column MMVQ coverage for the Q4_K and IQ4 weight-reuse paths and a Q5_K control.
    for (ggml_type type_a : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n = 1; n <= 8; ++n) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, n, 1024, { 1, 1 }, { 1, 1 }));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1023, n, 4096, { 1, 1 }, { 1, 1 }));
        }
    }

    // The SYCL backend picks between one and two output rows per subgroup by row count when there
    // are two destination columns (Q4_K_MMVQ_ROW_PAIR_MIN_NROWS in ggml-sycl/mmvq.cpp). Cover both
    // sides of that boundary, including an odd row count above it for the row-pair tail.
    for (int64_t m : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, 2, 1024, { 1, 1 }, { 1, 1 }));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 127, 128, 511, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 509, 2051, {1, 1}, {1, 1}));
    // f32 -> f16 convert of src1 with a launch range past INT_MAX (qwen4 PLE conv shape, n_tokens = 2048)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 2048, 4, {8192, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 65, 13, 33, {1, 1}, {2, 1}));
    // FP8 views with an odd byte offset must use the cuBLAS fallback instead of MMVF.
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 2, n, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 66, 1, false, 0, 0, 1));
    }
    // Native FP8 cuBLASLt requires 16-byte alignment, including each batch pointer.
    for (size_t offset_a : {1, 2, 4, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 0, offset_a));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 4));
    // scaled weights sliced out of a larger tensor
    for (ggml_type type : {GGML_TYPE_F8_E4M3, GGML_TYPE_NVFP4}) {
        for (int scale_gran : {1, 2}) {
            for (int64_t n : {1, 16}) {
                for (int64_t bs : {1, 2}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 16, n, 64, {bs, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 20, 0, 3*ggml_row_size(type, 64), false, scale_gran));
                }
            }
        }
    }

    // testing very large N
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16, 2105344, 32, {1, 1}, {1, 1}));

#if 0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {1, 1}));
    // same shapes with a repeat in dim 3
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {2, 1}));
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 31, 509, 2051, {1, 1}, {1, 1}));

    // a few rows of a few columns against many rows, batched (the weighted sum over the depth states of Inkling 2)
    for (int64_t m : {1, 3, 8, 33}) {
        for (int64_t k : {2, 5, 24, 31}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 2304, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 97, k, {7, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, m, 33, k, {2, 3}, {2, 1}));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256,  {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_F16}) {
            for (mul_mat_add_mode mode : {MUL_MAT_ADD_MM_RES, MUL_MAT_ADD_RES_MM, MUL_MAT_ADD_ROW, MUL_MAT_ADD_RES_INPLACE, MUL_MAT_ADD_MM_MM}) {
                test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, mode));
            }
            test_cases.emplace_back(new test_mul_mat_add(type_a, 2048, n, 2048, MUL_MAT_ADD_B_INPLACE));
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }
    // fusable ops after a mat-vec: every kind, with full and broadcast operands
    for (int64_t n : {1, 3, 5}) {
        for (bool broadcast : {false, true}) {
            for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{
                    {"add"}, {"add", "add"}, {"sub"}, {"mul"}, {"div"}, {"rsub"}, {"rdiv"}, {"scale"},
                    {"add", "softplus", "mul"}, {"reshape", "add", "softplus", "mul"},
                    {"sigmoid"}, {"silu", "mul"}, {"gelu"}, {"gelu_erf"}, {"tanh"}, {"relu", "scale"}, {"relu", "sqr"}, {"exp", "add"},
                    {"swiglu"}, {"b:swiglu"}, {"geglu", "add"}, {"reglu"}, {"geglu_erf"}, {"geglu_quick"}, {"swiglu_oai"}, {"b:swiglu_oai"},
                    {"set_rows"}, {"add", "set_rows_f32"}}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_F16, 96, n, 256, ops, GGML_TYPE_F32, broadcast));
            }
            test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_Q4_K, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, broadcast));
        }
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 1000, n, 1024, {"add", "sigmoid", "mul"}));
        }
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3}) {
            for (int weight_scale : {1, 2, 3}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, false, weight_scale));
            }
        }
        for (const char * pattern : {"permute", "slices", "heads", "cpy", "multi_use", "inplace", "cpy_transposed", "concat_conv", "concat_rows"}) {
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_F16, n, pattern));
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_Q4_K, n, pattern));
        }
    }
    // CUDA few-row MMQ: 1-3 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units (one unit per ring stage)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000,  8, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6170, 13, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, 21, k, {1, 1}, {1, 1}));
        }
        // MUL_MAT_ID: K = 8 units (the warps split K, broadcast src1), K = 2 units (the warps split the rows, more than 8 tokens per expert, unaligned experts)
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    // permuted and broadcast src0/src1 for the 2 byte aligned types
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 64, 13, 2304, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 63,  5, 2304, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q3_K,  GGML_TYPE_F32, 64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 63,  5, 4608, {3, 2}, {2, 2}));
    // partial column group, broadcast, padded rows, src1 in [0, 1], src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000,  5, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q5_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 1000, 21, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // CUDA few-row MMQ for MUL_MAT_ID: strided experts, more than 32 experts
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    // CUDA few-row MMQ for NVFP4 (also in the loop above): 8-bit src1 (by default and with GGML_PREC_Q8) from 7 tokens (DGX Spark: 9),
    // 4-bit src1 only with GGML_PREC_Q4, from 6 tokens (DGX Spark: 8), K = 8 units and not a multiple of 256
    for (int64_t n : {7, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608));
        if (n <= 8) {
            test_cases.emplace_back(new test_mul_mat_8bit_default(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        } else {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {6, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}, GGML_PREC_Q4));
    }
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 21, 2304));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000,  8, 4160));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    // 4-bit src1 with broadcast: src1 rows of different magnitudes, so a wrong row, channel or sample of the src1 scales changes the result
    test_cases.emplace_back(new test_mul_mat_rows_scaled(GGML_TYPE_NVFP4, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // 8-bit and 4-bit src1 with the weights in a WEIGHTS buffer (with PDL the kernel reads them before the wait)
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // 4-bit and 8-bit src1 with padded and permuted rows of src0 and src1
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    // BF16 src1: 8-bit (NVFP4 value order) and 4-bit src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // CUDA few-row MMQ for F8_E4M3 with F16 src1 (Blackwell): 2-24 columns, 1-3 column groups, partial row tiles, K = 18 units (uneven over the warps) and K = 9 units (odd, one unit per ring stage)
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16, 17, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}));
    for (int64_t n : {8, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    // src1 scales that differ per src1 row and 256 values, also with broadcast
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // broadcast, permuted src0 and src1, padded src0 rows, src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // BF16 src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // KQV with an F8_E4M3 V cache without flash attention: V^T rows padded to the cache size (8192 > n_kv 4096), GQA broadcast 6
    for (int64_t n : {8, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, n, 4096, {4, 1}, {6, 1}, {0, 1, 2, 3}, 8192));
    }
    // MUL_MAT_ID with more than 8 tokens runs a MUL_MAT per expert, few-row MMQ for the experts with 2-24 tokens: all experts with all tokens, random routing, strided experts with per-channel scales
    for (int64_t n : {9, 16, 24}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, n, 2304));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 8, 2, false, 72, 16, 2304));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, 16, 2304, 80, false, false, 2));

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif

#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                // test cases with permutation and a broadcast of a in dim 3 (e.g. a weight against a per-stream attention output)
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {4, 2}, {0, 2, 1, 3}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // stream-k with more tiles than SMs, also batched
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3968, 512, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2688, 384, 1024, {3, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1025, 383, 1024, {2, 2}, {1, 1}));
    }

    // F32 and BF16 matrices of few rows and a long K at small batch sizes (MMVF instead of MMF)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int n : {2, 3, 4, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  512, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  128, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // BF16 mat-vec with short rows (CUDA: one warp per row): nw 2..8, partial last chunks (K 96, 300, 350), a partial last block
    for (int k : {96, 192, 256, 300, 350, 448, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, k, {1, 1}, {1, 1}));
    }
    // the same with a row stride longer than the row
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 256));
    // the same with the fused bias written in place (x_bias == dst)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 256, MUL_MAT_ADD_RES_INPLACE));

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    // BF16 in src1, as ggml_conv_1d_dw emits it for a BF16 kernel
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 8, 256, {1, 1}, {1, 1}));

    // BF16 in src1 (activations): MMVQ, few-row MMQ, MMQ with each layout of the Q8_1 src1 and the FP4 src1,
    // cuBLAS for F16 weights, MMVF for BF16 weights and the transposed F32 vector
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16,   GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048, {1, 1}, {1, 1}));
    // FP8 weights with more tokens than MMVF takes: src1 quantized to FP8 for cuBLASLt
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 16, 64, {1, 1}, {1, 1}));
    // BF16 src1 as a permuted view (rows 4*k values apart, channels k apart): MMVQ, few-row MMQ, MMQ with the Q8_1 and the FP4 src1,
    // FP8 on cuBLASLt, MMVF for BF16 and FP8 weights
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16, 16,   64, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // MUL_MAT_ID: MMVQ, MMQ without and with a broadcast src1 (quantized once per token), MMVF with several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    // MUL_MAT_ID few-row MMQ (CUDA, from MMVQ's max. batch size up to 24 tokens)
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 4, 4, true, 65, 13, 33));
    // float experts (MMF reads only an F32 src1): MMVF for BF16 experts up to 8 tokens, the fallback that sorts src1 by expert for F16
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,      GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));

    // BF16 result (ggml_set_compute_type): MMVF for BF16 weights (also a transposed vector), MMF, MMVQ, few-row MMQ, MMQ (stream-k fixup, batched and with a partial row tile; native FP4), few-row MMQ for NVFP4 and F8_E4M3 (weight scale in the kernel)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_F32,  256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 1000, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 16, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 16, 4096));
    // BF16 result: cuBLAS with BF16 compute (single, strided batched, broadcast batched), with F16 and F32 compute (FP8 cuBLASLt: the weight-scale case below)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,  256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_BF16, 256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_F32,  256, 64, 1024));
    // BF16 result of a Hadamard-hinted MUL_MAT: the FWHT writes only F32, so the general path runs
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ, MMQ, MMVF (BF16 experts), MMF and the fallback that sorts src1 by expert
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,   8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    // BF16 result of MUL_MAT_ID with skipped slots (id -1), zeroed by MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ and MMQ
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024, 0, GGML_TYPE_COUNT, true));
    // BF16 result with a weight scale: per-expert NVFP4 scale applied by MMQ, per-tensor scale applied by cuBLAS as alpha (BF16 weights); on routes that do not apply it (FP8 per channel on MMVF and cuBLASLt, per expert on MMVF, per channel and expert in the fallback) the BF16 result is scaled afterwards
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,    GGML_TYPE_F32,  256, 64, 1024, {1, 1}, {1, 1}, 1));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256,  4, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024, 2));
    // ggml_set_type: an F32 result in a BF16 context (the logits), a BF16 result of MUL_MAT_ID in an F32 context
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 256, 8, 1024, {1, 1}, {1, 1}, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 2, false, 256, 32, 1024, 0, GGML_TYPE_BF16));

    // token-tile boundary coverage. With n_used == n_mats every token routes to every expert, so
    // each expert receives exactly n rows, with no dependence on the random draw. mul_mm_id is used
    // from 32 tokens up: n = 32, 33, 47, 48, 49 reach it, leaving a last tile of 32, 1, 15, 16 and
    // 17 rows - 16 and 17 straddle the point where the upper half stops being skipped. The smaller
    // n cover the same row counts on the mat-vec path.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_F16}) {
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 512, n, 256));
        }
        // experts that receive no rows at all
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 1, 256));
    }

    // K-quant mat-vec with less superblocks per row than groups of threads, m = 70 leaves a partial last workgroup
    for (ggml_type type_a : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768}) {
            for (int n : {1, 2, 8}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 70, n, k, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 70, 2, k));
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 16, 10, 256, {1, 1}, {1, 1}));
    }

    // Tile-aligned shapes for NVFP4 and IQ2_XXS across GEMV (n=1, 2) and HMX (n=16, 64) paths
    for (ggml_type type_a : {GGML_TYPE_NVFP4, GGML_TYPE_IQ2_XXS}) {
        for (int n : {1, 2, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif

    // Exercise both small and larger batches with negative Q8 codes.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 96, {3, 2}, {1, 1}, {0, 1, 2, 3}, 0, 1, true));
    // the first rows of a KV cache: a is a view whose batches are strided by the cache length
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8,  1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    // the batches of a are padded, nb[2] is not a multiple of nb[1]
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8, 1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    // Ragged expert slices, strided routing IDs and broadcast activations.
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS}) {
        for (int n : {3, 17, 33}) {
            for (bool broadcast : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, broadcast, 65, n, 256));
            }
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, false, 65, n, 256, 0, false, true));
        }
    }

    // Both experts receive every token
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int n : {64, 65}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 2, 2, false, 33, n, 512));
        }
    }

    // as is a view whose experts are strided by more rows than it uses
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 8,  1, 64, 64));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 2, false, 8, 16, 64, 64));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128,  4352, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,  64, 192, 17664, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 128, 128, 4096, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 256, 4096, {1, 1}, {1, 1}));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

    // SIMD K boundaries, including tails shorter than one vector.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int k : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48}) {
            test_cases.emplace_back(new test_mul_mat(type, type, 64, 17, k, {1, 1}, {1, 1}));
            if (type != GGML_TYPE_F32) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, 17, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    // One very large one to trigger a code path in CUDA requiring >1 pass over expert IDs due to shared memory limits:
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 16, false, 32, 65536, 256));

    // For issue 27873
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 1, 1, false, 1, 8192, 4096));

    for (int k : {1, 63, 65}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, k));
    }
    // odd k with few tokens, e.g. lora_b of a rank 1 LoRA on expert weights
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, n, 1));
    }
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 1, 2, 3, 4, 8, 9 }) {
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n));
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n, true));
        }
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    // more than 256 experts (hoisted row-id path): 512 as in Qwen3.8-Flash-Next,
    // and 1024 at the LLAMA_MAX_EXPERTS limit
    for (int n : {1, 5, 64, 300}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  512, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32,  512, 10, false, 256, n, 128));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 1024, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32, 1024, 10, false, 256, n, 128));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    // multiple blocks per row: exercises the block-stride loop and the
    // per-expert base offset, which k == 256 alone leaves untested
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 28, 10, false, 1024, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 128, 8, false, 1024, 1, 2048));

    // repeated expert ids within a row
    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n : {9, 16, 33, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 28, 10, false, 1024, n, 256));
        }
    }

    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 1025, 10, false, 64, 33, 256, 0, true));
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 2050, 10, true, 64, 33, 256));
    }

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 96, 1, 256));
    }

    // one token, short K (several rows per block), rows not a multiple of the block: the last block of an expert slot must not write into the next slot
    for (ggml_type type_a : all_types) {
        if (ggml_blck_size(type_a) < 32) {
            continue;
        }
        for (int n_used : {2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, n_used, false, 67, 1, 2*ggml_blck_size(type_a)));
        }
        // the same with skipped experts (id < 0): their zero rows must not go into the next slot either
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 67, 1, 2*ggml_blck_size(type_a), 0, false, true));
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 16, 10, 256));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // skipped slots (negative ids)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_used : {1, 2, 4}) {
            for (bool b : {false, true}) {
                for (int n : {1, 4, 33, 129}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, n_used, b, 512, n, 256, 0, false, true));
                }
            }
        }
    }
    // skipped slots at 2 to 32 tokens with K = 2 units of 256 values, e.g. for the CUDA few-row MMQ, and with all slots skipped
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                             GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
        for (bool b : {false, true}) {
            for (int n : {2, 3, 5, 8, 9, 16, 32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, b, 96, n, 512, 0, false, true));
            }
        }
        for (int n : {1, 2, 8, 9, 33}) {
            test_cases.emplace_back(new test_mul_mat_id_skip_all(type_a, GGML_TYPE_F32, 8, 4, false, 96, n, 512, 0, false, true));
        }
    }
    // BF16 src1, CUDA takes MMVF for these
    for (int n : {1, 2, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
    }
    // BF16 weights beyond the f16 range keep it in the grouped paths
    for (int n : {8, 64, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_wide_range(GGML_TYPE_BF16, GGML_TYPE_F32, 8, 2, false, 256, n, 1024));
    }
    // more tokens than the CUDA MMF takes, the experts are done one by one
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    // more tokens than a GPU has SMs, a CUDA block zeroes the rows of several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 4, false, 96, 600, 512, 0, false, true));
    // single-expert prefill (n_used == 1): exercises mm_ids_helper<1> in both MMF and MMQ, with skipped slots
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 1, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // n_used == n_mats, so every expert can be skipped
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 4, false, 512, 64, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3, false, true));

    // multi-token (2 <= n <= 8) MoE MMVQ edge cases: strided experts (m_v > m), ids_offset, skip, and non-512-multiple k
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n : {2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 0, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 256, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, true, 128, n, 768, 0, false, false));
        }
    }

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }


    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 17, {2, 2}, {2, 1}, true, true));

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    for (bool with_bias : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
            false, 1, 1, false, with_bias, false, true, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
        false, 1, 1, false, false, false, true, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 31, 257,
        false, 1, 1, false, false, false, true, {1, 1}));
    // BF16 mat-vec with short rows and a fused bias (CUDA: one warp per row)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16, GGML_GLU_OP_SWIGLU, 1, 1003, 256,
        false, 1, 1, false, true, false, false, {1, 1}));

    for (ggml_type type : base_types) {
        for (bool with_gate : {false, true}) {
            for (bool use_id : {false, true}) {
                for (bool b : {false, true}) {
                    if (!use_id && b) {
                        continue;
                    }
                    for (bool with_bias : {false, true}) {
                        if (!with_gate && !with_bias) {
                            continue;
                        }
                        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_CLAMP}) {
                            if (!with_bias && glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                                continue;
                            }
                            if (!with_gate && glu_op != GGML_GLU_OP_SWIGLU) {
                                continue;
                            }
                            for (bool with_lane_scale : {false, true}) {
                                if (with_lane_scale && !ggml_needs_scale(type)) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale));
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                // multi-token batches (spec decoding)
                                for (int64_t m_batch : { 2, 4, 8 }) {
                                    test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                        use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                }
                                // the lane scale does a GET_ROWS on the ids, which does not accept -1
                                if (use_id && !with_lane_scale) {
                                    for (int64_t m_batch : { 1, 8 }) {
                                        test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                            use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}, true));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // single-column gate fusion with K around the CUDA small-K limit, n is not a multiple of the rows per block
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (int64_t k : {1792, 2048, 2304}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 30, k,
                false, 1, 1, false, false, true, false, {1, 1}));
        }
    }

    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ2_S, GGML_GLU_OP_SWIGLU_CLAMP, 1, 32, 256,
            true, 16, 8, b, false, true, false));
    }

    // Gate and up on the SYCL XMX kernels: rows long enough for 2D block loads, a last tile of 8 rows, and
    // columns on both sides of the 8 and 16 column tiles
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_Q8_0}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            for (int64_t m_batch : {1, 2, 3, 5, 8, 9, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 1000, 1024,
                    false, 16, 8, false, false, true, false, { 1, 1 }));
            }
        }
    }

    for (int64_t k : {96, 896, 1024, 2880}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0, glu_op, 1, 32, k,
                false, 16, 8, false, false, true, false, {1, 1}));
        }
    }

    // Fused row-pair coverage: minimum rows, an even pair, and an odd tail.
    // TODO: the max_nmse_err() for these cases is not estimated correctly causing sporadic false failures.
    //for (ggml_glu_op glu_op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU }) {
    //    for (int64_t m_batch : { 2, 3, 4 }) {
    //        for (int64_t rows : { 1, 2, 3 }) {
    //            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, glu_op, m_batch, rows, 256,
    //                false, 16, 8, false, false, true, false, { 1, 1 }));
    //        }
    //    }
    //}

    // Both sides of the same row-count boundary as above, on the fused path.
    for (int64_t rows : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, 2, rows, 256,
            false, 16, 8, false, false, true, false, { 1, 1 }));
    }

    // Fused gate/up + GLU on the MMQ path, only used if its tiling is efficient: ~1280 tiles per case, one case per type and GLU op.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17, 81920, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q5_K,   GGML_GLU_OP_GEGLU,        150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q6_K,   GGML_GLU_OP_SWIGLU_OAI,   150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU_CLAMP, 150,  6912, 256, false, 1, 1, false, false, true, false, { 2, 3 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ4_XS, GGML_GLU_OP_SWIGLU,       150, 40960, 512, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912, 256, false, 1, 1, false, false, true, true,  { 2, 3 }));
    // NVFP4 weight scale without gate/up: MMQ applies it in the write-back, the trailing bias add stays a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // Same pattern with broadcast input, 4 of 16 experts used, 8-bit activations (W4A8), and Q4_K, which keeps the scale as a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, true,  false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 4, false, false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, true, 16, 8, false, false, false, true));
    // Few columns (more than few-row MMQ takes) and tiles with a long K: split-K through the stream-k fixup, the scale is applied to the partial sums
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // The same with experts (~1280 tiles each): 17 tokens with broadcast input (one MMA tile per warp), 2048 tokens without (two, several column tiles per expert).
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU,      2048,   128, 256, true, 40, 8, false));
    // with skipped slots
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true, false, true, false, { 4, 2 }, true));
    // NVFP4 with experts, without and with per-expert weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true,  false, true, true));
    // NVFP4 with 8-bit activations requested (W4A16 checkpoints), without and with weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150, 40960, 256, false, 1, 1, false, false, true, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false, false, true, true));
    // K = 2048: few-row MMQ, where enabled, takes the gate and up matmuls instead of the fused MMQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         9,   128, 2048, false, 1, 1, false, false, true, false, { 1, 1 }));
    // on DGX Spark also the expert gate and up matmuls at 8 tokens, instead of the fused MMVQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         8,   128, 2048, true, 16, 4, true));
    // NVFP4 gate and up with weight scales at 8-24 tokens: few-row MMQ, where enabled, takes each matmul with its weight scale
    for (int64_t m : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a8    (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
    }
    test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    // 8-bit src1 with 32-row tiles and the weight scale
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 6170, 4096, false, 1, 1, false, false, false, true, { 1, 1 }));
    // BF16 input to MUL_MAT_ID: fused gate/up + GLU on MMVF (BF16 experts with more than 512 rows) and on MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,  1024,  256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120,  256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16));
    // BF16 input: fused gate/up + GLU on MMVQ, MMVF and MMQ (NVFP4 with weight scales), and the NVFP4 weight scale on MMQ
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912,  256, false, 1, 1, false, false, true, true,  { 2, 3 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560,  256, false, 1, 1, false, false, false, true, { 1, 1 }, false, GGML_TYPE_BF16));
    // BF16 result: fused gate/up + GLU on MMVQ (with bias), MMVF and MMQ (NVFP4 with weight scales); NVFP4 weight scale applied by MMVQ and MMQ, FP8 one by cuBLASLt
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, true,  true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, false, true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 6912, 256, false, 1, 1, false, false, true,  true,  { 2, 3 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU,   1, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3,  GGML_GLU_OP_SWIGLU,  16,  256, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: fused gate/up + GLU on MMVQ, MMVF (BF16 experts) and MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,  256, 256, true, 16, 8, true,  false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1, 1024, 256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,  17, 5120, 256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result plus an F32 residual and plus another BF16 result (both fused into MMVQ/MMVF)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_MM,  GGML_TYPE_BF16));
    // BF16 result plus a BF16 residual, fused into MMVQ/MMVF. An F32 result plus a BF16 residual is not fused.
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_RES_MM, GGML_TYPE_F32,  GGML_TYPE_BF16));
    // BF16 results of the routed and the shared expert, fused into one MMVQ launch
    test_cases.emplace_back(new test_mul_mat_id_shared(GGML_TYPE_Q4_K, 1, false, GGML_TYPE_BF16));
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // LoRA at prefill: B is [rank, n_out], so K = rank
    for (int64_t k : {16, 32, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 2048, 512, k, {1, 1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 2048, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 2048, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 2048, 8192));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 14336, n, 4096, {1, 1}, {1, 1}));
    }

    // Q4_K multi-column mat-vec
    for (int64_t m : {4096, 6144, 6272, 14336}) {
        for (int bs : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, bs, 4096, {1, 1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 512, 2048));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 64, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 512, 2048, {1, 1}, {1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }


    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }
}

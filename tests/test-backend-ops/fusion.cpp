#include "common.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <utility>


// GET_ROWS + (cast) + LIGHTNING_INDEXER: keys read through a row list
struct test_lightning_indexer_rows : public test_case {
    const int64_t nh; // num indexer heads
    const int64_t kv; // keys per stream
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const ggml_type type_K;
    const bool cast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LIGHTNING_INDEXER_ROWS";
    }

    std::string vars() override { return VARS_TO_STR6(nh, kv, nb, ns, type_K, cast); }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override { return 1e-6; }

    test_lightning_indexer_rows(int64_t nh, int64_t kv, int64_t nb, int64_t ns, ggml_type type_K, bool cast)
        : nh(nh), kv(kv), nb(nb), ns(ns), type_K(type_K), cast(cast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // the index columns [64, 192) of a store with more rows than the streams read
        ggml_tensor * store = ggml_new_tensor_2d(ctx, type_K, 192, 2*kv*ns + 3);
        ggml_set_name(store, "store");
        ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kv*ns);
        ggml_set_name(rows, "rows");

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, nh, nb, ns);
        ggml_set_name(q, "q");
        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_name(w, "w");
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * k = ggml_view_2d(ctx, store, 128, store->ne[1], store->nb[1], ggml_row_size(type_K, 64));
        k = ggml_get_rows(ctx, k, rows);
        if (cast) {
            k = ggml_cast(ctx, k, type_K);
        }
        k = ggml_reshape_4d(ctx, k, 128, 1, kv, ns);

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "rows") == 0) {
                // any order, not contiguous
                std::vector<int32_t> data(t->ne[0]);
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    data[i] = (int32_t) ((i*7919 + 5) % (2*kv*ns + 3));
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else if (t->view_src == nullptr && t->op == GGML_OP_NONE) {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_ROPE + GGML_OP_VIEW + GGML_OP_SET_ROWS
struct test_rope_set_rows : public test_case {
    const ggml_type type;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne_a;
    int mode;
    const int n_dims;
    const bool yarn;
    const bool truncate;
    const ggml_type type_a; // type of the rope input
    const int n_ctx{512};

    std::string vars() override {
        std::string s = VARS_TO_STR7(type, type_idx, ne_a, mode, n_dims, yarn, truncate);
        if (type_a != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_a);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROPE_SET_ROWS";
    }

    double max_nmse_err() override {
        if (type_a != GGML_TYPE_BF16) {
            return 1e-7;
        }
        // into F16 the reference rounds the BF16 rope result to BF16 first, the fused rope + set_rows does not
        // otherwise the limit of a BF16 test_rope: the angle error n_ctx*FLT_EPSILON can flip a BF16 rounding
        return type == GGML_TYPE_F16 ? 1e-5 : n_ctx * FLT_EPSILON / 128.0;
    }

    bool run_whole_graph() override { return true; }

    test_rope_set_rows(ggml_type type,
            ggml_type type_idx,
            std::array<int64_t, 4> ne_a,
            int mode,
            int n_dims = 128, bool yarn = false, bool truncate = true,
            ggml_type type_a = GGML_TYPE_F32)
        : type(type), type_idx(type_idx), ne_a(ne_a), mode(mode), n_dims(n_dims), yarn(yarn), truncate(truncate), type_a(type_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, ne_a[0], ne_a[1], ne_a[2], 1);
        ggml_set_name(a, "a");

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        const float fs = yarn ? 1.0f/256 : 1.4245f;
        const float ef = yarn ? 1.0f : 0.7465f;
        const float af = yarn ? 1.0f : 1.4245f;
        const int n_ctx_orig = yarn ? 4096 : 0;
        const float freq_base = yarn ? 1000000.0f : 10000.0f;
        const float beta_fast = yarn ? 32.0f : 1.0f;
        ggml_tensor * freq = nullptr;

        ggml_tensor * rope = nullptr;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        } else if (yarn) {
            rope = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
        } else {
            rope = ggml_rope(ctx, a, pos, n_dims, mode);
        }
        ggml_rope_set_truncate(rope, truncate);

        ggml_tensor * view = ggml_view_2d(ctx, rope, ne_a[0] * ne_a[1], ne_a[2], rope->nb[2], 0);

        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type, ne_a[0] * ne_a[1], ne_a[2] * ne_a[3], 1, 1);
        ggml_set_name(dst, "dst");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, ne_a[2], 1, 1);
        ggml_set_name(row_idxs, "row_idxs");

        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }
                init_set_rows_row_ids(t, ne_a[2]);
            } else if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = yarn ? 4096 + i * 67 : rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }
};

// GGML_OP_RMS_NORM with optional GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW and GGML_OP_SET_ROWS
struct test_rms_norm_mul_rope : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool mul;
    const bool rope;
    const bool set_rows;
    const bool broadcast; // multiply by a 1D [ne0] weight, as model norm weights are
    const ggml_type set_rows_type;
    int mode;
    const bool yarn;
    const bool truncate;
    const ggml_type type; // type of a, the weights are F32
    const int n_rot;
    const std::string layout;
    const ggml_op reused_op; // reuse RMS_NORM as the weight or MUL as the frequency factors
    const ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast
    const bool ff; // rope freq factors

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR12(ne, eps, multi_add, mul, rope, set_rows, broadcast, mode, set_rows_type, yarn, truncate, layout);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        if (n_rot > 0) {
            s += "," + VAR_TO_STR(n_rot);
        }
        if (reused_op != GGML_OP_NONE) {
            s += ",reuse=" + std::string(ggml_op_name(reused_op));
        }
        if (type_cast != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_cast);
        }
        if (ff) {
            s += "," + VAR_TO_STR(ff);
        }
        return s;
    }

    test_rms_norm_mul_rope(std::array<int64_t, 4> ne, float eps = 1e-6f, bool multi_add = false,
                           bool set_rows = false, bool broadcast = false, int mode = GGML_ROPE_TYPE_NORMAL,
                           bool mul = true, bool rope = true, ggml_type set_rows_type = GGML_TYPE_F16,
                           bool yarn = false, bool truncate = true, ggml_type type = GGML_TYPE_F32,
                           int n_rot = 0, const std::string & layout = "contiguous", ggml_op reused_op = GGML_OP_NONE,
                           ggml_type type_cast = GGML_TYPE_COUNT, bool ff = false)
        : ne(ne), eps(eps), multi_add(multi_add), mul(mul), rope(rope), set_rows(set_rows), broadcast(broadcast),
          set_rows_type(set_rows_type), mode(mode), yarn(yarn), truncate(truncate), type(type), n_rot(n_rot), layout(layout), reused_op(reused_op),
          type_cast(type_cast), ff(ff) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (layout == "unaligned") {
            const size_t row_size = ggml_row_size(type, ne[0]);
            ggml_tensor * base = ggml_new_tensor_1d(ctx, type, ne[0] * ne[1] * ne[2] * ne[3] + 1);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             row_size, row_size * ne[1], row_size * ne[1] * ne[2], ggml_type_size(type));
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
        }

        ggml_tensor * b = nullptr;
        ggml_tensor * c = nullptr;
        ggml_tensor * w = nullptr;

        if (multi_add || (mul && !broadcast)) {
            b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (multi_add) {
            c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (mul && reused_op != GGML_OP_RMS_NORM) {
            if (layout == "unaligned") {
                ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] + 2);
                w = ggml_view_1d(ctx, base, ne[0], 2 * sizeof(float));
            } else if (layout == "transposed_weight") {
                ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, ne[0]);
                w = ggml_transpose(ctx, ggml_view_2d(ctx, base, 1, ne[0], base->nb[1], 0));
            } else {
                w = broadcast ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]) : b;
            }
            // Keep weight views outside the RMS_NORM + MUL fusion pattern.
            if (gf && ggml_is_view_op(w->op)) {
                ggml_build_forward_expand(gf, w);
            }
        }

        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }

        a = ggml_rms_norm(ctx, a, eps);

        if (mul) {
            a = ggml_mul(ctx, a, reused_op == GGML_OP_RMS_NORM ? a : w);
        }

        if (rope) {
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            const bool unaligned_rope = layout == "unaligned_rope";
            const int64_t n_pos = ne[2] * (is_mrope ? 4 : 1);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos + unaligned_rope);
            const int n_ctx_orig = yarn ? 4096 : 0;
            const float freq_base = yarn ? 1000000.0f : 10000.0f;
            const float freq_scale = yarn ? 1.0f/256 : 1.0f;
            const float ext_factor = yarn ? 1.0f : 0.0f;

            const int n_dims = n_rot > 0 ? n_rot : (int) ne[0];
            ggml_tensor * freq = reused_op == GGML_OP_MUL ? a : nullptr;
            if (ff) {
                freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
                ggml_set_name(freq, "freq_factors");
            }
            if (unaligned_rope) {
                pos = ggml_view_1d(ctx, pos, n_pos, sizeof(int32_t));
                // The CPU reference builds its frequency cache for the full head.
                ggml_tensor * freq_base_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] / 2 + 2);
                ggml_set_name(freq_base_tensor, "freq_factors");
                freq = ggml_view_1d(ctx, freq_base_tensor, ne[0] / 2, 2 * sizeof(float));
                ggml_set_name(freq, "freq_factors");
                // Keep the views outside the fusion pattern.
                if (gf) {
                    ggml_build_forward_expand(gf, pos);
                    ggml_build_forward_expand(gf, freq);
                }
            }

            if (is_mrope) {
                const int pairs = n_dims / 2;
                int sections[4] = {
                    n_rot > 0 ? pairs - 2 * (pairs / 3) : n_dims / 3,
                    n_rot > 0 ? pairs / 3               : n_dims / 3,
                    n_rot > 0 ? pairs / 3               : n_dims / 3,
                    0
                };
                a = ggml_rope_multi(ctx, a, pos, freq, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else if (yarn || freq) {
                a = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else {
                a = ggml_rope(ctx, a, pos, n_dims, mode);
            }
            ggml_rope_set_truncate(a, truncate);
        }

        if (type_cast != GGML_TYPE_COUNT) {
            a = ggml_cast(ctx, a, type_cast);
        }

        if (set_rows) {
            ggml_tensor * view = ggml_view_2d(ctx, a, ne[0] * ne[1], ne[2], a->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_2d(ctx, set_rows_type, ne[0] * ne[1], ne[2] * 2);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ne[2]);
            ggml_set_name(row_idxs, "row_idxs");

            a = ggml_set_rows(ctx, dst, view, row_idxs);
        }

        ggml_set_name(a, "out");
        return a;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, ne[2] * 2);
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = yarn ? 127 + i * 67 : rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "freq_factors") == 0 || reused_op == GGML_OP_MUL) {
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type == GGML_TYPE_BF16) {
            // the fused kernel rounds to BF16 once, the CPU rounds after each op
            return 1e-4;
        }
        if (ne[0] == 8192) {
            return 5e-6;
        }
        // large positions amplify the difference between the GPU and CPU trig functions
        if (ne[2] > 8192) {
            return 1e-5;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
struct test_softcap : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float softcap;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SOFTCAP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(type, ne, softcap);
    }

    test_softcap(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float softcap = 30.0f)
        : type(type), ne(ne), softcap(softcap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f / softcap)), softcap);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;
    const bool broadcast;
    const bool                   affine;
    const bool                   bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override { return VARS_TO_STR6(type, ne, eps, broadcast, affine, bias); }

    test_norm_mul_add(ggml_type              type      = GGML_TYPE_F32,
                      std::array<int64_t, 4> ne        = { 128, 2, 1, 1 },
                      float                  eps       = 1e-5f,
                      bool                   broadcast = false,
                      bool                   affine    = false,
                      bool                   bias      = true) :
        type(type),
        ne(ne),
        eps(eps),
        broadcast(broadcast),
        affine(affine),
        bias(bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], ne[1] * 2, ne[2] * 2, ne[3] * 2};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        std::array<int64_t, 4> affine_dims = { ne[0], 1, 1, 1 };
        ggml_tensor *          w           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_tensor *          b           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_norm(ctx, a, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = bias ? ggml_add(ctx, m, b) : m;
        ggml_set_name(out, "out");
        return out;
    }
};
// GGML_OP_NORM/RMS_NORM + GGML_OP_SCALE
struct test_norm_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool rms;
    const float scale;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, rms, scale);
    }

    test_norm_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f,
            bool rms = false,
            float scale = 1.5f)
        : type(type), ne(ne), eps(eps), rms(rms), scale(scale) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return rms ? "RMS_NORM_SCALE" : "NORM_SCALE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * n = rms ? ggml_rms_norm(ctx, a, eps) : ggml_norm(ctx, a, eps);
        ggml_tensor * out = ggml_scale(ctx, n, scale);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ADD (+ GGML_OP_MUL)
struct test_rms_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool post_mul;
    const bool alias_rms_input;
    const int  weight_broadcast;
    const ggml_type type_w;   // type of b and d, GGML_TYPE_COUNT -> same as a
    const ggml_type type_add; // type of c, GGML_TYPE_COUNT -> same as b
    const bool swap;          // the norm chain is the second operand of MUL and ADD
    const bool has_add;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR8(type, ne, eps, broadcast, multi_add, post_mul, alias_rms_input, weight_broadcast);
        if (type_w != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_w);
        }
        if (type_add != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_add);
        }
        if (swap) {
            s += "," + VAR_TO_STR(swap);
        }
        if (!has_add) {
            s += "," + VAR_TO_STR(has_add);
        }
        return s;
    }

    test_rms_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false, bool multi_add = false, bool post_mul = false,
            bool alias_rms_input = false, int weight_broadcast = 0, ggml_type type_w = GGML_TYPE_COUNT,
            ggml_type type_add = GGML_TYPE_COUNT, bool swap = false, bool has_add = true)
        : type(type), ne(ne), eps(eps), broadcast(broadcast), multi_add(multi_add), post_mul(post_mul),
          alias_rms_input(alias_rms_input), weight_broadcast(weight_broadcast), type_w(type_w), type_add(type_add),
          swap(swap), has_add(has_add) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        const ggml_type tw = type_w   == GGML_TYPE_COUNT ? type : type_w;
        const ggml_type ta = type_add == GGML_TYPE_COUNT ? tw   : type_add;

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = weight_broadcast > 0 ? ggml_new_tensor_2d(ctx, tw, ne[0], weight_broadcast) : ggml_new_tensor(ctx, tw, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, ta, 4, ne.data());
        ggml_tensor * d = nullptr;

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");
        ggml_set_param(c);
        ggml_set_name(c, "c");

        // Use a, b and c early, so we don't end up with an OP_NONE between rms_norm and mul
        a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        if (post_mul) {
            d = ggml_new_tensor_1d(ctx, tw, 1);
            ggml_set_param(d);
            ggml_set_name(d, "d");
            a = ggml_add(ctx, a, d);
        }
        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, a, eps);
        ggml_tensor * mul  = swap ? ggml_mul(ctx, b, norm) : ggml_mul(ctx, norm, b);
        ggml_tensor * out  = !has_add ? mul : (alias_rms_input ? ggml_add_inplace(ctx, a, mul) : (swap ? ggml_add(ctx, c, mul) : ggml_add(ctx, mul, c)));
        if (post_mul) {
            out = ggml_mul(ctx, out, d);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    double max_nmse_err() override {
        // fused ops round to BF16 once, the CPU rounds after each op
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_ADD (fused residual chain)
struct test_add_add : public test_case {
    const ggml_type type;
    const ggml_type type_addend;
    const std::array<int64_t, 4> ne;
    const bool broadcast;
    const bool view; // non-contiguous a via view_4d

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, type_addend, ne, broadcast, view);
    }

    test_add_add(ggml_type type = GGML_TYPE_F32,
            ggml_type type_addend = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool broadcast = false,
            bool view = false)
        : type(type), type_addend(type_addend), ne(ne), broadcast(broadcast), view(view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], 1, 1, 1};

        ggml_tensor * a;
        if (view) {
            std::array<int64_t, 4> parent = { ne[0] * 3, ne[1] * 2, ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, parent.data());
            ggml_set_name(a, "a_parent");
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * b = ggml_new_tensor(ctx, type_addend, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, type_addend, 4, broadcast ? broadcast_dims.data() : ne.data());

        ggml_set_name(b, "b");
        ggml_set_name(c, "c");

        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, a, b), c);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        // Fused ADDs can keep FP32 intermediates while the CPU rounds each ADD to FP16/BF16.
        if (type == GGML_TYPE_F16) {
            return 1e-6;
        }
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM (fused operation)
struct test_add_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_add_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");

        // ADD operation followed by RMS_NORM
        ggml_tensor * add_result = ggml_add(ctx, a, b);
        ggml_set_name(add_result, "add_result");

        ggml_tensor * out = ggml_rms_norm(ctx, add_result, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM + GGML_OP_MUL (fused operation)
struct test_add_rms_norm_mul : public test_case {
    const std::array<int64_t, 4> ne;
    const float                  eps;

    ggml_tensor * sum = nullptr;
    ggml_tensor * out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM_MUL";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { sum, out }; }

    std::string vars() override { return VARS_TO_STR2(ne, eps); }

    test_add_rms_norm_mul(std::array<int64_t, 4> ne = { 4096, 1, 1, 1 }, float eps = 1e-6f) : ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(w, "w");

        sum = ggml_add(ctx, a, b);
        ggml_set_name(sum, "sum");
        ggml_tensor * normed = ggml_mul(ctx, ggml_rms_norm(ctx, sum, eps), w);
        ggml_set_name(normed, "normed");

        out = ggml_add(ctx, normed, sum);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_UNARY(RELU) + GGML_OP_SQR (fused operation)
struct test_relu_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RELU_SQR";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_relu_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * r = ggml_relu(ctx, a);
        ggml_set_name(r, "relu");

        ggml_tensor * out = ggml_sqr(ctx, r);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_UNARY(GELU|SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL (fused operation).
struct test_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // operand layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return std::string(ggml_unary_op_name(op)) + "_MUL";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // the fused kernel elides the rounding of the unary result that the CPU chain
        // performs; relax the tolerance to match that drift
        switch (type) {
            case GGML_TYPE_F16:  return 5e-5;
            case GGML_TYPE_BF16: return 1e-4;
            // gelu shader uses exp form, CPU uses tanhf
            default:             return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2},
            bool swap = false,
            std::string layout = "packed",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    // `ne` viewed out of a wider tensor: rows stay contiguous, but the stride exceeds the width
    ggml_tensor * padded(ggml_context * ctx, const char * name, int64_t mul0, int64_t off0) {
        std::array<int64_t, 4> ne_w = ne;
        ne_w[0] *= mul0;
        ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
        ggml_set_name(base, name);
        return ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                            base->nb[1], base->nb[2], base->nb[3], off0 * base->nb[0]);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = nullptr; // unary source
        ggml_tensor * b = nullptr; // other MUL operand

        if (layout == "packed") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_unary") {
            a = padded(ctx, "a", 3, 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_other") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = padded(ctx, "b", 3, 0);
        } else if (layout == "halves") {
            // the shape the Conformer audio encoders build: one tensor split in two
            std::array<int64_t, 4> ne_w = ne;
            ne_w[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3],
                             ne[0] * base->nb[0]);
        } else if (layout == "strided_dim1") {
            // contiguous rows but a strided dim 1: not ggml_is_contiguous_1, must not fuse
            std::array<int64_t, 4> ne_w = ne;
            ne_w[1] *= 3;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "a");
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "bcast") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1);
        } else if (layout == "rep_ne0") {
            // repeat on dim 0
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            std::array<int64_t, 4> ne_b = ne;
            ne_b[0] /= 4;
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
        } else if (layout == "view_mid") {
            // VIEW between UNARY and MUL
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = nullptr;
        } else if (layout == "gate") {
            // small gate on src1
            const std::array<int64_t, 4> ne_gate = { 1, ne[1], ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, ne_gate.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }
        if (a != nullptr) {
            ggml_set_name(a, "a");
        }
        if (b != nullptr) {
            ggml_set_name(b, "b");
        }

        ggml_tensor * u = ggml_unary(ctx, a, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one
        const bool second = layout == "gate" || (swap && layout != "bcast" && layout != "view_mid");
        if (layout == "view_mid") {
            std::array<int64_t, 4> ne_base = ne;
            ne_base[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_base.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             base->nb[1], base->nb[2], base->nb[3], 0);
            ggml_set_name(b, "b");
        }
        ggml_tensor * out = second ? ggml_mul(ctx, b, u) : ggml_mul(ctx, u, b);

        if (tail == "reuse") {
            // a second read of the unary result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, u);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, b);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD + GGML_OP_UNARY(SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL with the ADD's bias and
// the MUL's scale broadcast over dim 0: the delta-net alpha gate, softplus(alpha + dt) * a_coeff.
struct test_add_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // bias/scale layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_" + std::string(ggml_unary_op_name(op)) + "_MUL";
    }
    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        switch (type) {
            // f16 never fuses (the kernel is f32-only), so this bound is the unfused
            // chain's own f16 rounding drift, as in test_unary_mul
            case GGML_TYPE_F16: return 5e-5;
            // gelu never fuses either, and the backends' exp form drifts from the CPU's tanhf
            default:            return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_add_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {32, 7, 1, 1},
            bool swap = false,
            std::string layout = "bcast",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        std::array<int64_t, 4> ne_v = { ne[0], 1, 1, 1 };
        if (layout == "bcast") {
            // one ne0 row each, broadcast over the outer dims, which is the alpha-gate form
        } else if (layout == "same_shape") {
            // no broadcast at all; fuses only while the activation is a single row
            ne_v = ne;
        } else if (layout == "rep_ne0") {
            // repeat on dim 0, which bias[col] cannot address, so this must not fuse
            ne_v[0] = ne[0] / 4;
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }

        ggml_tensor * bias = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(bias, "bias");

        ggml_tensor * scale = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(scale, "scale");

        ggml_tensor * s = ggml_add(ctx, a, bias);
        ggml_set_name(s, "add");

        ggml_tensor * u = ggml_unary(ctx, s, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one, so swap needs same-shape operands
        ggml_tensor * out = swap ? ggml_mul(ctx, scale, u) : ggml_mul(ctx, u, scale);

        if (tail == "reuse") {
            // a second read of the add result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, s);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, scale);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

struct test_unary_scale_fusion : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float in_scale;
    const float in_bias;
    const float out_scale;
    const float out_bias;
    const std::string mode_str;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "UNARY_SCALE_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        if (type == GGML_TYPE_F16 || (mode_str == "lower" && is_htp_backend(backend))) {
            return 5e-5;
        }
        return 1e-6;
    }

    std::string vars() override {
        std::string op_name = ggml_unary_op_name(op);
        return VARS_TO_STR8(op_name, type, ne, in_scale, in_bias, out_scale, out_bias, mode_str);
    }

    test_unary_scale_fusion(
            ggml_unary_op op,
            ggml_type type,
            std::array<int64_t, 4> ne,
            float in_scale,
            float in_bias,
            float out_scale,
            float out_bias,
            std::string mode_str = "pre_post")
        : op(op), type(type), ne(ne),
          in_scale(in_scale), in_bias(in_bias),
          out_scale(out_scale), out_bias(out_bias),
          mode_str(std::move(mode_str)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = (mode_str == "lower")
            ? ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1)
            : ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * cur = a;
        if (mode_str == "lower") {
            ggml_tensor * b_shape = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b_shape, "b_shape");
            cur = ggml_repeat(ctx, cur, b_shape);
            ggml_set_name(cur, "rep");
        }
        if (mode_str == "pre" || mode_str == "pre_post" || mode_str == "lower" || mode_str == "glu_guard") {
            cur = (in_bias != 0.0f) ? ggml_scale_bias(ctx, cur, in_scale, in_bias) : ggml_scale(ctx, cur, in_scale);
            ggml_set_name(cur, "scale_in");
        }
        cur = ggml_unary(ctx, cur, op);
        ggml_set_name(cur, "unary");
        if (mode_str == "post" || mode_str == "pre_post" || mode_str == "lower") {
            cur = (out_bias != 0.0f) ? ggml_scale_bias(ctx, cur, out_scale, out_bias) : ggml_scale(ctx, cur, out_scale);
            ggml_set_name(cur, "scale_out");
        }
        if (mode_str == "glu_guard") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_mul(ctx, cur, b);
        } else if (mode_str == "lower") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_add(ctx, cur, b);
        }
        ggml_set_name(cur, "out");
        return cur;
    }
};

// SNAKE activation fusion: y = x + sin(a*x)^2 * inv_b
// CUDA backend matches the naive 5-op chain (mul, sin, sqr, mul, add)
// and dispatches a single fused kernel.
// the situ activation of the Inkling 2 experts on the halves of a merged gate_up, as build_moe_ffn builds it
struct test_situ : public test_case {
    const std::array<int64_t, 3> ne; // n_ff, n_expert_used, n_tokens
    const float beta;
    const float lb;
    const ggml_type type;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SITU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, beta, lb);
    }

    // the unfused BF16 chain rounds after each of its 9 ops, the fused kernel once: NMSE ~9e-6
    double max_nmse_err() override {
        return type == GGML_TYPE_F32 ? test_case::max_nmse_err() : 5e-5;
    }

    test_situ(std::array<int64_t, 3> ne = {1152, 8, 1}, float beta = 4.0f, float lb = 25.0f, ggml_type type = GGML_TYPE_F32)
        : ne(ne), beta(beta), lb(lb), type(type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gu = ggml_new_tensor_3d(ctx, type, 2*ne[0], ne[1], ne[2]);
        ggml_set_name(gu, "gate_up");
        gu = ggml_scale(ctx, gu, 1.0f);

        ggml_tensor * g = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], 0);
        ggml_tensor * u = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], ne[0]*gu->nb[0]);

        ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 1.0f/beta)), beta);
        act = ggml_mul(ctx, act, ggml_sigmoid(ctx, g));
        u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f/lb)), lb);
        ggml_tensor * out = ggml_mul(ctx, act, u);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -40.0f, 40.0f);
        }
    }
};

// the row L2 clip of Inkling 2: [x*w ->] l2_norm(x, t)*t [-> *f with one f per token]
struct test_l2_clip : public test_case {
    const std::array<int64_t, 4> ne;
    const bool  with_w;
    const bool  with_f;
    const float thr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "L2_CLIP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(ne, with_w, with_f, thr);
    }

    test_l2_clip(std::array<int64_t, 4> ne = {128, 24, 3, 1}, bool with_w = true, bool with_f = false, float thr = 22.6f)
        : ne(ne), with_w(with_w), with_f(with_f), thr(thr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_tensor * cur = ggml_scale(ctx, a, 1.0f);
        if (with_w) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
            ggml_set_name(w, "w");
            cur = ggml_mul(ctx, cur, w);
        }
        cur = ggml_scale(ctx, ggml_l2_norm(ctx, cur, thr), thr);
        if (with_f) {
            ggml_tensor * f = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, ne[2], ne[3]);
            ggml_set_name(f, "f");
            cur = ggml_mul(ctx, cur, f);
        }
        ggml_set_name(cur, "out");
        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // rows with norms both below and above the threshold
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -4.0f, 4.0f);
        }
    }
};

// the relative-position bias of Inkling 2: w padded with zero rows, times r, minus one sink value per column
struct test_rel_bias : public test_case {
    const int64_t K;
    const int64_t n_rows;
    const int     n_pad;
    const int64_t n_head;
    const int64_t n_tokens;
    const int     n_pad_before; // zero rows before w, which the fusion does not handle
    const int     n_pad_k;      // zero columns after the K values of w, which the fusion does not handle

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "REL_BIAS";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR7(K, n_rows, n_pad, n_head, n_tokens, n_pad_before, n_pad_k);
    }

    test_rel_bias(int64_t K = 16, int64_t n_rows = 1024, int n_pad = 1, int64_t n_head = 24, int64_t n_tokens = 1, int n_pad_before = 0, int n_pad_k = 0)
        : K(K), n_rows(n_rows), n_pad(n_pad), n_head(n_head), n_tokens(n_tokens), n_pad_before(n_pad_before), n_pad_k(n_pad_k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_rows);
        ggml_set_name(w, "w");
        ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K + n_pad_k, n_head, n_tokens);
        ggml_set_name(r, "r");
        ggml_tensor * s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_head, n_tokens);
        ggml_set_name(s, "s");

        ggml_tensor * out = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad_ext(ctx, w, 0, n_pad_k, n_pad_before, n_pad, 0, 0, 0, 0), r), s);
        ggml_set_name(out, "out");
        return out;
    }
};

// the causal short conv of Inkling 2 as convolve() builds it: CONCAT(past, cur^T), the state store (a CPY of the last
// columns, or SET_ROWS of the windows of n_slots rollback slots), SSM_CONV, the optional input-dependent taps of H heads,
// the residual ADD and SCALE, and an optional residual add after it. with in_place, past is read from the state cell it
// is stored to, as when the recurrent states are read in place from the cache
struct test_short_conv : public test_case {
    const int64_t C, Ts, S, H, n_slots;
    const bool    res;
    const int64_t K; // the conv width
    const bool    in_place;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SHORT_CONV";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR8(C, Ts, S, H, n_slots, res, K, in_place);
    }

    test_short_conv(int64_t C = 1024, int64_t Ts = 1, int64_t S = 1, int64_t H = 0, int64_t n_slots = 0, bool res = false, int64_t K = 4,
            bool in_place = false)
        : C(C), Ts(Ts), S(S), H(H), n_slots(n_slots), res(res), K(K), in_place(in_place) {}

    // the inputs only: the rollback windows are an overlapping view
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->view_src == NULL) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        const int64_t K1 = K - 1;
        const int64_t T  = Ts*S;

        ggml_tensor * hist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K1, C + 64, S);
        ggml_tensor * cur  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), 0.5f);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
        ggml_set_name(hist, "hist");

        ggml_tensor * dyn = nullptr;
        if (H) {
            dyn = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K*H, T), 1.0f);
            if (gf) {
                ggml_build_forward_expand(gf, dyn);
            }
        }

        const int64_t n_planes = std::max<int64_t>(1, n_slots);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K1*(C + 64), S*n_planes);
        ggml_set_name(state, "state");
        const size_t row_size = state->nb[1];

        ggml_tensor * past = in_place ?
            ggml_view_3d(ctx, state, K1, C, S, K1*sizeof(float), row_size, 32*K1*sizeof(float)) :
            ggml_view_3d(ctx, hist, K1, C, S, hist->nb[1], hist->nb[2], 32*hist->nb[1]);

        ggml_tensor * x = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, Ts, S)), 0);

        ggml_tensor * st;
        if (n_slots == 0) {
            ggml_tensor * tail = ggml_view_3d(ctx, x, K1, C, S, x->nb[1], x->nb[2], Ts*sizeof(float));
            ggml_tensor * cell = ggml_view_2d(ctx, state, K1*C, S, row_size, 32*K1*sizeof(float));
            st = ggml_cpy(ctx, tail, cell);
        } else {
            const int64_t kw = std::min(Ts, n_slots);
            ggml_tensor * order = ggml_arange(ctx, 0.0f, (float) n_slots, 1.0f);
            order = ggml_cast(ctx, ggml_scale_bias(ctx, order, -1.0f, (float) (n_slots - 1)), GGML_TYPE_I32);
            order = ggml_view_1d(ctx, order, kw, (n_slots - kw)*sizeof(int32_t));
            ggml_tensor * windows = ggml_view_4d(ctx, x, K1, kw, C, S, sizeof(float), x->nb[1], x->nb[2], (Ts - (kw - 1))*sizeof(float));
            ggml_tensor * slots = ggml_view_4d(ctx, state, K1, n_slots, C, S, S*row_size, K1*sizeof(float), row_size, 32*K1*sizeof(float));
            st = ggml_set_rows(ctx, slots, windows, order);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, w), C, T);
        if (dyn) {
            ggml_tensor * d3 = ggml_reshape_3d(ctx, dyn, K, H, T);
            for (int64_t lag = 0; lag < K; ++lag) {
                ggml_tensor * tap    = ggml_view_3d(ctx, d3, 1, H, T, d3->nb[1], d3->nb[2], lag*d3->nb[0]);
                ggml_tensor * window = ggml_view_3d(ctx, x, Ts, C, S, x->nb[1], x->nb[2], (K1 - lag)*x->nb[0]);
                window = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, window)), C/H, H, T);
                out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, window, tap), C, T));
            }
        }
        out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f/sqrtf((float) ((H ? 2 : 1)*K + 1)));
        if (res) {
            out = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), out);
        }
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }
};

// the depth mix of Inkling 2 as mix() builds it: states = [stack; rms_norm(cur)], softmax of the scores against Q queries,
// the weighted sum as [n, Q, T]; shared_norm: the norm of cur also has another use, so it is computed before the mix
// mm: the weighted sum is a mul_mat over a transposed copy of the states, as for BF16 states, else an OUT_PROD
struct test_depth_mix : public test_case {
    const int64_t n, B, Q, T;
    const bool    shared_norm;
    const int64_t cur_pad;
    const int64_t cur_off;
    const ggml_type type_in;  // stack and cur
    const ggml_type type_out; // the result
    const bool      mm;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DEPTH_MIX";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR10(type_in, type_out, mm, n, B, Q, T, shared_norm, cur_pad, cur_off);
    }

    test_depth_mix(int64_t n = 2304, int64_t B = 8, int64_t Q = 1, int64_t T = 1, bool shared_norm = false, int64_t cur_pad = 0,
                    int64_t cur_off = 0, ggml_type type_in = GGML_TYPE_F32, ggml_type type_out = GGML_TYPE_F32, bool mm = false)
        : n(n), B(B), Q(Q), T(T), shared_norm(shared_norm), cur_pad(cur_pad), cur_off(cur_off), type_in(type_in), type_out(type_out), mm(mm) {
        // OUT_PROD reads and writes F32
        GGML_ASSERT(mm || (type_in == GGML_TYPE_F32 && type_out == GGML_TYPE_F32));
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        ggml_tensor * stack = ggml_new_tensor_3d(ctx, type_in, n, B, T);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, type_in, n + cur_pad, T);
        ggml_tensor * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, Q);
        ggml_set_name(stack, "stack");
        ggml_set_name(cur, "cur");

        // the rows of cur are cur_pad elements apart and start cur_off elements into the row (cur_off <= cur_pad)
        ggml_tensor * cur_rows = cur_pad == 0 ? ggml_reshape_3d(ctx, cur, n, 1, T) :
            ggml_view_3d(ctx, cur, n, 1, T, cur->nb[1], cur->nb[1], cur_off * ggml_type_size(type_in));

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
        ggml_tensor * out     = nullptr;
        if (mm) {
            const ggml_type prev = ggml_get_compute_type(ctx);
            ggml_set_compute_type(ctx, type_out);
            out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, states)), scores);
            ggml_set_compute_type(ctx, prev);
        } else {
            out = ggml_out_prod(ctx, states, ggml_transpose(ctx, scores));
        }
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

// the loop controller of Inkling 2 as control() builds it: one rms_norm of [cur; msg], the rank r down projection, the gain
// and forget projections and (cur - tanh(forget)*cur) + tanh(gain)*msg
struct test_loop_ctrl : public test_case {
    const int64_t n, r, T;
    const int views; // 1: msg is a strided view of one row of a [n, 4, T] tensor as mix_query() makes it, 2: cur is one too
    const bool in_place;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LOOP_CTRL";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return in_place; }

    std::string vars() override {
        return VARS_TO_STR5(n, r, T, views, in_place);
    }

    test_loop_ctrl(int64_t n = 2304, int64_t r = 64, int64_t T = 1, int views = 0, bool in_place = false) :
        n(n), r(r), T(T), views(views), in_place(in_place) {}

    double max_nmse_err() override {
        return 5e-3;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = views ? ggml_scale(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 4, T), 1.0f) : nullptr;
        auto query = [&](int j) {
            return ggml_view_2d(ctx, x, n, T, x->nb[2], j*x->nb[1]);
        };
        auto rows = [&](ggml_tensor * t) {
            return ggml_view_3d(ctx, t, n, 1, T, t->nb[1], t->nb[1], 0);
        };

        // in a model dst lands on cur because ggml-alloc reuses its buffer, which is hard to reproduce here,
        // so in_place makes SUB a view of cur instead, which ggml_can_fuse_subgraph allows only for a weight
        ggml_tensor * cur = in_place ? ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, n, T) :
            views == 2 ? query(1) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * msg = views >= 1 ? query(2) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n, r);
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_tensor * wf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_set_name(cur, "cur");
        ggml_set_name(msg, "msg");

        ggml_tensor * gate = ggml_concat(ctx, rows(cur), rows(msg), 1);
        gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2*n, T);
        gate = ggml_mul_mat(ctx, wd, gate);

        ggml_tensor * gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
        ggml_tensor * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));

        ggml_tensor * fc  = ggml_mul(ctx, forget, cur);
        ggml_tensor * gm  = ggml_mul(ctx, gain, msg);
        ggml_tensor * out = in_place ? ggml_add_inplace(ctx, ggml_sub_inplace(ctx, cur, fc), gm) : ggml_add(ctx, ggml_sub(ctx, cur, fc), gm);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.5f, 0.5f);
        }
    }
};

struct test_snake_fuse : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;   // [T, C, D2, D3]

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SNAKE_FUSE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // BF16 epsilon ~ 7.8e-3, F16 epsilon ~ 9.7e-4: relax tolerance to match
        // the natural roundoff drift between the naive CPU chain and the fused
        // CUDA kernel. F32 keeps the default tight bound.
        switch (type) {
            case GGML_TYPE_BF16: return 5e-3;
            case GGML_TYPE_F16:  return 5e-5;
            default:             return 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_snake_fuse(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {256, 192, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(a, "a");

        ggml_tensor * inv_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(inv_b, "inv_b");

        // exact 5-op chain that BigVGAN / Vocos frontends emit
        ggml_tensor * ax     = ggml_mul(ctx, x, a);
        ggml_tensor * sin_ax = ggml_sin(ctx, ax);
        ggml_tensor * sin_sq = ggml_sqr(ctx, sin_ax);
        ggml_tensor * scaled = ggml_mul(ctx, sin_sq, inv_b);
        ggml_tensor * out    = ggml_add(ctx, x, scaled);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // x in [-pi, pi] to exercise sin periodicity, params in default [-1, 1]
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "x") {
                init_tensor_uniform(t, -3.14159f, 3.14159f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL -> ADD -> SIGMOID -> SCALE of the pre/post weights, used by HC_PRE and HC_POST
struct test_dsv4_hc_weights : public test_case {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    add_self;   // ADD(m, m) of the MUL output, must not be fused
    const bool    pre_shared; // the HC_PRE weights have another use, so HC_PRE must not compute them

    test_dsv4_hc_weights(int64_t n_embd = 31, int64_t n_tokens = 17, bool add_self = false, bool pre_shared = false)
        : n_embd(n_embd), n_tokens(n_tokens), add_self(add_self), pre_shared(pre_shared) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_WEIGHTS";
    }

    std::string vars() override {
        return VARS_TO_STR4(n_embd, n_tokens, add_self, pre_shared);
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc  = 4;
        constexpr int64_t n_mix = (2 + n_hc)*n_hc;

        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
        ggml_tensor * mixes = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mix, n_tokens), 0.5f);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mix);

        ggml_tensor * w[2];
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cur = ggml_view_2d(ctx, mixes, n_hc, n_tokens, mixes->nb[1], i*n_hc*sizeof(float));
            cur  = ggml_mul(ctx, cur, ggml_view_1d(ctx, scale, 1, i*sizeof(float)));
            cur  = ggml_add(ctx, cur, add_self ? cur : ggml_view_1d(ctx, base, n_hc, i*n_hc*sizeof(float)));
            cur  = ggml_sigmoid(ctx, cur);
            w[i] = i == 0 ? ggml_scale_bias(ctx, cur, 1.0f, 0.25f) : ggml_scale(ctx, cur, 2.0f);
        }

        ggml_tensor * comb = ggml_dsv4_hc_comb(ctx, mixes, scale, base, 1e-6f, 4);
        ggml_tensor * out  = ggml_dsv4_hc_post(ctx, ggml_dsv4_hc_pre(ctx, x, w[0]), x, w[1], comb);
        if (pre_shared) {
            out = ggml_add(ctx, out, ggml_sum(ctx, w[0]));
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_chain : public test_case {
    const ggml_type wtype;
    const int64_t   n_embd;
    const int64_t   n_tokens;
    const bool      gated_pre;
    const bool      identity_post;

    test_dsv4_hc_chain(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 96, int64_t n_tokens = 1,
                       bool gated_pre = true, bool identity_post = true)
        : wtype(wtype), n_embd(n_embd), n_tokens(n_tokens), gated_pre(gated_pre), identity_post(identity_post) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR5(wtype, n_embd, n_tokens, gated_pre, identity_post);
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc    = 4;
        constexpr int64_t n_vocab = 64;

        ggml_tensor * tok_embd   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_vocab);
        ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_tensor * embd       = ggml_get_rows(ctx, tok_embd, inp_tokens);
        ggml_tensor * res_hc     = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, embd, n_embd, 1, n_tokens), n_embd, n_hc, n_tokens, 1);

        for (int l = 0; l < 2; ++l) {
            ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_hc);
            ggml_tensor * xn     = ggml_mul(ctx, ggml_rms_norm(ctx, res_hc, 1e-5f), w_norm);
            ggml_tensor * xn_2d  = ggml_reshape_2d(ctx, xn, n_hc * n_embd, n_tokens);

            ggml_tensor * mixed = nullptr;
            if (gated_pre) {
                ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, wtype, n_hc * n_embd, n_hc * n_embd);
                ggml_tensor * gate   = ggml_mul_mat(ctx, w_gate, xn_2d);
                mixed = ggml_dsv4_hc_pre_gated(ctx, xn, ggml_reshape_3d(ctx, gate, n_embd, n_hc, n_tokens), 1.0f / (float) n_hc);
            } else {
                ggml_tensor * w_pre = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
                ggml_tensor * pre_w = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_pre, xn_2d));
                mixed = ggml_dsv4_hc_pre(ctx, xn, pre_w);
            }

            ggml_tensor * w_blk   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);
            ggml_tensor * blk_out = ggml_mul_mat(ctx, w_blk, mixed);

            ggml_tensor * w_post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
            ggml_tensor * post_w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_post, xn_2d), 1.0f / (float) n_hc)), 2.0f);

            ggml_tensor * comb_w = nullptr;
            if (!identity_post) {
                ggml_tensor * w_comb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc * n_hc);
                comb_w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, ggml_mul_mat(ctx, w_comb, xn_2d)), n_hc, n_hc, n_tokens);
            }

            res_hc = ggml_dsv4_hc_post(ctx, blk_out, res_hc, post_w, comb_w);
        }

        ggml_set_name(res_hc, "out");
        return res_hc;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = (int32_t) (i % 64);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t, -0.1f, 0.1f);
            }
        }
    }
};

// GGML_OP_SSM_CONV + GGML_OP_ADD (channel-wise bias, optional) + GGML_OP_UNARY(SILU) (fused operation)
struct test_ssm_conv_bias_silu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool fuse_bias;
    const bool non_cont;
    const int64_t off; // a, b and bias start off, 2*off and 3*off elements into their tensors

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_BIAS_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR6(type, ne_a, ne_b, fuse_bias, non_cont, off);
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type != GGML_TYPE_F32 ? 1e-4 : test_case::max_nmse_err();
    }

    test_ssm_conv_bias_silu(ggml_type type, std::array<int64_t, 4> ne_a, std::array<int64_t, 4> ne_b,
            bool fuse_bias, bool non_cont = false, int64_t off = 0)
        : type(type), ne_a(ne_a), ne_b(ne_b), fuse_bias(fuse_bias), non_cont(non_cont), off(off) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            ggml_set_name(a_full, "a_full");
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        if (off) {
            ggml_tensor * a_full = ggml_new_tensor_1d(ctx, type, ggml_nelements(a) + off);
            ggml_tensor * b_full = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(b) + 2 * off);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a->nb[1], a->nb[2], off * a->nb[0]);
            b = ggml_view_2d(ctx, b_full, ne_b[0], ne_b[1], b->nb[1], 2 * off * b->nb[0]);
        }
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);

        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out->ne[0] + 3 * off);
            if (off) {
                bias = ggml_view_1d(ctx, bias, out->ne[0], 3 * off * bias->nb[0]);
            }
            ggml_set_name(bias, "bias");
            out = ggml_add(ctx, out, bias);
        }

        out = ggml_silu(ctx, out);

        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT(conv_state, transpose(x), 0) + optional GGML_OP_CPY(state_out) + GGML_OP_SSM_CONV + optional GGML_OP_UNARY(SILU)
struct test_ssm_conv_concat_fusion : public test_case {
    const ggml_type type;
    const int64_t   d_conv;
    const int64_t   d_inner;
    const int64_t   n_t;
    const int64_t   n_s;
    const bool      use_silu;
    const bool      has_state_cpy;

    ggml_tensor * conv_out_node  = nullptr;
    ggml_tensor * state_out_node = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_CONCAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(type, d_conv, d_inner, n_t, n_s, use_silu, has_state_cpy);
    }

    test_ssm_conv_concat_fusion(ggml_type type, int64_t d_conv, int64_t d_inner, int64_t n_t, int64_t n_s,
                                bool use_silu, bool has_state_cpy)
        : type(type), d_conv(d_conv), d_inner(d_inner), n_t(n_t), n_s(n_s),
          use_silu(use_silu), has_state_cpy(has_state_cpy) {}

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (has_state_cpy && state_out_node) {
            return { conv_out_node, state_out_node };
        }
        return { conv_out_node };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t s_cols = d_conv - 1;

        ggml_tensor * state = ggml_new_tensor_3d(ctx, type, s_cols, d_inner, n_s);
        ggml_set_name(state, "state");

        ggml_tensor * x_raw = ggml_new_tensor_3d(ctx, type, d_inner, n_t, n_s);
        ggml_set_name(x_raw, "x_raw");

        // Feed rms_norm output into concat/ssm_conv so internal activations can be lowered while state stays F32
        ggml_tensor * x = ggml_rms_norm(ctx, x_raw, 1e-5f);
        ggml_set_name(x, "x");

        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, d_conv, d_inner);
        ggml_set_name(weight, "weight");

        ggml_tensor * conv_x = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
        ggml_set_name(conv_x, "conv_x");

        if (has_state_cpy) {
            const int64_t mem_size = n_s + 2;
            const int64_t kv_head  = 1;

            ggml_tensor * last = ggml_view_3d(ctx, conv_x,
                    s_cols, d_inner, n_s,
                    conv_x->nb[1], conv_x->nb[2],
                    ggml_row_size(conv_x->type, n_t));
            ggml_set_name(last, "conv_x_tail");

            ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, s_cols * d_inner, mem_size);
            ggml_set_name(cache, "cache");

            ggml_tensor * cell = ggml_view_2d(ctx, cache,
                    s_cols * d_inner, n_s,
                    cache->nb[1], kv_head * cache->nb[1]);
            ggml_set_name(cell, "cell");

            state_out_node = ggml_cpy(ctx, last, cell);
            ggml_set_name(state_out_node, "state_cpy");
            ggml_build_forward_expand(gf, state_out_node);
        }

        ggml_tensor * out = ggml_ssm_conv(ctx, conv_x, weight);
        ggml_set_name(out, "conv_raw");

        if (use_silu) {
            out = ggml_silu(ctx, out);
            ggml_set_name(out, "conv_silu");
        }

        // Consume conv output via rms_norm so conv output is an internal activation
        conv_out_node = ggml_rms_norm(ctx, out, 1e-5f);
        ggml_set_name(conv_out_node, "out");
        return conv_out_node;
    }
};

struct test_ssm_scan_rollback : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_ROLLBACK";
    }

    bool run_whole_graph() override {
        return true;
    }

    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    test_ssm_scan_rollback(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 64,
            int64_t n_head  = 16,
            int64_t n_group = 2,
            int64_t n_seq_tokens = 8,
            int64_t n_seqs = 2,
            int64_t K = 3)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);

        ggml_tensor * full = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);

        const int64_t y_elems     = head_dim * n_head * n_seq_tokens * n_seqs;
        const int64_t state_elems = d_state  * head_dim * n_head      * n_seqs;

        ggml_tensor * out = nullptr;
        for (int64_t slot = 0; slot < K; ++slot) {
            const int64_t prefix_tokens = n_seq_tokens - slot;

            ggml_tensor * x_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, x,  head_dim, n_head,  prefix_tokens, n_seqs, x->nb[1],  x->nb[2],  x->nb[3],  0));
            ggml_tensor * dt_prefix = ggml_cont(ctx, ggml_view_3d(ctx, dt, n_head,   prefix_tokens, n_seqs, dt->nb[1], dt->nb[2], 0));
            ggml_tensor * B_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, B,  d_state,  n_group, prefix_tokens, n_seqs, B->nb[1],  B->nb[2],  B->nb[3],  0));
            ggml_tensor * C_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, C,  d_state,  n_group, prefix_tokens, n_seqs, C->nb[1],  C->nb[2],  C->nb[3],  0));

            ggml_tensor * prefix = ggml_ssm_scan(ctx, s, x_prefix, dt_prefix, A, B_prefix, C_prefix, ids, /*K=*/1);

            ggml_tensor * full_state   = ggml_view_1d(ctx, full,   state_elems, (y_elems + slot*state_elems)*ggml_element_size(full));
            ggml_tensor * prefix_state = ggml_view_1d(ctx, prefix, state_elems, (head_dim*n_head*prefix_tokens*n_seqs)*ggml_element_size(prefix));
            ggml_tensor * diff         = ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, full_state, prefix_state)));

            out = out == nullptr ? diff : ggml_add(ctx, out, diff);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SSM_SCAN + GGML_OP_CPY (recurrent cache fusion)
struct test_ssm_scan_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K; // snapshot slot count (1 = final state only)
    const bool in_place; // read the state from the cache that is written
    const int64_t n_extra; // cells of other sequences that are copied between the scan and the store (0: an empty copy, -1: no copy)
    const std::string layout;

    ggml_tensor * cpy_node = nullptr;
    ggml_tensor * extra_node = nullptr;

    std::string vars() override {
        return VARS_TO_STR11(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K, in_place, n_extra, layout);
    }

    test_ssm_scan_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 128, int64_t head_dim = 64, int64_t n_head = 16, int64_t n_group = 2,
            int64_t n_seq_tokens = 4, int64_t n_seqs = 1, int64_t K = 4, bool in_place = false, int64_t n_extra = -1, std::string layout = "")
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K), in_place(in_place), n_extra(n_extra), layout(std::move(layout)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t D         = d_state * head_dim * n_head;
        const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

        // more cache rows per slot than seqs and a non-zero first row, so a wrong slot stride or offset shows up
        const int64_t mem_size = n_seqs + 2;
        const int64_t kv_head  = 1;

        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, mem_size * n_written);
        ggml_set_name(cache, "cache");

        ggml_tensor * s   = in_place ?
            ggml_reshape_4d(ctx, cache, d_state, head_dim, n_head, cache->ne[1]) :
            ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);
        ggml_set_name(A,   "A");
        ggml_set_name(ids, "ids");

        const size_t cell = cache->nb[1];
        if (layout == "shifted") {
            // For a 96 x 64 x 16 state, subtracting this offset from the destination wraps to a multiple of the cell size.
            s = ggml_view_4d(ctx, cache, d_state, head_dim, n_head, 2, s->nb[1], s->nb[2], cell, 2*cell + 2*cell/3);
        }
        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        ggml_set_name(out, "ssm_out");

        // the copies come between the scan and the store in the graph, as in build_rs
        extra_node = nullptr;
        if (n_extra >= 0) {
            ggml_tensor * ids_extra = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_name(ids_extra, "ids");
            ggml_tensor * rows = ggml_get_rows(ctx, cache, ggml_view_1d(ctx, ids_extra, n_extra, 0));
            extra_node = ggml_cpy(ctx, rows, ggml_view_2d(ctx, cache, D, n_extra, cache->nb[1], (kv_head + n_seqs) * cache->nb[1]));
            if (gf) {
                ggml_build_forward_expand(gf, out);
                ggml_build_forward_expand(gf, extra_node);
            }
        }

        // snapshot tail view [D, n_seqs, n_written]
        ggml_tensor * src = ggml_view_3d(ctx, out,
                D, n_seqs, n_written,
                ggml_row_size(out->type, D),
                ggml_row_size(out->type, D * n_seqs),
                ggml_row_size(out->type, ggml_nelements(x)));

        // recurrent cache view [D, n_seqs, n_written]
        ggml_tensor * dst = ggml_view_3d(ctx, cache,
                D, n_seqs, n_written,
                cache->nb[1],
                mem_size * cache->nb[1],
                kv_head * cache->nb[1]);

        if (layout == "permuted") {
            src = ggml_view_3d(ctx, out, d_state, n_head, head_dim, s->nb[2], s->nb[1], src->view_offs);
        } else if (layout == "strided_slots") {
            dst = ggml_view_4d(ctx, cache, D, 1, 1, n_written, cell, cell, cell + cell/16, 0);
        } else if (layout == "strided_elements") {
            dst = ggml_permute(ctx, ggml_view_4d(ctx, cache, 1, D, 1, 1, 2*sizeof(float), cell, cell, cell), 3, 0, 1, 2);
        }
        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "ssm_cache_cpy");
        cpy_node = cpy;

        // read the cpy output so that neither the scan nor the cpy is the graph output (cont, since the cache view is strided)
        ggml_tensor * res = ggml_sum(ctx, ggml_cont(ctx, cpy));
        if (n_extra >= 0) {
            ggml_tensor * y = ggml_view_1d(ctx, out, ggml_nelements(x), 0);
            res = ggml_add(ctx, res, ggml_sum(ctx, ggml_add(ctx, y, ggml_new_tensor_1d(ctx, type, ggml_nelements(x)))));
        }
        return res;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (n_extra > 0) {
            return { extra_node, cpy_node };
        }
        return { cpy_node };
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "ids") == 0) {
                std::vector<int32_t> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    // in place, the sequences read the written rows (1 to n_seqs) in reverse order
                    data[i] = in_place ? t->ne[0] - i : i;
                }
                ggml_backend_tensor_set(t, data.data(), 0, t->ne[0] * sizeof(int32_t));
            } else if (strcmp(t->name, "A") == 0) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else if (strcmp(t->name, "cache") == 0 && !in_place) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the conv state of a recurrent layer, then silu(ssm_conv), with the nodes in the order of the CUDA graph_optimize
// replay: the window columns gathered from the history, the new columns appended and stored back (build_conv_state_replay)
// else:   the state concatenated with the new columns, the last columns stored back (build_conv_state)
struct test_ssm_conv_state : public test_case {
    const int64_t   C, Ts, S;
    const bool      replay;
    const bool      keep; // replay: store the new columns behind the window, else only the last window
    const ggml_type type; // type of x and the conv (F32 with replay), the state is F32
    // check only the stored window, which is exact for every type
    const bool      store_only;

    static constexpr int64_t n_conv = 3;
    static constexpr int64_t n_hist = n_conv + 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        std::string s = VARS_TO_STR5(C, Ts, S, replay, keep);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        if (store_only) {
            s += "," + VAR_TO_STR(store_only);
        }
        return s;
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type != GGML_TYPE_F32 && !store_only ? 1e-4 : test_case::max_nmse_err();
    }

    test_ssm_conv_state(int64_t C = 1024, int64_t Ts = 4, int64_t S = 1, bool replay = true, bool keep = true,
            ggml_type type = GGML_TYPE_F32, bool store_only = false)
        : C(C), Ts(Ts), S(S), replay(replay), keep(keep), type(type), store_only(store_only) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != NULL) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // the window of each sequence starts at another column
                std::vector<int32_t> cols(n_conv*S);
                for (int64_t i = 0; i < n_conv*S; ++i) {
                    cols[i] = (int32_t) ((i/n_conv) % (n_hist - n_conv + 1) + i % n_conv);
                }
                ggml_backend_tensor_set(t, cols.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t n_cols = replay ? n_hist : n_conv;

        // the cells of the ubatch start at cell 1
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C*n_cols, S + 2);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, type, C, Ts, S);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);
        ggml_set_name(state, "state");

        ggml_tensor * rows = ggml_view_2d(ctx, state, C*n_cols, S, state->nb[1], state->nb[1]);

        ggml_tensor * conv_x;
        ggml_tensor * st;
        if (replay) {
            ggml_tensor * cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
            ggml_tensor * hist = ggml_reshape_3d(ctx, rows, C, n_hist, S);
            ggml_tensor * cat  = ggml_concat(ctx, ggml_get_rows(ctx, hist, cols), x, 1);

            const int64_t n_dst = keep ? n_conv + Ts : n_conv;
            GGML_ASSERT(n_dst <= n_hist);

            ggml_tensor * tail     = ggml_view_3d(ctx, cat, C, n_dst, S, cat->nb[1], cat->nb[2], (n_conv + Ts - n_dst)*cat->nb[1]);
            ggml_tensor * hist_all = ggml_reshape_3d(ctx, state, C, n_hist, S + 2);
            ggml_tensor * hist_dst = ggml_view_3d(ctx, hist_all, C, n_dst, S, hist_all->nb[1], hist_all->nb[2], hist_all->nb[2]);
            st     = ggml_cpy(ctx, tail, hist_dst);
            conv_x = ggml_cont(ctx, ggml_transpose(ctx, cat));
        } else {
            // the transpose before the cast, in the node order of the CUDA graph_optimize
            ggml_tensor * xt = ggml_transpose(ctx, x);
            if (gf) {
                ggml_build_forward_expand(gf, xt);
            }
            // the concat reads the state as the type of x
            ggml_tensor * win = ggml_reshape_3d(ctx, rows, n_conv, C, S);
            if (type != GGML_TYPE_F32) {
                win = ggml_cast(ctx, win, type);
            }
            conv_x = ggml_concat(ctx, win, xt, 0);

            ggml_tensor * last = ggml_view_3d(ctx, conv_x, n_conv, C, S, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, Ts));
            ggml_tensor * cell = ggml_view_2d(ctx, state, n_conv*C, S, state->nb[1], state->nb[1]);
            st = ggml_cpy(ctx, last, cell);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_x, w));
        ggml_set_name(out, "out");
        if (!store_only) {
            verify.push_back(out);
        }
        return out;
    }
};

// the gated delta net of a recurrent layer and its inputs (build_recurrent_attn), with the nodes in the order of the
// CUDA graph_optimize: q, k = rms_norm + scale of the conv output, the gate = softplus(alpha + dt)*a, beta = sigmoid
// of its logits, the gdn, then the store of the new state and, with replay rollback, of the inputs
struct test_gdn_prologue : public test_case {
    const int64_t head_count; // k heads
    const int     v_repeat;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    replay;
    const bool    keep;
    const bool    merged; // beta and alpha are the rows of one matmul

    const ggml_type type_conv; // type of the conv output, so of q, k and v

    static constexpr int64_t S      = 128;
    static constexpr int64_t n_pend = 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_PROLOGUE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        std::string s = VARS_TO_STR7(head_count, v_repeat, n_seq_tokens, n_seqs, replay, keep, merged);
        if (type_conv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_conv);
        }
        return s;
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type_conv != GGML_TYPE_F32 ? 1e-4 : test_case::max_nmse_err();
    }

    test_gdn_prologue(int64_t head_count = 2, int v_repeat = 2, int64_t n_seq_tokens = 4, int64_t n_seqs = 1, bool replay = true, bool keep = true, bool merged = false,
            ggml_type type_conv = GGML_TYPE_F32)
        : head_count(head_count), v_repeat(v_repeat), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), replay(replay), keep(keep), merged(merged), type_conv(type_conv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t T   = n_seq_tokens;
        const float   eps = 1e-6f;

        ggml_tensor * conv  = ggml_new_tensor_3d(ctx, type_conv, (2*H_k + H)*S, T, n_seqs);
        ggml_tensor * ba    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, T*n_seqs);
        ggml_tensor * am    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * bm    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend,   n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   n_pend,   n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   2*n_pend, n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        // the caches, the cells of the ubatch start at cell 1
        ggml_tensor * cs    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*S*H,        n_seqs + 1);
        ggml_tensor * spk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H_k*n_pend, n_seqs + 1);
        ggml_tensor * spv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H*n_pend,   n_seqs + 1);
        ggml_tensor * spgb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*2*n_pend,   n_seqs + 1);
        ggml_set_name(a,     "a");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");
        ggml_set_name(cs,    "cache_s");

        const size_t row = ggml_row_size(conv->type, S);

        ggml_tensor * q_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], 0);
        ggml_tensor * k_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], H_k*row);
        ggml_tensor * v     = ggml_view_4d(ctx, conv, S, H,   T, n_seqs, row, conv->nb[1], conv->nb[2], 2*H_k*row);

        ggml_tensor * alpha;
        ggml_tensor * beta;
        if (merged) {
            beta  = ggml_view_4d(ctx, ba, 1, H, T, n_seqs, ggml_element_size(ba), ba->nb[1], ba->nb[1]*T, 0);
            alpha = ggml_view_3d(ctx, ba, H, T, n_seqs, ba->nb[1], ba->nb[1]*T, ggml_row_size(ba->type, H));
        } else {
            beta  = ggml_reshape_4d(ctx, bm, 1, H, T, n_seqs);
            alpha = ggml_reshape_3d(ctx, am, H, T, n_seqs);
        }

        ggml_tensor * state = ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]);
        state = ggml_reshape_4d(ctx, state, S, S, H, n_seqs);

        ggml_tensor * q = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * k = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        g = ggml_reshape_4d(ctx, g, 1, H, T, n_seqs);
        ggml_tensor * b = ggml_sigmoid(ctx, beta);
        if (gf) {
            for (ggml_tensor * t : { q_raw, k_raw, v, alpha, beta, state, q, k, g, b }) {
                ggml_build_forward_expand(gf, t);
            }
        }

        ggml_tensor * out = replay
            ? ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, pk, pv, pgb, n_rep, keep)
            : ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, nullptr, nullptr, nullptr, nullptr, false);

        const auto add_store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_tensor * st = ggml_cpy(ctx, src, dst);
            if (gf) {
                ggml_build_forward_expand(gf, st);
            }
            verify.push_back(st);
        };

        add_store(ggml_view_2d(ctx, out, S*S*H, n_seqs, ggml_row_size(out->type, S*S*H), ggml_row_size(out->type, S*H*T*n_seqs)),
                  ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]));

        const int64_t n_st = std::min(T, n_pend);
        const auto store = [&](ggml_tensor * x, ggml_tensor * cache, int64_t n_slots, int64_t t0) {
            ggml_tensor * c = ggml_reshape_4d(ctx, cache, x->ne[0], x->ne[1], n_slots, n_seqs + 1);
            add_store(ggml_view_4d(ctx, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0),
                      ggml_view_4d(ctx, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3], c->nb[3] + t0*c->nb[2]));
        };
        if (replay) {
            store(k, spk,  n_pend,   0);
            store(v, spv,  n_pend,   0);
            store(g, spgb, 2*n_pend, 0);
            store(b, spgb, 2*n_pend, n_pend);
        }

        ggml_tensor * attn = ggml_view_4d(ctx, out, S, H, T, n_seqs, ggml_row_size(out->type, S), ggml_row_size(out->type, S*H), ggml_row_size(out->type, S*H*T), 0);
        attn = ggml_dup(ctx, attn);
        ggml_set_name(attn, "attn");
        verify.push_back(attn);
        return attn;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t H = head_count * v_repeat;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                continue;
            }
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -2.0f, -0.1f);
            } else if (strcmp(t->name, "cache_s") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = std::uniform_int_distribution<int32_t>(1, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1]
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    data[i] = (i/H) % (2*n_pend) < n_pend ? -2.0f*u(rng) - 1e-4f : u(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET + GGML_OP_CPY (recurrent cache fusion)
struct test_gated_delta_net_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    kda;
    const int64_t n_slots; // >0: use GET_ROWS(state_cache, s_copy) with non-zero slot index
    const int64_t state_row; // >=0: read the state from this row of the cache that is written at row 0
    const bool    permute_state;

    ggml_tensor * cpy_node      = nullptr;
    ggml_tensor * attn_out_node = nullptr;

    std::string vars() override {
        std::string s = VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
        if (kda) {
            s += "," + VAR_TO_STR(kda);
        }
        if (n_slots > 0) {
            s += "," + VAR_TO_STR(n_slots);
        }
        if (state_row >= 0) {
            s += "," + VAR_TO_STR(state_row);
        }
        if (permute_state) {
            s += "," + VAR_TO_STR(permute_state);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 64) {
            return 2e-2;
        }
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 2, int64_t n_seqs = 1,
            bool kda = false, int64_t n_slots = 0, int64_t state_row = -1, bool permute_state = false)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          kda(kda), n_slots(n_slots), state_row(state_row), permute_state(permute_state) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S_v = head_size;
        const int64_t H_v = head_count;
        const int64_t H_k = head_count;
        const int64_t D   = S_v * S_v * H_v;

        ggml_tensor * q = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type, head_size, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, H_v, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");

        // recurrent cache [D, rows]
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, n_seqs + std::max<int64_t>(state_row, 0));
        ggml_set_name(cache, "cache");

        ggml_tensor * state = nullptr;
        if (state_row >= 0) {
            state = ggml_view_2d(ctx, cache, D, n_seqs, cache->nb[1], state_row*cache->nb[1]);
            state = ggml_reshape_4d(ctx, state, head_size, head_size, H_v, n_seqs);
        } else if (n_slots > 0) {
            ggml_tensor * state_cache = ggml_new_tensor_2d(ctx, type, D, n_slots);
            ggml_tensor * s_copy      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(state_cache, "state_cache");
            ggml_set_name(s_copy,      "s_copy");
            ggml_tensor * states_all  = ggml_get_rows(ctx, state_cache, s_copy);
            ggml_tensor * states_view = ggml_view_2d(ctx, states_all, D, n_seqs, states_all->nb[1], 0);
            state = ggml_reshape_4d(ctx, states_view, head_size, head_size, H_v, n_seqs);
        } else {
            state = ggml_new_tensor_4d(ctx, type, head_size, head_size, H_v, n_seqs);
        }
        ggml_set_name(state, "state");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);

        ggml_tensor * gdn_out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        ggml_set_name(gdn_out, "gdn_out");

        // attn scores view (first part of the gdn output)
        ggml_tensor * attn = ggml_view_4d(ctx, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens), 0);
        ggml_set_name(attn, "attn");

        // state tail view [D, n_seqs]
        const int64_t attn_score_elems = S_v * H_v * n_seq_tokens * n_seqs;
        ggml_tensor * src = ggml_view_2d(ctx, gdn_out,
                D, n_seqs,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, attn_score_elems));

        // recurrent cache view [D, n_seqs]
        ggml_tensor * dst = ggml_view_2d(ctx, cache,
                D, n_seqs,
                ggml_row_size(cache->type, D), 0);

        if (permute_state) {
            src = ggml_view_3d(ctx, gdn_out, S_v, H_v, S_v, state->nb[2], state->nb[1], src->view_offs);
        }
        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "gdn_cache_cpy");
        cpy_node = cpy;

        ggml_tensor * attn_out = ggml_dup(ctx, attn);
        ggml_set_name(attn_out, "attn_out");
        ggml_set_output(attn_out);
        attn_out_node = attn_out;

        // read both cpy and attn_out so that cpy immediately follows gdn_out and attn view is live
        ggml_tensor * out = ggml_add(ctx, ggml_sum(ctx, cpy), ggml_sum(ctx, attn_out));
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { cpy_node, attn_out_node }; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        const uint64_t S_v = head_size;
        const uint64_t H_v = head_count;
        const uint64_t T   = n_seq_tokens;
        const uint64_t B   = n_seqs;
        return (4ull*S_v + 2ull*S_v*S_v) * H_v * T * B;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "s_copy") == 0) {
                std::vector<int32_t> ids(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    ids[i] = (int32_t) ((2 + i) % n_slots);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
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

// MUL_MATs on one src1 as consecutive nodes, which a backend can run as one grouped mat-vec
struct test_mul_mat_group : public test_case {
    // weight rows of each MUL_MAT: the odd ones end in a partial block where a block has more than one row
    static constexpr int64_t rows[] = { 96, 33, 64, 64, 160, 7, 256, 65, 96, 33 };

    const std::vector<ggml_type> types; // weight type of each MUL_MAT
    const int64_t     k;
    const int64_t     n;
    const bool        other_src1; // the last MUL_MAT reads another src1
    const bool        view_mid;   // the middle MUL_MAT reads a view of a wider weight, so its row stride differs from the others
    const std::string tail;       // "swiglu": the last two feed a SWIGLU (gate/up fusion), "bias": the last one feeds a bias ADD (bias fusion)
    std::vector<ggml_tensor *> outs;

    test_mul_mat_group(std::vector<ggml_type> types, int64_t k, int64_t n, bool other_src1 = false, bool view_mid = false, std::string tail = "none")
        : types(std::move(types)), k(k), n(n), other_src1(other_src1), view_mid(view_mid), tail(std::move(tail)) {
        GGML_ASSERT(this->types.size() >= 2 && this->types.size() <= std::size(rows));
        GGML_ASSERT(!view_mid || (this->types.size() >= 3 && !other_src1));
    }

    std::string vars() override {
        std::string ts;
        for (size_t i = 0; i < types.size(); ++i) {
            ts += (i > 0 ? "," : "") + std::string(ggml_type_name(types[i]));
        }
        return "types=[" + ts + "]," + VARS_TO_STR5(k, n, other_src1, view_mid, tail);
    }

    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_GROUP"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return outs; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_name(x, "x");

        const size_t nm = types.size();
        ggml_tensor * w_view = nullptr;
        if (view_mid) {
            ggml_tensor * wide = ggml_new_tensor_2d(ctx, types[nm/2], k + ggml_blck_size(types[nm/2]), rows[nm/2]);
            w_view = ggml_view_2d(ctx, wide, k, rows[nm/2], wide->nb[1], 0);
            // the VIEW node goes first so that the MUL_MATs stay consecutive nodes
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, w_view);
            }
        }
        outs.clear();
        for (size_t i = 0; i < nm; ++i) {
            ggml_tensor * src1 = other_src1 && i == nm - 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n) : x;
            ggml_tensor * w    = w_view && i == nm/2 ? w_view : ggml_new_tensor_2d(ctx, types[i], k, rows[i]);
            outs.push_back(ggml_mul_mat(ctx, w, src1));
            // expanded one at a time so that the MUL_MATs are consecutive nodes
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, outs.back());
            }
        }

        if (tail == "swiglu") {
            ggml_tensor * out = ggml_swiglu_split(ctx, outs[nm - 2], outs[nm - 1]);
            outs.resize(nm - 2);
            outs.push_back(out);
        } else if (tail == "bias") {
            outs.back() = ggml_add(ctx, outs.back(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows[nm - 1], n));
        }
        return outs.back();
    }
};

// top_k over rows like log-probabilities: distinct negative values, fewer
// than k +inf (none for k = 1, so the expected indices are unique) and many
// -inf (masked tokens)
struct test_top_k_inf : public test_top_k {
    // lives in fusion.cpp, unlike its base test
    test_group group(ggml_tensor *) override { return TEST_GROUP_FUSION; }

    test_top_k_inf(std::array<int64_t, 4> ne, int k)
        : test_top_k(GGML_TYPE_F32, ne, k, false) {}

    std::string vars() override {
        return test_top_k::vars() + ",inf=1";
    }

    // compare only the output: the input holds infinities, which err() would
    // read as indices
    bool run_whole_graph() override { return true; }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = -1.0f - i;
                }
                std::shuffle(data.begin(), data.end(), rng);
                const int n_pinf = k / 2;
                for (int i = 0; i < t->ne[0]; i++) {
                    if (i < n_pinf) {
                        data[i] = INFINITY;
                    } else if (i % 3 == 0) {
                        data[i] = -INFINITY;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

// MoE router pattern: MUL_MAT[prec=F32] -> SOFT_MAX -> ARGSORT -> VIEW
struct test_moe_router_prec_f32 : public test_case {
    const int64_t k_dim;
    const int64_t n_exp;
    const int64_t n_tok;
    const int64_t top_k;

    test_moe_router_prec_f32(int64_t k_dim = 128, int64_t n_exp = 64, int64_t n_tok = 4, int64_t top_k = 8)
        : k_dim(k_dim), n_exp(n_exp), n_tok(n_tok), top_k(top_k) {}

    std::string vars() override {
        return VARS_TO_STR4(k_dim, n_exp, n_tok, top_k);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ARGSORT";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_exp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_tok);
        ggml_set_name(w, "gate_inp_w");
        ggml_set_name(x, "ffn_norm");

        ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
        ggml_prec_set_acc(logits, GGML_PREC_F32);
        ggml_set_name(logits, "router_logits");

        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ggml_set_name(probs, "router_probs");

        ggml_tensor * sorted = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
        ggml_set_name(sorted, "router_sorted");

        ggml_tensor * top = ggml_view_2d(ctx, sorted, top_k, n_tok, sorted->nb[1], 0);
        ggml_tensor * out = ggml_cont(ctx, top);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "gate_inp_w") == 0) {
                std::vector<float> data(k_dim * n_exp, 0.0f);
                for (int64_t r = 0; r < n_exp; ++r) {
                    data[r * k_dim + (r % k_dim)] = 1.0f + 0.03125f * (float) (r + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "ffn_norm") == 0) {
                std::vector<float> data(k_dim * n_tok);
                for (int64_t tok = 0; tok < n_tok; ++tok) {
                    for (int64_t c = 0; c < k_dim; ++c) {
                        data[tok * k_dim + c] = 1.0f + 0.015625f * (float) ((c + tok * 7) % k_dim);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t);
            }
        }
    }
};

// Two-block pre-norm FFN residual chain: rms_norm -> mul -> mul_mat -> silu -> mul_mat -> add
struct test_ffn_residual_fusion : public test_case {
    const ggml_type wtype;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tok;

    test_ffn_residual_fusion(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 128, int64_t n_ff = 256, int64_t n_tok = 4)
        : wtype(wtype), n_embd(n_embd), n_ff(n_ff), n_tok(n_tok) {}

    std::string vars() override {
        return VARS_TO_STR4(wtype, n_embd, n_ff, n_tok);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * nw0  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu0  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_ff);
        ggml_tensor * wd0  = ggml_new_tensor_2d(ctx, wtype, n_ff, n_embd);
        ggml_tensor * nw1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu1  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);

        ggml_tensor * cur0 = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f), nw0);
        cur0 = ggml_silu(ctx, ggml_mul_mat(ctx, wu0, cur0));
        cur0 = ggml_mul_mat(ctx, wd0, cur0);
        ggml_tensor * res0 = ggml_add(ctx, cur0, inpL);

        ggml_tensor * cur1 = ggml_mul(ctx, ggml_rms_norm(ctx, res0, 1e-5f), nw1);
        cur1 = ggml_mul_mat(ctx, wu1, cur1);
        ggml_tensor * out = ggml_add(ctx, cur1, res0);
        ggml_set_name(out, "out");
        return out;
    }
};

// qwen4exp QSA indexer top-k fusion: expand per-block scores to cells, add the f16 mask, top-k.
struct test_topk_qsa : public test_case {
    const int64_t n_blocks;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const int     width;
    ggml_tensor * out {};

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_QSA";
    }

    std::string vars() override {
        return VARS_TO_STR6(n_blocks, n_kv, n_tps, n_stream, width, tied);
    }

    const bool tied;
    test_topk_qsa(int64_t n_blocks = 512, int64_t n_kv = 2048, int64_t n_tps = 2, int64_t n_stream = 1, int width = 1500, bool tied = false)
        : n_blocks(n_blocks), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream), width(width), tied(tied) {}

    double max_err() override { return 0.0; }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_set_name(score, "score");
        ggml_tensor * cell_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_name(cell_blk, "cell_blk");
        ggml_tensor * kq_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv, n_tps, n_stream);
        ggml_set_name(kq_mask, "kq_mask");

        ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
        ggml_tensor * e = ggml_get_rows(ctx, a, cell_blk);
        e = ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3));
        ggml_tensor * m = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        e = ggml_add(ctx, e, ggml_reshape_3d(ctx, m, n_kv, n_tps, n_stream));
        out = ggml_top_k(ctx, e, width);
        ggml_set_name(out, "out");
        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { out }; }

    // distinct mask ramp + small scores keep every cell value unique, so no top-k ties
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) { data[i] = tied ? (int32_t) ((i % n_kv) * n_blocks / n_kv) : rand() % n_blocks; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    for (int64_t i = 0; i < n_kv; i++) {
                        data[r * n_kv + i] = ggml_fp32_to_fp16(tied ? 0.0f : (float) i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t, 0.0f, 0.5f);
            }
        }
    }

    // top-k output order is unspecified; compare as a set of indices
    double err(const float * a, const float * b, size_t n) override {
        std::vector<int32_t> ia(n), ib(n);
        double diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            ia[i] = (int32_t) a[i];
            ib[i] = (int32_t) b[i];
            diff += std::fabs(a[i] - ia[i]) + std::fabs(b[i] - ib[i]);
        }
        return diff + jdst(ia.data(), ib.data(), n);
    }
};

enum MoeGatingFunc {
    GATING_FUNC_SOFTMAX,
    GATING_FUNC_SIGMOID,
    GATING_FUNC_SOFTMAX_WEIGHT,
    GATING_FUNC_SQRT_SOFTPLUS,
};

struct test_topk_moe : public test_case {
    const std::array<int64_t, 4> ne;
    const int n_expert_used;
    const bool with_norm;
    const bool bias_probs;
    const MoeGatingFunc gating_func;
    const float scale_w;
    const int n_expert_groups;
    ggml_tensor * logits {};
    ggml_tensor * exp_probs_b {};
    const bool norm_bias;
    ggml_tensor * weights {};
    ggml_tensor * selected_experts {};

    test_topk_moe(std::array<int64_t, 4> ne              = { 10, 5, 1, 1 },
                  int                    n_expert_used   = 1,
                  bool                   with_norm       = false,
                  bool                   bias_probs      = false,
                  MoeGatingFunc          gating_func     = GATING_FUNC_SOFTMAX,
                  float                  scale_w         = 0.0f,
                  int                    n_expert_groups = 1,
                  bool                   norm_bias       = false) :
        ne(ne),
        n_expert_used(n_expert_used),
        with_norm(with_norm),
        bias_probs(bias_probs),
        gating_func(gating_func),
        scale_w(scale_w),
        n_expert_groups(n_expert_groups),
        norm_bias(norm_bias) {
        GGML_ASSERT(n_expert_used <= ne[0]);
        GGML_ASSERT(ne[0] % n_expert_groups == 0);
        GGML_ASSERT(n_expert_used <= ne[0] / n_expert_groups);
        GGML_ASSERT(!norm_bias || with_norm);
    }

    std::string vars() override { return VARS_TO_STR8(ne, n_expert_used, with_norm, norm_bias, bias_probs, gating_func, scale_w, n_expert_groups); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }

    // the selection scores (probs plus bias) of a row are a random permutation of a grid, and the experts of
    // the n_group_used best groups move up by half a step, so every expert and group decision is one step
    // apart; the logits are the inverse of the gating function at these scores
    void initialize_tensors(ggml_context * ctx) override {
        const int  n_expert        = ne[0];
        const int  n_exp_per_group = n_expert / n_expert_groups;
        const int  n_group_used    = n_expert_groups / 2;
        const bool softmax         = gating_func == GATING_FUNC_SOFTMAX;

        // softmax probs sum to one, so its grid step and bias scale with 1/n_expert
        const double step = softmax ? 1.0 / ((double) n_expert * n_expert) : 0.5 / n_expert;
        const double bmax = softmax ? 0.125 / n_expert : 0.2;

        std::default_random_engine             rng(std::random_device{}());
        std::uniform_real_distribution<double> dist(-bmax, bmax);

        std::vector<float> bias(n_expert, 0.0f);
        if (exp_probs_b) {
            for (float & v : bias) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(exp_probs_b, bias.data(), 0, ggml_nbytes(exp_probs_b));
        }

        std::vector<int> perm(n_expert);
        for (int i = 0; i < n_expert; ++i) {
            perm[i] = i;
        }

        std::vector<double> rank(n_expert);
        std::vector<int>    score(n_expert_groups);
        std::vector<int>    order(n_expert_groups);
        std::vector<float>  x(ggml_nelements(logits));
        for (int64_t r = 0; r < ggml_nrows(logits); ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int i = 0; i < n_expert; ++i) {
                rank[i] = perm[i];
            }

            if (n_expert_groups > 1) {
                for (int g = 0; g < n_expert_groups; ++g) {
                    const int * grp = perm.data() + g*n_exp_per_group;
                    int         r0  = -1;
                    int         r1  = -1;
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        if (grp[i] > r0) {
                            r1 = r0;
                            r0 = grp[i];
                        } else if (grp[i] > r1) {
                            r1 = grp[i];
                        }
                    }
                    score[g] = r0 + r1;
                    order[g] = g;
                }
                std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                for (int k = 0; k < n_group_used; ++k) {
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        rank[order[k]*n_exp_per_group + i] += 0.5;
                    }
                }
            }

            // probs = scores - bias, with softmax probs shifted to sum to one
            double c = 0.25;
            if (softmax) {
                double sum = 0.0;
                for (int i = 0; i < n_expert; ++i) {
                    sum += rank[i]*step - bias[i];
                }
                c = (1.0 - sum) / n_expert;
            }

            float * row = x.data() + r*n_expert;
            for (int i = 0; i < n_expert; ++i) {
                const double p = c + rank[i]*step - bias[i];
                row[i] = gating_func == GATING_FUNC_SOFTMAX       ? std::log(p) :
                         gating_func == GATING_FUNC_SIGMOID       ? std::log(p / (1.0 - p)) :
                         gating_func == GATING_FUNC_SQRT_SOFTPLUS ? std::log(std::expm1(p*p)) :
                                                                    p;
            }
        }
        ggml_backend_tensor_set(logits, x.data(), 0, ggml_nbytes(logits));

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const ggml_tensor * src = t->view_src ? t->view_src : t;
            if (src != logits && src != exp_probs_b) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_expert = ne[0];
        const int n_tokens = ne[1];
        const int n_exp_per_group = n_expert / n_expert_groups;
        const int n_group_used = n_expert_groups / 2;

        logits      = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        exp_probs_b = nullptr;
        ggml_tensor * probs            =
            (gating_func == GATING_FUNC_SOFTMAX) ? ggml_soft_max(ctx, logits) :
            (gating_func == GATING_FUNC_SIGMOID) ? ggml_sigmoid(ctx, logits) :
            (gating_func == GATING_FUNC_SQRT_SOFTPLUS) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
        ggml_set_name(probs, "probs");

        ggml_tensor * selection_probs = probs;
        if (bias_probs) {
            exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(exp_probs_b, "exp_probs_b");
            selection_probs = ggml_add(ctx, probs, exp_probs_b);
            ggml_set_name(selection_probs, "selection_probs");
        }

        if (n_expert_groups > 1) {
            ggml_tensor * selection_groups = ggml_reshape_3d(ctx, selection_probs, n_exp_per_group, n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

            ggml_tensor * group_scores = ggml_argsort_top_k(ctx, selection_groups, 2); // [2, n_expert_groups, n_tokens]
            group_scores = ggml_get_rows(ctx, ggml_reshape_4d(ctx, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

            group_scores = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
            group_scores = ggml_reshape_2d(ctx, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

            ggml_tensor * expert_groups = ggml_argsort_top_k(ctx, group_scores, n_group_used); // [n_group_used, n_tokens]
            ggml_set_name(expert_groups, "ffn_moe_group_topk");

            selection_probs = ggml_get_rows(ctx, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
            selection_probs = ggml_set_rows(ctx, ggml_fill(ctx, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
            selection_probs = ggml_reshape_2d(ctx, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
            ggml_set_name(selection_probs, "ffn_moe_probs_masked");
        }

        selected_experts = ggml_argsort_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        ggml_set_name(selected_experts, "selected_experts");

        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
        ggml_set_name(weights, "weights");

        if (gating_func == GATING_FUNC_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx, weights);  // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (with_norm) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
            ggml_set_name(weights_sum, "weights_sum");

            if (norm_bias) {
                weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0f, 1e-20f);
            } else {
                weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
            }
            weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (scale_w) {
            weights = ggml_scale(ctx, weights, scale_w);
        }

        ggml_set_name(weights, "weights");
        return weights;
    }
    // Verify two outputs
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { selected_experts, weights }; }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(n);
        std::vector<float> b2(n);
        for (size_t i = 0; i < n; ++i) {
            a2[i] = a[i];
            b2[i] = b[i];
        }
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

struct test_moe_reduce : public test_case {
    const int64_t n_embd;
    const int64_t n_expert_used;
    const int64_t n_tokens;
    const bool unaligned_experts;
    const bool with_expert_scale;
    const bool interleaved_views_adds;
    const ggml_type type; // type of the experts (the MUL_MAT_ID result)

    test_moe_reduce(
            int64_t n_embd, int64_t n_expert_used, int64_t n_tokens,
            bool unaligned_experts = false, bool with_expert_scale = false, bool interleaved_views_adds = false,
            ggml_type type = GGML_TYPE_F32) :
        n_embd(n_embd), n_expert_used(n_expert_used), n_tokens(n_tokens),
        unaligned_experts(unaligned_experts), with_expert_scale(with_expert_scale),
        interleaved_views_adds(interleaved_views_adds), type(type) {}

    std::string vars() override {
        std::string s = VARS_TO_STR6(n_embd, n_expert_used, n_tokens, unaligned_experts, with_expert_scale, interleaved_views_adds);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_REDUCE";
    }

    double max_nmse_err() override {
        // BF16: the fused CUDA kernel rounds the F32 sum once, the CPU rounds every product and partial sum
        return type == GGML_TYPE_BF16 ? 1e-4 : test_case::max_nmse_err();
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * experts;
        if (unaligned_experts) {
            const size_t ts = ggml_type_size(type);
            ggml_tensor * storage = ggml_new_tensor_1d(
                ctx, type, n_embd * n_expert_used * n_tokens + 1);
            ggml_set_name(storage, "experts_storage");
            experts = ggml_view_3d(ctx, storage, n_embd, n_expert_used, n_tokens,
                n_embd * ts, n_embd * n_expert_used * ts, ts);
        } else {
            experts = ggml_new_tensor_3d(ctx, type, n_embd, n_expert_used, n_tokens);
        }
        ggml_set_name(experts, "experts");
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
        ggml_set_name(weights, "weights");

        ggml_tensor * scaled = experts;
        if (with_expert_scale) {
            ggml_tensor * expert_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
            ggml_set_name(expert_scale, "expert_scale");
            scaled = ggml_mul(ctx, experts, expert_scale);
            ggml_set_name(scaled, "scaled_experts");
        }

        ggml_tensor * weighted = ggml_mul(ctx, scaled, weights);
        ggml_set_name(weighted, "weighted_experts");

        std::vector<ggml_tensor *> views(n_expert_used);
        for (int64_t expert = 0; expert < n_expert_used; ++expert) {
            views[expert] = ggml_view_2d(
                ctx, weighted, n_embd, n_tokens, weighted->nb[2], expert * weighted->nb[1]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[expert]);
            }
        }

        ggml_tensor * out = views[0];
        for (int64_t expert = 1; expert < n_expert_used; ++expert) {
            out = ggml_add(ctx, out, views[expert]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_set_name(out, "moe_reduce");
        return out;
    }
};

// Weight scale modes: 0 = none unless required, 1 = scalar, 2 = per expert (per row for dense), 3 = per row and expert.
static ggml_tensor * moe_mul_mat(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids, int scale) {
    if (scale == 0 && ggml_needs_scale(w->type)) {
        scale = 1;
    }
    ggml_tensor * scale_w = nullptr;
    ggml_tensor * scale_a = nullptr;
    if (scale == 1) {
        scale_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    } else if (scale == 2) {
        scale_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ids ? w->ne[2] : w->ne[1]);
    } else if (scale == 3) {
        scale_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[1], w->ne[2]);
    }
    if (scale_w) {
        scale_a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    }
    return ids ? ggml_mul_mat_id_ext(ctx, w, x, ids, scale_w, scale_a) : ggml_mul_mat_ext(ctx, w, x, scale_w, scale_a);
}

// The MoE down projection and expert sum as llama-graph builds them.
struct test_moe_down_sum : public test_case {
    const ggml_type type;
    const int n_mats, n_used;
    const int64_t m, k;
    const int bias;     // per-expert biases (ADD_ID) before the routing weights, as in gpt-oss: 1 a bias tensor, 2 the projection itself
    const int64_t n;    // tokens
    const int scale;    // weight scales, see moe_mul_mat
    const int w_layout; // the routing weights: 0 is [1, n_used, n], 1 is [2, n_used/2, n] (broadcast), 2 is a view at byte offset 4
    const ggml_type type_b;   // type of the input
    const ggml_type type_dst; // type of the projection and the sum

    std::string vars() override {
        std::string s = VARS_TO_STR9(type, n_mats, n_used, m, k, bias, n, scale, w_layout);
        if (type_b != GGML_TYPE_F32 || type_dst != GGML_TYPE_F32) {
            s += "," + VARS_TO_STR2(type_b, type_dst);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_DOWN_SUM";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_moe_down_sum(ggml_type type = GGML_TYPE_Q4_K, int n_mats = 32, int n_used = 8, int64_t m = 256, int64_t k = 512,
                      int bias = 0, int64_t n = 1, int scale = 0, int w_layout = 0,
                      ggml_type type_b = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32)
        : type(type), n_mats(n_mats), n_used(n_used), m(m), k(k), bias(bias), n(n), scale(scale), w_layout(w_layout),
          type_b(type_b), type_dst(type_dst) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, type, k, m, n_mats);
        ggml_tensor * act = ggml_new_tensor_3d(ctx, type_b, k, n_used, n);
        // Match the top-k ID view, with n_used slots per token and an n_mats row stride.
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        if (n_mats != n_used) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
        }
        ggml_tensor * w = nullptr;
        if (w_layout == 1) {
            w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, n_used / 2, n);
        } else if (w_layout == 2) {
            ggml_tensor * w_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_used * n + 1);
            w = ggml_view_3d(ctx, w_all, 1, n_used, n, sizeof(float), n_used * sizeof(float), sizeof(float));
        } else {
            w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n);
        }
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * mm = moe_mul_mat(ctx, a, act, ids, scale);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (bias) {
            GGML_ASSERT(bias == 1 || (n_used == n_mats && n == 1));
            mm = ggml_add_id(ctx, mm, bias == 2 ? mm : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats), ids);
        }
        ggml_tensor * experts = ggml_mul(ctx, mm, w);
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, experts, m, n, experts->nb[2], e * experts->nb[1]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[e]);
            }
        }
        ggml_tensor * out = views[0];
        for (int e = 1; e < n_used; ++e) {
            out = ggml_add(ctx, out, views[e]);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats);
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
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const mul_mat_add_mode mode;
    const ggml_type type_dst; // type of the mat-mul results
    const ggml_type type_res; // type of the residual
    const int64_t k_v; // row size of a in memory, a is a strided view if this is not 0

    test_mul_mat_add(ggml_type type_a, int64_t m, int64_t n, int64_t k, mul_mat_add_mode mode = MUL_MAT_ADD_MM_RES,
            ggml_type type_dst = GGML_TYPE_F32, ggml_type type_res = GGML_TYPE_F32, int64_t k_v = 0)
        : type_a(type_a), m(m), n(n), k(k), mode(mode), type_dst(type_dst), type_res(type_res), k_v(k_v) {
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
        if (k_v != 0) {
            s += "," + VAR_TO_STR(k_v);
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
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, type_a, k_v ? k_v : k, m);
        if (k_v != 0) {
            a = ggml_view_2d(ctx, a, k, m, a->nb[1], 0);
        }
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
    // With n_head > 1, b has n_head matrices, like the heads in attention, and a has n_head / gqa.
    // per permutes a and b like in test_mul_mat. With k_v > 0, a is a view of the first k columns of
    // rows of k_v columns.
    const int64_t n_head;
    const int64_t gqa;
    const std::array<int64_t, 4> per;
    const int64_t k_v;
    const ggml_type type_dst; // type of the mat-mul result and the ops

    test_mul_mat_epilogue(ggml_type type_a, int64_t m, int64_t n, int64_t k, std::vector<std::string> ops,
                          ggml_type type_operand = GGML_TYPE_F32, bool broadcast = false, int weight_scale = 0,
                          int64_t n_head = 1, int64_t gqa = 1, std::array<int64_t, 4> per = {0, 1, 2, 3}, int64_t k_v = 0,
                          ggml_type type_dst = GGML_TYPE_F32)
        : type_a(type_a), m(m), n(n), k(k), ops(std::move(ops)), type_operand(type_operand), broadcast(broadcast),
          weight_scale(weight_scale), n_head(n_head), gqa(gqa), per(per), k_v(k_v), type_dst(type_dst) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        std::string s = VARS_TO_STR12(type_a, m, n, k, chain, type_operand, broadcast, weight_scale, n_head, gqa, per, k_v);
        return type_dst == GGML_TYPE_F32 ? s : s + "," + VAR_TO_STR(type_dst);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // The same tolerances as MUL_MAT: src1 may be quantized to FP4 on Blackwell, or converted to FP8 on backends
        // with native FP8.
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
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
        // Create a and b with the permuted dimensions, then permute them back to the dimensions given by
        // m, n, k, like test_mul_mat.
        const bool permuted = per != std::array<int64_t, 4>{0, 1, 2, 3};
        GGML_ASSERT(!permuted || k_v == 0); // not handled
        const int64_t ne_a[4] = {k_v != 0 ? k_v : k, m, n_head / gqa, 1};
        const int64_t ne_b[4] = {k,                  n, n_head,       1};
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
        if (permuted) {
            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
        }
        if (k_v != 0) {
            a = ggml_view_3d(ctx, a, k, m, n_head / gqa, a->nb[1], a->nb[2], 0);
        }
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
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * x = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);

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
            if (op == "permute_cont") {
                // [m, n, n_head] -> [m, n_head, n], like the attention output
                x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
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
                ggml_tensor * o = ggml_new_tensor(ctx, x->type, GGML_MAX_DIMS, x->ne);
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
            else if (op == "rsub") { x = ggml_sub(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), x->type), x); }
            else if (op == "rdiv") { x = ggml_div(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), x->type), x); }
            else { GGML_ABORT("unknown op %s", op.c_str()); }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// An OUT_PROD followed by elementwise ops a backend may fuse into it, as in the depth mix of Inkling 2:
// [n, Q, T] = states [n, k, T] times the transposed scores [k, Q, T]. With query, the ops follow a strided
// view of one query's output instead. Each entry of ops is scale, tanh, or mul or add with a new operand.
struct test_out_prod_epilogue : public test_case {
    const bool query;
    const std::vector<std::string> ops;

    test_out_prod_epilogue(bool query, std::vector<std::string> ops)
        : query(query), ops(std::move(ops)) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        return VARS_TO_STR2(query, chain);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "OUT_PROD_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n = 64, k = 6, Q = 3, T = 5;
        ggml_tensor * states = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, k, T);
        ggml_tensor * scores = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, Q, T);
        ggml_tensor * x = ggml_out_prod(ctx, states, ggml_transpose(ctx, scores));
        if (query) {
            x = ggml_view_2d(ctx, x, n, T, x->nb[2], x->nb[1]);
        }

        for (const std::string & op : ops) {
            if (op == "scale") {
                x = ggml_scale(ctx, x, 0.5f);
            } else if (op == "tanh") {
                x = ggml_tanh(ctx, x);
            } else {
                ggml_tensor * o = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, x->ne);
                ggml_set_name(o, "operand");
                x = op == "mul" ? ggml_mul(ctx, x, o) : ggml_add(ctx, x, o);
            }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// Mat-vecs whose result is split into parts (slices, permutations) that are processed and stored
// separately, as when a fused projection is split up afterwards. A backend may fuse each part's ops
// into the mat-vec.
struct test_mul_mat_branches : public test_case {
    const ggml_type type_a;
    const int64_t n;
    const std::string pattern;
    const ggml_type type_dst;
    std::vector<ggml_tensor *> outputs;

    test_mul_mat_branches(ggml_type type_a, int64_t n, std::string pattern, ggml_type type_dst = GGML_TYPE_F32)
        : type_a(type_a), n(n), pattern(std::move(pattern)), type_dst(type_dst) {}

    std::string vars() override {
        std::string s = VARS_TO_STR3(type_a, n, pattern);
        return type_dst == GGML_TYPE_F32 ? s : s + "," + VAR_TO_STR(type_dst);
    }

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
            ggml_set_compute_type(ctx, type_dst);
            ggml_tensor * x = ggml_mul_mat(ctx, a, b);
            ggml_set_compute_type(ctx, GGML_TYPE_F32);
            return output(ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), "out");
        }
        const int64_t m = 160;
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * x = ggml_mul_mat(ctx, a, b);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        const size_t f = ggml_type_size(x->type);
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
            // copied into a strided view of a bigger tensor of another type, like a cache
            const ggml_type type_cache = type_dst == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16;
            ggml_tensor * cache = ggml_new_tensor_2d(ctx, type_cache, 2 * m, n + 1);
            ggml_tensor * view  = ggml_view_2d(ctx, cache, m, n, cache->nb[1], m * ggml_type_size(type_cache));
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
            ggml_tensor * state = ggml_new_tensor_2d(ctx, x->type, 3, 128);
            ggml_tensor * xbc   = ggml_transpose(ctx, ggml_view_2d(ctx, x, 128, n, x->nb[1], 0));
            return output(ggml_concat(ctx, state, xbc, 0), "out");
        }
        if (pattern == "concat_rows") {
            // x first, then the other rows; x is the bigger part, so some threads copy nothing
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, x->type, m, 2);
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

// Graphs where fusing nodes would be wrong or tricky, mostly because outputs share memory with inputs
// or with each other. A backend must give the same result as without fusion, or not fuse.
struct test_epilogue_alias : public test_case {
    const std::string mode;
    std::vector<ggml_tensor *> outputs;

    test_epilogue_alias(std::string mode) : mode(std::move(mode)) {}

    std::string vars() override { return VARS_TO_STR1(mode); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "EPILOGUE_ALIAS";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        outputs.clear();
        ggml_tensor * out = nullptr;
        if (mode == "scatter") {
            // set_rows(b, relu(a) * b, reversed rows) writes rows of b that other threads still read.
            // With many long rows, the threads that write the last rows run before the ones that read
            // them, so the race shows.
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 64);
            ggml_set_name(ids, "ids");
            out = ggml_set_rows(ctx, b, ggml_mul(ctx, ggml_relu(ctx, a), b), ids);
        } else if (mode == "double_store") {
            // two copies into the same tensor; the second copy's values must remain
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * c = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, x->nb[1]), d);
            out = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, 0), c);
        } else if (mode == "empty_concat") {
            // an empty anchor
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 0, 4);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "reshape_rms") {
            // add, reshape to one row, rms_norm: the add's rows differ from the norm's row
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * x = ggml_scale(ctx, ggml_reshape_1d(ctx, ggml_add(ctx, a, b), 512 * 1024), 0.5f);
            out = ggml_rms_norm(ctx, x, 1e-6f);
        } else if (mode == "concat_rms") {
            // add, concat, rms_norm: the concat makes the norm's row longer than the add's
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            out = ggml_rms_norm(ctx, ggml_concat(ctx, ggml_add(ctx, a, b), c, 0), 1e-6f);
        } else if (mode == "inplace_branch") {
            // one branch scales x in place, and another branch then reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_scale(ctx, x, 3.0f);
        } else if (mode == "partial_inplace") {
            // The view covers only the first half, but the read through a needs the whole in-place result.
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * x = ggml_relu_inplace(ctx, a);
            ggml_tensor * v = ggml_view_1d(ctx, x, 512, 0);
            if (gf) {
                ggml_build_forward_expand(gf, ggml_scale(ctx, v, 2.0f));
                ggml_build_forward_expand(gf, ggml_sum_rows(ctx, v));
            }
            out = ggml_dup(ctx, a);
        } else if (mode == "inplace_reader") {
            // a branch scales x in place, and a later node reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_sum_rows(ctx, x);
        } else if (mode == "empty_concat_operand") {
            // a concat whose other part is empty (only Vulkan validation shows a wrong binding)
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 0);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "empty_view_concat") {
            // an empty view of the anchor's value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            out = ggml_concat(ctx, ggml_view_1d(ctx, x, 0, 0), b, 0);
        } else if (mode == "matvec_cpy_misaligned" || mode == "matvec_id_cpy_misaligned") {
            // a mat-vec's result copied to a view at an unaligned byte offset
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 1);
            ggml_tensor * x = nullptr;
            if (mode == "matvec_cpy_misaligned") {
                x = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64), b);
            } else {
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
                ggml_set_name(ids, "ids");
                x = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4), b, ids);
                ggml_set_name(x->src[0], "copy_weights");
                ggml_set_name(b, "copy_input");
            }
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 65);
            out = ggml_cpy(ctx, x, ggml_view_1d(ctx, d, 64, sizeof(float)));
        } else if (mode == "rope_ff_alias") {
            // rope's result copied over its own frequency factors, which every row reads. With many
            // rows, some threads read them after others have overwritten them, so the race shows.
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 64, 64);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
            ggml_tensor * ff  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128 * 64 * 64);
            ggml_set_name(pos, "pos");
            ggml_set_name(ff, "ff");
            ggml_tensor * r = ggml_rope_ext(ctx, x, pos, ff, 128, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_cpy(ctx, r, ff);
        } else if (mode == "branch_store_operand") {
            // in graph order, y reads b before the copy overwrites it; the copy's branch is found first
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * v = ggml_scale(ctx, x, 2.0f);
            ggml_build_forward_expand(gf, v);
            ggml_tensor * y = ggml_mul(ctx, x, b);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_cpy(ctx, v, b);
        } else if (mode == "permuted_view") {
            // An in-place add into a permuted tensor ends the trunk, so a view of the result's memory
            // isn't a range of the trunk's elements. The view has a reader outside the fusion.
            ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * x = ggml_add_inplace(ctx, ggml_permute(ctx, t, 0, 2, 1, 3), ggml_add(ctx, a, b));
            ggml_tensor * v = ggml_view_1d(ctx, x, 1024, 0);
            out = ggml_scale(ctx, v, 2.0f);
            ggml_build_forward_expand(gf, out);
            ggml_tensor * y = ggml_sum_rows(ctx, v);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
        }
        ggml_set_name(out, "out");
        outputs.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue; // e.g. a copy's result: initializing it would overwrite the tensor it views
            }
            if (t->type == GGML_TYPE_I64) {
                std::vector<int64_t> ids(t->ne[0]);
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    ids[i] = t->ne[0] - 1 - i;
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_I32) {
                // an expert id, or a position
                std::vector<int32_t> v(ggml_nelements(t), strcmp(t->name, "pos") == 0 ? 3 : 1);
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "copy_weights") == 0 || strcmp(t->name, "copy_input") == 0) {
                // The input selects column zero. Each weight row produces its exact 1-based row number.
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                    data[row * t->ne[0]] = float(row + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "ff") == 0) {
                init_tensor_uniform(t, 1.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_mul_mat_fusion : public test_case {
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

    enum gate_up_variant { NORMAL, GATE_OUTPUT, MERGED_GATE_READER, GATE_ONLY, MERGED_GATE_ONLY, GATE_AS_SCALE, ZERO_EXPERT_STRIDE };
    struct gate_up_options {
        int experts, used;
        bool bias = false;
        int scale = 0;
        gate_up_variant variant = NORMAL;
        ggml_type type_b = GGML_TYPE_F32;
        ggml_type type_dst = GGML_TYPE_F32;
    };
    bool gate_up_only = false;
    int scale = 0;
    gate_up_variant variant = NORMAL;
    std::vector<ggml_tensor *> verify;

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

    test_mul_mat_fusion(ggml_type type, ggml_glu_op op, int64_t tokens, int64_t rows, int64_t k, gate_up_options opts)
        : test_mul_mat_fusion(type, op, tokens, rows, k, opts.experts > 0, opts.experts, opts.used, opts.experts > 0,
                              opts.bias, true, false, {1, 1}, false, opts.type_b, opts.type_dst) {
        gate_up_only = true;
        scale = opts.scale;
        variant = opts.variant;
    }

    std::string vars() override {
        std::string s = VARS_TO_STR14(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims, skip);
        if (type_b != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_b);
        }
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        if (gate_up_only) {
            s += ",gate_up_only=1," + VARS_TO_STR2(scale, variant);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return !gate_up_only && use_id && (with_lane_scale || ggml_needs_scale(type)); }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
                const float limit = gate_up_only ? 7.0f : 10.0f;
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
        ggml_tensor * ids = nullptr;
        ggml_tensor * cur;
        if (use_id) {
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);
            ggml_set_name(ids, "ids");
            if (n_mats != n_used) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }
            cur = ggml_new_tensor_3d(ctx, type_b, k, b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");
        } else {
            cur = ggml_new_tensor_4d(ctx, type_b, k, m, batch_dims[0], batch_dims[1]);
        }

        auto weights = [&](int64_t rows) {
            if (!use_id) {
                return ggml_new_tensor_4d(ctx, type, k, rows, batch_dims[0], batch_dims[1]);
            }
            ggml_tensor * w = ggml_new_tensor_3d(ctx, type, k, rows, n_mats);
            if (variant == ZERO_EXPERT_STRIDE) {
                GGML_ASSERT(n_mats == 1 && n_used == 1);
                w = ggml_view_3d(ctx, w, k, rows, 1, w->nb[1], 0, 0);
            }
            return w;
        };
        auto project = [&](ggml_tensor * w, ggml_tensor * gate_scale = nullptr) {
            ggml_tensor * mm;
            if (gate_scale) {
                mm = ggml_mul_mat_id_ext(ctx, w, cur, ids, gate_scale, nullptr);
            } else if (gate_up_only) {
                mm = moe_mul_mat(ctx, w, cur, ids, scale);
            } else {
                ggml_tensor * sw = nullptr;
                if (with_lane_scale || ggml_needs_scale(type)) {
                    sw = ggml_new_tensor_1d(ids ? ctx_weights : ctx, GGML_TYPE_F32, ids ? n_mats : 1);
                }
                mm = ids ? ggml_mul_mat_id_ext(ctx, w, cur, ids, sw, nullptr) : ggml_mul_mat_ext(ctx, w, cur, sw, nullptr);
            }
            if (with_bias) {
                if (ids) {
                    mm = ggml_add_id(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_mats), ids);
                } else {
                    mm = ggml_add(ctx, mm, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n, 1, batch_dims[0], batch_dims[1]));
                }
            }
            return mm;
        };

        ggml_tensor * gate = nullptr;
        ggml_tensor * up;
        if (variant == MERGED_GATE_READER || variant == MERGED_GATE_ONLY) {
            ggml_tensor * gu = project(weights(2 * n));
            gate = ggml_view_3d(ctx, gu, n, n_used, m, gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(ctx, gu, n, n_used, m, gu->nb[1], gu->nb[2], n * gu->nb[0]);
        } else {
            ggml_tensor * gate_w = with_gate ? weights(n) : nullptr;
            ggml_tensor * up_w = weights(n);
            gate = with_gate ? project(gate_w) : nullptr;
            up = project(up_w, variant == GATE_AS_SCALE ? gate : nullptr);
        }
        ggml_tensor * out = with_gate ? build_gate(ctx, gate, up) : up;
        if (variant == GATE_OUTPUT) {
            ggml_set_output(gate);
            verify = { gate, out };
        } else if (variant == MERGED_GATE_READER) {
            out = ggml_add(ctx, out, ggml_scale(ctx, gate, 0.5f));
        } else if (variant == GATE_ONLY || variant == MERGED_GATE_ONLY) {
            if (mode == MODE_TEST) {
                ggml_build_forward_order(gf, out);
            }
            return gate;
        }
        if (!gate_up_only) {
            if (ids) {
                out = ggml_mul(ctx, out, ggml_new_tensor_3d(ctx, out->type, 1, n_used, m));
            } else {
                out = ggml_add(ctx, out, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n, 1, batch_dims[0], batch_dims[1]));
            }
        }
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats, skip);
            if (variant == ZERO_EXPERT_STRIDE) {
                const int32_t skip_id = -1;
                ggml_backend_tensor_set(ggml_get_tensor(ctx, "ids"), &skip_id, 0, sizeof(skip_id));
            }
        }
    }

    double max_nmse_err() override {
        return gate_up_only ? 5e-4 : 5e-3;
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

// GGML_OP_GROUP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_group_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    int num_groups;
    float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GROUP_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 1, 1, 1},
            int num_groups = 4,
            float eps = 1e-5f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM x N: independent same-shape norms in one graph (strided qkv views or
// contiguous), consuming adds nested so the norms stay adjacent in the graph.
struct test_l2_norm_batch : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const int                    n_norms;
    const float                  eps;
    const bool                   strided;

    std::string vars() override { return VARS_TO_STR5(type, ne, n_norms, eps, strided); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "L2_NORM_BATCH"; }
    bool run_whole_graph() override { return true; }

    test_l2_norm_batch(ggml_type type = GGML_TYPE_F32, std::array<int64_t, 4> ne = { 128, 16, 16, 1 },
                       int n_norms = 4, float eps = 1e-12f, bool strided = true)
        : type(type), ne(ne), n_norms(n_norms), eps(eps), strided(strided) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(n_norms >= 2 && n_norms <= 8);
        ggml_tensor * parent = nullptr;
        if (strided) {
            parent = ggml_new_tensor_4d(ctx, type, ne[0], ne[1] * n_norms, ne[2], ne[3]);  // qkv buffer
        }
        ggml_tensor * norms[8] = {};
        for (int t = 0; t < n_norms; ++t) {
            ggml_tensor * src;
            if (strided) {
                src = ggml_view_4d(ctx, parent, ne[0], ne[1], ne[2], ne[3], parent->nb[1], parent->nb[2],
                                   parent->nb[3], t * ne[1] * parent->nb[1]);
            } else {
                src = ggml_new_tensor(ctx, type, 4, ne.data());
            }
            norms[t] = ggml_l2_norm(ctx, src, eps);
        }
        ggml_tensor * out = norms[n_norms - 1];
        for (int t = n_norms - 2; t >= 0; --t) {
            out = ggml_add(ctx, norms[t], out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

void add_eval_cases_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int64_t nh : { 4, 64 }) {
        for (int64_t nb : { 1, 33 }) {
            for (auto [kv, ns] : { std::pair{65, 1}, std::pair{1000, 4} }) {
                test_cases.emplace_back(new test_lightning_indexer_rows(nh, kv, nb, ns, GGML_TYPE_F16,  true));
                test_cases.emplace_back(new test_lightning_indexer_rows(nh, kv, nb, ns, GGML_TYPE_F16,  false));
                test_cases.emplace_back(new test_lightning_indexer_rows(nh, kv, nb, ns, GGML_TYPE_F32,  false));
                test_cases.emplace_back(new test_lightning_indexer_rows(nh, kv, nb, ns, GGML_TYPE_Q8_0, false));
            }
        }
    }


    // fused relu + sqr (squared ReLU)
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_relu_sqr(type, { 128, 2, 2, 2 }));
        test_cases.emplace_back(new test_relu_sqr(type, { 5, 7, 11, 13 }));
    }

    // fused unary + mul (gated activations that are not expressed as GGML_OP_GLU)
    for (ggml_unary_op op : { GGML_UNARY_OP_GELU, GGML_UNARY_OP_SILU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (bool swap : { false, true }) {
                test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, swap));
            }
            test_cases.emplace_back(new test_unary_mul(op, type, { 5, 7, 11, 13 }));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "pad_unary"));
            // a view only stays out from between the two ops when the unary result is second
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "pad_other"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "halves"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "consumer"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "bcast"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "rep_ne0"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "view_mid"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "gate"));
            // must not fuse
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "strided_dim1"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "reuse"));
        }
    }

    // fused add + unary + mul: the delta-net alpha gate, bias and scale broadcast over dim 0
    for (ggml_unary_op op : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 512, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 5, 7, 11, 13 }));
        // one token: no broadcast left, and the unary result may be either MUL operand
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, true, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "consumer"));
        // must not fuse
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "rep_ne0"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "reuse"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F16, { 32, 7, 1, 1 }));
    }
    // a unary op with no fused kernel must fall back to the three-op chain
    test_cases.emplace_back(new test_add_unary_mul(GGML_UNARY_OP_GELU, GGML_TYPE_F32, { 32, 7, 1, 1 }));

    // fused [SCALE ->] UNARY [-> SCALE] chains
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_EXP,        type, { 256, 16, 1, 1 }, -0.5f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 133,  7, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "pre"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 1.0f,  0.0f, 1.0f, 1e-4f, "post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_QUICK, type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_ERF,   type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SOFTPLUS,   type, { 256, 16, 1, 1 }, 0.69314718f, 0.0f, 1.44269504f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 256, 16, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 32768, 2, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 100032, 8, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
    }
    test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID, GGML_TYPE_F32, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "lower"));

    // SNAKE activation fusion: x + sin(a*x)^2 * inv_b
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_snake_fuse(type, {   5,   7, 1, 1}));   // primes sub-block
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  32, 1, 1}));   // boundary
        test_cases.emplace_back(new test_snake_fuse(type, {1025,  13, 1, 1}));   // large prime, grid-stride
        test_cases.emplace_back(new test_snake_fuse(type, { 128,  16, 1, 1}));   // power-of-two
        test_cases.emplace_back(new test_snake_fuse(type, { 256, 192, 1, 1}));   // BigVGAN-ish
        test_cases.emplace_back(new test_snake_fuse(type, {   3, 65537, 1, 1}));
        // higher-rank shapes: matcher must reject fusion, fallback to naive chain
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 1}));   // ne[2] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 1, 2}));   // ne[3] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 3}));   // ne[2] > 1 and ne[3] > 1
    }
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32, {16776961, 1, 1, 1}));

    // the fused op chains of the Inkling 2 graph
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_situ({1152, 8, n_tokens}, 4.0f, 25.0f));
    }
    test_cases.emplace_back(new test_situ({64, 2, 5}, 2.0f, 10.0f));
    test_cases.emplace_back(new test_situ({1152, 8, 32}, 4.0f, 25.0f, GGML_TYPE_BF16));
    for (bool with_w : { false, true }) {
        for (bool with_f : { false, true }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {128, 24, 1, 1}, {128, 4, 7, 1}, {16, 24, 3, 1}, {1500, 2, 3, 2} }) {
                test_cases.emplace_back(new test_l2_clip(ne, with_w, with_f, ne[0] == 16 ? 8.0f : 22.6f));
            }
        }
    }
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_rel_bias(16, 1024, 1, 24, n_tokens));
    }
    test_cases.emplace_back(new test_rel_bias(16, 33, 0, 3, 2));
    test_cases.emplace_back(new test_rel_bias(4, 7, 4, 63, 8201));     // several column tiles per block and a partial last tile
    test_cases.emplace_back(new test_rel_bias(5, 37, 1, 6, 11));       // K < 16 and a partial last column tile
    test_cases.emplace_back(new test_rel_bias(17, 50, 1, 6, 3));       // K > 16 takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 1));    // a zero row before w takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 0, 1)); // a zero column after the K values of w takes the unfused path, the case checks only the result
    for (int64_t H : { 0, 8 }) {
        for (int64_t n_slots : { 0, 4 }) {
            for (bool res : { false, true }) {
                for (int64_t Ts : { 1, 3, 5, 33 }) {
                    for (int64_t S : { 1, 2 }) {
                        test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, n_slots, res));
                    }
                }
            }
        }
    }
    for (int64_t K : { 2, 3, 8 }) {
        test_cases.emplace_back(new test_short_conv(256, 5, 2, 4, 0, true, K));
        test_cases.emplace_back(new test_short_conv(256, 3, 1, 0, 6, false, K));
    }
    // past read in place from the state cell
    for (int64_t H : { 0, 8 }) {
        for (int64_t Ts : { 1, 3, 33 }) {
            for (int64_t S : { 1, 2 }) {
                test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, 0, true, 4, true));
            }
        }
    }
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
    // the weighted sum as a mul_mat: F32 states and one token, without the REPEAT
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 1, false, 0, 0, GGML_TYPE_F32, GGML_TYPE_F32, true));
    // BF16 stack and cur: a BF16 and an F32 result, Q = 1 and 3, n % 4 != 0
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 5, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 5, 1, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_F32, true));
    test_cases.emplace_back(new test_depth_mix(1001, 4, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(1001, 4, 3, 3, false, 0, 0, GGML_TYPE_BF16, GGML_TYPE_F32, true));
    // BF16 rows of cur that start 4 bytes (scalar path) and 8 bytes (vector path) off a 16 byte boundary
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 2, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 4, GGML_TYPE_BF16, GGML_TYPE_BF16, true));
    for (int64_t T : { 1, 4, 8 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, T));
    }
    test_cases.emplace_back(new test_loop_ctrl(256, 40, 3));
    // n = 257: the last pass of the down kernel and the last block of the up kernel are partial
    test_cases.emplace_back(new test_loop_ctrl(257, 40, 3));
    for (int views : { 1, 2 }) {
        for (int64_t T : { 1, 4 }) {
            test_cases.emplace_back(new test_loop_ctrl(2304, 64, T, views));
        }
        test_cases.emplace_back(new test_loop_ctrl(257, 40, 3, views));
    }
    // dst is cur itself, with msg contiguous or a strided view
    for (int views : { 0, 1 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, 4, views, true));
    }

    for (int64_t n_tokens : { 1, 7, 257 }) {
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(4096, n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, true));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, false, true));
    }
    for (int64_t n_embd : {96, 256}) {
        for (int64_t n_tokens : {1, 64}) {
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, true,  true));
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, false, false));
        }
    }

    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode));
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 3 }, mode));
            }
        }
    }
    test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F32, GGML_TYPE_I32, { 128, 32, 8, 1 }, GGML_ROPE_TYPE_IMROPE));
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode, 128, false, true, GGML_TYPE_BF16));
            }
        }
    }
    // partial rotation
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64));
        }
        test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F16, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64, false, true, GGML_TYPE_BF16));
    }

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, {128, 2, 3, 2}, mode, 128, true, truncate));
            }
        }
    } // view test
    test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {10, 10, 10, 10}, 50.0f));

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 10.f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, 1.5f));
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true, 1.5f));
            // sibling batching: strided (production shape) and contiguous, 2 and 4 wide
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 2, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, false));
        }
    }
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {4, 1, 65536, 1}, 1e-6f, false, false));

    for (uint32_t n : {1, 127, 129, 511, 513, 2816, 4096, 16385}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1));
    }

    // BF16 x with F32 weights, n > 1 because the NMSE of a single BF16 output is too noisy
    // the widths cover every CUDA block size, with and without 4-value loads
    for (uint32_t n : {127, 128, 512, 1024, 2048, 2816, 4096, 8192, 16385}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false, GGML_TYPE_F16, false, true, GGML_TYPE_BF16));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32));
        // BF16 residual added after the norm (post-norm models, e.g. Gemma)
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32, GGML_TYPE_BF16));
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 1, 1, 1}, 1e-6f, false, multi_add, false, false, 0, GGML_TYPE_F32));
        }
    }

    for (ggml_type set_rows_type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 256, 1, 1, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 128, 4, 3, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (int64_t n : {64, 256, 512, 1024}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 4, 3, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type));
            }
        }
        // mrope/imrope that rotates only part of each head (Qwen3.5: 64 of 256), with and without the cache store
        for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (bool set_rows : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, 4, 3, 1}, 1e-6f, false, set_rows, true, mode, true, true,
                                                                   set_rows_type, true, true, GGML_TYPE_F32, 64));
            }
        }
    }
    // BF16 x with the rope: 3 and 5 ops for one token, an F16 cache for more tokens (also with freq factors), M-RoPE with partial rotation, and an F32 cache (not fused)
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_BF16, false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F32,  false, true, GGML_TYPE_BF16));
    // the same cast to F32 (CUDA fuses the cast too), and a cast to F16, which does not fuse
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F16));

    // Qwen3.5/3.6 attention: 256-wide heads, partial rotation (64 dims), q without and k with the KV cache write
    for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n_head : {2, 16}) {
            for (int64_t n_tokens : {1, 5}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64));
                for (ggml_type set_rows_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type, false, true, GGML_TYPE_F32, 64));
                }
            }
        }
    }
    for (bool set_rows : {false, true}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned"));
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "transposed_weight"));

    for (ggml_op reused_op : {GGML_OP_RMS_NORM, GGML_OP_MUL}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({64, 1, 1, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 0, "contiguous", reused_op));
    }
    for (bool mul : {false, true}) {
        for (bool set_rows : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, mul, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned_rope"));
        }
    }

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 1.0f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_COUNT, GGML_TYPE_COUNT, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
        }
    }
    for (uint32_t n : {1, 511, 1025, 8192, 33*512}) {
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false, multi_add));
        }
        test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false));
    }
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 1025, 2, 3, 2 }, 1e-5f, false, true));
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 8192, 1, 1, 1 }, 1e-5f, false, true));
    for (uint32_t n : { 768, 1024, 1280 }) {
        for (bool bias : { false, true }) {
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 257, 1, 1 }, 1e-5f, false, true, bias));
        }
    }

    // decode-shaped residual rows: below, at and above the fused path's limits, odd row counts, batches
    for (int64_t n : { 1020, 1024, 4096, 5120, 8192, 8196, 16384 }) {
        for (int64_t rows : { 1, 3, 4 }) {
            test_cases.emplace_back(new test_add_rms_norm_mul({ n, rows, 1, 1 }, 1e-6f));
        }
        test_cases.emplace_back(new test_add_rms_norm_mul({ n, 2, 3, 1 }, 1e-6f));
    }
    for (uint32_t n : {64, 1025}) {
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, true));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F16, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
    }

    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true, false, 1));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
    // the ADD operand is the BF16 input itself, added in place
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true, 0, GGML_TYPE_F32));
    // dim-1 broadcast weights [ne0, ne1, 1, 1] across [ne0, ne1, ne2, ne3]
    for (bool has_add : { false, true }) {
        for (bool post_mul : { false, true }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 2560, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 5120, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            if (has_add) {
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
            }
        }
    }


    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}, 1e-6f, false, true));

    for (auto multi_add : {false, true}) {
        for (auto set_rows : {false, true}) {
            for (auto broadcast : {false, true}) {
                for (auto rope : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 1, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 5, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                }
            }
        }
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));

    // ne[2] > 65535 exceeds the CUDA gridDim.y limit (#27901)
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, false, false, GGML_ROPE_TYPE_NORMAL));
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, true,  false, GGML_ROPE_TYPE_NEOX));

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n : {64, 128, 256, 1024}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, true, truncate));
                for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, true, true, mode, true, true, type, true, truncate));
                }
            }
        }
        // partial rotation (e.g. Qwen3.5 rotates 64 of 256 or 128 head dims)
        for (int64_t n : {128, 256}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, true,  true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
        }
    }

    // fused ssm_conv + (optional) bias_add + silu. The bias-only graph (no silu) is intentionally
    // not tested since there's no fusion for that pattern in ggml_cuda_can_fuse.
    for (int64_t d_conv : {3, 4, 7, 9}) {
        for (int64_t d_inner : {1024, 1536, 2048}) {
            for (bool fuse_bias : {false, true}) {
                // short token path (n_t <= 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                // long token path (n_t > 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
            }
        }
    }
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, true));
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}, false));
    // inputs that are not aligned to the storage buffer offset alignment
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (bool fuse_bias : {false, true}) {
            test_cases.emplace_back(new test_ssm_conv_bias_silu(type, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, fuse_bias, false, 1));
        }
    }

    for (bool use_silu : {false, true}) {
        for (bool has_state_cpy : {false, true}) {
            for (int64_t n_t : {1, 2, 64, 200}) {
                for (int64_t n_s : {1, 2}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, 4, 256, n_t, n_s, use_silu, has_state_cpy));
                }
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 160, n_t, 1, use_silu, has_state_cpy));
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 144, n_t, 2, use_silu, has_state_cpy));
            }
            for (int64_t d_conv : {3, 5}) {
                for (int64_t n_t : {1, 2, 64}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 256, n_t, 1, use_silu, has_state_cpy));
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 160, n_t, 2, use_silu, has_state_cpy));
                }
            }
        }
    } // d_state=96 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 96, 64, 16, 8, 8, 2, /*K=*/3)); // Mamba-2 rollback overflow
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, /*K=*/3));        // Nemotron-3-Puzzle

    // ssm_scan + cache cpy fusion
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 4)); // n_seq_tokens < K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 8, 1, 3)); // n_seq_tokens > K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  64, 64, 112, 2, 4, 1, 4)); // Zamba2
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  96, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 256, 64,  8, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1)); // K == 1, final state only
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 300, 1, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, true));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 256, 64,  8, 2, 1, 1, 4, true));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  96, 64, 16, 2, 3, 1, 4, true));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 2, 2, 1, true));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, false, 0));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, false, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, true, 0));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, true, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, true, -1, "permuted"));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  96, 64, 16, 2, 3, 1, 4, true, -1, "shifted"));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 2, 1, 2, true, -1, "strided_slots"));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1, true, -1, "strided_elements"));

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_F16}) {
            for (mul_mat_add_mode mode : {MUL_MAT_ADD_MM_RES, MUL_MAT_ADD_RES_MM, MUL_MAT_ADD_ROW, MUL_MAT_ADD_RES_INPLACE, MUL_MAT_ADD_MM_MM}) {
                test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, mode));
            }
            test_cases.emplace_back(new test_mul_mat_add(type_a, 2048, n, 2048, MUL_MAT_ADD_B_INPLACE));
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
    // the same with BF16 results
    for (int64_t n : {1, 3}) {
        for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{
                {"add"}, {"rsub"}, {"scale", "silu"}, {"add", "sigmoid", "mul"}, {"reshape", "add", "softplus", "mul"}, {"swiglu"}, {"b:geglu"}}) {
            for (ggml_type type_operand : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_F16, 96, n, 256, ops, type_operand, false, 0, 1, 1, {0, 1, 2, 3}, 0, GGML_TYPE_BF16));
            }
        }
        for (ggml_type type_a : {GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 1000, n, 1024, {"scale", "silu"}, GGML_TYPE_F32, false, 0, 1, 1, {0, 1, 2, 3}, 0, GGML_TYPE_BF16));
        }
        test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_NVFP4, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_BF16, true, 2, 1, 1, {0, 1, 2, 3}, 0, GGML_TYPE_BF16));
        for (const char * pattern : {"permute", "slices", "heads", "cpy", "multi_use", "inplace", "cpy_transposed", "concat_conv", "concat_rows"}) {
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_Q4_K, n, pattern, GGML_TYPE_BF16));
        }
    }
    // Small-K matmul with contiguous and strided, broadcast inputs.
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 3, 37, 5, {"add", "silu", "mul"}));
        test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 3, 37, 8, {"add", "permute_cont"}, GGML_TYPE_F32, true, 0,
                                                          4, 2, {0, 2, 1, 3}));
    }
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 3, 37, 5, {"scale"}, GGML_TYPE_F32, false, 2));
    }

    // fusable ops after an outer product
    for (bool query : {false, true}) {
        for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{{}, {"scale"}, {"mul", "add"}, {"scale", "tanh", "scale"}}) {
            test_cases.emplace_back(new test_out_prod_epilogue(query, ops));
        }
    }
    // The attention mat-vecs without flash attention: K*Q with K and Q permuted, and V*KQ with V a
    // view of the transposed V cache.
    for (bool permuted : {true, false}) {
        for (auto [n_head, gqa] : std::vector<std::pair<int64_t, int64_t>>{{8, 1}, {8, 4}}) {
            for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{
                    {"add"}, {"add", "add"}, {"scale", "tanh", "scale"}, {"permute_cont"}, {"add", "permute_cont"}}) {
                const std::array<int64_t, 4> per = permuted ? std::array<int64_t, 4>{0, 2, 1, 3} : std::array<int64_t, 4>{0, 1, 2, 3};
                test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_F16, 256, 1, 128, ops, GGML_TYPE_F32, false, 0,
                                                                  n_head, gqa, per, permuted ? 0 : 256));
            }
        }
    }
    for (const char * mode : {"scatter", "double_store", "empty_concat", "reshape_rms", "concat_rms", "inplace_branch",
                              "inplace_reader", "partial_inplace", "empty_view_concat", "matvec_cpy_misaligned", "matvec_id_cpy_misaligned",
                              "rope_ff_alias", "branch_store_operand", "empty_concat_operand",
                              "permuted_view"}) {
        test_cases.emplace_back(new test_epilogue_alias(mode));
    }
    // BF16 mat-vec with short rows and the fused bias written in place (x_bias == dst)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 256, MUL_MAT_ADD_RES_INPLACE));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 1, 2, 3, 4, 8, 9 }) {
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n));
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n, true));
        }
    }

    // MUL_MATs on one src1: all types that groups take, one and two columns
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                            GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL,
                            GGML_TYPE_IQ4_XS }) {
        for (int64_t n : { 1, 2 }) {
            test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, type), 1024, n));
        }
    }
    // 2, 6 and 10 MUL_MATs (10 is more than one group takes), 3 to 8 columns (over 4 run alone)
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K }) {
        for (int nm : { 2, 6, 10 }) {
            test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(nm, type), 1024, 1));
        }
    }
    for (int64_t n = 3; n <= 8; ++n) {
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, n));
    }
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 1024, 4));
    // larger k, kernels depend on the GPU: e.g. a K loop of several iterations, one row per block for Q4_K, two rows per block for Q2_K, a few-row quantized mat-mul instead of the mat-vec at n > 1
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 4096, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 4096, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q2_K), 8192, 1));
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }, 2048, 4));
    // mixed types share the quantized src1, one launch per type; a weight that is a view has a different row stride
    for (int64_t n : { 1, 2 }) {
        test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, 1024, n));
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, n, false, true));
        test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q4_K), 1024, n, false, true));
    }
    // no graph_optimize here: an F16 weight in between leaves no group, a last MUL_MAT on another src1 stays out, n > 8 leaves the mat-vec path
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0 }, 1024, 1));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(2, GGML_TYPE_Q8_0), 1024, 1, true));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, 1, true));
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }, 1024, 9));
    // a gate/up pair (64 rows each) in front of a SWIGLU and a MUL_MAT in front of its bias ADD stay out of the group, only the values are checked
    test_cases.emplace_back(new test_mul_mat_group({ GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K }, 1024, 1,
        false, false, "swiglu"));
    test_cases.emplace_back(new test_mul_mat_group(std::vector<ggml_type>(3, GGML_TYPE_Q8_0), 1024, 1, false, false, "bias"));

    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3, false, true));

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }
    for (int k : {1, 10, 40}) {
        test_cases.emplace_back(new test_top_k_inf({4096, 2, 1, 1}, k));
        test_cases.emplace_back(new test_top_k_inf({248320, 1, 1, 1}, k));
    }

    // qwen4exp QSA indexer top-k fusion (get_rows + f16 mask + top_k)
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  1, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  2, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(256,  2048,  4, 2, 2000));
    test_cases.emplace_back(new test_topk_qsa(64,   256,   2, 1, 200));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 2}));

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
    // Q4_K, Q5_K and IQ4_XS experts with 8-47 tokens per expert: the pipelined MoE kernel on sm_12x, else mul_mat_q.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 48, 384, 768, true, 16, 8, false));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 48, 384, 768, true, 16, 8, false, false, true, false, { 4, 2 }, false, GGML_TYPE_F32, GGML_TYPE_BF16));
    }
    // CUDA MMQ kernel for Q4_K and Q5_K experts: more tiles than SMs, so that a block runs several of them. The kernel needs K >= 512.
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
        for (int64_t k : {256, 512, 768}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 300, 1024, k, true, 16, 4, false));
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 300, 1024, k, true, 16, 4, true, false, true, false, { 4, 2 }, true));
        }
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_GEGLU,  300, 1024, 512, true, 16, 4, false, false, true, false, { 4, 2 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    }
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
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_F16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, type, type, 2048));
    }
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_RES_MM, GGML_TYPE_F32,  GGML_TYPE_BF16));
    // BF16 results of the routed and the shared expert, fused into one MMVQ launch
    test_cases.emplace_back(new test_mul_mat_id_shared(GGML_TYPE_Q4_K, 1, false, GGML_TYPE_BF16));

    for (int64_t n_tok : {1, 4, 16}) {
        test_cases.emplace_back(new test_moe_router_prec_f32(128, 64, n_tok, 8));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q4_0, 128, 256, n_tok));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q8_0, 128, 256, n_tok));
    }

    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID, GATING_FUNC_SOFTMAX_WEIGHT, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (bool bias_probs : {false, true}) {
                for (float scale_w : {0.0f, 2.0f}) {
                    test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({31, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({40, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({71, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({129, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({160, 4, 1, 1}, 160, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4
                    test_cases.emplace_back(new test_topk_moe({288, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w)); // Used by StepFun 3.7
                    test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4.1
                    test_cases.emplace_back(new test_topk_moe({384,  8, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({384, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    // rows at and just past the limit where one block still covers all rows
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 9, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));

                    // grouped experts
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 16));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 32));
                    test_cases.emplace_back(new test_topk_moe({256, 7, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8)); // DeepSeek V3
                    test_cases.emplace_back(new test_topk_moe({128, 5, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 8));
                    test_cases.emplace_back(new test_topk_moe({512, 3, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 4));
                }
            }
        }
    }

    // the sum is adjusted with an additive bias instead of a lower clamp (DeepSeek-V4.1)
    for (bool bias_probs : {false, true}) {
        for (float scale_w : {0.0f, 2.0f}) {
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, true));
        }
    }

    // sigmoid scoring always ranks a selection bias (GLM, DeepSeek-V2/V3.2)
    for (float scale_w : {0.0f, 2.0f}) {
        test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, true, GATING_FUNC_SIGMOID, scale_w, 1, true));
        test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, true, GATING_FUNC_SIGMOID, scale_w, 1, true));
    }

    test_cases.emplace_back(new test_topk_moe({384, 1, 1, 1}, 6, true, true, GATING_FUNC_SQRT_SOFTPLUS, 1.5f, 1, true)); // DeepSeek-V4.1
    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 8, true, true, GATING_FUNC_SIGMOID, 8.0f, 1, true)); // Inkling 2 Mini

    // Cover the supported boundaries, common k = 8 shapes, interleaved views and adds, and k = 16 fallback.
    test_cases.emplace_back(new test_moe_reduce(63,  2, 17));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true));
    test_cases.emplace_back(new test_moe_reduce(63,   12, 33, true,  true, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 15, 40, false, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 16, 32, false, true));
    // BF16 experts (a BF16 MUL_MAT_ID result), with and without the expert scale
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, false, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true,  false, GGML_TYPE_BF16));

    using variant = test_mul_mat_fusion::gate_up_variant;
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::GATE_OUTPUT}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::MERGED_GATE_READER}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::MERGED_GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU_OAI, 1, 64, 512, {16, 4, true,  0, variant::GATE_ONLY}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32,  GGML_GLU_OP_SWIGLU,     1, 64, 512, { 4, 4, false, 3, variant::GATE_AS_SCALE}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32,  GGML_GLU_OP_SWIGLU,     2, 32, 128, { 1, 1, false, 0, variant::ZERO_EXPERT_STRIDE}));
    // This shape exceeds the workgroup count limit on some devices.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F32, GGML_GLU_OP_SWIGLU, 1, 32768, 8, {8, 8}));

    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 0, 1, 0, 1));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 0, 1, 0, 2));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_F32, 4, 4, 64, 512, 2));
    for (ggml_type type : all_types) {
        // Three K-quant blocks exercise the odd block tail in both the routed and dense kernels.
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU,     1, 64, 768, {16, 4}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU,     1, 64, 768, { 0, 1}));
        test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU_OAI, 2, 64, 512, {16, 4, true}));
        test_cases.emplace_back(new test_moe_down_sum(type, 16, 8, 64, 512));
        test_cases.emplace_back(new test_moe_down_sum(type, 16, 6, 64, 768, 1, 2));
        if (ggml_blck_size(type) <= 64) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 64, 448, {16, 4}));
            test_cases.emplace_back(new test_moe_down_sum(type, 16, 6, 64, 1856));
        }
    }
    for (ggml_glu_op glu : {GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK, GGML_GLU_OP_SWIGLU_CLAMP}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, glu, 1, 64, 512, {16, 4}));
    }
    for (int scale : {1, 2, 3}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU_OAI, 1, 64, 512, {16, 4, true, scale}));
        test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 4, 64, 512, 1, 3, scale));
    }
    for (int scale : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU, 1, 64, 1024, {0, 1, false, scale}));
    }
    for (int n : {5, 8}) {
        test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0, 16, 6, 64, 512, 0, n));
    }
    // BF16 activations: BF16 throughout, then gate and up that write F32 for a float down projection, and a down projection that reads F32
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_0, GGML_GLU_OP_SWIGLU,     1, 64, 512, {16, 4, false, 0, variant::NORMAL, GGML_TYPE_BF16, GGML_TYPE_BF16}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU,     1, 64, 768, { 0, 1, false, 0, variant::NORMAL, GGML_TYPE_BF16, GGML_TYPE_BF16}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q6_K, GGML_GLU_OP_SWIGLU,     1, 64, 768, {16, 4, false, 0, variant::NORMAL, GGML_TYPE_BF16, GGML_TYPE_F32}));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_K,  16, 8, 64, 768, 0, 1, 0, 0, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_NVFP4, 16, 6, 64, 512, 0, 2, 3, 0, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_moe_down_sum(GGML_TYPE_Q4_0,  16, 4, 64, 512, 0, 1, 0, 0, GGML_TYPE_F32,  GGML_TYPE_BF16));

    // conv state + store + ssm_conv + silu fusion (including multi-tile prompt lengths > 64)
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024,  1, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(1024,  4, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, true, keep));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 4, 1, true, true));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 32, 2, true, false));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 40, 1, true, false));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 130, 2, true, false));
    for (int64_t Ts : { 1, 2, 8, 32, 40, 130, 512 }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024, Ts, 1, false, false));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 1, 1, false, false));
    test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, false, false));
    // BF16 x: the state is cast to BF16 before the concat; the stored window is exact, so it is also checked alone
    test_cases.emplace_back(new test_ssm_conv_state(1024,  2, 2, false, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_ssm_conv_state(1024,  2, 2, false, false, GGML_TYPE_BF16, true));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 130, 2, false, false, GGML_TYPE_BF16));

    // gdn + its inputs + the stores fusion; with replay and 5 tokens, or without it and 65 tokens, it is not fused
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  2, 3, true,  true,  true));
    test_cases.emplace_back(new test_gdn_prologue(4,  1,  3, 2, true,  false, true));
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  5, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  8, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  3, 2, false, false, true));
    test_cases.emplace_back(new test_gdn_prologue(16, 3, 65, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 2,  4, 1, true,  true,  false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false, GGML_TYPE_BF16));

    // gdn + cache cpy fusion
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 32,   4, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 128, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   8, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   1, 1, false, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,  64, 1, false, 4));
    // state in the cache: in place, or in rows that partly overlap the written ones
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4,  64,  1, 1, false, 0, 0));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 16, 128, 1, 1, false, 0, 0));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4,  128, 3, 2, false, 0, 0));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4,  64,  2, 2, true,  0, 0));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4,  64,  2, 3, false, 0, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 16, 128, 1, 1, false, 0, 0, true));
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // RMS_NORM and fused variants at decode and prefill shapes
    for (int64_t n_tokens : {1, 512}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({4096, n_tokens, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, n_tokens, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, n_tokens, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_NEOX));
    }

    // SNAKE activation fusion at BigVGAN scale (T=7680 = 24 kHz x 320 ms, C=192)
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F16,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_BF16, {7680, 192, 1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }

    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }
    for (int n_tps : {1, 16, 64}) {
        test_cases.emplace_back(new test_topk_qsa(516, 33024, n_tps, 1, 2051, true));
        test_cases.emplace_back(new test_topk_qsa(2064, 132096, n_tps, 1, 2051, true));
    } // generate
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1}, true));  // prefill
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}, true));

    // launch-overhead isolation: single L2_NORM launch vs batched siblings at the GDN
    // production shape (strided qkv views) -- perf-mode only, the eval list has its own
    // 2/4-wide coverage
    for (int n : { 128, 256 }) {
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 2, 1e-12f, true));
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 4, 1e-12f, true));
    }
}

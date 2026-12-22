#include "common.h"

#include <algorithm>
#include <cstring>
#include <random>



// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool non_cont;
    const int64_t off; // a and b start off and 2*off elements into their tensors

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, ne_b, non_cont, off);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1},
            bool non_cont = false, int64_t off = 0)
        : type(type), ne_a(ne_a), ne_b(ne_b), non_cont(non_cont), off(off) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b   = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        if (off) {
            ggml_tensor * a_full = ggml_new_tensor_1d(ctx, type, ggml_nelements(a) + off);
            ggml_tensor * b_full = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(b) + 2 * off);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a->nb[1], a->nb[2], off * a->nb[0]);
            b = ggml_view_2d(ctx, b_full, ne_b[0], ne_b[1], b->nb[1], 2 * off * b->nb[0]);
        }
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        return out;
    }
};

// GGML_OP_SSM_SCAN
// xbc_graph: x, B and C are views of one tensor with rows [xbc_off | x | B | C | pad], as in the Mamba-2 graph.
// off: s, dt, A and ids start off elements into their tensors.
struct test_ssm_scan : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    xbc_overlap;
    const int64_t K;
    const bool    weak_decay;
    const bool    xbc_graph;
    const int64_t off;
    const int64_t xbc_off;
    const int64_t pad;
    const bool    seq_major;

    std::string vars() override {
        return VARS_TO_STR15(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, xbc_overlap, K, weak_decay,
                             xbc_graph, off, xbc_off, pad, seq_major);
    }

    test_ssm_scan(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 1, // 1 = Mamba-1; > 1 = Mamba-2 (scalar A per head)
            int64_t n_head  = 32,
            int64_t n_group = 1,
            int64_t n_seq_tokens = 32,
            int64_t n_seqs = 32,
            bool xbc_overlap = false,
            int64_t K = 1,
            bool weak_decay = false,
            bool xbc_graph = false,
            int64_t off = 0,
            int64_t xbc_off = 0,
            int64_t pad = 0,
            bool seq_major = false)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), xbc_overlap(xbc_overlap), K(K), weak_decay(weak_decay),
          xbc_graph(xbc_graph), off(off), xbc_off(xbc_off), pad(pad), seq_major(seq_major) {}

    double max_nmse_err() override {
        // SSD path (head_dim > 1) uses FP16 intermediates (M matrix, X_dt); Mamba-1 is pure FP32.
        return (head_dim > 1) ? 2e-7 : 1e-7;
    }

    int64_t n_slots() const {
        return xbc_graph ? n_seqs + 2 : n_seqs;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t f = ggml_type_size(type);
        ggml_tensor * x;
        ggml_tensor * B;
        ggml_tensor * C;

        if (xbc_graph) {
            const int64_t d_inner = head_dim * n_head;
            const int64_t row = xbc_off + d_inner + 2 * n_group * d_state + pad;
            ggml_tensor * xbc = seq_major ? ggml_new_tensor_3d(ctx, type, row, n_seqs, n_seq_tokens)
                                          : ggml_new_tensor_3d(ctx, type, row, n_seq_tokens, n_seqs);
            const size_t nb_tok = seq_major ? xbc->nb[2] : xbc->nb[1];
            const size_t nb_seq = seq_major ? xbc->nb[1] : xbc->nb[2];
            x = ggml_view_4d(ctx, xbc, head_dim, n_head,  n_seq_tokens, n_seqs, head_dim * f, nb_tok, nb_seq, xbc_off * f);
            B = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner) * f);
            C = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner + n_group * d_state) * f);
        } else if (xbc_overlap) {
            ggml_tensor * xbc = ggml_new_tensor_4d(ctx, type, d_state, n_head, n_seq_tokens, 2 * n_seqs);
            x = ggml_view_4d(ctx, xbc, head_dim, n_head, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], xbc->nb[3]);
            B = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 0);
            C = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 2 * xbc->nb[3]);
        } else {
            x = ggml_new_tensor_4d(ctx, type, head_dim, n_head, n_seq_tokens, n_seqs);
            B = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
            C = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
        }

        const int64_t A_ne0 = (head_dim > 1) ? 1 : d_state;
        ggml_tensor * s_all   = ggml_new_tensor_1d(ctx, type, off + d_state * head_dim * n_head * n_slots());
        ggml_tensor * dt_all  = ggml_new_tensor_1d(ctx, type, off + n_head * n_seq_tokens * n_seqs);
        ggml_tensor * A_all   = ggml_new_tensor_1d(ctx, type, off + A_ne0 * n_head);
        ggml_tensor * ids_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, off + n_seqs);
        ggml_set_name(A_all, "A");
        ggml_tensor * s   = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, n_slots(),
                                         d_state * f, d_state * head_dim * f, d_state * head_dim * n_head * f, off * f);
        ggml_tensor * dt  = ggml_view_3d(ctx, dt_all, n_head, n_seq_tokens, n_seqs, n_head * f, n_head * n_seq_tokens * f, off * f);
        ggml_tensor * A   = ggml_view_2d(ctx, A_all, A_ne0, n_head, A_ne0 * f, off * f);
        ggml_tensor * ids = ggml_view_1d(ctx, ids_all, n_seqs, off * sizeof(int32_t));

        ggml_tensor * out = ggml_ssm_scan_ext(ctx, s, x, dt, A, B, C, ids, K, nullptr, nullptr, nullptr, nullptr, false);
        return out;
    }


    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // ids: distinct random state slots
                std::vector<int32_t> slots(n_slots());
                for (size_t i = 0; i < slots.size(); i++) {
                    slots[i] = (int32_t) i;
                }
                std::shuffle(slots.begin(), slots.end(), rng);
                std::vector<int32_t> data(ggml_nelements(t), 0);
                for (int64_t i = 0; i < n_seqs; i++) {
                    data[off + i] = slots[i];
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "A") == 0) {
                // negative decay
                init_tensor_uniform(t, weak_decay ? -0.02f : -1.0f, weak_decay ? -0.005f : -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SSM_SCAN_TREE
struct test_ssm_scan_tree : public test_case {
    static constexpr std::array<int32_t, 8> parents = {{ -1, 0, 1, 0, 3, 2, 3, 5 }};
    static constexpr int head_dim = 16, n_head = 4, n_group = 2;
    static constexpr int channels = head_dim * n_head;
    const int d_state;
    std::vector<float> expected;

    explicit test_ssm_scan_tree(int d_state) : d_state(d_state) {}
    std::string vars() override { return VAR_TO_STR(d_state); }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t nodes = parents.size();
        auto * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, 1);
        auto * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, nodes, 1);
        auto * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, nodes, 1);
        auto * A   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
        auto * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, nodes, 1);
        auto * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, nodes, 1);
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        auto * p   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nodes);
        return ggml_set_name(ggml_ssm_scan_tree(ctx, s, x, dt, A, B, C, ids, p), "tree_scan");
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        auto * out = ggml_get_tensor(ctx, "tree_scan");
        init_tensor_uniform(out->src[0], 0, 0);  // s
        init_tensor_uniform(out->src[2], 32, 32); // softplus(32) = 32
        init_tensor_uniform(out->src[3], 0, 0);  // A: retain the parent state
        init_tensor_uniform(out->src[4], 1, 1);  // B
        init_tensor_uniform(out->src[5], 1.0f / d_state, 1.0f / d_state); // C: mean of state components
        const int32_t id = 0;
        ggml_backend_tensor_set(out->src[6], &id, 0, sizeof(id));
        ggml_backend_tensor_set(out->src[7], parents.data(), 0, sizeof(parents));

        // Each node adds a distinct power of two. An ordinary scan on its path
        // sums those powers, so the exact result identifies every contributing ancestor.
        std::vector<float> x(channels * parents.size());
        expected.resize(ggml_nelements(out));
        for (int node = 0; node < (int) parents.size(); ++node) {
            int path = 0;
            for (int p = node; p >= 0; p = parents[p]) { path += 1 << p; }
            const size_t snapshot = x.size() + (parents.size() - 1 - node) * channels * d_state;
            for (int ch = 0; ch < channels; ++ch) {
                x[node * channels + ch] = float((1 << node) * (ch + 1)) / 32;
                const float value = float(path * (ch + 1));
                expected[node * channels + ch] = value;
                std::fill_n(expected.begin() + snapshot + ch * d_state, d_state, value);
            }
        }
        ggml_backend_tensor_set(out->src[1], x.data(), 0, x.size() * sizeof(float));
    }

    double err(const float * a, const float * b, size_t n) override {
        if (n != expected.size()) { return test_case::err(a, b, n); } // sentinels
        return std::equal(expected.begin(), expected.end(), a) && std::equal(expected.begin(), expected.end(), b) ? 0.0 : 1.0;
    }
};

// The checkpoint contains the accepted prefix only. Each proposed node must
// see its own ancestors even if a sibling appeared earlier in the same batch.
struct test_ssm_scan_tree_replay : public test_ssm_scan_tree {
    const bool update;
    const bool wide;
    const int64_t K;

    test_ssm_scan_tree_replay(bool update, bool wide, int64_t K)
        : test_ssm_scan_tree(128), update(update), wide(wide), K(K) {}

    std::string vars() override { return VARS_TO_STR3(update, wide, K); }
    std::string op_desc(ggml_tensor *) override { return "SSM_SCAN_TREE_REPLAY"; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t nodes  = parents.size();
        const int64_t dim    = wide ? 64 : head_dim;
        const int64_t heads  = wide ? 128 : n_head;
        const int64_t groups = wide ? 8 : n_group;
        auto * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, dim, heads, 1);
        auto * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, nodes, 1);
        auto * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, heads, nodes, 1);
        auto * A   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, heads);
        auto * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, groups, nodes, 1);
        auto * C   = ggml_dup_tensor(ctx, B);
        auto * rep = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 2 + nodes);
        return ggml_set_name(ggml_ssm_scan_ext(ctx, s, x, dt, A, B, C, nullptr, K, ggml_dup_tensor(ctx, x),
                    ggml_dup_tensor(ctx, dt), ggml_dup_tensor(ctx, B), rep, true), "replay_tree");
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        auto * out = ggml_get_tensor(ctx, "replay_tree");
        const int64_t inner = ggml_nelements(out->src[1]) / parents.size();
        init_tensor_uniform(out->src[0], 0, 0);
        init_tensor_uniform(out->src[2], 32, 32);
        init_tensor_uniform(out->src[3], 0, 0);
        init_tensor_uniform(out->src[4], 1, 1);
        init_tensor_uniform(out->src[5], 1.0f / d_state, 1.0f / d_state);
        init_tensor_uniform(out->src[6], 1.0f / 32, 1.0f / 32);
        init_tensor_uniform(out->src[7], 32, 32);
        init_tensor_uniform(out->src[8], 1, 1);
        std::array<int32_t, 2 + parents.size()> rep = {{ 2, update ? 1 : 0 }};
        std::copy(parents.begin(), parents.end(), rep.begin() + 2);
        ggml_backend_tensor_set(out->src[9], rep.data(), 0, sizeof(rep));

        // Both pending rows contribute one. Only a flush may update the checkpoint.
        expected.assign(ggml_nelements(out), update ? 2.0f : 0.0f);
        std::vector<float> x(ggml_nelements(out->src[1]));
        for (int i = 0; i < (int) parents.size(); ++i) {
            int path = 0;
            for (int p = i; p >= 0; p = parents[p]) {
                path += 1 << p;
            }
            for (int64_t ch = 0; ch < inner; ++ch) {
                // Keep 128*(2 + 255*value) below 2^24 even for a scalar FP32 reduction.
                // An odd period distinguishes channels in adjacent heads and groups.
                const int value = 1 + ch % 509;
                x[i*inner + ch] = float((1 << i)*value) / 32;
                expected[i*inner + ch] = float(2 + path*value);
            }
        }
        ggml_backend_tensor_set(out->src[1], x.data(), 0, x.size()*sizeof(float));
    }
};

// GGML_OP_RWKV_WKV6
struct test_rwkv_wkv6 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv6(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * tf  = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size, head_count }.data());
        ggml_tensor * td  = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, s);
        return out;
    }
};

// GGML_OP_GATED_DELTA_NET
struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const bool    correlated;
    const bool    padded_v;
    const bool    padded_q;
    const bool    permuted_k;
    // lower bound of the log-gate; a mild gate keeps the state alive over the whole sequence
    const float   g_min;

    const ggml_type type_qkv; // type of q, k and v
    const bool      offset_qkv; // q, k and v start 1, 2 and 3 elements into their tensors

    std::string vars() override {
        std::string s = VARS_TO_STR12(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, correlated, padded_v, padded_q, permuted_k);
        if (g_min != -20.0f) {
            s += "," + VAR_TO_STR(g_min);
        }
        if (type_qkv != type) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        if (offset_qkv) {
            s += "," + VAR_TO_STR(offset_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, bool correlated = false, bool padded_v = false, bool padded_q = false, bool permuted_k = false, float g_min = -20.0f,
            ggml_type type_qkv = GGML_TYPE_F32, bool offset_qkv = false)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), correlated(correlated), padded_v(padded_v), padded_q(padded_q), permuted_k(permuted_k), g_min(g_min),
          type_qkv(type_qkv), offset_qkv(offset_qkv) {}

    ggml_tensor * new_offset_tensor(ggml_context * ctx, const ggml_tensor * t, int64_t offset) {
        ggml_tensor * full = ggml_new_tensor_4d(ctx, t->type, t->ne[0] + 4, t->ne[1], t->ne[2], t->ne[3]);
        return ggml_view_4d(ctx, full, t->ne[0], t->ne[1], t->ne[2], t->ne[3], full->nb[1], full->nb[2], full->nb[3], offset * full->nb[0]);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            // l2_norm below makes q and k contiguous again, so only v keeps this layout
            q = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, n_seq_tokens, head_count * v_repeat, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, head_count * v_repeat, n_seq_tokens, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
        }
        if (padded_v) {
            v = ggml_view_4d(ctx, v, head_size, head_count * v_repeat, n_seq_tokens, n_seqs, v->nb[1], v->nb[2], v->nb[3], 0);
        }

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != type) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }
        // Set layouts after normalization, which produces contiguous tensors.
        if (padded_q) {
            ggml_tensor * q_padded = ggml_new_tensor_4d(ctx, type_qkv, head_size + 1, head_count, n_seq_tokens, n_seqs);
            q_padded = ggml_view_4d(ctx, q_padded, head_size, head_count, n_seq_tokens, n_seqs, q_padded->nb[1], q_padded->nb[2], q_padded->nb[3], 0);
            q = ggml_cpy(ctx, q, q_padded);
        }
        if (permuted_k) {
            ggml_tensor * k_permuted = ggml_new_tensor_4d(ctx, type_qkv, head_size, n_seq_tokens, head_count, n_seqs);
            k_permuted = ggml_permute(ctx, k_permuted, 0, 2, 1, 3);
            k = ggml_cpy(ctx, k, k_permuted);
        }
        if (offset_qkv) {
            q = ggml_cpy(ctx, q, new_offset_tensor(ctx, q, 1));
            k = ggml_cpy(ctx, k, new_offset_tensor(ctx, k, 2));
            v = ggml_cpy(ctx, v, new_offset_tensor(ctx, v, 3));
        }
        ggml_tensor * out   = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, correlated ? -1e-4f : g_min, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, correlated ? 0.9f : 0.0f, correlated ? 0.9f : 1.0f);
            } else if (correlated && strcmp(t->name, "k") == 0) {
                // Identical unit keys and weak decay stress cancellation in the triangular solve.
                GGML_ASSERT(t->type == GGML_TYPE_F32);
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i += size_t(t->ne[0])) {
                    data[i] = 1.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)
struct test_gated_delta_net_replay : public test_case {
    const int64_t head_count; // k heads
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    kda;
    const int64_t n_pend;
    const bool    keep;

    const ggml_type type_qkv; // type of q, k and v, the other inputs are F32

    std::string vars() override {
        std::string s = VARS_TO_STR8(head_count, head_size, n_seq_tokens, n_seqs, v_repeat, kda, n_pend, keep);
        if (type_qkv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_replay(int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 4, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int64_t n_pend = 4, bool keep = true, ggml_type type_qkv = GGML_TYPE_F32)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), n_pend(n_pend), keep(keep), type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S   = head_size;
        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t g0  = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, type_qkv, S, H,   n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,  n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        // one spare token per seq in pend_k, so that its seq stride is not the dense one
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H_k, n_pend + 1, n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H,   n_pend,     n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,   2*n_pend,   n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(v,     "v");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != GGML_TYPE_F32) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }

        ggml_tensor * pk_tok = ggml_view_4d(ctx, pk, S, H_k, n_pend, n_seqs, pk->nb[1], pk->nb[2], pk->nb[3], 0);

        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk_tok, pv, pgb, n_rep, keep);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t S  = head_size;
        const int64_t H  = head_count * v_repeat;
        const int64_t g0 = kda ? S : 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // Keep the effect of replay visible in the first chunk.
                init_tensor_uniform(t, n_seq_tokens >= 64 ? -0.125f : -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = n_seq_tokens >= 64
                        ? (i % 2 == 0 ? n_pend : 0)
                        : std::uniform_int_distribution<int32_t>(0, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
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
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1] (element 0 of each gate group)
                // Gates down to -20 leave almost nothing of the state for the replayed
                // updates to depend on. Keep them mild with prefill sizes, like g.
                const float g_min = n_seq_tokens >= 64 ? -0.125f : -20.0f;
                std::vector<float> data(ggml_nelements(t), 0.0f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t s = 0; s < n_seqs; ++s) {
                    for (int64_t r = 0; r < 2*n_pend; ++r) {
                        float * row = data.data() + (s*2*n_pend + r)*g0*H;
                        for (int64_t h = 0; h < H; ++h) {
                            if (r < n_pend) {
                                for (int64_t j = 0; j < g0; ++j) { row[h*g0 + j] = g_min*u(rng) - 1e-4f; }
                            } else {
                                row[h*g0] = u(rng);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_LINEAR_ATTN
struct test_gla : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_gla(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * q   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * g   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_gated_linear_attn(ctx, k, v, q, g, s, pow(head_size, -0.5));
        return out;
    }
};

// GGML_OP_RWKV_WKV7
struct test_rwkv_wkv7 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv7(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * w   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        // Outputs may become NaN with long seqlen without these normalization
        a = ggml_l2_norm(ctx, a, 1e-7F);
        b = ggml_l2_norm(ctx, b, 1e-7F);
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, s);
        return out;
    }
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

void add_eval_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {

    for (int64_t d_conv : {2, 3, 4, 7, 9}) {
        for (int64_t d_inner: {1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }

    // BF16 input and result: short and long token kernels
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}));
    // inputs that are not aligned to the storage buffer offset alignment
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32,  {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, false, 1));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, false, 1));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 3, 1024, 2, 1}, {3, 1024, 1, 1}, false, 1));


    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 16, 1, 1024, 1, 32, 4)); // Mamba-1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 32, 4)); // Zamba2 (real hparams: d_inner=7168, dt_rank=112, n_group=2 -> head_dim=7168/112=64)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 1, 1)); // Zamba2 decode (single-token, matches real per-token decode workload)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1, 1)); // Nemotron-3-Puzzle decode (scan path, unused warp in last block)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 300, 2, false, /*K=*/1, /*weak_decay=*/true)); // d_state=96 rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan_tree(64));
    test_cases.emplace_back(new test_ssm_scan_tree(128));
    for (bool wide : {false, true}) {
        test_cases.emplace_back(new test_ssm_scan_tree_replay(true,  wide, 1));
        test_cases.emplace_back(new test_ssm_scan_tree_replay(false, wide, 1));
        test_cases.emplace_back(new test_ssm_scan_tree_replay(false, wide, 0));
    }

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 32, 4)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 32, 4)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 31, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 9, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 128, 4, 4, 16, 2, true)); // x/B/C overlap
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 256, 1)); // Nemotron-9B SSD path
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B SSD multi-chunk (2 aligned chunks)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 80, 8, 300, 2)); // Mamba-2 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 4, 2, false, /*K=*/4)); // Mamba-2 rollback snapshots
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, false, /*K=*/3)); // rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 64, 4)); // Metal SSD one chunk MMA only, no seq tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 65, 2)); // SSD one chunk + 1-token sequential tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2)); // SSD multi-chunk, no tail (exercises the chunk-to-chunk state handoff)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2, false, /*K=*/1, /*weak_decay=*/true)); // SSD multi-chunk, carried state not numerically negligible
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 2048, 1)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 300, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 16, 16, 2, 64, 2)); // head_dim 16
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 48, 16, 2, 64, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 16, 2)); // Nemotron-3-Puzzle
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 16, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 64, 2)); // head_dim 48

    // Mamba-2 with the inputs laid out like the model graph, then with unaligned offsets and strides.
    for (int64_t n_tok : {4, 16, 100}) {
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, /*xbc_graph=*/true));
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, /*off=*/1));        // s, dt, A and ids
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, /*xbc_off=*/1)); // x, B and C
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, 0, /*pad=*/1));  // token stride
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 3, false, 1, false, true, 0, 0, 0, /*seq_major=*/true));
    }
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 40, 2, false, 1, false, true, 1));        // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 8, 1, 40, 2, false, 1, false, true, 1, 4, 4)); // Nemotron-9B
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 40, 2, false, 1, false, true, 1)); // K == 1, SSD path over two chunks

    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    // BF16 q, k, v: one token at a time and the chunked kernel (both with a strided v), KDA, replay (KDA too) with both
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 65, 1, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, false, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, true, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 65, 1, 2, false, 4, false, GGML_TYPE_BF16));
    // fewer and more heads select other value widths of the Vulkan coopmat1 kernel
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128, 65, 1, 1, false, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 65, 2, 2, false, 4, false, GGML_TYPE_BF16));
    // q, k and v views that are not aligned to the storage buffer offset alignment
    for (ggml_type type_qkv : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 2, false, false, false, false, false, false, -20.0f, type_qkv, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 128, 65, 1, 1, false, false, false, false, false, false, -20.0f, type_qkv, true));
    }
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  4, 1, 1, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  2, 3, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 1, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 2, 3, false, 8, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  1, 2, 2, false, 3, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  3, 2, 1, true,  4, keep));
    }
    // Prefill sized to exercise chunked kernels that support replay.
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   65, 1, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  257, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  513, 2, 2, false, 8, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 2048, 1, 3, false, 4, false));
    // RDNA3 needs at least 4096 tokens for the chunked kernel.
    test_cases.emplace_back(new test_gated_delta_net_replay( 4, 128, 4097, 2, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));

    // KDA at D=128: decode, prefill, tails, strides, and snapshots.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128,   1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 2, 2, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 1, 1, false, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, true,  true, true, true));

    // MMA-eligible GDN shapes: whole heads, value slices, tails, and the HIP prefill threshold.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 3, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   64, 1, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  257, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 2));
    // Keep the WebGPU dispatch below 65535 workgroups (32 per token for this shape).
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2047, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4097, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 2, 2));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 257, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 129, 1, 1, false, false, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4095, 1, 2));

    // Correlated keys, high beta, and weak decay stress the chunked triangular solve.
    for (int64_t n_tokens : {64, 65, 257}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1, 1, false, false, true));
    }

    // Weak decay over a long prompt: rounding errors in the chunked kernels build up in the state.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1, 1, false, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.001f));

    // Odd V strides require element loads instead of aligned matrix loads.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 65, 1, 1, false, false, false, true));

    // Q and K can have different strides in both scalar and chunked paths.
    for (int64_t n_tokens : {4, 65}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, false, true));
    }
    // mild decay keeps the state alive across the sequence; qwen35 prefill layout
    for (int64_t n : { 5, 300, 2048 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3, false, false, false, false, false, false, /*g_min=*/-0.05f));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 300, 2, 2, true,  false, false, false, false, false, /*g_min=*/-0.05f));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4,  64, 200, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
    // a backend may pick its kernel by head count: few and many heads, per head size, plain and KDA
    for (int64_t s : { 16, 32, 64, 128 }) {
        for (int64_t h : { 4 * 128 / s, 64 * 128 / s }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, true,  false, false, false, false, /*g_min=*/-0.05f));
        }
    }
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {

    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}));  // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 512, 1)); // Nemotron-3-Puzzle prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1,   1)); // Nemotron-3-Puzzle generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 512, 1)); // prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 1,   1)); // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 1,   1)); // Nemotron-9B generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 512, 1));	// Mamba-2 prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2,   1, 1));	// Mamba-2 generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8, 512, 1));	// Nemotron-3.5-Lightning prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8,   1, 1));

    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // Qwen3.8 27B decode and MTP verify: 16 q/k heads, 48 v heads, d=128
    for (int n : { 1, 2, 4 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3));
    }
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // MMA-eligible prefill sweep (16 heads, d=128, K=1): Vulkan cm2 vs CUDA MMA
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 128, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 512, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1024, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4096, 1));
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1, 1, false, true));
    // GDN model shapes: 35B (v_repeat=2), 27B (v_repeat=3), batch sweep
    for (int T : { 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 2));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 3));
    }

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4096, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 8192, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 1536, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 2048, 1));
    // GDN replay of pending tokens (27B shape): decode, MTP verify (keep), prefill
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   1, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   4, 1, 3, false, 4, true));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 512, 1, 3, false, 4, false));
}

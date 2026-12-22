// Draft tree verification in one llama_decode vs plain one-token-at-a-time decoding.
// Tiny random muse-glimmer, iSWA, FA, quantized KV.
#define main archs_main
#include "test-llama-archs.cpp"
#undef main

#include <chrono>

struct err_t { double worst = 0, sum = 0; int n = 0, argmax_diff = 0;
    void add(const float * a, const float * b, int n_el, bool argmax) {
        double d = 0, s = 0; int ia = 0, ib = 0;
        for (int i = 0; i < n_el; ++i) { d += (a[i]-b[i])*(a[i]-b[i]); s += a[i]*a[i]; if (a[i]>a[ia]) ia = i; if (b[i]>b[ib]) ib = i; }
        const double e = d/s; worst = std::max(worst, e); sum += e; n++; if (argmax && ia != ib) argmax_diff++;
    }
    void print(const char * name) const { printf("%-46s n=%5d  worst nmse=%.2e  mean nmse=%.2e  argmax diffs=%d\n", name, n, worst, sum/std::max(1,n), argmax_diff); }
};

static llama_context_ptr make_ctx(llama_model * model, ggml_type kt, uint32_t n_seq, bool kvu, int lid) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = 1024; p.n_batch = 64; p.n_ubatch = 32; p.n_threads = 4; p.n_threads_batch = 4; p.swa_full = false;
    p.n_seq_max = n_seq; p.kv_unified = kvu;
    p.type_k = kt; p.type_v = kt; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.no_perf = false;
    llama_context_ptr c(llama_init_from_model(model, p)); GGML_ASSERT(c);
    llama_set_embeddings_layer_inp(c.get(), lid, true);
    return c;
}

static void dec(llama_context * c, common_batch & b) { const int r = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b.get()); if (r) { printf("decode failed %d\n", r); exit(1); } llama_synchronize(c); }

int main(int argc, char ** argv) {
    const int seed = argc > 1 ? atoi(argv[1]) : 1;
    const int N      = argc > 2 ? atoi(argv[2]) : 16;   // tree nodes incl. root
    const int rounds = argc > 3 ? atoi(argv[3]) : 200;
    const bool q8    = argc > 4 ? atoi(argv[4]) : 1;
    const bool kvu   = argc > 5 ? atoi(argv[5]) : 0;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    const float sd = argc > 6 ? atof(argv[6]) : 1.0e-2f;
    init_normal_pool(1234, sd);
    auto gg = get_gguf_ctx(LLM_ARCH_MUSE_GLIMMER, false, 4);
    auto model = get_model(gg.get(), nullptr, 1234, sd, {}, LLAMA_SPLIT_MODE_LAYER);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get())), n_embd = llama_model_n_embd(model.get());
    const int lid = 3; // layer input checked as a drafter feature
    printf("n_swa=%d n_layer=%d N=%d rounds=%d kv=%s kv_unified=%d\n", llama_model_n_swa(model.get()), llama_model_n_layer(model.get()), N, rounds, q8 ? "q8_0" : "f16", kvu);

    const ggml_type kt = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    auto ref = make_ctx(model.get(), kt, 1, false, lid);   // one token at a time
    auto tre = make_ctx(model.get(), kt, 1, kvu,   lid);   // trees
    auto lin = make_ctx(model.get(), kt, 1, false, lid);   // today's linear drafts with rollback
    auto neg = make_ctx(model.get(), kt, 1, false, lid);   // trees without the tree mask (control)
    llama_context_ptr res;                                 // restored from the state of tre half way

    std::mt19937 rng(seed);
    auto rtok = [&]() { return (llama_token) (rng() % n_vocab); };
    err_t e_tree, e_feat, e_lin, e_neg, e_res;
    int pos = 0; llama_token cur = rtok();

    auto linear = [&](llama_context * c, const std::vector<llama_token> & t, int p0, bool one_by_one, std::vector<float> & lo, std::vector<float> & fe) {
        lo.clear(); fe.clear();
        common_batch b(c);
        for (size_t i = 0; i < t.size(); ++i) {
            b.add(t[i], p0 + i, 0, true);
            if (one_by_one || i + 1 == t.size()) {
                dec(c, b);
                for (int k = 0; k < b.size(); ++k) { const float * l = llama_get_logits_ith(c, k); lo.insert(lo.end(), l, l + n_vocab); }
                const float * f = llama_get_embeddings_layer_inp(c, lid); fe.insert(fe.end(), f, f + (size_t) b.size()*n_embd);
                b.clear();
            }
        }
    };

    for (int r = 0; r < rounds && pos + N + 8 < 1024; ++r) {
        // random tree in breadth-first order
        std::vector<llama_token> tok = { cur }; std::vector<int> par = { -1 }, dep = { 0 };
        {
            std::vector<std::pair<int,int>> raw = { { 0, -1 } }; // depth, parent in raw
            while ((int) raw.size() < N) { int p = rng() % raw.size(); if (raw[p].first >= 7) continue; raw.push_back({ raw[p].first + 1, p }); }
            std::vector<int> ord(N), inv(N); std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return raw[a].first < raw[b].first; });
            for (int i = 0; i < N; ++i) inv[ord[i]] = i;
            for (int i = 1; i < N; ++i) { tok.push_back(rtok()); dep.push_back(raw[ord[i]].first); par.push_back(inv[raw[ord[i]].second]); }
        }
        auto path = [&](int n) { std::vector<int> p; for (; n >= 0; n = par[n]) p.push_back(n); std::reverse(p.begin(), p.end()); return p; };

        common_batch bt(tre.get()), bn(neg.get());
        for (int i = 0; i < N; ++i) { bt.add(tok[i], pos + dep[i], 0, true); bt.tokens.back().tree_parent = par[i]; bn.add(tok[i], pos + dep[i], 0, true); }
        dec(tre.get(), bt); dec(neg.get(), bn);

        const int acc = rng() % N, oth = rng() % N;
        std::vector<float> lo, fe, lo2, fe2;
        for (int pass = 0; pass < 2; ++pass) { // the accepted path last, it stays in the reference
            const int n = pass ? acc : oth;
            const auto p = path(n); std::vector<llama_token> t; for (int k : p) t.push_back(tok[k]);
            linear(ref.get(), t, pos, true, lo, fe);
            const float * ft = llama_get_embeddings_layer_inp(tre.get(), lid);
            for (size_t k = 0; k < p.size(); ++k) {
                e_tree.add(&lo[k*n_vocab], llama_get_logits_ith(tre.get(), p[k]), n_vocab, true);
                e_neg .add(&lo[k*n_vocab], llama_get_logits_ith(neg.get(), p[k]), n_vocab, true);
                e_feat.add(&fe[k*n_embd],  ft + (size_t) p[k]*n_embd, n_embd, false);
            }
            if (pass == 0) { llama_memory_seq_rm(llama_get_memory(ref.get()), 0, pos, -1); continue; }
            // linear draft: accepted path plus a rejected tail
            auto tl = t; while ((int) tl.size() < 8) tl.push_back(rtok());
            linear(lin.get(), tl, pos, false, lo2, fe2);
            for (size_t k = 0; k < p.size(); ++k) e_lin.add(&lo[k*n_vocab], &lo2[k*n_vocab], n_vocab, true);
            llama_memory_seq_rm(llama_get_memory(lin.get()), 0, pos + p.size(), -1);
            if (res) { linear(res.get(), t, pos, false, lo2, fe2); for (size_t k = 0; k < p.size(); ++k) e_res.add(&lo[k*n_vocab], &lo2[k*n_vocab], n_vocab, true); }

            GGML_ASSERT(llama_memory_seq_keep_batch(llama_get_memory(tre.get()), 0, p.data(), p.size()));
            GGML_ASSERT(llama_memory_seq_keep_batch(llama_get_memory(neg.get()), 0, p.data(), p.size()));
            pos += p.size(); cur = rtok();
            GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(tre.get()), 0) == pos - 1);
            GGML_ASSERT(llama_memory_seq_pos_min(llama_get_memory(tre.get()), 0) <= std::max(0, pos - 32));
        }
        if (!res && pos > 300) { // state round trip of a committed tree context
            std::vector<uint8_t> st(llama_state_seq_get_size(tre.get(), 0));
            GGML_ASSERT(llama_state_seq_get_data(tre.get(), st.data(), st.size(), 0) == st.size());
            res = make_ctx(model.get(), kt, 1, false, lid);
            GGML_ASSERT(llama_state_seq_set_data(res.get(), st.data(), st.size(), 0) != 0);
        }
    }
    printf("committed tokens: %d, graphs reused by the tree context: %d\n", pos, llama_perf_context(tre.get()).n_reused);
    e_tree.print("tree logits vs one-by-one");
    e_feat.print("tree layer inputs (drafter features)");
    e_res .print("continued from saved state of tree ctx");
    e_lin .print("linear draft + seq_rm (today)");
    e_neg .print("CONTROL same tree without tree_parent");
}

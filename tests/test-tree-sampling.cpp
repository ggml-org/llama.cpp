// Statistical test of draft tree verification: tree-generated text has the distribution of plain sampling.
// Uses the real tree builder, the real acceptance and the commit by cell on a tiny random muse-glimmer.
// The model has vocab 128, top-k 5.
// usage: test-tree-sampling [trials=100000] [N=8] [fitted=1] [break=0]; break=1: control with a wrong q, has to fail.
#define main archs_main
#include "test-llama-archs.cpp"
#undef main

#include "sampling.h"
#include "spec-tree.h"

static const int D = 3; // tokens compared

int main(int argc, char ** argv) {
    const int  n_trials = argc > 1 ? atoi(argv[1]) : 100000;
    const int  N        = argc > 2 ? atoi(argv[2]) : 8;
    const bool fitted   = argc > 3 ? atoi(argv[3]) : true;
    const bool broken   = argc > 4 ? atoi(argv[4]) : false;

    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) { fputs(t, stderr); } }, nullptr);
    init_normal_pool(1234, 0.3f);
    auto gg    = get_gguf_ctx(LLM_ARCH_MUSE_GLIMMER, false, 4);
    auto model = get_model(gg.get(), nullptr, 1234, 0.3f, {}, LLAMA_SPLIT_MODE_LAYER);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = cp.n_threads_batch = 2; cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    auto * mem = llama_get_memory(ctx.get());

    common_params_sampling sp;
    sp.seed     = 7;
    sp.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sp.top_k    = 5;
    sp.temp     = 0.8f;
    common_sampler_ptr smpl(common_sampler_init(model.get(), sp));

    const auto decode = [&](common_batch & b) { GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0); };

    std::mt19937 rng(3);
    std::vector<llama_token> prompt;
    common_batch b(ctx.get());
    for (int i = 0; i < 40; ++i) {
        prompt.push_back(rng() % 100);
        b.add(prompt.back(), i, 0, false);
    }
    decode(b);
    const llama_token id0  = rng() % 100;
    const int         pos0 = (int) prompt.size();

    // exact distribution of the next D tokens, token by token
    std::map<std::vector<llama_token>, double> exact;
    std::vector<std::map<llama_token, double>> marginal(D + 1);
    std::function<void(std::vector<llama_token>, double)> walk = [&](std::vector<llama_token> path, double p) {
        if ((int) path.size() == D) {
            exact[path] = p;
            return;
        }
        llama_memory_seq_rm(mem, 0, pos0, -1);
        for (size_t i = 0; i <= path.size(); ++i) {
            b.clear();
            b.add(i == 0 ? id0 : path[i - 1], pos0 + i, 0, true);
            decode(b);
        }
        common_sampler_sample(smpl.get(), ctx.get(), 0);
        const auto * cur = common_sampler_get_candidates(smpl.get(), true);
        const std::vector<llama_token_data> c(cur->data, cur->data + cur->size);
        for (const auto & e : c) {
            marginal[path.size()][e.id] += p*e.p;
            auto next = path;
            next.push_back(e.id);
            walk(next, p*e.p);
        }
    };
    walk({}, 1.0);

    common_draft_tree_builder builder;
    auto opt = common_draft_tree_builder::options::from_env(); // SPEC_TREE_GROW
    opt.n_nodes = N;
    opt.fitted  = fitted;

    const int K = 16, n_rows = 4;
    std::vector<float> lat(n_rows*K*(K + 1));
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::map<std::vector<llama_token>, int> count;
    double n_tok = 0, n_step = 0, n_drawn = 0, n_fixed = 0;

    for (int t = 0; t < n_trials; ++t) {
        std::vector<llama_token> out, hist = prompt;
        llama_token last = id0;
        llama_memory_seq_rm(mem, 0, pos0, -1);

        while ((int) out.size() < D) {
            // a noisy view of the right marginal
            for (int r = 0; r < n_rows; ++r) {
                const auto & m = marginal[std::min<int>(out.size() + r, D - 1)];
                std::vector<std::pair<double, llama_token>> top;
                for (const auto & [id, p] : m) {
                    top.push_back({ p, id });
                }
                std::sort(top.rbegin(), top.rend());
                for (int id = 100; (int) top.size() < K; ++id) {
                    if (!m.count(id)) {
                        top.push_back({ 0.0, id });
                    }
                }
                float * row = lat.data() + r*K*(K + 1);
                for (int k = 0; k < K; ++k) {
                    row[k] = top[k].second;
                }
                for (int j = 0; j < K; ++j) {
                    for (int k = 0; k < K; ++k) {
                        row[K + j*K + k] = std::log(top[k].first + 0.01) + gauss(rng);
                    }
                }
            }
            opt.entropy = uni(rng);
            builder.set_history(hist, last);
            auto tree = builder.build({ lat.data(), (size_t) K*(K + 1), n_rows, K }, opt, [&](const auto &, int32_t, const llama_token *, const float * q, int32_t n) {
                double u = uni(rng);
                int32_t res = -1;
                for (int32_t k = 0; k < n; ++k) {
                    if (q[k] > 0.0f) {
                        res = k;
                        u -= q[k];
                        if (u < 0.0) {
                            break;
                        }
                    }
                }
                return res;
            });
            if (broken) {
                for (auto & n : tree.nodes) {
                    for (auto & e : n.q) {
                        e.p *= 0.5f;
                    }
                }
            }

            const int p0 = (int) hist.size();
            b.clear();
            for (const auto & n : tree.nodes) {
                b.add(n.id, p0 + n.depth, 0, true);
                b.tokens.back().tree_parent = n.parent;
            }
            decode(b);

            std::vector<int32_t> path;
            const auto ids = common_sampler_sample_and_accept_tree(smpl.get(), ctx.get(), 0, tree, path);
            GGML_ASSERT(ids.size() == path.size());
            GGML_ASSERT(llama_memory_seq_keep_batch(mem, 0, path.data(), path.size()));
            for (size_t i = 1; i < path.size(); ++i) {
                (tree.nodes[path[i - 1]].drawn == path[i] ? n_drawn : n_fixed)++;
            }
            n_tok += ids.size();
            n_step++;

            hist.push_back(last);
            hist.insert(hist.end(), ids.begin(), ids.end() - 1);
            last = ids.back();
            out.insert(out.end(), ids.begin(), ids.end());
        }
        out.resize(D);
        count[out]++;
    }

    double chi = 0, rest_e = 0, rest_n = 0;
    int df = -1, seen = 0;
    for (const auto & [path, p] : exact) {
        const double e = p*n_trials, n = count.count(path) ? count[path] : 0;
        seen += n;
        if (e < 10) {
            rest_e += e;
            rest_n += n;
            continue;
        }
        chi += (n - e)*(n - e)/e;
        df++;
    }
    if (rest_e > 5) {
        chi += (rest_n - rest_e)*(rest_n - rest_e)/rest_e;
        df++;
    }
    const double z = (chi - df)/std::sqrt(2.0*df);
    printf("N=%d fitted=%d trials=%d: chi2 %.1f for %d degrees of freedom (z = %.2f), outside of the support: %d | tokens/step %.2f, accepted drawn %.0f, accepted fixed %.0f\n",
            N, fitted, n_trials, chi, df, z, n_trials - seen, n_tok/n_step, n_drawn, n_fixed);
    const bool ok = z < 4.0 && seen == n_trials;
    puts(ok == !broken ? "OK" : "FAILED");
    return ok == !broken ? 0 : 1;
}

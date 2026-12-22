// Tree verification against one-by-one decoding on a real target and DFlash2 drafter (GPU).
// See main() for the three contexts.
// usage: SPEC_TREE_N=16 test-tree-real -m .. --lora .. --model-draft .. --spec-type draft-dflash
//   --spec-draft-n-max 15 -f prompt.txt -c 4096 ...
#include "arg.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "spec-tree.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

struct err_stat {
    double worst = 0, sum = 0;
    int    n = 0, n_arg = 0;

    void add(const float * a, const float * b, size_t n_el, bool arg) {
        double d = 0, s = 0;
        for (size_t i = 0; i < n_el; ++i) {
            d += (double) (a[i] - b[i])*(a[i] - b[i]);
            s += (double) a[i]*a[i];
        }
        worst = std::max(worst, d/s);
        sum  += d/s;
        n++;
        n_arg += arg && std::max_element(a, a + n_el) - a != std::max_element(b, b + n_el) - b;
    }
    void print(const char * name) const {
        printf("%-58s rows %5d | nmse mean %.2e worst %.2e | argmax differs %d\n", name, n, sum/std::max(n, 1), worst, n_arg);
    }
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 60;
    const int N      = common_draft_tree_n();
    GGML_ASSERT(N > 0 && "set SPEC_TREE_N");

    params.n_outputs_max = params.n_outputs_max_per_seq = std::max(N, 16);
    params.speculative.draft.ctx_paired = true;
    llama_backend_init();

    // tre: trees, lin: the accepted path and a rejected tail in one batch (today's way), ref: token by token.
    // Each with a drafter.
    auto init = common_init_from_params(params);
    auto * model = init->model();
    llama_context_ptr lin_ctx(llama_init_from_model(model, common_context_params_to_llama(params)));
    llama_context_ptr ref_ctx(llama_init_from_model(model, common_context_params_to_llama(params)));
    common_set_adapter_lora(lin_ctx.get(), params.lora_adapters);
    common_set_adapter_lora(ref_ctx.get(), params.lora_adapters);
    llama_context * tre = init->context(), * lin = lin_ctx.get(), * ref = ref_ctx.get();

    struct drafter { common_speculative_init_result_ptr init; common_speculative_ptr spec; llama_context * ctx; };
    const auto make_drafter = [&](llama_context * ctx) {
        auto p  = common_base_params_to_speculative(params);
        auto ps = params.speculative;
        drafter d;
        d.init = common_speculative_init_from_params(p, model, ctx);
        ps.draft.ctx_tgt = ctx;
        ps.draft.ctx_dft = d.ctx = d.init->context();
        d.spec.reset(common_speculative_init(ps, 1));
        GGML_ASSERT(d.spec);
        return d;
    };
    drafter d_tre = make_drafter(tre), d_lin = make_drafter(lin), d_ref = make_drafter(ref);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_dec   = llama_model_n_embd(llama_get_model(d_tre.ctx));

    llama_tokens hist = common_tokenize(tre, params.prompt, true, true);
    llama_token  last = hist.back();
    hist.pop_back();
    printf("prompt %zu tokens, N=%d, SWA %d\n", hist.size(), N, llama_model_n_swa(model));

    const auto decode = [](llama_context * ctx, common_batch & b) {
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
    };
    for (auto * ctx : { tre, lin, ref }) {
        for (size_t i = 0; i < hist.size(); i += params.n_batch) {
            common_batch b(ctx);
            for (size_t j = i; j < std::min(hist.size(), i + params.n_batch); ++j) {
                b.add(hist[j], j, 0, false);
            }
            decode(ctx, b);
            GGML_ASSERT(common_speculative_process((ctx == tre ? d_tre : ctx == lin ? d_lin : d_ref).spec.get(), b));
        }
    }
    common_speculative_begin(d_tre.spec.get(), 0, hist);
    common_speculative_begin(d_lin.spec.get(), 0, hist);
    common_speculative_begin(d_ref.spec.get(), 0, hist);

    common_sampler_ptr smpl(common_sampler_init(model, params.sampling));
    std::mt19937 rng(1);

    err_stat e_tree, e_off, e_lin, e_dft_tree, e_dft_lin;
    double n_tok = 0;

    const auto draft = [&](drafter & d, common_draft_tree & tree, std::vector<float> & lattice) {
        llama_tokens result;
        std::vector<std::vector<llama_token_data>> q;
        auto & dp = common_speculative_get_draft_params(d.spec.get(), 0);
        dp = {};
        dp.drafting    = true;
        dp.n_max       = 15;
        dp.pos0        = hist.size();
        dp.id_last     = last;
        dp.prompt      = &hist;
        dp.result      = &result;
        dp.result_q    = &q;
        dp.seed        = 5;
        dp.result_tree = &tree;
        common_speculative_draft(d.spec.get());
        const float * l = llama_get_embeddings_nextn(d.ctx);
        lattice.assign(l, l + 16*(size_t) n_dec);
        llama_memory_seq_rm(llama_get_memory(d.ctx), 0, hist.size(), -1);
    };

    // probabilities after the first predecessor of a; the candidates come in any order
    const auto compare = [&](const std::vector<float> & la, const std::vector<float> & lb, err_stat & e) {
        const int K = 16;
        for (int i = 1; i < 16; ++i) {
            const float * a = la.data() + i*n_dec, * b = lb.data() + i*n_dec;
            const int j = i == 1 ? 0 : std::find(b - n_dec, b - n_dec + K, a[-n_dec]) - (b - n_dec);
            if (j == K) {
                continue;
            }
            std::vector<float> pa(n_vocab), pb(n_vocab);
            for (int k = 0; k < K; ++k) {
                pa[(int) a[k]] = std::exp(a[K + k]       - *std::max_element(a + K,       a + 2*K));
                pb[(int) b[k]] = std::exp(b[K + j*K + k] - *std::max_element(b + K + j*K, b + K + j*K + K));
            }
            e.add(pa.data(), pb.data(), n_vocab, true);
        }
    };

    for (int r = 0; r < rounds; ++r) {
        const int p0 = (int) hist.size();

        common_draft_tree tree, unused;
        std::vector<float> lat, lat_lin, lat_ref;
        draft(d_tre, tree,   lat);
        draft(d_lin, unused, lat_lin);
        draft(d_ref, unused, lat_ref);
        compare(lat_ref, lat,     e_dft_tree);
        compare(lat_ref, lat_lin, e_dft_lin);

        common_batch bt(tre);
        for (const auto & n : tree.nodes) {
            bt.add(n.id, p0 + n.depth, 0, true);
            bt.tokens.back().tree_parent = n.parent;
        }
        decode(tre, bt);
        GGML_ASSERT(common_speculative_process(d_tre.spec.get(), bt));

        std::vector<int32_t> path;
        const auto ids = common_sampler_sample_and_accept_tree(smpl.get(), tre, 0, tree, path);
        n_tok += ids.size();

        // a random node off the path, then the accepted path, which stays
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<int32_t> nodes = path;
            if (pass == 0) {
                nodes.clear();
                for (int v = rng() % tree.nodes.size(); v >= 0; v = tree.nodes[v].parent) {
                    nodes.insert(nodes.begin(), v);
                }
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                common_batch b(ref);
                b.add(tree.nodes[nodes[i]].id, p0 + i, 0, true);
                decode(ref, b);
                if (pass == 1) {
                    GGML_ASSERT(common_speculative_process(d_ref.spec.get(), b));
                }
                (pass ? e_tree : e_off).add(llama_get_logits_ith(ref, 0), llama_get_logits_ith(tre, nodes[i]), n_vocab, true);
                if (pass == 1) {
                    if (i == 0) {
                        common_batch bl(lin);
                        for (size_t j = 0; j < 16; ++j) {
                            bl.add(j < nodes.size() ? tree.nodes[nodes[j]].id : (llama_token) (rng() % 10000), p0 + j, 0, true);
                        }
                        decode(lin, bl);
                        GGML_ASSERT(common_speculative_process(d_lin.spec.get(), bl));
                    }
                    e_lin.add(llama_get_logits_ith(ref, 0), llama_get_logits_ith(lin, i), n_vocab, true);
                }
            }
            if (pass == 0) {
                llama_memory_seq_rm(llama_get_memory(ref), 0, p0, -1);
            }
        }

        for (auto * ctx : { tre, d_tre.ctx }) {
            GGML_ASSERT(llama_memory_seq_keep_batch(llama_get_memory(ctx), 0, path.data(), path.size()));
        }
        hist.push_back(last);
        hist.insert(hist.end(), ids.begin(), ids.end() - 1);
        last = ids.back();
        for (auto * ctx : { lin, d_lin.ctx, d_ref.ctx }) {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, hist.size(), -1);
        }
        for (auto * ctx : { tre, lin, ref, d_tre.ctx, d_lin.ctx, d_ref.ctx }) {
            GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == (llama_pos) hist.size() - 1);
        }
    }

    printf("%d rounds, %.2f tokens/step, %zu tokens at the end\n", rounds, n_tok/rounds, hist.size());
    e_tree.print("accepted path: tree batch vs token by token");
    e_off .print("random node:   tree batch vs token by token");
    e_lin .print("linear draft + seq_rm (today) vs token by token");
    e_dft_tree.print("drafter probabilities: after tree commits vs token by token");
    e_dft_lin .print("drafter probabilities: after linear drafts vs token by token");
    return 0;
}

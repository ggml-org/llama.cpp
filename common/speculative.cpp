#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "ngram-resync.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// LLAMA_SPEC_DRAFT_MATCH_TARGET=1 (default 0, only with --spec-draft-sampling probabilistic): the draft distribution q
// uses the request's top-k and top-p (as well as its temperature) in the target's order (top-k, top-p, temperature)
// instead of a fixed top-10, and the draft's backend top-k (if backend sampling is on) widens from 10 to
// SPEC_MATCH_BACKEND_TOP_K so the CPU top-k / top-p see enough candidates
static bool spec_match_target() {
    static const bool on = [] { const char * e = getenv("LLAMA_SPEC_DRAFT_MATCH_TARGET"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

static constexpr int32_t SPEC_MATCH_BACKEND_TOP_K = 40;

// LLAMA_SPEC_PROB_AUTO=1 (default 0, only with --spec-draft-sampling probabilistic): the MTP draft chain is no longer
// switched off for the whole process; a slot that verifies by match (no result_q: the server sets it only for a
// temperature > 0 task, slot.use_spec_rejection) drafts the argmax as in greedy mode and may chain / be staggered,
// while a sampled slot (result_q set) keeps the step-by-step probabilistic draft
static bool spec_prob_auto() {
    static const bool on = [] { const char * e = getenv("LLAMA_SPEC_PROB_AUTO"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k
// (unless LLAMA_SPEC_DRAFT_MATCH_TARGET=1: then top_k and top_p carry over as well).
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed,
        int32_t top_k = 0,
        float top_p = 1.0f) {
    if (spec_match_target()) {
        if (cfg.size() != smpls.size()) {
            const size_t n_old = cfg.size();
            cfg.resize(smpls.size());
            for (size_t i = n_old; i < cfg.size(); ++i) {
                cfg[i].temp = NAN;
            }
        }
        auto & cur = cfg[seq_id];
        if (cur.temp == temp && cur.seed == seed && cur.top_k == top_k && cur.top_p == top_p) {
            return;
        }
        cur.temp  = temp;
        cur.seed  = seed;
        cur.top_k = top_k;
        cur.top_p = top_p;

        common_params_sampling sparams;
        sparams.no_perf  = false;
        sparams.top_k    = top_k;
        sparams.top_p    = top_p;
        sparams.temp     = temp;
        sparams.seed     = seed == LLAMA_DEFAULT_SEED ? seed : seed ^ 0x85ebca6bu;
        sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE };

        smpls[seq_id].reset(common_sampler_init(model, sparams));
        return;
    }

    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    // arc/read-gemm: prompt tokens still to come per sequence after the batch of the next process() call
    // (common_speculative_set_prompt_remaining; empty / 0 = unknown)
    std::vector<int32_t> prompt_remaining;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // LLAMA_RS_STRIDE: see common_speculative_set_replay
    virtual void set_replay(llama_seq_id /*seq_id*/, int32_t /*n_replay*/, llama_pos /*pos*/) {}

    // stagger-chain: MTP draft chain state for the server's stagger policy (only the MTP drafter answers)
    virtual bool mtp_chain_ready(llama_seq_id /*seq_id*/, int32_t /*n_max*/) const { return false; }
    virtual bool mtp_chain_stats(llama_seq_id /*seq_id*/, common_speculative_chain_stats & /*out*/) const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed, dp.top_k, dp.top_p);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // LLAMA_RS_STRIDE (set_replay; all zero without it): rows the next batch of a sequence starts with before its
    // sampled token (accepted tokens the target decodes again), and the same for the batch processed last. Those rows
    // are still in the draft context (the server removes only what follows the last accepted token there), so the
    // catch-up skips them, and verify_h row replay_cur + N is the Nth accepted draft token
    std::vector<int32_t> replay_next;
    std::vector<int32_t> replay_cur;
    std::vector<llama_pos> replay_pos; // position the announced replay starts at (-1: any)

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    // arc/read-gemm (LLAMA_SPEC_MTP_SKIP_PROMPT): sequences whose draft memory has a gap before the next decoded batch
    std::vector<bool> mtp_gap;
    size_t            mtp_skipped_batches = 0;
    size_t            mtp_skipped_tokens  = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows
    // G3c' (LLAMA_MTP_MERGE=1): verify rows held back from process() until draft()
    bool merge_on = false;
    struct deferred_rows {
        std::vector<llama_token> tok;
        std::vector<llama_pos>   pos;
        std::vector<float>       h;      // n rows x n_embd, the hidden row each token is paired with
        int32_t                  n_keep = -1; // rows to keep after accept(); -1 = unknown (keep all)
    };
    std::vector<deferred_rows> deferred;

    // LLAMA_MTP_HEAD_STATS=path: how often each id was the draft head's top-1, written as "id count" lines (most
    // frequent first) every 4096 draft steps and at exit; a run without LLAMA_MTP_HEAD_SHORTLIST gives the input
    // for LLAMA_MTP_HEAD_SHORTLIST=path (llama_model::mtp_draft_head_init)
    std::string           head_stats_path;
    std::vector<uint32_t> head_stats;
    uint64_t              head_stats_n = 0;

    // LLAMA_MTP_CHAIN=1 (llama_set_mtp_chain): the steps of one sequence's draft as one decode of the draft context.
    // LLAMA_MTP_CHAIN_CHECK=1 also runs the step-by-step loop after it and counts draft tokens that differ.
    bool     chain_on       = false;
    bool     chain_check    = false;
    bool     chain_suppress = false; // the check's step-by-step rerun
    uint64_t chain_calls    = 0;     // chained decodes
    uint64_t chain_steps    = 0;     // steps decoded in them
    uint64_t chain_used     = 0;     // draft tokens taken from chain rows
    uint64_t chain_ends_tie = 0;     // the chain fed another token than the host chose (equal logits)
    uint64_t chain_ends_emb = 0;     // the chosen token has no row in the device embedding table
    uint64_t chain_fail     = 0;     // set or decode failed: step-by-step instead
    uint64_t chain_chk_tok  = 0;     // check: draft tokens compared
    uint64_t chain_chk_diff = 0;     // check: positions that differ (incl. a length difference)

    // stagger-chain: per-sequence chain counters (common_speculative_mtp_chain_stats) and a refusal latch
    std::vector<common_speculative_chain_stats> chain_per_seq;
    bool chain_refused = false; // llama_set_mtp_chain refused a chain: this context / model cannot run one

    bool mtp_chain_ready(llama_seq_id seq_id, int32_t n_max) const override {
        if (!chain_on || chain_refused || (params.probabilistic && !spec_prob_auto()) || seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        // as draft_cap() without LLAMA_MTP_NMAX_LONG (that one needs the draft position; a shorter cap of 2+ still chains)
        int cap = std::min(adapt_cap(seq_id), (int) params.n_max);
        if (n_max > 0) {
            cap = std::min(cap, (int) n_max);
        }
        return cap >= 2;
    }

    common_speculative_chain_stats & chain_seq_stats(llama_seq_id seq_id) {
        if ((size_t) seq_id >= chain_per_seq.size()) {
            chain_per_seq.resize((size_t) seq_id + 1);
        }
        return chain_per_seq[seq_id];
    }

    bool mtp_chain_stats(llama_seq_id seq_id, common_speculative_chain_stats & out) const override {
        if (!chain_on || seq_id < 0 || (size_t) seq_id >= chain_per_seq.size()) {
            return false;
        }
        out = chain_per_seq[seq_id];
        return true;
    }

    void chain_log(const char * when) const {
        if (!chain_on || chain_calls == 0) {
            return;
        }
        SPC_WRN("MTP draft chain (%s): %llu chained decodes, %llu steps, %llu draft tokens from them, ended early: %llu "
                "tie, %llu no embedding row, %llu failed; check: %llu tokens compared, %llu differ\n", when,
                (unsigned long long) chain_calls, (unsigned long long) chain_steps, (unsigned long long) chain_used,
                (unsigned long long) chain_ends_tie, (unsigned long long) chain_ends_emb, (unsigned long long) chain_fail,
                (unsigned long long) chain_chk_tok, (unsigned long long) chain_chk_diff);
    }

    // LLAMA_MTP_DCHAIN=1 (arc/draft-chain, off by default; llama_mtp_dchain_*): the draft passes of all drafting
    // sequences are decoded one after the other without a host wait in between; the cards pick each pass's token (the
    // argmax across the vocabulary split) and feed the next pass. One wait and a few bytes read back per draft. A pass
    // with a tie at the top, a NaN or a missing record ends the chain: the step-by-step loop below redoes it, so the
    // draft tokens are those of the loop. Greedy drafting without p_min only.
    // LLAMA_MTP_DCHAIN_CHECK=1 reruns every chained draft step by step and counts differing draft tokens (the loop's
    // tokens are kept). LLAMA_MTP_DCHAIN_PMIN=<p> (chain only): a sequence's draft stops before the first token whose
    // probability (softmax over the whole vocabulary) is below p; the passes behind it were computed for nothing, but
    // no verify row is spent on them.
    bool     dchain_on        = false;
    bool     dchain_check     = false;
    bool     dchain_suppress  = false; // the check's step-by-step rerun
    float    dchain_pmin      = 0.0f;
    int      dchain_fail0     = 0;     // chains whose first decode failed in a row
    uint64_t dchain_calls     = 0;     // chained drafts
    uint64_t dchain_passes    = 0;     // passes decoded in them
    uint64_t dchain_tokens    = 0;     // draft tokens taken from them
    uint64_t dchain_cut_tie   = 0;     // ended at a pass whose maximum was not unique
    uint64_t dchain_cut_other = 0;     // ended at a pass with a NaN or without a record
    uint64_t dchain_cut_fed   = 0;     // the cards fed another token than the host read
    uint64_t dchain_fail      = 0;     // a decode of a chain failed
    uint64_t dchain_stops     = 0;     // confidence stops (LLAMA_MTP_DCHAIN_PMIN)
    uint64_t dchain_chk_tok   = 0;     // check: draft tokens compared
    uint64_t dchain_chk_diff  = 0;     // check: positions that differ (incl. a length difference)
    int64_t  dchain_wait_us   = 0;     // host time in the one wait per chain

    void dchain_log(const char * when) const {
        if (dchain_calls == 0) {
            return;
        }
        SPC_WRN("MTP dchain (%s): %llu chained drafts, %llu passes, %llu draft tokens from them, wait %.3f ms per draft | ended "
                "early: %llu tie, %llu NaN / no record, %llu fed mismatch, %llu failed decodes | confidence stops %llu | check: "
                "%llu tokens compared, %llu differ\n", when,
                (unsigned long long) dchain_calls, (unsigned long long) dchain_passes, (unsigned long long) dchain_tokens,
                dchain_wait_us / 1000.0 / (double) dchain_calls,
                (unsigned long long) dchain_cut_tie, (unsigned long long) dchain_cut_other, (unsigned long long) dchain_cut_fed,
                (unsigned long long) dchain_fail, (unsigned long long) dchain_stops,
                (unsigned long long) dchain_chk_tok, (unsigned long long) dchain_chk_diff);
    }

    // LLAMA_MTP_POS_STATS=1 (arc/draft-chain, off by default; counters only): per sequence and request, how often draft
    // position k was put to the test (positions 1..k-1 accepted) and how often it passed, also split by the draft
    // head's top probability at that position (the draft sampler's p: softmax over its top-10). One line per request,
    // printed when the next request starts on the sequence and at exit.
    static constexpr int PS_MAX  = 16;
    static constexpr int PS_BINS = 8;
    bool ps_on = false;
    struct pos_stats {
        uint64_t cycles = 0;
        uint64_t drafted = 0;
        uint64_t accepted = 0;
        uint64_t tested[PS_MAX + 1] = {};
        uint64_t passed[PS_MAX + 1] = {};
        uint64_t bin_t[PS_MAX + 1][PS_BINS] = {};
        uint64_t bin_p[PS_MAX + 1][PS_BINS] = {};
        float    p[PS_MAX + 1] = {}; // top probability of each position of the cycle being verified
    };
    std::vector<pos_stats> ps;

    static int ps_bin(float p) {
        static const float edge[PS_BINS - 1] = { 0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.99f };
        int b = 0;
        while (b < PS_BINS - 1 && p >= edge[b]) {
            b++;
        }
        return b;
    }

    void ps_note_p(llama_seq_id seq_id, size_t k, float p) {
        if (ps_on && (size_t) seq_id < ps.size() && k >= 1 && k <= (size_t) PS_MAX) {
            ps[seq_id].p[k] = p;
        }
    }

    void ps_accept(llama_seq_id seq_id, int n_drafted, int n_accepted) {
        if (!ps_on || (size_t) seq_id >= ps.size() || n_drafted <= 0) {
            return;
        }
        auto & s = ps[seq_id];
        s.cycles++;
        s.drafted  += (uint64_t) n_drafted;
        s.accepted += (uint64_t) std::min(n_accepted, n_drafted);
        const int n_d = std::min(n_drafted, PS_MAX);
        for (int k = 1; k <= n_d; ++k) {
            if (n_accepted >= k - 1) {
                const int b = ps_bin(s.p[k]);
                s.tested[k]++;
                s.bin_t[k][b]++;
                if (n_accepted >= k) {
                    s.passed[k]++;
                    s.bin_p[k][b]++;
                }
            }
        }
    }

    void ps_log(llama_seq_id seq_id, const char * when) {
        if (!ps_on || (size_t) seq_id >= ps.size() || ps[seq_id].cycles == 0) {
            return;
        }
        auto & s = ps[seq_id];
        std::string line = string_format("MTP pos stats (%s) seq %d: cycles %llu drafted %llu accepted %llu |", when, (int) seq_id,
                (unsigned long long) s.cycles, (unsigned long long) s.drafted, (unsigned long long) s.accepted);
        for (int k = 1; k <= PS_MAX && s.tested[k] > 0; ++k) {
            line += string_format(" k%d %llu/%llu", k, (unsigned long long) s.passed[k], (unsigned long long) s.tested[k]);
        }
        line += " || by top p (<0.3 <0.5 <0.7 <0.8 <0.9 <0.95 <0.99 >=0.99), passed/tested:";
        for (int k = 1; k <= PS_MAX && s.tested[k] > 0; ++k) {
            line += string_format(" k%d", k);
            for (int b = 0; b < PS_BINS; ++b) {
                line += string_format(" %llu/%llu", (unsigned long long) s.bin_p[k][b], (unsigned long long) s.bin_t[k][b]);
            }
            line += " ;";
        }
        SPC_WRN("%s\n", line.c_str());
        s = pos_stats{};
    }

    // the number of tokens the step-by-step loop drafts for this sequence when no step falls below p_min
    int draft_cap(llama_seq_id seq_id, const common_speculative_draft_params & dp) const {
        static const int nmax_long_ctx = std::getenv("LLAMA_MTP_NMAX_LONG_CTX") ? std::atoi(std::getenv("LLAMA_MTP_NMAX_LONG_CTX")) : 0;
        static const int nmax_long     = std::getenv("LLAMA_MTP_NMAX_LONG")     ? std::atoi(std::getenv("LLAMA_MTP_NMAX_LONG"))     : 0;
        const int n_max_cur = (nmax_long_ctx > 0 && nmax_long > 0 && dp.pos0 >= nmax_long_ctx)
                ? std::min(params.n_max, nmax_long) : params.n_max;
        int cap = std::min(adapt_cap(seq_id), n_max_cur);
        if (dp.n_max > 0) {
            cap = std::min(cap, dp.n_max);
        }
        return cap;
    }

    void head_stats_write() const {
        if (head_stats_path.empty() || head_stats_n == 0) {
            return;
        }
        std::vector<int32_t> order;
        for (size_t id = 0; id < head_stats.size(); ++id) {
            if (head_stats[id] > 0) {
                order.push_back((int32_t) id);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return head_stats[a] > head_stats[b]; });
        const std::string tmp = head_stats_path + ".tmp";
        {
            std::ofstream f(tmp);
            if (!f) {
                return;
            }
            f << "# draft head top-1 counts: " << head_stats_n << " draft steps, " << order.size() << " distinct ids\n";
            for (int32_t id : order) {
                f << id << ' ' << head_stats[id] << '\n';
            }
        }
        std::rename(tmp.c_str(), head_stats_path.c_str());
    }

    // append the kept deferred rows of every sequence to batch (no outputs); returns rows added
    int32_t take_deferred() {
        int32_t added = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) deferred.size(); ++seq_id) {
            auto & d = deferred[seq_id];
            const int32_t n = (int32_t) d.tok.size();
            if (n == 0) {
                continue;
            }
            const int32_t keep = d.n_keep < 0 ? n : std::min(d.n_keep, n);
            // stale rows (the server truncated or reused the draft memory since they were deferred) no longer
            // continue the sequence: drop them (drafts only affect speed)
            const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
            if (pmax != d.pos[0] - 1) {
                ggml_trace("mgx", seq_id, (int64_t) d.pos[0] - 1 - pmax);
                d.tok.clear(); d.pos.clear(); d.h.clear(); d.n_keep = -1;
                continue;
            }
            for (int32_t r = 0; r < keep; ++r) {
                const int32_t idx = batch.add(d.tok[r], d.pos[r], seq_id, false);
                batch.set_embd_state(idx, { d.h.data() + (size_t) r * n_embd, 1, (size_t) n_embd });
                added++;
            }
            d.tok.clear(); d.pos.clear(); d.h.clear(); d.n_keep = -1;
        }
        return added;
    }

    // decode whatever is deferred on its own (used before an immediate-decode batch or when nothing drafts)
    bool flush_deferred() {
        batch.clear();
        if (take_deferred() == 0) {
            return true;
        }
        ggml_trace("mgf", batch.size(), 0);
        const int32_t rc = llama_process(params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        batch.clear();
        if (rc != 0) {
            // not fatal: the rows only feed the drafter
            SPC_WRN("G3c': flush of deferred draft rows failed rc=%d, dropped\n", (int) rc);
        }
        return true;
    }

    // LLAMA_MTP_NSW=lo,hi,win,up,down (arc/draft-chain, off by default): two draft lengths that change rarely. On this
    // box every change of the verify width rebuilds the target graph (~21 ms), so a per-step length (p-min) loses. Each
    // request starts at lo; every win verified steps the share f of steps whose first lo drafts were all accepted decides:
    // lo -> hi if f >= up, hi -> lo if f < down. While more than one sequence drafts, the cap is lo.
    bool     nsw_on   = false;
    int      nsw_lo   = 3;
    int      nsw_hi   = 6;
    int      nsw_win  = 32;
    float    nsw_up   = 0.60f;
    float    nsw_down = 0.45f;
    std::vector<int32_t> nsw_len;   // current length per sequence
    std::vector<int32_t> nsw_steps; // verified steps in the current window
    std::vector<int32_t> nsw_hits;  // of them, steps with the first lo drafts accepted
    uint64_t nsw_n_up = 0, nsw_n_down = 0, nsw_steps_hi = 0, nsw_steps_all = 0;

    void nsw_reset(llama_seq_id seq_id) {
        if (!nsw_on || seq_id < 0 || seq_id >= (llama_seq_id) nsw_len.size()) {
            return;
        }
        nsw_len[seq_id]   = nsw_lo;
        nsw_steps[seq_id] = 0;
        nsw_hits[seq_id]  = 0;
    }

    void nsw_accept(llama_seq_id seq_id, int n_drafted, int n_accepted) {
        if (!nsw_on || n_drafted < nsw_lo) {
            return;
        }
        nsw_steps_all++;
        if (nsw_len[seq_id] == nsw_hi) {
            nsw_steps_hi++;
        }
        nsw_steps[seq_id]++;
        nsw_hits[seq_id] += n_accepted >= nsw_lo ? 1 : 0;
        if (nsw_steps[seq_id] >= nsw_win) {
            const float f = (float) nsw_hits[seq_id] / (float) nsw_steps[seq_id];
            if (nsw_len[seq_id] == nsw_lo && f >= nsw_up) {
                nsw_len[seq_id] = nsw_hi;
                nsw_n_up++;
            } else if (nsw_len[seq_id] == nsw_hi && f < nsw_down) {
                nsw_len[seq_id] = nsw_lo;
                nsw_n_down++;
            }
            nsw_steps[seq_id] = 0;
            nsw_hits[seq_id]  = 0;
        }
    }

    // G9 (LLAMA_MTP_ADAPT=1): per sequence, adapt_acc[k] estimates P(draft position k accepted | position k - 1 accepted)
    static constexpr int ADAPT_MAX = 15;
    bool  adapt_on = false;
    float adapt_p  = 0.62f;
    std::vector<float>    adapt_acc;     // n_seq x (ADAPT_MAX + 1), index 1..n_max used
    std::vector<int32_t>  adapt_drafted; // tokens drafted for the sequence in the cycle being verified
    std::vector<uint32_t> adapt_cycles;
    std::vector<int32_t>  adapt_len;     // current draft length of the sequence
    std::vector<uint32_t> adapt_since;   // cycles since the length last changed
    uint32_t adapt_dwell = 32;
    uint32_t adapt_probe = 64;
    uint32_t adapt_burst = 8;
    int32_t  adapt_start = 2;      // length a request starts with
    int32_t  adapt_multi = 2;      // cap while more than one sequence is drafting
    int      adapt_n_active = 1;   // sequences drafting in the current draft() call
    uint32_t adapt_first = 48;     // cycle of a period at which its probe burst starts (8: faster on pure code, slow on code + prose)
    float    adapt_init  = 0.5f;   // starting estimate of the positions above the start length
    float    adapt_margin = 0.04f; // a change of length must promise this much
    // cost of a cycle by draft length, relative to length 1 (dense-on-B65 recipe, 13 Nov 2026: 1 / 2 / 3 measured)
    float    adapt_cost[ADAPT_MAX + 1] = { 1.0f, 1.0f, 1.275f, 1.45f, 1.65f, 1.85f, 2.05f, 2.25f, 2.45f, 2.65f, 2.85f, 3.05f, 3.25f, 3.45f, 3.65f, 3.85f };

    // position of the sequence inside its probe period, shifted so that a burst covers [period - burst, period)
    uint32_t adapt_phase(llama_seq_id seq_id) const {
        const uint32_t burst = std::min(adapt_burst, adapt_probe);
        return (adapt_cycles[seq_id] + adapt_probe - std::min(adapt_first, adapt_probe - burst) - burst) % adapt_probe;
    }

    // new request on this sequence: optimistic start, fresh estimates
    void adapt_reset(llama_seq_id seq_id) {
        if (!adapt_on || seq_id < 0 || seq_id >= (llama_seq_id) adapt_len.size()) {
            return;
        }
        float * acc = adapt_acc.data() + (size_t) seq_id * (ADAPT_MAX + 1);
        for (int k = 0; k <= ADAPT_MAX; ++k) {
            acc[k] = k > adapt_start ? adapt_init : 0.7f;
        }
        adapt_len[seq_id]     = std::min<int32_t>(std::min<int32_t>(adapt_start, params.n_max), ADAPT_MAX);
        adapt_since[seq_id]   = 0;
        adapt_cycles[seq_id]  = 0;
        adapt_drafted[seq_id] = 0;
    }

    bool adapt_in_burst(llama_seq_id seq_id) const {
        return adapt_probe > 0 && adapt_phase(seq_id) >= adapt_probe - std::min(adapt_burst, adapt_probe);
    }

    // how many tokens to draft for this sequence now
    int adapt_cap(llama_seq_id seq_id) const {
        const int n_max_p = std::min<int>(params.n_max, ADAPT_MAX);
        if (nsw_on && !adapt_on && seq_id >= 0 && seq_id < (llama_seq_id) nsw_len.size()) {
            return std::min<int>(params.n_max, adapt_n_active > 1 ? nsw_lo : nsw_len[seq_id]);
        }
        if (!adapt_on) {
            return params.n_max;
        }
        int cap = adapt_len[seq_id];
        if (cap < n_max_p && adapt_in_burst(seq_id)) {
            cap++; // probe burst: refresh the estimate of the first position that is skipped
        }
        if (adapt_n_active > 1) {
            cap = std::min<int>(cap, adapt_multi); // several sessions: the Radeon pays for every extra verify token
        }
        return cap;
    }

    // after a verify: move the length by one step if the estimates say so and it has been held long enough
    void adapt_step(llama_seq_id seq_id) {
        const int n_max_p = std::min<int>(params.n_max, ADAPT_MAX);
        const float * acc = adapt_acc.data() + (size_t) seq_id * (ADAPT_MAX + 1);
        adapt_since[seq_id]++;
        const int len = adapt_len[seq_id];
        // expected tokens per unit of cycle cost at draft length L
        auto rate = [&](int L) {
            float tokens = 1.0f, joint = 1.0f;
            for (int k = 1; k <= L; ++k) {
                joint *= acc[k];
                tokens += joint;
            }
            return tokens / adapt_cost[std::min(L, ADAPT_MAX)];
        };
        // up: right after a probe burst (adapt_cycles was already advanced past it)
        const bool burst_end = adapt_probe > 0 && adapt_phase(seq_id) == 0;
        if (burst_end && len < n_max_p && rate(len + 1) > rate(len) * (1.0f + adapt_margin)) {
            adapt_len[seq_id] = len + 1;
            adapt_since[seq_id] = 0;
            return;
        }
        // down: after the dwell, outside a burst
        if (adapt_since[seq_id] >= adapt_dwell && !adapt_in_burst(seq_id) && len > 1 &&
            rate(len - 1) > rate(len) * (1.0f + adapt_margin)) {
            adapt_len[seq_id] = len - 1;
            adapt_since[seq_id] = 0;
        }
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(spec_match_target() && this->params.probabilistic ? SPEC_MATCH_BACKEND_TOP_K : 10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // LLAMA_DEV_TOPK=1 (arc/decode-step-2, off by default): the draft head's logits stay on the cards, each card lists
        // its slice's candidates (llama_set_logits_topk, at least LLAMA_DEV_TOPK_K = 16 per card) and the draft samplers
        // take them when LLAMA_SAMPLE_PREFILTER=1 can prove the selection unchanged; =2 also the target's verify rows
        // (at least 32 per card). Without LLAMA_SAMPLE_PREFILTER every row is read back on demand (slower, same tokens).
        if (const char * e = getenv("LLAMA_DEV_TOPK"); e != nullptr && atoi(e) > 0) {
            const char * ek = getenv("LLAMA_DEV_TOPK_K");
            const int    kd = ek ? std::max(1, atoi(ek)) : 16;
            llama_set_logits_topk(ctx_dft, kd);
            if (atoi(e) >= 2) {
                llama_set_logits_topk(ctx_tgt, std::max(kd, 32));
            }
            SPC_INF("LLAMA_DEV_TOPK=%d: device candidate lists for the draft rows%s (k per card %d)\n", atoi(e),
                    atoi(e) >= 2 ? " and the verify rows" : "", kd);
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        {
            // G9: acceptance-driven draft length
            const char * e = getenv("LLAMA_MTP_ADAPT");
            adapt_on = e && atoi(e) != 0 && this->params.n_max > 1;
            const char * p = getenv("LLAMA_MTP_ADAPT_P");
            adapt_p = p ? (float) atof(p) : 0.62f;
            adapt_acc.assign((size_t) n_seq * (ADAPT_MAX + 1), 0.7f);
            adapt_drafted.assign(n_seq, 0);
            adapt_cycles.assign(n_seq, 0);
            adapt_len.assign(n_seq, std::min<int32_t>(2, this->params.n_max));
            adapt_since.assign(n_seq, 0);
            if (const char * d = getenv("LLAMA_MTP_ADAPT_DWELL")) { adapt_dwell = (uint32_t) std::max(1, atoi(d)); }
            if (const char * r = getenv("LLAMA_MTP_ADAPT_PROBE")) { adapt_probe = (uint32_t) std::max(0, atoi(r)); }
            if (const char * b = getenv("LLAMA_MTP_ADAPT_BURST")) { adapt_burst = (uint32_t) std::max(1, atoi(b)); }
            if (const char * s0 = getenv("LLAMA_MTP_ADAPT_START")) { adapt_start = (int32_t) std::max(1, atoi(s0)); }
            if (const char * f0 = getenv("LLAMA_MTP_ADAPT_FIRST")) { adapt_first = (uint32_t) std::max(0, atoi(f0)); }
            if (const char * i0 = getenv("LLAMA_MTP_ADAPT_INIT"))  { adapt_init  = (float) atof(i0); }
            if (const char * g0 = getenv("LLAMA_MTP_ADAPT_MARGIN")) { adapt_margin = (float) atof(g0); }
            if (const char * c0 = getenv("LLAMA_MTP_ADAPT_COST")) {
                // "c1,c2,c3,...": cycle cost by draft length
                int k = 1;
                for (const char * q = c0; *q != 0 && k <= ADAPT_MAX; ++k) {
                    char * end = nullptr;
                    const float v = strtof(q, &end);
                    if (end == q) {
                        break;
                    }
                    if (v > 0.0f) {
                        adapt_cost[k] = v;
                    }
                    q = (*end == ',') ? end + 1 : end;
                }
            }
            if (const char * m0 = getenv("LLAMA_MTP_ADAPT_MULTI")) { adapt_multi = (int32_t) std::max(1, atoi(m0)); }
            adapt_len.assign(n_seq, std::min<int32_t>(std::min<int32_t>(adapt_start, this->params.n_max), ADAPT_MAX));
            if (adapt_on) {
                SPC_TRC("G9: acceptance-driven draft length, 1..%d, threshold %.2f (LLAMA_MTP_ADAPT=1)\n", this->params.n_max, adapt_p);
            }
        }
        if (const char * e = getenv("LLAMA_MTP_NSW"); e && *e && !adapt_on) {
            int lo = 3, hi = 6, win = 32; float up = 0.60f, down = 0.45f;
            const int n = sscanf(e, "%d,%d,%d,%f,%f", &lo, &hi, &win, &up, &down);
            if (n >= 1 && lo >= 1 && hi > lo && hi <= this->params.n_max && win >= 1) {
                nsw_on = true; nsw_lo = lo; nsw_hi = hi; nsw_win = win; nsw_up = up; nsw_down = down;
                nsw_len.assign(n_seq, lo);
                nsw_steps.assign(n_seq, 0);
                nsw_hits.assign(n_seq, 0);
                SPC_WRN("LLAMA_MTP_NSW: draft length %d or %d, window %d steps, up at %.2f, down below %.2f, %d while several sequences draft\n",
                        lo, hi, win, (double) up, (double) down, lo);
            } else {
                SPC_WRN("LLAMA_MTP_NSW=%s: off (needs lo,hi,win,up,down with 1 <= lo < hi <= --spec-draft-n-max %d)\n", e, this->params.n_max);
            }
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        replay_next.assign(n_seq, 0);
        replay_cur.assign(n_seq, 0);
        replay_pos.assign(n_seq, -1);

        i_last.assign(n_seq, -1);
        deferred.assign(n_seq, {});
        {
            const char * e = getenv("LLAMA_MTP_MERGE");
            merge_on = e && atoi(e) != 0 && !is_mem_shared && !chain_heads;
            if (merge_on) {
                SPC_TRC("%s", "G3c': draft catch-up merged into draft step 0 (LLAMA_MTP_MERGE=1)\n");
            }
        }
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        // (LLAMA_MTP_MERGE=1 defers host rows, so it keeps them on the host: the device-row path is not combined with it)
        // LLAMA_MTP_DEV_ROWS=0 keeps the hidden rows on the host (default: on the device, as upstream).
        // Ryzen AI Max+ APU, Radeon + Arc Pro B65 dense split, 18 Nov 2026: the device rows cost ~1.7 % of generation speed there.
        // LLAMA_MTP_HEAD_DEVICE (draft head + MTP block on another card than the target's LM head): the target's rows sit
        // on the LM head's card, so by default the catch-up takes them from the host (as LLAMA_MTP_DEV_ROWS=0) instead of
        // reading them across cards inside the draft graph; LLAMA_MTP_DEV_ROWS=1 still forces the device rows.
        static const bool dev_rows_env = [] {
            const char * e = getenv("LLAMA_MTP_DEV_ROWS");
            const char * h = getenv("LLAMA_MTP_HEAD_DEVICE");
            if (!e && h && *h) {
                SPC_WRN("LLAMA_MTP_HEAD_DEVICE=%s: target hidden rows go through the host (LLAMA_MTP_DEV_ROWS=0 implied)\n", h);
                return false;
            }
            return !e || atoi(e) != 0;
        }();
        if (!is_mem_shared && !chain_heads && !merge_on && dev_rows_env) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");

        {
            const char * ec = getenv("LLAMA_MTP_CHAIN");
            const char * ek = getenv("LLAMA_MTP_CHAIN_CHECK");
            chain_on    = ec && atoi(ec) != 0 && !is_mem_shared && !chain_heads && !merge_on && this->params.n_max > 1;
            chain_check = chain_on && ek && atoi(ek) != 0;
            chain_per_seq.assign(n_seq, common_speculative_chain_stats{});
            if (chain_on) {
                SPC_WRN("MTP draft chain on (LLAMA_MTP_CHAIN=1)%s\n", chain_check ? ", with the step-by-step check" : "");
            }
        }

        if (const char * e = getenv("LLAMA_MTP_DCHAIN"); e && atoi(e) != 0) {
            const char * ek = getenv("LLAMA_MTP_DCHAIN_CHECK");
            const char * ep = getenv("LLAMA_MTP_DCHAIN_PMIN");
            if (is_mem_shared || chain_heads || merge_on || this->params.n_max < 2 || this->params.p_min > 0.0f) {
                SPC_WRN("%s", "LLAMA_MTP_DCHAIN: off (needs a single MTP head, no LLAMA_MTP_MERGE, n-max >= 2, no p-min)\n");
            } else if (!llama_mtp_dchain_init(ctx_dft)) {
                SPC_WRN("%s", "LLAMA_MTP_DCHAIN: off (the draft context cannot chain, see the line above)\n");
            } else {
                dchain_on    = true;
                dchain_check = ek && atoi(ek) != 0;
                dchain_pmin  = ep ? (float) atof(ep) : 0.0f;
                SPC_WRN("LLAMA_MTP_DCHAIN=1: draft passes chained on the cards%s, confidence stop %.3f\n",
                        dchain_check ? ", with the step-by-step check" : "", (double) dchain_pmin);
            }
        }

        if (const char * e = getenv("LLAMA_MTP_POS_STATS"); e && atoi(e) != 0) {
            ps_on = true;
            ps.assign(n_seq, pos_stats{});
            SPC_WRN("%s", "- draft acceptance per position is counted (LLAMA_MTP_POS_STATS)\n");
        }

        if (const char * hs = getenv("LLAMA_MTP_HEAD_STATS"); hs && *hs) {
            head_stats_path = hs;
            head_stats.assign(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt))), 0);
            SPC_WRN("- draft head top-1 counts to %s (LLAMA_MTP_HEAD_STATS)\n", hs);
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        head_stats_write();
        chain_log("end");
        dchain_log("end");
        if (nsw_on) {
            SPC_WRN("LLAMA_MTP_NSW (end): %llu steps, %llu at length %d, %llu switches up, %llu down\n",
                    (unsigned long long) nsw_steps_all, (unsigned long long) nsw_steps_hi, nsw_hi,
                    (unsigned long long) nsw_n_up, (unsigned long long) nsw_n_down);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) ps.size(); ++seq_id) {
            ps_log(seq_id, "end");
        }
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        ps_log(seq_id, "request"); // LLAMA_MTP_POS_STATS: the previous request of this sequence
        adapt_reset(seq_id); // G9: every request starts optimistic
        nsw_reset(seq_id);   // LLAMA_MTP_NSW: every request starts at lo
        if (seq_id >= 0 && seq_id < (llama_seq_id) deferred.size()) {
            deferred[seq_id] = {};
        }
        if (seq_id >= 0 && seq_id < (llama_seq_id) replay_next.size()) {
            // LLAMA_RS_STRIDE: a replay announced for a batch that never came (the request ended) is void
            replay_next[seq_id] = 0;
            replay_cur[seq_id]  = 0;
            replay_pos[seq_id]  = -1;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // LLAMA_RS_STRIDE: the rows of this batch that are tokens decoded again (0 without set_replay)
        // (eldfix1) only for the batch the replay was announced for: it must start at replay_pos and hold at least one
        // row after the replayed ones (the sampled token); anything else voids it (a stale replay of an ended request
        // skipped every row of the next request's first prompt batch: empty draft batch, rc=-1, HTTP 500)
        bool any_replay = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0) {
                int32_t r = replay_next[seq_id];
                if (r > 0) {
                    const int32_t n_rows_seq = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                    const llama_pos p_beg    = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                    if ((replay_pos[seq_id] >= 0 && p_beg != replay_pos[seq_id]) || r >= n_rows_seq) {
                        SPC_WRN("LLAMA_RS_STRIDE: replay of %d rows announced for seq %d at pos %d voided (batch starts at %d with %d rows)\n",
                                (int) r, (int) seq_id, (int) replay_pos[seq_id], (int) p_beg, (int) n_rows_seq);
                        r = 0;
                    }
                }
                replay_cur[seq_id]  = r;
                replay_next[seq_id] = 0;
                replay_pos[seq_id]  = -1;
                any_replay |= r > 0;
            }
        }

        // arc/stack-1126: LLAMA_SPEC_MTP_SKIP_PROMPT after the LLAMA_RS_STRIDE replay bookkeeping above
        // arc/read-gemm: LLAMA_SPEC_MTP_SKIP_PROMPT=<tokens> (0 / unset = off). A prompt batch that ends at least <tokens>
        // before the end of its prompt (every sequence in the batch) is not decoded by the draft head: the draft block
        // attends only to its window (LLAMA_MTP_DRAFT_WINDOW), so cache entries that far back are never read again.
        // The last target row still goes to pending_h, so the first token of the next decoded batch gets its real
        // input. When decoding resumes, the sequence's draft memory is cleared first (positions must stay consecutive).
        // Not with a shared memory, device rows or LLAMA_MTP_MERGE.
        {
            static const int32_t skip_min = [] { const char * e = getenv("LLAMA_SPEC_MTP_SKIP_PROMPT"); return (int32_t) (e ? atoi(e) : 0); }();
            if (mtp_gap.size() < (size_t) n_seq) {
                mtp_gap.assign(n_seq, false);
            }
            // only for a windowed draft block whose window fits into the kept tail
            static const int32_t dft_window = [] { const char * e = getenv("LLAMA_MTP_DRAFT_WINDOW"); return (int32_t) (e ? atoi(e) : 0); }();
            bool skip = skip_min > 0 && dft_window > 0 && dft_window <= skip_min && !is_mem_shared && !dev_rows && !merge_on &&
                        batch_in.has_token() && !batch_in.has_embd();
            for (llama_seq_id seq_id = 0; skip && seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                if ((size_t) seq_id >= prompt_remaining.size() || prompt_remaining[seq_id] < skip_min) {
                    skip = false;
                }
            }
            if (skip) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_end[seq_id]);
                    std::memcpy(pending_h[seq_id].data(), h, row_bytes);
                    verify_h_rows[seq_id] = 0;
                    mtp_gap[seq_id] = true;
                }
                mtp_skipped_batches++;
                mtp_skipped_tokens += (size_t) n_tokens;
                if (mtp_skipped_batches == 1 || mtp_skipped_batches % 200 == 0) {
                    SPC_INF("LLAMA_SPEC_MTP_SKIP_PROMPT: %zu prompt batches (%zu tokens) not decoded by the draft head so far\n",
                            mtp_skipped_batches, mtp_skipped_tokens);
                }
                return true;
            }
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0 && mtp_gap[seq_id]) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    mtp_gap[seq_id] = false;
                }
            }
        }

        // G3c': small generation batches are held back and decoded together with draft step 0
        bool defer = merge_on && batch_in.has_token() && !batch_in.has_embd() && !any_replay;
        if (defer) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_end[seq_id] >= 0 && i_batch_end[seq_id] - i_batch_beg[seq_id] + 1 > this->params.n_max + 1) {
                    defer = false;
                }
            }
            for (int k = 0; defer && k < n_tokens; ++k) {
                if (batch_in.tokens[k].id == LLAMA_TOKEN_NULL) {
                    defer = false;
                }
            }
        }
        if (merge_on && !defer) {
            if (!flush_deferred()) {
                return false;
            }
        }
        if (defer) {
            // an earlier deferral of a sequence in this batch was never consumed by draft(): decode those first,
            // before any of this batch's rows are stored
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0 && !deferred[seq_id].tok.empty()) {
                    if (!flush_deferred()) {
                        return false;
                    }
                    break;
                }
            }
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                auto & d = deferred[seq_id];
                for (int k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                    const auto & t = batch_in.tokens[k];
                    const float * h_row = k == i_batch_beg[seq_id] ? pending_h[seq_id].data() : h_tgt + (size_t) (k - 1) * n_embd;
                    d.tok.push_back(t.id);
                    d.pos.push_back(t.pos[0]);
                    d.h.insert(d.h.end(), h_row, h_row + n_embd);
                }
                d.n_keep = -1;
            }
            ggml_trace("mgd", n_tokens, 0);
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared && !defer) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            // gen-overlap r3: the per-sequence rows start after the ACTIVE lane's batch rows (= n_batch on lane 0)
            const int32_t row0_seq = dev_rows ? llama_get_embeddings_nextn_seq_row0(ctx_tgt) : n_batch_tgt;
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= row0_seq && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, row0_seq + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // LLAMA_RS_STRIDE: the first replay_cur rows of the sequence are accepted tokens that only the target
                // decodes again; the draft context still holds them. The row after them pairs with the h row before
                // it (k - 1) of this target decode, as every row but the first one of a sequence does
                if (k < i_batch_beg[seq_id] + replay_cur[seq_id]) {
                    continue;
                }

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? row0_seq + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers && batch.size() > 0; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();
        const int32_t n_merged = merge_on ? take_deferred() : 0;
        if (n_merged > 0) {
            ggml_trace("mgm", n_merged, 0);
        }

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed, dp.top_k, dp.top_p);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        if (n_drafting == 0 && n_merged > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("G3c': decode of deferred draft rows failed rc=%d\n", (int) rc);
            }
            batch.clear();
        }

        adapt_n_active = n_drafting;

        // LLAMA_MTP_CHAIN: one decode for all steps of one greedy drafting sequence; the step-by-step loop below
        // continues where the chain ended early (a tie between the device argmax and the host's choice, or a token
        // without a device embedding row), so the drafts are those of the loop
        llama_seq_id chain_seq  = -1;
        llama_pos    chain_pos0 = 0;
        if (chain_on && !chain_suppress && n_drafting == 1 && n_merged == 0 && !(params.probabilistic && !spec_prob_auto())) {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (drafting[s]) {
                    chain_seq = s;
                }
            }
            auto & dp = dparams[chain_seq];
            const int L = draft_cap(chain_seq, dp);
            if (dp.result_q != nullptr || L < 2 || !llama_set_mtp_chain(ctx_dft, L)) {
                if (dp.result_q == nullptr && L >= 2) {
                    chain_refused = true; // the context or the model cannot run a chain (fixed at load)
                }
                chain_seq = -1;
            } else {
                chain_pos0 = dp.pos0;
                // token 0 (id_last, pending_h) is in the batch; steps 1..L-1 get placeholders the graph replaces
                for (int t = 1; t < L; ++t) {
                    const int32_t idx = batch.add(dp.id_last, dp.pos0 + t, chain_seq, true);
                    batch.set_embd_state(idx, { pending_h[chain_seq].data(), 1, (size_t) n_embd });
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                llama_set_mtp_chain(ctx_dft, 0);
                batch.clear();
                chain_calls++;
                chain_seq_stats(chain_seq).n_chain++;
                if (rc != 0) {
                    // the failed ubatch's cells were removed by the decode; draft step by step from token 0
                    chain_fail++;
                    chain_seq_stats(chain_seq).n_early++;
                    chain_seq_stats(chain_seq).n_fail++;
                    SPC_WRN("MTP draft chain: decode failed rc=%d, step by step instead\n", (int) rc);
                    const int32_t idx = batch.add(dp.id_last, dp.pos0, chain_seq, true);
                    batch.set_embd_state(idx, { pending_h[chain_seq].data(), 1, (size_t) n_embd });
                    i_last[chain_seq] = idx;
                } else {
                    chain_steps += L;
                    std::vector<int32_t> fed(L, -1);
                    {
                        // the one wait for the card per chained draft (stagger-chain: counted per sequence)
                        const int64_t t_fed0 = ggml_time_us();
                        llama_get_mtp_chain_fed(ctx_dft, fed.data(), L);
                        chain_seq_stats(chain_seq).wait_us += ggml_time_us() - t_fed0;
                    }

                    auto * smpl   = smpls[chain_seq].get();
                    auto & result = *dp.result;
                    int  j_last   = L - 1; // the last step whose input was right (its KV cell stays)
                    bool resume   = false;
                    for (int j = 0; j < L; ++j) {
                        common_sampler_sample(smpl, ctx_dft, j, true);
                        const auto * cur_p = common_sampler_get_candidates(smpl, true);

                        if (!head_stats_path.empty() && cur_p->size > 0) {
                            const llama_token top = cur_p->data[0].id;
                            if (top >= 0 && (size_t) top < head_stats.size()) {
                                head_stats[top]++;
                            }
                            if (++head_stats_n % 4096 == 0) {
                                head_stats_write();
                            }
                        }

                        const llama_token id = cur_p->data[0].id;
                        if (cur_p->data[0].p < params.p_min) {
                            j_last = j; // the loop decoded step j, then stopped
                            break;
                        }
                        common_sampler_accept(smpl, id, true);
                        result.push_back(id);
                        adapt_drafted[chain_seq] = (int32_t) result.size();
                        ps_note_p(chain_seq, result.size(), cur_p->data[0].p);
                        chain_used++;

                        if ((int) result.size() >= L) {
                            j_last = j;
                            break;
                        }
                        if (fed[j] != id) {
                            // step j + 1 was fed another token: continue step by step from here
                            (fed[j] < 0 ? chain_ends_emb : chain_ends_tie)++;
                            chain_seq_stats(chain_seq).n_early++;
                            j_last = j;
                            resume = true;
                            const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, j);
                            const int32_t idx = batch.add(id, dp.pos0 + j + 1, chain_seq, true);
                            batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                            i_last[chain_seq] = idx;
                            i = j + 1;
                            break;
                        }
                    }
                    // the cells of the steps after j_last hold what the step-by-step loop never decodes
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), chain_seq, dp.pos0 + j_last + 1, -1);
                    if (!resume) {
                        drafting[chain_seq] = false;
                        n_drafting--;
                    }
                    if (chain_calls % 256 == 0) {
                        chain_log("running");
                    }
                }
            }
        }

        // LLAMA_MTP_DCHAIN (arc/draft-chain): all passes of this draft, for every drafting sequence, without a host wait
        // in between. Pass 0 is in the batch (id_last + pending_h per sequence); the later passes get placeholders that
        // the cards replace. The loop below continues where the chain ended (a flagged pass, a failed decode, or a
        // sequence whose cap is larger than the chain).
        std::vector<llama_seq_id> dchain_seqs; // the sequences of this call's chain (empty: no chain)
        if (dchain_on && !dchain_suppress && chain_seq < 0 && n_drafting > 0 && n_merged == 0 && !params.probabilistic) {
            int  L  = llama_n_batch(ctx_dft);
            bool ok = true;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (drafting[s]) {
                    ok = ok && dparams[s].result_q == nullptr;
                    L  = std::min(L, draft_cap(s, dparams[s]));
                }
            }
            L = std::min(L, 16);
            if (ok && L >= 2 && llama_mtp_dchain_begin(ctx_dft, L)) {
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (drafting[s]) {
                        dchain_seqs.push_back(s);
                    }
                }
                const std::vector<int> idx0 = i_last; // the batch index of each sequence's token, the same in every pass
                dchain_calls++;
                int n_dec = 0;
                for (int p = 0; p < L; ++p) {
                    if (p > 0) {
                        batch.clear();
                        bool same = true;
                        for (llama_seq_id s : dchain_seqs) {
                            auto & dp = dparams[s];
                            const int32_t idx = batch.add(dp.id_last, dp.pos0 + p, s, true);
                            batch.set_embd_state(idx, { pending_h[s].data(), 1, (size_t) n_embd });
                            same = same && idx == idx0[s];
                        }
                        if (!same) {
                            break;
                        }
                    }
                    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        dchain_fail++; // the failed pass left no cells
                        break;
                    }
                    n_dec++;
                }
                {
                    // the one wait for the cards per chained draft
                    const int64_t t_w0  = ggml_time_us();
                    const int     n_rec = llama_mtp_dchain_end(ctx_dft);
                    dchain_wait_us += ggml_time_us() - t_w0;
                    n_dec = std::min(n_dec, n_rec);
                }
                batch.clear();
                dchain_passes += (uint64_t) n_dec;
                if (n_dec == 0) {
                    if (++dchain_fail0 >= 3) {
                        dchain_on = false;
                        SPC_WRN("%s", "LLAMA_MTP_DCHAIN: the first pass could not be chained three times in a row: off\n");
                    }
                } else {
                    dchain_fail0 = 0;
                }

                // n_ok: the passes whose tokens stand for every sequence
                std::vector<std::vector<llama_mtp_dchain_tok>> tok(n_dec, std::vector<llama_mtp_dchain_tok>(n_seq, llama_mtp_dchain_tok{ -1, -2, 0.0f, 4 }));
                std::vector<std::vector<const float *>>        hrow(n_dec, std::vector<const float *>(n_seq, nullptr));
                int n_ok = n_dec;
                for (int p = 0; p < n_ok; ++p) {
                    for (llama_seq_id s : dchain_seqs) {
                        auto & t = tok[p][s];
                        if (!llama_mtp_dchain_get(ctx_dft, p, idx0[s], &t, &hrow[p][s]) || t.flags != 0 || t.id < 0 || hrow[p][s] == nullptr) {
                            // a tie at the top, a NaN or no record: the step-by-step loop decides this pass
                            ((t.flags & 2) != 0 && (t.flags & 5) == 0 ? dchain_cut_tie : dchain_cut_other)++;
                            n_ok = p;
                            break;
                        }
                        if (p + 1 < n_dec && t.fed != t.id) {
                            // the cards fed the next pass another token than the one read here: it does not stand
                            dchain_cut_fed++;
                            n_ok = std::min(n_ok, p + 1);
                        }
                    }
                }

                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id s : dchain_seqs) {
                    auto & dp     = dparams[s];
                    auto & result = *dp.result;
                    auto * smpl   = smpls[s].get();
                    int  n_take  = n_ok;
                    bool stopped = false;
                    for (int p = 0; p < n_ok && dchain_pmin > 0.0f; ++p) {
                        if (tok[p][s].p < dchain_pmin) {
                            n_take  = p;
                            stopped = true;
                            dchain_stops++;
                            break;
                        }
                    }
                    for (int p = 0; p < n_take; ++p) {
                        const llama_token id = tok[p][s].id;
                        if (!head_stats_path.empty() && id >= 0 && (size_t) id < head_stats.size()) {
                            head_stats[id]++;
                            if (++head_stats_n % 4096 == 0) {
                                head_stats_write();
                            }
                        }
                        common_sampler_accept(smpl, id, true);
                        result.push_back(id);
                        ps_note_p(s, result.size(), tok[p][s].p);
                        dchain_tokens++;
                    }
                    adapt_drafted[s] = (int32_t) result.size();
                    if (stopped) {
                        // as the loop with p_min: pass n_take was decoded, then the draft stopped: its cell stays
                        llama_memory_seq_rm(mem_dft, s, dp.pos0 + n_take + 1, -1);
                        drafting[s] = false;
                        n_drafting--;
                        continue;
                    }
                    if (n_ok < n_dec) {
                        // the cells of the passes that do not stand
                        llama_memory_seq_rm(mem_dft, s, dp.pos0 + n_ok, -1);
                    }
                    if (n_ok >= draft_cap(s, dp)) {
                        drafting[s] = false;
                        n_drafting--;
                        continue;
                    }
                    // the loop goes on with pass n_ok of this sequence
                    const llama_token tk  = n_ok == 0 ? dp.id_last : tok[n_ok - 1][s].id;
                    const float *     h   = n_ok == 0 ? pending_h[s].data() : hrow[n_ok - 1][s];
                    const int32_t     idx = batch.add(tk, dp.pos0 + n_ok, s, true);
                    batch.set_embd_state(idx, { h, 1, (size_t) n_embd });
                    i_last[s] = idx;
                }
                i = n_ok;
                if (dchain_calls % 512 == 0) {
                    dchain_log("running");
                }
            }
        }

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                if (!head_stats_path.empty() && cur_p->size > 0) {
                    const llama_token top = cur_p->data[0].id;
                    if (top >= 0 && (size_t) top < head_stats.size()) {
                        head_stats[top]++;
                    }
                    if (++head_stats_n % 4096 == 0) {
                        head_stats_write();
                    }
                }

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);
                adapt_drafted[seq_id] = (int32_t) result.size();
                ps_note_p(seq_id, result.size(), cur_p->data[0].p);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                // LLAMA_MTP_NMAX_LONG_CTX / LLAMA_MTP_NMAX_LONG: a shorter draft past a context length (opt-in)
                static const int nmax_long_ctx = std::getenv("LLAMA_MTP_NMAX_LONG_CTX") ? std::atoi(std::getenv("LLAMA_MTP_NMAX_LONG_CTX")) : 0;
                static const int nmax_long     = std::getenv("LLAMA_MTP_NMAX_LONG")     ? std::atoi(std::getenv("LLAMA_MTP_NMAX_LONG"))     : 0;
                const int n_max_cur = (nmax_long_ctx > 0 && nmax_long > 0 && dp.pos0 >= nmax_long_ctx)
                        ? std::min(params.n_max, nmax_long) : params.n_max;

                // three draft-length caps, the smallest wins: n_max_cur (Flash Next line: shorter draft past a context
                // length), adapt_cap() (GLM line, LLAMA_MTP_ADAPT: acceptance-driven; params.n_max when off) and
                // dp.n_max (27B line: per-call cap)
                const int cap_cur = std::min(adapt_cap(seq_id), n_max_cur);
                if (cap_cur <= (int) result.size() || (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }

        // LLAMA_MTP_DCHAIN_CHECK=1: the same drafts step by step from token 0; their tokens and cells are the ones kept
        if (dchain_check && !dchain_seqs.empty()) {
            std::vector<llama_tokens> chained(n_seq);
            for (llama_seq_id s : dchain_seqs) {
                auto & dp = dparams[s];
                chained[s] = *dp.result;
                dp.result->clear();
                llama_memory_seq_rm(llama_get_memory(ctx_dft), s, dp.pos0, -1);
            }
            dchain_suppress = true;
            draft(dparams);
            dchain_suppress = false;
            for (llama_seq_id s : dchain_seqs) {
                const llama_tokens & ref = *dparams[s].result;
                // with a confidence stop the chained draft is a prefix of the loop's
                const size_t n = dchain_pmin > 0.0f ? chained[s].size() : std::max(chained[s].size(), ref.size());
                for (size_t k = 0; k < n; ++k) {
                    dchain_chk_tok++;
                    if (k >= chained[s].size() || k >= ref.size() || chained[s][k] != ref[k]) {
                        dchain_chk_diff++;
                    }
                }
            }
        }

        // LLAMA_MTP_CHAIN_CHECK=1: the same draft step by step from token 0; its tokens and cells are the ones kept
        if (chain_check && chain_seq >= 0) {
            auto & dp = dparams[chain_seq];
            const llama_tokens chained = *dp.result;
            dp.result->clear();
            llama_memory_seq_rm(llama_get_memory(ctx_dft), chain_seq, chain_pos0, -1);
            chain_suppress = true;
            draft(dparams);
            chain_suppress = false;
            const llama_tokens & ref = *dp.result;
            const size_t n = std::max(chained.size(), ref.size());
            for (size_t k = 0; k < n; ++k) {
                chain_chk_tok++;
                if (k >= chained.size() || k >= ref.size() || chained[k] != ref[k]) {
                    chain_chk_diff++;
                }
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (adapt_on && !is_other && adapt_drafted[seq_id] > 0) {
            // G9: position k was put to the test if k - 1 drafts were accepted; it passed if k were
            float * acc = adapt_acc.data() + (size_t) seq_id * (ADAPT_MAX + 1);
            const int n_d = std::min<int>(adapt_drafted[seq_id], ADAPT_MAX);
            for (int k = 1; k <= n_d; ++k) {
                if ((int) n_accepted >= k - 1) {
                    acc[k] = 0.9f * acc[k] + 0.1f * ((int) n_accepted >= k ? 1.0f : 0.0f);
                }
            }
            adapt_cycles[seq_id]++;
            adapt_step(seq_id);
        }
        if (ps_on && !is_other) {
            ps_accept(seq_id, adapt_drafted[seq_id], (int) n_accepted);
        }
        if (nsw_on && !is_other) {
            nsw_accept(seq_id, adapt_drafted[seq_id], (int) n_accepted);
        }
        adapt_drafted[seq_id] = 0;

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        // LLAMA_RS_STRIDE: the verify rows start after replay_cur rows of tokens decoded again (0 without set_replay)
        const int32_t i_h = std::min<int32_t>(n_accepted + replay_cur[seq_id], n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);

        if (merge_on && !deferred[seq_id].tok.empty()) {
            deferred[seq_id].n_keep = (int32_t) n_accepted + 1; // the previously sampled token + accepted drafts
        }
    }

    void set_replay(llama_seq_id seq_id, int32_t n_replay, llama_pos pos) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        replay_next[seq_id] = std::max(0, n_replay);
        replay_pos[seq_id]  = replay_next[seq_id] > 0 ? pos : -1;
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;

        // LLAMA_NGRAM_MOD_RAMP: current cap on the draft length (doubles after a fully accepted draft, back to the
        // start value after a draft of which less than half was accepted)
        int n_cap = 0;

        // LLAMA_NGRAM_MOD_COOL: rounds left without n-gram drafts, and the current streak of missed drafts
        int n_cool = 0;
        int n_miss = 0;

        // LLAMA_NGRAM_MOD_RESYNC: the source-aligned key that keeps a copy going across edit points
        common_ngram_resync rs;
    };

    std::vector<seq_info> sinfos;

    // LLAMA_NGRAM_MOD_RAMP=N (0 = off): start with drafts of N tokens and double up to n_max while they are accepted in
    // full. A long draft that the model does not follow costs a whole verify batch (B70: ~4 ms per token); with the ramp
    // a divergence costs N tokens and a real copy reaches n_max after a few rounds.
    const int ramp_start = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_RAMP"); return e ? std::max(0, atoi(e)) : 0; }();
    // LLAMA_NGRAM_MOD_RAMP_MULT=M (default 2, the doubling above): the factor of the ramp. Where a verify batch costs
    // little per token and much per batch (very long drafts through the prompt-size kernels), 4 or 8 reaches n_max in
    // fewer batches
    const int ramp_mult = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_RAMP_MULT"); return e ? std::max(2, atoi(e)) : 2; }();
    // LLAMA_NGRAM_MOD_COOL=K (0 = off): after a draft of which less than half was accepted, hand out no n-gram draft for
    // K rounds (the next drafter in the list works meanwhile); K doubles with each further miss in a row (up to 16 K)
    // and the streak ends with a fully accepted draft. For text that resembles, but does not repeat, earlier text.
    const int cool_rounds = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_COOL"); return e ? std::max(0, atoi(e)) : 0; }();
    // LLAMA_NGRAM_MOD_RESYNC=T (0 = off): copy drafting across edit points (common/ngram-resync.h). After a draft that
    // followed the source for a while is rejected at a token, the drafter follows the source behind that token and
    // drafts from it again as soon as the text is seen to join it (2 or more tokens in a row), instead of waiting until
    // the last n_match tokens of the text match again; T = draft rounds to wait for that at one edit point (6 is a good
    // value; the other drafter works meanwhile). A draft counts as a copy when LLAMA_NGRAM_MOD_RESYNC_RUN drafted
    // tokens (default 16) were accepted in a row up to the rejection. LLAMA_NGRAM_MOD_RESYNC_BLIND=B (default 0): the
    // first round after an edit point drafts B tokens on the guess that one token replaced one token.
    // With the switch the drafter applies the caller's draft limit itself, so the ramp and the statistics see the
    // length that was really verified.
    const int resync_tries = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_RESYNC"); return e ? std::max(0, atoi(e)) : 0; }();
    const int resync_run   = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_RESYNC_RUN"); return e ? std::max(1, atoi(e)) : 16; }();
    const int resync_blind = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_RESYNC_BLIND"); return e ? std::max(0, atoi(e)) : 0; }();
    // LLAMA_NGRAM_MOD_SOFT=S (0 = off; with LLAMA_NGRAM_MOD_RAMP): a soft cap below n_max. The ramp stops at S until a draft
    // of at least S tokens was fully accepted, and a partly accepted draft longer than S sends it back to S (a rejection
    // under half still goes back to the ramp start). For n_max 255 on verbatim copies without the long rejected drafts
    // of edits with scattered changes.
    const int ramp_soft = [] { const char * e = std::getenv("LLAMA_NGRAM_MOD_SOFT"); return e ? std::max(0, atoi(e)) : 0; }();

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;
        sinfo.n_cap = ramp_start;
        sinfo.n_cool = 0;
        sinfo.n_miss = 0;
        sinfo.rs.reset();

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;
        if (resync_tries > 0) {
            sinfo.rs.on_no_draft();
        }

        if (sinfo.n_cool > 0) {
            sinfo.n_cool--;
            return;
        }

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    if (resync_tries > 0) {
                        // LLAMA_NGRAM_MOD_RESYNC: the text itself gives no draft; behind an edit point of a copy the
                        // source-aligned key does (at the ramp's current length, within the caller's limit)
                        size_t cap = ramp_start > 0 ? (size_t) std::max(sinfo.n_cap, ramp_start) : (size_t) params.n_max;
                        if (dparams.n_max > 0) {
                            cap = std::min(cap, (size_t) dparams.n_max);
                        }
                        common_ngram_resync::tokens probe;
                        if (sinfo.rs.draft_probe(mod, prompt.data(), cur_len, dparams.id_last, cap, (size_t) resync_blind, probe)) {
                            result.assign(probe.begin(), probe.end());
                            sinfo.n_draft_last = result.size();
                        }
                    }
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // LLAMA_NGRAM_MOD_RESYNC: the n tokens this draft continues
        const llama_tokens rs_key = resync_tries > 0 ? llama_tokens(result.begin(), result.begin() + n) : llama_tokens();

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // ramp: n_min was checked on the whole chain above; hand out only the current cap
        if (ramp_start > 0) {
            if (sinfo.n_cap <= 0) {
                sinfo.n_cap = ramp_start;
            }
            if (result.size() > (size_t) sinfo.n_cap) {
                result.resize(sinfo.n_cap);
            }
        }

        if (resync_tries > 0) {
            // the caller's limit is applied here, so that the length that is verified is known (see accept)
            if (dparams.n_max > 0 && result.size() > (size_t) dparams.n_max) {
                result.resize(dparams.n_max);
            }
            sinfo.rs.on_draft(rs_key.data(), n, result);
        }

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            // LLAMA_NGRAM_MOD_RESYNC: another drafter's draft ends a run of copied tokens
            if (resync_tries > 0 && !sinfos[seq_id].rs.active) {
                sinfos[seq_id].rs.run = 0;
            }
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // LLAMA_NGRAM_MOD_RESYNC: move the source-aligned key along the verified draft
        bool rs_edit = false;
        if (resync_tries > 0 && sinfo.n_draft_last > 0) {
            const auto ev = sinfo.rs.on_accept(n_accepted, (size_t) resync_run, resync_tries);
            if (ev == common_ngram_resync::EV_BLIND_MISS) {
                // a guess that came too early says nothing about the table or the ramp
                return;
            }
            // a draft that ends at an edit point of a copy is no sign of a bad table (the low-acceptance reset below)
            rs_edit = ev == common_ngram_resync::EV_EDIT;
        }

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (cool_rounds > 0) {
                if ((size_t) n_accepted >= sinfo.n_draft_last) {
                    sinfo.n_miss = 0;
                } else if (f_acc < 0.5) {
                    sinfo.n_miss = std::min(sinfo.n_miss + 1, 5);
                    sinfo.n_cool = cool_rounds << (sinfo.n_miss - 1);
                }
            }
            if (ramp_start > 0) {
                if ((size_t) n_accepted >= sinfo.n_draft_last) {
                    sinfo.n_cap = std::min<int>(params.n_max, std::max(sinfo.n_cap, ramp_start) * ramp_mult);
                    if (ramp_soft > 0 && sinfo.n_draft_last < (size_t) ramp_soft) {
                        sinfo.n_cap = std::min(sinfo.n_cap, ramp_soft);
                    }
                } else if (f_acc < 0.5) {
                    sinfo.n_cap = ramp_start;
                } else if (ramp_soft > 0 && sinfo.n_cap > ramp_soft) {
                    sinfo.n_cap = ramp_soft;
                }
            }
            if (f_acc < 0.25 && !rs_edit) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        // same for a draft kept off the GPUs (-devd none): an inherited -sm tensor with no devices fails to load
        if (n_devs == 1 || (n_devs == 0 && !params_spec.devices.empty())) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // LLAMA_MTP_CHAIN=1: a chained MTP draft decodes n_max steps of one sequence as n_max outputs
    {
        const char * e = getenv("LLAMA_MTP_CHAIN");
        if (e && atoi(e) != 0 && params_spec.n_max > 1) {
            result.n_outputs_max         = params.n_parallel * params_spec.n_max;
            result.n_outputs_max_per_seq = params_spec.n_max;
        }
    }

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;
    // 31 Oct 2026: LLAMA_MTP_UBATCH caps the micro-batch of the MTP draft context (it runs one layer; with -ub 2048
    // its compute buffer took ~5 GB on the second GPU)
    if (spec_mtp) {
        const char * e = getenv("LLAMA_MTP_UBATCH");
        const uint32_t ub = e ? (uint32_t) atoi(e) : 0u;
        if (ub > 0 && ub < cparams.n_ubatch) {
            cparams.n_ubatch = ub;
        }
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        // a draft head can leave out the embeddings and lm head and use the target's
        mparams.model_shared = model_tgt;

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    // the effective draft-sampling mode, once per server (only when one of its parts is on: the release log stays as it was)
    if (params.draft.probabilistic || spec_prob_auto() || spec_match_target()) {
        LOG_WRN("%s: draft sampling: probabilistic %s, LLAMA_SPEC_PROB_AUTO %d%s, LLAMA_SPEC_DRAFT_MATCH_TARGET %d%s\n", __func__,
                params.draft.probabilistic ? "on" : "off",
                (int) spec_prob_auto(),    spec_prob_auto()    && !params.draft.probabilistic ? " (no effect)" : "",
                (int) spec_match_target(), spec_match_target() && !params.draft.probabilistic ? " (no effect)" : "");
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_set_prompt_remaining(common_speculative * spec, llama_seq_id seq_id, int32_t n_remaining) {
    if (spec == nullptr || seq_id < 0) {
        return;
    }
    for (auto & impl : spec->impls) {
        if (impl->prompt_remaining.size() <= (size_t) seq_id) {
            impl->prompt_remaining.resize((size_t) seq_id + 1, 0);
        }
        impl->prompt_remaining[seq_id] = n_remaining;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
        // the hint is for this call only: a call site that does not set it never skips
        std::fill(impl->prompt_remaining.begin(), impl->prompt_remaining.end(), 0);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

enum common_speculative_type common_speculative_last_type(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || seq_id < 0 || (size_t) seq_id >= spec->impl_last.size() || spec->impl_last[seq_id] == nullptr) {
        return COMMON_SPECULATIVE_TYPE_NONE;
    }
    return spec->impl_last[seq_id]->type;
}

bool common_speculative_mtp_chain_ready(const common_speculative * spec, llama_seq_id seq_id, int32_t n_max) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl->mtp_chain_ready(seq_id, n_max)) {
            return true;
        }
    }
    return false;
}

bool common_speculative_mtp_chain_stats(const common_speculative * spec, llama_seq_id seq_id, common_speculative_chain_stats * out) {
    if (spec == nullptr || out == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl->mtp_chain_stats(seq_id, *out)) {
            return true;
        }
    }
    return false;
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_set_replay(common_speculative * spec, llama_seq_id seq_id, int32_t n_replay, llama_pos pos) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_replay(seq_id, n_replay, pos);
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}

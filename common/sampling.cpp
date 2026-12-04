#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// PF-SELECT-BEGIN
// LLAMA_SAMPLE_PREFILTER: out = every token whose biased logit (logit + its bias; bias sorted by token, unique) is >= the
// k-th largest biased logit, in token-id order, with its raw logit. false = not done (a NaN, fewer than k finite values,
// more ties at the threshold than 4k + 64): the caller then fills the whole vocabulary as before.
// One read of the logits computes the maxima of 64-token blocks; both passes then scan only blocks that can hold a candidate.
static bool common_sampler_topk_select(const float * logits, int n_vocab, int k,
                                       const std::vector<std::pair<llama_token, float>> & bias,
                                       std::vector<llama_token_data> & out,
                                       std::vector<std::pair<float, llama_token>> & h,
                                       std::vector<float> & bmax) {
    if (k <= 0 || k >= n_vocab) {
        return false;
    }
    constexpr int B  = 64;
    const int     nb = (n_vocab + B - 1) / B;
    bmax.resize(nb);
    int bad = 0;
    for (int b = 0; b < nb; ++b) {
        const int a = b * B;
        const int e = std::min(n_vocab, a + B);
        if (e - a == B) {
            // eight independent lanes: the compiler emits packed max / compare without fast-math
            float m8[8];
            int   n8[8];
            for (int l = 0; l < 8; ++l) {
                m8[l] = logits[a + l];
                n8[l] = m8[l] != m8[l];
            }
            for (int i = a + 8; i < e; i += 8) {
                for (int l = 0; l < 8; ++l) {
                    const float v = logits[i + l];
                    m8[l] = v > m8[l] ? v : m8[l];
                    n8[l] |= v != v;
                }
            }
            float m = m8[0];
            for (int l = 1; l < 8; ++l) {
                m = m8[l] > m ? m8[l] : m;
                bad |= n8[l];
            }
            bad |= n8[0];
            bmax[b] = m;
        } else {
            float m = -INFINITY;
            for (int i = a; i < e; ++i) {
                const float v = logits[i];
                m = v > m ? v : m;
                bad |= v != v;
            }
            bmax[b] = m;
        }
    }
    if (bad) {
        return false;
    }
    // a block that holds a biased token gets the maximum of its biased values; -1 = no biased token in the block
    auto biased_block = [&](int b) -> size_t {
        const auto it = std::lower_bound(bias.begin(), bias.end(), std::make_pair((llama_token) (b * B), -INFINITY));
        return it != bias.end() && it->first < (b + 1) * B ? (size_t) (it - bias.begin()) : (size_t) -1;
    };
    for (size_t j = 0; j < bias.size(); ++j) {
        const int b = bias[j].first / B;
        if (j > 0 && bias[j - 1].first / B == b) {
            continue;
        }
        const int a = b * B;
        const int e = std::min(n_vocab, a + B);
        float     m = -INFINITY;
        size_t    q = j;
        for (int i = a; i < e; ++i) {
            float v = logits[i];
            if (q < bias.size() && bias[q].first == i) {
                v += bias[q++].second;
            }
            m = v > m ? v : m;
        }
        bmax[b] = m;
    }
    // pass 1: the k largest values (min-heap of (value, token))
    h.clear();
    const auto gt  = [](const std::pair<float, llama_token> & x, const std::pair<float, llama_token> & y) { return x.first > y.first; };
    float      thr = -INFINITY;
    auto push = [&](float v, llama_token id) {
        if ((int) h.size() < k) {
            h.emplace_back(v, id);
            std::push_heap(h.begin(), h.end(), gt);
            if ((int) h.size() == k) {
                thr = h.front().first;
            }
        } else if (v > thr) {
            std::pop_heap(h.begin(), h.end(), gt);
            h.back() = { v, id };
            std::push_heap(h.begin(), h.end(), gt);
            thr = h.front().first;
        }
    };
    // calls f(token, biased value) for every token of block b
    auto scan = [&](int b, auto && f) {
        const int a = b * B;
        const int e = std::min(n_vocab, a + B);
        size_t    q = bias.empty() ? (size_t) -1 : biased_block(b);
        if (q == (size_t) -1) {
            for (int i = a; i < e; ++i) {
                f(i, logits[i]);
            }
        } else {
            for (int i = a; i < e; ++i) {
                float v = logits[i];
                if (q < bias.size() && bias[q].first == i) {
                    v += bias[q++].second;
                }
                f(i, v);
            }
        }
    };
    for (int b = 0; b < nb; ++b) {
        if ((int) h.size() < k || bmax[b] > thr) {
            scan(b, [&](int i, float v) {
                if ((int) h.size() < k || v > thr) {
                    push(v, i);
                }
            });
        }
    }
    if ((int) h.size() < k || !std::isfinite(h.front().first)) {
        return false;
    }
    const float  t   = h.front().first;
    const size_t cap = (size_t) k * 4 + 64;
    // pass 2: every token at or above the threshold, in token-id order, with its raw logit
    out.clear();
    for (int b = 0; b < nb; ++b) {
        if (bmax[b] >= t) {
            scan(b, [&](int i, float v) {
                if (v >= t) {
                    out.push_back(llama_token_data{i, logits[i], 0.0f});
                }
            });
            if (out.size() > cap) {
                return false;
            }
        }
    }
    return true;
}
// PF-SELECT-END

// LLAMA_SAMPLE_PREFILTER counters (process-wide, only counted while the switch is set; read by the server)
static bool common_sampler_pf_switch() {
    static const bool on = [] { const char * e = getenv("LLAMA_SAMPLE_PREFILTER"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static std::atomic<int64_t> g_pf_count[COMMON_SAMPLER_PF_COUNT];
static void pf_count(int f) {
    g_pf_count[f].fetch_add(1, std::memory_order_relaxed);
}

bool common_sampler_prefilter_counts(int64_t * out, int n) {
    if (!common_sampler_pf_switch()) {
        return false;
    }
    for (int i = 0; i < n && i < COMMON_SAMPLER_PF_COUNT; ++i) {
        out[i] = g_pf_count[i].load(std::memory_order_relaxed);
    }
    return true;
}

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // LLAMA_SAMPLE_PREFILTER=1 (arc/decode-step, 23 Nov 2026; off by default): when the chain's first sampler that changes
    // anything is top-k (logit bias allowed before it, penalties / DRY / top-n-sigma only when they are no-ops, no
    // mirostat, no n_probs), set_logits hands the chain only the candidates whose biased logit is >= the k-th largest
    // (ties included, in token-id order, raw logits as before) instead of all n_vocab tokens. Top-k then picks the same k
    // tokens from them, so everything after it sees the same candidates. Skipped while a grammar is applied before the
    // chain or the reasoning budget forces a token. pf_k: -1 = not decided yet, 0 = off, > 0 = top_k.
    int32_t                                 pf_k = -1;
    std::vector<std::pair<llama_token, float>> pf_bias = {}; // biases the chain applies before top-k, sorted by token
    std::vector<std::pair<float, llama_token>> pf_heap = {};

    void pf_init(const llama_vocab * vocab) {
        pf_k = 0;
        pf_bias.clear();
        if (!common_sampler_pf_switch() || params.mirostat != 0 || params.top_k <= 0 || params.n_probs > 0) {
            return;
        }
        bool found = false;
        for (const auto t : params.samplers) {
            if (t == COMMON_SAMPLER_TYPE_TOP_K) {
                found = true;
                break;
            }
            const bool noop =
                (t == COMMON_SAMPLER_TYPE_PENALTIES   && (params.penalty_last_n == 0 ||
                    (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f))) ||
                (t == COMMON_SAMPLER_TYPE_DRY         && (params.dry_multiplier == 0.0f || params.dry_base < 1.0f || params.dry_penalty_last_n == 0)) ||
                (t == COMMON_SAMPLER_TYPE_TOP_N_SIGMA && params.top_n_sigma <= 0.0f);
            if (!noop) {
                return;
            }
        }
        if (!found) {
            return;
        }
        // the logit-bias sampler of common_sampler_init: user biases + the model's suppress tokens
        for (const auto & b : params.logit_bias) {
            pf_bias.emplace_back(b.token, b.bias);
        }
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            pf_bias.emplace_back(suppress[i], -INFINITY);
        }
        std::sort(pf_bias.begin(), pf_bias.end());
        pf_bias_nonpos = true;
        for (const auto & b : pf_bias) {
            pf_bias_nonpos = pf_bias_nonpos && b.second <= 0.0f;
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (size_t i = 0; i < pf_bias.size(); ++i) {
            // a token listed twice, or out of range, is applied in ways this copy does not model: stay off
            if (pf_bias[i].first < 0 || pf_bias[i].first >= n_vocab || (i > 0 && pf_bias[i].first == pf_bias[i - 1].first)) {
                pf_bias.clear();
                return;
            }
        }
        pf_k = params.top_k;
    }

    std::vector<float>                      pf_bmax = {};
    // what set_logits did with the last row (for the counters): 0 = not asked, 1 = prefiltered, 2 = off for this sampler,
    // 3 = asked but the selection fell back to the full vocabulary
    int                                     pf_outcome = 0;

    // LLAMA_DEV_TOPK: biases are all <= 0 (a biased value is never above its raw logit), so a candidate list that holds
    // every token whose raw logit is >= bound also holds every token whose biased value is >= any threshold >= bound
    bool                                    pf_bias_nonpos  = true;
    bool                                    pf_dev_fallback = false; // the last row had a device list but it was not used
    std::vector<float>                      pf_fin = {};

    // the selection of common_sampler_topk_select from a device candidate list: false = not provably the same
    bool pf_select_cand(int32_t n, const int32_t * ids, const float * vals, float bound) {
        const int k = pf_k;
        if (n < k) {
            return false;
        }
        pf_fin.clear();
        cur.clear();
        for (int32_t q = 0; q < n; ++q) {
            float v = vals[q];
            if (v != v) {
                return false;
            }
            const auto it = std::lower_bound(pf_bias.begin(), pf_bias.end(), std::make_pair((llama_token) ids[q], -INFINITY));
            if (it != pf_bias.end() && it->first == ids[q]) {
                v += it->second;
            }
            cur.push_back(llama_token_data{ ids[q], vals[q], v }); // p holds the biased value until the filter below
            if (std::isfinite(v)) {
                pf_fin.push_back(v);
            }
        }
        if ((int) pf_fin.size() < k) {
            return false;
        }
        std::nth_element(pf_fin.begin(), pf_fin.begin() + (k - 1), pf_fin.end(), std::greater<float>());
        const float t = pf_fin[k - 1];
        if (!std::isfinite(t) || t < bound) {
            return false;
        }
        size_t m = 0;
        for (size_t q = 0; q < cur.size(); ++q) {
            if (cur[q].p >= t) {
                cur[m++] = llama_token_data{ cur[q].id, cur[q].logit, 0.0f };
            }
        }
        cur.resize(m);
        if (cur.size() > (size_t) k * 4 + 64) {
            return false;
        }
        std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.id < b.id; });
        return true;
    }

    bool pf_select(const float * logits, int n_vocab) {
        return common_sampler_topk_select(logits, n_vocab, pf_k, pf_bias, cur, pf_heap, pf_bmax);
    }

    void set_logits(struct llama_context * ctx, int idx, bool prefilter = false) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            if (prefilter) {
                if (pf_k < 0) {
                    pf_init(vocab);
                }
                // LLAMA_DEV_TOPK: the cards listed the row's candidates (llama_set_logits_topk); the same selection from
                // them when the list provably holds every token at or above the threshold, else the logits are read back
                int32_t             tk_n     = 0;
                const int32_t *     tk_ids   = nullptr;
                const float *       tk_vals  = nullptr;
                float               tk_bound = 0.0f;
                if (pf_k > 0 && pf_bias_nonpos && llama_get_logits_topk_ith(ctx, idx, &tk_n, &tk_ids, &tk_vals, &tk_bound)) {
                    if (pf_select_cand(tk_n, tk_ids, tk_vals, tk_bound)) {
                        cur_p = { cur.data(), cur.size(), -1, false };
                        pf_outcome = 4;
                        return;
                    }
                    pf_dev_fallback = true;
                }
            }
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            if (prefilter) {
                if (pf_k > 0 && pf_select(logits, n_vocab)) {
                    cur_p = { cur.data(), cur.size(), -1, false };
                    pf_outcome = 1;
                    return;
                }
                pf_outcome = pf_k > 0 ? 3 : 2;
            }
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
    dst->pf_k       = -1; // LLAMA_SAMPLE_PREFILTER: decided again from the copied params
}

void common_sampler_copy_keep_rng(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }
    const std::mt19937 rng = dst->rng;
    common_sampler_copy(src, dst);
    dst->rng = rng;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // LLAMA_SAMPLE_PREFILTER: not while a grammar runs before the chain or the reasoning budget forces a token
    // (both act on tokens outside the top-k); the grammar-rejection resample below always takes the full vocabulary
    const bool prefilter = gsmpl->pf_k != 0 &&
        !(grammar_first && grammar_should_apply(gsmpl)) &&
        !(rbudget && common_reasoning_budget_get_state(rbudget) == REASONING_BUDGET_FORCING);

    gsmpl->pf_outcome      = 0;
    gsmpl->pf_dev_fallback = false;
    gsmpl->set_logits(ctx, idx, prefilter);

    if (common_sampler_pf_switch()) {
        pf_count(COMMON_SAMPLER_PF_ROWS);
        if (!prefilter) {
            pf_count(gsmpl->pf_k == 0                         ? COMMON_SAMPLER_PF_OFF_SAMPLER :
                     grammar_first && grammar_should_apply(gsmpl) ? COMMON_SAMPLER_PF_OFF_GRAMMAR_FIRST :
                                                                COMMON_SAMPLER_PF_OFF_FORCING);
        } else if (gsmpl->pf_outcome == 1 || gsmpl->pf_outcome == 4) {
            pf_count(COMMON_SAMPLER_PF_DONE);
            if (gsmpl->pf_outcome == 4) {
                pf_count(COMMON_SAMPLER_PF_DONE_DEV);
            }
            if (grmr && grammar_should_apply(gsmpl)) {
                pf_count(llama_sampler_grammar_awaiting_trigger(grmr) ? COMMON_SAMPLER_PF_DONE_GRAMMAR_WAIT
                                                                      : COMMON_SAMPLER_PF_DONE_GRAMMAR_LIVE);
            }
        } else if (gsmpl->pf_outcome == 2) {
            pf_count(COMMON_SAMPLER_PF_OFF_SAMPLER);
        } else if (gsmpl->pf_outcome == 3) {
            pf_count(COMMON_SAMPLER_PF_FALLBACK);
        } else {
            pf_count(COMMON_SAMPLER_PF_OTHER); // backend-sampled candidates
        }
        if (gsmpl->pf_dev_fallback) {
            pf_count(COMMON_SAMPLER_PF_DEV_FALLBACK);
        }
    }

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    if (common_sampler_pf_switch()) {
        pf_count(prefilter ? COMMON_SAMPLER_PF_RESAMPLE_AFTER_PF : COMMON_SAMPLER_PF_RESAMPLE_OTHER);
    }
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            // as common_sampler_sample_and_accept_n: no draft tokens after an accepted EOG (not output, but kept in the context)
            if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx)), draft[i]) && i + 1 < draft.size()) {
                break;
            }
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

//
// greedy fast path (opt-in, see common_sampler_greedy_equivalent in sampling.h)
//

// sampler names without decoration: "+" / "-" in front of a backend-initialised sampler
// (llama_sampler_backend::get_name), "?" in front of the no-op placeholder (llama_sampler_init_empty)
static std::string common_sampler_base_name(const struct llama_sampler * smpl) {
    std::string name = llama_sampler_name(smpl);
    while (!name.empty() && (name[0] == '+' || name[0] == '-' || name[0] == '?')) {
        name.erase(0, 1);
    }
    return name;
}

bool common_sampler_greedy_equivalent(const struct common_sampler * gsmpl, const struct llama_vocab * vocab, std::vector<uint8_t> & mask, std::string * blocker) {
    const auto & p = gsmpl->params;

    auto block = [&](const std::string & why) {
        if (blocker) {
            *blocker = why;
        }
        return false;
    };

    // the grammar and the reasoning budget are checked per row (common_sampler_sample_and_accept_n_greedy_fast)
    char buf[256];
    auto fmt = [&](const char * f, auto... args) {
        snprintf(buf, sizeof(buf), f, args...);
        return std::string(buf);
    };

    if (p.backend_sampling) {
        return block("backend sampling");
    }
    if (p.n_probs > 0) {
        return block(fmt("n_probs (%d)", p.n_probs));
    }
    if (p.mirostat != 0) {
        return block(fmt("mirostat (version %d)", p.mirostat));
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    mask.assign(n_vocab, 0);

    const int n = llama_sampler_chain_n(gsmpl->chain);
    if (n == 0) {
        return block("empty chain");
    }
    {
        // temperature 0 with temperature last (the default order) ends the chain in greedy (common_sampler_init);
        // a negative temperature or top-k 1 not last ends it in dist, which draws from its RNG: not accepted
        const struct llama_sampler * s_last = llama_sampler_chain_get(gsmpl->chain, n - 1);
        const std::string last = common_sampler_base_name(s_last);
        if (last != "greedy" || llama_sampler_is_noop(s_last)) {
            return block(fmt("last sampler is %s (temp %g, dynatemp_range %g, top_k %d, n_probs %d)",
                    last.c_str(), p.temp, p.dynatemp_range, p.top_k, p.n_probs));
        }
    }

    for (int i = 0; i < n - 1; ++i) {
        const struct llama_sampler * s = llama_sampler_chain_get(gsmpl->chain, i);

        // a placeholder that init returned because its parameters make the sampler a no-op ("?penalties" etc.):
        // its apply does nothing, so it keeps every logit as it is
        if (llama_sampler_is_noop(s)) {
            continue;
        }

        const std::string name = common_sampler_base_name(s);

        if (name == "logit-bias") {
            // only -inf biases (the model's suppressed tokens, banned tokens): they mask tokens
            for (const auto & b : p.logit_bias) {
                if (b.bias != -INFINITY || b.token < 0 || b.token >= n_vocab) {
                    return block(fmt("logit-bias (token %d bias %g)", b.token, b.bias));
                }
                mask[b.token] = 1;
            }
            int32_t n_suppress = 0;
            const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
            for (int32_t k = 0; k < n_suppress; ++k) {
                if (suppress[k] >= 0 && suppress[k] < n_vocab) {
                    mask[suppress[k]] = 1;
                }
            }
        } else if (name == "penalties") {
            // llama_sampler_penalties::is_disabled: last_n == 0 || (repeat == 1 && freq == 0 && present == 0)
            if (!(p.penalty_last_n == 0 || (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f))) {
                return block(fmt("penalties (last_n %d, repeat %g, freq %g, present %g)",
                        p.penalty_last_n, p.penalty_repeat, p.penalty_freq, p.penalty_present));
            }
        } else if (name == "dry") {
            // llama_sampler_dry_apply returns at once: multiplier == 0 || base < 1 || penalty_last_n == 0
            if (!(p.dry_multiplier == 0.0f || p.dry_base < 1.0f || p.dry_penalty_last_n == 0)) {
                return block(fmt("dry (multiplier %g, base %g, penalty_last_n %d)",
                        p.dry_multiplier, p.dry_base, p.dry_penalty_last_n));
            }
        } else if (name == "xtc") {
            // llama_sample_xtc_apply returns before drawing from its RNG: probability <= 0 || threshold > 0.5
            // (|| size < 2); otherwise it can remove the top tokens
            if (!(p.xtc_probability <= 0.0f || p.xtc_threshold > 0.5f)) {
                return block(fmt("xtc (probability %g, threshold %g)", p.xtc_probability, p.xtc_threshold));
            }
        } else if (name == "typical") {
            // llama_sampler_typical_apply returns at once for p >= 1; otherwise it can drop the largest logit
            if (!(p.typ_p >= 1.0f)) {
                return block(fmt("typical (p %g)", p.typ_p));
            }
        } else if (name == "temp" || name == "temp-ext") {
            // temperature <= 0 (no dynamic range) keeps the first largest logit and sets the rest to -inf; a positive
            // temperature divides the logits, which can make two distinct largest values equal in float
            if (!(p.temp <= 0.0f && p.dynatemp_range <= 0.0f)) {
                return block(fmt("%s (temp %g, dynatemp_range %g)", name.c_str(), p.temp, p.dynatemp_range));
            }
        } else if (name == "top-k" || name == "top-p" || name == "min-p" || name == "top-n-sigma") {
            // filters that always keep the largest logit: top-k (k > 0 keeps the k largest, k <= 0 nothing),
            // top-p (the smallest prefix of the sorted list reaching p, at least one), min-p (p >= p_min * p_max),
            // top-n-sigma (logit >= max - n * sigma; n <= 0 nothing)
        } else {
            // infill, adaptive-p, mirostat, dist, anything else: not proven
            return block(name);
        }
    }

    return true;
}

// the unique largest unmasked logit, or LLAMA_TOKEN_NULL (tie, NaN, nothing finite)
static llama_token common_sampler_unique_argmax(const float * logits, int n_vocab, const std::vector<uint8_t> & mask) {
    float       best   = -INFINITY;
    llama_token id     = LLAMA_TOKEN_NULL;
    int         n_best = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float x = logits[i];
        if (x != x) {
            return LLAMA_TOKEN_NULL; // NaN: leave the row to the sampler
        }
        if (mask[i]) {
            continue;
        }
        if (x > best) {
            best   = x;
            id     = i;
            n_best = 1;
        } else if (x == best) {
            n_best++;
        }
    }
    if (n_best != 1 || best == -INFINITY) {
        return LLAMA_TOKEN_NULL;
    }
    return id;
}

// true if, for the next sampled token, the reasoning budget and the grammar leave the logits as they are:
// the budget only acts in its FORCING state (common_reasoning_budget_apply); the grammar acts only when
// grammar_should_apply() and it is not a lazy grammar still awaiting its trigger (llama_grammar_apply_impl)
static bool common_sampler_row_passthrough(struct common_sampler * gsmpl) {
    if (gsmpl->rbudget && common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_FORCING) {
        return false;
    }
    if (gsmpl->grmr && grammar_should_apply(gsmpl) && !llama_sampler_grammar_awaiting_trigger(gsmpl->grmr)) {
        return false;
    }
    return true;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_greedy_fast(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<uint8_t> & mask, int ids_mode,
        common_sampler_fast_stats & stats) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab   = llama_model_get_vocab(llama_get_model(ctx));
    const int           n_vocab = llama_vocab_n_tokens(vocab);
    GGML_ASSERT((int) mask.size() == n_vocab);

    llama_synchronize(ctx);

    // the device code of a row: a token id when the largest raw logit is unique and finite, no NaN in the row, and
    // the token is not masked; LLAMA_TOKEN_NULL otherwise
    auto device_id = [&](int idx) {
        const llama_token id = llama_get_argmax_ith(ctx, idx);
        return id != LLAMA_TOKEN_NULL && id >= 0 && id < n_vocab && !mask[id] ? id : LLAMA_TOKEN_NULL;
    };

    auto sample_row = [&](int idx) {
        const bool passthrough = common_sampler_row_passthrough(gsmpl);
        if (passthrough && ids_mode == 1) {
            const llama_token id = device_id(idx);
            if (id != LLAMA_TOKEN_NULL) {
                stats.n_fast++;
                stats.n_ids++;
                return id;
            }
        }
        llama_token id = LLAMA_TOKEN_NULL;
        if (passthrough) {
            const float * logits = llama_get_logits_ith(ctx, idx);
            id = logits != nullptr ? common_sampler_unique_argmax(logits, n_vocab, mask) : LLAMA_TOKEN_NULL;
            if (id != LLAMA_TOKEN_NULL) {
                stats.n_fast++;
            }
        }
        if (id == LLAMA_TOKEN_NULL) {
            stats.n_slow++;
            id = common_sampler_sample(gsmpl, ctx, idx, false);
        }
        if (passthrough && ids_mode == 2) {
            const llama_token id_dev = device_id(idx);
            if (id_dev != LLAMA_TOKEN_NULL) {
                stats.n_ids_check++;
                if (id_dev != id) {
                    stats.n_ids_tokdiff++;
                }
            }
        }
        return id;
    };

    // the same loop as common_sampler_sample_and_accept_n
    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = sample_row(idxs[i]);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = sample_row(idxs[i]);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}

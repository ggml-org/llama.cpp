#pragma once

#include "llama.h"

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct common_draft_tree_builder;
struct llama_litetree_scorer;
struct llama_tree_history_row;

// Request-local features used by the proposal network.
class common_litetree_history {
public:
    // Include the pending root after the prompt. commit() takes root, matches, then the bonus.
    void reset(const std::vector<llama_token> & prompt);
    void commit(const std::vector<llama_token> & tokens);
    bool observe_backend(llama_token parent, const llama_tree_history_row & row, int32_t n_vocab, float top_p);
    void observe_logits(llama_token parent, const float * logits, int32_t n_vocab, float top_p);
    void observe(llama_token parent, const llama_token * ids8, const float * probabilities8);
    void features(llama_token parent, const llama_token * ids20, float * out20) const;

private:
    struct row {
        std::array<llama_token, 8> ids{};
        std::array<int64_t, 8> last{};
        std::array<uint32_t, 8> count{};
        std::array<llama_token, 8> verifier_ids{};
        std::array<float, 8> verifier_p{};
    };
    std::unordered_map<llama_token, row> rows;
    int64_t clock = 0;
};

class common_litetree_head {
public:
    static constexpr int depth = 7, top_k = 20, slots = 21, nodes = 8;
    explicit common_litetree_head(llama_context * draft);

    int32_t vocab_size() const;

    // ids and logp are [7,20] in descending draft-logit order; logp uses the full vocabulary.
    // hidden is [7,n_embd], the final normalized input to the draft LM head. Optional Gumbels are [7,20].
    void propose(common_draft_tree_builder tree, llama_token root, const llama_token * ids, const float * logp,
            const float * hidden, const common_litetree_history & history, const float * gumbels = nullptr,
            int node_budget = nodes);

private:
    std::unique_ptr<llama_litetree_scorer, void (*)(llama_litetree_scorer *)> scorer;
    int32_t vocab;
    std::vector<float> token_bias, rank_bias, offsets, scale, outside_bias, same, alpha;
};

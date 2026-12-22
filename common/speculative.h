#pragma once

#include "llama.h"
#include "common.h"

#include <random>

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// Apply draft defaults and resolve the head from the GGUF when its local path is available.
void common_speculative_resolve_draft(common_params_speculative & params, const std::string & path = {});

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// Whether the current run needs per-token draft probabilities for suffix pruning.
bool common_speculative_has_ans(const common_speculative * spec);

// Whether an active drafter needs the target to sample on the host.
bool common_speculative_requires_host_sampling(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// Non-owning view of a proposal. Row 0 is the pending token, tokens[i] is row i + 1.
// A chain needs no parent table or copies of the drafter's output.
struct common_draft_tree {
    const llama_tokens & tokens;
    const std::vector<std::vector<llama_token_data>> * probs = nullptr;
    // Explicit trees include a root with parent -1. A missing table means parent(i) = i - 1.
    const std::vector<int32_t> * parents = nullptr;

    // Bind the proposal to its verifier rows before the target sees the batch.
    bool prepare_batch(common_batch & batch, const std::vector<int32_t> & rows, int32_t offset) const;

    int32_t find_child(int32_t node, llama_token token) const {
        if (!parents) {
            return (size_t) node < tokens.size() && tokens[node] == token ? node + 1 : -1;
        }
        for (int32_t i = node + 1; i < (int32_t) parents->size(); ++i) {
            if ((*parents)[i] == node && tokens[i - 1] == token) {
                return i;
            }
        }
        return -1;
    }
};

// Explicit builders write into the same token buffer as chain drafters.
struct common_draft_tree_builder {
    llama_tokens & tokens;
    std::vector<int32_t> & parents;

    int32_t add(llama_token token, int32_t parent);
};

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // probability of each proposed token, in draft order; ANS prunes the draft with it
    std::vector<float> * result_p = nullptr;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // Target sampling parameters used by the drafter.
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    float    top_p = 1.0f;

    common_sampler * smpl = nullptr;
    uint64_t sampling_pos = 0; // logical position of the pending token, independent of KV shifts

    std::vector<int32_t> parents = {};
    bool hedge = false;

    common_draft_tree get_tree() const {
        return { *result, result_q && !result_q->empty() ? result_q : nullptr, parents.empty() ? nullptr : &parents };
    }
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// Return the accepted draft tokens and one target token. Keep only the corresponding logits rows.
llama_tokens common_speculative_verify(common_speculative * spec, llama_seq_id seq_id,
        common_sampler * smpl, llama_context * ctx_tgt, std::vector<int32_t> & rows,
        bool replay, std::mt19937 & synth_rng);

// Commit after any necessary checkpoint replay. The bonus is pending and has no cache entry yet.
bool common_speculative_commit(common_speculative * spec, llama_seq_id seq_id, const common_memory & mem,
        llama_pos pos_next, const std::vector<int32_t> & rows, const llama_tokens & accepted);
bool common_speculative_commit(common_speculative * spec, llama_seq_id seq_id, const common_memory & mem,
        llama_pos pos_next, const std::vector<int32_t> & rows, const llama_tokens & accepted, bool replay);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted, bool replay);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

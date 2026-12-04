#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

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

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // the target's top-k and top-p, read only with LLAMA_SPEC_DRAFT_MATCH_TARGET=1 (spec_retune)
    int32_t  top_k = 0;
    float    top_p = 1.0f;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// arc/read-gemm: how many prompt tokens of seq_id are still to come after the batch that is passed to the next
// common_speculative_process() call (0 = unknown / generating). Only a hint: implementations may use it to skip work on
// prompt tokens that cannot matter for the draft any more (LLAMA_SPEC_MTP_SKIP_PROMPT).
void common_speculative_set_prompt_remaining(common_speculative * spec, llama_seq_id seq_id, int32_t n_remaining);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// LLAMA_RS_STRIDE (server): the next batch of seq_id starts with n_replay tokens that were accepted before and that
// the target decodes again, ahead of the sampled token; the draft context keeps them (only what follows the last
// accepted token is removed there). draft-mtp skips those rows in its catch-up and counts its verify rows after
// them; call it after common_speculative_accept. pos = position of the first replayed token: a batch of seq_id that does
// not start there voids the replay. n_replay = 0 clears a pending replay (slot released before its next batch)
void common_speculative_set_replay(common_speculative * spec, llama_seq_id seq_id, int32_t n_replay, llama_pos pos = -1);

// gen-overlap r3: the drafter that produced this sequence's last draft (COMMON_SPECULATIVE_TYPE_NONE = none yet)
enum common_speculative_type common_speculative_last_type(const common_speculative * spec, llama_seq_id seq_id);

// stagger-chain (LLAMA_SRV_STAGGER_MTP): true if the MTP drafter's next draft for this sequence would run as one chained
// decode (LLAMA_MTP_CHAIN on and supported, greedy drafting, a cap of 2 or more tokens; n_max = the caller's cap, 0 = none)
bool common_speculative_mtp_chain_ready(const common_speculative * spec, llama_seq_id seq_id, int32_t n_max);

// stagger-chain: cumulative MTP draft chain counters of one sequence (false: no MTP drafter with the chain on)
struct common_speculative_chain_stats {
    uint64_t n_chain = 0; // chained decodes
    uint64_t n_early = 0; // of them ended early (no embedding row, tie, failed decode): the step loop finished the draft
    uint64_t n_fail  = 0; //   of those: the chained decode failed
    int64_t  wait_us = 0; // host time in the chain's read-back (llama_get_mtp_chain_fed: the wait for the card)
};
bool common_speculative_mtp_chain_stats(const common_speculative * spec, llama_seq_id seq_id, common_speculative_chain_stats * out);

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

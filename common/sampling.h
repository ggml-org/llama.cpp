#pragma once

#include "llama.h"

#include "common.h"

#include <string>
#include <vector>

// common_sampler extends llama_sampler with additional functionality:
//
//  - grammar support
//  - custom sampler logic based on the parameters
//  - history of the last accepted tokens
//  - performance metrics
//
// This goal is to have a common implementation of the sampling logic shared across the examples.
// For example, depending on the temperature, the sampling chain can be very simple (greedy) or more
// complex (top-k, top-p, etc).
//
// Another example is related to the grammar. In general, the grammar constraints applied on the full
// vocabulary can be very taxing. To improve performance, the grammar can be applied only to the sampled
// token in order to verify if it fits the grammar. And only if the token doesn't fit the grammar, the
// grammar constraints are applied to the full vocabulary and the token is resampled.
//
// The common_sampler also maintains a container with the last accepted tokens. In the future, this can
// be moved into the core llama library.
//
// For convenience, the common_sampler also maintains a container with the current candidate tokens.
// This can be used to access the probabilities of the rest of the non-sampled tokens.
//
// TODO: measure grammar performance
//

struct common_sampler;

// llama_sampler API overloads

// note: can mutate params in some cases
struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params);

void common_sampler_free(struct common_sampler * gsmpl);

// if is_generated is true, the token is accepted by the sampling chain, the reasoning budget sampler, and the grammar sampler
void                    common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated);
void                    common_sampler_reset (struct common_sampler * gsmpl);
struct common_sampler * common_sampler_clone (struct common_sampler * gsmpl);
void                    common_sampler_copy  (const struct common_sampler * src, struct common_sampler * dst);
// as common_sampler_copy, but dst keeps its own rejection-sampling rng (restore of a slot that verifies by rejection:
// the uniforms already drawn decided the step being replayed and must not be drawn again)
void                    common_sampler_copy_keep_rng(const struct common_sampler * src, struct common_sampler * dst);

// arguments can be nullptr to skip printing
void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl);

// get the underlying llama_sampler_chain
struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl);

// extended sampling implementation:
//
// - set logits
// - apply the configured sampler chain
// - check if the token fits the grammar (if any)
// - if not: resample by first applying the grammar constraints and then sampling again (slower path)
//
// if grammar_first is true, the grammar is applied before the samplers (slower)
// useful in cases where all the resulting candidates (not just the sampled one) must fit the grammar
//
llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first = false);

// generalized version of common_sampler_sample
//
// will cross-reference the sampled tokens with a batch of draft tokens and accept those that match
// if the sampler disagrees at some point, we stop and return the accepted tokens up to now
//
//      common_sampler_sample_n(gsmpl, ctx, { idx }, {});
//
// is equivalent to
//
//      common_sampler_sample(gsmpl, ctx, idx);
//      common_sampler_accept(gsmpl, token, true);
//
// requires: idxs.size() == draft.size() + 1
//
// returns at least 1 token, up to idxs.size()
//
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first = false);

// as above, but verifies by rejection sampling; draft_q holds the draft's candidates per token
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first = false);

// assume idxs == [ 0, 1, 2, ..., draft.size() ]
std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first = false);

// greedy fast path (opt-in, server LLAMA_SRV_SPEC_GREEDY_FAST):
// true if the chain picks the token with the largest raw logit whenever that maximum is unique, finite and not on a
// token biased to -inf: no backend sampling, no probabilities requested, no mirostat, greedy as the last sampler, and
// every other sampler either a no-op with its parameters (penalties, DRY, XTC, typical) or a filter that always keeps
// the largest logit (top-k, top-p, min-p, top-n-sigma, temperature <= 0 without dynamic range), logit biases only of
// -inf. The grammar and the reasoning budget are checked per row. mask (n_vocab entries) is set to 1 for the tokens
// biased to -inf. On false, blocker (if not null) names the first reason.
bool common_sampler_greedy_equivalent(const struct common_sampler * gsmpl, const struct llama_vocab * vocab, std::vector<uint8_t> & mask, std::string * blocker = nullptr);

// as common_sampler_sample_and_accept_n, for a sampler with common_sampler_greedy_equivalent: a row whose largest
// raw logit is unique (finite, unmasked), while the reasoning budget is not forcing and the grammar does not apply
// (or is a lazy grammar awaiting its trigger), takes that token without running the sampler chain (fast row); any
// other row runs common_sampler_sample (slow row). Every taken token is accepted as in common_sampler_sample_and_accept_n, so
// the returned tokens and the sampler state are the same. n_fast / n_slow count the rows.
//
// ids_mode (llama_set_ids_readback on ctx; 0 = off, the function is as before):
//   1: a passthrough row first asks llama_get_argmax_ith: a code >= 0 means the largest raw logit is unique, finite and
//      the row has no NaN, so if that token is not masked it is the token common_sampler_unique_argmax would return
//      (fast row, no logits read; n_ids counts them). Otherwise the row goes on as above and its logits are fetched.
//   2: the token is taken as with ids_mode 0 (all logits are on the host); for every passthrough row with a device
//      code >= 0 on an unmasked token, n_ids_check counts the row and n_ids_tokdiff the rows where that code is not
//      the token taken.
struct common_sampler_fast_stats {
    int64_t n_fast        = 0;
    int64_t n_slow        = 0;
    int64_t n_ids         = 0;
    int64_t n_ids_check   = 0;
    int64_t n_ids_tokdiff = 0;
};

std::vector<llama_token> common_sampler_sample_and_accept_n_greedy_fast(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<uint8_t> & mask, int ids_mode,
        common_sampler_fast_stats & stats);

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl);

// LLAMA_SAMPLE_PREFILTER=1: process-wide row counters of common_sampler_sample (all samplers: target and draft)
enum common_sampler_pf_field {
    COMMON_SAMPLER_PF_ROWS = 0,              // rows sampled while the switch is set
    COMMON_SAMPLER_PF_DONE,                  // rows prefiltered (top-k candidates only)
    COMMON_SAMPLER_PF_DONE_GRAMMAR_LIVE,     //   of them: a grammar applied after the chain (checks the sampled token)
    COMMON_SAMPLER_PF_DONE_GRAMMAR_WAIT,     //   of them: a lazy grammar still awaiting its trigger
    COMMON_SAMPLER_PF_OFF_SAMPLER,           // full rows: the sampler's parameters rule it out (n_probs, penalties, ...)
    COMMON_SAMPLER_PF_OFF_GRAMMAR_FIRST,     // full rows: a grammar applied before the chain
    COMMON_SAMPLER_PF_OFF_FORCING,           // full rows: the reasoning budget forced a token
    COMMON_SAMPLER_PF_FALLBACK,              // full rows: the selection fell back (NaN, too few finite, too many ties)
    COMMON_SAMPLER_PF_OTHER,                 // backend-sampled rows
    COMMON_SAMPLER_PF_RESAMPLE_AFTER_PF,     // grammar rejections after a prefiltered row (resampled over the vocabulary)
    COMMON_SAMPLER_PF_RESAMPLE_OTHER,        // grammar rejections after a full row
    COMMON_SAMPLER_PF_DONE_DEV,              // prefiltered rows taken from the cards' candidate lists (LLAMA_DEV_TOPK)
    COMMON_SAMPLER_PF_DEV_FALLBACK,          // rows with a candidate list that could not be used (logits read back)
    COMMON_SAMPLER_PF_COUNT,
};
// false when the switch is not set
bool common_sampler_prefilter_counts(int64_t * out, int n);

// force the reasoning budget sampler (if any) to begin forcing its end sequence now.
bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl);

// helpers

// access the internal list of current candidate tokens
// if do_sort == true, the candidates are guaranteed to be sorted afterwards (in descending order of probability)
// the .sorted flag of the result indicates whether the returned candidates are sorted
llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort);

// get the last accepted token
llama_token common_sampler_last(const struct common_sampler * gsmpl);

// print the sampler chain into a string
std::string common_sampler_print(const struct common_sampler * gsmpl);

// get a string representation of the last accepted tokens
std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx, int n);

char        common_sampler_type_to_chr(enum common_sampler_type cnstr);
std::string common_sampler_type_to_str(enum common_sampler_type cnstr);

std::vector<enum common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names);
std::vector<enum common_sampler_type> common_sampler_types_from_chars(const std::string & chars);

// add the strings that are a single token in the vocab to the preserved tokens
void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens);

// add grammar triggers, a trigger word that is a single token becomes a token trigger and must be a preserved token
void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers);

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab,
                const char * grammar_kind, const char * grammar_data);

struct common_sampler_deleter {
    void operator()(common_sampler * s) { common_sampler_free(s); }
};

typedef std::unique_ptr<common_sampler, common_sampler_deleter> common_sampler_ptr;

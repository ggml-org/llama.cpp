#pragma once

#include "llama.h"

#include <string>
#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// chains with the same key sample in one graph: one row per output, rows_per_smpl consecutive rows per chain
// returns false if the chain cannot share its graph with other chains
bool llama_sampler_backend_batch_key(const llama_sampler * smpl, std::string & key);

void llama_sampler_backend_apply_batch(
        const std::vector<llama_sampler *> & smpls,
        uint32_t                             rows_per_smpl,
        struct ggml_context                * ctx,
        struct ggml_cgraph                 * gf,
        struct llama_sampler_data          * data);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);

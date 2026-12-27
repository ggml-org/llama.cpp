#pragma once

#include "llama.h"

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

// speculative verification on the backend, see llama_spec_verify_arm

struct llama_spec_verify_inputs;

// bits (1 << mode): all samplers on the backend, ending in dist (both modes) or greedy (match only)
int llama_sampler_spec_verify_modes(const llama_sampler * chain);

int64_t llama_sampler_spec_verify_n_inp(int64_t n_rows);

// false if the chain cannot verify the step
bool llama_sampler_spec_verify_pack(
        const llama_sampler * chain, const llama_spec_verify_inputs * inp, const llama_vocab * vocab, int64_t n_rows, std::vector<float> & out);

// 0 if the device cannot run the stages
uint32_t llama_sampler_spec_verify_n_nodes(ggml_backend_buffer_type_t buft, int64_t n_rows_max);

// returns f32 [accepted, last token] (match) or [accepted, last token, draws taken] (rejection)
ggml_tensor * llama_sampler_spec_verify_build(
        ggml_context * ctx, const std::vector<llama_sampler_data> & rows, ggml_tensor * inp, int32_t mode, int64_t n_vocab);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);

#pragma once

// Phase 8 item 1274: the loaded ReMoE router delta of a context.
//
// Owns the delta tensors on the buffer type of each layer's ffn_gate_inp
// weight, so the graph applies the correction with plain ggml ops and no
// per-token device copy. See moe-router-delta.h for the file format and
// docs/remoe-router-delta.md for the training recipe.

#include <cstdint>
#include <memory>
#include <string>

struct ggml_tensor;
struct llama_model;

class llama_moe_router {
public:
    // Loads and validates the MRDXDLT1 file at path against the model and
    // allocates its tensors. Throws std::runtime_error on any refusal.
    llama_moe_router(const llama_model & model, const std::string & path);
    ~llama_moe_router();

    // The dense [n_embd, n_expert] correction of layer il, or the low-rank
    // factor A [n_embd, rank]; nullptr when the layer has no delta.
    ggml_tensor * a(int il) const;
    // The low-rank factor B [rank, n_expert], nullptr for a dense layer.
    ggml_tensor * b(int il) const;

    uint64_t bytes() const;
    const std::string & model_sha256() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

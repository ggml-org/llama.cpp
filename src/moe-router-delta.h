#pragma once

// Phase 8 item 1274: inference-side support for a ReMoE router delta.
//
// A router delta is an additive correction to the MoE router logits
// (ffn_gate_inp). It is trained outside this tree (see
// docs/remoe-router-delta.md); this module loads, validates, applies and
// re-serializes it. A delta is bound to the model it was trained for
// (architecture, layers, experts, embedding size and, when the trainer
// recorded it, the GGUF SHA-256) and carries a SHA-256 of its own file, so a
// stale or corrupted delta is refused instead of silently changing routing.
//
// Nothing here touches the live graph yet: the wiring point is
// llm_graph_context::build_moe_ffn after the router logits are computed.

#include <cstdint>
#include <string>
#include <vector>

// The identity a delta is checked against. An empty model_sha256 means "accept
// any model with the matching architecture and shape"; when the file records a
// model hash and this field is not empty, they must match exactly.
struct moe_router_delta_model {
    std::string architecture;
    std::string model_sha256; // 64 lowercase hex chars, or empty
    uint32_t n_layer = 0;
    uint32_t n_expert = 0;
    uint32_t n_embd = 0;
};

// One layer's delta: a dense [n_expert, n_embd] matrix (rank == 0, `a` holds it
// expert-major), or low-rank factors A [rank, n_embd] and B [n_expert, rank]
// whose product is the dense matrix.
struct moe_router_delta_layer {
    uint32_t rank = 0;
    std::vector<float> a;
    std::vector<float> b;
};

struct moe_router_delta {
    uint32_t schema = 1;
    moe_router_delta_model model;
    std::vector<moe_router_delta_layer> layers;
    std::string file_sha256; // filled by load and save
};

// Loads and validates a delta file against `model`. On failure returns false,
// leaves `delta` untouched and fills *error when error is not null.
bool moe_router_delta_load(const std::string & path, const moe_router_delta_model & model,
        moe_router_delta & delta, std::string * error);

// Serializes a delta and fills delta.file_sha256 with the hash of the written
// bytes. Refuses non-finite weights and shapes that do not match the model
// identity it carries.
bool moe_router_delta_save(const std::string & path, moe_router_delta & delta,
        std::string * error);

// logits[e + n_expert*t] += scale * W_delta[e, :] . x[:, t] for x [n_embd,
// n_tokens] and logits [n_expert, n_tokens], both expert/embd-major. An
// out-of-range layer is a no-op.
void moe_router_delta_apply(const moe_router_delta & delta, uint32_t layer,
        const float * x, float * logits, uint32_t n_tokens, float scale);

// ReMoE routing in place: probs = relu(logits), then probs /= sum(probs) per
// token. An all-zero column stays zero (no routing signal) instead of
// becoming uniform. logits is [n_expert, n_tokens], ne[0] = n_expert.
void moe_router_remoe_normalize(float * logits, uint32_t n_expert, uint32_t n_tokens);

// Materializes one layer's dense [n_expert, n_embd] matrix (expert-major) into
// out. Returns false when the layer is out of range.
bool moe_router_delta_dense(const moe_router_delta & delta, uint32_t layer, std::vector<float> & out);

// Total float payload of the delta in bytes.
uint64_t moe_router_delta_bytes(const moe_router_delta & delta);

#pragma once

// Phase 8 item 1216: CPU-side expert routing utilities for the MoE path.
//
// Pure functions over routing ids and router scores. They give the fork the
// pieces the BigMoeOnEdge/upstream MoE ideas need before anything is wired
// into the live graph:
//   - routing statistics (expert reuse, load balance, entropy) over the
//     selected experts the MoE cache already traces,
//   - the pairwise co-activation matrix, the input the co-activated-expert
//     layout question needs a measurement from,
//   - expert-choice assignment (each expert picks its tokens) as a reference
//     next to the fork's token-choice top-k.
// No model, backend or global state is involved.

#include <cstdint>
#include <vector>

// ids are [n_expert_used, n_tokens] with n_expert_used varying fastest, the
// layout of the graph's selected_experts: the id of token t, slot k is
// ids[t*n_expert_used + k]. Ids outside [0, n_expert) are counted as invalid
// and skipped.
struct moe_routing_stats {
    uint32_t n_expert = 0;
    uint32_t n_tokens = 0;
    uint64_t n_selections = 0;
    uint64_t n_invalid = 0;
    uint64_t n_reused = 0;       // selections of an expert an earlier token of the batch already selected
    double   reuse_ratio = 0.0;  // n_reused / n_selections, 0 when empty
    double   load_cv = 0.0;      // stddev/mean of the per-expert counts, 0 = perfectly balanced
    double   entropy_bits = 0.0; // Shannon entropy of the expert distribution
    double   max_share = 0.0;    // share of the busiest expert
    uint32_t n_active_experts = 0;
    std::vector<uint64_t> counts; // [n_expert]
};

moe_routing_stats moe_routing_stats_from_ids(const int32_t * ids, uint32_t n_expert_used,
        uint32_t n_tokens, uint32_t n_expert);

// Pairwise co-activation within one token: pairs[a*n_expert + b] is the number
// of tokens that selected both a and b (pairs[a*n_expert + a] = tokens that
// selected a). The matrix is symmetric. Duplicate ids of one token are counted
// once, out-of-range ids are counted in n_invalid and skipped.
struct moe_coactivation_matrix {
    std::vector<uint64_t> pairs; // [n_expert*n_expert]
    uint64_t n_invalid = 0;
};

moe_coactivation_matrix moe_routing_coactivation_from_ids(const int32_t * ids,
        uint32_t n_expert_used, uint32_t n_tokens, uint32_t n_expert);

// Expert-choice assignment: each expert takes up to `capacity` tokens with the
// highest score. capacity = ceil(capacity_factor * n_tokens / n_expert), at
// least 1 when n_tokens > 0 and at most n_tokens. An expert's weights are the
// softmax of the scores it selected.
struct moe_expert_choice {
    uint32_t capacity = 0;
    std::vector<int32_t> tokens;    // [n_expert * capacity], expert-major, -1 = unused slot
    std::vector<float>   weights;   // [n_expert * capacity], expert-major
    std::vector<uint32_t> counts;   // [n_expert], selected tokens per expert
};

// scores are [n_expert, n_tokens] with n_expert varying fastest (the layout of
// the graph's router logits). Ties keep the lower token index.
moe_expert_choice moe_expert_choice_assign(const float * scores, uint32_t n_expert,
        uint32_t n_tokens, float capacity_factor);

struct moe_token_choice {
    uint32_t n_expert_used = 0;      // clamped to n_expert
    std::vector<int32_t> experts;    // [n_tokens * n_expert_used], token-major, sorted by score
    std::vector<float>   probs;      // [n_tokens * n_expert_used], softmax over the selected experts
};

// Token-choice top-k, the CPU reference of the graph selection: per token the
// k highest scores, sorted descending with ties keeping the lower expert id,
// and their softmax.
moe_token_choice moe_token_choice_topk(const float * scores, uint32_t n_expert,
        uint32_t n_tokens, uint32_t n_expert_used);

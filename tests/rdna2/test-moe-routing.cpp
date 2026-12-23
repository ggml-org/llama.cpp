// Phase 8 item 1216: the MoE routing utilities (stats, co-activation,
// expert-choice, token-choice). Pure math: no model file and no GPU.

#include "moe-routing.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;

void require(bool condition, const std::string & message) {
    ++checks;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool near(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

} // namespace

int main() {
    try {
        // ---- stats over a known trace -------------------------------------
        // 4 tokens, 2 used experts: {0,1} {0,2} {1,3} {0,3}
        {
            const int32_t ids[] = { 0,1, 0,2, 1,3, 0,3 };
            const moe_routing_stats s = moe_routing_stats_from_ids(ids, 2, 4, 4);
            require(s.n_selections == 8, "8 selections");
            require(s.n_invalid == 0, "no invalid ids");
            require(s.counts == std::vector<uint64_t>({ 3, 2, 1, 2 }), "per-expert counts");
            require(s.n_reused == 4, "expert 0 twice, 1 once and 3 once were reused");
            require(near(s.reuse_ratio, 0.5), "reuse ratio 4/8");
            require(s.n_active_experts == 4, "all experts active");
            require(near(s.max_share, 0.375), "busiest share 3/8");
            require(near(s.entropy_bits, 1.9056391, 1e-6), "entropy of the distribution");
            require(near(s.load_cv, std::sqrt(0.5) / 2.0), "coefficient of variation");
        }

        // an empty batch and a single-expert model are defined, not NaN
        {
            const moe_routing_stats empty = moe_routing_stats_from_ids(nullptr, 2, 0, 4);
            require(empty.n_selections == 0 && empty.reuse_ratio == 0.0 &&
                    empty.load_cv == 0.0 && empty.entropy_bits == 0.0, "empty batch is all zeros");

            const int32_t ids[] = { 0,0,0,0 };
            const moe_routing_stats one = moe_routing_stats_from_ids(ids, 1, 4, 1);
            require(one.n_active_experts == 1 && one.load_cv == 0.0 && one.entropy_bits == 0.0,
                    "one expert is perfectly balanced with zero entropy");
            require(near(one.reuse_ratio, 0.75), "three of four selections are repeats");
        }

        // invalid ids are reported, not counted
        {
            const int32_t ids[] = { -1, 0, 7, 1 };
            const moe_routing_stats s = moe_routing_stats_from_ids(ids, 2, 2, 4);
            require(s.n_invalid == 2, "two invalid ids");
            require(s.n_selections == 2, "two valid selections");
        }

        // ---- co-activation matrix ----------------------------------------
        {
            const int32_t ids[] = { 0,1, 0,2, 1,3, 0,3, 0,0 }; // last token repeats 0
            const moe_coactivation_matrix m = moe_routing_coactivation_from_ids(ids, 2, 5, 4);
            require(m.n_invalid == 0, "no invalid ids");
            require(m.pairs[0*4+0] == 4, "expert 0 was selected by 4 tokens");
            require(m.pairs[1*4+1] == 2, "expert 1 was selected by 2 tokens");
            require(m.pairs[0*4+1] == 1 && m.pairs[1*4+0] == 1, "pair (0,1) counted once, symmetric");
            require(m.pairs[0*4+3] == 1 && m.pairs[3*4+0] == 1, "pair (0,3) counted once, symmetric");
            require(m.pairs[2*4+3] == 0, "pair (2,3) never co-occurred");
            require(m.pairs[0*4+0] == 4, "a repeated id of one token is counted once, not squared");
        }

        // ---- expert choice ------------------------------------------------
        {
            // scores [n_expert=3, n_tokens=4], ne[0] = n_expert
            const float scores[] = {
                // t0   t1   t2   t3
                0.1f, 0.2f, 0.7f, // t0: e0,e1,e2
                0.9f, 0.4f, 0.3f, // t1
                0.5f, 0.8f, 0.2f, // t2
                0.3f, 0.6f, 0.1f, // t3
            };
            const moe_expert_choice c = moe_expert_choice_assign(scores, 3, 4, 1.0f);
            require(c.capacity == 2, "ceil(4/3) = 2 tokens per expert");
            require(c.counts == std::vector<uint32_t>({ 2, 2, 2 }), "every expert is full");
            require(c.tokens[0*2+0] == 1 && c.tokens[0*2+1] == 2, "expert 0 takes tokens 1 and 2");
            require(c.tokens[1*2+0] == 2 && c.tokens[1*2+1] == 3, "expert 1 takes tokens 2 and 3");
            require(c.tokens[2*2+0] == 0 && c.tokens[2*2+1] == 1, "expert 2 takes tokens 0 and 1");
            require(near(c.weights[0*2+0] + c.weights[0*2+1], 1.0, 1e-6), "expert 0 weights are normalized");
            require(c.weights[0*2+0] > c.weights[0*2+1], "the higher score gets the higher weight");
            require(near(c.weights[0*2+0], 1.0 / (1.0 + std::exp(0.5f - 0.9f)), 1e-6),
                    "expert 0 weight is the softmax of its scores");

            // ties keep the lower token index
            const float flat[] = { 1,1,1,1, 1,1,1,1, 1,1,1,1 };
            const moe_expert_choice tied = moe_expert_choice_assign(flat, 3, 4, 1.0f);
            require(tied.tokens[0] == 0 && tied.tokens[1] == 1, "ties keep the lower token index");

            // zero capacity and an oversized factor are bounded
            require(moe_expert_choice_assign(scores, 3, 4, 0.0f).capacity == 0, "a zero factor selects nothing");
            require(moe_expert_choice_assign(scores, 3, 4, 100.0f).capacity == 4,
                    "capacity is clamped to the token count");
        }

        // ---- token choice -------------------------------------------------
        {
            const float scores[] = {
                // e0   e1   e2   e3
                1.0f, 3.0f, 3.0f, 2.0f, // t0
                -1.0f, 0.0f, 0.5f, 2.0f, // t1
                0.0f, 0.0f, 0.0f, 0.0f, // t2
            };
            const moe_token_choice c = moe_token_choice_topk(scores, 4, 3, 2);
            require(c.n_expert_used == 2, "top-2");
            require(c.experts[0] == 1 && c.experts[1] == 2, "t0: tie 3.0 keeps the lower expert id first");
            require(near(c.probs[0], 0.5) && near(c.probs[1], 0.5), "t0: equal scores split evenly");
            require(c.experts[2] == 3 && c.experts[3] == 2, "t1: highest then second");
            require(c.experts[4] == 0 && c.experts[5] == 1, "t2: all-zero tie keeps the lower ids");
            require(near(c.probs[0] + c.probs[1], 1.0) && near(c.probs[2] + c.probs[3], 1.0) &&
                    near(c.probs[4] + c.probs[5], 1.0), "probs are normalized per token");

            const moe_token_choice clamped = moe_token_choice_topk(scores, 4, 3, 9);
            require(clamped.n_expert_used == 4, "k is clamped to the expert count");
        }

        // determinism
        {
            const float scores[] = { 0.2f, 0.8f, 0.5f, 0.1f, 0.4f, 0.9f };
            const moe_token_choice a = moe_token_choice_topk(scores, 3, 2, 2);
            const moe_token_choice b = moe_token_choice_topk(scores, 3, 2, 2);
            require(a.experts == b.experts && a.probs == b.probs, "token choice is deterministic");
            const moe_expert_choice c = moe_expert_choice_assign(scores, 3, 2, 1.0f);
            const moe_expert_choice d = moe_expert_choice_assign(scores, 3, 2, 1.0f);
            require(c.tokens == d.tokens && c.weights == d.weights, "expert choice is deterministic");
        }

        std::cout << "[PASS] MoE routing utilities (" << checks << " checks)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << " (" << checks << " checks)\n";
        return 1;
    }
}

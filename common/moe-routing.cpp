#include "moe-routing.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

bool valid_expert_id(int32_t id, uint32_t n_expert) {
    return id >= 0 && uint32_t(id) < n_expert;
}

} // namespace

moe_routing_stats moe_routing_stats_from_ids(const int32_t * ids, uint32_t n_expert_used,
        uint32_t n_tokens, uint32_t n_expert) {
    moe_routing_stats s;
    s.n_expert = n_expert;
    s.n_tokens = n_tokens;
    s.counts.assign(n_expert, 0);
    if (ids == nullptr || n_expert == 0 || n_expert_used == 0 || n_tokens == 0) {
        return s;
    }

    std::vector<uint8_t> seen(n_expert, 0);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t k = 0; k < n_expert_used; ++k) {
            const int32_t id = ids[size_t(t)*n_expert_used + k];
            if (!valid_expert_id(id, n_expert)) {
                s.n_invalid++;
                continue;
            }
            s.n_selections++;
            s.counts[id]++;
            if (seen[id]) {
                s.n_reused++;
            } else {
                seen[id] = 1;
            }
        }
    }

    if (s.n_selections > 0) {
        const double n_sel = double(s.n_selections);
        s.reuse_ratio = double(s.n_reused) / n_sel;

        const double mean = n_sel / double(n_expert);
        double variance = 0.0;
        for (uint64_t c : s.counts) {
            const double d = double(c) - mean;
            variance += d*d;
        }
        variance /= double(n_expert);
        s.load_cv = std::sqrt(variance) / mean;

        double entropy = 0.0;
        uint64_t busiest = 0;
        for (uint64_t c : s.counts) {
            if (c == 0) {
                continue;
            }
            s.n_active_experts++;
            busiest = std::max(busiest, c);
            const double p = double(c) / n_sel;
            entropy -= p * std::log2(p);
        }
        s.entropy_bits = entropy;
        s.max_share = double(busiest) / n_sel;
    }
    return s;
}

moe_coactivation_matrix moe_routing_coactivation_from_ids(const int32_t * ids,
        uint32_t n_expert_used, uint32_t n_tokens, uint32_t n_expert) {
    moe_coactivation_matrix m;
    m.pairs.assign(size_t(n_expert)*n_expert, 0);
    if (ids == nullptr || n_expert == 0 || n_expert_used == 0 || n_tokens == 0) {
        return m;
    }

    std::vector<int32_t> unique;
    unique.reserve(n_expert_used);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        unique.clear();
        for (uint32_t k = 0; k < n_expert_used; ++k) {
            const int32_t id = ids[size_t(t)*n_expert_used + k];
            if (!valid_expert_id(id, n_expert)) {
                m.n_invalid++;
                continue;
            }
            if (std::find(unique.begin(), unique.end(), id) == unique.end()) {
                unique.push_back(id);
            }
        }
        for (int32_t a : unique) {
            for (int32_t b : unique) {
                m.pairs[size_t(a)*n_expert + b]++;
            }
        }
    }
    return m;
}

moe_expert_choice moe_expert_choice_assign(const float * scores, uint32_t n_expert,
        uint32_t n_tokens, float capacity_factor) {
    moe_expert_choice c;
    c.counts.assign(n_expert, 0);
    if (scores == nullptr || n_expert == 0 || n_tokens == 0 || !(capacity_factor > 0.0f)) {
        return c;
    }

    // ceil() of the exact capacity; never zero while there are tokens
    uint64_t capacity = uint64_t(std::ceil(double(capacity_factor) * double(n_tokens) / double(n_expert)));
    capacity = std::max<uint64_t>(capacity, 1);
    capacity = std::min<uint64_t>(capacity, n_tokens);
    c.capacity = uint32_t(capacity);

    c.tokens.assign(size_t(n_expert)*c.capacity, -1);
    c.weights.assign(size_t(n_expert)*c.capacity, 0.0f);

    std::vector<uint32_t> order(n_tokens);
    for (uint32_t e = 0; e < n_expert; ++e) {
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + c.capacity, order.end(),
                [scores, n_expert, e](uint32_t a, uint32_t b) {
                    const float sa = scores[size_t(a)*n_expert + e];
                    const float sb = scores[size_t(b)*n_expert + e];
                    if (sa != sb) {
                        return sa > sb;
                    }
                    return a < b;
                });

        float max = -INFINITY;
        for (uint32_t s = 0; s < c.capacity; ++s) {
            max = std::max(max, scores[size_t(order[s])*n_expert + e]);
        }
        double sum = 0.0;
        for (uint32_t s = 0; s < c.capacity; ++s) {
            sum += std::exp(double(scores[size_t(order[s])*n_expert + e]) - double(max));
        }
        for (uint32_t s = 0; s < c.capacity; ++s) {
            const size_t i = size_t(e)*c.capacity + s;
            c.tokens[i] = int32_t(order[s]);
            c.weights[i] = float(std::exp(double(scores[size_t(order[s])*n_expert + e]) - double(max)) / sum);
        }
        c.counts[e] = c.capacity;
    }
    return c;
}

moe_token_choice moe_token_choice_topk(const float * scores, uint32_t n_expert,
        uint32_t n_tokens, uint32_t n_expert_used) {
    moe_token_choice c;
    if (scores == nullptr || n_expert == 0 || n_tokens == 0 || n_expert_used == 0) {
        return c;
    }
    const uint32_t k = std::min(n_expert_used, n_expert);
    c.n_expert_used = k;
    c.experts.assign(size_t(n_tokens)*k, -1);
    c.probs.assign(size_t(n_tokens)*k, 0.0f);

    std::vector<uint32_t> order(n_expert);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                [scores, n_expert, t](uint32_t a, uint32_t b) {
                    const float sa = scores[size_t(t)*n_expert + a];
                    const float sb = scores[size_t(t)*n_expert + b];
                    if (sa != sb) {
                        return sa > sb;
                    }
                    return a < b;
                });

        const float max = scores[size_t(t)*n_expert + order[0]];
        double sum = 0.0;
        for (uint32_t j = 0; j < k; ++j) {
            sum += std::exp(double(scores[size_t(t)*n_expert + order[j]]) - double(max));
        }
        for (uint32_t j = 0; j < k; ++j) {
            const size_t i = size_t(t)*k + j;
            c.experts[i] = int32_t(order[j]);
            c.probs[i] = float(std::exp(double(scores[size_t(t)*n_expert + order[j]]) - double(max)) / sum);
        }
    }
    return c;
}

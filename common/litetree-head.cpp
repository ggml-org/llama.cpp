#include "litetree-head.h"

#include "ggml.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace {
constexpr int D = common_litetree_head::depth;
constexpr int K = common_litetree_head::top_k;
constexpr int S = common_litetree_head::slots;
constexpr int ROWS = D*S;
// Current/previous candidate log probabilities, outside mass, depth, parent slot,
// parent log probability, and parent rank in the current shortlist.
constexpr int N_FEATURES = K + K + 1 + D + S + 1 + K + 1;

int rank_of(const llama_token * row, llama_token token) {
    return row ? int(std::find(row, row + K, token) - row) : K;
}

struct candidate_path {
    double score;
    int parent;
    int rank;

    bool operator<(const candidate_path & other) const {
        if (score != other.score) {
            return score < other.score;
        }
        return parent != other.parent ? parent > other.parent : rank > other.rank;
    }
};

} // namespace

void common_litetree_history::reset(const std::vector<llama_token> & prompt) {
    rows.clear();
    clock = 0;
    commit(prompt);
}

void common_litetree_history::commit(const std::vector<llama_token> & tokens) {
    for (size_t i = 1; i < tokens.size(); ++i) {
        auto & r = rows[tokens[i - 1]];
        size_t slot = 0;
        for (size_t j = 0; j < r.ids.size(); ++j) {
            if (r.count[j] && r.ids[j] == tokens[i]) {
                slot = j;
                break;
            }
            if (r.last[j] < r.last[slot]) {
                slot = j;
            }
        }
        if (!r.count[slot] || r.ids[slot] != tokens[i]) {
            r.ids[slot] = tokens[i];
            r.count[slot] = 0;
        }
        ++r.count[slot];
        r.last[slot] = ++clock;
    }
}

void common_litetree_history::observe(llama_token parent, const llama_token * ids8, const float * probabilities8) {
    auto & r = rows[parent];
    std::copy_n(ids8, 8, r.verifier_ids.begin());
    std::copy_n(probabilities8, 8, r.verifier_p.begin());
}

bool common_litetree_history::observe_backend(llama_token parent, const llama_tree_history_row & row, int32_t n_vocab, float top_p) {
    constexpr int k = 8;
    static_assert(LLAMA_TREE_HISTORY_WIDTH > k, "LiteTree needs a candidate beyond its top-k cutoff");
    std::array<int, LLAMA_TREE_HISTORY_WIDTH> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return row.logits[a] == row.logits[b] ? row.ids[a] < row.ids[b] : row.logits[a] > row.logits[b];
    });
    if (row.logits[order[k - 1]] == row.logits[order[k]]) {
        return false; // backend top-k may retain any subset of the boundary tie
    }
    // Bound float summation roundoff, plus cross-backend exp and division rounding.
    const double nu = (n_vocab + 16.0) * std::numeric_limits<float>::epsilon() / 2;
    const double guard = nu < 1 ? 2 * nu / (1 - nu) : 1;
    std::array<llama_token, k> ids;
    std::array<float, k> weights{};
    int keep = k;
    double mass = 0;
    for (int i = 0; i < k; ++i) {
        const int j = order[i];
        ids[i] = llama_token(row.ids[j]);
        weights[i] = std::exp(row.logits[j] - row.logits[order[0]]);
        if (top_p > 0 && top_p < 1 && i + 1 < k && keep == k) {
            mass += row.probabilities[j];
            if (std::abs(mass - top_p) <= guard * mass) {
                return false; // resolve an ambiguous prefix with the CPU reference
            }
            if (mass >= top_p) {
                keep = i + 1;
            }
        }
    }
    std::fill(weights.begin() + (top_p <= 0 ? 1 : keep), weights.end(), 0.0f);
    observe(parent, ids.data(), weights.data());
    return true;
}

void common_litetree_history::observe_logits(llama_token parent, const float * logits, int32_t n_vocab, float top_p) {
    if (n_vocab < 8) {
        throw std::invalid_argument("LiteTree requires at least eight verifier logits");
    }
    std::array<llama_token, 8> ids;
    std::array<float, 8> values;
    ids.fill(-1);
    values.fill(-std::numeric_limits<float>::infinity());
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] <= values.back()) {
            continue;
        }
        int j = 7;
        for (; j > 0 && logits[i] > values[j-1]; --j) {
            values[j] = values[j-1];
            ids[j] = ids[j-1];
        }
        values[j] = logits[i];
        ids[j] = i;
    }
    std::array<float, 8> weights{};
    std::array<double, 8> prefix{};
    double top_mass = 0;
    for (int j = 0; j < 8; ++j) {
        weights[j] = std::exp(values[j] - values[0]);
        top_mass += weights[j];
        prefix[j] = top_mass;
    }
    if (top_p < 1) {
        auto keep = [&](double total) {
            return std::min(8, 1 + int(std::lower_bound(prefix.begin(), prefix.end(), top_p*total) - prefix.begin()));
        };
        // The missing vocabulary mass lies between zero and (V-8) times the cutoff weight.
        // Sum the whole row only if that interval could change which top-eight token survives.
        int count = keep(top_mass);
        if (count != keep(top_mass + (n_vocab - 8)*double(weights.back()))) {
            double total = 0;
            for (int32_t i = 0; i < n_vocab; ++i) {
                total += std::exp(logits[i] - values[0]);
            }
            count = keep(total);
        }
        std::fill(weights.begin() + count, weights.end(), 0.0f);
    }
    // features() normalizes these values over the matching shortlist. The row's common
    // softmax divisor cancels, so retaining relative weights is sufficient.
    observe(parent, ids.data(), weights.data());
}

void common_litetree_history::features(llama_token parent, const llama_token * ids, float * out) const {
    std::fill_n(out, K, 0.0f);
    auto found = rows.find(parent);
    if (found == rows.end()) {
        return;
    }
    const auto & r = found->second;
    std::array<double, K> counts{}, probabilities{};
    double nc = 0, np = 0;
    for (int c = 0; c < K; ++c) {
        for (size_t i = 0; i < r.ids.size(); ++i) {
            if (ids[c] == r.ids[i]) {
                counts[c] += r.count[i];
            }
            if (ids[c] == r.verifier_ids[i]) {
                probabilities[c] += r.verifier_p[i];
            }
        }
        nc += counts[c];
        np += probabilities[c];
    }
    const int sources = int(nc > 0) + int(np > 0);
    if (!sources) {
        return;
    }
    for (int c = 0; c < K; ++c) {
        if (counts[c] == 0 && probabilities[c] == 0 && std::isfinite(np)) {
            continue; // log1p(0) is already represented by the initialized zero
        }
        const double prob = ((nc ? counts[c]/nc : 0) + (np ? probabilities[c]/np : 0)) / sources;
        const float f = float(std::log1p(1000*prob));
        out[c] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(ggml_fp16_to_fp32(ggml_fp32_to_fp16(f))));
    }
}

common_litetree_head::common_litetree_head(llama_context * draft)
    : scorer(llama_litetree_scorer_init(draft), llama_litetree_scorer_free) {
    if (!scorer) {
        throw std::runtime_error("could not initialize the LiteTree scorer");
    }
    const auto * model = llama_get_model(draft);
    vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    token_bias.resize(vocab);
    rank_bias.resize(2*(K+1));
    offsets.resize(K*S*D);
    scale.resize(D);
    outside_bias.resize(D);
    same.resize(D);
    alpha.resize(D);
    if (!llama_litetree_get_calibration(model, token_bias.data(), rank_bias.data(), offsets.data(),
                scale.data(), outside_bias.data(), same.data(), alpha.data())) {
        throw std::runtime_error("could not read embedded LiteTree score calibration");
    }
}

int32_t common_litetree_head::vocab_size() const { return vocab; }

void common_litetree_head::propose(common_draft_tree_builder tree, llama_token root, const llama_token * ids,
        const float * logp, const float * hidden, const common_litetree_history & history, const float * gumbels,
        int node_budget) {
    GGML_ASSERT(node_budget >= 1 && node_budget <= nodes);
    if (root < 0 || root >= vocab ||
            std::any_of(ids, ids + D*K, [this](llama_token id) { return id < 0 || id >= vocab; })) {
        throw std::invalid_argument("LiteTree candidate is outside the target embedding vocabulary");
    }
    std::array<float, N_FEATURES*ROWS> features{};
    std::array<float, K*ROWS> historical;
    std::array<llama_token, ROWS> parents;
    std::array<double, D> outside;
    std::array<float, D*K> unary;
    for (int d = 0; d < D; ++d) {
        const llama_token * row = ids + d*K;
        const llama_token * prev = d == 0 ? nullptr : row - K;
        const llama_token * next = d == D-1 ? nullptr : row + K;
        double mass = 0;
        for (int c = 0; c < K; ++c) {
            mass += std::exp(double(logp[d*K+c]));
            unary[d*K+c] = token_bias[row[c]] + rank_bias[rank_of(next, row[c])] +
                    rank_bias[K+1 + rank_of(prev, row[c])];
        }
        outside[d] = std::log(std::max(1e-6, 1.0-mass));
        for (int s = 0; s < S; ++s) {
            const int i = d*S+s;
            const auto parent = prev && s < K ? prev[s] : root;
            parents[i] = parent;
            if (d == 0 && s > 0) {
                // All slots at depth zero share the root and candidate list.
                std::copy_n(historical.data(), K, historical.data() + i*K);
            } else {
                history.features(parent, row, historical.data() + i*K);
            }
            float * f = features.data() + i*N_FEATURES;
            std::copy_n(logp + d*K, K, f);
            if (d) {
                std::copy_n(logp + (d-1)*K, K, f+K);
            }
            f[2*K] = float(outside[d]);
            f[2*K+1+d] = 1;
            f[2*K+1+D+s] = 1;
            f[2*K+1+D+S] = prev && s < K ? logp[(d-1)*K+s] : 0;
            f[2*K+2+D+S+rank_of(row, parent)] = 1;
        }
    }
    std::array<float, (2*K+2)*ROWS> network;
    if (!llama_litetree_score(scorer.get(), hidden, ids, parents.data(), features.data(), historical.data(), network.data())) {
        throw std::runtime_error("embedded LiteTree head graph execution failed");
    }
    // Only normalize a row when its parent joins the tree. At most node_budget - 1
    // parents can contribute children, even though the scorer produces D*S rows.
    std::array<int, nodes> depths = {};
    std::priority_queue<candidate_path> frontier;
    auto offer = [&](int parent, int slot, double prefix_score) {
        const int d = depths[parent];
        if (d >= D) {
            return;
        }
        int keep = K;
        if (gumbels) {
            double total = 0, sum = 0;
            for (int c = 0; c < K; ++c) {
                total += std::exp(double(logp[d*K+c]));
            }
            for (int c = 0; c < K; ++c) {
                sum += std::exp(double(logp[d*K+c]));
                if (sum >= 0.95*total) {
                    keep = c+1;
                    break;
                }
            }
        }
        const int i = d*S+slot;
        const float * pair = network.data() + i*(2*K+2);
        const float * mlp = pair + K;
        const double temp = std::exp(double(scale[d]) + mlp[K+1]);
        const double none = outside[d] + outside_bias[d] + mlp[K];
        double z[K];
        for (int c = 0; c < K; ++c) {
            z[c] = temp*logp[d*K+c] + mlp[c] + alpha[d]*historical[i*K+c] +
                    offsets[i*K+c] + unary[d*K+c] + pair[c] +
                    (parents[i] == ids[d*K+c] ? same[d] : 0);
        }
        const double mx = std::max(none, *std::max_element(z, z+K));
        double total = std::exp(none - mx);
        for (int c = 0; c < K; ++c) {
            total += std::exp(z[c] - mx);
        }
        const double lse = mx + std::log(total);
        for (int c = 0; c < K; ++c) {
            z[c] -= lse;
        }
        if (gumbels) {
            double noise_max = -std::numeric_limits<double>::infinity(), kept_mass = 0, perturbed_mass = 0;
            for (int c = 0; c < keep; ++c) {
                kept_mass += std::exp(z[c]);
                noise_max = std::max(noise_max, z[c] + gumbels[d*K+c]);
            }
            for (int c = 0; c < keep; ++c) {
                perturbed_mass += std::exp(z[c] + gumbels[d*K+c] - noise_max);
            }
            for (int c = 0; c < keep; ++c) {
                const double shifted = std::exp(z[c] + gumbels[d*K+c] - noise_max) / perturbed_mass;
                z[c] = std::log(0.5*(std::exp(z[c]) + kept_mass*shifted));
            }
        }
        for (int c = 0; c < K; ++c) {
            frontier.push({prefix_score + z[c], parent, c});
        }
    };
    if (node_budget == 1) {
        return;
    }
    offer(0, K, 0);
    for (int i = 1; i < node_budget; ++i) {
        const auto best = frontier.top();
        frontier.pop();
        const int d = depths[best.parent];
        const int node = tree.add(ids[d*K+best.rank], best.parent);
        depths[node] = d + 1;
        if (i + 1 < node_budget) {
            offer(node, best.rank, best.score);
        }
    }
}

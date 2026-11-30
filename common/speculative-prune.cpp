#include "speculative-prune.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

common_speculative_pruner::common_speculative_pruner(
        const std::string & path, size_t n_max, size_t n_min, std::vector<double> & padded_cycle_times) {
    try {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("could not open file");
        }
        const auto config = nlohmann::json::parse(file);
        auto is_integer = [&](const char * key, size_t value) {
            const auto & field = config.at(key);
            return field.is_number_integer() && field == value;
        };
        if (!is_integer("version", 1) || !is_integer("ph_kind", 0)) {
            throw std::runtime_error("expected version 1 and ph_kind 0 (RAT/v0)");
        }
        const size_t n_rows = n_max + 1;
        if (n_rows < 2 || !is_integer("N", n_rows)) {
            throw std::runtime_error("N must equal the effective LiLiCorr draft length plus one pending token");
        }
        const auto & kmin = config.at("kmin");
        if (!kmin.is_number_integer() || kmin < 2 || kmin > n_rows) {
            throw std::runtime_error("kmin must be an integer between 2 and N");
        }
        min_rows = std::max(kmin.get<size_t>(), n_min + 1);

        const auto & table = config.at("T_hat");
        if (!table.is_array() || table.size() != n_rows) {
            throw std::runtime_error("T_hat must contain N costs");
        }
        auto costs = table.get<std::vector<double>>();
        const auto positive = [](double v) { return std::isfinite(v) && v > 0.0; };
        if (!std::all_of(costs.begin(), costs.end(), positive)) {
            throw std::runtime_error("T_hat costs must be finite and positive");
        }

        scale = config.at("v0_scale").get<double>();
        power = config.value("v0_power", 1.0);
        if (!positive(scale) || !positive(power)) {
            throw std::runtime_error("invalid v0_scale or v0_power");
        }

        if (const auto entries = config.find("widths"); entries != config.end()) {
            if (!entries->is_array() || entries->empty()) {
                throw std::runtime_error("widths must be a nonempty array");
            }
            size_t previous = kmin.get<size_t>() - 1;
            for (const auto & entry : *entries) {
                if (!entry.is_number_integer() || entry <= previous || entry > n_rows) {
                    throw std::runtime_error("widths must strictly increase between kmin and N");
                }
                previous = entry.get<size_t>();
                widths.push_back(previous);
            }
        }

        const double min_cost = *std::min_element(costs.begin(), costs.end());
        const double max_reward = 1.0 + scale * n_max;
        use_rate_exponents = !std::isfinite(max_reward) ||
            (min_cost < 1.0 && max_reward >= min_cost * std::numeric_limits<double>::max());
        cycle_times = std::move(costs);
        if (config.value("compact_verifier", false)) {
            padded_cycle_times.clear();
        } else {
            padded_cycle_times = cycle_times;
        }
    } catch (const std::exception & e) {
        throw std::runtime_error("invalid draft pruning calibration '" + path + "': " + e.what());
    }
}

size_t common_speculative_pruner::keep(
        const std::vector<float> & probabilities, size_t n_draft) const {
    if (n_draft <= min_rows - 1 || n_draft >= cycle_times.size() || probabilities.size() < n_draft) {
        return n_draft;
    }

    const double reward_scale = use_rate_exponents ? std::max(scale, 1.0) : 1.0;
    const double target_reward = 1.0 / reward_scale;
    const double draft_reward = scale / reward_scale;
    double score = 0.0;
    double expected = 0.0;
    double best = -std::numeric_limits<double>::infinity();
    int best_exponent = std::numeric_limits<int>::min();
    size_t keep = n_draft;
    for (size_t i = 0; i < n_draft; ++i) {
        score += std::log(static_cast<double>(probabilities[i]));
        if (!std::isnan(score)) {
            expected += draft_reward * std::exp(std::max(power * score, -500.0));
        }
        const size_t rows = i + 2;
        if (rows >= min_rows && (widths.empty() || std::binary_search(widths.begin(), widths.end(), rows))) {
            const double cost = cycle_times[rows - 1];
            double rate;
            int exponent = 0;
            if (use_rate_exponents) {
                // Compare wide ratios without overflowing the reward or cycle cost.
                int cost_exponent;
                const double unit_cost = std::frexp(cost, &cost_exponent);
                rate = std::frexp((target_reward + expected) / unit_cost, &exponent);
                exponent -= cost_exponent;
            } else {
                rate = (target_reward + expected) / cost;
            }
            // Scan from small to large so exact ties keep the shorter prefix.
            if (exponent > best_exponent || (exponent == best_exponent && rate > best)) {
                best = rate;
                best_exponent = exponent;
                keep = i + 1;
            }
        }
    }
    return keep;
}

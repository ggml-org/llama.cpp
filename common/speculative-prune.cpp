#include "speculative-prune.h"
#include "json.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>

common_speculative_pruner::common_speculative_pruner(
        const std::string & path, size_t n_max, size_t n_min) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("could not open file");
    }
    const std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto config = common_json::parse(content);
    const size_t n_rows = n_max + 1;
    if (config.at("N") != n_rows) {
        throw std::runtime_error("N must equal the effective draft length plus one pending token");
    }

    scale = config.value("v0_scale", 1.0);
    power = config.value("v0_power", 1.0);

    std::vector<int> widths;
    if (config.contains("widths")) {
        for (const auto & entry : config.at("widths")) {
            widths.push_back(entry.is_number_integer() ? entry.get<int>() : 0);
        }
    } else {
        widths.resize(n_rows);
        std::iota(widths.begin(), widths.end(), 1);
    }

    const auto & table = config.at("T_hat");
    cycle_times.reserve(widths.size());
    for (const int width : widths) {
        if (static_cast<size_t>(width) <= n_min) {
            continue;
        }
        const double cost = table.at(static_cast<size_t>(width) - 1).get<double>();
        cycle_times.emplace_back(width, cost);
    }
}

size_t common_speculative_pruner::keep(const std::vector<float> & probabilities) const {
    double prefix_p = 1.0;
    double expected = 0.0;
    double best_tps = -std::numeric_limits<double>::infinity();
    size_t keep = probabilities.size();
    size_t i = 0;
    for (const auto & [width, cost] : cycle_times) {
        const size_t n_keep = static_cast<size_t>(width) - 1;
        if (n_keep > probabilities.size()) {
            break;
        }
        for (; i < n_keep; ++i) {
            prefix_p *= probabilities[i];
            expected += scale * std::pow(prefix_p, power);
        }
        const double tps = (1.0 + expected) / cost;
        if (tps > best_tps) {
            best_tps = tps;
            keep = n_keep;
        }
    }
    return keep;
}

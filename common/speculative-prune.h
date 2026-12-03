#pragma once

#include <string>
#include <utility>
#include <vector>

class common_speculative_pruner {
public:
    common_speculative_pruner(const std::string & path, size_t n_max, size_t n_min);

    size_t keep(const std::vector<float> & probabilities) const;

private:
    std::vector<std::pair<int, double>> cycle_times;
    double scale;
    double power;
};

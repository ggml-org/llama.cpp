#pragma once

#include <cstddef>
#include <string>
#include <vector>

class common_speculative_pruner {
public:
    common_speculative_pruner(const std::string & path, size_t n_max, size_t n_min, std::vector<double> & cycle_times);

    size_t keep(const std::vector<float> & probabilities, size_t n_draft) const;

private:
    std::vector<double> cycle_times;
    std::vector<size_t> widths;
    size_t min_rows;
    double scale;
    double power = 1.0;
    bool use_rate_exponents;
};

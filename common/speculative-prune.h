#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

struct common_speculative_pruner {
    common_speculative_pruner(const std::vector<int> & widths, uint32_t n_seq);

    // the number of draft tokens of seq_id to verify, from the probability of each proposed token
    size_t keep(llama_seq_id seq_id, const std::vector<float> & probabilities);

    // the target accepted n_accepted tokens of the kept draft of seq_id
    void accept(llama_seq_id seq_id, size_t n_accepted);

    // a new prompt starts on seq_id
    void begin(llama_seq_id seq_id);

private:
    struct width_cost {
        bool used             = false;
        double ms             = 0.0;   // the median time of a cycle at this width
        int64_t last_cycle    = -1;
        size_t explore        = 0;     // samples left to explore
        std::vector<double> recent;    // the latest cycle times, a ring
        size_t i_recent       = 0;     // iterator for the ring
    };

    struct seq_state {
        bool verified         = false;
        size_t n_kept         = 0;
        size_t n_accepted     = 0;
        size_t width          = 0;
        int64_t t_us          = -1;    // the start of the latest cycle
        std::vector<double> log_p;     // input
        std::vector<double> p_accept;  // output
    };

    void refit();

    std::vector<width_cost> costs;

    std::vector<seq_state> seqs;

    // estimator parameters
    double slope      = 0.0;
    double intercept  = 0.0;

    // running sums for online learning
    double sum_wff    = 0.0;
    double sum_wf     = 0.0;
    double sum_w      = 0.0;
    double sum_rf     = 0.0;
    double sum_r      = 0.0;
    double sum_n      = 0.0;

    // decode rate in tokens per ms (a running mean, then an EMA) and the measured cycles, the exploration clock
    double  rate_tokens = 0.0;
    double  rate_ms     = 0.0;
    int64_t n_rate      = 0;
};

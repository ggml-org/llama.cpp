#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// adaptive node selection (ANS): the number of draft tokens that the target verifies in each cycle
//
// ANS learns while serving:
//  - the acceptance of each draft position, with the online estimator of vLLM: sigmoid(w * logit(p) + b_pos),
//    refitted every 100 cycles from the tokens that the target accepted and the first one that it rejected
//  - the time of a cycle, the median of the latest samples of each width plus a time per accepted token (sampling
//    and the next draft grow with the accepted tokens), from the time between the cycles of a sequence
// and each cycle takes the width with the best (1 + expected) - rate * time (Dinkelbach), where rate is the measured
// decode rate, so that the choice maximizes the tokens per time over many cycles
class common_speculative_pruner {
public:
    // Fixed acceptance calibration and measured per-width cycle costs from a JSON file.
    common_speculative_pruner(const std::string & path, size_t n_max, size_t n_min);

    // widths are the allowed verify widths (draft tokens + 1), for sequences 0 .. n_seq - 1
    common_speculative_pruner(const std::vector<int> & widths, uint32_t n_seq);

    // the number of draft tokens of seq_id to verify, from the probability of each proposed token
    size_t keep(llama_seq_id seq_id, const std::vector<float> & probabilities);

    // the target accepted n_accepted tokens of the kept draft of seq_id
    void accept(llama_seq_id seq_id, size_t n_accepted);

    // a new prompt starts on seq_id
    void begin(llama_seq_id seq_id);

private:
    struct width_cost {
        bool used = false;          // the width is in the menu
        double ms = 0.0;            // the median time of a cycle without accepted tokens
        // decayed sums of the samples: count, accepted tokens, ms, accepted^2, accepted * ms
        double s_n = 0.0, s_a = 0.0, s_t = 0.0, s_aa = 0.0, s_at = 0.0;
        size_t n_samples = 0;
        int64_t last_cycle = -1;    // the cycle of the latest sample
        std::vector<double> recent; // the latest samples without the accepted tokens, a ring
        size_t i_recent = 0;
        size_t explore  = 0;        // the samples still to take in the current exploration
    };

    struct seq_state {
        bool verified         = false; // the latest cycle is complete and can be timed
        size_t n_kept         = 0;     // the kept draft tokens that wait for the target, 0 for none
        size_t n_accepted     = 0;
        size_t width          = 0;     // the width of the latest cycle, 0 for none
        size_t previous_width = 0;     // the width of the cycle before it
        int64_t t_us          = -1;    // the start of the latest cycle, -1 before the first cycle of a prompt
        std::vector<double> feature;
        std::vector<double> p_accept;
    };

    size_t keep_fixed(const std::vector<float> & probabilities) const;
    void   refit();
    void   fit_costs();

    bool fixed = false;
    double scale = 1.0;
    double power = 1.0;

    std::vector<width_cost> costs;  // indexed by width, up to the widest; only the menu widths are used

    // online acceptance estimator: slope, intercept per draft position, and the sums of one refit round
    double slope = 0.0;
    std::vector<double> intercept;
    std::vector<double> sum_wff, sum_wf, sum_w, sum_rf, sum_r, sum_n;
    int64_t n_updates = 0;

    // the fitted time of each accepted token, the same for all widths
    double ms_per_token = 0.0;

    // decode rate in tokens per ms (EMA), and the number of cycles in it
    double  rate_tokens = 0.0;
    double  rate_ms     = 0.0;
    int64_t n_rate      = 0;
    int64_t n_cycles    = 0;

    std::vector<seq_state> seqs;
};

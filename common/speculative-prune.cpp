#include "speculative-prune.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <limits>

// the online acceptance estimator of vLLM (vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py)
static constexpr double  ANS_SLOPE_INIT     = 0.5;   // cold start: the median of five model families
static constexpr double  ANS_INTERCEPT_INIT = -0.2;
static constexpr double  ANS_REFIT_LABELS   = 350.0; // one damped Newton step per this many labels, about 100 cycles
static constexpr double  ANS_DAMPING        = 50.0;
static constexpr double  ANS_RIDGE          = 1e-3;
static constexpr double  ANS_MAX_LOG_ODDS   = 40.0;
static constexpr double  ANS_MAX_LOGIT_STEP = 2.0;   // a refit moves no prediction's log-odds by more than this

// the live cycle times and decode rate
static constexpr size_t  ANS_COST_MIN     = 3;            // the samples of a width before ANS uses its time
static constexpr int64_t ANS_COST_REFRESH = 256;          // a width without a sample in this many cycles is used again
static constexpr size_t  ANS_COST_RECENT  = 16;           // a width's time is the median of this many latest samples
static constexpr double  ANS_RATE_DECAY   = 1.0 / 128.0;  // EMA weight of the decode rate, after a running mean

static double ans_log_p(float p) {
    const double q = std::clamp((double) p, 1e-12, 1.0 - 1e-12);
    return std::clamp(std::log(q) - std::log1p(-q), -ANS_MAX_LOG_ODDS, ANS_MAX_LOG_ODDS);
}

common_speculative_pruner::common_speculative_pruner(
        const std::vector<int> & widths, uint32_t n_seq) : costs(widths.back() + 1), seqs(n_seq) {
    for (const int width : widths) {
        costs[width].used = true;
    }
    slope     = ANS_SLOPE_INIT;
    intercept = ANS_INTERCEPT_INIT;
}

size_t common_speculative_pruner::keep(llama_seq_id seq_id, const std::vector<float> & probabilities) {
    auto & seq = seqs[seq_id];
    const int64_t t_us = ggml_time_us();

    if (seq.verified && seq.width > 0) {
        const double ms = (t_us - seq.t_us) / 1000.0;                       // length of the last cycle
        const double n_tokens = static_cast<double>(seq.n_accepted);        // tokens accepted in the last cycle

        // the cycle is a sample of its width
        auto & cost = costs[seq.width];
        cost.last_cycle = n_rate;
        if (cost.recent.size() < ANS_COST_RECENT) {
            cost.recent.push_back(ms);
        } else {
            cost.recent[cost.i_recent] = ms;
            cost.i_recent = (cost.i_recent + 1) % ANS_COST_RECENT;
        }
        if (cost.explore > 0) {
            cost.explore--;
        }
        // the median, which a slow sample (a graph capture after the KV cache grew) does not move
        std::vector<double> v = cost.recent;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        cost.ms = v[v.size() / 2];

        // a running mean of the first cycles, then an EMA
        n_rate++;
        const double a      = std::max(ANS_RATE_DECAY, 1.0 / n_rate);
        const double tokens = n_tokens + 1.0;
        rate_tokens += a * (tokens - rate_tokens);
        rate_ms     += a * (ms     - rate_ms);
    }

    seq.verified    = false;
    seq.width       = 0;
    seq.t_us        = t_us;

    const size_t n = probabilities.size();
    seq.log_p.resize(n);
    seq.p_accept.resize(n);
    for (size_t i = 0; i < n; ++i) {
        seq.log_p[i]    = ans_log_p(probabilities[i]);
        seq.p_accept[i] = 1.0 / (1.0 + std::exp(-(slope * seq.log_p[i] + intercept)));
    }

    // the widest width that this draft can fill
    const size_t w_max = std::min(costs.size() - 1, n + 1);

    size_t best = 0;

    // a width with too few samples, or without a recent one, is explored
    for (size_t w = 1; w <= w_max; ++w) {
        auto & cost = costs[w];
        if (!cost.used) {
            continue;
        }
        const bool timed = cost.recent.size() >= ANS_COST_MIN && n_rate - cost.last_cycle <= ANS_COST_REFRESH;
        if (!timed && cost.explore == 0) {
            cost.explore = ANS_COST_MIN;
        }
        if (cost.explore > 0 && (best == 0 || cost.recent.size() <= costs[best].recent.size())) {
            best = w;
        }
    }

    if (best == 0) {
        // Dinkelbach: the best (1 + expected) - rate * time maximizes the tokens per time over many cycles
        const double rate = rate_ms > 0.0 ? rate_tokens / rate_ms : 0.0;

        double survival   = 1.0;
        double expected   = 0.0;
        double best_value = -std::numeric_limits<double>::infinity();
        size_t i_pos      = 0;
        for (size_t w = 1; w <= w_max; ++w) {
            if (!costs[w].used) {
                continue;
            }
            for (; i_pos < w - 1; ++i_pos) {
                survival *= seq.p_accept[i_pos];
                expected += survival;
            }
            const double time  = costs[w].ms;
            const double value = (1.0 + expected) - rate * time;
            if (value > best_value) {
                best_value = value;
                best = w;
            }
        }
    }

    // best == 0: the draft is shorter than every width, so verify all of it without learning from it or timing it
    const size_t n_keep = best == 0 ? n : best - 1;
    seq.width = best;
    seq.n_kept = best == 0 ? 0 : n_keep;
    if (n_keep == 0) {
        // no draft: the target decodes one token and no accept follows
        seq.verified   = true;
        seq.n_accepted = 0;
    }
    return n_keep;
}

void common_speculative_pruner::accept(llama_seq_id seq_id, size_t n_accepted) {
    auto & seq = seqs[seq_id];
    if (seq.n_kept == 0) {
        // no draft that ANS learns from waits for this result, so it is neither learned from nor timed
        seq.verified = false;
        return;
    }
    seq.verified   = true;
    seq.n_accepted = n_accepted;

    // an accepted position is 1, the first rejected one is 0, and the positions after it have none
    for (size_t i = 0; i < seq.n_kept && i <= seq.n_accepted; ++i) {
        const double y = i < seq.n_accepted ? 1.0 : 0.0;
        const double p = seq.p_accept[i];
        const double f = seq.log_p[i];
        const double w = p * (1.0 - p);
        sum_wff += w * f * f;
        sum_wf  += w * f;
        sum_w   += w;
        sum_rf  += (y - p) * f;
        sum_r   += y - p;
        sum_n   += 1.0;
    }
    seq.n_kept = 0;

    if (sum_n >= ANS_REFIT_LABELS) {
        refit();
    }
}

// one damped Newton (IRLS) step on the sums of the round, as in vLLM, then a new round
// the 2x2 system for the slope and the intercept has a closed form
void common_speculative_pruner::refit() {
    const double h_b  = sum_w + ANS_RIDGE;
    const double h_s  = ANS_RIDGE + sum_wff - sum_wf * sum_wf / h_b;
    const double g_s  = sum_rf - sum_wf * sum_r / h_b;
    const double damp = sum_n / (sum_n + ANS_DAMPING);

    // a trust region, as in vLLM: saturated predictions add residuals but no curvature, so without it only the
    // ridge bounds the step; the slope may spend half of the budget on the largest log-odds, the intercept the rest
    const double max_step = ANS_MAX_LOGIT_STEP / 2.0 / ANS_MAX_LOG_ODDS;
    double step = g_s / h_s * damp;
    step = std::isfinite(step) ? std::clamp(step, -max_step, max_step) : 0.0;
    if (slope + step < 0.0) {
        step = 0.0;
    }
    slope += step;

    const double max_step_b = ANS_MAX_LOGIT_STEP - std::abs(step) * ANS_MAX_LOG_ODDS;
    const double step_b     = (sum_r - sum_wf * step) / h_b * damp;
    if (std::isfinite(step_b)) {
        intercept += std::clamp(step_b, -max_step_b, max_step_b);
    }
    sum_wff = sum_wf = sum_w = sum_rf = sum_r = sum_n = 0.0;
}

void common_speculative_pruner::begin(llama_seq_id seq_id) {
    auto & seq = seqs[seq_id];
    seq.verified    = false;
    seq.n_kept      = 0;
    seq.t_us        = -1;
}

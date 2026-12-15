#include "speculative-prune.h"

#include "common.h"
#include "ggml.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// the online acceptance estimator of vLLM (vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py)
static constexpr double  ANS_SLOPE_INIT     = 0.5;   // cold start: the median of five model families
static constexpr double  ANS_INTERCEPT_INIT = -0.2;
static constexpr int64_t ANS_REFIT_CYCLES   = 100;   // one damped Newton step per 100 cycles
static constexpr double  ANS_DAMPING        = 50.0;
static constexpr double  ANS_RIDGE          = 1e-3;
static constexpr double  ANS_MAX_LOG_ODDS   = 40.0;

// the live cycle times and decode rate
static constexpr double  ANS_COST_DECAY   = 1.0 / 32.0;   // the weight of a width's old samples decays by this per sample
static constexpr size_t  ANS_COST_MIN     = 3;            // the samples of a width before ANS uses its time
static constexpr int64_t ANS_COST_REFRESH = 256;          // a width without a sample in this many cycles is used again
static constexpr double  ANS_COST_OUTLIER = 3.0;          // a sample above this times the fit does not count
static constexpr double  ANS_RATE_DECAY   = 1.0 / 128.0;  // EMA of the decode rate
static constexpr int64_t ANS_RATE_MIN     = 16;           // the cycles before the Dinkelbach rule replaces the ratio rule
static constexpr int64_t ANS_LOG_CYCLES   = 1000;

static double ans_feature(float p) {
    const double q = std::clamp((double) p, 1e-12, 1.0 - 1e-12);
    return std::clamp(std::log(q) - std::log1p(-q), -ANS_MAX_LOG_ODDS, ANS_MAX_LOG_ODDS);
}

common_speculative_pruner::common_speculative_pruner(
        const std::vector<int> & widths, size_t n_max, size_t n_min) {
    // a width above the draft length plus one means the whole draft, e.g. 8 for a drafter that drafts 6 tokens
    const int n_rows = static_cast<int>(n_max) + 1;
    std::vector<int> menu;
    for (const int width : widths) {
        if (width < 1) {
            throw std::runtime_error("ANS widths must be at least 1");
        }
        menu.push_back(std::min(width, n_rows));
    }
    std::sort(menu.begin(), menu.end());
    menu.erase(std::unique(menu.begin(), menu.end()), menu.end());

    for (const int width : menu) {
        if (static_cast<size_t>(width) > n_min) {
            costs.push_back({ width, 0.0 });
        }
    }
    if (costs.empty()) {
        throw std::runtime_error("no ANS width is above the minimum draft length");
    }

    slope = ANS_SLOPE_INIT;
    intercept.assign(n_max, ANS_INTERCEPT_INIT);
    sum_wff.assign(n_max, 0.0);
    sum_wf.assign(n_max, 0.0);
    sum_w.assign(n_max, 0.0);
    sum_rf.assign(n_max, 0.0);
    sum_r.assign(n_max, 0.0);
    sum_n.assign(n_max, 0.0);
}

size_t common_speculative_pruner::keep(llama_seq_id seq_id, const std::vector<float> & probabilities) {
    auto & seq = state(seq_id);
    const int64_t t_us = ggml_time_us();

    // the previous cycle of this sequence ends where this one starts
    if (seq.verified && seq.t_us >= 0 && seq.i_cost < costs.size()) {
        const double ms = (t_us - seq.t_us) / 1000.0;
        const double n_tokens = static_cast<double>(seq.n_accepted);

        // the cycle is a sample of its width only if the cycle before had the same width: the first cycle at a width
        // can include building its graph, which costs as much as a few cycles and would make a width that ANS uses
        // rarely look slow, so that ANS would use it even less
        auto & cost = costs[seq.i_cost];
        const double fit = cost.ms + ms_per_token * n_tokens;
        if (seq.i_cost_prev == seq.i_cost && (cost.n_samples < ANS_COST_MIN || fit <= 0.0 || ms < ANS_COST_OUTLIER * fit)) {
            const double keep = 1.0 - ANS_COST_DECAY;
            cost.s_n  = keep * cost.s_n  + 1.0;
            cost.s_a  = keep * cost.s_a  + n_tokens;
            cost.s_t  = keep * cost.s_t  + ms;
            cost.s_aa = keep * cost.s_aa + n_tokens * n_tokens;
            cost.s_at = keep * cost.s_at + n_tokens * ms;
            cost.n_samples++;
            cost.last_cycle = n_cycles;
            fit_costs();
        }

        const double tokens = n_tokens + 1.0;
        if (n_rate == 0) {
            rate_tokens = tokens;
            rate_ms     = ms;
        } else {
            rate_tokens += ANS_RATE_DECAY * (tokens - rate_tokens);
            rate_ms     += ANS_RATE_DECAY * (ms     - rate_ms);
        }
        n_rate++;
    }

    seq.i_cost_prev = seq.verified ? seq.i_cost : costs.size();
    seq.pending     = false;
    seq.verified    = false;
    seq.i_cost      = costs.size();
    seq.t_us        = t_us;
    n_cycles++;

    const size_t n = probabilities.size();
    seq.feature.resize(n);
    seq.p_accept.resize(n);
    for (size_t i = 0; i < n; ++i) {
        seq.feature[i]  = ans_feature(probabilities[i]);
        seq.p_accept[i] = i < intercept.size() ? 1.0 / (1.0 + std::exp(-(slope * seq.feature[i] + intercept[i]))) : 0.0;
    }

    // the widths that this draft can fill
    size_t n_fit = 0;
    while (n_fit < costs.size() && static_cast<size_t>(costs[n_fit].width) - 1 <= n) {
        n_fit++;
    }

    size_t best = costs.size();

    // a width with too few samples, or without a recent one, is used until it has a new sample (two cycles or more)
    for (size_t i = 0; i < n_fit; ++i) {
        const auto & cost = costs[i];
        const bool timed = cost.n_samples >= ANS_COST_MIN && n_cycles - cost.last_cycle <= ANS_COST_REFRESH;
        if (!timed && (best == costs.size() || cost.n_samples <= costs[best].n_samples)) {
            best = i;
        }
    }

    if (best == costs.size()) {
        // Dinkelbach: the best (1 + expected) - rate * time maximizes the tokens per time over many cycles; the
        // per-cycle ratio (1 + expected) / time serves until the rate is known
        const bool   dinkelbach = n_rate >= ANS_RATE_MIN;
        const double rate       = rate_ms > 0.0 ? rate_tokens / rate_ms : 0.0;

        double survival   = 1.0;
        double expected   = 0.0;
        double best_value = -std::numeric_limits<double>::infinity();
        size_t i_pos      = 0;
        for (size_t i = 0; i < n_fit; ++i) {
            const size_t n_keep = static_cast<size_t>(costs[i].width) - 1;
            for (; i_pos < n_keep; ++i_pos) {
                survival *= seq.p_accept[i_pos];
                expected += survival;
            }
            const double time  = costs[i].ms + ms_per_token * expected;
            const double value = dinkelbach ? (1.0 + expected) - rate * time : (1.0 + expected) / time;
            if (value > best_value) {
                best_value = value;
                best = i;
            }
        }
    }

    if (n_cycles % ANS_LOG_CYCLES == 0) {
        LOG_INF("%s: %s\n", __func__, describe().c_str());
    }

    if (best == costs.size()) {
        // the draft is shorter than every width: verify all of it, and learn from it without timing it
        seq.pending = true;
        seq.n_kept  = n;
        return n;
    }

    const size_t n_keep = static_cast<size_t>(costs[best].width) - 1;
    seq.i_cost = best;
    seq.n_kept = n_keep;
    if (n_keep == 0) {
        // no draft: the target decodes one token and no accept follows
        seq.verified   = true;
        seq.n_accepted = 0;
    } else {
        seq.pending = true;
    }
    return n_keep;
}

void common_speculative_pruner::accept(llama_seq_id seq_id, size_t n_accepted) {
    auto & seq = state(seq_id);
    if (!seq.pending) {
        // a cycle that ANS did not prune (a draft without probabilities) cannot be timed
        seq.verified = false;
        return;
    }

    seq.pending    = false;
    seq.verified   = true;
    seq.n_accepted = std::min(n_accepted, seq.n_kept);

    // labels: an accepted position is 1, the first rejected one is 0, and the positions after it have none
    for (size_t i = 0; i < intercept.size() && i < seq.n_kept && i <= seq.n_accepted; ++i) {
        const double y = i < seq.n_accepted ? 1.0 : 0.0;
        const double p = seq.p_accept[i];
        const double f = seq.feature[i];
        const double w = p * (1.0 - p);
        sum_wff[i] += w * f * f;
        sum_wf[i]  += w * f;
        sum_w[i]   += w;
        sum_rf[i]  += (y - p) * f;
        sum_r[i]   += y - p;
        sum_n[i]   += 1.0;
    }

    if (++n_updates % ANS_REFIT_CYCLES == 0) {
        refit();
    }
}

// one damped Newton (IRLS) step on the sums of the round, as in vLLM, then a new round
// the Hessian has one row for the slope and a diagonal for the intercepts, so the step has a closed form
void common_speculative_pruner::refit() {
    double h_slope = ANS_RIDGE;
    double g_slope = 0.0;
    double n_total = 0.0;
    for (size_t i = 0; i < intercept.size(); ++i) {
        const double h_i = sum_w[i] + ANS_RIDGE;
        h_slope += sum_wff[i] - sum_wf[i] * sum_wf[i] / h_i;
        g_slope += sum_rf[i]  - sum_wf[i] * sum_r[i]  / h_i;
        n_total += sum_n[i];
    }

    double step = g_slope / h_slope * n_total / (n_total + ANS_DAMPING);
    if (!std::isfinite(step) || slope + step < 0.0) {
        step = 0.0;
    }
    slope += step;

    for (size_t i = 0; i < intercept.size(); ++i) {
        const double step_i = (sum_r[i] - sum_wf[i] * step) / (sum_w[i] + ANS_RIDGE) * sum_n[i] / (sum_n[i] + ANS_DAMPING);
        if (std::isfinite(step_i)) {
            intercept[i] += step_i;
        }
        sum_wff[i] = sum_wf[i] = sum_w[i] = sum_rf[i] = sum_r[i] = sum_n[i] = 0.0;
    }
}

// least squares of the cycle times: a time per width and one time per accepted token for all widths
void common_speculative_pruner::fit_costs() {
    double num = 0.0;
    double den = 0.0;
    for (const auto & cost : costs) {
        if (cost.s_n > 0.0) {
            num += cost.s_at - cost.s_a * cost.s_t / cost.s_n;
            den += cost.s_aa - cost.s_a * cost.s_a / cost.s_n;
        }
    }
    ms_per_token = den > 1e-9 ? std::max(0.0, num / den) : 0.0;
    for (auto & cost : costs) {
        if (cost.s_n > 0.0) {
            // a noisy slope must not make a width look free
            cost.ms = std::max((cost.s_t - ms_per_token * cost.s_a) / cost.s_n, 0.25 * cost.s_t / cost.s_n);
        }
    }
}

void common_speculative_pruner::begin(llama_seq_id seq_id) {
    // the time since the last cycle of the previous prompt is not a cycle time
    auto & seq = state(seq_id);
    seq.pending     = false;
    seq.verified    = false;
    seq.t_us        = -1;
}

common_speculative_pruner::seq_state & common_speculative_pruner::state(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0);
    if (static_cast<size_t>(seq_id) >= seqs.size()) {
        seqs.resize(static_cast<size_t>(seq_id) + 1);
    }
    return seqs[seq_id];
}

std::string common_speculative_pruner::describe() const {
    std::string result = "learned online, widths";
    for (const auto & cost : costs) {
        result += string_format(" %d (%.2f ms)", cost.width, cost.ms);
    }
    result += string_format(", %.3f ms per accepted token, rate %.3f tokens/ms, slope %.3f, intercepts",
            ms_per_token, rate_ms > 0.0 ? rate_tokens / rate_ms : 0.0, slope);
    for (const double b : intercept) {
        result += string_format(" %.2f", b);
    }
    return result;
}

#include "speculative-prune.h"

#include "ggml.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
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
static constexpr size_t  ANS_COST_RECENT  = 16;           // a width's time is the median of this many latest samples
static constexpr size_t  ANS_COST_EXPLORE = 3;            // the samples that one exploration of a width takes
static constexpr double  ANS_RATE_DECAY   = 1.0 / 128.0;  // EMA of the decode rate
static constexpr int64_t ANS_RATE_MIN     = 16;           // the cycles before the Dinkelbach rule replaces the ratio rule

static double ans_feature(float p) {
    const double q = std::clamp((double) p, 1e-12, 1.0 - 1e-12);
    return std::clamp(std::log(q) - std::log1p(-q), -ANS_MAX_LOG_ODDS, ANS_MAX_LOG_ODDS);
}

common_speculative_pruner::common_speculative_pruner(
        const std::string & path, size_t n_max, size_t n_min) : fixed(true), costs(n_max + 2) {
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
    for (const int width : widths) {
        if (width < 1 || static_cast<size_t>(width) > n_rows) {
            throw std::runtime_error("ANS calibration width is outside the draft block");
        }
        if (static_cast<size_t>(width) <= n_min) {
            continue;
        }
        const double cost = table.at(static_cast<size_t>(width) - 1).get<double>();
        if (!(cost > 0.0) || !std::isfinite(cost)) {
            throw std::runtime_error("ANS calibration cycle times must be finite and positive");
        }
        costs[width].used = true;
        costs[width].ms = cost;
    }
}

common_speculative_pruner::common_speculative_pruner(
        const std::vector<int> & widths, uint32_t n_seq) : costs(widths.back() + 1), seqs(n_seq) {
    for (const int width : widths) {
        costs[width].used = true;
    }
    const size_t n_max = static_cast<size_t>(widths.back()) - 1;
    intercept.assign(n_max, ANS_INTERCEPT_INIT);
    sum_wff.assign(n_max, 0.0);
    sum_wf.assign(n_max, 0.0);
    sum_w.assign(n_max, 0.0);
    sum_rf.assign(n_max, 0.0);
    sum_r.assign(n_max, 0.0);
    sum_n.assign(n_max, 0.0);
    slope = ANS_SLOPE_INIT;
}

size_t common_speculative_pruner::keep_fixed(const std::vector<float> & probabilities) const {
    double prefix_p = 1.0;
    double expected = 0.0;
    double best_tps = -std::numeric_limits<double>::infinity();
    size_t keep = probabilities.size();
    size_t i = 0;
    for (size_t width = 1; width < costs.size() && width <= probabilities.size() + 1; ++width) {
        const auto & cost = costs[width];
        if (!cost.used) {
            continue;
        }
        const size_t n_keep = width - 1;
        for (; i < n_keep; ++i) {
            prefix_p *= probabilities[i];
            expected += scale * std::pow(prefix_p, power);
        }
        const double tps = (1.0 + expected) / cost.ms;
        if (tps > best_tps) {
            best_tps = tps;
            keep = n_keep;
        }
    }
    return keep;
}

size_t common_speculative_pruner::keep(llama_seq_id seq_id, const std::vector<float> & probabilities) {
    if (fixed) {
        return keep_fixed(probabilities);
    }
    auto & seq = seqs[seq_id];
    const int64_t t_us = ggml_time_us();

    if (seq.verified && seq.t_us >= 0 && seq.width > 0) {
        const double ms = (t_us - seq.t_us) / 1000.0;
        const double n_tokens = static_cast<double>(seq.n_accepted);

        // the cycle is a sample of its width only if the cycle before had the same width
        auto & cost = costs[seq.width];
        const double fit = cost.ms + ms_per_token * n_tokens;
        if (seq.previous_width == seq.width && (cost.n_samples < ANS_COST_MIN || fit <= 0.0 || ms < ANS_COST_OUTLIER * fit)) {
            const double keep = 1.0 - ANS_COST_DECAY;
            cost.s_n  = keep * cost.s_n  + 1.0;
            cost.s_a  = keep * cost.s_a  + n_tokens;
            cost.s_t  = keep * cost.s_t  + ms;
            cost.s_aa = keep * cost.s_aa + n_tokens * n_tokens;
            cost.s_at = keep * cost.s_at + n_tokens * ms;
            cost.n_samples++;
            cost.last_cycle = n_cycles;
            const double t0 = ms - ms_per_token * n_tokens;
            if (cost.recent.size() < ANS_COST_RECENT) {
                cost.recent.push_back(t0);
            } else {
                cost.recent[cost.i_recent] = t0;
                cost.i_recent = (cost.i_recent + 1) % ANS_COST_RECENT;
            }
            if (cost.explore > 0) {
                cost.explore--;
            }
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

    seq.previous_width = seq.verified ? seq.width : 0;
    seq.verified    = false;
    seq.width       = 0;
    seq.t_us        = t_us;
    n_cycles++;

    const size_t n = probabilities.size();
    seq.feature.resize(n);
    seq.p_accept.resize(n);
    for (size_t i = 0; i < n; ++i) {
        seq.feature[i]  = ans_feature(probabilities[i]);
        seq.p_accept[i] = i < intercept.size() ? 1.0 / (1.0 + std::exp(-(slope * seq.feature[i] + intercept[i]))) : 0.0;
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
        const bool timed = cost.n_samples >= ANS_COST_MIN && n_cycles - cost.last_cycle <= ANS_COST_REFRESH;
        if (!timed && cost.explore == 0) {
            cost.explore = ANS_COST_EXPLORE;
        }
        if (cost.explore > 0 && (best == 0 || cost.n_samples <= costs[best].n_samples)) {
            best = w;
        }
    }

    if (best == 0) {
        // Dinkelbach: the best (1 + expected) - rate * time maximizes the tokens per time over many cycles; the
        // per-cycle ratio (1 + expected) / time serves until the rate is known
        const bool   dinkelbach = n_rate >= ANS_RATE_MIN;
        const double rate       = rate_ms > 0.0 ? rate_tokens / rate_ms : 0.0;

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
            const double time  = costs[w].ms + ms_per_token * expected;
            const double value = dinkelbach ? (1.0 + expected) - rate * time : (1.0 + expected) / time;
            if (value > best_value) {
                best_value = value;
                best = w;
            }
        }
    }

    if (best == 0) {
        // the draft is shorter than every width: verify all of it, and learn from it without timing it
        seq.n_kept  = n;
        return n;
    }

    const size_t n_keep = best - 1;
    seq.width = best;
    seq.n_kept = n_keep;
    if (n_keep == 0) {
        // no draft: the target decodes one token and no accept follows
        seq.verified   = true;
        seq.n_accepted = 0;
    }
    return n_keep;
}

void common_speculative_pruner::accept(llama_seq_id seq_id, size_t n_accepted) {
    if (fixed) {
        return;
    }
    auto & seq = seqs[seq_id];
    if (seq.n_kept == 0) {
        // ANS did not prune this draft
        seq.verified = false;
        return;
    }
    seq.verified   = true;
    seq.n_accepted = n_accepted;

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
    seq.n_kept = 0;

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

// the time per accepted token by least squares over all widths, and the time of each width as the median of its
// latest samples, which a slow sample (a graph capture after the KV cache grew) does not move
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
        if (!cost.recent.empty()) {
            std::vector<double> v = cost.recent;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            // a noisy slope must not make a width look free
            cost.ms = std::max(v[v.size() / 2], 0.25 * cost.s_t / cost.s_n);
        }
    }
}

void common_speculative_pruner::begin(llama_seq_id seq_id) {
    if (fixed) {
        return;
    }
    auto & seq = seqs[seq_id];
    seq.verified    = false;
    seq.n_kept      = 0;
    seq.t_us        = -1;
}

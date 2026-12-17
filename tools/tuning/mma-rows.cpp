#include "mma-rows.h"

#include "bench.h"
#include "fa-vec.h"
#include "ggml-backend.h"
#include "ggml-metal-tuning.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

using ggml_metal_tuning::MMA_ROWS_MAX_DEFAULT;
using ggml_metal_tuning::MMA_ROWS_MAX_TUNED;

struct mma_shape {
    int       m;  // src0 rows (output features)
    int       k;  // src0 columns
    int       n;  // src1 rows
    ggml_type type;
};

static ggml_tensor * mma_build_graph(ggml_context * ctx, const mma_shape & s) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, s.type, s.k, s.m);
    ggml_set_name(a, "a");

    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.k, s.n);
    ggml_set_name(b, "b");

    ggml_tensor * scale = nullptr;
    if (ggml_needs_scale(s.type)) {
        scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(scale, "s");
    }

    return ggml_mul_mat_ext(ctx, a, b, scale, nullptr);
}

static unsigned mma_cell_seed(const mma_shape & s, unsigned base) {
    unsigned h = base;
    for (int v : { s.m, s.k, s.n, (int) s.type }) {
        h = h * 1000003u + (unsigned) v;
    }
    return h;
}

// src0 does not depend on n: quantize it once per (type, m, k) and copy it into the next cells
struct mma_src0_cache {
    ggml_type            type = GGML_TYPE_COUNT;
    int                  m    = 0;
    int                  k    = 0;
    std::vector<uint8_t> data;
};

static void mma_init_tensors(ggml_context * ctx, const mma_shape & s, unsigned base_seed, mma_src0_cache & cache) {
    std::mt19937 rng(mma_cell_seed(s, base_seed));

    ggml_tensor * a = ggml_get_tensor(ctx, "a");
    ggml_tensor * b = ggml_get_tensor(ctx, "b");

    if (cache.type == s.type && cache.m == s.m && cache.k == s.k) {
        ggml_backend_tensor_set(a, cache.data.data(), 0, cache.data.size());
    } else {
        init_tensor_uniform(a, rng, -1.0f, 1.0f);
        cache.type = s.type;
        cache.m    = s.m;
        cache.k    = s.k;
        cache.data.resize(ggml_nbytes(a));
        ggml_backend_tensor_get(a, cache.data.data(), 0, cache.data.size());
    }

    init_tensor_uniform(b, rng, -1.0f, 1.0f);

    if (ggml_tensor * scale = ggml_get_tensor(ctx, "s")) {
        const float one = 1.0f;
        ggml_backend_tensor_set(scale, &one, 0, sizeof(one));
    }
}

using set_override_t   = void (*)(int);
using clear_override_t = void (*)(void);
using device_token_t   = const char * (*) (ggml_backend_dev_t);

struct mma_procs {
    set_override_t   set_ov    = nullptr;
    clear_override_t clr_ov    = nullptr;
    device_token_t   dev_token = nullptr;

    bool ok() const { return set_ov && clr_ov && dev_token; }
};

static mma_procs mma_resolve_procs(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    mma_procs p;
    p.set_ov =
        (set_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_mma_rows_override");
    p.clr_ov =
        (clear_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_mma_rows_override");
    p.dev_token = (device_token_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_device_token");

    return p;
}

static bool mma_filter_has(const char * filter, const char * name) {
    if (!filter) {
        return true;
    }

    const std::string f = std::string(",") + filter + ",";

    return f.find(std::string(",") + name + ",") != std::string::npos;
}

bool tuner_mma_rows_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts) {
    const mma_procs procs = mma_resolve_procs(dev);
    if (!procs.ok()) {
        fprintf(stderr, "error: metal mma_rows tuning procs unavailable\n");
        return false;
    }

    const char * dev_token = procs.dev_token(dev);

    struct dtype_t {
        ggml_type    type;
        const char * token;
    };

    // the src0 types of ggml_metal_mul_mv_mma_type_supported in ggml-metal-common.cpp
    const dtype_t dtypes[] = {
        { GGML_TYPE_F32,     "GGML_TYPE_F32"     },
        { GGML_TYPE_F16,     "GGML_TYPE_F16"     },
        { GGML_TYPE_BF16,    "GGML_TYPE_BF16"    },
        { GGML_TYPE_Q4_0,    "GGML_TYPE_Q4_0"    },
        { GGML_TYPE_Q4_1,    "GGML_TYPE_Q4_1"    },
        { GGML_TYPE_Q5_0,    "GGML_TYPE_Q5_0"    },
        { GGML_TYPE_Q5_1,    "GGML_TYPE_Q5_1"    },
        { GGML_TYPE_Q8_0,    "GGML_TYPE_Q8_0"    },
        { GGML_TYPE_Q2_K,    "GGML_TYPE_Q2_K"    },
        { GGML_TYPE_Q3_K,    "GGML_TYPE_Q3_K"    },
        { GGML_TYPE_Q4_K,    "GGML_TYPE_Q4_K"    },
        { GGML_TYPE_Q5_K,    "GGML_TYPE_Q5_K"    },
        { GGML_TYPE_Q6_K,    "GGML_TYPE_Q6_K"    },
        { GGML_TYPE_Q1_0,    "GGML_TYPE_Q1_0"    },
        { GGML_TYPE_Q2_0,    "GGML_TYPE_Q2_0"    },
        { GGML_TYPE_TQ2_0,   "GGML_TYPE_TQ2_0"   },
        { GGML_TYPE_IQ1_S,   "GGML_TYPE_IQ1_S"   },
        { GGML_TYPE_IQ1_M,   "GGML_TYPE_IQ1_M"   },
        { GGML_TYPE_IQ2_XXS, "GGML_TYPE_IQ2_XXS" },
        { GGML_TYPE_IQ2_XS,  "GGML_TYPE_IQ2_XS"  },
        { GGML_TYPE_IQ2_S,   "GGML_TYPE_IQ2_S"   },
        { GGML_TYPE_IQ3_XXS, "GGML_TYPE_IQ3_XXS" },
        { GGML_TYPE_IQ3_S,   "GGML_TYPE_IQ3_S"   },
        { GGML_TYPE_IQ4_NL,  "GGML_TYPE_IQ4_NL"  },
        { GGML_TYPE_IQ4_XS,  "GGML_TYPE_IQ4_XS"  },
        { GGML_TYPE_MXFP4,   "GGML_TYPE_MXFP4"   },
        { GGML_TYPE_NVFP4,   "GGML_TYPE_NVFP4"   },
        { GGML_TYPE_F8_E4M3, "GGML_TYPE_F8_E4M3" },
    };

    // (m, k): FFN up and down, attention, KV projection
    const int shapes[][2] = {
        { 14336, 4096  },
        { 4096,  14336 },
        { 2048,  2048  },
        { 2048,  512   },
    };

    // first, middle and last src1 row count of the second 16-row MMA threadgroup; 17 pads it the most
    const int n_select[] = { 17, 24, 32 };

    const double TUNE_THETA = 1.05;  // min AGGREGATE speedup vs the default cap to tune at all

    // each cell is timed in this many independently shuffled rounds; the median rejects up to (N-1)/2 stalled rounds
    const int N_ROUNDS = 5;

    const cooldown_opts cool = {
        opts.cooldown, opts.cool_drift, opts.cool_eps, opts.cool_max_wait, opts.cool_max_retry,
    };

    if (opts.dk_filter) {
        fprintf(stderr, "warning: --dk does not apply to mma-rows, ignored\n");
    }

    fprintf(stderr, "seed=%u reps=%d cooldown=%s (drift=%.2f eps=%.2f max_wait=%ds max_retry=%d)\n", opts.seed,
            opts.reps, cool.enabled ? "on" : "off", cool.drift, cool.eps, cool.max_wait, cool.max_retry);
    fprintf(stderr, "device token: %s\n", dev_token);
    fprintf(stderr, "rows_max: default=%d candidate=%d gate=%.2fx rounds=%d\n", MMA_ROWS_MAX_DEFAULT,
            MMA_ROWS_MAX_TUNED, TUNE_THETA, N_ROUNDS);

    mma_src0_cache cache;

    // a fixed cell timed before each measured cell: start every cell from the fastest GPU state seen so far
    mma_src0_cache ref_cache;
    const mma_shape ref_sh   = { 2048, 2048, MMA_ROWS_MAX_TUNED, GGML_TYPE_F16 };
    perf_cell       ref_cell = build_perf_cell(
        backend, [&](ggml_context * ctx) { return mma_build_graph(ctx, ref_sh); },
        [&](ggml_context * ctx) { mma_init_tensors(ctx, ref_sh, opts.seed, ref_cache); },
        [&](ggml_tensor *) { return (uint64_t) 2 * ref_sh.m * ref_sh.n * ref_sh.k; });
    double ref_min = 0.0;

    // wait until the reference cell is back within cool_eps of its best time, up to cool_max_wait
    // after that its current time becomes the new best: one fast outlier must not block every later cell
    auto wait_cool = [&](const char * label) {
        if (!cool.enabled || ref_cell.gf == nullptr) {
            return;
        }
        int waited = 0;
        for (int sleep_s = 2;; sleep_s = std::min(sleep_s * 2, 32)) {
            const double t = time_cell_median(backend, ref_cell, opts.reps);
            if (ref_min == 0.0 || t < ref_min) {
                ref_min = t;
            }
            if (t <= ref_min * (1.0 + cool.eps)) {
                if (waited > 0) {
                    fprintf(stderr, "# COOL steady after %ds before %s\n", waited, label);
                }
                return;
            }
            if (waited >= cool.max_wait) {
                fprintf(stderr, "# COOL gave up after %ds before %s, new reference %.1f (was %.1f)\n", waited, label,
                        t, ref_min);
                ref_min = t;
                return;
            }
            const int s = std::min(sleep_s, cool.max_wait - waited);
            fprintf(stderr, "# COOL ref %.1f vs %.1f, sleeping %ds before %s\n", t, ref_min, s, label);
            std::this_thread::sleep_for(std::chrono::seconds(s));
            waited += s;
        }
    };

    int n_untrusted = 0;

    for (const auto & dtype : dtypes) {
        if (!mma_filter_has(opts.dtype_filter, ggml_type_name(dtype.type))) {
            continue;
        }

        fprintf(stderr, "\n### dtype=%s\n", ggml_type_name(dtype.type));

        // candidate 0 is the default cap (the anchor), candidate 1 the tuned cap, timed back to back in each round
        // a clock change between rounds moves both, so a cell is judged on its per-round ratios, not absolute times
        struct mma_cell {
            bool   trusted = true;
            double t_base  = 0.0;  // median over the rounds
            double t_mma   = 0.0;
            double ratio   = 0.0;  // median of t_mma / t_base over the rounds
            double spread  = 0.0;  // (max - min) / median of the ratios
        };

        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        auto measure = [&](const mma_shape & sh, const char * label, mma_cell & c) {
            perf_cell cell = build_perf_cell(
                backend, [&](ggml_context * ctx) { return mma_build_graph(ctx, sh); },
                [&](ggml_context * ctx) { mma_init_tensors(ctx, sh, opts.seed, cache); },
                [&](ggml_tensor *) { return (uint64_t) 2 * sh.m * sh.n * sh.k; });

            if (cell.gf == nullptr) {
                return false;
            }

            const int rows[2] = { MMA_ROWS_MAX_DEFAULT, MMA_ROWS_MAX_TUNED };

            std::mt19937        rng(mma_cell_seed(sh, opts.seed));
            std::vector<double> tb, tm, ratio;

            c = mma_cell();
            for (int round = 0; round < N_ROUNDS; ++round) {
                std::vector<int> order = { 0, 1 };
                std::shuffle(order.begin(), order.end(), rng);

                const cell_result rr = measure_cell(
                    backend, cell, opts.reps, order, [&](int i) { procs.set_ov(rows[i]); }, [&]() { procs.clr_ov(); },
                    0, cool, label);

                if (!rr.trusted || rr.t[0] <= 0.0 || rr.t[1] <= 0.0) {
                    c.trusted = false;
                    return true;
                }
                tb.push_back(rr.t[0]);
                tm.push_back(rr.t[1]);
                ratio.push_back(rr.t[1] / rr.t[0]);
            }

            c.t_base = median(tb);
            c.t_mma  = median(tm);
            c.ratio  = median(ratio);
            const auto mm = std::minmax_element(ratio.begin(), ratio.end());
            c.spread      = (*mm.second - *mm.first) / c.ratio;

            // the median ratio is only meaningful if most rounds agree with it
            const auto n_agree = std::count_if(ratio.begin(), ratio.end(),
                                               [&](double v) { return std::fabs(v / c.ratio - 1.0) <= cool.drift; });
            if (2 * n_agree <= (long) ratio.size()) {
                fprintf(stderr, "# WARN round ratios disagree (%ld of %zu within %.0f%%) %s\n", (long) n_agree,
                        ratio.size(), 100.0 * cool.drift, label);
                c.trusted = false;
            }

            return true;
        };

        bool        complete = true;
        bool        harm     = false;
        double      sum_base = 0.0;
        double      sum_mma  = 0.0;
        double      worst    = 0.0;
        std::string worst_at;

        for (const auto & s : shapes) {
            for (int n : n_select) {
                const mma_shape sh = { s[0], s[1], n, dtype.type };

                char label[128];
                snprintf(label, sizeof(label), "%s m=%d k=%d n=%d", ggml_type_name(sh.type), sh.m, sh.k, n);

                // a cell whose rounds disagree is re-measured from a settled GPU, up to cool_max_retry times
                mma_cell c;
                bool     supported = true;
                for (int attempt = 0; attempt <= cool.max_retry; ++attempt) {
                    wait_cool(label);
                    supported = measure(sh, label, c);
                    if (!supported || c.trusted) {
                        break;
                    }
                    if (attempt < cool.max_retry) {
                        fprintf(stderr, "# REDO %s\n", label);
                    }
                }
                if (!supported) {
                    fprintf(stderr, "# SKIP unsupported %s\n", label);
                    complete = false;
                    continue;
                }
                if (!c.trusted) {
                    n_untrusted++;
                    fprintf(stderr, "# DROP untrusted cell %s\n", label);
                    complete = false;
                    continue;
                }

                fprintf(stderr, "# dtype=%s m=%d k=%d n=%d: default=%.1f mma=%.1f  %.3fx  ratio spread=%.1f%%\n",
                        ggml_type_name(sh.type), sh.m, sh.k, n, c.t_base, c.t_mma, 1.0 / c.ratio, 100.0 * c.spread);

                sum_base += c.t_base;
                sum_mma  += c.t_mma;

                const double over = c.ratio - 1.0;
                if (over > 0.0) {
                    harm = true;
                    if (over > worst) {
                        worst    = over;
                        worst_at = "m=" + std::to_string(sh.m) + " k=" + std::to_string(sh.k) +
                                   " n=" + std::to_string(n);
                    }
                }
            }
        }

        const double gain = sum_mma > 0.0 ? sum_base / sum_mma : 0.0;

        if (!complete) {
            fprintf(stderr, "# => %s keeps %d: incomplete sweep\n", ggml_type_name(dtype.type), MMA_ROWS_MAX_DEFAULT);
        } else if (harm) {
            fprintf(stderr, "# => %s keeps %d: aggregate %.3fx, but +%.2f%% vs default at %s\n",
                    ggml_type_name(dtype.type), MMA_ROWS_MAX_DEFAULT, gain, 100.0 * worst, worst_at.c_str());
        } else if (gain < TUNE_THETA) {
            fprintf(stderr, "# => %s keeps %d: aggregate %.3fx below gate\n", ggml_type_name(dtype.type),
                    MMA_ROWS_MAX_DEFAULT, gain);
        } else {
            fprintf(stderr, "# => %s rows_max=%d: aggregate %.3fx\n", ggml_type_name(dtype.type), MMA_ROWS_MAX_TUNED,
                    gain);
            printf("    { %s, %s, %d },\n", dev_token, dtype.token, MMA_ROWS_MAX_TUNED);
            fflush(stdout);
        }
    }

    if (n_untrusted > 0) {
        fprintf(stderr, "\n%d cells excluded as untrusted (see DROP lines above)\n", n_untrusted);
    }

    return true;
}

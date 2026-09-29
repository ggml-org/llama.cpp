#include "fa-vec.h"

#include "bench.h"
#include "ggml-backend.h"
#include "ggml-metal-tuning.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

// grid and criteria shared by the sweep, --pool and --evaluate
struct shape_t {
    int dk, dv;
};

static const shape_t shapes[] = {
    { 32,  32  },
    { 64,  64  },
    { 96,  96  },
    { 128, 128 },
    { 192, 192 },
    { 192, 128 },
    { 256, 256 },
    { 320, 256 },
    { 512, 512 },
    { 576, 512 }
};

// nsg is a pipeline specialization constant (1 up to ne11=2048, 2 up to 4096, 4 above), so ne11
// bucket 1 takes two samples to cover both of its regimes. Bucket 0 is not sampled at all: the
// runtime leaves short KV at baseline, so no measurement there can reach the table.
static const int ne11_rep[] = { 2048, 3072, 8192, 32768 };
static const int ne01_rep[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16 };  // point buckets (1-4) + tail mod-4 cycle + anchor

struct dtype_t {
    ggml_type    type;
    const char * token;
};

static const dtype_t dtypes[] = {
    { GGML_TYPE_F16,  "GGML_TYPE_F16"  },
    { GGML_TYPE_Q4_0, "GGML_TYPE_Q4_0" },
    { GGML_TYPE_Q4_1, "GGML_TYPE_Q4_1" },
    { GGML_TYPE_Q5_0, "GGML_TYPE_Q5_0" },
    { GGML_TYPE_Q5_1, "GGML_TYPE_Q5_1" },
    { GGML_TYPE_Q8_0, "GGML_TYPE_Q8_0" },
};

static const double TUNE_TAU   = 0.05;  // max POINTWISE regret to ride a domain default
static const double TUNE_THETA = 1.05;  // min AGGREGATE bucket speedup vs baseline to tune at all

// ---- sweep ----

// GQA spec-decode shape: enough query heads to keep the GPU busy so the Q>1 K/V-reuse
// benefit is visible. nh KV heads, nr2 query heads each, nr3 batches.
static const int FA_NH  = 4;
static const int FA_NR2 = 8;
static const int FA_NR3 = 1;

struct fa_shape {
    int       dk;
    int       dv;
    int       ne01;  // query rows
    int       ne11;  // KV length
    ggml_type type_kv;
};

// mirrors test_flash_attn_ext::build_graph for the subset this tuner sweeps
// (mask=true, sinks=false, prec=F32, type_K==type_V, no permute)
static ggml_tensor * fa_build_graph(ggml_context * ctx, const fa_shape & s) {
    const int64_t dk_padded = GGML_PAD(s.dk, ggml_blck_size(s.type_kv));
    const int64_t dv_padded = GGML_PAD(s.dv, ggml_blck_size(s.type_kv));

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk_padded, s.ne01, FA_NH * FA_NR2, FA_NR3);
    ggml_set_name(q, "q");

    // K/V are views of a 2x-tall parent, as they are of the KV cache in production
    ggml_tensor * k0 = ggml_new_tensor_4d(ctx, s.type_kv, dk_padded, 2 * s.ne11, FA_NH, FA_NR3);
    ggml_tensor * k  = ggml_view_4d(ctx, k0, dk_padded, s.ne11, FA_NH, FA_NR3, k0->nb[1], k0->nb[2], k0->nb[3], 0);
    ggml_set_name(k, "k");

    ggml_tensor * v = nullptr;
    if (dk_padded == 576 && dv_padded == 512) {
        // MLA: the V cache is a sub-view of the K cache
        v = ggml_view_4d(ctx, k, dv_padded, s.ne11, FA_NH, FA_NR3, k->nb[1], k->nb[2], k->nb[3], 0);
    } else {
        ggml_tensor * v0 = ggml_new_tensor_4d(ctx, s.type_kv, dv_padded, 2 * s.ne11, FA_NH, FA_NR3);
        v                = ggml_view_4d(ctx, v0, dv_padded, s.ne11, FA_NH, FA_NR3, v0->nb[1], v0->nb[2], v0->nb[3], 0);
    }
    ggml_set_name(v, "v");

    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.ne11, s.ne01, 1, FA_NR3);
    ggml_set_name(m, "m");

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) s.dk), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_set_name(out, "out");

    return out;
}

static uint64_t fa_op_flops(const fa_shape & s) {
    // Q*K^T is ne01 x dk x ne11, P*V is ne01 x ne11 x dv, per head
    return (uint64_t) 2 * FA_NH * FA_NR2 * s.ne01 * (s.dk + s.dv) * s.ne11 * FA_NR3;
}

static void fa_init_uniform(ggml_tensor * t, std::mt19937 & rng, float min, float max) {
    const size_t nels = ggml_nelements(t);

    std::vector<float>                    data(nels);
    std::uniform_real_distribution<float> dist(min, max);
    for (size_t i = 0; i < nels; i++) {
        data[i] = dist(rng);
    }

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(float));
        return;
    }

    GGML_ASSERT(ggml_is_quantized(t->type) || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
    GGML_ASSERT(nels % ggml_blck_size(t->type) == 0);

    std::vector<float> imatrix(t->ne[0], 1.0f);
    const float *      im = imatrix.data();
    if (!ggml_quantize_requires_imatrix(t->type)) {
        // when the imatrix is optional, exercise both paths; pick via one of the random numbers
        if (data[0] > 0.5f * (min + max)) {
            im = nullptr;
        }
    }

    const size_t blck_size = ggml_blck_size(t->type);
    const size_t n_blocks  = nels / blck_size;

    std::vector<uint8_t> dataq(ggml_row_size(t->type, nels));
    ggml_quantize_chunk(t->type, data.data(), dataq.data(), 0, n_blocks, blck_size, im);

    ggml_backend_tensor_set(t, dataq.data(), 0, dataq.size());
}

// mirrors init_tensor_kq_mask: f16 mask with ~20% of its blocks set to -INF or zero.
// the -INF blocks are what drives the kernel's skip-INF path, so this pattern is
// load-bearing for the timings, not just for numerics.
static void fa_init_kq_mask(ggml_tensor * t, std::mt19937 & rng, float min, float max) {
    GGML_ASSERT(t->type == GGML_TYPE_F16);

    const int32_t ne0 = (int32_t) t->ne[0];
    const int32_t ne1 = (int32_t) t->ne[1];
    const int32_t ne2 = (int32_t) t->ne[2];
    const int32_t ne3 = (int32_t) t->ne[3];

    std::vector<float>       data_f32(size_t(ne0) * ne1 * ne2 * ne3);
    std::vector<ggml_fp16_t> data_f16(size_t(ne0) * ne1 * ne2 * ne3);

    std::uniform_real_distribution<float> dis(min, max);
    for (size_t i = 0; i < data_f32.size(); i++) {
        data_f32[i] = dis(rng);
    }

    const int blck0 = 128;
    const int blck1 = 64;

    const int n_inf_zero_blocks = 0.2 * (ne0 * ne1 * ne2 * ne3) / (blck0 * blck1);

    for (int b = 0; b < n_inf_zero_blocks; b++) {
        const int p3 = (int) (rng() % ne3);
        const int p2 = (int) (rng() % ne2);
        const int p1 = (int) (rng() % ne1);
        const int p0 = (int) (rng() % ne0);

        const bool inf = rng() & 1;

        for (int i1 = 0; i1 < blck1 && p1 + i1 < ne1; i1++) {
            const int idx = p3 * ne2 * ne1 * ne0 + p2 * ne1 * ne0 + (p1 + i1) * ne0 + p0;

            for (int i0 = 0; i0 < blck0 && p0 + i0 < ne0; i0++) {
                data_f32[idx + i0] = inf ? -INFINITY : 0.0f;
            }
        }
    }

    ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), ne0 * ne1 * ne2 * ne3);

    ggml_backend_tensor_set(t, data_f16.data(), 0, data_f16.size() * sizeof(ggml_fp16_t));
}

static unsigned fa_cell_seed(const fa_shape & s, unsigned base) {
    unsigned h = base;
    for (int v : { s.dk, s.dv, s.ne01, s.ne11, (int) s.type_kv }) {
        h = h * 1000003u + (unsigned) v;
    }
    return h;
}

static void fa_init_tensors(ggml_context * ctx, const fa_shape & s, unsigned base_seed) {
    std::mt19937 rng(fa_cell_seed(s, base_seed));

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != NULL) {
            continue;  // views share their parent's data
        }
        if (strcmp(t->name, "m") == 0) {
            fa_init_kq_mask(t, rng, -1.0f, 1.0f);
        } else {
            fa_init_uniform(t, rng, -1.0f, 1.0f);
        }
    }
}

using set_override_t   = void (*)(int, int);
using clear_override_t = void (*)(void);
using device_token_t   = const char * (*) (ggml_backend_dev_t);

struct fa_procs {
    set_override_t   set_ov    = nullptr;
    clear_override_t clr_ov    = nullptr;
    device_token_t   dev_token = nullptr;

    bool ok() const { return set_ov && clr_ov && dev_token; }
};

static fa_procs fa_resolve_procs(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    fa_procs p;
    p.set_ov = (set_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    p.clr_ov =
        (clear_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    p.dev_token = (device_token_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_device_token");

    return p;
}

static bool fa_filter_has(const char * filter, const char * name) {
    if (!filter) {
        return true;
    }

    const std::string f = std::string(",") + filter + ",";

    return f.find(std::string(",") + name + ",") != std::string::npos;
}

// base_i identifies the (Q=1, baseline NE) anchor configuration.
static std::vector<fa_cand> fa_build_cands(int dk, int dv, int & base_i) {
    const int base_ne = ggml_metal_tuning::fa_vec_baseline_ne(dk, dv);

    std::vector<fa_cand> cands;
    base_i = -1;
    for (int ne : ggml_metal_tuning::fa_vec_legal_ne(dk, dv)) {
        for (int Q : { 1, 2, 4 }) {
            if (Q == 1 && ne == base_ne) {
                base_i = (int) cands.size();
            }
            cands.push_back({ Q, ne });
        }
    }
    GGML_ASSERT(base_i >= 0);

    return cands;
}

bool tuner_fa_vec_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts) {
    const fa_procs procs = fa_resolve_procs(dev);
    if (!procs.ok()) {
        fprintf(stderr, "error: metal fa_vec tuning procs unavailable\n");
        return false;
    }

    const char * dev_token = procs.dev_token(dev);

    const cooldown_opts cool = {
        opts.cooldown, opts.cool_drift, opts.cool_eps, opts.cool_max_wait, opts.cool_max_retry,
    };

    fprintf(stderr, "seed=%u reps=%d cooldown=%s (drift=%.2f eps=%.2f max_wait=%ds max_retry=%d)\n", opts.seed,
            opts.reps, cool.enabled ? "on" : "off", cool.drift, cool.eps, cool.max_wait, cool.max_retry);
    fprintf(stderr, "device token: %s\n", dev_token);

    int n_untrusted = 0;

    // stdout carries nothing but table rows, so the whole stream pastes into fa_vec_tuned_table
    for (const auto & dtype : dtypes) {
        const ggml_type type_kv = dtype.type;
        if (!fa_filter_has(opts.dtype_filter, ggml_type_name(type_kv))) {
            continue;
        }

        fprintf(stderr, "\n### dtype=%s\n", ggml_type_name(type_kv));

        std::vector<fa_point> pts;

        for (auto s : shapes) {
            if (!fa_filter_has(opts.dk_filter, std::to_string(s.dk).c_str())) {
                continue;
            }

            int                  base_i = 0;
            std::vector<fa_cand> cands  = fa_build_cands(s.dk, s.dv, base_i);

            for (int ne11 : ne11_rep) {
                for (int ne01 : ne01_rep) {
                    const fa_shape sh = { s.dk, s.dv, ne01, ne11, type_kv };

                    perf_cell cell = build_perf_cell(
                        backend, [&](ggml_context * ctx) { return fa_build_graph(ctx, sh); },
                        [&](ggml_context * ctx) { fa_init_tensors(ctx, sh, opts.seed); },
                        [&](ggml_tensor *) { return fa_op_flops(sh); });

                    if (cell.gf == nullptr) {
                        continue;
                    }

                    // randomize candidate order to decorrelate thermal drift across the cell
                    std::vector<int> order((size_t) cands.size());
                    for (size_t i = 0; i < order.size(); ++i) {
                        order[i] = (int) i;
                    }
                    std::shuffle(order.begin(), order.end(), std::mt19937(fa_cell_seed(sh, opts.seed)));

                    char label[128];
                    snprintf(label, sizeof(label), "dk=%d ne11=%d", s.dk, ne11);

                    cell_result r = measure_cell(
                        backend, cell, opts.reps, order, [&](int i) { procs.set_ov(cands[i].Q, cands[i].NE); },
                        [&]() { procs.clr_ov(); }, base_i, cool, label);

                    if (r.anchor_min > 0.0) {
                        fprintf(stderr, "# noise dk=%d dv=%d ne11=%d ne01=%d spread=%.1f%%\n", s.dk, s.dv, ne11, ne01,
                                100.0 * (r.anchor_max - r.anchor_min) / r.anchor_min);
                    }

                    if (!r.trusted) {
                        n_untrusted++;
                        fprintf(stderr, "# DROP untrusted cell dk=%d dv=%d ne11=%d ne01=%d\n", s.dk, s.dv, ne11, ne01);
                        continue;
                    }

                    int best_i = -1;
                    for (size_t i = 0; i < cands.size(); ++i) {
                        if (r.t[i] > 0.0 && (best_i < 0 || r.t[i] < r.t[best_i])) {
                            best_i = (int) i;
                        }
                    }
                    const double base_t = r.t[base_i];
                    const bool   keep   = best_i >= 0 && base_t > 0.0 && r.t[best_i] < base_t * 0.98;

                    fprintf(stderr, "# dtype=%s dk=%d dv=%d ne11=%d ne01=%d:", ggml_type_name(type_kv), s.dk, s.dv,
                            ne11, ne01);
                    for (size_t i = 0; i < cands.size(); ++i) {
                        fprintf(stderr, "  Q%dNE%d=%.1f%s", cands[i].Q, cands[i].NE, r.t[i],
                                (int) i == best_i ? "*" : "");
                    }
                    if (keep) {
                        fprintf(stderr, "  => Q%d,NE%d  %.2fx\n", cands[best_i].Q, cands[best_i].NE,
                                base_t / r.t[best_i]);
                    } else {
                        fprintf(stderr, "  => baseline\n");
                    }

                    pts.push_back({ type_kv, s.dk, s.dv, ne11, ne01, r.t });
                }
            }
        }

        for (const std::string & r : fa_emit_rows(dev_token, type_kv, pts, true)) {
            printf("%s\n", r.c_str());
        }
        fflush(stdout);
    }

    if (n_untrusted > 0) {
        fprintf(stderr, "\n%d cells excluded as untrusted (see DROP lines above)\n", n_untrusted);
    }

    return true;
}

// ---- emit criteria ----

static const char * fa_dtype_token(ggml_type type_kv) {
    for (const auto & dtype : dtypes) {
        if (dtype.type == type_kv) {
            return dtype.token;
        }
    }

    return nullptr;
}

std::vector<std::string> fa_emit_rows(const char *                  row_tag,
                                      ggml_type                     type_kv,
                                      const std::vector<fa_point> & pts_all,
                                      bool                          verbose) {
    const char * dtype_token = fa_dtype_token(type_kv);
    if (dtype_token == nullptr) {
        return {};
    }

    // callers may hand us a pooled set spanning every dtype
    std::vector<fa_point> pts;
    for (const fa_point & p : pts_all) {
        if (p.type_kv == type_kv) {
            pts.push_back(p);
        }
    }

    // compress into pasteable rows. per (dk,dv) and ne01 domain {decode==1, batch>=2},
    // emit one ne11-collapsed default cfg (ne11_b=-1) plus a per-bucket exception wherever the
    // default's pointwise regret vs the bucket target exceeds TUNE_TAU, or the default is not
    // admissible for that bucket (see never_slower / admissible below).
    std::vector<std::string> rows_out;
    char                     rbuf[192];

    for (auto s : shapes) {
        const bool swept =
            std::any_of(pts.begin(), pts.end(), [&](const fa_point & p) { return p.dk == s.dk && p.dv == s.dv; });
        if (!swept) {
            continue;  // e.g. left out with --dk
        }

        int                  base_i = 0;
        std::vector<fa_cand> cands  = fa_build_cands(s.dk, s.dv, base_i);

        struct bkt_t {
            int                           b11, b01, Ti;
            std::vector<double>           agg;
            std::vector<const fa_point *> bp;
        };

        // A config may represent a bucket only if it is no slower than baseline at every point that
        // bucket covers. The aggregate gate below sums absolute times, so it can pass on the aligned
        // and deep points while a misaligned ne01 pays the mod-Q padding. Nothing measured, nothing
        // proven: a bucket with no surviving sample admits baseline only.
        auto never_slower = [&](const std::vector<const fa_point *> & bp, int i) {
            if (i == base_i) {
                return true;
            }
            if (bp.empty()) {
                return false;
            }
            for (const auto * p : bp) {
                if (p->t[i] <= 0.0 || p->t[base_i] <= 0.0 || p->t[i] > p->t[base_i]) {
                    return false;
                }
            }
            return true;
        };

        // The padded-row waste ceil(n/Q)*Q/n is largest at the smallest ne01 of each residue class
        // mod Q, so one of a bucket's first Q values carries the worst padding it can ever see, and
        // that value has to be sampled. Otherwise the bucket bounds nothing: a config picked on the
        // aligned ne01=8,16 says nothing about ne01=9. This covers the padding term only - the
        // per-row cost varies with ne01 too - so it is a floor on the evidence, not a proof.
        auto admissible = [&](const std::vector<const fa_point *> & bp, int b01, int i) {
            if (!never_slower(bp, i)) {
                return false;
            }
            const int Q = cands[i].Q;
            if (Q == 1) {
                return true;  // one row per threadgroup, no padding to witness
            }
            int lo = bp[0]->ne01;
            for (const auto * p : bp) {
                lo = std::min(lo, p->ne01);
            }
            while (lo > 1 && ggml_metal_tuning::fa_vec_ne01_bucket(lo - 1) == b01) {
                lo--;  // walk down to where this bucket's runtime domain starts
            }
            int    wit  = lo;
            double wmax = 0.0;
            for (int n = lo; n < lo + Q && ggml_metal_tuning::fa_vec_ne01_bucket(n) == b01; ++n) {
                const int    padded = ((n + Q - 1) / Q) * Q;
                const double w      = (double) padded / n;
                if (w > wmax) {
                    wmax = w;
                    wit  = n;
                }
            }
            for (const auto * p : bp) {
                if (p->ne01 == wit) {
                    return true;
                }
            }
            return false;
        };

        std::set<std::pair<int, int>> buckets;
        for (int ne11 : ne11_rep) {
            const int b11 = ggml_metal_tuning::fa_vec_ne11_bucket(ne11);
            if (b11 == 0) {
                continue;
            }
            for (int ne01 : ne01_rep) {
                buckets.insert({ b11, ggml_metal_tuning::fa_vec_ne01_bucket(ne01) });
            }
        }

        std::vector<bkt_t> bks;
        for (const auto & bb : buckets) {
            const int b11 = bb.first, b01 = bb.second;

            std::vector<const fa_point *> bp;
            for (const auto & p : pts) {
                if (p.dk == s.dk && p.dv == s.dv && ggml_metal_tuning::fa_vec_ne11_bucket(p.ne11) == b11 &&
                    ggml_metal_tuning::fa_vec_ne01_bucket(p.ne01) == b01) {
                    bp.push_back(&p);
                }
            }

            if (verbose) {
                fprintf(stderr, "# bucket dk=%d dv=%d ne11_b=%d ne01_b=%d samples=%zu\n", s.dk, s.dv, b11, b01,
                        bp.size());
            }
            if (bp.empty()) {
                // nothing to check a config against, so pin the bucket to baseline instead of
                // letting the ne11-collapsed domain default ride in unmeasured
                if (verbose) {
                    fprintf(stderr, "# WARN empty bucket dk=%d dv=%d ne11_b=%d ne01_b=%d -> baseline\n", s.dk, s.dv,
                            b11, b01);
                }
                bks.push_back({ b11, b01, base_i, std::vector<double>(cands.size(), 0.0), {} });
                continue;
            }

            std::vector<double> agg(cands.size(), 0.0), worst(cands.size(), 0.0);
            for (const auto * p : bp) {
                double bestt = 0.0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (p->t[i] > 0.0 && (bestt == 0.0 || p->t[i] < bestt)) {
                        bestt = p->t[i];
                    }
                }
                for (size_t i = 0; i < cands.size(); ++i) {
                    agg[i] += p->t[i];
                    if (p->t[i] > 0.0 && bestt > 0.0) {
                        worst[i] = std::max(worst[i], p->t[i] / bestt);
                    }
                }
            }

            int robust = -1, oracle_pick = -1;
            for (size_t i = 0; i < cands.size(); ++i) {
                auto tighter = [&](int j) {
                    return j < 0 || worst[i] < worst[j] ||
                           (worst[i] == worst[j] && (cands[i].Q < cands[j].Q ||
                                                     (cands[i].Q == cands[j].Q && cands[i].NE < cands[j].NE)));
                };
                if (tighter(oracle_pick)) {
                    oracle_pick = (int) i;
                }
                if (admissible(bp, b01, (int) i) && tighter(robust)) {
                    robust = (int) i;
                }
            }

            const bool tune = robust != base_i && agg[base_i] > 0.0 && agg[robust] > 0.0 &&
                              agg[base_i] / agg[robust] >= TUNE_THETA;

            // report what the no-harm rule cost this bucket, but only when it changed the outcome:
            // a sweep on another machine then shows where the winner loses, instead of just
            // emitting a smaller table
            const bool refused = oracle_pick != robust && oracle_pick != base_i && agg[base_i] > 0.0 &&
                                 agg[oracle_pick] > 0.0 && agg[base_i] / agg[oracle_pick] >= TUNE_THETA;
            if (refused && verbose) {
                double over = 0.0;
                int    at11 = 0, at01 = 0;
                for (const auto * p : bp) {
                    if (p->t[base_i] > 0.0 && p->t[oracle_pick] / p->t[base_i] - 1.0 > over) {
                        over = p->t[oracle_pick] / p->t[base_i] - 1.0;
                        at11 = p->ne11;
                        at01 = p->ne01;
                    }
                }
                if (over > 0.0) {
                    fprintf(stderr,
                            "# reject dk=%d dv=%d ne11_b=%d ne01_b=%d Q%dNE%d: +%.2f%% vs baseline at "
                            "ne11=%d ne01=%d\n",
                            s.dk, s.dv, b11, b01, cands[oracle_pick].Q, cands[oracle_pick].NE, 100.0 * over, at11,
                            at01);
                } else {
                    fprintf(stderr, "# reject dk=%d dv=%d ne11_b=%d ne01_b=%d Q%dNE%d: no padding witness\n", s.dk,
                            s.dv, b11, b01, cands[oracle_pick].Q, cands[oracle_pick].NE);
                }
            }

            bks.push_back({ b11, b01, tune ? robust : base_i, agg, bp });
        }

        // pointwise regret of default cfg d vs the bucket target: a ratio-of-sums lets a
        // default that wins on aligned ne01 hide a large penalty on a misaligned point
        auto reg_pointwise = [&](const bkt_t * b, int d) {
            double r = 0.0;
            for (const auto * p : b->bp) {
                const double td = p->t[d], tT = p->t[b->Ti];
                if (td > 0.0 && tT > 0.0) {
                    r = std::max(r, td / tT - 1.0);
                }
            }
            return r;
        };

        for (int dom = 0; dom <= 1; ++dom) {  // 0 = decode (ne01==1), 1 = batch (ne01>=2)
            std::vector<const bkt_t *> db;
            for (const auto & b : bks) {
                if ((dom == 0) == (b.b01 == 0)) {
                    db.push_back(&b);
                }
            }
            if (db.empty()) {
                continue;
            }

            // default cfg = the one minimizing (#rows, total achieved time, Q, NE)
            int    bestD = -1, bestRows = 1 << 30;
            double bestTot = 0.0;
            for (size_t d = 0; d < cands.size(); ++d) {
                int    rows = ((int) d != base_i) ? 1 : 0;
                double tot  = 0.0;
                for (const auto * b : db) {
                    if (reg_pointwise(b, (int) d) > TUNE_TAU || !admissible(b->bp, b->b01, (int) d)) {
                        rows++;
                        tot += b->agg[b->Ti];
                    } else {
                        tot += b->agg[d];
                    }
                }
                const bool better =
                    bestD < 0 || rows < bestRows ||
                    (rows == bestRows &&
                     (tot < bestTot ||
                      (tot == bestTot && (cands[d].Q < cands[bestD].Q ||
                                          (cands[d].Q == cands[bestD].Q && cands[d].NE < cands[bestD].NE)))));
                if (better) {
                    bestD    = (int) d;
                    bestRows = rows;
                    bestTot  = tot;
                }
            }

            if (bestD != base_i) {
                snprintf(rbuf, sizeof(rbuf), "    { { %s, %s, %d, %d, -1, %d }, { %d, %d } },", row_tag,
                         dtype_token, s.dk, s.dv, dom, cands[bestD].Q, cands[bestD].NE);
                rows_out.emplace_back(rbuf);
            }
            for (const auto * b : db) {
                if (reg_pointwise(b, bestD) <= TUNE_TAU && admissible(b->bp, b->b01, bestD)) {
                    continue;
                }
                snprintf(rbuf, sizeof(rbuf), "    { { %s, %s, %d, %d, %d, %d }, { %d, %d } },", row_tag,
                         dtype_token, s.dk, s.dv, b->b11, b->b01, cands[b->Ti].Q, cands[b->Ti].NE);
                rows_out.emplace_back(rbuf);
            }
        }
    }

    return rows_out;
}

// ---- log parsing ----

// only the swept dtypes, so a log from another grid is rejected rather than half-read
static ggml_type fa_type_from_name(const char * name) {
    for (const auto & dtype : dtypes) {
        if (strcmp(ggml_type_name(dtype.type), name) == 0) {
            return dtype.type;
        }
    }

    return GGML_TYPE_COUNT;
}

static fa_log_device & fa_device_for(std::vector<fa_log_device> & devs,
                                     const std::string &          token,
                                     int                          family,
                                     const char *                 path) {
    for (fa_log_device & d : devs) {
        if (d.token == token) {
            if (d.family == 0) {
                d.family = family;
            }
            if (std::find(d.sources.begin(), d.sources.end(), path) == d.sources.end()) {
                d.sources.push_back(path);
            }
            return d;
        }
    }

    devs.push_back({ token, family, { path }, {}, 0 });

    return devs.back();
}

bool fa_parse_log(const char * path, std::vector<fa_log_device> & devs) {
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        fprintf(stderr, "error: cannot open %s\n", path);
        return false;
    }

    std::string token;
    int         family = 0;
    char        line[8192];

    while (fgets(line, sizeof(line), f)) {
        int fam = 0;
        if (sscanf(line, "ggml_metal_device_init: GPU family: MTLGPUFamilyApple%d", &fam) == 1) {
            family = fam;
            continue;
        }

        char tok[128];
        if (sscanf(line, "device token: %127s", tok) == 1) {
            token = tok;
            continue;
        }

        int dk = 0, dv = 0, ne11 = 0, ne01 = 0;
        if (sscanf(line, "# DROP untrusted cell dk=%d dv=%d ne11=%d ne01=%d", &dk, &dv, &ne11, &ne01) == 4) {
            if (!token.empty()) {
                fa_device_for(devs, token, family, path).n_dropped++;
            }
            continue;
        }

        char dtype[32];
        int  nch = 0;
        if (sscanf(line, "# dtype=%31s dk=%d dv=%d ne11=%d ne01=%d:%n", dtype, &dk, &dv, &ne11, &ne01, &nch) != 5) {
            continue;
        }

        if (token.empty()) {
            fprintf(stderr, "error: %s has measurements before any 'device token:' line\n", path);
            fclose(f);
            return false;
        }

        const ggml_type type_kv = fa_type_from_name(dtype);
        if (type_kv == GGML_TYPE_COUNT) {
            fprintf(stderr, "error: %s: unknown dtype '%s'\n", path, dtype);
            fclose(f);
            return false;
        }

        // map each Q/NE back to its fa_build_cands slot rather than trusting print order
        int                        base_i = 0;
        const std::vector<fa_cand> cands  = fa_build_cands(dk, dv, base_i);
        std::vector<double>        t(cands.size(), 0.0);

        const char * p = line + nch;
        for (;;) {
            int    Q = 0, NE = 0, adv = 0;
            double v = 0.0;
            if (sscanf(p, " Q%dNE%d=%lf%n", &Q, &NE, &v, &adv) != 3) {
                break;
            }
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].Q == Q && cands[i].NE == NE) {
                    t[i] = v;
                    break;
                }
            }
            p += adv;
            if (*p == '*') {
                p++;
            }
        }

        fa_device_for(devs, token, family, path).pts.push_back({ type_kv, dk, dv, ne11, ne01, t });
    }

    fclose(f);

    return true;
}

static bool same_cell(const fa_point & a, const fa_point & b) {
    return a.type_kv == b.type_kv && a.dk == b.dk && a.dv == b.dv && a.ne11 == b.ne11 && a.ne01 == b.ne01;
}

static double fa_median(std::vector<double> & v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();

    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void fa_log_finalize(std::vector<fa_log_device> & devs, double dup_tol) {
    for (fa_log_device & d : devs) {
        std::stable_sort(d.pts.begin(), d.pts.end(), [](const fa_point & a, const fa_point & b) {
            return std::tie(a.type_kv, a.dk, a.dv, a.ne11, a.ne01) < std::tie(b.type_kv, b.dk, b.dv, b.ne11, b.ne01);
        });

        std::vector<fa_point> merged;
        int                   n_conflict = 0;

        size_t i = 0;
        while (i < d.pts.size()) {
            size_t j = i + 1;
            while (j < d.pts.size() && same_cell(d.pts[i], d.pts[j])) {
                j++;
            }

            if (j - i == 1) {
                merged.push_back(d.pts[i]);
                i = j;
                continue;
            }

            fa_point m = d.pts[i];
            for (size_t c = 0; c < m.t.size(); ++c) {
                std::vector<double> obs;
                for (size_t k = i; k < j; ++k) {
                    if (c < d.pts[k].t.size() && d.pts[k].t[c] > 0.0) {
                        obs.push_back(d.pts[k].t[c]);
                    }
                }

                if (obs.empty()) {
                    m.t[c] = 0.0;
                    continue;
                }

                const double lo = *std::min_element(obs.begin(), obs.end());
                const double hi = *std::max_element(obs.begin(), obs.end());
                if (obs.size() > 1 && lo > 0.0 && (hi - lo) / lo > dup_tol) {
                    n_conflict++;
                }

                m.t[c] = fa_median(obs);
            }

            merged.push_back(m);
            i = j;
        }

        if (n_conflict > 0) {
            fprintf(stderr, "# %s: %d repeated measurements disagree by more than %.0f%%\n", d.token.c_str(),
                    n_conflict, 100.0 * dup_tol);
        }

        d.pts = std::move(merged);
    }
}

// ---- offline entries ----

static const double FA_DUP_TOL = 0.05;

// Load every log, merge by device, and keep only the points --family / --dtype / --dk select.
static bool fa_load_pool(const std::vector<std::string> & logs,
                         const tuner_opts &               opts,
                         std::vector<fa_log_device> &     devs) {
    for (const std::string & path : logs) {
        if (!fa_parse_log(path.c_str(), devs)) {
            return false;
        }
    }

    fa_log_finalize(devs, FA_DUP_TOL);

    for (const fa_log_device & d : devs) {
        if (d.family <= 0) {
            fprintf(stderr,
                    "error: %s has no 'MTLGPUFamilyApple<N>' line; re-run the sweep keeping the backend "
                    "init output, or add the line by hand\n",
                    d.token.c_str());
            return false;
        }
    }

    if (opts.family_filter != 0) {
        devs.erase(std::remove_if(devs.begin(), devs.end(),
                                  [&](const fa_log_device & d) { return d.family != opts.family_filter; }),
                   devs.end());
    }

    size_t n_pts = 0;
    for (fa_log_device & d : devs) {
        d.pts.erase(std::remove_if(d.pts.begin(), d.pts.end(),
                                   [&](const fa_point & p) {
                                       return !fa_filter_has(opts.dtype_filter, ggml_type_name(p.type_kv)) ||
                                              !fa_filter_has(opts.dk_filter, std::to_string(p.dk).c_str());
                                   }),
                    d.pts.end());
        n_pts += d.pts.size();
    }

    if (n_pts == 0) {
        fprintf(stderr, "error: no measured cells in the given logs%s\n",
                (opts.family_filter || opts.dtype_filter || opts.dk_filter) ? " match --family / --dtype / --dk" : "");
        return false;
    }

    return true;
}

bool tuner_fa_vec_pool(const std::vector<std::string> & logs, const tuner_opts & opts) {
    std::vector<fa_log_device> devs;
    if (!fa_load_pool(logs, opts, devs)) {
        return false;
    }

    std::map<int, std::vector<const fa_log_device *>> by_family;
    for (const fa_log_device & d : devs) {
        by_family[d.family].push_back(&d);
    }

    for (const auto & fam_devs : by_family) {
        const int fam = fam_devs.first;

        // sorted so the segment header does not depend on the order the logs were listed in
        std::vector<std::string> names;
        std::vector<fa_point>    pooled;
        for (const fa_log_device * d : fam_devs.second) {
            for (const std::string & src : d->sources) {
                names.push_back(src.substr(src.find_last_of("/\\") + 1));
            }
            pooled.insert(pooled.end(), d->pts.begin(), d->pts.end());
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());

        std::string sources;
        for (const std::string & n : names) {
            sources += (sources.empty() ? "" : ", ");
            sources += n;
        }

        fprintf(stderr, "\n### Apple%d: %zu device(s), %zu cells\n", fam, fam_devs.second.size(), pooled.size());

        printf("    // Apple%d - %s\n", fam, sources.c_str());

        char tag[16];
        snprintf(tag, sizeof(tag), "%d", fam);

        for (const auto & dtype : dtypes) {
            for (const std::string & r : fa_emit_rows(tag, dtype.type, pooled, true)) {
                printf("%s\n", r.c_str());
            }
        }

        fflush(stdout);
    }

    return true;
}

static ggml_type fa_dtype_from_token(const char * token) {
    for (const auto & dtype : dtypes) {
        if (strcmp(dtype.token, token) == 0) {
            return dtype.type;
        }
    }

    return GGML_TYPE_COUNT;
}

// index of cfg in this cell's candidate list, or -1
static int fa_cand_index(int dk, int dv, ggml_metal_tuning::fa_vec_cfg_t cfg) {
    int                        base_i = 0;
    const std::vector<fa_cand> cands  = fa_build_cands(dk, dv, base_i);

    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].Q == cfg.Q && cands[i].NE == cfg.NE) {
            return (int) i;
        }
    }

    return -1;
}

// one row as fa_emit_rows prints it; false unless it parses and names a legal config
static bool fa_parse_row(const char * line, ggml_metal_tuning::fa_vec_entry_t & e) {
    int  fam = 0, dk = 0, dv = 0, b11 = 0, b01 = 0, Q = 0, NE = 0;
    char tok[64];
    if (sscanf(line, " { { %d, %63[A-Z0-9_], %d, %d, %d, %d }, { %d, %d } },", &fam, tok, &dk, &dv, &b11, &b01, &Q,
               &NE) != 8) {
        return false;
    }

    const ggml_type type_kv = fa_dtype_from_token(tok);
    if (type_kv == GGML_TYPE_COUNT) {
        return false;
    }

    e.key.family = (int8_t) fam;
    e.key.dtype  = (int8_t) type_kv;
    e.key.dk     = (int16_t) dk;
    e.key.dv     = (int16_t) dv;
    e.key.ne11_b = (int8_t) b11;
    e.key.ne01_b = (int8_t) b01;
    e.cfg.Q      = (int8_t) Q;
    e.cfg.NE     = (int8_t) NE;

    return fa_cand_index(dk, dv, e.cfg) >= 0;
}

// The rows of ggml-metal-tuning.cpp or of --pool output. Every line that starts with '{' is
// taken for a row, so one that does not parse fails the whole table.
static bool fa_parse_table(const char * path, std::vector<ggml_metal_tuning::fa_vec_entry_t> & out) {
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        fprintf(stderr, "error: cannot open %s\n", path);
        return false;
    }

    bool ok = true;
    int  ln = 0;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        ln++;
        if (line[strspn(line, " \t")] != '{') {
            continue;
        }

        ggml_metal_tuning::fa_vec_entry_t e{};
        if (!fa_parse_row(line, e)) {
            fprintf(stderr, "error: %s:%d: not a valid table row: %s", path, ln, line);
            ok = false;
            break;
        }
        out.push_back(e);
    }

    fclose(f);

    return ok;
}

// baseline time over picked time at every point of one device the table can reach
static bool fa_replay(const fa_log_device &                                  dev,
                      const std::vector<ggml_metal_tuning::fa_vec_entry_t> & tbl,
                      std::vector<double> &                                  out) {
    for (const fa_point & p : dev.pts) {
        if (ggml_metal_tuning::fa_vec_ne11_bucket(p.ne11) == 0) {
            continue;  // short KV never reaches the table
        }

        const ggml_metal_tuning::fa_vec_cfg_t cfg = ggml_metal_tuning::fa_vec_pick_in(
            tbl.data(), tbl.size(), dev.family, p.type_kv, p.dk, p.dv, p.ne11, p.ne01);

        const int bi = fa_cand_index(p.dk, p.dv, ggml_metal_tuning::fa_vec_baseline_cfg(p.dk, p.dv));
        const int ci = fa_cand_index(p.dk, p.dv, cfg);
        GGML_ASSERT(bi >= 0 && ci >= 0);  // fa_parse_row rejects illegal configs

        if (p.t[bi] <= 0.0 || p.t[ci] <= 0.0) {
            fprintf(stderr, "error: %s: %s dk=%d dv=%d ne11=%d ne01=%d lacks a time the score needs\n",
                    dev.token.c_str(), ggml_type_name(p.type_kv), p.dk, p.dv, p.ne11, p.ne01);
            return false;
        }

        out.push_back(p.t[bi] / p.t[ci]);
    }

    return true;
}

static double fa_geomean(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) {
        s += std::log(x);
    }

    return std::exp(s / (double) v.size());
}

bool tuner_fa_vec_evaluate(const char * table_path, const std::vector<std::string> & logs, const tuner_opts & opts) {
    std::vector<ggml_metal_tuning::fa_vec_entry_t> tbl;
    if (!fa_parse_table(table_path, tbl)) {
        return false;
    }
    if (tbl.empty()) {
        fprintf(stderr, "error: no table rows found in %s\n", table_path);
        return false;
    }

    std::vector<fa_log_device> devs;
    if (!fa_load_pool(logs, opts, devs)) {
        return false;
    }

    std::vector<double> got, oracle;

    for (const fa_log_device & d : devs) {
        if (!fa_replay(d, tbl, got)) {
            return false;
        }

        // the same criteria, fed this one device: the best a per-device table could do
        char tag[16];
        snprintf(tag, sizeof(tag), "%d", d.family);

        std::vector<ggml_metal_tuning::fa_vec_entry_t> per_dev;
        for (const auto & dtype : dtypes) {
            for (const std::string & r : fa_emit_rows(tag, dtype.type, d.pts, false)) {
                ggml_metal_tuning::fa_vec_entry_t e{};
                GGML_ASSERT(fa_parse_row(r.c_str(), e));
                per_dev.push_back(e);
            }
        }

        if (!fa_replay(d, per_dev, oracle)) {
            return false;
        }
    }

    if (got.empty()) {
        fprintf(stderr, "error: none of the selected cells reaches the table\n");
        return false;
    }

    const double g = fa_geomean(got);
    const double o = fa_geomean(oracle);

    // more than 2% slower than baseline
    const int harm = (int) std::count_if(got.begin(), got.end(), [](double v) { return v < 0.98; });

    printf("rows     = %zu\n", tbl.size());
    printf("points   = %zu\n", got.size());
    printf("geo      = %.4f\n", g);
    printf("oracle   = %.4f\n", o);
    printf("geoRatio = %.1f%%\n", 100.0 * g / o);
    printf("harm     = %d\n", harm);
    printf("worst    = %.3f\n", *std::min_element(got.begin(), got.end()));

    return true;
}

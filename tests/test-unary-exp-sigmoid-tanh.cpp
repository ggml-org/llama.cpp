// test-unary-exp-sigmoid-tanh.cpp: validate F32 exp, sigmoid, and tanh CPU kernels against double-precision references.
//
// Covers dense ranges, edge values (zeros with sign bit, subnormals, overflow/underflow boundaries,
// infinities, NaNs), adjacent floats across the 0.125f tanh polynomial cutoff, and both SIMD lanes
// and scalar tail elements.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static double exp_ref(double x) {
    return std::exp(x);
}

static double sigmoid_ref(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

static double tanh_ref(double x) {
    return std::tanh(x);
}

static std::vector<float> make_edge_values(void) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();

    std::vector<float> v;
    const float mags[] = {
        0.0f,
        FLT_TRUE_MIN,
        FLT_MIN / 16.0f,
        FLT_MIN,
        1e-30f,
        1e-10f,
        1e-6f,
        1e-3f,
        0.01f,
        0.05f,
        0.1f,
        0.124f,
        0.125f,
        0.126f,
        0.25f,
        0.5f,
        1.0f,
        2.0f,
        5.0f,
        10.0f,
        15.0f,
        20.0f,
        40.0f,
        80.0f,
        88.0f,
        88.37f,
        88.7f,
        88.72f,
        89.0f,
        103.0f,
        103.97f,
        104.0f,
        1e5f,
        1e10f,
        1e30f,
        FLT_MAX,
        inf,
    };
    for (float m : mags) {
        v.push_back(m);
        v.push_back(-m);
    }
    v.push_back(qnan);
    v.push_back(-qnan);

    // Adjacent floats around the 0.125f tanh polynomial cutoff (both signs)
    float below = 0.125f;
    float above = 0.125f;
    for (int k = 0; k < 4; ++k) {
        below = std::nextafter(below, 0.0f);
        above = std::nextafter(above, 1.0f);
        v.push_back(below);
        v.push_back(-below);
        v.push_back(above);
        v.push_back(-above);
    }
    return v;
}

static std::vector<float> make_dense_inputs(void) {
    std::vector<float> x;
    for (int i = 0; i <= 40000; i++) {
        x.push_back(-10.0f + 20.0f * (float) i / 40000.0f);
    }
    for (int i = 0; i <= 2000; i++) {
        x.push_back(-150.0f + 300.0f * (float) i / 2000.0f);
    }
    const std::vector<float> edges = make_edge_values();
    x.insert(x.end(), edges.begin(), edges.end());
    return x;
}

static bool matches_exp(float x, float y) {
    if (std::isnan(x)) {
        return std::isnan(y);
    }
    if (std::isinf(x)) {
        return x > 0.0f ? (std::isinf(y) && y > 0.0f) : (y == 0.0f && !std::signbit(y));
    }
    const double ref   = exp_ref((double) x);
    const float  ref_f = (float) ref;
    if (std::isinf(ref_f)) {
        return std::isinf(y) && y > 0.0f;
    }
    if (ref_f == 0.0f) {
        return y == 0.0f && !std::signbit(y);
    }
    return std::isfinite(y) && y > 0.0f && std::fabs((double) y - (double) ref_f) <= 1e-6 + 1e-5 * std::fabs((double) ref_f);
}

static bool matches_sigmoid(float x, float y) {
    if (std::isnan(x)) {
        return std::isnan(y);
    }
    if (std::isinf(x)) {
        return x > 0.0f ? (y == 1.0f) : (y == 0.0f && !std::signbit(y));
    }
    const double ref = sigmoid_ref((double) x);
    return std::isfinite(y) && std::fabs((double) y - ref) <= 1e-6 + 1e-6 * std::fabs(ref);
}

static bool matches_tanh(float x, float y) {
    if (std::isnan(x)) {
        return std::isnan(y);
    }
    if (std::isinf(x)) {
        return y == (x > 0.0f ? 1.0f : -1.0f);
    }
    if (x == 0.0f) {
        return y == 0.0f && std::signbit(y) == std::signbit(x);
    }
    const double ref = tanh_ref((double) x);
    return std::isfinite(y) && std::fabs((double) y - ref) <= 1e-6 + 1e-6 * std::fabs(ref);
}

static int check_row(const float * x, int64_t n, const char * label) {
    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 32 << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * a         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(a->data, x, (size_t) n * sizeof(float));

    struct ggml_tensor * y_exp     = ggml_exp(ctx, a);
    struct ggml_tensor * y_sigmoid = ggml_sigmoid(ctx, a);
    struct ggml_tensor * y_tanh    = ggml_tanh(ctx, a);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_exp);
    ggml_build_forward_expand(gf, y_sigmoid);
    ggml_build_forward_expand(gf, y_tanh);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    const float * pe = (const float *) y_exp->data;
    const float * ps = (const float *) y_sigmoid->data;
    const float * pt = (const float *) y_tanh->data;

    int bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!matches_exp(x[i], pe[i])) {
            if (bad < 5) {
                printf("  [%s] i=%lld exp(%g) = %g (expected %g)\n",
                       label, (long long) i, x[i], pe[i], exp_ref(x[i]));
            }
            bad++;
        }
        if (!matches_sigmoid(x[i], ps[i])) {
            if (bad < 5) {
                printf("  [%s] i=%lld sigmoid(%g) = %g (expected %g)\n",
                       label, (long long) i, x[i], ps[i], sigmoid_ref(x[i]));
            }
            bad++;
        }
        if (!matches_tanh(x[i], pt[i])) {
            if (bad < 5) {
                printf("  [%s] i=%lld tanh(%g, sign=%d) = %g (sign=%d, expected %g)\n",
                       label, (long long) i, x[i], (int) std::signbit(x[i]),
                       pt[i], (int) std::signbit(pt[i]), tanh_ref(x[i]));
            }
            bad++;
        }
    }

    ggml_free(ctx);
    return bad;
}

int main(void) {
    int fails = 0;

    // 1. Dense sweep + edges in one row
    const std::vector<float> dense = make_dense_inputs();
    const int dense_bad = check_row(dense.data(), (int64_t) dense.size(), "dense");
    printf("dense n=%lld: %d mismatches %s\n", (long long) dense.size(), dense_bad, dense_bad == 0 ? "OK" : "FAIL");
    fails += dense_bad != 0;

    // 2. Every edge value replicated across 17 elements so both SIMD lanes [0..15] and scalar tail [16] are verified
    const std::vector<float> edges = make_edge_values();
    int edge17_bad = 0;
    for (float v : edges) {
        std::vector<float> row(17, v);
        edge17_bad += check_row(row.data(), (int64_t) row.size(), "edge17");
    }
    printf("edge17 (%zu values x 17): %d mismatches %s\n", edges.size(), edge17_bad, edge17_bad == 0 ? "OK" : "FAIL");
    fails += edge17_bad != 0;

    // 3. Varied short lengths ending on edge values to exercise all SIMD/tail remainders
    const int64_t lengths[] = { 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 33 };
    int tail_bad = 0;
    for (int64_t n : lengths) {
        const int64_t off = (int64_t) edges.size() - n;
        tail_bad += check_row(edges.data() + off, n, "tail");
    }
    printf("tail lengths: %d mismatches %s\n", tail_bad, tail_bad == 0 ? "OK" : "FAIL");
    fails += tail_bad != 0;

    // 4. Check the +-0.125f tanh polynomial/exp cutoff seam:
    //    - Strictly monotonic inside the degree-7 polynomial branch (|x| < 0.125f) and across the seam itself
    //    - Tight continuity across adjacent floats on the exp branch (bounded by ggml_v_expf's ~1.5 ULP error)
    int seam_bad = 0;
    for (float sign : { 1.0f, -1.0f }) {
        std::vector<float> seq;
        float cur = sign * 0.125f;
        for (int k = 0; k < 8; ++k) {
            cur = std::nextafter(cur, -std::numeric_limits<float>::infinity());
        }
        for (int k = 0; k < 17; ++k) {
            seq.push_back(cur);
            cur = std::nextafter(cur, std::numeric_limits<float>::infinity());
        }
        struct ggml_init_params params = { (size_t) 4 << 20, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) seq.size());
        memcpy(a->data, seq.data(), seq.size() * sizeof(float));
        struct ggml_tensor * y = ggml_tanh(ctx, a);
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_graph_compute_with_ctx(ctx, gf, 1);
        const float * py = (const float *) y->data;
        for (size_t k = 1; k < seq.size(); ++k) {
            const bool in_poly_or_seam = (std::fabs(seq[k - 1]) < 0.125f || std::fabs(seq[k]) < 0.125f);
            if (in_poly_or_seam) {
                if (!(py[k - 1] <= py[k])) {
                    printf("  [seam sign=%+.0f] non-monotonic across poly/cutoff at k=%zu: tanh(%.9g)=%.9g > tanh(%.9g)=%.9g\n",
                           sign, k, seq[k - 1], py[k - 1], seq[k], py[k]);
                    seam_bad++;
                }
            } else {
                // On the exp branch (|x| >= 0.125f), (1 - e)/(1 + e) amplifies ggml_v_expf's ~1.5 ULP error by ~4-5x
                if (py[k - 1] - py[k] > 1e-6f) {
                    printf("  [seam sign=%+.0f] step dip > 1e-6 at k=%zu: tanh(%.9g)=%.9g > tanh(%.9g)=%.9g\n",
                           sign, k, seq[k - 1], py[k - 1], seq[k], py[k]);
                    seam_bad++;
                }
            }
        }
        ggml_free(ctx);
    }
    printf("tanh cutoff seam: %d mismatches %s\n", seam_bad, seam_bad == 0 ? "OK" : "FAIL");
    fails += seam_bad != 0;

    printf(fails == 0 ? "all exp/sigmoid/tanh checks passed\n" : "%d exp/sigmoid/tanh checks FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}

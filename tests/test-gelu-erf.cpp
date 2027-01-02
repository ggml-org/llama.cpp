// test-gelu-erf.cpp: validate the F32 gelu_erf and geglu_erf CPU kernels against double-precision erfc.
//
// test-backend-ops uses the CPU backend as its reference, so it cannot catch errors in the CPU kernels themselves.
// This test validates ggml_gelu_erf, ggml_gelu_erf_inplace, ggml_geglu_erf_split, ggml_geglu_erf (packed), and ggml_geglu_erf_swapped against 0.5 * x * erfc(-x / sqrt(2)) in double precision.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const double SQRT_2_INV_REF = 0.70710678118654752440084436210484;

static double gelu_erf_ref(double x) {
    return 0.5 * x * std::erfc(-x * SQRT_2_INV_REF);
}

// Deterministic LCG mapped to [-1, 1]
static uint64_t g_rng = 0x12345678ULL;
static float frand(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float) ((g_rng >> 33) & 0xffffff) / (float) 0x800000 - 1.0f;
}

static std::vector<float> make_inputs(void) {
    std::vector<float> x;
    for (int i = 0; i <= 200000; i++) {
        x.push_back(-10.0f + 20.0f * (float) i / 200000.0f);
    }
    // Dense sampling around the negative crossover and endpoint [-5.5, -4.0]
    for (int i = 0; i <= 10000; i++) {
        x.push_back(-5.5f + 1.5f * (float) i / 10000.0f);
    }
    for (int i = 0; i <= 2000; i++) {
        x.push_back(-150.0f + 300.0f * (float) i / 2000.0f);
    }
    const float neg_tail[] = {
        -14.2f, -12.0f, -10.0f, -8.0f, -6.0f,
        -5.499f, -5.49f, -5.46822166f, -5.0f, -4.5001f, -4.5f, -4.4999f,
        -4.488518715f, -4.482718468f, -4.328281403f, -4.306128502f, -3.548648357f,
        -0x1p-148f, 5.123574734f, 5.277013779f,
    };
    for (float v : neg_tail) {
        x.push_back(v);
    }
    const float edge[] = { 100.0f, 150.0f, 65504.0f, 65520.0f, 1e5f, 1e10f, 1e30f, FLT_MAX, 1e-30f, FLT_MIN, FLT_MIN / 16, 0.0f };
    for (float v : edge) {
        x.push_back(v);
        x.push_back(-v);
    }
    return x;
}

// Tolerance scales the absolute floor by |gate| because geglu(x, g) = gelu_erf(x) * g multiplies gelu_erf's absolute error by |g|.
static bool matches(float y, double ref, double scale = 1.0) {
    if (std::isnan(ref)) {
        return std::isnan(y);
    }
    if (std::isinf(ref)) {
        return (double) y == ref;
    }
    return std::fabs((double) y - ref) <= 1e-6 * scale + 1e-6 * std::fabs(ref);
}

static int check(const float * x, const float * g, int64_t n, double gate_scale = 1.0) {
    ggml_init_params params = {
        /* .mem_size   = */ (size_t) 128 << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * a      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * a_ip   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * b      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * packed = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * n);
    ggml_tensor * pswap  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * n);
    memcpy(a->data,    x, (size_t) n * sizeof(float));
    memcpy(a_ip->data, x, (size_t) n * sizeof(float));
    memcpy(b->data,    g, (size_t) n * sizeof(float));
    memcpy((float *) packed->data,     x, (size_t) n * sizeof(float));
    memcpy((float *) packed->data + n, g, (size_t) n * sizeof(float));
    memcpy((float *) pswap->data,      g, (size_t) n * sizeof(float));
    memcpy((float *) pswap->data + n,  x, (size_t) n * sizeof(float));

    ggml_tensor * y_gelu    = ggml_gelu_erf(ctx, a);
    ggml_tensor * y_gelu_ip = ggml_gelu_erf_inplace(ctx, a_ip);
    ggml_tensor * y_geglu   = ggml_geglu_erf_split(ctx, a, b);
    ggml_tensor * y_packed  = ggml_geglu_erf(ctx, packed);
    ggml_tensor * y_swapped = ggml_geglu_erf_swapped(ctx, pswap);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_gelu);
    ggml_build_forward_expand(gf, y_gelu_ip);
    ggml_build_forward_expand(gf, y_geglu);
    ggml_build_forward_expand(gf, y_packed);
    ggml_build_forward_expand(gf, y_swapped);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    int    bad     = 0;
    double max_abs = 0.0;
    double max_err = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double r0 = gelu_erf_ref(x[i]);
        const double r1 = r0 * g[i];
        const float  y0 = ((const float *) y_gelu->data)[i];
        const float  yi = ((const float *) y_gelu_ip->data)[i];
        const float  y1 = ((const float *) y_geglu->data)[i];
        const float  yp = ((const float *) y_packed->data)[i];
        const float  ys = ((const float *) y_swapped->data)[i];
        if (std::isfinite(r0) && std::isfinite(y0)) {
            const double ae = std::fabs((double) y0 - r0);
            max_abs = std::fmax(max_abs, ae);
            max_err = std::fmax(max_err, ae / (1.0 + std::fabs(r0)));
        }
        if (!matches(y0, r0)) {
            if (bad < 3) {
                printf("  gelu_erf(%g) = %g, expected %g\n", x[i], y0, r0);
            }
            bad++;
        }
        if (memcmp(&y0, &yi, sizeof(float)) != 0) {
            if (bad < 3) {
                printf("  gelu_erf_inplace(%g) = %g, expected %g\n", x[i], yi, y0);
            }
            bad++;
        }
        if (!matches(y1, r1, gate_scale) || memcmp(&y1, &yp, sizeof(float)) != 0 || memcmp(&y1, &ys, sizeof(float)) != 0) {
            if (bad < 3) {
                printf("  geglu_erf(%g, %g) = (%g, %g, %g), expected %g\n", x[i], g[i], y1, yp, ys, r1);
            }
            bad++;
        }
        // Negative inputs must never produce positive outputs, and normal negative inputs in (-13, -FLT_MIN] stay strictly negative.
        if (x[i] < 0.0f && y0 > 0.0f) {
            if (bad < 3) {
                printf("  gelu_erf(%g) reversed sign to %g, expected %g\n", x[i], y0, r0);
            }
            bad++;
        }
        if (x[i] <= -FLT_MIN && x[i] > -13.0f && y0 >= 0.0f) {
            if (bad < 3) {
                printf("  gelu_erf(%g) collapsed to %g, expected %g\n", x[i], y0, r0);
            }
            bad++;
        }
        if (x[i] == 0.0f && (y0 != 0.0f || std::signbit(y0) != std::signbit(x[i]))) {
            if (bad < 3) {
                printf("  gelu_erf(%g) = %g (wrong zero or sign)\n", x[i], y0);
            }
            bad++;
        }
    }
    printf("gelu_erf n=%6d (gscale=%.0f): max abs %.2e, max norm %.2e, %d mismatches %s\n",
           (int) n, gate_scale, max_abs, max_err, bad, bad == 0 ? "OK" : "FAIL");

    ggml_free(ctx);
    return bad;
}

static int check_no_overflow(void) {
    const float large[] = { -FLT_MAX, -1e30f, -150.0f, -100.0f, 100.0f, 150.0f, 1e30f, FLT_MAX };
    const int64_t n = (int64_t) (sizeof(large) / sizeof(large[0]));
    ggml_init_params params = { (size_t) 1 << 20, NULL, false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(a->data, large, (size_t) n * sizeof(float));
    ggml_tensor * y = ggml_gelu_erf(ctx, a);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    std::feclearexcept(FE_ALL_EXCEPT);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    const int exc = std::fetestexcept(FE_OVERFLOW | FE_INVALID);
    printf("gelu_erf FE_OVERFLOW|FE_INVALID on large finite inputs: 0x%x %s\n", exc, exc == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return exc != 0;
}

int main(void) {
    const std::vector<float> x = make_inputs();
    std::vector<float> g(x.size());
    for (float & v : g) {
        v = frand();
    }

    int fails = 0;

    // every input in one call with gates in [-1, 1]
    fails += check(x.data(), g.data(), (int64_t) x.size(), 1.0) != 0;

    // gates outside [-1, 1], including +/-4, +/-16, +/-64 on the negative tail and worst-case points
    const float tail_x[] = { -5.46822166f, -5.499f, -5.49f, -4.5001f, -4.5f, -4.4999f, -4.482718468f, -4.306128502f, -2.0f, -0.5f, 0.0f, 1.0f, 5.277013779f, 5.5f };
    const int64_t nt = (int64_t) (sizeof(tail_x) / sizeof(tail_x[0]));
    for (float gs : { 4.0f, 16.0f, 64.0f }) {
        std::vector<float> gt(nt);
        for (int64_t i = 0; i < nt; i++) {
            gt[i] = (i % 2 == 0) ? gs : -gs;
        }
        fails += check(tail_x, gt.data(), nt, (double) gs) != 0;
    }

    // no spurious FE_OVERFLOW / FE_INVALID on large finite inputs
    fails += check_no_overflow();

    // short and chunk-boundary lengths end on the edge values and leave a tail after the vector loop
    const int64_t lengths[] = { 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 33, 63, 64, 65, 129 };
    for (int64_t n : lengths) {
        const int64_t off = (int64_t) x.size() - n;
        fails += check(x.data() + off, g.data() + off, n, 1.0) != 0;
    }

    printf(fails == 0 ? "all gelu_erf checks passed\n" : "%d gelu_erf checks FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}

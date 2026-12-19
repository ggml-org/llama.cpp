// test-expm1.cpp: validate the CPU expm1 kernel against std::expm1 in double precision.
//
// test-backend-ops uses the CPU backend as its reference, so it cannot catch
// cancellation errors in the CPU kernel itself. This test checks GGML_UNARY_OP_EXPM1
// on F32, F16, and BF16 inputs near zero (where expf(x) - 1.0f cancels to 0.0f) as
// well as across general finite and special values.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static std::vector<float> make_inputs(void) {
    std::vector<float> x;

    // Powers of two from 2^-126 through 2^-1 (both signs), plus neighbors near 2^-24 / 2^-25
    // where expf(x) - 1.0f suffers total cancellation in binary32.
    for (int e = -126; e <= -1; e++) {
        const float v = std::ldexp(1.0f, e);
        x.push_back(v);
        x.push_back(-v);
    }

    // Largest positive float where expf(x) rounds to 1.0f (0x337fffff) and small general values.
    const float small[] = {
        std::nextafter(std::ldexp(1.0f, -24), 0.0f),
        std::ldexp(1.0f, -24),
        std::ldexp(1.0f, -25),
        1e-8f,
        1e-7f,
        1e-6f,
        1e-5f,
        1e-4f,
        1e-3f,
        1e-2f,
        FLT_MIN * 0.5f,
    };
    for (float v : small) {
        x.push_back(v);
        x.push_back(-v);
    }

    // General finite range [-20, 20]
    for (int i = -200; i <= 200; i++) {
        x.push_back(0.1f * (float) i);
    }

    // Extremes and special values
    const float edge[] = {
        0.0f, -0.0f, 50.0f, 80.0f, -50.0f, -100.0f,
        INFINITY, -INFINITY, NAN,
    };
    for (float v : edge) {
        x.push_back(v);
    }

    return x;
}

static bool matches_f32(float y, double ref) {
    if (std::isnan(ref)) {
        return std::isnan(y);
    }
    if (std::isinf(ref)) {
        return (double) y == ref;
    }
    if (ref == 0.0) {
        return y == 0.0f;
    }
    const double tol = std::fmax(4.0 * (double) FLT_EPSILON * std::fabs(ref), (double) std::ldexp(1.0f, -149));
    return std::fabs((double) y - ref) <= tol;
}

static int check_f32(const std::vector<float> & x) {
    const int64_t n = (int64_t) x.size();
    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 16 << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(a->data, x.data(), (size_t) n * sizeof(float));

    struct ggml_tensor * out = ggml_expm1(ctx, a);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    int bad = 0;
    for (int64_t i = 0; i < n; i++) {
        const double ref = std::expm1((double) x[i]);
        const float  y   = ((const float *) out->data)[i];
        if (!matches_f32(y, ref)) {
            if (bad < 5) {
                printf("  f32 expm1(%.9g) = %.9g, expected %.9g\n", x[i], y, ref);
            }
            bad++;
        }
    }
    printf("expm1 f32 n=%d: %d mismatches %s\n", (int) n, bad, bad == 0 ? "OK" : "FAIL");

    ggml_free(ctx);
    return bad;
}

static int check_bf16(void) {
    const float vals[] = {
        std::ldexp(1.0f, -40), -std::ldexp(1.0f, -40),
        std::ldexp(1.0f, -25), -std::ldexp(1.0f, -25),
        std::ldexp(1.0f, -24), -std::ldexp(1.0f, -24),
        1e-4f, -1e-4f, 0.0f, 1.0f, -1.0f, -20.0f,
    };
    const int64_t n = (int64_t) (sizeof(vals) / sizeof(vals[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 16 << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, n);
    ggml_bf16_t * a_data = (ggml_bf16_t *) a->data;
    for (int64_t i = 0; i < n; i++) {
        a_data[i] = ggml_fp32_to_bf16(vals[i]);
    }

    struct ggml_tensor * out = ggml_expm1(ctx, a);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    int bad = 0;
    const ggml_bf16_t * y_data = (const ggml_bf16_t *) out->data;
    for (int64_t i = 0; i < n; i++) {
        const float  xi  = ggml_bf16_to_fp32(a_data[i]);
        const double ref = std::expm1((double) xi);
        const float  y   = ggml_bf16_to_fp32(y_data[i]);
        const double tol = 2.0 * std::ldexp(1.0, -7) * std::fabs(ref);
        if ((ref == 0.0 && y != 0.0f) || (ref != 0.0 && std::fabs((double) y - ref) > tol)) {
            if (bad < 5) {
                printf("  bf16 expm1(%.9g) = %.9g, expected %.9g\n", xi, y, ref);
            }
            bad++;
        }
    }
    printf("expm1 bf16 n=%d: %d mismatches %s\n", (int) n, bad, bad == 0 ? "OK" : "FAIL");

    ggml_free(ctx);
    return bad;
}

static int check_f16(void) {
    const float vals[] = {
        std::ldexp(1.0f, -24), -std::ldexp(1.0f, -24),
        std::ldexp(1.0f, -14), -std::ldexp(1.0f, -14),
        1e-3f, -1e-3f, 0.0f, 1.0f, -1.0f, -10.0f,
    };
    const int64_t n = (int64_t) (sizeof(vals) / sizeof(vals[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ (size_t) 16 << 20,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
    ggml_fp16_t * a_data = (ggml_fp16_t *) a->data;
    for (int64_t i = 0; i < n; i++) {
        a_data[i] = ggml_fp32_to_fp16(vals[i]);
    }

    struct ggml_tensor * out = ggml_expm1(ctx, a);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    int bad = 0;
    const ggml_fp16_t * y_data = (const ggml_fp16_t *) out->data;
    for (int64_t i = 0; i < n; i++) {
        const float  xi  = ggml_fp16_to_fp32(a_data[i]);
        const double ref = std::expm1((double) xi);
        const float  y   = ggml_fp16_to_fp32(y_data[i]);
        const double tol = std::fmax(2.0 * std::ldexp(1.0, -10) * std::fabs(ref), 0.75 * std::ldexp(1.0, -24));
        if ((ref == 0.0 && y != 0.0f) || (ref != 0.0 && std::fabs((double) y - ref) > tol)) {
            if (bad < 5) {
                printf("  f16 expm1(%.9g) = %.9g, expected %.9g\n", xi, y, ref);
            }
            bad++;
        }
    }
    printf("expm1 f16 n=%d: %d mismatches %s\n", (int) n, bad, bad == 0 ? "OK" : "FAIL");

    ggml_free(ctx);
    return bad;
}

int main(void) {
    const std::vector<float> x = make_inputs();
    int fails = 0;
    fails += check_f32(x) != 0;
    fails += check_f16() != 0;
    fails += check_bf16() != 0;
    printf(fails == 0 ? "all expm1 checks passed\n" : "%d expm1 checks FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}

// Unit tests for quantization specific functions - quantize, dequantize and dot product

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <assert.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <math.h>
#include <stdio.h>
#include <string>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

constexpr float MAX_QUANTIZATION_REFERENCE_ERROR = 0.0001f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR = 0.002f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_BINARY = 0.025f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_TERNARY = 0.01f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_2BITS = 0.0075f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS = 0.0040f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS = 0.0050f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_FP4 = 0.0030f;
constexpr float MAX_DOT_PRODUCT_ERROR = 0.02f;
constexpr float MAX_DOT_PRODUCT_ERROR_LOWBIT = 0.04f;
constexpr float MAX_DOT_PRODUCT_ERROR_FP4 = 0.03f;
constexpr float MAX_DOT_PRODUCT_ERROR_BINARY = 0.40f;
constexpr float MAX_DOT_PRODUCT_ERROR_TERNARY = 0.15f;

static const char* RESULT_STR[] = {"ok", "FAILED"};


// Generate synthetic data
static void generate_data(float offset, size_t n, float * dst, float amplitude = 2.0f) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = 0.1 + amplitude*std::cos(i + offset);
    }
}

// Calculate RMSE between two float arrays
static float array_rmse(const float * a1, const float * a2, size_t n) {
    double sum = 0;
    for (size_t i = 0; i < n; i++) {
        double diff = a1[i] - a2[i];
        sum += diff * diff;
    }
    return std::sqrt(sum) / n;
}

// Total quantization error on test data
static float total_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);

    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);
    return array_rmse(test_data, tmp_out.data(), test_size);
}

// Total quantization error on test data
static float reference_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);
    std::vector<float> tmp_out_ref(test_size);

    // FIXME: why is done twice?
    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);

    qfns->from_float_ref(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out_ref.data(), test_size);

    return array_rmse(tmp_out.data(), tmp_out_ref.data(), test_size);
}

static float dot_product(const float * a1, const float * a2, size_t test_size) {
    double sum = 0;
    for (size_t i = 0; i < test_size; i++) {
        sum += a1[i] * a2[i];
    }
    return sum;
}

// Total dot product error
static float dot_product_error(const ggml_type_traits_cpu * qfns_cpu, ggml_type src0_type, size_t test_size,
                               const float * test_data1, const float * test_data2,
                               const float * test_data3, const float * test_data4,
                               const int nrc) {
    const auto * vdot = ggml_get_type_traits_cpu(qfns_cpu->vec_dot_type);
    const size_t pad  = 64;
    const size_t bx   = ggml_row_size(src0_type, test_size) + pad;
    const size_t by   = ggml_row_size(qfns_cpu->vec_dot_type, test_size) + pad;

    std::vector<uint8_t> tmp_q1(bx * nrc);
    std::vector<uint8_t> tmp_q2(by * nrc);

    qfns_cpu->from_float(test_data1, tmp_q1.data(), test_size);
    vdot->from_float(test_data2, tmp_q2.data(), test_size);

    if (nrc == 1) {
        float result = INFINITY;
        qfns_cpu->vec_dot(test_size, &result, 0, tmp_q1.data(), 0, tmp_q2.data(), 0, 1);

        const float dot_ref = dot_product(test_data1, test_data2, test_size);
        return std::fabs(result - dot_ref) / test_size;
    }

    // nrc == 2: kernel computes a 2x2 dot product matrix
    // Output layout: s[0]=dot(vx0,vy0), s[1]=dot(vx1,vy0), s[bs]=dot(vx0,vy1), s[bs+1]=dot(vx1,vy1)
    // row and output strides are padded, same as in the mul_mat path
    qfns_cpu->from_float(test_data3, tmp_q1.data() + bx, test_size);
    vdot->from_float(test_data4, tmp_q2.data() + by, test_size);

    const size_t bs = 16;
    std::vector<float> result(bs + 2, INFINITY);
    qfns_cpu->vec_dot(test_size, result.data(), bs, tmp_q1.data(), bx, tmp_q2.data(), by, 2);

    const float ref00 = dot_product(test_data1, test_data2, test_size);
    const float ref10 = dot_product(test_data3, test_data2, test_size);
    const float ref01 = dot_product(test_data1, test_data4, test_size);
    const float ref11 = dot_product(test_data3, test_data4, test_size);

    const auto err = [test_size](float val, float ref) {
        const float e = std::fabs(val - ref) / test_size;
        return std::isfinite(e) ? e : INFINITY;
    };

    return std::max({err(result[0], ref00), err(result[1], ref10), err(result[bs], ref01), err(result[bs + 1], ref11)});
}

static int test_vec_dot_f32(bool verbose) {
    const auto * f32 = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    int num_failed = 0;
    for (int n : {1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 33, 63, 67, 127, 129, 193, 255, 1023}) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        generate_data(0.0, n, a.data());
        generate_data(1.0, n, b.data());

        float result = 0.0f;
        f32->vec_dot(n, &result, 0, a.data(), 0, b.data(), 0, 1);
        const float ref = dot_product(a.data(), b.data(), n);
        const float error = std::fabs(result - ref) / n;

        const bool failed = !(error < MAX_QUANTIZATION_REFERENCE_ERROR);
        num_failed += failed;
        if (failed || verbose) {
            printf(" f32 vec_dot n=%4d:                 %s (ref=%f got=%f err=%f)\n",
                   n, RESULT_STR[failed], ref, result, error);
        }
    }
    return num_failed;
}

// Positive finite E4M3 values in encoding order, from OCP FP8 rev. 1.1, section 5.1.
static const float F8_E4M3_VALUES[] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f,
};

static uint8_t fp32_to_f8_e4m3_ref(float value) {
    if (std::isnan(value)) {
        return 0x7F;
    }
    const uint8_t sign = std::signbit(value) ? 0x80 : 0;
    const double magnitude = std::fabs((double) value);
    if (magnitude >= F8_E4M3_VALUES[126]) {
        return sign | 126;
    }
    int nearest = 0;
    double distance = magnitude;
    for (int i = 1; i < 127; ++i) {
        const double candidate = std::fabs(magnitude - F8_E4M3_VALUES[i]);
        if (candidate < distance || (candidate == distance && (i & 1) == 0)) {
            nearest = i;
            distance = candidate;
        }
    }
    return sign | (uint8_t) nearest;
}

static int test_f8_e4m3(bool verbose) {
    static_assert(sizeof(ggml_fp8_e4m3_t) == 1);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_F8_E4M3);
    const auto * traits_cpu = ggml_get_type_traits_cpu(GGML_TYPE_F8_E4M3);
    std::vector<uint8_t> encoded(256);
    std::vector<uint8_t> roundtrip(256);
    std::vector<float> decoded(256);
    int num_failed = 0;

    const bool traits_failed = traits->blck_size != 1 || traits->type_size != sizeof(ggml_fp8_e4m3_t) || traits->is_quantized;
    num_failed += traits_failed;
    if (verbose || traits_failed) {
        printf("f8_e4m3 scalar type traits:          %s\n", RESULT_STR[traits_failed]);
    }

    for (int i = 0; i < 256; ++i) {
        encoded[i] = (uint8_t) i;
    }
    traits->to_float(encoded.data(), decoded.data(), decoded.size());
    traits_cpu->from_float(decoded.data(), roundtrip.data(), decoded.size());

    for (int i = 0; i < 256; ++i) {
        const bool is_nan = (i & 0x7F) == 0x7F;
        const float expected = is_nan ? NAN : std::copysign(F8_E4M3_VALUES[i & 0x7F], i & 0x80 ? -1.0f : 1.0f);
        const bool decode_failed = is_nan ? !std::isnan(decoded[i])
            : decoded[i] != expected || (expected == 0.0f && std::signbit(decoded[i]) != std::signbit(expected));
        const bool encode_failed = !is_nan && roundtrip[i] != encoded[i];
        if (decode_failed || encode_failed) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 code 0x%02x failed: decoded=%f expected=%f roundtrip=0x%02x\n",
                        i, decoded[i], expected, roundtrip[i]);
            }
        }
    }

    std::vector<float> inputs;
    for (float value : F8_E4M3_VALUES) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }
    for (int i = 0; i < 126; ++i) {
        const float midpoint = (F8_E4M3_VALUES[i] + F8_E4M3_VALUES[i + 1]) / 2.0f;
        for (float value : {std::nextafter(midpoint, -INFINITY), midpoint, std::nextafter(midpoint, INFINITY)}) {
            inputs.push_back(value);
            inputs.push_back(-value);
        }
    }
    for (float value : {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(),
                       std::nextafter(448.0f, INFINITY), std::nextafter(464.0f, -INFINITY), 464.0f,
                       std::nextafter(464.0f, INFINITY), INFINITY, NAN}) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }

    std::vector<uint8_t> quantized(inputs.size());
    std::vector<uint8_t> quantized_ref(inputs.size());
    traits_cpu->from_float(inputs.data(), quantized.data(), inputs.size());
    traits->from_float_ref(inputs.data(), quantized_ref.data(), inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const uint8_t expected = fp32_to_f8_e4m3_ref(inputs[i]);
        if (quantized[i] != expected || quantized_ref[i] != expected) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 input %a failed: encoded=0x%02x reference=0x%02x expected=0x%02x\n",
                       inputs[i], quantized[i], quantized_ref[i], expected);
            }
        }
    }

    for (int n : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 129, 257}) {
        std::vector<uint8_t> x(n + 1);
        std::vector<float> y(n + 1);
        double expected = 0.0;
        for (int i = 0; i < n; ++i) {
            const uint8_t code = (uint8_t) (i % 254 + (i % 254 >= 127));
            x[i + 1] = code;
            y[i + 1] = (i % 7 - 3) * 0.125f;
            expected += std::copysign(F8_E4M3_VALUES[code & 0x7F], code & 0x80 ? -1.0f : 1.0f) * y[i + 1];
        }
        float actual;
        traits_cpu->vec_dot(n, &actual, 0, x.data() + 1, 0, y.data() + 1, 0, 1);
        const bool failed = std::fabs(actual - expected) > 1e-5 * std::max(1.0, std::fabs(expected));
        num_failed += failed;
        if (verbose || failed) {
            printf("f8_e4m3 dot n=%d:                  %s (ref=%f got=%f)\n", n, RESULT_STR[failed], expected, actual);
        }
    }

    for (uint8_t code : {0x7F, 0xFF}) {
        std::vector<uint8_t> x(65, 0);
        std::vector<float> y(65, 1.0f);
        x[0] = x.back() = code;
        float actual;
        traits_cpu->vec_dot(x.size(), &actual, 0, x.data(), 0, y.data(), 0, 1);
        num_failed += !std::isnan(actual);
    }

    if (verbose || num_failed) {
        printf("f8_e4m3 exhaustive conversion:      %s (%d failures)\n", RESULT_STR[num_failed != 0], num_failed);
    }
    return num_failed;
}

// OCP MX v1.1 rules for MXFP6 E2M3: element values (5.3.2), ties to even and clamping, scale range and NaN/Inf (5.1, 6.3)
static int test_mxfp6_e2m3(bool verbose) {
    const auto * traits        = ggml_get_type_traits(GGML_TYPE_MXFP6_E2M3);
    const auto * traits_cpu    = ggml_get_type_traits_cpu(GGML_TYPE_MXFP6_E2M3);
    const auto * traits_q8     = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto * traits_q8_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    constexpr int bs = 25;
    int num_failed = 0;

    auto check = [&](bool ok, const char * what, int i) {
        if (!ok) {
            num_failed++;
            if (verbose) {
                printf("mxfp6_e2m3 %s failed at %d\n", what, i);
            }
        }
    };

    check(traits->blck_size == 32 && traits->type_size == bs && traits->is_quantized && traits_cpu->vec_dot_type == GGML_TYPE_Q8_0, "type traits", 0);

    // E2M3: exponent bias 1, 3 mantissa bits, subnormal when the exponent is 0
    auto e2m3 = [](int code) {
        const int   e   = (code >> 3) & 3;
        const int   m   = code & 7;
        const float mag = e == 0 ? m / 8.0f : std::ldexp(1.0f + m / 8.0f, e - 1);
        return (code & 0x20) ? -mag : mag;
    };
    // block = scale byte + 32 codes, 4 codes in each 3 bytes, little-endian
    auto pack = [](uint8_t * blk, int e, const int * codes) {
        blk[0] = (uint8_t) e;
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = (uint32_t) (codes[4*j] | (codes[4*j + 1] << 6) | (codes[4*j + 2] << 12) | (codes[4*j + 3] << 18));
            blk[1 + 3*j + 0] = (uint8_t) (u >>  0);
            blk[1 + 3*j + 1] = (uint8_t) (u >>  8);
            blk[1 + 3*j + 2] = (uint8_t) (u >> 16);
        }
    };
    auto code_at = [](const uint8_t * blk, int i) {
        const uint8_t * q = blk + 1 + 3*(i/4);
        const uint32_t  u = (uint32_t) (q[0] | (q[1] << 8) | (q[2] << 16));
        return (int) ((u >> (6*(i % 4))) & 0x3F);
    };

    // a fast-math build can flush subnormal floats to zero, and the scales below 4 need them
    const volatile float flt_min = std::numeric_limits<float>::min();
    const int e_min = flt_min / 2 > 0.0f ? 0 : 4;

    // decode all 64 codes at several scales
    {
        int codes[64];
        for (int c = 0; c < 64; ++c) {
            codes[c] = c;
        }
        for (const int e : {0, 1, 120, 127, 130, 252}) {
            if (e < e_min) {
                continue;
            }
            uint8_t raw[2*bs];
            pack(raw, e, codes);
            pack(raw + bs, e, codes + 32);
            float out[64];
            traits->to_float(raw, out, 64);
            for (int c = 0; c < 64; ++c) {
                check(out[c] == e2m3(c) * std::ldexp(1.0f, e - 127), "decode", 64*e + c);
            }
        }
    }

    // every E2M3 value quantizes back to its own code (-0 gives +0), also at the smallest scales, where 8/scale does not fit in a float
    for (const int e : {127, 0, 1, 2, 3}) {
        if (e < e_min) {
            continue;
        }
        float in[64];
        for (int c = 0; c < 64; ++c) {
            in[c] = e2m3(c) * std::ldexp(1.0f, e - 127);
        }
        uint8_t q[2*bs];
        traits_cpu->from_float(in, q, 64);
        check(q[0] == e && q[bs] == e, "round trip scale", e);
        for (int c = 0; c < 64; ++c) {
            check(code_at(q + bs*(c/32), c % 32) == (c == 32 ? 0 : c), "round trip code", 64*e + c);
        }
    }

    // scale 1 (amax in [4, 8)): round to nearest, ties to even, clamp to 7.5
    {
        const float in[16]       = { 7.5f, 0.0625f, 0.1875f, 1.0625f, 1.1875f, 2.125f, 2.375f, 7.25f, 7.9f, -7.75f, -2.375f, 0.03f, -0.03f, 3.875f, 5.75f, 0.9375f };
        const float expected[16] = { 7.5f, 0.0f,    0.25f,   1.0f,    1.25f,   2.0f,   2.5f,   7.0f,  7.5f, -7.5f,  -2.5f,   0.0f,  0.0f,   4.0f,   6.0f,  1.0f    };
        float x[32] = {};
        std::copy(in, in + 16, x);
        uint8_t q[bs];
        float out[32];
        traits_cpu->from_float(x, q, 32);
        traits->to_float(q, out, 32);
        check(q[0] == 127, "rounding scale", 0);
        for (int i = 0; i < 16; ++i) {
            check(out[i] == expected[i], "rounding", i);
            check(expected[i] != 0.0f || code_at(q, i) == 0, "zero is never -0", i);
        }
    }

    // scale range: a zero block has only zero bytes, a tiny amax gets the minimum scale, a huge amax does not overflow
    {
        float in[96] = {};
        in[32] = 1e-40f;
        in[64] = 3.0e38f;
        uint8_t q[3*bs];
        memset(q, 0xAA, sizeof(q));
        float out[96];
        traits_cpu->from_float(in, q, 96);
        traits->to_float(q, out, 96);
        for (int j = 0; j < bs; ++j) {
            check(q[j] == 0, "zero block", j);
        }
        check(q[bs] == 0 && out[32] == 0.0f, "minimum scale", 0);
        check(q[2*bs] == 252 && std::isfinite(out[64]), "large scale", 0);
    }

    // dot product over blocks with different scales (int8 sums are exact, so only the float sums may round)
    {
        constexpr int nb = 64;
        std::vector<float> a(32*nb);
        std::vector<float> b(32*nb);
        generate_data(0.0f, a.size(), a.data());
        generate_data(1.0f, b.size(), b.data());
        for (int ib = 0; ib < nb; ++ib) {
            for (int j = 0; j < 32; ++j) {
                a[32*ib + j] *= std::ldexp(1.0f, ib % 17 - 8);
            }
        }
        std::vector<uint8_t> a_q(bs*nb);
        std::vector<float>   a_dq(a.size());
        std::vector<uint8_t> b_q8(ggml_row_size(GGML_TYPE_Q8_0, b.size()));
        std::vector<float>   b_dq(b.size());
        traits_cpu->from_float(a.data(), a_q.data(), a.size());
        traits->to_float(a_q.data(), a_dq.data(), a.size());
        traits_q8_cpu->from_float(b.data(), b_q8.data(), b.size());
        traits_q8->to_float(b_q8.data(), b_dq.data(), b.size());

        for (int n : {32, 64, 96, 32*nb}) {
            float dot = NAN;
            traits_cpu->vec_dot(n, &dot, 0, a_q.data(), 0, b_q8.data(), 0, 1);
            double ref     = 0.0;
            double sum_abs = 0.0;
            for (int i = 0; i < n; ++i) {
                ref     += (double) a_dq[i] * b_dq[i];
                sum_abs += std::fabs((double) a_dq[i] * b_dq[i]);
            }
            check(std::fabs(dot - ref) <= 1e-5*sum_abs, "dot product", n);
        }
    }

    // a NaN or Inf input makes the scale NaN (0xFF) and the values zero; decode and dot product give NaN
    {
        constexpr int nb = 4;
        std::vector<float> a(32*nb);
        std::vector<float> b(32*nb);
        generate_data(0.5f, a.size(), a.data());
        generate_data(1.0f, b.size(), b.data());
        a[32*1 + 5]  = NAN;
        a[32*2 + 0]  = INFINITY;
        a[32*3 + 31] = -INFINITY;

        std::vector<uint8_t> q(bs*nb, 0xAA); // not zero, to see that the quantizer clears the codes
        ggml_quantize_chunk(GGML_TYPE_MXFP6_E2M3, a.data(), q.data(), 0, 1, 32*nb, nullptr);
        check(q[0] != 0xFF, "finite block scale", 0);
        for (int blk = 1; blk < nb; ++blk) {
            check(q[bs*blk] == 0xFF, "NaN/Inf block scale", blk);
            for (int j = 1; j < bs; ++j) {
                check(q[bs*blk + j] == 0, "NaN/Inf block codes", blk);
            }
        }

        std::vector<float> dq(32*nb);
        traits->to_float(q.data(), dq.data(), dq.size());
        for (int i = 0; i < 32*nb; ++i) {
            check(i < 32 ? std::isfinite(dq[i]) : std::isnan(dq[i]), "NaN block decode", i);
        }

        std::vector<uint8_t> b_q8(ggml_row_size(GGML_TYPE_Q8_0, b.size()));
        traits_q8_cpu->from_float(b.data(), b_q8.data(), b.size());

        float dot = 0.0f;
        traits_cpu->vec_dot(32*nb, &dot, 0, q.data(), 0, b_q8.data(), 0, 1);
        check(std::isnan(dot), "dot product with a NaN block", 0);

        // a 0xFF scale gives NaN whatever the codes
        int codes[32];
        for (int c = 0; c < 32; ++c) {
            codes[c] = c;
        }
        uint8_t nan_blk[bs];
        pack(nan_blk, 0xFF, codes);
        float nan_out[32];
        traits->to_float(nan_blk, nan_out, 32);
        for (int c = 0; c < 32; ++c) {
            check(std::isnan(nan_out[c]), "0xFF scale decode", c);
        }
        float dot_nan = 0.0f;
        traits_cpu->vec_dot(32, &dot_nan, 0, nan_blk, 0, b_q8.data(), 0, 1);
        check(std::isnan(dot_nan), "dot product with a 0xFF scale", 0);

        // row validation (llama.cpp --check-tensors) rejects a 0xFF scale
        check(ggml_validate_row_data(GGML_TYPE_MXFP6_E2M3, q.data(), bs), "validate finite row", 0);
        check(!ggml_validate_row_data(GGML_TYPE_MXFP6_E2M3, q.data(), q.size()), "validate NaN row", 0);
    }

    if (verbose || num_failed) {
        printf("mxfp6_e2m3 OCP MX checks:            %s (%d failures)\n", RESULT_STR[num_failed != 0], num_failed);
    }
    return num_failed;
}

static int test_vec_dot_q(bool verbose) {
    int num_failed = 0;

    const size_t test_size = 32 * 128;

    std::vector<float> test_data(test_size);
    std::vector<float> test_data2(test_size);
    std::vector<float> test_data3(test_size);
    std::vector<float> test_data4(test_size);

    generate_data(0.0, test_data.size(), test_data.data());
    generate_data(1.0, test_data2.size(), test_data2.data());
    generate_data(3.0, test_data3.size(), test_data3.data(), 1.0f);
    generate_data(4.0, test_data4.size(), test_data4.data(), 1.5f);

    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        ggml_type type = (ggml_type) i;
        const auto * qfns = ggml_get_type_traits(type);
        const auto * qfns_cpu = ggml_get_type_traits_cpu(type);

        // deprecated - skip
        if (qfns->blck_size == 0) {
            continue;
        }

        const ggml_type ei = (ggml_type)i;

        printf("Testing %s\n", ggml_type_name((ggml_type) i));
        ggml_quantize_init(ei);

        if (qfns_cpu->from_float && qfns->to_float) {
            const float total_error = total_quantization_error(qfns, qfns_cpu, test_size, test_data.data());
            const float max_quantization_error =
                type == GGML_TYPE_Q1_0    ? MAX_QUANTIZATION_TOTAL_ERROR_BINARY :
                type == GGML_TYPE_TQ1_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_TQ2_0   ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_Q2_0    ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_PTQ1_0  ? MAX_QUANTIZATION_TOTAL_ERROR_TERNARY :
                type == GGML_TYPE_Q2_K    ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :
                type == GGML_TYPE_IQ2_S   ? MAX_QUANTIZATION_TOTAL_ERROR_2BITS :
                type == GGML_TYPE_Q3_K    ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS :
                type == GGML_TYPE_IQ3_S   ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS :
                type == GGML_TYPE_IQ3_XXS ? MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS :
                type == GGML_TYPE_NVFP4   ? MAX_QUANTIZATION_TOTAL_ERROR_FP4 : MAX_QUANTIZATION_TOTAL_ERROR;
            bool failed = !(total_error < max_quantization_error);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s absolute quantization error:    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], total_error);
            }

            const float reference_error = reference_quantization_error(qfns, qfns_cpu, test_size, test_data.data());
            failed = !(reference_error < MAX_QUANTIZATION_REFERENCE_ERROR);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s reference implementation error: %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], reference_error);
            }

            const float vec_dot_error = dot_product_error(qfns_cpu, type, test_size, test_data.data(), test_data2.data(), nullptr, nullptr, 1);
            const float max_allowed_error = type == GGML_TYPE_Q2_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS ||
                type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S
                ? MAX_DOT_PRODUCT_ERROR_LOWBIT
                : type == GGML_TYPE_Q1_0
                ? MAX_DOT_PRODUCT_ERROR_BINARY
                : type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PTQ1_0
                ? MAX_DOT_PRODUCT_ERROR_TERNARY
                : type == GGML_TYPE_NVFP4
                ? MAX_DOT_PRODUCT_ERROR_FP4
                : MAX_DOT_PRODUCT_ERROR;
            failed = !(vec_dot_error < max_allowed_error);
            num_failed += failed;
            if (failed || verbose) {
                printf("%5s dot product error:              %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error);
            }

            // Test nrc=2 path for types that support it
            if (qfns_cpu->nrows == 2) {
                const float vec_dot_error_nrc2 = dot_product_error(qfns_cpu, type, test_size, test_data.data(), test_data2.data(), test_data3.data(), test_data4.data(), 2);
                failed = !(vec_dot_error_nrc2 < max_allowed_error);
                num_failed += failed;
                if (failed || verbose) {
                    printf("%5s dot product error (nrc=2):    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error_nrc2);
                }
            }
        }
    }

    return num_failed;
}

// q8_0 nrc=2: bytes 0-7,16-23 and bytes 8-15,24-31 of a block nearly cancel (+-2e5 each, small block sum), so fp32 conversion of the partial sums loses precision.
// Adjacent blocks use different scales, odd block count tests the tail.
static int test_vec_dot_q8_0_nrc2_cancel(bool verbose) {
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (qfns_cpu->nrows != 2) {
        return 0;
    }

    struct block_q8_0 {
        ggml_fp16_t d;
        int8_t qs[32];
    };

    const int nb = 129;
    const int n  = nb * 32;
    GGML_ASSERT(ggml_row_size(GGML_TYPE_Q8_0, n) == nb * sizeof(block_q8_0));

    uint32_t seed = 12345;
    const auto rnd = [&seed](int lo, int hi) {
        seed = seed * 1664525u + 1013904223u;
        return lo + (int) ((seed >> 8) % (uint32_t) (hi - lo + 1));
    };

    std::vector<block_q8_0> x(2 * nb);
    std::vector<block_q8_0> y(2 * nb);
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < nb; ++i) {
            block_q8_0 & bx = x[r * nb + i];
            block_q8_0 & by = y[r * nb + i];
            bx.d = ggml_fp32_to_fp16(0.01f * (1 + (i + r) % 7));
            by.d = ggml_fp32_to_fp16(0.02f * (1 + (2 * i + r) % 5));
            for (int j = 0; j < 32; ++j) {
                bx.qs[j] = ((j / 8) % 2 ? -1 : 1) * rnd(100, 127);
                by.qs[j] = rnd(100, 127);
            }
        }
    }

    const size_t bs = 16;
    std::vector<float> s(bs + 2, INFINITY);
    qfns_cpu->vec_dot(n, s.data(), bs, x.data(), nb * sizeof(block_q8_0), y.data(), nb * sizeof(block_q8_0), 2);

    int num_failed = 0;
    for (int ry = 0; ry < 2; ++ry) {
        for (int rx = 0; rx < 2; ++rx) {
            double ref = 0;
            double ref_abs = 0;
            for (int i = 0; i < nb; ++i) {
                const block_q8_0 & bx = x[rx * nb + i];
                const block_q8_0 & by = y[ry * nb + i];
                int sumi = 0;
                for (int j = 0; j < 32; ++j) {
                    sumi += bx.qs[j] * by.qs[j];
                }
                const double c = (double) ggml_fp16_to_fp32(bx.d) * ggml_fp16_to_fp32(by.d) * sumi;
                ref += c;
                ref_abs += std::fabs(c);
            }
            const float got = s[ry * bs + rx];
            const double err = std::fabs(got - ref) / ref_abs;
            const bool failed = !(err < 1e-6);
            num_failed += failed;
            if (failed || verbose) {
                printf(" q8_0 nrc=2 cancellation [%d][%d]:  %s (ref=%f got=%f rel_err=%g)\n", ry, rx, RESULT_STR[failed], ref, got, err);
            }
        }
    }

    return num_failed;
}

// In every group, all values with importance are equal, and the max (0) has none.
// The scale search in make_qkx3_quants then fits min == max and passes inf/nan to nearest_int (#29804).
static int test_quantize_imatrix_degenerate(bool verbose) {
    const int64_t n = 256;
    std::vector<float> x(n);
    std::vector<float> imatrix(n);
    std::vector<float> out(n);
    int num_failed = 0;

    printf("Testing degenerate imatrix:\n");
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1}) {
        const int64_t group = type == GGML_TYPE_Q2_K ? 16 : 32;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t g = i / group;
            const int64_t p = i % group;
            const bool important = p % 3 == 1;
            x[i] = important ? -0.02f*(g + 1) : (p % 2 ? -1.0f : 0.0f);
            imatrix[i] = important ? 1.0f : 0.0f;
        }
        printf("  - %s\n", ggml_type_name(type));

        std::vector<uint8_t> q(ggml_row_size(type, n));
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, x.data(), q.data(), 0, 1, n, imatrix.data());
        ggml_get_type_traits(type)->to_float(q.data(), out.data(), n);

        const bool failed = !std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
        num_failed += failed;
        if (failed || verbose) {
            printf("%5s imatrix degenerate groups:      %s\n", ggml_type_name(type), RESULT_STR[failed]);
        }
    }

    return num_failed;
}

// Weights that are already ternary with one scale per 128 elements must survive a
// PTQ1_0 round trip exactly. The scales are exact in fp16, so any difference is a codec bug.
static int test_ptq1_0_roundtrip(bool verbose) {
    const auto * qfns     = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_PTQ1_0);
    static_assert(GGML_TYPE_PTQ1_0 == 143, "published PTQ1_0 tensor type");
    if (qfns->blck_size != 128 || qfns->type_size != 28 || ggml_blck_size(GGML_TYPE_TQ1_0) != 256) {
        return 1;
    }

    int byte_failures = 0;
    for (int value : {0, 1, -1}) {
        std::vector<float> block(128, (float) value);
        std::vector<uint8_t> encoded(28);
        qfns->from_float_ref(block.data(), encoded.data(), 128);
        // the scale is a ggml_half in host byte order, so compare against the host encoding of 0 or 1
        const ggml_fp16_t d = ggml_fp32_to_fp16(value == 0 ? 0.0f : 1.0f);
        uint8_t d_bytes[2];
        memcpy(d_bytes, &d, sizeof(d_bytes));
        for (size_t i = 0; i < encoded.size(); ++i) {
            const uint8_t expected = i < 24 ? (value == 0 ? 128 : value == 1 ? 255 : 0) :
                                     i < 26 ? (value == 0 ? 127 : value == 1 ? 253 : 0) :
                                     d_bytes[i - 26];
            byte_failures += encoded[i] != expected;
        }
    }
    if (byte_failures || verbose) {
        printf("ptq1_0 published block bytes:        %s (%d differing bytes)\n", RESULT_STR[byte_failures != 0], byte_failures);
    }

    const int n_blocks = 64;
    const int n        = n_blocks * 128;

    std::vector<float>   x(n), y(n);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_PTQ1_0, n));

    uint32_t seed = 1;
    for (int b = 0; b < n_blocks; b++) {
        const float scale = 0.25f * (1 + b % 8);
        for (int i = 0; i < 128; i++) {
            seed = seed * 1103515245u + 12345u;
            x[b*128 + i] = scale * (float) ((int) ((seed >> 16) % 3) - 1);
        }
        x[b*128 + b % 128] = scale; // keep the block maximum at the scale
    }

    qfns_cpu->from_float(x.data(), q.data(), n);
    qfns->to_float(q.data(), y.data(), n);

    int n_diff = 0;
    for (int i = 0; i < n; i++) {
        n_diff += x[i] != y[i];
    }

    const bool failed = n_diff != 0;
    if (failed || verbose) {
        printf("%5s ternary round trip:            %s (%d of %d values differ)\n", ggml_type_name(GGML_TYPE_PTQ1_0), RESULT_STR[failed], n_diff, n);
    }
    return failed || byte_failures != 0;
}

int main(int argc, char * argv[]) {
    bool verbose = false;

    std::string arg;
    for (int i = 1; i < argc; i++) {
        arg = argv[i];

        if (arg == "-v") {
            verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    ggml_cpu_init();

    int num_failed = 0;

    num_failed += test_vec_dot_f32(verbose);
    num_failed += test_f8_e4m3(verbose);
    num_failed += test_mxfp6_e2m3(verbose);
    num_failed += test_vec_dot_q(verbose);
    num_failed += test_vec_dot_q8_0_nrc2_cancel(verbose);
    num_failed += test_quantize_imatrix_degenerate(verbose);
    num_failed += test_ptq1_0_roundtrip(verbose);

    if (num_failed || verbose) {
        printf("%d tests failed\n", num_failed);
    }

    return num_failed > 0;
}

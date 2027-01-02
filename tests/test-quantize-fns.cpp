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

static void vp_fill_gaussian(std::vector<float> & dst, uint32_t state) {
    auto next_u = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (float)(state >> 8) * (1.0f / 16777216.0f);
    };
    for (size_t i = 0; i < dst.size(); i += 2) {
        const float u1 = std::max(next_u(), 1e-6f);
        const float r  = std::sqrt(-2.0f * std::log(u1));
        const float th = 6.28318530718f * next_u();
        dst[i] = r * std::cos(th);
        if (i + 1 < dst.size()) {
            dst[i + 1] = r * std::sin(th);
        }
    }
}

static bool vp_quant_dequant(ggml_type type, const float * src, int64_t nrow, int64_t ncol, const float * imatrix, std::vector<float> & dst, std::vector<uint8_t> * qbuf = nullptr) {
    const size_t row_sz = ggml_row_size(type, ncol);
    std::vector<uint8_t> local_buf;
    std::vector<uint8_t> & buf = qbuf ? *qbuf : local_buf;
    buf.resize((size_t)nrow * row_sz);
    ggml_quantize_chunk(type, src, buf.data(), 0, nrow, ncol, imatrix);
    const bool valid = ggml_validate_row_data(type, buf.data(), buf.size());
    dst.resize((size_t)(nrow * ncol));
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    for (int64_t r = 0; r < nrow; ++r) {
        traits->to_float(buf.data() + (size_t)r * row_sz, dst.data() + (size_t)(r * ncol), ncol);
    }
    return valid && std::all_of(dst.begin(), dst.end(), [](float x) { return std::isfinite(x); });
}

static double vp_weighted_rho(const float * x, const float * y, const float * w, int64_t n) {
    double sx2 = 0.0, sy2 = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double wj = w ? (double)w[j] : 1.0;
        sx2 += wj * (double)x[j] * (double)x[j];
        sy2 += wj * (double)y[j] * (double)y[j];
    }
    return std::sqrt(sy2 / sx2);
}

static int test_quantize_iq_vp(bool verbose) {
    int num_failed = 0;
    const int64_t nrow = 4, ncol = 1024, n_blk = 256, ncol_heap = 257 * n_blk;

    std::vector<float> x_gauss((size_t)(nrow * ncol));
    vp_fill_gaussian(x_gauss, 20260416u);
    // heterogeneous rows (dense, sparse 1-hot per 16, 0.01x, 100x) so row c_vp values differ
    for (int64_t j = 0; j < ncol; ++j) {
        x_gauss[(size_t)(1 * ncol + j)] = (j % 16 == 0) ? (x_gauss[(size_t)(1 * ncol + j)] * 4.0f) : 0.0f;
        x_gauss[(size_t)(2 * ncol + j)] *= 0.01f;
        x_gauss[(size_t)(3 * ncol + j)] *= 100.0f;
    }

    std::vector<float> imat_unif((size_t)ncol, 1.0f);
    std::vector<float> imat_skew((size_t)ncol);
    for (int64_t j = 0; j < ncol; ++j) {
        imat_skew[(size_t)j] = 0.05f + (float)((j * 53) % 101);
    }

    std::vector<float> x_zero((size_t)n_blk, 0.0f);
    std::vector<float> x_const((size_t)n_blk, 0.25f);
    std::vector<float> x_tiny_zero((size_t)n_blk), x_tiny_sub((size_t)n_blk);
    std::vector<float> x_huge((size_t)(2 * n_blk), 0.0f), imat_huge((size_t)(2 * n_blk), 1.0f);
    std::vector<float> x_cap((size_t)(2 * n_blk), 0.0f), imat_cap((size_t)(2 * n_blk), 1.0f);
    std::vector<float> x_badqw((size_t)n_blk, 0.0f), imat_badqw((size_t)n_blk, 1.0f);
    std::vector<float> x_mixed((size_t)(2 * n_blk));
    for (int64_t j = 0; j < n_blk; ++j) {
        x_tiny_zero[(size_t)j]         = x_gauss[(size_t)j] * 1e-6f; // underflows fp16 d to 0
        x_tiny_sub[(size_t)j]          = x_gauss[(size_t)j] * 1e-4f; // non-zero tiny fp16 scale
        // block 0 starts near fp16 max; noisy block 1 drives c_vp > 1 so block 0 hits the 65504 clamp
        x_huge[(size_t)j]              = (j % 2 == 0) ? 2.0e7f : -2.0e7f;
        x_huge[(size_t)(n_blk + j)]    = (j % 32 == 0) ? 1.0e7f : 0.0f;
        imat_huge[(size_t)(n_blk + j)] = (j % 32 == 0) ? 100.0f : 500.0f;
        // low-correlation block 1 drives unclipped c > 2 so c_vp clamps at 2.0 (block 0 ratio -> 0.5)
        x_cap[(size_t)j]               = (j % 2 == 0) ? 1.0f : -1.0f;
        x_cap[(size_t)(n_blk + j)]     = (j % 32 == 0) ? 10.0f : 0.0f;
        imat_cap[(size_t)(n_blk + j)]  = (j % 32 == 0) ? 100.0f : 5000.0f;
        // negative/NaN imatrix weights on trailing zero subblock must be ignored without poisoning row stats
        if (j < n_blk - 32) {
            x_badqw[(size_t)j] = x_gauss[(size_t)j];
        } else if (j < n_blk - 16) {
            imat_badqw[(size_t)j] = -1.0f;
        } else {
            imat_badqw[(size_t)j] = std::numeric_limits<float>::quiet_NaN();
        }
        // clean block 0 vs sparse noisy block 1 to test per-block Wiener ratio invariance
        x_mixed[(size_t)j]             = (j % 2 == 0) ? 1.0f : -1.0f;
        x_mixed[(size_t)(n_blk + j)]   = (j % 16 == 0) ? (x_gauss[(size_t)j] * 4.0f) : (x_gauss[(size_t)j] * 0.05f);
    }

    std::vector<float> x_heap((size_t)ncol_heap), imat_heap((size_t)ncol_heap);
    vp_fill_gaussian(x_heap, 20260417u);
    for (int64_t j = 0; j < ncol_heap; ++j) {
        imat_heap[(size_t)j] = 0.25f + (float)((j * 17) % 29);
    }

    std::vector<float> imat_zblk((size_t)(2 * n_blk), 1.0f);
    std::fill(imat_zblk.begin(), imat_zblk.begin() + n_blk, 0.0f);

    auto block_ratio = [](const float * x, const float * y, int64_t n) {
        double sxy = 0.0, sy2 = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            sxy += (double)x[j] * (double)y[j];
            sy2 += (double)y[j] * (double)y[j];
        }
        return sy2 > 0.0 ? sxy / sy2 : 0.0;
    };

    printf("Testing Wiener+RowVP 3-bit IQ quantizers:\n");
    for (ggml_type type : { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        ggml_quantize_init(type);
        const size_t row_sz = ggml_row_size(type, ncol);
        const float * imats[2] = { imat_unif.data(), imat_skew.data() };

        // 1. Per-row variance preservation & multi-row vs single-row determinism
        for (int mi = 0; mi < 2; ++mi) {
            std::vector<float> y;
            std::vector<uint8_t> buf_all, buf_split((size_t)nrow * row_sz);
            bool ok = vp_quant_dequant(type, x_gauss.data(), nrow, ncol, imats[mi], y, &buf_all);
            double max_err = 0.0, worst_rho = 1.0;
            for (int64_t r = 0; r < nrow; ++r) {
                const double rho = vp_weighted_rho(x_gauss.data() + r * ncol, y.data() + r * ncol, imats[mi], ncol);
                const double err = std::fabs(rho - 1.0);
                if (err > max_err) {
                    max_err   = err;
                    worst_rho = rho;
                }
                ok &= (err < 0.01);
                ggml_quantize_chunk(type, x_gauss.data() + r * ncol, buf_split.data() + (size_t)r * row_sz, 0, 1, ncol, imats[mi]);
            }
            ok &= (std::memcmp(buf_all.data(), buf_split.data(), buf_all.size()) == 0);
            num_failed += !ok;
            if (!ok || verbose) {
                printf("%7s Wiener+RowVP (mode=%d):        %s (worst_rho_w=%.5f)\n", ggml_type_name(type), mi, RESULT_STR[!ok], worst_rho);
            }
        }

        // 2. Per-block Wiener ratio: sum(w*x*y)/sum(w*y*y) must equal common 1/c_vp across blocks
        {
            std::vector<float> y_mix;
            bool ok = vp_quant_dequant(type, x_mixed.data(), 1, 2 * n_blk, imat_unif.data(), y_mix);
            const double r0   = block_ratio(x_mixed.data(),         y_mix.data(),         n_blk);
            const double r1   = block_ratio(x_mixed.data() + n_blk, y_mix.data() + n_blk, n_blk);
            const double diff = std::fabs(r0 - r1);
            ok &= (diff < 0.01) && (std::fabs(vp_weighted_rho(x_mixed.data(), y_mix.data(), imat_unif.data(), 2 * n_blk) - 1.0) < 0.01);
            num_failed += !ok;
            if (!ok || verbose) {
                printf("%7s Wiener per-block ratio:       %s (r0=%.5f r1=%.5f diff=%.5f)\n", ggml_type_name(type), RESULT_STR[!ok], r0, r1, diff);
            }
        }

        auto first_d = [](const std::vector<uint8_t> & buf) {
            ggml_fp16_t d;
            std::memcpy(&d, buf.data(), sizeof(d));
            return ggml_fp16_to_fp32(d);
        };

        // 3. Null-imatrix path matches from_float_ref bit-for-bit and keeps legacy fudge scales
        {
            std::vector<uint8_t> buf_null(row_sz), buf_ref(row_sz), buf_imat(row_sz);
            ggml_quantize_chunk(type, x_gauss.data(), buf_null.data(), 0, 1, ncol, nullptr);
            ggml_quantize_chunk(type, x_gauss.data(), buf_imat.data(), 0, 1, ncol, imat_unif.data());
            ggml_get_type_traits(type)->from_float_ref(x_gauss.data(), buf_ref.data(), ncol);
            std::vector<float> y_null;
            const bool valid_const = vp_quant_dequant(type, x_const.data(), 1, n_blk, nullptr, y_null);
            const double rho_const = valid_const ? vp_weighted_rho(x_const.data(), y_null.data(), nullptr, n_blk) : 0.0;
            const double exp_rho   = type == GGML_TYPE_IQ3_S ? 1.02012 : 0.99794;
            const bool ok = std::memcmp(buf_null.data(), buf_ref.data(), row_sz) == 0 &&
                            std::memcmp(buf_null.data(), buf_imat.data(), row_sz) != 0 &&
                            valid_const && std::fabs(rho_const - exp_rho) < 0.001;
            num_failed += !ok;
            if (!ok || verbose) {
                printf("%7s null-imatrix == ref:          %s (const_rho=%.5f)\n", ggml_type_name(type), RESULT_STR[!ok], rho_const);
            }
        }

        // 4. Numerical edge cases, c_vp cap, bad qw filtering, and zero-imatrix block isolation
        {
            std::vector<float> y, y_zblk, y_b0;
            std::vector<uint8_t> qbuf;
            bool ok = true;
            ok &= vp_quant_dequant(type, x_zero.data(),      1, n_blk,     imat_unif.data(),  y) && std::all_of(y.begin(), y.end(), [](float v) { return v == 0.0f; });
            ok &= vp_quant_dequant(type, x_const.data(),     1, n_blk,     imat_unif.data(),  y);
            ok &= vp_quant_dequant(type, x_tiny_zero.data(), 1, n_blk,     imat_unif.data(),  y, &qbuf) && first_d(qbuf) == 0.0f;
            ok &= vp_quant_dequant(type, x_tiny_sub.data(),  1, n_blk,     imat_unif.data(),  y) && std::any_of(y.begin(), y.end(), [](float v) { return v != 0.0f; });
            ok &= vp_quant_dequant(type, x_huge.data(),      1, 2 * n_blk, imat_huge.data(),  y, &qbuf) && first_d(qbuf) == 65504.0f;
            ok &= vp_quant_dequant(type, x_cap.data(),       1, 2 * n_blk, imat_cap.data(),   y) && std::fabs(block_ratio(x_cap.data(), y.data(), n_blk) - 0.5) < 0.02;
            ok &= vp_quant_dequant(type, x_badqw.data(),     1, n_blk,     imat_badqw.data(), y) && std::fabs(vp_weighted_rho(x_badqw.data(), y.data(), nullptr, n_blk - 32) - 1.0) < 0.01;
            ok &= vp_quant_dequant(type, x_gauss.data(),     1, 2 * n_blk, imat_zblk.data(),  y_zblk);
            ok &= vp_quant_dequant(type, x_gauss.data(),     1, n_blk,     imat_zblk.data(),  y_b0);
            if (ok) {
                const double rho_b1 = vp_weighted_rho(x_gauss.data() + n_blk, y_zblk.data() + n_blk, nullptr, n_blk);
                ok &= (std::fabs(rho_b1 - 1.0) < 0.01) && std::equal(y_b0.begin(), y_b0.end(), y_zblk.begin());
            }
            num_failed += !ok;
            if (!ok || verbose) {
                printf("%7s Wiener+RowVP edge cases:       %s\n", ggml_type_name(type), RESULT_STR[!ok]);
            }
        }

        // 5. Heap allocation fallback path (nbl = 257 > 256)
        {
            std::vector<float> y_heap;
            bool ok = vp_quant_dequant(type, x_heap.data(), 1, ncol_heap, imat_heap.data(), y_heap);
            const double rho = ok ? vp_weighted_rho(x_heap.data(), y_heap.data(), imat_heap.data(), ncol_heap) : 0.0;
            ok &= (std::fabs(rho - 1.0) < 0.01);
            num_failed += !ok;
            if (!ok || verbose) {
                printf("%7s Wiener+RowVP heap (nbl=257):   %s (rho_w=%.5f)\n", ggml_type_name(type), RESULT_STR[!ok], rho);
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
    num_failed += test_quantize_iq_vp(verbose);
    num_failed += test_f8_e4m3(verbose);
    num_failed += test_vec_dot_q(verbose);
    num_failed += test_vec_dot_q8_0_nrc2_cancel(verbose);
    num_failed += test_quantize_imatrix_degenerate(verbose);
    num_failed += test_ptq1_0_roundtrip(verbose);

    if (num_failed || verbose) {
        printf("%d tests failed\n", num_failed);
    }

    return num_failed > 0;
}

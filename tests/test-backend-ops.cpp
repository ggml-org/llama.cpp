// This file defines tests for various GGML ops and backends.
// For the forward pass it asserts that the results of multiple backends computing the same GGML ops are consistent.
// For the backward pass it asserts that the gradients from backpropagation are consistent
// with the gradients obtained via the method of finite differences ("grad" mode, this is optional).
// It is also possible to check the performance ("perf" mode).
//
// this file has three sections: Section 1 does general setup, section 2 defines the GGML ops to be tested,
// and section 3 defines which tests to run.
// Quick start for adding a new GGML op: Go to section 2 and create a struct that inherits from test_case,
// then go to section 3 and add an instantiation of your struct.


// ##############################
// ## Section 1: General Setup ##
// ##############################


#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cfloat>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <future>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#   define N_THREADS 1
#else
static unsigned test_hardware_concurrency() {
    const char * env = std::getenv("TEST_ARG_HARDWARE_CONCURRENCY");
    if (env != nullptr) {
        const long n = std::strtol(env, nullptr, 10);
        if (n > 0) {
            return (unsigned) n;
        }
    }

    return std::thread::hardware_concurrency();
}

#   define N_THREADS test_hardware_concurrency()
#endif

static int test_parallel_workers(int default_workers) {
    const char * env = std::getenv("TEST_ARG_PARALLEL_WORKERS");
    if (env != nullptr) {
        const long n = std::strtol(env, nullptr, 10);
        if (n > 0) {
            return (int) n;
        }
    }

    return default_workers;
}

static void init_tensor_uniform(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    if (ggml_is_empty(tensor)) {
        return;
    }

    size_t nels = ggml_nelements(tensor);
    std::vector<float> data(nels);
    {
        // parallel initialization
        static const size_t n_threads = std::max<size_t>(1, std::min<size_t>(nels/1024, std::min<size_t>(4, N_THREADS/2)));

        auto init_thread = [&](size_t start, size_t end) {
            thread_local std::default_random_engine gen(std::random_device{}());
            std::uniform_real_distribution<float> distribution(min, max);
            for (size_t i = start; i < end; i++) {
                data[i] = distribution(gen);
            }
        };

        if (n_threads == 1) {
            init_thread(0, nels);
        } else {
            std::vector<std::future<void>> tasks;
            tasks.reserve(n_threads);
            for (size_t i = 0; i < n_threads; i++) {
                size_t start =     i*nels/n_threads;
                size_t end   = (i+1)*nels/n_threads;
                tasks.push_back(std::async(std::launch::async, init_thread, start, end));
            }
            for (auto & t : tasks) {
                t.get();
            }
        }
    }

    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * sizeof(float));
    } else if (ggml_is_quantized(tensor->type) || ggml_needs_scale(tensor->type) || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

         // dummy importance matrix
        std::vector<float> imatrix(tensor->ne[0], 1.0f);
        const float * im = imatrix.data();
        if (!ggml_quantize_requires_imatrix(tensor->type)) {
            // when the imatrix is optional, we want to test both quantization with and without imatrix
            // use one of the random numbers to decide
            if (data[0] > 0.5f*(min + max)) {
                im = nullptr;
            }
        }

        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));
        {
            // parallel quantization by block
            size_t blck_size = ggml_blck_size(tensor->type);
            size_t n_blocks = nels / blck_size;

            auto quantize_thread = [&](size_t start, size_t end) {
                ggml_quantize_chunk(tensor->type, data.data(), dataq.data(),
                    start * blck_size, end - start, blck_size, im);
            };

            const size_t min_blocks_per_thread = 1;
            const size_t n_quant_threads = std::min<size_t>(std::max<size_t>(N_THREADS/2, 1),
                                                            std::max<size_t>(1, n_blocks / min_blocks_per_thread));

            if (n_quant_threads == 1) {
                // single-threaded quantization: do all blocks in the current thread
                quantize_thread(0, n_blocks);
            } else {
                std::vector<std::future<void>> tasks;
                tasks.reserve(n_quant_threads);
                for (size_t i = 0; i < n_quant_threads; i++) {
                    size_t start =     i*n_blocks/n_quant_threads;
                    size_t end   = (i+1)*n_blocks/n_quant_threads;
                    tasks.push_back(std::async(std::launch::async, quantize_thread, start, end));
                }
                for (auto & t : tasks) {
                    t.get();
                }
            }
        }
        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } else if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16) {
        // This is going to create some weird integers though.
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * ggml_type_size(tensor->type));
    } else if (tensor->type == GGML_TYPE_I64) {
        // Integers with a size of 8 bytes can be set by mirroring the float data, the specific values are again not really meaningful.
        const size_t nbytes_half = nels * sizeof(float);
        ggml_backend_tensor_set(tensor, data.data(), 0*nbytes_half, nbytes_half);
        ggml_backend_tensor_set(tensor, data.data(), 1*nbytes_half, nbytes_half);
    } else {
        GGML_ABORT("fatal error");
    }
}

// generate an F16 mask where certain blocks are randomly masked with -INF value
static void init_tensor_kq_mask(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS( int32_t, ne, tensor, ne);

    std::vector<float>       data_f32(ne0*ne1*ne2*ne3);
    std::vector<ggml_fp16_t> data_f16(ne0*ne1*ne2*ne3);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min, max);

    for (size_t i = 0; i < data_f32.size(); i++) {
        data_f32[i] = dis(gen);
    }

    // block size
    const int blck0 = 128;
    const int blck1 = 64;

    // number of INF/zero blocks
    const int n_inf_zero_blocks = 0.2*(ne0*ne1*ne2*ne3)/(blck0*blck1);

    for (int b = 0; b < n_inf_zero_blocks; b++) {
        const int p3 = (rd() % ne3);
        const int p2 = (rd() % ne2);
        const int p1 = (rd() % ne1);
        const int p0 = (rd() % ne0);

        bool inf = rd() & 1;

        for (int i1 = 0; i1 < blck1 && p1 + i1 < ne1; i1++) {
            const int idx = p3*ne2*ne1*ne0 + p2*ne1*ne0 + (p1 + i1)*ne0 + p0;

            for (int i0 = 0; i0 < blck0 && p0 + i0 < ne0; i0++) {
                data_f32[idx + i0] = inf ? -INFINITY : 0.0f;
            }
        }
    }

    ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), ne0*ne1*ne2*ne3);

    ggml_backend_tensor_set(tensor, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
}

static void init_tensor_kq_mask_sparse(ggml_tensor * tensor, int64_t n_kv_max) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F16);
    GGML_ASSERT(n_kv_max > 0 && n_kv_max <= tensor->ne[0]);

    const int64_t ne0 = tensor->ne[0];
    const int64_t nrows = ggml_nrows(tensor);
    std::vector<float> data_f32(ggml_nelements(tensor), -INFINITY);
    std::vector<ggml_fp16_t> data_f16(ggml_nelements(tensor));
    std::vector<int32_t> order(ne0);
    for (int64_t i = 0; i < ne0; ++i) {
        order[i] = i;
    }

    std::mt19937 gen(0x5A17);
    for (int64_t row = 0; row < nrows; ++row) {
        std::shuffle(order.begin(), order.end(), gen);
        const int64_t count = n_kv_max - row % std::min<int64_t>(n_kv_max, 17);
        std::sort(order.begin(), order.begin() + count);
        for (int64_t i = 0; i < count; ++i) {
            data_f32[row*ne0 + order[i]] = -0.03125f * (1 + (i + row) % 7);
        }
    }

    ggml_fp32_to_fp16_row(data_f32.data(), data_f16.data(), data_f16.size());
    ggml_backend_tensor_set(tensor, data_f16.data(), 0, data_f16.size()*sizeof(ggml_fp16_t));
}

// generate a lower triangular matrix
static void init_tensor_tril(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(tensor->ne[0] == tensor->ne[1]);

    GGML_TENSOR_LOCALS(int32_t, ne, tensor, ne);
    GGML_TENSOR_LOCALS(size_t, nb, tensor, nb);

    std::vector<float> data_f32(ne0*ne1*ne2*ne3);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(min, max);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                for (int64_t i0 = 0; i0 < ne0; i0++) {
                    int64_t idx = (i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3) / sizeof(float);
                    if (i0 <= i1) {
                        data_f32[idx] = dis(gen);
                    } else {
                        data_f32[idx] = 0.0f;
                    }
                }
            }
        }
    }

    ggml_backend_tensor_set(tensor, data_f32.data(), 0, ggml_nbytes(tensor));
}

static std::vector<float> tensor_to_float(const ggml_tensor * t) {
    std::vector<float> tv;
    tv.reserve(ggml_nelements(t));

    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));

    const auto * tt = ggml_get_type_traits(t->type);
    size_t bs = ggml_blck_size(t->type);
    std::vector<float> vq(ggml_blck_size(t->type));
    bool uses_type_conversion = ggml_is_quantized(t->type) || ggml_needs_scale(t->type);

    // access elements by index to avoid gaps in views
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0 += bs) {
                    size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0/bs*t->nb[0];
                    if (t->type == GGML_TYPE_F16) {
                        tv.push_back(ggml_fp16_to_fp32(*(ggml_fp16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_BF16) {
                        tv.push_back(ggml_bf16_to_fp32(*(ggml_bf16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_F32) {
                        tv.push_back(*(float *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I64) {
                        tv.push_back((float)*(int64_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I32) {
                        tv.push_back((float)*(int32_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I16) {
                        tv.push_back((float)*(int16_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I8) {
                        tv.push_back((float)*(int8_t *) &buf[i]);
                    } else if (uses_type_conversion) {
                        tt->to_float(&buf[i], vq.data(), bs);
                        tv.insert(tv.end(), vq.begin(), vq.end());
                    } else {
                        GGML_ABORT("fatal error");
                    }
                }
            }
        }
    }

    return tv;
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

// difference between 2 sets (Jaccard distance, 0 - no difference, 1 - no overlap)
template <typename T>
static double jdst(const T * a, const T * b, size_t n) {
    std::unordered_map<T, size_t> set_a;
    std::unordered_map<T, size_t> set_b;

    for (size_t i = 0; i < n; ++i) {
        set_a[a[i]]++;
        set_b[b[i]]++;
    }

    size_t diff = 0;

    for (const auto & p : set_a) {
        const int64_t na = p.second;
        const int64_t nb = set_b.find(p.first) != set_b.end() ? set_b.at(p.first) : 0;

        diff += std::abs(na - nb);
    }

    for (const auto & p : set_b) {
        if (set_a.find(p.first) == set_a.end()) {
            diff += p.second;
        }
    }

    return (double) diff / (2*n);
}

// maximum absolute asymmetry between a and b
// asymmetry: (a - b) / (a + b)
// This is more stable than relative error if one of the values fluctuates towards zero.
// n: number of values to compare.
// expected_vals: optional vector of expected values for a. If expected_vals is not empty, filter out all comparisons where
//     a does not match any of the expected values. Needed for noncontinuous gradients where the numerical calculation can fail.
static double mean_abs_asymm(const float * a, const float * b, const size_t n, const std::vector<float> & expected_vals) {
    double sum = 0.0f;

    size_t nvalid = 0;
    for (size_t i = 0; i < n; i++) {
        if (!expected_vals.empty()) {
            bool matches_any = false;
            for (const float & ev : expected_vals) {
                if (fabsf(a[i] - ev) < 1e-3f) {
                    matches_any = true;
                    break;
                }
            }
            if (!matches_any) {
                continue;
            }
        }

        const float asymm = (a[i] - b[i]) / (a[i] + b[i]);

        sum += fabsf(asymm);
        nvalid++;
    }

    return sum/nvalid;
}

// utils for printing the variables of the test cases

static std::string var_to_str(const std::string & x) {
    return x;
}

template<typename T>
static std::string var_to_str(const T & x) {
    return std::to_string(x);
}

template<typename T, size_t N>
static std::string var_to_str(const T (&x)[N]) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

template<typename T, size_t N>
static std::string var_to_str(const std::array<T, N> & x) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

static std::string var_to_str(ggml_type type) {
    return ggml_type_name(type);
}

static std::string var_to_str(ggml_prec prec) {
    switch (prec) {
        case GGML_PREC_F32:  return "f32";
        case GGML_PREC_BF16: return "bf16";
        default:             return "def";
    }
}

static std::string var_to_str(ggml_op_pool pool) {
    switch (pool) {
        case GGML_OP_POOL_AVG:  return "avg";
        case GGML_OP_POOL_MAX:  return "max";
        default:                return std::to_string(pool);
    }
}

static std::string var_to_str(ggml_scale_mode mode) {
    std::string str;
    switch (mode & 0xFF) {
        case GGML_SCALE_MODE_NEAREST:  str = "nearest"; break;
        case GGML_SCALE_MODE_BILINEAR: str = "bilinear"; break;
        case GGML_SCALE_MODE_BICUBIC:  str = "bicubic"; break;
        default:                       str = std::to_string(mode); break;
    }
    if (mode & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        str += "|align_corners";
    }
    if (mode & GGML_SCALE_FLAG_ANTIALIAS) {
        str += "|antialias";
    }
    return str;
}

#define VAR_TO_STR(x) (#x "=" + var_to_str(x))

#define VARS_TO_STR1(a) VAR_TO_STR(a)
#define VARS_TO_STR2(a, b) VAR_TO_STR(a) + "," + VAR_TO_STR(b)
#define VARS_TO_STR3(a, b, c) VAR_TO_STR(a) + "," + VARS_TO_STR2(b, c)
#define VARS_TO_STR4(a, b, c, d) VAR_TO_STR(a) + "," + VARS_TO_STR3(b, c, d)
#define VARS_TO_STR5(a, b, c, d, e) VAR_TO_STR(a) + "," + VARS_TO_STR4(b, c, d, e)
#define VARS_TO_STR6(a, b, c, d, e, f) VAR_TO_STR(a) + "," + VARS_TO_STR5(b, c, d, e, f)
#define VARS_TO_STR7(a, b, c, d, e, f, g) VAR_TO_STR(a) + "," + VARS_TO_STR6(b, c, d, e, f, g)
#define VARS_TO_STR8(a, b, c, d, e, f, g, h) VAR_TO_STR(a) + "," + VARS_TO_STR7(b, c, d, e, f, g, h)
#define VARS_TO_STR9(a, b, c, d, e, f, g, h, i) VAR_TO_STR(a) + "," + VARS_TO_STR8(b, c, d, e, f, g, h, i)
#define VARS_TO_STR10(a, b, c, d, e, f, g, h, i, j) VAR_TO_STR(a) + "," + VARS_TO_STR9(b, c, d, e, f, g, h, i, j)
#define VARS_TO_STR11(a, b, c, d, e, f, g, h, i, j, k) VAR_TO_STR(a) + "," + VARS_TO_STR10(b, c, d, e, f, g, h, i, j, k)
#define VARS_TO_STR12(a, b, c, d, e, f, g, h, i, j, k, l) VAR_TO_STR(a) + "," + VARS_TO_STR11(b, c, d, e, f, g, h, i, j, k, l)
#define VARS_TO_STR13(a, b, c, d, e, f, g, h, i, j, k, l, m) VAR_TO_STR(a) + "," + VARS_TO_STR12(b, c, d, e, f, g, h, i, j, k, l, m)
#define VARS_TO_STR14(a, b, c, d, e, f, g, h, i, j, k, l, m, n) VAR_TO_STR(a) + "," + VARS_TO_STR13(b, c, d, e, f, g, h, i, j, k, l, m, n)
#define VARS_TO_STR15(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o) VAR_TO_STR(a) + "," + VARS_TO_STR14(b, c, d, e, f, g, h, i, j, k, l, m, n, o)
#define VARS_TO_STR16(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p) VAR_TO_STR(a) + "," + VARS_TO_STR15(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p)
#define VARS_TO_STR17(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q) VAR_TO_STR(a) + "," + VARS_TO_STR16(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q)
#define VARS_TO_STR18(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r) VAR_TO_STR(a) + "," + VARS_TO_STR17(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r)
#define VARS_TO_STR19(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s) VAR_TO_STR(a) + "," + VARS_TO_STR18(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s)
#define VARS_TO_STR20(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t) VAR_TO_STR(a) + "," + VARS_TO_STR19(b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t)

// accept FLT_MAX as infinity
static bool isinf_or_max(float f) {
    return std::isinf(f) || f == FLT_MAX || f == -FLT_MAX;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool backend_has_feature(ggml_backend_t backend, const char * feature_name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!get_features) {
        return false;
    }

    const ggml_backend_feature * features = get_features(reg);
    if (!features) {
        return false;
    }

    for (const ggml_backend_feature * f = features; f->name; ++f) {
        if (strcmp(f->name, feature_name) == 0 && strcmp(f->value, "1") == 0) {
            return true;
        }
    }
    return false;
}

enum test_mode {
    MODE_TEST,
    MODE_PERF,
    MODE_GRAD,
    MODE_SUPPORT,
};

// Output format support similar to llama-bench
enum output_formats { CONSOLE, SQL, CSV };

static const char * output_format_str(output_formats format) {
    switch (format) {
        case CONSOLE:
            return "console";
        case SQL:
            return "sql";
        case CSV:
            return "csv";
        default:
            GGML_ABORT("invalid output format");
    }
}

static bool output_format_from_str(const std::string & s, output_formats & format) {
    if (s == "console") {
        format = CONSOLE;
    } else if (s == "sql") {
        format = SQL;
    } else if (s == "csv") {
        format = CSV;
    } else {
        return false;
    }
    return true;
}

static std::string test_time_now() {
    time_t t = time(NULL);
    struct tm tm_buf;
#ifdef _WIN32
    if (gmtime_s(&tm_buf, &t) != 0) {
        return "";
    }
#else
    if (gmtime_r(&t, &tm_buf) == nullptr) {
        return "";
    }
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%FT%TZ", &tm_buf) == 0) {
        return "";
    }
    return buf;
}

// Test result structure for SQL output
struct test_result {
    std::string test_time;
    std::string build_commit;
    std::string backend_name;
    std::string op_name;
    std::string op_params;
    std::string test_mode;
    bool        supported;
    bool        passed;
    std::string error_message;
    double      time_us;
    double      flops;
    double      bandwidth_gb_s;
    size_t      memory_kb;
    int         n_runs;
    std::string device_description;
    std::string backend_reg_name;

    test_result() {
        // Initialize with default values
        time_us        = 0.0;
        flops          = 0.0;
        bandwidth_gb_s = 0.0;
        memory_kb      = 0;
        n_runs         = 0;
        supported      = false;
        passed         = false;

        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    test_result(const std::string & backend_name, const std::string & op_name, const std::string & op_params,
                const std::string & test_mode, bool supported, bool passed, const std::string & error_message = "",
                double time_us = 0.0, double flops = 0.0, double bandwidth_gb_s = 0.0, size_t memory_kb = 0,
                int n_runs = 0, const std::string & device_description = "", const std::string & backend_reg_name = "") :
        backend_name(backend_name),
        op_name(op_name),
        op_params(op_params),
        test_mode(test_mode),
        supported(supported),
        passed(passed),
        error_message(error_message),
        time_us(time_us),
        flops(flops),
        bandwidth_gb_s(bandwidth_gb_s),
        memory_kb(memory_kb),
        n_runs(n_runs),
        device_description(device_description),
        backend_reg_name(backend_reg_name) {
        test_time = test_time_now();

        // Set build info
        build_commit = ggml_commit();
    }

    static const std::vector<std::string> & get_fields() {
        static const std::vector<std::string> fields = {
            "test_time", "build_commit",  "backend_name", "op_name", "op_params",      "test_mode", "supported",
            "passed",    "error_message", "time_us",      "flops",   "bandwidth_gb_s", "memory_kb", "n_runs",
            "device_description", "backend_reg_name"
        };
        return fields;
    }

    enum field_type { STRING, BOOL, INT, FLOAT };

    static field_type get_field_type(const std::string & field) {
        if (field == "supported" || field == "passed") {
            return BOOL;
        }
        if (field == "memory_kb" || field == "n_runs") {
            return INT;
        }
        if (field == "time_us" || field == "flops" || field == "bandwidth_gb_s") {
            return FLOAT;
        }
        return STRING;
    }

    std::vector<std::string> get_values() const {
        return { test_time,
                 build_commit,
                 backend_name,
                 op_name,
                 op_params,
                 test_mode,
                 std::to_string(supported),
                 std::to_string(passed),
                 error_message,
                 std::to_string(time_us),
                 std::to_string(flops),
                 std::to_string(bandwidth_gb_s),
                 std::to_string(memory_kb),
                 std::to_string(n_runs),
                 device_description,
                 backend_reg_name };
    }
};

// Printer classes for different output formats
enum class test_status_t { NOT_SUPPORTED, OK, FAIL, SKIPPED };

struct test_operation_info {
    std::string   op_name;
    std::string   op_params;
    std::string   backend_name;
    test_status_t status = test_status_t::OK;
    std::string   failure_reason;

    // Additional information fields that were previously in separate structs
    std::string error_component;
    std::string error_details;

    // Gradient info
    int64_t     gradient_index = -1;
    std::string gradient_param_name;
    float       gradient_value = 0.0f;

    // MAA error info
    double maa_error     = 0.0;
    double maa_threshold = 0.0;

    // Flags for different types of information
    bool has_error            = false;
    bool has_gradient_info    = false;
    bool has_maa_error        = false;
    bool is_compare_failure   = false;
    bool is_large_tensor_skip = false;

    test_operation_info() = default;

    test_operation_info(const std::string & op_name, const std::string & op_params, const std::string & backend_name,
                        test_status_t status = test_status_t::OK, const std::string & failure_reason = "") :
        op_name(op_name),
        op_params(op_params),
        backend_name(backend_name),
        status(status),
        failure_reason(failure_reason) {}

    // Set error information
    void set_error(const std::string & component, const std::string & details) {
        has_error       = true;
        error_component = component;
        error_details   = details;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set gradient information
    void set_gradient_info(int64_t index, const std::string & param_name, float value) {
        has_gradient_info   = true;
        gradient_index      = index;
        gradient_param_name = param_name;
        gradient_value      = value;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set MAA error information
    void set_maa_error(double error, double threshold) {
        has_maa_error = true;
        maa_error     = error;
        maa_threshold = threshold;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set compare failure
    void set_compare_failure() {
        is_compare_failure = true;
        if (status == test_status_t::OK) {
            status = test_status_t::FAIL;
        }
    }

    // Set large tensor skip
    void set_large_tensor_skip() { is_large_tensor_skip = true; }
};

struct test_summary_info {
    size_t tests_passed;
    size_t tests_total;
    bool   is_backend_summary = false;  // true for backend summary, false for test summary

    test_summary_info() = default;

    test_summary_info(size_t tests_passed, size_t tests_total, bool is_backend_summary = false) :
        tests_passed(tests_passed),
        tests_total(tests_total),
        is_backend_summary(is_backend_summary) {}
};

struct testing_start_info {
    size_t device_count;

    testing_start_info() = default;

    testing_start_info(size_t device_count) : device_count(device_count) {}
};

struct backend_init_info {
    size_t      device_index;
    size_t      total_devices;
    std::string device_name;
    bool        skipped = false;
    std::string skip_reason;
    std::string description;
    size_t      memory_total_mb = 0;
    size_t      memory_free_mb  = 0;
    bool        has_memory_info = false;

    backend_init_info() = default;

    backend_init_info(size_t device_index, size_t total_devices, const std::string & device_name, bool skipped = false,
                      const std::string & skip_reason = "", const std::string & description = "",
                      size_t memory_total_mb = 0, size_t memory_free_mb = 0, bool has_memory_info = false) :
        device_index(device_index),
        total_devices(total_devices),
        device_name(device_name),
        skipped(skipped),
        skip_reason(skip_reason),
        description(description),
        memory_total_mb(memory_total_mb),
        memory_free_mb(memory_free_mb),
        has_memory_info(has_memory_info) {}
};

struct backend_status_info {
    std::string   backend_name;
    test_status_t status;

    backend_status_info() = default;

    backend_status_info(const std::string & backend_name, test_status_t status) :
        backend_name(backend_name),
        status(status) {}
};

struct overall_summary_info {
    size_t backends_passed;
    size_t backends_total;
    bool   all_passed;

    overall_summary_info() = default;

    overall_summary_info(size_t backends_passed, size_t backends_total, bool all_passed) :
        backends_passed(backends_passed),
        backends_total(backends_total),
        all_passed(all_passed) {}
};

struct printer {
    virtual ~printer() {}

    FILE * fout = stdout;

    virtual void print_header() {}

    virtual void print_test_result(const test_result & result) = 0;

    virtual void print_footer() {}

    virtual void print_operation(const test_operation_info & info) { (void) info; }

    virtual void print_summary(const test_summary_info & info) { (void) info; }

    virtual void print_testing_start(const testing_start_info & info) { (void) info; }

    virtual void print_backend_init(const backend_init_info & info) { (void) info; }

    virtual void print_backend_status(const backend_status_info & info) { (void) info; }

    virtual void print_overall_summary(const overall_summary_info & info) { (void) info; }

    virtual void print_failed_tests(const std::vector<std::string> & failed_tests) { (void) failed_tests; }
};

struct console_printer : public printer {
    void print_test_result(const test_result & result) override {
        if (result.test_mode == "test") {
            print_test_console(result);
        } else if (result.test_mode == "perf") {
            print_perf_console(result);
        } else if (result.test_mode == "support") {
            print_support_console(result);
        }
        fflush(stdout);
    }

    void print_operation(const test_operation_info & info) override {
        printf("  %s(%s): ", info.op_name.c_str(), info.op_params.c_str());
        fflush(stdout);

        // Handle large tensor skip first
        if (info.is_large_tensor_skip) {
            printf("skipping large tensors for speed \n");
            fflush(stdout);
            return;
        }

        // Handle not supported status
        if (info.status == test_status_t::NOT_SUPPORTED) {
            if (!info.failure_reason.empty()) {
                printf("not supported [%s]\n", info.failure_reason.c_str());
            } else {
                printf("not supported [%s]\n", info.backend_name.c_str());
            }
            fflush(stdout);
            return;
        }

        // Handle errors and additional information
        if (info.has_error) {
            if (info.error_component == "allocation") {
                fprintf(stderr, "failed to allocate tensors [%s] ", info.backend_name.c_str());
            } else if (info.error_component == "backend") {
                fprintf(stderr, "  Failed to initialize %s backend\n", info.backend_name.c_str());
            } else {
                fprintf(stderr, "Error in %s: %s\n", info.error_component.c_str(), info.error_details.c_str());
            }
        }

        // Handle gradient info
        if (info.has_gradient_info) {
            printf("[%s] nonfinite gradient at index %" PRId64 " (%s=%f) ", info.op_name.c_str(), info.gradient_index,
                   info.gradient_param_name.c_str(), info.gradient_value);
        }

        // Handle MAA error
        if (info.has_maa_error) {
            printf("[%s] MAA = %.9f > %.9f ", info.op_name.c_str(), info.maa_error, info.maa_threshold);
        }

        // Handle compare failure
        if (info.is_compare_failure) {
            printf("compare failed ");
        }

        // Print final status
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
        fflush(stdout);
    }

    void print_summary(const test_summary_info & info) override {
        if (info.is_backend_summary) {
            printf("%zu/%zu backends passed\n", info.tests_passed, info.tests_total);
        } else {
            printf("  %zu/%zu tests passed\n", info.tests_passed, info.tests_total);
        }
    }

    void print_backend_status(const backend_status_info & info) override {
        printf("  Backend %s: ", info.backend_name.c_str());
        if (info.status == test_status_t::OK) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_testing_start(const testing_start_info & info) override {
        printf("Testing %zu devices\n\n", info.device_count);
    }

    void print_backend_init(const backend_init_info & info) override {
        printf("Backend %zu/%zu: %s\n", info.device_index + 1, info.total_devices, info.device_name.c_str());

        if (info.skipped) {
            printf("  %s\n", info.skip_reason.c_str());
            return;
        }

        if (!info.description.empty()) {
            printf("  Device description: %s\n", info.description.c_str());
        }

        if (info.has_memory_info) {
            printf("  Device memory: %zu MB (%zu MB free)\n", info.memory_total_mb, info.memory_free_mb);
        }

        printf("\n");
    }

    void print_overall_summary(const overall_summary_info & info) override {
        printf("%zu/%zu backends passed\n", info.backends_passed, info.backends_total);
        if (info.all_passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_failed_tests(const std::vector<std::string> & failed_tests) override {
        if (failed_tests.empty()) {
            return;
        }

        printf("\nFailing tests:\n");
        for (const auto & test_name : failed_tests) {
            printf("  %s\n", test_name.c_str());
        }
    }

  private:
    void print_test_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported) {
            printf("not supported [%s] ", result.backend_name.c_str());
            printf("\n");
            return;
        }

        if (result.passed) {
            printf("\033[1;32mOK\033[0m\n");
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
    }

    void print_perf_console(const test_result & result) {
        int len = printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (!result.supported) {
            printf("not supported\n");
            return;
        }

        // align while also leaving some margin for variations in parameters
        int align = 8;
        int last  = (len + align - 1) / align * align;
        if (last - len < 5) {
            last += align;
        }
        printf("%*s", last - len, "");

        printf("    %8d runs - %8.2f us/run - ", result.n_runs, result.time_us);

        if (result.flops > 0) {
            auto format_flops = [](double flops) -> std::string {
                char buf[256];
                if (flops >= 1e12) {
                    snprintf(buf, sizeof(buf), "%6.2f TFLOP", flops / 1e12);
                } else if (flops >= 1e9) {
                    snprintf(buf, sizeof(buf), "%6.2f GFLOP", flops / 1e9);
                } else if (flops >= 1e6) {
                    snprintf(buf, sizeof(buf), "%6.2f MFLOP", flops / 1e6);
                } else {
                    snprintf(buf, sizeof(buf), "%6.2f kFLOP", flops / 1e3);
                }
                return buf;
            };
            uint64_t op_flops_per_run = result.flops * result.time_us / 1e6;
            printf("%s/run - \033[1;34m%sS\033[0m", format_flops(op_flops_per_run).c_str(),
                   format_flops(result.flops).c_str());
        } else {
            printf("%8zu kB/run - \033[1;34m%7.2f GB/s\033[0m", result.memory_kb, result.bandwidth_gb_s);
        }
        printf("\n");
    }

    void print_support_console(const test_result & result) {
        printf("  %s(%s): ", result.op_name.c_str(), result.op_params.c_str());
        fflush(stdout);

        if (result.supported) {
            printf("\033[1;32mSUPPORTED\033[0m\n");
        } else {
            printf("\033[1;31mNOT SUPPORTED\033[0m\n");
        }
    }
};

struct sql_printer : public printer {
    static std::string get_sql_field_type(const std::string & field) {
        switch (test_result::get_field_type(field)) {
            case test_result::STRING:
                return "TEXT";
            case test_result::BOOL:
            case test_result::INT:
                return "INTEGER";
            case test_result::FLOAT:
                return "REAL";
            default:
                GGML_ABORT("invalid field type");
        }
    }

    void print_header() override {
        std::vector<std::string> fields = test_result::get_fields();
        fprintf(fout, "CREATE TABLE IF NOT EXISTS test_backend_ops (\n");
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "  %s %s%s\n", fields[i].c_str(), get_sql_field_type(fields[i]).c_str(),
                    i < fields.size() - 1 ? "," : "");
        }
        fprintf(fout, ");\n\n");
    }

    void print_test_result(const test_result & result) override {
        fprintf(fout, "INSERT INTO test_backend_ops (");
        std::vector<std::string> fields = test_result::get_fields();
        for (size_t i = 0; i < fields.size(); i++) {
            fprintf(fout, "%s%s", fields[i].c_str(), i < fields.size() - 1 ? ", " : "");
        }
        fprintf(fout, ") VALUES (");
        std::vector<std::string> values = result.get_values();
        for (size_t i = 0; i < values.size(); i++) {
            fprintf(fout, "'%s'%s", values[i].c_str(), i < values.size() - 1 ? ", " : "");
        }
        fprintf(fout, ");\n");
    }
};

struct csv_printer : public printer {
    void print_header() override {

        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();
        for (size_t i = 0; i < fields.size(); i++) {
            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }
            printf("\"%s\"%s", fields[i].c_str(), i < fields.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    void print_test_result(const test_result & result) override {

        std::vector<std::string> values     = result.get_values();
        std::vector<std::string> fields     = test_result::get_fields();
        std::vector<std::string> fields_csv = get_fields_csv();

        for (size_t i = 0; i < values.size(); i++) {

            if (std::find(std::begin(fields_csv), std::end(fields_csv), fields[i]) == std::end(fields_csv)) {
                continue;
            }

            // Escape quotes and wrap in quotes for CSV
            std::string escaped_value = values[i];
            size_t pos = 0;
            while ((pos = escaped_value.find("\"", pos)) != std::string::npos) {
                escaped_value.replace(pos, 1, "\"\"");
                pos += 2;
            }
            printf("\"%s\"%s", escaped_value.c_str(), i < values.size() - 1 ? "," : "");
        }
        printf("\n");
    }

    static std::vector<std::string> get_fields_csv() {
        return {
            "op_name",
            "op_params",
            "supported",
            "error_message",
            "test_mode",
            "backend_reg_name",
            "backend_name",
        };
    }

};

static std::unique_ptr<printer> create_printer(output_formats format) {
    switch (format) {
        case CONSOLE:
            return std::make_unique<console_printer>();
        case SQL:
            return std::make_unique<sql_printer>();
        case CSV:
            return std::make_unique<csv_printer>();
    }
    GGML_ABORT("invalid output format");
}

static std::mutex g_test_output_mutex;

static void print_test_result_locked(printer * output_printer, const test_result & result) {
    if (output_printer == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> guard(g_test_output_mutex);
    output_printer->print_test_result(result);
}

// Splits the -o filter into comma separated entries. Commas inside parentheses
// (i.e. inside a full test case string) are not treated as separators.
static std::vector<std::string_view> op_filter_entries(const char * op_names_filter) {
    std::vector<std::string_view> entries;
    if (op_names_filter == nullptr) {
        return entries;
    }
    std::string_view filter(op_names_filter);
    while (!filter.empty()) {
        auto comma_pos = filter.find_first_of(',');
        const auto lparen_pos = filter.find_first_of('(');
        if (lparen_pos < comma_pos) {
            const auto rparen_pos = filter.find_first_of(')');
            comma_pos = filter.find_first_of(',', rparen_pos);
        }
        entries.push_back(filter.substr(0, comma_pos));
        filter = comma_pos != std::string_view::npos ? filter.substr(comma_pos + 1) : "";
    }
    return entries;
}

// An entry from the -o filter matches an op if it is either
//   * an exact op name as given by ggml_op_desc() (e.g. "ADD"), or
//   * a regex that matches the op name (e.g. "DSV4.*")
static bool op_filter_entry_matches(std::string_view entry, std::string_view op_name) {
    if (entry == op_name) {
        return true;
    }
    // plain op names are matched exactly, anything else is treated as a regex
    if (std::regex_match(std::string(entry), std::regex("[A-Z0-9_]+"))) {
        return false;
    }
    std::regex re;
    try {
        re = std::regex(std::string(entry));
    } catch (const std::regex_error &) {
        return false;
    }
    return std::regex_search(op_name.data(), op_name.data() + op_name.size(), re);
}

struct test_case {
    virtual ~test_case() {}

    virtual std::string op_desc(ggml_tensor * t) {
        return ggml_op_desc(t);
    }

    virtual std::string vars() {
        return "";
    }

    virtual ggml_tensor * build_graph(ggml_context * ctx) = 0;
    virtual ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) {
        GGML_UNUSED(ctx_weights);
        return build_graph(ctx);
    }

    static bool is_htp_backend(ggml_backend_t backend) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        return reg && strcmp(ggml_backend_reg_name(reg), "HTP") == 0;
    }

    virtual double max_nmse_err() {
        return 1e-7;
    }

    virtual double max_nmse_err(ggml_backend_t backend) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        // See https://github.com/ggml-org/llama.cpp/pull/22976 for explanation.
        if (contains_f16 && strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
            return std::max(max_nmse_err(), 1e-6);
        }
        return max_nmse_err();
    }

    virtual double max_maa_err() {
        return 1e-4;
    }

    virtual double max_err() {
        return max_nmse_err();
    }

    virtual double max_err(ggml_backend_t backend) {
        return max_nmse_err(backend);
    }

    virtual double err(const float * a, const float * b, size_t n) {
        return nmse(a, b, n);
    }

    virtual float grad_eps() {
        return 1e-1f;
    }

    // If false, estimate gradient with 2 points, neglects 3rd order derivative and higher.
    // If true,  estimate gradient with 4 points, neglects 5th order derivative and higher.
    virtual bool grad_precise() {
        return false;
    }

    // Skip gradient checks if total number of gradients to be checked is larger than this (to speed up the tests).
    virtual int64_t grad_nmax() {
        return 10000;
    }

    // No effect if empty.
    // If not empty, skip all gradient checks where the numerical result does not match any of the values.
    // Needed for dealing with noncontinuous gradients (e.g. ReLU) where estimation using finite differences is unreliable.
    virtual std::vector<float> grad_expect() {
        return {};
    }

    virtual void initialize_tensors(ggml_context * ctx) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
        }
    }

    // re-draw data-dependent inputs between timed perf iterations
    virtual void reinit_perf_iter(ggml_context * ctx) {
        GGML_UNUSED(ctx);
    }

    virtual size_t op_size(ggml_tensor * t) {
        size_t size = ggml_nbytes(t);
        // add source tensors
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != NULL) {
                size += ggml_nbytes(t->src[i]);
            }
        }
        return size;
    }

    virtual uint64_t op_flops(ggml_tensor * t) {
        GGML_UNUSED(t);
        return 0;
    }

    virtual bool run_whole_graph() { return false; }
    // the output must be the same in each run on the same backend
    virtual bool deterministic(ggml_backend_t backend) {
        GGML_UNUSED(backend);
        return false;
    }
    virtual bool same_output(ggml_tensor * t1, ggml_tensor * t2) {
        std::vector<uint8_t> t1_data(ggml_nbytes(t1));
        std::vector<uint8_t> t2_data(ggml_nbytes(t2));
        ggml_backend_tensor_get(t1, t1_data.data(), 0, ggml_nbytes(t1));
        ggml_backend_tensor_get(t2, t2_data.data(), 0, ggml_nbytes(t2));
        return t1_data == t2_data;
    }
    virtual std::vector<ggml_tensor *> fusion_test_nodes() { return {}; }
    virtual bool use_weight_context() { return false; }

    ggml_cgraph * gf = nullptr;
    ggml_cgraph * gb = nullptr;

    static const int sentinel_size = 1024;

    test_mode mode;

    std::vector<ggml_tensor *> sentinels;

    std::string current_op_name;
    bool contains_f16 = false;

    // Used by the WebGPU backend to relax error thresholds on ops on f16 tensors
    void check_for_f16_tensor(ggml_context * ctx) {
        contains_f16 = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F16) {
                contains_f16 = true;
                break;
            }
        }
    }

    void add_sentinel(ggml_context * ctx) {
        if (mode == MODE_PERF || mode == MODE_GRAD || mode == MODE_SUPPORT) {
            return;
        }
        ggml_tensor * sentinel = ::ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sentinel_size);
        ggml_format_name(sentinel, "sent_%zu", sentinels.size());
        sentinels.push_back(sentinel);
    }

    // hijack ggml_new_tensor to add sentinels after each tensor to check for overflows in the backend

    ggml_tensor * ggml_new_tensor(ggml_context * ctx, ggml_type type, int n_dims, const int64_t * ne) {
        ggml_tensor * t = ::ggml_new_tensor(ctx, type, n_dims, ne);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_1d(ggml_context * ctx, ggml_type type, int64_t ne0) {
        ggml_tensor * t = ::ggml_new_tensor_1d(ctx, type, ne0);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_2d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ::ggml_new_tensor_2d(ctx, type, ne0, ne1);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_3d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ::ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        add_sentinel(ctx);
        return t;
    }

    ggml_tensor * ggml_new_tensor_4d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        ggml_tensor * t = ::ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        add_sentinel(ctx);
        return t;
    }

    // Checks an op against the test filter, which is a comma separated list of OP names, regexes, or specific variations
    bool matches_filter(ggml_tensor * op, const char * op_names_filter) {
        if (op_names_filter == nullptr) {
            return true;
        }
        const auto op_name = op_desc(op);
        const auto op_full_name = op_name + "(" + vars() + ")";
        for (const auto & entry : op_filter_entries(op_names_filter)) {
            if (entry.find_first_of('(') != std::string_view::npos) {
                // a full test case string, matched exactly
                if (entry == op_full_name) {
                    return true;
                }
            } else if (op_filter_entry_matches(entry, op_name)) {
                return true;
            }
        }
        return false;
    }

    test_status_t eval(ggml_backend_t backend1,
                       ggml_backend_t backend2,
                       const char *   op_names_filter,
                       printer *      output_printer) {
        mode = MODE_TEST;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        gf = ggml_new_graph(ctx.get());

        // pre-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_tensor * out = build_graph(ctx.get(), ctx_weights.get());
        current_op_name   = op_desc(out);
        check_for_f16_tensor(ctx.get());

        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return test_status_t::SKIPPED;
        }

        // check if the backends support the ops
        bool supported = true;
        std::string unsupported_str;
        for (ggml_backend_t backend : {backend1, backend2}) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (!ggml_backend_supports_op(backend, t)) {
                    supported = false;
                    if (unsupported_str.empty()) {
                        unsupported_str = std::string(ggml_backend_name(backend));
                    } else {
                        unsupported_str += ", " + std::string(ggml_backend_name(backend));
                    }
                }
            }
        }

        if (!supported) {
            test_result result(unsupported_str, current_op_name, vars(), "test",
                             false, false, "not supported");

            print_test_result_locked(output_printer, result);

            return test_status_t::NOT_SUPPORTED;
        }

        // post-graph sentinel
        add_sentinel(ctx.get());
        if (ctx_weights) {
            add_sentinel(ctx_weights.get());
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend1));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors [%s] ", ggml_backend_name(backend1));
                return test_status_t::FAIL;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend1));

        if (buf == NULL) {
            printf("failed to allocate tensors [%s] ", ggml_backend_name(backend1));
            return test_status_t::FAIL;
        }

        // build graph
        ggml_build_forward_expand(gf, out);

        // add sentinels as graph nodes so that they are checked in the callback
        for (ggml_tensor * sentinel : sentinels) {
            ggml_graph_add_node(gf, sentinel);
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }

        // compare
        struct callback_userdata {
            bool   ok;
            test_case * tc;
            ggml_backend_t backend1;
            ggml_backend_t backend2;
        };

        callback_userdata ud {
            true,
            this,
            backend1,
            backend2,
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const char * bn1 = ggml_backend_name(ud->backend1);
            const char * bn2 = ggml_backend_name(ud->backend2);

            if (t1->op == GGML_OP_NONE) {
                // sentinels must be unchanged
                std::vector<uint8_t> t1_data(ggml_nbytes(t1));
                std::vector<uint8_t> t2_data(ggml_nbytes(t2));
                ggml_backend_tensor_get(t1, t1_data.data(), 0, ggml_nbytes(t1));
                ggml_backend_tensor_get(t2, t2_data.data(), 0, ggml_nbytes(t2));

                if (memcmp(t1_data.data(), t2_data.data(), ggml_nbytes(t1)) != 0) {
                    printf("sentinel mismatch: %s ", t1->name);
                    ud->ok = false;
                    return true;
                }
            }

            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);

            for (size_t i = 0; i < f1.size(); i++) {
                // check for nans
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at index %zu (%s=%f %s=%f) ", ggml_op_desc(t1), i, bn1, f1[i], bn2, f2[i]);
                    ud->ok = false;
                    return true;
                }
                // check for infs: both must be inf of the same sign, or both must be finite
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (isinf_or_max(f1[i]) && isinf_or_max(f2[i])) {
                        if (std::signbit(f1[i]) != std::signbit(f2[i])) {
                            printf("[%s] inf sign mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                            ud->ok = false;
                            return true;
                        }
                    } else {
                        printf("[%s] inf mismatch: %s=%f %s=%f ", ggml_op_desc(t1), bn1, f1[i], bn2, f2[i]);
                        ud->ok = false;
                        return true;
                    }
                }
            }

            double err = ud->tc->err(f1.data(), f2.data(), f1.size());
            if (err > ud->tc->max_err(ud->backend1)) {
                printf("[%s] ERR = %.9f > %.9f ", ggml_op_desc(t1), err, ud->tc->max_err(ud->backend1));
                //for (int i = 0; i < (int) f1.size(); i++) {
                //    printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                //}
                //printf("\n");
                //exit(1);
                ud->ok = false;
            }
            return true;

            GGML_UNUSED(index);
        };

        std::vector<ggml_tensor *> fused_nodes_to_verify = fusion_test_nodes();
        if (fused_nodes_to_verify.size() == 0 && run_whole_graph()) {
            fused_nodes_to_verify.push_back(out);
        }
        const bool cmp_ok = ggml_backend_compare_graph_backend(backend1, backend2, gf, callback, &ud,
                                                               run_whole_graph() ? fused_nodes_to_verify.data() : nullptr,
                                                               fused_nodes_to_verify.size());

        // compare backend1 with itself: a second copy of the graph must give the same bytes
        if (deterministic(backend1)) {
            auto callback_same = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
                callback_userdata * ud = (callback_userdata *) user_data;
                if (!ud->tc->same_output(t1, t2)) {
                    printf("[%s] not deterministic ", ggml_op_desc(t1));
                    ud->ok = false;
                }
                return true;

                GGML_UNUSED(index);
            };

            for (int i = 0; i < 4 && ud.ok; i++) {
                ggml_backend_compare_graph_backend(backend1, backend1, gf, callback_same, &ud, &out, 1);
            }
        }

        // Create test result
        bool        test_passed = ud.ok && cmp_ok;
        std::string error_msg   = test_passed ? "" : (!cmp_ok ? "compare failed" : "test failed");
        test_result result(ggml_backend_name(backend1), current_op_name, vars(), "test", supported, test_passed,
                           error_msg);

        print_test_result_locked(output_printer, result);

        return test_passed ? test_status_t::OK : test_status_t::FAIL;
    }

    bool eval_perf(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_PERF;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        const bool use_weights = use_weight_context();

        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(use_weights ? ggml_init(params) : nullptr);
        GGML_ASSERT(!use_weights || ctx_weights);

        ggml_tensor * out             = build_graph(ctx.get(), ctx_weights.get());
        current_op_name               = op_desc(out);
        if (!matches_filter(out, op_names_filter)) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            return true;
        }

        if (!ggml_backend_supports_op(backend, out)) {
            // Create test result for unsupported performance test
            test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", false, false,
                               "not supported");

            output_printer->print_test_result(result);

            return true;
        }

        ggml_backend_buffer_ptr buf_weights(nullptr);
        if (ctx_weights) {
            buf_weights.reset(ggml_backend_alloc_ctx_tensors(ctx_weights.get(), backend));
            if (buf_weights == NULL) {
                printf("failed to allocate weight tensors\n");
                return false;
            }
            ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr

        if (buf == NULL) {
            printf("failed to allocate tensors\n");
            return false;
        }

        // randomize tensors
        initialize_tensors(ctx.get());
        if (ctx_weights) {
            initialize_tensors(ctx_weights.get());
        }

        // build graph
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);
        ggml_build_forward_expand(gf, out);

        // warmup run
        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        // determine number of runs
        int n_runs;
        bool is_cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (op_flops(out) > 0) {
            // based on flops
            const uint64_t GFLOP = 1000 * 1000 * 1000;
            const uint64_t target_flops_cpu =   8ULL * GFLOP;
            const uint64_t target_flops_gpu = 100ULL * GFLOP;
            uint64_t target_flops = is_cpu ? target_flops_cpu : target_flops_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_flops / op_flops(out)) + 1;
        } else {
            // based on memory size
            const size_t GB = 1ULL << 30;
            const size_t target_size_cpu =  8 * GB;
            const size_t target_size_gpu = 32 * GB;
            size_t target_size = is_cpu ? target_size_cpu : target_size_gpu;
            n_runs = (int)std::min<int64_t>(ggml_graph_size(gf) - ggml_graph_n_nodes(gf), target_size / op_size(out)) + 1;
        }

        // duplicate the op
        for (int i = 1; i < n_runs; i++) {
            ggml_graph_add_node(gf, out);
        }

        // calculate memory
        size_t mem = n_runs * op_size(out);
        auto tensor_op_size = [](ggml_tensor * t) {
            size_t size = ggml_nbytes(t);
            // add source tensors
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (t->src[i] != NULL) {
                    size += ggml_nbytes(t->src[i]);
                }
            }
            return size;
        };
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            if (ggml_is_view_op(ggml_graph_node(gf, i)->op) || ggml_graph_node(gf, i) == out) {
                continue;
            }
            mem += tensor_op_size(ggml_graph_node(gf, i));
        }

        // run
        int64_t total_time_us = 0;
        int64_t total_mem = 0;
        int total_runs = 0;
        do {
            int64_t start_time = ggml_time_us();
            ggml_status status = ggml_backend_graph_compute(backend, gf);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                return false;
            }
            int64_t end_time = ggml_time_us();

            total_time_us += end_time - start_time;
            total_mem += mem;
            total_runs += n_runs;

            // re-draw any data-dependent inputs (expert ids) outside the timed region
            reinit_perf_iter(ctx.get());
        } while (total_time_us < 1000*1000); // run for at least 1 second

        // Create test result
        double avg_time_us      = (double) total_time_us / total_runs;
        double calculated_flops = (op_flops(out) > 0) ? (op_flops(out) * total_runs) / (total_time_us / 1e6) : 0.0;
        double calculated_bandwidth =
            (op_flops(out) == 0) ? total_mem / (total_time_us / 1e6) / 1024.0 / 1024.0 / 1024.0 : 0.0;
        size_t calculated_memory_kb = op_size(out) / 1024;

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "perf", true, true, "", avg_time_us,
                           calculated_flops, calculated_bandwidth, calculated_memory_kb, total_runs);

        if (output_printer) {
            output_printer->print_test_result(result);
        }

        return true;
    }

    bool eval_support(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_SUPPORT;

        static const size_t graph_nodes = 8192;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(graph_nodes, false),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), graph_nodes, false);

        ggml_tensor * out = build_graph(ctx.get());
        current_op_name   = op_desc(out);

        if (!matches_filter(out, op_names_filter)) {
            return true;
        }

        bool supported = ggml_backend_supports_op(backend, out);

        std::string device_desc = ggml_backend_dev_description(ggml_backend_get_device(backend));
        std::string backend_reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));

        test_result result(ggml_backend_name(backend), current_op_name, vars(), "support", supported, supported,
                           supported ? "yes" : "no", 0.0, 0.0, 0.0, 0, 0, device_desc, backend_reg_name);

        output_printer->print_test_result(result);

        return true;
    }

    bool eval_grad(ggml_backend_t backend, const char * op_names_filter, printer * output_printer) {
        mode = MODE_GRAD;
        const std::vector<float> expect = grad_expect();

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + 2*ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params)); // smart ptr
        GGML_ASSERT(ctx);

        gf = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);
        gb = ggml_new_graph_custom(ctx.get(), GGML_DEFAULT_GRAPH_SIZE, true);

        ggml_tensor * out = build_graph(ctx.get());

        if (!matches_filter(out, op_names_filter) || out->op == GGML_OP_OPT_STEP_ADAMW) {
            return true;
        }

        if (out->type != GGML_TYPE_F32) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED,
                                                                out->name + std::string("->type != FP32")));
            return true;
        }

        // Print operation info first
        output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend)));

        // check if the backend supports the ops
        bool        supported  = true;
        bool        any_params = false;
        std::string failure_reason;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                supported      = false;
                failure_reason = ggml_backend_name(backend);
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM)) {
                any_params = true;
                if (t->type != GGML_TYPE_F32) {
                    supported      = false;
                    failure_reason = std::string(t->name) + "->type != FP32";
                    break;
                }
            }
        }
        if (!any_params) {
            supported      = false;
            failure_reason = op_desc(out);
        }

        if (!supported) {
            output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                test_status_t::NOT_SUPPORTED, failure_reason));
            return true;
        }

        int64_t ngrads = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->flags & GGML_TENSOR_FLAG_PARAM) {
                ngrads += ggml_nelements(t);
            }
        }
        if (ngrads > grad_nmax()) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_large_tensor_skip();
            output_printer->print_operation(info);
            return true;
        }


        if (!ggml_is_scalar(out)) {
            out = ggml_sum(ctx.get(), out);
            ggml_set_name(out, "sum_of_out");
        }
        ggml_set_loss(out);

        ggml_build_forward_expand(gf, out);
        ggml_graph_cpy(gf, gb);
        ggml_build_backward_expand(ctx.get(), gb, nullptr);
        if (expect.size() != 1 || expect[0] != 0.0f) {
            GGML_ASSERT(ggml_graph_n_nodes(gb) > ggml_graph_n_nodes(gf));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
                GGML_ASSERT(!(t->flags & GGML_TENSOR_FLAG_PARAM) || ggml_graph_get_grad(gb, t)->op != GGML_OP_NONE);
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != NULL; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    ggml_backend_name(backend)));
                supported = false;
                break;
            }
            if ((t->flags & GGML_TENSOR_FLAG_PARAM) && t->type != GGML_TYPE_F32) {
                output_printer->print_operation(test_operation_info(op_desc(out), vars(), ggml_backend_name(backend),
                                                                    test_status_t::NOT_SUPPORTED,
                                                                    std::string(t->name) + "->type != FP32"));
                supported = false;
                break;
            }
        }
        if (!supported) {
            return true;
        }

        // allocate
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)); // smart ptr
        if (buf == NULL) {
            test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
            info.set_error("allocation", "");
            output_printer->print_operation(info);
            return false;
        }

        initialize_tensors(ctx.get()); // Randomizes all tensors (including gradients).
        ggml_graph_reset(gb);    // Sets gradients to 1 if loss, 0 otherwise.

        ggml_status status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }
        status = ggml_backend_graph_compute(backend, gb);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
            return false;
        }

        bool ok = true;
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (!(t->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }

            const char * bn = ggml_backend_name(backend);
            const int64_t ne = ggml_nelements(t);

            std::vector<float> ga;
            struct ggml_tensor * grad = ggml_graph_get_grad(gb, t);
            if (grad) {
                ga = tensor_to_float(grad);
            } else {
                ga.resize(ne); // default value is 0.0f
            }

            for (int64_t i = 0; i < ne; ++i) { // gradient algebraic
                // check for nans
                if (!std::isfinite(ga[i])) {
                    test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                    info.set_gradient_info(i, bn, ga[i]);
                    output_printer->print_operation(info);
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }

            std::vector<float> gn(ne); // gradient numeric
            GGML_ASSERT(ga.size() == gn.size());

            std::vector<float> x0 = tensor_to_float(t); // original t data
            GGML_ASSERT(ggml_is_scalar(out));
            GGML_ASSERT(out->type == GGML_TYPE_F32);

            const float eps = grad_eps();
            for (int64_t i = 0; i < ne; ++i) {
                const float xiu  = x0[i] + 1.0f*eps; // x, index i, up
                const float xiuh = x0[i] + 0.5f*eps; // x, index i, up half
                const float xidh = x0[i] - 0.5f*eps; // x, index i, down half
                const float xid  = x0[i] - 1.0f*eps; // x, index i, down

                float fu, fuh, fdh, fd; // output values for xiu, xiuh, xid, xidh

                ggml_backend_tensor_set(t, &xiu, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fu, 0, ggml_nbytes(out));

                ggml_backend_tensor_set(t, &xid, i*sizeof(float), sizeof(float));
                status = ggml_backend_graph_compute(backend, gf);
                if (status != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                    return false;
                }
                ggml_backend_tensor_get(out, &fd, 0, ggml_nbytes(out));

                if (grad_precise()) {
                    ggml_backend_tensor_set(t, &xiuh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fuh, 0, ggml_nbytes(out));

                    ggml_backend_tensor_set(t, &xidh, i*sizeof(float), sizeof(float));
                    status = ggml_backend_graph_compute(backend, gf);
                    if (status != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "%s: ggml_backend_graph_compute failed. status=%s \n", __func__, ggml_status_to_string(status));
                        return false;
                    }
                    ggml_backend_tensor_get(out, &fdh, 0, ggml_nbytes(out));

                    gn[i] = (8.0*(double)fuh + (double)fd - (8.0*(double)fdh + (double)fu)) / (6.0*(double)eps);
                } else {
                    gn[i] = (fu - fd) / (2.0f*eps);
                }

                ggml_backend_tensor_set(t, x0.data(), 0, ggml_nbytes(t));
            }

            const double err = mean_abs_asymm(gn.data(), ga.data(), gn.size(), expect);
            if (err > max_maa_err()) {
                test_operation_info info(op_desc(out), vars(), ggml_backend_name(backend));
                info.set_maa_error(err, max_maa_err());
                output_printer->print_operation(info);
                ok = false;
                break;
            }
            if (!ok) {
                break;
            }
        }

        // Create final test result
        test_operation_info final_info(op_desc(out), vars(), ggml_backend_name(backend));
        if (!ok) {
            final_info.set_compare_failure();
        }
        final_info.status = ok ? test_status_t::OK : test_status_t::FAIL;
        output_printer->print_operation(final_info);

        if (ok) {
            return true;
        }

        return false;
    }
};


// ####################################
// ## Section 2: GGML Op Definitions ##
// ####################################


// The following is an example showing the bare minimum for creating a test for a GGML op.

// GGML_OP_EXAMPLE
struct test_example : public test_case {
    // Always define these 2 or variants thereof:
    const ggml_type type; // The type of the input tensors.
    const std::array<int64_t, 4> ne; // The shape of the input tensors.
    // For some ops it's necessary to define multiple types or shapes for the inputs.
    // Or they may need additional parameters.

    // Put all parameters needed to fully define the test into one of the VARS_TO_STR macros.
    // In most cases these are just the properties of the struct that you defined above.
    // This is needed for info prints.
    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    // Define a constructor for the struct.
    // In most cases it will be sufficient to have the same arguments as the struct has properties
    // and just use initializer lists.
    test_example(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    // Define how a simple GGML compute graph can be constructed for the new GGML op.
    ggml_tensor * build_graph(ggml_context * ctx) override {
        // Step 1: create input tensors that don't depend on any other tensors:
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a"); // Setting names is optional but it's useful for debugging.

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        // Step 2: use the op that you want to test in the GGML compute graph.
        ggml_tensor * out = ggml_add(ctx, a, b); // For this example we're just doing a simple addition.
        ggml_set_name(out, "out");

        // Step 3: return the output tensor.
        return out;
    }
    // In order to also check the gradients for your op, add calls like ggml_set_param(a)
    // immediately after you create the tensors.
    // This is optional and only makes sense if a backward pass has actually been implemented for the new op.
};


// GGML_OP_UNARY
struct test_unary : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    bool inplace;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, v, inplace);
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Metal computes f32 gelu_quick in f32, so an fp16 table in the CPU reference (NMSE about 5e-8) fails this
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (op == GGML_UNARY_OP_GELU_QUICK && type == GGML_TYPE_F32 && strcmp(ggml_backend_reg_name(reg), "MTL") == 0) {
            return 1e-10;
        }
        return test_case::max_nmse_err(backend);
    }

    test_unary(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0,
            bool inplace = false)
        : op(op), type(type), ne_a(ne_a), v(v), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool grad_supported = !inplace && (op == GGML_UNARY_OP_ABS || op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_NEG ||
            op == GGML_UNARY_OP_STEP || op == GGML_UNARY_OP_RELU || op == GGML_UNARY_OP_SILU ||
            op == GGML_UNARY_OP_EXPM1 || op == GGML_UNARY_OP_SOFTPLUS || op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_TANH);

        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a;
            ne[0] *= 3;
            ne[1] *= 2;
            ne[2] *= 5;
            ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (grad_supported) {
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = inplace ? ggml_unary_inplace(ctx, a, op) : ggml_unary(ctx, a, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        float min = -150.f;
        float max =  150.f;

        // Keep FP16 exp/expm1 inputs in-range so all backends stay finite instead of
        // disagreeing on whether overflow saturates to max-F16 or produces +inf.
        if (type == GGML_TYPE_F16 && (op == GGML_UNARY_OP_EXP || op == GGML_UNARY_OP_EXPM1)) {
            min = -10.f;
            max =  10.f;
        }

        // saturated inputs give zero analytic and numeric gradients, which the grad check cannot compare
        if (mode == MODE_GRAD && (op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_TANH)) {
            min = -2.f;
            max =  2.f;
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, min, max);
        }
    }

    float grad_eps() override {
        if (op == GGML_UNARY_OP_TANH) {
            return 0.15f;
        }
        return op == GGML_UNARY_OP_SIGMOID ? 0.25f : 15.0f;
    }

    bool grad_precise() override {
        return op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_TANH;
    }

    // f32 rounding of a large summed loss exceeds the tolerance, so only the small cases are grad checked
    int64_t grad_nmax() override {
        return (op == GGML_UNARY_OP_SIGMOID || op == GGML_UNARY_OP_TANH) ? 64 : test_case::grad_nmax();
    }

    std::vector<float> grad_expect() override {
        if (op == GGML_UNARY_OP_ABS) {
            return {-1.0f, 1.0f};
        }
        if (op == GGML_UNARY_OP_SGN || op == GGML_UNARY_OP_STEP) {
            return {0.0f};
        }
        if (op == GGML_UNARY_OP_RELU) {
            return {0.0f, 1.0f};
        }
        return {};
    }

};

struct test_unary_softplus_neg : public test_unary {
    test_unary_softplus_neg() : test_unary(GGML_UNARY_OP_SOFTPLUS) {}

    std::string vars() override {
        return test_unary::vars() + ",neg";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -16.6f, -16.0f);
        }
    }
};

struct test_unary_elu_small : public test_unary {
    const float min;
    test_unary_elu_small(float min) : test_unary(GGML_UNARY_OP_ELU), min(min) {}

    std::string vars() override {
        return test_unary::vars() + "," + VAR_TO_STR(min);
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, min, 0.0f);
        }
    }
};

// GGML_OP_GLU
struct test_glu : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    bool swapped;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, v, swapped);
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Metal computes f32 geglu_quick in f32, so an fp16 table in the CPU reference (NMSE about 5e-8) fails this
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (op == GGML_GLU_OP_GEGLU_QUICK && type == GGML_TYPE_F32 && strcmp(ggml_backend_reg_name(reg), "MTL") == 0) {
            return 1e-10;
        }
        return test_case::max_nmse_err(backend);
    }

    test_glu(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0,
            bool swapped = false)
        : op(op), type(type), ne_a(ne_a), v(v), swapped(swapped) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_glu(ctx, a, op, swapped);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_glu_split : public test_case {
    const ggml_glu_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR3(type, ne_a, v) + ",split";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // Metal computes f32 geglu_quick in f32, so an fp16 table in the CPU reference (NMSE about 5e-8) fails this
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (op == GGML_GLU_OP_GEGLU_QUICK && type == GGML_TYPE_F32 && strcmp(ggml_backend_reg_name(reg), "MTL") == 0) {
            return 1e-10;
        }
        return test_case::max_nmse_err(backend);
    }

    test_glu_split(ggml_glu_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
            int v = 0)
        : op(op), type(type), ne_a(ne_a), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_glu_split(ctx, a, b, op);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

struct test_swiglu_oai : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    float alpha;
    float limit;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, v, alpha, limit);
    }

    test_swiglu_oai(ggml_type type = GGML_TYPE_F32,
                    std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
                    int v = 0,
                    float alpha = 1.702f,
                    float limit = 7.0f)
        : type(type), ne_a(ne_a), v(v), alpha(alpha), limit(limit) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(a, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_swiglu_oai(ctx, a, b, alpha, limit);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check for NaNs in GELU
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }

    double max_nmse_err() override {
        // F16 epsilon ~ 9.7e-4: relax tolerance vs the F32 default to absorb the
        // natural roundoff drift from the exp()/clamp() chain computed in F16.
        return type == GGML_TYPE_F16 ? 5e-6 : 1e-7;
    }
};

struct test_swiglu_clamp : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int v; // view (1 : non-contiguous a)
    float limit;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, v, limit);
    }

    test_swiglu_clamp(ggml_type type = GGML_TYPE_F32,
                      std::array<int64_t, 4> ne_a = {128, 2, 2, 2},
                      int v = 0,
                      float limit = 7.0f)
        : type(type), ne_a(ne_a), v(v), limit(limit) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        ggml_tensor * b;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");

            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");

            b = ggml_view_4d(ctx, b, ne_a[0], ne_a[1], ne_a[2], ne_a[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(a);
            ggml_set_name(a, "a");

            b = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_param(b);
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_swiglu_clamp(ctx, a, b, limit);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }

    double max_nmse_err() override {
        // F16 epsilon ~ 9.7e-4: relax tolerance vs the F32 default to absorb the
        // natural roundoff drift from the sigmoid()/clamp() chain computed in F16.
        return type == GGML_TYPE_F16 ? 5e-6 : 1e-7;
    }
};

// GGML_OP_GET_ROWS
struct test_get_rows : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int be1; // batch size
    const int be2; // batch size
    const bool v; // view src1
    const bool vs0; // view src0
    const int offset_cols; // // column offset of the view src0

    std::string vars() override {
        return VARS_TO_STR9(type, n, m, r, be1, be2, v, vs0, offset_cols);
    }

    test_get_rows(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int be1 = 1, int be2 = 1, bool v = false, bool vs0 = false, int offset_cols = 0)
        : type(type), n(n), m(m), r(r), be1(be1), be2(be2), v(v), vs0(vs0), offset_cols(offset_cols) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in;
        if (vs0) {
            const int offset_rows = 3;
            const int padded_m = m + offset_rows;
            const int padded_n = n + offset_cols;
            ggml_tensor * in_padded = ggml_new_tensor_4d(ctx, type, padded_n, padded_m, be1, be2);
            ggml_set_name(in_padded, "in_padded");
            in = ggml_view_4d(ctx, in_padded, n, m, be1, be2,
                              in_padded->nb[1], in_padded->nb[2], in_padded->nb[3],
                            offset_cols * in_padded->nb[0] + offset_rows * in_padded->nb[1]);
            ggml_set_name(in, "in_view");
        } else {
            in = ggml_new_tensor_4d(ctx, type, n, m, be1, be2);
            ggml_set_name(in, "in");
        }

        ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, v ? r + 1 : r, be1, be2);
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_3d(ctx, rows, r/2, be1, be2, rows->nb[1], rows->nb[2], rows->nb[0]);
            ggml_set_name(rows, "view_of_rows");
        }

        const bool grad_supported = !vs0 && ggml_is_matrix(in) && ggml_is_vector(rows);
        if (grad_supported) {
            ggml_set_param(in);
            // rows is a constant input -> no gradients
        }

        ggml_tensor * out = ggml_get_rows(ctx, in, rows);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // rows
                std::vector<int> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

};

// GGML_OP_GET_ROWS on a weight also used by GGML_OP_MUL_MAT (tied embeddings)
// that the preceding mul_mat may have put in the SYCL reorder layout. The
// mul_mat runs first, so a backend that changes the weight layout in place
// must still return the right rows from get_rows.
struct test_get_rows_after_mul_mat : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get

    std::string vars() override {
        return VARS_TO_STR4(type, n, m, r);
    }

    test_get_rows_after_mul_mat(ggml_type type = GGML_TYPE_Q8_0, int n = 256, int m = 16, int r = 4)
        : type(type), n(n), m(m), r(r) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, n, m);
        ggml_set_name(w, "w");

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
        ggml_set_name(x, "x");

        ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, r);
        ggml_set_name(rows, "rows");

        ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
        ggml_set_name(mm, "mm");

        ggml_tensor * gr = ggml_get_rows(ctx, w, rows);
        ggml_set_name(gr, "gr");

        // repeat(mm) is the first source, so mul_mat is computed before get_rows
        ggml_tensor * out = ggml_add(ctx, ggml_repeat(ctx, mm, gr), gr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                std::vector<int> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// The persistent SYCL weight reorder installs on the first small-batch mul_mat; a
// later >8-column mul_mat on the same weight goes through the fused-dequant GEMM /
// conversion routes, which must decode the reordered layout (regression test for the
// #29107 crash: the plain fused-dequant GEMM decoded standard layout unconditionally).
struct test_mul_mat_reorder_then_big_batch : public test_case {
    const ggml_type type;
    const int n; // cols of the big batch
    const int m; // rows

    std::string vars() override {
        return VARS_TO_STR3(type, n, m);
    }

    test_mul_mat_reorder_then_big_batch(ggml_type type = GGML_TYPE_IQ3_S, int n = 64, int m = 64)
        : type(type), n(n), m(m) {}

    double max_nmse_err() override {
        return 5e-4; // same as test_mul_mat
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, 1*256, m);
        ggml_set_name(w, "w");

        ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, 1);
        ggml_set_name(x1, "x1");

        ggml_tensor * x2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1*256, n);
        ggml_set_name(x2, "x2");

        ggml_tensor * mm1 = ggml_mul_mat(ctx, w, x1);
        ggml_set_name(mm1, "mm1");

        ggml_tensor * mm2 = ggml_mul_mat(ctx, w, x2);
        ggml_set_name(mm2, "mm2");

        // mm1 is the first source of the final ADD, so the reorder-installing
        // small-batch mul_mat is computed before the big-batch one
        return ggml_add(ctx, ggml_repeat(ctx, mm1, mm2), mm2);
    }
};

// GGML_OP_GET_ROWS_BACK
struct test_get_rows_back : public test_case {
    const ggml_type type;
    const int n; // cols
    const int m; // rows
    const int r; // rows to get
    const int b; // batch size
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR6(type, n, m, r, b, v);
    }

    test_get_rows_back(ggml_type type = GGML_TYPE_F32, int n = 10, int m = 5, int r = 3, int b = 1, bool v = false)
        : type(type), n(n), m(m), r(r), b(b), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * in_forward = ggml_new_tensor_3d(ctx, type, n, m, b);
        ggml_set_name(in_forward, "in_forward");

        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, b);
        ggml_set_name(rows, "rows");
        if (v) {
            rows = ggml_view_2d(ctx, rows, r/2, b, rows->nb[1], 0);
            ggml_set_name(rows, "view_of_rows");
        }

        ggml_tensor * grad = ggml_new_tensor_3d(ctx, type, n, r, b);
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_get_rows_back(ctx, grad, rows, in_forward);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                // rows
                std::vector<int> data(r*b);
                for (int i = 0; i < r*b; i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(t, data.data(), 0, r * b * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static void init_set_rows_row_ids(ggml_tensor * t, int num_rows) {
    std::random_device rd;
    std::default_random_engine rng(rd());
    for (int i2 = 0; i2 < t->ne[2]; i2++) {
        for (int i1 = 0; i1 < t->ne[1]; i1++) {
            // generate a shuffled subset of row indices
            std::vector<int64_t> data(num_rows);
            for (int i = 0; i < num_rows; i++) {
                data[i] = i;
            }
            std::shuffle(data.begin(), data.end(), rng);
            data.resize(t->ne[0]);

            const size_t offs = i1*t->nb[1] + i2*t->nb[2];
            if (t->type == GGML_TYPE_I32) {
                // TODO: Make a template or something
                std::vector<int32_t> data_i32(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data_i32[i] = static_cast<int32_t>(data[i]);
                }
                ggml_backend_tensor_set(t, data_i32.data(), offs, t->ne[0]*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(t, data.data(), offs, t->ne[0]*sizeof(int64_t));
            }
        }
    }
}

// GGML_OP_SET_ROWS
struct test_set_rows : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne;
    const std::array<int, 2> nr23; // broadcast only dims 2 and 3
    const int r; // rows to set
    const bool v; // view (non-contiguous src1)

    std::string vars() override {
        return VARS_TO_STR7(type_src, type_dst, type_idx, ne, nr23, r, v);
    }

    test_set_rows(ggml_type type_src,
            ggml_type type_dst,
            ggml_type type_idx,
            std::array<int64_t, 4> ne,
            std::array<int, 2> nr23,
            int r, bool v = false)
        : type_src(type_src), type_dst(type_dst), type_idx(type_idx), ne(ne), nr23(nr23), r(r), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type_dst, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(dst, "dst");

        ggml_tensor * src = ggml_new_tensor_4d(ctx, type_src, ne[0], r,     ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_name(src, "src");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, r, ne[2], ne[3]);
        ggml_set_name(row_idxs, "row_idxs");

        if (v) {
            src      = ggml_view_4d(ctx, src, ne[0], r/2, ne[2]*nr23[0], ne[3]*nr23[1], src->nb[1], src->nb[2], src->nb[3], 0);
            row_idxs = ggml_view_3d(ctx, row_idxs, r/2, ne[2], ne[3], row_idxs->nb[1], row_idxs->nb[2], 0);
            ggml_set_name(row_idxs, "view_of_rows");
        }

        ggml_tensor * out = ggml_set_rows(ctx, dst, src, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) {
                init_set_rows_row_ids(t, ne[1]);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type_dst == GGML_TYPE_Q2_0 || type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 ||
            type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-1,1], so it'll be
            // roughly (2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25 times the number of elements.
            double err_estimate = 1.0f/8.0f;
            if (type_src == GGML_TYPE_F16 && type_dst == GGML_TYPE_Q2_0) {
                err_estimate *= 4.0f;
            }
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            if (type_src == GGML_TYPE_F16) {
                err_estimate *= 16.0f;
            }
            if (type_src == GGML_TYPE_BF16) {
                // BF16 values have 8 significant bits, so many of them land exactly on a rounding tie,
                // and backends break ties differently (e.g. the CPU q8_0 rounds half to even, CUDA half away from zero).
                // Allow 1 in 32 values to be off by one instead of one value in total.
                return err_estimate / (0.25f*32.0f);
            }
            err_estimate /= 0.25f*float(ne[0] * r * ne[2]*nr23[0] * ne[3]*nr23[1]);
            return err_estimate;
        }
        return 1e-7;
    }

    // See dicussion here: https://github.com/ggml-org/llama.cpp/pull/23760#issuecomment-4566312209
    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (type_dst == GGML_TYPE_Q8_0) {
            if (strcmp(ggml_backend_reg_name(reg), "WebGPU") == 0) {
                return std::max(test_case::max_nmse_err(backend), 2e-7);
            }
            if (strcmp(ggml_backend_reg_name(reg), "HTP") == 0) {
                return std::max(test_case::max_nmse_err(backend), 5e-6);
            }
        }
        return test_case::max_nmse_err(backend);
    }
};

// GGML_OP_ROPE + GGML_OP_VIEW + GGML_OP_SET_ROWS
struct test_rope_set_rows : public test_case {
    const ggml_type type;
    const ggml_type type_idx;
    const std::array<int64_t, 4> ne_a;
    int mode;
    const int n_dims;
    const bool yarn;
    const bool truncate;
    const ggml_type type_a; // type of the rope input
    const int n_ctx{512};

    std::string vars() override {
        std::string s = VARS_TO_STR7(type, type_idx, ne_a, mode, n_dims, yarn, truncate);
        if (type_a != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_a);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ROPE_SET_ROWS";
    }

    double max_nmse_err() override {
        if (type_a != GGML_TYPE_BF16) {
            return 1e-7;
        }
        // into F16 the reference rounds the BF16 rope result to BF16 first, the fused rope + set_rows does not
        // otherwise the limit of a BF16 test_rope: the angle error n_ctx*FLT_EPSILON can flip a BF16 rounding
        return type == GGML_TYPE_F16 ? 1e-5 : n_ctx * FLT_EPSILON / 128.0;
    }

    bool run_whole_graph() override { return true; }

    test_rope_set_rows(ggml_type type,
            ggml_type type_idx,
            std::array<int64_t, 4> ne_a,
            int mode,
            int n_dims = 128, bool yarn = false, bool truncate = true,
            ggml_type type_a = GGML_TYPE_F32)
        : type(type), type_idx(type_idx), ne_a(ne_a), mode(mode), n_dims(n_dims), yarn(yarn), truncate(truncate), type_a(type_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, ne_a[0], ne_a[1], ne_a[2], 1);
        ggml_set_name(a, "a");

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        const float fs = yarn ? 1.0f/256 : 1.4245f;
        const float ef = yarn ? 1.0f : 0.7465f;
        const float af = yarn ? 1.0f : 1.4245f;
        const int n_ctx_orig = yarn ? 4096 : 0;
        const float freq_base = yarn ? 1000000.0f : 10000.0f;
        const float beta_fast = yarn ? 32.0f : 1.0f;
        ggml_tensor * freq = nullptr;

        ggml_tensor * rope = nullptr;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                rope = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        } else if (yarn) {
            rope = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
        } else {
            rope = ggml_rope(ctx, a, pos, n_dims, mode);
        }
        ggml_rope_set_truncate(rope, truncate);

        ggml_tensor * view = ggml_view_2d(ctx, rope, ne_a[0] * ne_a[1], ne_a[2], rope->nb[2], 0);

        ggml_tensor * dst = ggml_new_tensor_4d(ctx, type, ne_a[0] * ne_a[1], ne_a[2] * ne_a[3], 1, 1);
        ggml_set_name(dst, "dst");

        ggml_tensor * row_idxs = ggml_new_tensor_3d(ctx, type_idx, ne_a[2], 1, 1);
        ggml_set_name(row_idxs, "row_idxs");

        ggml_tensor * out = ggml_set_rows(ctx, dst, view, row_idxs);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "row_idxs") == 0) {
                if (ggml_is_view_op(t->op)) {
                    continue;
                }
                init_set_rows_row_ids(t, ne_a[2]);
            } else if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = yarn ? 4096 + i * 67 : rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }
};

// GGML_OP_RMS_NORM with optional GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW and GGML_OP_SET_ROWS
struct test_rms_norm_mul_rope : public test_case {
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool mul;
    const bool rope;
    const bool set_rows;
    const bool broadcast; // multiply by a 1D [ne0] weight, as model norm weights are
    const ggml_type set_rows_type;
    int mode;
    const bool yarn;
    const bool truncate;
    const ggml_type type; // type of a, the weights are F32
    const int n_rot;
    const std::string layout;
    const ggml_op reused_op; // reuse RMS_NORM as the weight or MUL as the frequency factors
    const ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast
    const bool ff; // rope freq factors

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ROPE";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR12(ne, eps, multi_add, mul, rope, set_rows, broadcast, mode, set_rows_type, yarn, truncate, layout);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        if (n_rot > 0) {
            s += "," + VAR_TO_STR(n_rot);
        }
        if (reused_op != GGML_OP_NONE) {
            s += ",reuse=" + std::string(ggml_op_name(reused_op));
        }
        if (type_cast != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_cast);
        }
        if (ff) {
            s += "," + VAR_TO_STR(ff);
        }
        return s;
    }

    test_rms_norm_mul_rope(std::array<int64_t, 4> ne, float eps = 1e-6f, bool multi_add = false,
                           bool set_rows = false, bool broadcast = false, int mode = GGML_ROPE_TYPE_NORMAL,
                           bool mul = true, bool rope = true, ggml_type set_rows_type = GGML_TYPE_F16,
                           bool yarn = false, bool truncate = true, ggml_type type = GGML_TYPE_F32,
                           int n_rot = 0, const std::string & layout = "contiguous", ggml_op reused_op = GGML_OP_NONE,
                           ggml_type type_cast = GGML_TYPE_COUNT, bool ff = false)
        : ne(ne), eps(eps), multi_add(multi_add), mul(mul), rope(rope), set_rows(set_rows), broadcast(broadcast),
          set_rows_type(set_rows_type), mode(mode), yarn(yarn), truncate(truncate), type(type), n_rot(n_rot), layout(layout), reused_op(reused_op),
          type_cast(type_cast), ff(ff) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (layout == "unaligned") {
            const size_t row_size = ggml_row_size(type, ne[0]);
            ggml_tensor * base = ggml_new_tensor_1d(ctx, type, ne[0] * ne[1] * ne[2] * ne[3] + 1);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             row_size, row_size * ne[1], row_size * ne[1] * ne[2], ggml_type_size(type));
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
        }

        ggml_tensor * b = nullptr;
        ggml_tensor * c = nullptr;
        ggml_tensor * w = nullptr;

        if (multi_add || (mul && !broadcast)) {
            b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (multi_add) {
            c = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], 1);
        }
        if (mul && reused_op != GGML_OP_RMS_NORM) {
            if (layout == "unaligned") {
                ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] + 2);
                w = ggml_view_1d(ctx, base, ne[0], 2 * sizeof(float));
            } else if (layout == "transposed_weight") {
                ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, ne[0]);
                w = ggml_transpose(ctx, ggml_view_2d(ctx, base, 1, ne[0], base->nb[1], 0));
            } else {
                w = broadcast ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]) : b;
            }
            // Keep weight views outside the RMS_NORM + MUL fusion pattern.
            if (gf && ggml_is_view_op(w->op)) {
                ggml_build_forward_expand(gf, w);
            }
        }

        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }

        a = ggml_rms_norm(ctx, a, eps);

        if (mul) {
            a = ggml_mul(ctx, a, reused_op == GGML_OP_RMS_NORM ? a : w);
        }

        if (rope) {
            const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
            const bool unaligned_rope = layout == "unaligned_rope";
            const int64_t n_pos = ne[2] * (is_mrope ? 4 : 1);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos + unaligned_rope);
            const int n_ctx_orig = yarn ? 4096 : 0;
            const float freq_base = yarn ? 1000000.0f : 10000.0f;
            const float freq_scale = yarn ? 1.0f/256 : 1.0f;
            const float ext_factor = yarn ? 1.0f : 0.0f;

            const int n_dims = n_rot > 0 ? n_rot : (int) ne[0];
            ggml_tensor * freq = reused_op == GGML_OP_MUL ? a : nullptr;
            if (ff) {
                freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
                ggml_set_name(freq, "freq_factors");
            }
            if (unaligned_rope) {
                pos = ggml_view_1d(ctx, pos, n_pos, sizeof(int32_t));
                // The CPU reference builds its frequency cache for the full head.
                ggml_tensor * freq_base_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0] / 2 + 2);
                ggml_set_name(freq_base_tensor, "freq_factors");
                freq = ggml_view_1d(ctx, freq_base_tensor, ne[0] / 2, 2 * sizeof(float));
                ggml_set_name(freq, "freq_factors");
                // Keep the views outside the fusion pattern.
                if (gf) {
                    ggml_build_forward_expand(gf, pos);
                    ggml_build_forward_expand(gf, freq);
                }
            }

            if (is_mrope) {
                const int pairs = n_dims / 2;
                int sections[4] = {
                    n_rot > 0 ? pairs - 2 * (pairs / 3) : n_dims / 3,
                    n_rot > 0 ? pairs / 3               : n_dims / 3,
                    n_rot > 0 ? pairs / 3               : n_dims / 3,
                    0
                };
                a = ggml_rope_multi(ctx, a, pos, freq, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else if (yarn || freq) {
                a = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else {
                a = ggml_rope(ctx, a, pos, n_dims, mode);
            }
            ggml_rope_set_truncate(a, truncate);
        }

        if (type_cast != GGML_TYPE_COUNT) {
            a = ggml_cast(ctx, a, type_cast);
        }

        if (set_rows) {
            ggml_tensor * view = ggml_view_2d(ctx, a, ne[0] * ne[1], ne[2], a->nb[2], 0);

            ggml_tensor * dst = ggml_new_tensor_2d(ctx, set_rows_type, ne[0] * ne[1], ne[2] * 2);
            ggml_set_name(dst, "dst");

            ggml_tensor * row_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ne[2]);
            ggml_set_name(row_idxs, "row_idxs");

            a = ggml_set_rows(ctx, dst, view, row_idxs);
        }

        ggml_set_name(a, "out");
        return a;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                init_set_rows_row_ids(t, ne[2] * 2);
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = yarn ? 127 + i * 67 : rand() % 512;
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "freq_factors") == 0 || reused_op == GGML_OP_MUL) {
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double max_nmse_err() override {
        if (type == GGML_TYPE_BF16) {
            // the fused kernel rounds to BF16 once, the CPU rounds after each op
            return 1e-4;
        }
        if (ne[0] == 8192) {
            return 5e-6;
        }
        // large positions amplify the difference between the GPU and CPU trig functions
        if (ne[2] > 8192) {
            return 1e-5;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_ARGMAX
struct test_argmax : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool neg_inf;
    const bool non_cont;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, neg_inf, non_cont);
    }

    test_argmax(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 100, 1, 1},
            bool neg_inf = false,
            bool non_cont = false)
        : type(type), ne(ne), neg_inf(neg_inf), non_cont(non_cont) {}

    bool run_whole_graph() override { return neg_inf; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = non_cont
            ? ggml_new_tensor_2d(ctx, type, ne[0]*2, ne[1])
            : ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        if (non_cont) {
            a = ggml_view_2d(ctx, a, ne[0], ne[1], a->nb[1], 0);
            ggml_set_name(a, "view_of_a");
        }

        ggml_tensor * out = ggml_argmax(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src != NULL || t->op != GGML_OP_NONE) {
                continue;
            }
            if (neg_inf && strcmp(t->name, "a") == 0) {
                std::vector<float> data(ggml_nelements(t), -INFINITY);
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    double err(const float * a, const float * b, size_t n) override {
        if (neg_inf) {
            for (size_t i = 0; i < n; i++) {
                if (a[i] < 0.0f || a[i] >= (float) ne[0] || b[i] < 0.0f || b[i] >= (float) ne[0]) {
                    return INFINITY;
                }
            }
            return 0.0;
        }
        return test_case::err(a, b, n);
    }

    double max_nmse_err() override {
        return 0.0;
    }
};

// GGML_OP_COUNT_EQUAL
struct test_count_equal : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool same_src;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, same_src);
    }

    test_count_equal(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {4, 500, 1, 1}, bool same_src = false)
        : type(type), ne(ne), same_src(same_src) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * a_argmax = ggml_argmax(ctx, a);
        ggml_set_name(a_argmax, "a_argmax");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * b_argmax = ggml_argmax(ctx, b);
        ggml_set_name(b_argmax, "b_argmax");

        ggml_tensor * out = ggml_count_equal(ctx, a_argmax, same_src ? a_argmax : b_argmax);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        return 0.0;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_REPEAT
struct test_repeat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, nr);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int, 4> nr = {2, 2, 2, 2})
        : type(type), ne(ne), nr(nr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * target = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(target, "target");

        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        ggml_tensor * out = ggml_repeat(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_REPEAT_BACK
struct test_repeat_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    const bool v; // whether src is a noncontiguous view

    std::string vars() override {
        return VARS_TO_STR4(type, ne, nr, v);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 2;
    }

    test_repeat_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {8, 6, 4, 2},
            std::array<int, 4> nr = {2, 2, 2, 2},
            bool v = false)
        : type(type), ne(ne), nr(nr), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(src, "src");

        if (v) {
            GGML_ASSERT(ne[0] % 2 == 0);
            GGML_ASSERT(ne[1] % 2 == 0);
            GGML_ASSERT(ne[2] % 2 == 0);
            GGML_ASSERT(ne[3] % 2 == 0);
            GGML_ASSERT(nr[0] % 2 == 0 || nr[0] == 1);
            GGML_ASSERT(nr[1] % 2 == 0 || nr[1] == 1);
            GGML_ASSERT(nr[2] % 2 == 0 || nr[2] == 1);
            GGML_ASSERT(nr[3] % 2 == 0 || nr[3] == 1);

            const int64_t ne00 = nr[0] == 1 ? src->ne[0] : src->ne[0] / 2;
            const int64_t ne01 = nr[1] == 1 ? src->ne[1] : src->ne[1] / 2;
            const int64_t ne02 = nr[2] == 1 ? src->ne[2] : src->ne[2] / 2;
            const int64_t ne03 = nr[3] == 1 ? src->ne[3] : src->ne[3] / 2;

            src = ggml_view_4d(ctx, src, ne00, ne01, ne02, ne03, src->nb[1], src->nb[2], src->nb[3], 0);
        }

        ggml_tensor * target = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(target, "target");

        ggml_tensor * out = ggml_repeat_back(ctx, src, target);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_DUP
struct test_dup : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_dup(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 20, 1},
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_use_permute) {
            src = ggml_permute(ctx, src, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(src, "src_permuted");
        }

        ggml_tensor * out = ggml_dup(ctx, src);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SET
struct test_set : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne;
    const int dim;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR5(type_src, type_dst, ne, dim, inplace);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_set(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {6, 5, 4, 3}, int dim = 1, bool inplace = false)
        : type_src(type_src), type_dst(type_dst), ne(ne), dim(dim), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        auto ne_dst = ne;
        for (int i = 0; i < dim; ++i) {
            ne_dst[i] *= 2;
        }
        ggml_tensor * dst = ggml_new_tensor(ctx, type_dst, 4, ne_dst.data());
        ggml_set_param(dst);
        ggml_set_name(dst, "dst");

        size_t offset = 0;
        for (int i = 0; i < dim; ++i) {
            offset += ((ne_dst[i] - ne[i])/2)*dst->nb[i];
        }
        ggml_tensor * out;
        if (inplace) {
            out = ggml_set_inplace(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        } else {
            out = ggml_set(ctx, dst, src,
                    // The backward pass requires setting a contiguous region:
                    src->nb[1], src->nb[2], src->nb[3], offset);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CPY
struct test_cpy : public test_case {
    const ggml_type type_src;
    const ggml_type type_dst;
    const std::array<int64_t, 4> ne_src;
    const std::array<int64_t, 4> ne_dst;
    const std::array<int64_t, 4> permute_src;
    const std::array<int64_t, 4> permute_dst;
    const std::array<int64_t, 4> dst_alloc; // if set, dst is a view into a larger buffer (strided)
    bool _src_use_permute;
    bool _dst_use_permute;
    bool _src_transpose;
    bool _use_dst_shape;
    bool _use_dst_alloc;

    std::string vars() override {
        if (_use_dst_alloc) {
            return VARS_TO_STR8(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose, dst_alloc);
        }
        if (_use_dst_shape) {
            return VARS_TO_STR7(type_src, type_dst, ne_src, ne_dst, permute_src, permute_dst, _src_transpose);
        }
        return VARS_TO_STR6(type_src, type_dst, ne_src, permute_src, permute_dst, _src_transpose);
    }

    int64_t total_elements() const {
        return ne_src[0] * ne_src[1] * ne_src[2] * ne_src[3];
    }

    double max_nmse_err() override {
        if (type_src == type_dst) {
            return 0.0;
        }
        if (type_dst == GGML_TYPE_Q4_0 || type_dst == GGML_TYPE_Q4_1 || type_dst == GGML_TYPE_IQ4_NL ||
            type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1 || type_dst == GGML_TYPE_Q8_0) {
            // estimate what the max nmse error would be if one quantized value is
            // off by one. The test values are distributed in [-150,150], so it'll be
            // roughly (150*2.0 / 2^bits)^2, divided by the mean square value of the reference,
            // which is roughly 0.25*150^2 times the number of elements.
            double err_estimate = 1.0f/8.0f * 150.0f;
            if (type_dst == GGML_TYPE_IQ4_NL) {
                // iq4_nl values are a bit more spread out
                err_estimate *= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q5_0 || type_dst == GGML_TYPE_Q5_1) {
                err_estimate /= 2.0f;
            }
            if (type_dst == GGML_TYPE_Q8_0) {
                err_estimate /= 8.0f;
            }
            err_estimate *= err_estimate;
            err_estimate /= (150.0f*150.0f*0.25f)*float(total_elements());
            return err_estimate;
        }
        return 1e-6;
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]);
    }

    test_cpy(ggml_type type_src = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_src = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_dst = {-1, -1, -1, -1},
            std::array<int64_t, 4> permute_src = {0, 0, 0, 0},
            std::array<int64_t, 4> permute_dst = {0, 0, 0, 0},
            bool transpose_src = false,
            std::array<int64_t, 4> dst_alloc = {0, 0, 0, 0})
        : type_src(type_src), type_dst(type_dst), ne_src(ne_src), ne_dst(ne_dst), permute_src(permute_src), permute_dst(permute_dst),
          dst_alloc(dst_alloc),
          _src_use_permute(permute_src[0] + permute_src[1] + permute_src[2] + permute_src[3] > 0),
          _dst_use_permute(permute_dst[0] + permute_dst[1] + permute_dst[2] + permute_dst[3] > 0),
          _src_transpose(transpose_src),
          _use_dst_shape(ne_dst[0] >= 0 && ne_dst[1] >= 0 && ne_dst[2] >= 0 && ne_dst[3] >= 0),
          _use_dst_alloc(dst_alloc[0] > 0){}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type_src, 4, ne_src.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        if (_src_use_permute) {
            src = ggml_permute(ctx, src, permute_src[0], permute_src[1], permute_src[2], permute_src[3]);
            ggml_set_name(src, "src_permuted");
        }

        if (_src_transpose) {
            src = ggml_transpose(ctx, src);
            ggml_set_name(src, "src_transposed");
        }

        std::array<int64_t, 4> dst_ne = _use_dst_shape ? ne_dst : std::array<int64_t, 4>{src->ne[0], src->ne[1], src->ne[2], src->ne[3]};
        ggml_tensor * dst;

        if (_use_dst_alloc) {
            // view a sub-block of a larger buffer -> strided dst
            ggml_tensor * dst_buf = ggml_new_tensor(ctx, type_dst, 4, dst_alloc.data());
            ggml_set_name(dst_buf, "dst_buf");
            dst = ggml_view_4d(ctx, dst_buf, dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3],
                dst_buf->nb[1], dst_buf->nb[2], dst_buf->nb[3], 0);
            ggml_set_name(dst, "dst_view");
        } else {
            dst = ggml_new_tensor(ctx, type_dst, 4, dst_ne.data());
            ggml_set_name(dst, "dst");

            if (_dst_use_permute) {
                dst = ggml_permute(ctx, dst, permute_dst[0], permute_dst[1], permute_dst[2], permute_dst[3]);
                ggml_set_name(dst, "dst_permuted");
            }
        }

        ggml_tensor * out = ggml_cpy(ctx, src, dst);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // test extended range of values to check if casting between f32 and i32 is consistent
            init_tensor_uniform(t, -150.f, 150.f);
        }
    }
};

// GGML_OP_CONT
// permute = {0, 0, 0, 0} means no permutation: the source is transposed (or
// view-sliced). A non-identity permute applies ggml_permute before ggml_cont.
struct test_cont : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    bool use_view_slice;
    const std::array<int64_t, 4> permute;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, use_view_slice, permute);
    }

    test_cont(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 1},
            bool use_view_slice = false,
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), use_view_slice(use_view_slice), permute(permute) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * src = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(src);
        ggml_set_name(src, "src");

        const bool permuted = permute[0] != 0 || permute[1] != 0 || permute[2] != 0 || permute[3] != 0;

        ggml_tensor * dst;
        if (permuted) {
            dst = ggml_permute(ctx, src, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(dst, "src_permuted");
        } else if (use_view_slice) {
            dst = ggml_view_4d(ctx, src, src->ne[0], 1, src->ne[2], src->ne[3],
                src->nb[1], src->nb[2], src->nb[3], src->nb[0] * (src->ne[1] - 1));
            ggml_set_name(dst, "src_view_slice");
        } else {
            dst = ggml_transpose(ctx, src);
            ggml_set_name(dst, "src_transposed");
        }

        ggml_tensor * out = ggml_cont(ctx, dst);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD
// GGML_OP_SUB
// GGML_OP_MUL
// GGML_OP_DIV
struct test_bin_bcast : public test_case {
    using op_t = ggml_tensor * (*) (ggml_context *, ggml_tensor *, ggml_tensor *);
    op_t op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int, 4> nr;
    int nf; // number of fused ops, nf == 1 -> single op (no fusion)
    bool perm1; // permute src1?
    bool src_overlap; // src0 and src1 are overlapping views of the same buffer
    const ggml_type type_b; // type of src1, GGML_TYPE_COUNT -> same as src0
    bool weights;
    const ggml_type type_dst; // GGML_TYPE_COUNT -> op default

    bool run_whole_graph() override { return nf > 1; }

    std::string vars() override {
        std::string s = VARS_TO_STR6(type, ne, nr, nf, perm1, src_overlap);
        if (type_b != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_b);
        }
        if (weights) {
            s += ",weights=1";
        }
        if (type_dst != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) * 3;
    }

    test_bin_bcast(op_t op, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 1, 1},
            std::array<int, 4> nr = {1, 2, 1, 1},
            int nf = 1,
            bool perm1 = false, bool src_overlap = false,
            ggml_type type_b = GGML_TYPE_COUNT, bool weights = false,
            ggml_type type_dst = GGML_TYPE_COUNT)
        : op(op), type(type), ne(ne), nr(nr), nf(nf), perm1(perm1), src_overlap(src_overlap), type_b(type_b), weights(weights), type_dst(type_dst) {}

    bool use_weight_context() override {
        return weights;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        GGML_ASSERT(nf <= 16);

        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0]*nr[0], ne[1]*nr[1], ne[2]*nr[2], ne[3]*nr[3]);
        ggml_set_name(a, "a");

        const ggml_type tb = type_b == GGML_TYPE_COUNT ? type : type_b;
        ggml_context * ctx_b = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_b);

        ggml_tensor * b[16];
        for (int i = 0; i < nf; ++i) {
            if (perm1) {
                const int p[4] = { 1, 2, 0, 3 }; // hardcoded for now

                b[i] = ggml_new_tensor_4d(ctx_b, tb, ne[p[0]], ne[p[1]], ne[p[2]], ne[p[3]]);
                b[i] = ggml_permute(ctx_b, b[i], p[0], p[1], p[2], p[3]);
            } else if (src_overlap) {
                b[i] = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], (ne[3] / 3) * a->nb[3]);
            } else {
                b[i] = ggml_new_tensor(ctx_b, tb, 4, ne.data());
            }
            ggml_set_name(b[i], (std::string("b") + std::to_string(i)).c_str());
        }

        // The backward pass supports broadcasting only for GGML_ADD:
        const bool grad_supported = op == ggml_add && type_dst == GGML_TYPE_COUNT && ggml_are_same_shape(a, b[0]) && nf == 1 && !perm1;
        if (grad_supported) {
            ggml_set_param(a);
            ggml_set_param(b[0]);
        }

        ggml_tensor *out;

        if (src_overlap) {
            out = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], 2 * (ne[3] / 3), a->nb[1], a->nb[2], a->nb[3], 0);
        } else {
            out = a;
        }

        for (int i = 0; i < nf; ++i) {
            out = type_dst == GGML_TYPE_COUNT ? op(ctx, out, b[i]) : ggml_add_cast(ctx, out, b[i], type_dst);
        }

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (op == ggml_mul || op == ggml_div) {
                // MUL and DIV have numerical issues around zero:
                init_tensor_uniform(t, 0.9f, 1.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    float grad_eps() override {
        return 0.1f * (op == ggml_mul ? ne[0]*ne[1]*ne[2]*ne[3] : 1);
    }

    bool grad_precise() override {
        return op == ggml_div;
    }

    double max_nmse_err() override {
        if (op == ggml_add && nf > 1) {
            // Fused ADDs can keep FP32 intermediates while the CPU rounds each ADD to FP16/BF16.
            if (type == GGML_TYPE_F16) {
                return 1e-6;
            }
            if (type == GGML_TYPE_BF16) {
                return 1e-4;
            }
        }
        return test_case::max_nmse_err();
    }

    double max_maa_err() override {
        return op == ggml_add ? 1e-4 : 1e-3;
    }
};

// set some ids to -1, so that MUL_MAT_ID and ADD_ID skip those slots
// every 4th row skips all of its slots, the other rows skip only some of them
static void mask_skipped_ids(std::vector<int32_t> & ids, int64_t row) {
    for (size_t i = 0; i < ids.size(); i++) {
        if (row % 4 == 1 || (row + (int64_t) i) % 3 == 0) {
            ids[i] = -1;
        }
    }
}

// GGML_OP_ADD_ID
struct test_add_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t n_embd;
    const int64_t n_experts;
    const int64_t n_experts_used;
    const int64_t n_token;
    const bool skip; // set some ids to a negative value

    std::string vars() override {
        return VARS_TO_STR7(type_a, type_b, n_embd, n_experts, n_experts_used, n_token, skip);
    }

    size_t op_size(ggml_tensor * t) override {
        return ggml_nbytes(t) + ggml_nbytes(t->src[0]) + ggml_nbytes(t->src[2]);
    }

    test_add_id(ggml_type type_a = GGML_TYPE_F32,
            ggml_type type_b = GGML_TYPE_F32,
            int64_t n_embd = 128,
            int64_t n_experts = 16,
            int64_t n_experts_used = 8,
            int64_t n_token = 10,
            bool skip = false)
        : type_a(type_a), type_b(type_b), n_embd(n_embd),
          n_experts(n_experts), n_experts_used(n_experts_used), n_token(n_token), skip(skip) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, n_embd, n_experts_used, n_token);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, type_b, n_embd, n_experts);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_token);
        if (n_experts_used != n_experts) {
            ids = ggml_view_2d(ctx, ids, n_experts_used, n_token, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * out = ggml_add_id(ctx, a, b, ids);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                std::random_device rd;
                std::default_random_engine rng(rd());
                // ids
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i % n_experts;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    if (skip) {
                        mask_skipped_ids(data, r);
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SCALE
struct test_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float scale;
    float bias;
    bool inplace;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR6(type, ne, scale, bias, inplace, v);
    }

    test_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float scale = 2.0f,
            float bias = 0.0f,
            bool inplace = false,
            int v = 0)
        : type(type), ne(ne), scale(scale), bias(bias), inplace(inplace), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto ne_a = ne;
        if (v & 1) {
            ne_a[0] *= 3;
            ne_a[1] *= 2;
            ne_a[2] *= 5;
            ne_a[3] *= 4;
        }
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (v & 1) {
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_scale_bias_inplace(ctx, a, scale, bias);
        } else {
            out = ggml_scale_bias(ctx, a, scale, bias);
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
struct test_softcap : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float softcap;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SOFTCAP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(type, ne, softcap);
    }

    test_softcap(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 10, 10, 10},
            float softcap = 30.0f)
        : type(type), ne(ne), softcap(softcap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f / softcap)), softcap);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SILU_BACK
struct test_silu_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_silu_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_silu_back(ctx, a, grad);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SIGMOID_BACK
struct test_sigmoid_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sigmoid_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(grad, "grad");

        ggml_tensor * out = ggml_sigmoid_back(ctx, a, grad);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_NORM
struct test_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, noncontig_rows);
    }

    test_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool noncontig_rows = false)
        : type(type), ne(ne), v(v), eps(eps), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float eps;
    const bool broadcast;
    const bool                   affine;
    const bool                   bias;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override { return VARS_TO_STR6(type, ne, eps, broadcast, affine, bias); }

    test_norm_mul_add(ggml_type              type      = GGML_TYPE_F32,
                      std::array<int64_t, 4> ne        = { 128, 2, 1, 1 },
                      float                  eps       = 1e-5f,
                      bool                   broadcast = false,
                      bool                   affine    = false,
                      bool                   bias      = true) :
        type(type),
        ne(ne),
        eps(eps),
        broadcast(broadcast),
        affine(affine),
        bias(bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], ne[1] * 2, ne[2] * 2, ne[3] * 2};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        std::array<int64_t, 4> affine_dims = { ne[0], 1, 1, 1 };
        ggml_tensor *          w           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_tensor *          b           = ggml_new_tensor(ctx, type, 4, affine ? affine_dims.data() : ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_norm(ctx, a, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = bias ? ggml_add(ctx, m, b) : m;
        ggml_set_name(out, "out");
        return out;
    }
};
// GGML_OP_NORM/RMS_NORM + GGML_OP_SCALE
struct test_norm_scale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool rms;
    const float scale;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, rms, scale);
    }

    test_norm_scale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f,
            bool rms = false,
            float scale = 1.5f)
        : type(type), ne(ne), eps(eps), rms(rms), scale(scale) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return rms ? "RMS_NORM_SCALE" : "NORM_SCALE";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * n = rms ? ggml_rms_norm(ctx, a, eps) : ggml_norm(ctx, a, eps);
        ggml_tensor * out = ggml_scale(ctx, n, scale);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_RMS_NORM
struct test_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;
    const bool inplace; // whether to do the operation inplace

    std::string vars() override {
        return VARS_TO_STR5(type, ne, v, eps, inplace);
    }

    test_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f,
            bool inplace = false)
        : type(type), ne(ne), v(v), eps(eps), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_rms_norm_inplace(ctx, a, eps);
        } else {
            out = ggml_rms_norm(ctx, a, eps);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    double max_nmse_err() override {
        // the row scale can differ by a few F32 ulps between backends, so a few outputs round to the neighbouring BF16 value
        return type == GGML_TYPE_BF16 ? 1e-5 : test_case::max_nmse_err();
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_RMS_NORM_BACK
struct test_rms_norm_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, eps);
    }

    test_rms_norm_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f)
        : type(type), ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_rms_norm_back(ctx, a, b, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_RMS_NORM + GGML_OP_MUL + GGML_OP_ADD (+ GGML_OP_MUL)
struct test_rms_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;
    const bool multi_add; // test a sequence of adds feeding into rms_norm
    const bool post_mul;
    const bool alias_rms_input;
    const int  weight_broadcast;
    const ggml_type type_w;   // type of b and d, GGML_TYPE_COUNT -> same as a
    const ggml_type type_add; // type of c, GGML_TYPE_COUNT -> same as b
    const bool swap;          // the norm chain is the second operand of MUL and ADD
    const bool has_add;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RMS_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        std::string s = VARS_TO_STR8(type, ne, eps, broadcast, multi_add, post_mul, alias_rms_input, weight_broadcast);
        if (type_w != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_w);
        }
        if (type_add != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_add);
        }
        if (swap) {
            s += "," + VAR_TO_STR(swap);
        }
        if (!has_add) {
            s += "," + VAR_TO_STR(has_add);
        }
        return s;
    }

    test_rms_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false, bool multi_add = false, bool post_mul = false,
            bool alias_rms_input = false, int weight_broadcast = 0, ggml_type type_w = GGML_TYPE_COUNT,
            ggml_type type_add = GGML_TYPE_COUNT, bool swap = false, bool has_add = true)
        : type(type), ne(ne), eps(eps), broadcast(broadcast), multi_add(multi_add), post_mul(post_mul),
          alias_rms_input(alias_rms_input), weight_broadcast(weight_broadcast), type_w(type_w), type_add(type_add),
          swap(swap), has_add(has_add) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        const ggml_type tw = type_w   == GGML_TYPE_COUNT ? type : type_w;
        const ggml_type ta = type_add == GGML_TYPE_COUNT ? tw   : type_add;

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = weight_broadcast > 0 ? ggml_new_tensor_2d(ctx, tw, ne[0], weight_broadcast) : ggml_new_tensor(ctx, tw, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, ta, 4, ne.data());
        ggml_tensor * d = nullptr;

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");
        ggml_set_param(c);
        ggml_set_name(c, "c");

        // Use a, b and c early, so we don't end up with an OP_NONE between rms_norm and mul
        a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        if (post_mul) {
            d = ggml_new_tensor_1d(ctx, tw, 1);
            ggml_set_param(d);
            ggml_set_name(d, "d");
            a = ggml_add(ctx, a, d);
        }
        if (multi_add) {
            a = ggml_add(ctx, ggml_add(ctx, a, b), c);
        }
        ggml_tensor * norm = ggml_rms_norm(ctx, a, eps);
        ggml_tensor * mul  = swap ? ggml_mul(ctx, b, norm) : ggml_mul(ctx, norm, b);
        ggml_tensor * out  = !has_add ? mul : (alias_rms_input ? ggml_add_inplace(ctx, a, mul) : (swap ? ggml_add(ctx, c, mul) : ggml_add(ctx, mul, c)));
        if (post_mul) {
            out = ggml_mul(ctx, out, d);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    double max_nmse_err() override {
        // fused ops round to BF16 once, the CPU rounds after each op
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_ADD (fused residual chain)
struct test_add_add : public test_case {
    const ggml_type type;
    const ggml_type type_addend;
    const std::array<int64_t, 4> ne;
    const bool broadcast;
    const bool view; // non-contiguous a via view_4d

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, type_addend, ne, broadcast, view);
    }

    test_add_add(ggml_type type = GGML_TYPE_F32,
            ggml_type type_addend = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool broadcast = false,
            bool view = false)
        : type(type), type_addend(type_addend), ne(ne), broadcast(broadcast), view(view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0], 1, 1, 1};

        ggml_tensor * a;
        if (view) {
            std::array<int64_t, 4> parent = { ne[0] * 3, ne[1] * 2, ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, parent.data());
            ggml_set_name(a, "a_parent");
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * b = ggml_new_tensor(ctx, type_addend, 4, ne.data());
        ggml_tensor * c = ggml_new_tensor(ctx, type_addend, 4, broadcast ? broadcast_dims.data() : ne.data());

        ggml_set_name(b, "b");
        ggml_set_name(c, "c");

        ggml_tensor * out = ggml_add(ctx, ggml_add(ctx, a, b), c);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        // Fused ADDs can keep FP32 intermediates while the CPU rounds each ADD to FP16/BF16.
        if (type == GGML_TYPE_F16) {
            return 1e-6;
        }
        if (type == GGML_TYPE_BF16) {
            return 1e-4;
        }
        return test_case::max_nmse_err();
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM (fused operation)
struct test_add_rms_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    const bool broadcast;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, eps, broadcast);
    }

    test_add_rms_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            float eps = 1e-6f, bool broadcast = false)
        : type(type), ne(ne), eps(eps), broadcast(broadcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        std::array<int64_t, 4> broadcast_dims = {ne[0]*2, ne[1]*3, ne[2]*3, ne[3]*4};

        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, broadcast ? broadcast_dims.data() : ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());

        ggml_set_param(a);
        ggml_set_name(a, "a");
        ggml_set_param(b);
        ggml_set_name(b, "b");

        // ADD operation followed by RMS_NORM
        ggml_tensor * add_result = ggml_add(ctx, a, b);
        ggml_set_name(add_result, "add_result");

        ggml_tensor * out = ggml_rms_norm(ctx, add_result, eps);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_ADD + GGML_OP_RMS_NORM + GGML_OP_MUL (fused operation)
struct test_add_rms_norm_mul : public test_case {
    const std::array<int64_t, 4> ne;
    const float                  eps;

    ggml_tensor * sum = nullptr;
    ggml_tensor * out = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_RMS_NORM_MUL";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { sum, out }; }

    std::string vars() override { return VARS_TO_STR2(ne, eps); }

    test_add_rms_norm_mul(std::array<int64_t, 4> ne = { 4096, 1, 1, 1 }, float eps = 1e-6f) : ne(ne), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(w, "w");

        sum = ggml_add(ctx, a, b);
        ggml_set_name(sum, "sum");
        ggml_tensor * normed = ggml_mul(ctx, ggml_rms_norm(ctx, sum, eps), w);
        ggml_set_name(normed, "normed");

        out = ggml_add(ctx, normed, sum);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }
};

// GGML_OP_UNARY(RELU) + GGML_OP_SQR (fused operation)
struct test_relu_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "RELU_SQR";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_relu_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * r = ggml_relu(ctx, a);
        ggml_set_name(r, "relu");

        ggml_tensor * out = ggml_sqr(ctx, r);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_UNARY(GELU|SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL (fused operation).
struct test_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // operand layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return std::string(ggml_unary_op_name(op)) + "_MUL";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // the fused kernel elides the rounding of the unary result that the CPU chain
        // performs; relax the tolerance to match that drift
        switch (type) {
            case GGML_TYPE_F16:  return 5e-5;
            case GGML_TYPE_BF16: return 1e-4;
            // gelu shader uses exp form, CPU uses tanhf
            default:             return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 2, 2, 2},
            bool swap = false,
            std::string layout = "packed",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    // `ne` viewed out of a wider tensor: rows stay contiguous, but the stride exceeds the width
    ggml_tensor * padded(ggml_context * ctx, const char * name, int64_t mul0, int64_t off0) {
        std::array<int64_t, 4> ne_w = ne;
        ne_w[0] *= mul0;
        ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
        ggml_set_name(base, name);
        return ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                            base->nb[1], base->nb[2], base->nb[3], off0 * base->nb[0]);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = nullptr; // unary source
        ggml_tensor * b = nullptr; // other MUL operand

        if (layout == "packed") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_unary") {
            a = padded(ctx, "a", 3, 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "pad_other") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = padded(ctx, "b", 3, 0);
        } else if (layout == "halves") {
            // the shape the Conformer audio encoders build: one tensor split in two
            std::array<int64_t, 4> ne_w = ne;
            ne_w[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3],
                             ne[0] * base->nb[0]);
        } else if (layout == "strided_dim1") {
            // contiguous rows but a strided dim 1: not ggml_is_contiguous_1, must not fuse
            std::array<int64_t, 4> ne_w = ne;
            ne_w[1] *= 3;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_w.data());
            ggml_set_name(base, "a");
            a = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3], base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else if (layout == "bcast") {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1);
        } else if (layout == "rep_ne0") {
            // repeat on dim 0
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            std::array<int64_t, 4> ne_b = ne;
            ne_b[0] /= 4;
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
        } else if (layout == "view_mid") {
            // VIEW between UNARY and MUL
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            b = nullptr;
        } else if (layout == "gate") {
            // small gate on src1
            const std::array<int64_t, 4> ne_gate = { 1, ne[1], ne[2], ne[3] };
            a = ggml_new_tensor(ctx, type, 4, ne_gate.data());
            b = ggml_new_tensor(ctx, type, 4, ne.data());
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }
        if (a != nullptr) {
            ggml_set_name(a, "a");
        }
        if (b != nullptr) {
            ggml_set_name(b, "b");
        }

        ggml_tensor * u = ggml_unary(ctx, a, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one
        const bool second = layout == "gate" || (swap && layout != "bcast" && layout != "view_mid");
        if (layout == "view_mid") {
            std::array<int64_t, 4> ne_base = ne;
            ne_base[0] *= 2;
            ggml_tensor * base = ggml_new_tensor(ctx, type, 4, ne_base.data());
            ggml_set_name(base, "base");
            b = ggml_view_4d(ctx, base, ne[0], ne[1], ne[2], ne[3],
                             base->nb[1], base->nb[2], base->nb[3], 0);
            ggml_set_name(b, "b");
        }
        ggml_tensor * out = second ? ggml_mul(ctx, b, u) : ggml_mul(ctx, u, b);

        if (tail == "reuse") {
            // a second read of the unary result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, u);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, b);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ADD + GGML_OP_UNARY(SILU|SIGMOID|SOFTPLUS) + GGML_OP_MUL with the ADD's bias and
// the MUL's scale broadcast over dim 0: the delta-net alpha gate, softplus(alpha + dt) * a_coeff.
struct test_add_unary_mul : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool swap;          // unary result is the second MUL operand
    const std::string layout; // bias/scale layout, see build_graph()
    const std::string tail;   // extra consumer past the MUL, see build_graph()

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ADD_" + std::string(ggml_unary_op_name(op)) + "_MUL";
    }
    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        switch (type) {
            // f16 never fuses (the kernel is f32-only), so this bound is the unfused
            // chain's own f16 rounding drift, as in test_unary_mul
            case GGML_TYPE_F16: return 5e-5;
            // gelu never fuses either, and the backends' exp form drifts from the CPU's tanhf
            default:            return op == GGML_UNARY_OP_GELU ? 5e-7 : 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR5(type, ne, swap, layout, tail);
    }

    test_add_unary_mul(ggml_unary_op op,
            ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {32, 7, 1, 1},
            bool swap = false,
            std::string layout = "bcast",
            std::string tail = "")
        : op(op), type(type), ne(ne), swap(swap), layout(std::move(layout)), tail(std::move(tail)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        std::array<int64_t, 4> ne_v = { ne[0], 1, 1, 1 };
        if (layout == "bcast") {
            // one ne0 row each, broadcast over the outer dims, which is the alpha-gate form
        } else if (layout == "same_shape") {
            // no broadcast at all; fuses only while the activation is a single row
            ne_v = ne;
        } else if (layout == "rep_ne0") {
            // repeat on dim 0, which bias[col] cannot address, so this must not fuse
            ne_v[0] = ne[0] / 4;
        } else {
            GGML_ABORT("unknown layout %s", layout.c_str());
        }

        ggml_tensor * bias = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(bias, "bias");

        ggml_tensor * scale = ggml_new_tensor(ctx, type, 4, ne_v.data());
        ggml_set_name(scale, "scale");

        ggml_tensor * s = ggml_add(ctx, a, bias);
        ggml_set_name(s, "add");

        ggml_tensor * u = ggml_unary(ctx, s, op);
        ggml_set_name(u, "unary");

        // a broadcasting operand can only be the second one, so swap needs same-shape operands
        ggml_tensor * out = swap ? ggml_mul(ctx, scale, u) : ggml_mul(ctx, u, scale);

        if (tail == "reuse") {
            // a second read of the add result must block the fusion
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, s);
        } else if (tail == "consumer") {
            // fusion still applies; catches a dispatcher that skips one node too many
            ggml_set_name(out, "mul");
            out = ggml_add(ctx, out, scale);
        } else if (!tail.empty()) {
            GGML_ABORT("unknown tail %s", tail.c_str());
        }
        ggml_set_name(out, "out");

        return out;
    }
};

struct test_unary_scale_fusion : public test_case {
    const ggml_unary_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float in_scale;
    const float in_bias;
    const float out_scale;
    const float out_bias;
    const std::string mode_str;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "UNARY_SCALE_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        if (type == GGML_TYPE_F16 || (mode_str == "lower" && is_htp_backend(backend))) {
            return 5e-5;
        }
        return 1e-6;
    }

    std::string vars() override {
        std::string op_name = ggml_unary_op_name(op);
        return VARS_TO_STR8(op_name, type, ne, in_scale, in_bias, out_scale, out_bias, mode_str);
    }

    test_unary_scale_fusion(
            ggml_unary_op op,
            ggml_type type,
            std::array<int64_t, 4> ne,
            float in_scale,
            float in_bias,
            float out_scale,
            float out_bias,
            std::string mode_str = "pre_post")
        : op(op), type(type), ne(ne),
          in_scale(in_scale), in_bias(in_bias),
          out_scale(out_scale), out_bias(out_bias),
          mode_str(std::move(mode_str)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = (mode_str == "lower")
            ? ggml_new_tensor_4d(ctx, type, ne[0], 1, 1, 1)
            : ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * cur = a;
        if (mode_str == "lower") {
            ggml_tensor * b_shape = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b_shape, "b_shape");
            cur = ggml_repeat(ctx, cur, b_shape);
            ggml_set_name(cur, "rep");
        }
        if (mode_str == "pre" || mode_str == "pre_post" || mode_str == "lower" || mode_str == "glu_guard") {
            cur = (in_bias != 0.0f) ? ggml_scale_bias(ctx, cur, in_scale, in_bias) : ggml_scale(ctx, cur, in_scale);
            ggml_set_name(cur, "scale_in");
        }
        cur = ggml_unary(ctx, cur, op);
        ggml_set_name(cur, "unary");
        if (mode_str == "post" || mode_str == "pre_post" || mode_str == "lower") {
            cur = (out_bias != 0.0f) ? ggml_scale_bias(ctx, cur, out_scale, out_bias) : ggml_scale(ctx, cur, out_scale);
            ggml_set_name(cur, "scale_out");
        }
        if (mode_str == "glu_guard") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_mul(ctx, cur, b);
        } else if (mode_str == "lower") {
            ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            cur = ggml_add(ctx, cur, b);
        }
        ggml_set_name(cur, "out");
        return cur;
    }
};

// SNAKE activation fusion: y = x + sin(a*x)^2 * inv_b
// CUDA backend matches the naive 5-op chain (mul, sin, sqr, mul, add)
// and dispatches a single fused kernel.
// the situ activation of the Inkling 2 experts on the halves of a merged gate_up, as build_moe_ffn builds it
struct test_situ : public test_case {
    const std::array<int64_t, 3> ne; // n_ff, n_expert_used, n_tokens
    const float beta;
    const float lb;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SITU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(ne, beta, lb);
    }

    test_situ(std::array<int64_t, 3> ne = {1152, 8, 1}, float beta = 4.0f, float lb = 25.0f) : ne(ne), beta(beta), lb(lb) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gu = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*ne[0], ne[1], ne[2]);
        ggml_set_name(gu, "gate_up");
        gu = ggml_scale(ctx, gu, 1.0f);

        ggml_tensor * g = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], 0);
        ggml_tensor * u = ggml_view_3d(ctx, gu, ne[0], ne[1], ne[2], gu->nb[1], gu->nb[2], ne[0]*gu->nb[0]);

        ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 1.0f/beta)), beta);
        act = ggml_mul(ctx, act, ggml_sigmoid(ctx, g));
        u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f/lb)), lb);
        ggml_tensor * out = ggml_mul(ctx, act, u);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -40.0f, 40.0f);
        }
    }
};

// the row L2 clip of Inkling 2: [x*w ->] l2_norm(x, t)*t [-> *f with one f per token]
struct test_l2_clip : public test_case {
    const std::array<int64_t, 4> ne;
    const bool  with_w;
    const bool  with_f;
    const float thr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "L2_CLIP";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(ne, with_w, with_f, thr);
    }

    test_l2_clip(std::array<int64_t, 4> ne = {128, 24, 3, 1}, bool with_w = true, bool with_f = false, float thr = 22.6f)
        : ne(ne), with_w(with_w), with_f(with_f), thr(thr) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_tensor * cur = ggml_scale(ctx, a, 1.0f);
        if (with_w) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
            ggml_set_name(w, "w");
            cur = ggml_mul(ctx, cur, w);
        }
        cur = ggml_scale(ctx, ggml_l2_norm(ctx, cur, thr), thr);
        if (with_f) {
            ggml_tensor * f = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, ne[2], ne[3]);
            ggml_set_name(f, "f");
            cur = ggml_mul(ctx, cur, f);
        }
        ggml_set_name(cur, "out");
        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // rows with norms both below and above the threshold
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -4.0f, 4.0f);
        }
    }
};

// the relative-position bias of Inkling 2: w padded with zero rows, times r, minus one sink value per column
struct test_rel_bias : public test_case {
    const int64_t K;
    const int64_t n_rows;
    const int     n_pad;
    const int64_t n_head;
    const int64_t n_tokens;
    const int     n_pad_before; // zero rows before w, which the fusion does not handle
    const int     n_pad_k;      // zero columns after the K values of w, which the fusion does not handle

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "REL_BIAS";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string vars() override {
        return VARS_TO_STR7(K, n_rows, n_pad, n_head, n_tokens, n_pad_before, n_pad_k);
    }

    test_rel_bias(int64_t K = 16, int64_t n_rows = 1024, int n_pad = 1, int64_t n_head = 24, int64_t n_tokens = 1, int n_pad_before = 0, int n_pad_k = 0)
        : K(K), n_rows(n_rows), n_pad(n_pad), n_head(n_head), n_tokens(n_tokens), n_pad_before(n_pad_before), n_pad_k(n_pad_k) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_rows);
        ggml_set_name(w, "w");
        ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K + n_pad_k, n_head, n_tokens);
        ggml_set_name(r, "r");
        ggml_tensor * s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_head, n_tokens);
        ggml_set_name(s, "s");

        ggml_tensor * out = ggml_sub(ctx, ggml_mul_mat(ctx, ggml_pad_ext(ctx, w, 0, n_pad_k, n_pad_before, n_pad, 0, 0, 0, 0), r), s);
        ggml_set_name(out, "out");
        return out;
    }
};

// the causal short conv of Inkling 2 as convolve() builds it: CONCAT(past, cur^T), the state store (a CPY of the last
// columns, or SET_ROWS of the windows of n_slots rollback slots), SSM_CONV, the optional input-dependent taps of H heads,
// the residual ADD and SCALE, and an optional residual add after it. with in_place, past is read from the state cell it
// is stored to, as when the recurrent states are read in place from the cache
struct test_short_conv : public test_case {
    const int64_t C, Ts, S, H, n_slots;
    const bool    res;
    const int64_t K; // the conv width
    const bool    in_place;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SHORT_CONV";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR8(C, Ts, S, H, n_slots, res, K, in_place);
    }

    test_short_conv(int64_t C = 1024, int64_t Ts = 1, int64_t S = 1, int64_t H = 0, int64_t n_slots = 0, bool res = false, int64_t K = 4,
            bool in_place = false)
        : C(C), Ts(Ts), S(S), H(H), n_slots(n_slots), res(res), K(K), in_place(in_place) {}

    // the inputs only: the rollback windows are an overlapping view
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->view_src == NULL) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        const int64_t K1 = K - 1;
        const int64_t T  = Ts*S;

        ggml_tensor * hist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K1, C + 64, S);
        ggml_tensor * cur  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), 0.5f);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
        ggml_set_name(hist, "hist");

        ggml_tensor * dyn = nullptr;
        if (H) {
            dyn = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K*H, T), 1.0f);
            if (gf) {
                ggml_build_forward_expand(gf, dyn);
            }
        }

        const int64_t n_planes = std::max<int64_t>(1, n_slots);
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K1*(C + 64), S*n_planes);
        ggml_set_name(state, "state");
        const size_t row_size = state->nb[1];

        ggml_tensor * past = in_place ?
            ggml_view_3d(ctx, state, K1, C, S, K1*sizeof(float), row_size, 32*K1*sizeof(float)) :
            ggml_view_3d(ctx, hist, K1, C, S, hist->nb[1], hist->nb[2], 32*hist->nb[1]);

        ggml_tensor * x = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, Ts, S)), 0);

        ggml_tensor * st;
        if (n_slots == 0) {
            ggml_tensor * tail = ggml_view_3d(ctx, x, K1, C, S, x->nb[1], x->nb[2], Ts*sizeof(float));
            ggml_tensor * cell = ggml_view_2d(ctx, state, K1*C, S, row_size, 32*K1*sizeof(float));
            st = ggml_cpy(ctx, tail, cell);
        } else {
            const int64_t kw = std::min(Ts, n_slots);
            ggml_tensor * order = ggml_arange(ctx, 0.0f, (float) n_slots, 1.0f);
            order = ggml_cast(ctx, ggml_scale_bias(ctx, order, -1.0f, (float) (n_slots - 1)), GGML_TYPE_I32);
            order = ggml_view_1d(ctx, order, kw, (n_slots - kw)*sizeof(int32_t));
            ggml_tensor * windows = ggml_view_4d(ctx, x, K1, kw, C, S, sizeof(float), x->nb[1], x->nb[2], (Ts - (kw - 1))*sizeof(float));
            ggml_tensor * slots = ggml_view_4d(ctx, state, K1, n_slots, C, S, S*row_size, K1*sizeof(float), row_size, 32*K1*sizeof(float));
            st = ggml_set_rows(ctx, slots, windows, order);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, x, w), C, T);
        if (dyn) {
            ggml_tensor * d3 = ggml_reshape_3d(ctx, dyn, K, H, T);
            for (int64_t lag = 0; lag < K; ++lag) {
                ggml_tensor * tap    = ggml_view_3d(ctx, d3, 1, H, T, d3->nb[1], d3->nb[2], lag*d3->nb[0]);
                ggml_tensor * window = ggml_view_3d(ctx, x, Ts, C, S, x->nb[1], x->nb[2], (K1 - lag)*x->nb[0]);
                window = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, window)), C/H, H, T);
                out = ggml_add(ctx, out, ggml_reshape_2d(ctx, ggml_mul(ctx, window, tap), C, T));
            }
        }
        out = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f/sqrtf((float) ((H ? 2 : 1)*K + 1)));
        if (res) {
            out = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T), out);
        }
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }
};

// the depth mix of Inkling 2 as mix() builds it: states = [stack; rms_norm(cur)], softmax of the scores against Q queries,
// the weighted sum as [Q, n, T]; shared_norm: the norm of cur also has another use, so it is computed before the mix
struct test_depth_mix : public test_case {
    const int64_t n, B, Q, T;
    const bool    shared_norm;
    const int64_t cur_pad;
    const int64_t cur_off;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DEPTH_MIX";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR7(n, B, Q, T, shared_norm, cur_pad, cur_off);
    }

    test_depth_mix(int64_t n = 2304, int64_t B = 8, int64_t Q = 1, int64_t T = 1, bool shared_norm = false, int64_t cur_pad = 0,
                    int64_t cur_off = 0)
        : n(n), B(B), Q(Q), T(T), shared_norm(shared_norm), cur_pad(cur_pad), cur_off(cur_off) {}

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();
        ggml_tensor * stack = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, B, T);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n + cur_pad, T);
        ggml_tensor * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, Q);
        ggml_set_name(stack, "stack");
        ggml_set_name(cur, "cur");

        // the rows of cur are cur_pad elements apart and start cur_off elements into the row (cur_off <= cur_pad)
        ggml_tensor * cur_rows = cur_pad == 0 ? ggml_reshape_3d(ctx, cur, n, 1, T) :
            ggml_view_3d(ctx, cur, n, 1, T, cur->nb[1], cur->nb[1], cur_off * sizeof(float));

        ggml_tensor * norm = ggml_rms_norm(ctx, cur_rows, 1e-6f);
        if (shared_norm) {
            ggml_tensor * other = ggml_scale(ctx, norm, 2.0f);
            if (gf) {
                ggml_build_forward_expand(gf, other);
            }
            verify.push_back(other);
        }

        ggml_tensor * states  = ggml_concat(ctx, stack, norm, 1);
        ggml_tensor * queries = T == 1 ? query : ggml_repeat(ctx, query, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, Q, T));
        ggml_tensor * scores  = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, states, queries), nullptr, 1.0f/sqrtf((float) n), 0.0f);
        ggml_tensor * out     = ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -3.0f, 3.0f);
        }
    }
};

// the loop controller of Inkling 2 as control() builds it: one rms_norm of [cur; msg], the rank r down projection, the gain
// and forget projections and (cur - tanh(forget)*cur) + tanh(gain)*msg
struct test_loop_ctrl : public test_case {
    const int64_t n, r, T;
    const int views; // 1: msg is a copy of a column of a [4, n, T] tensor as build_layer() makes it, 2: cur is one too
    const bool in_place;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LOOP_CTRL";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return in_place; }

    std::string vars() override {
        return VARS_TO_STR5(n, r, T, views, in_place);
    }

    test_loop_ctrl(int64_t n = 2304, int64_t r = 64, int64_t T = 1, int views = 0, bool in_place = false) :
        n(n), r(r), T(T), views(views), in_place(in_place) {}

    double max_nmse_err() override {
        return 5e-3;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * x = views ? ggml_scale(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, n, T), 1.0f) : nullptr;
        auto column = [&](int j) {
            return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_3d(ctx, x, 1, n, T, x->nb[1], x->nb[2], j*x->nb[0])), n, T);
        };

        // in a model dst lands on cur because ggml-alloc reuses its buffer, which is hard to reproduce here,
        // so in_place makes SUB a view of cur instead, which ggml_can_fuse_subgraph allows only for a weight
        ggml_tensor * cur = in_place ? ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, n, T) :
            views == 2 ? column(1) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * msg = views >= 1 ? column(2) : ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T), 1.0f);
        ggml_tensor * wd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n, r);
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_tensor * wf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_set_name(cur, "cur");
        ggml_set_name(msg, "msg");

        ggml_tensor * gate = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, n, 1, T), ggml_reshape_3d(ctx, msg, n, 1, T), 1);
        gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2*n, T);
        gate = ggml_mul_mat(ctx, wd, gate);

        ggml_tensor * gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
        ggml_tensor * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));

        ggml_tensor * fc  = ggml_mul(ctx, forget, cur);
        ggml_tensor * gm  = ggml_mul(ctx, gain, msg);
        ggml_tensor * out = in_place ? ggml_add_inplace(ctx, ggml_sub_inplace(ctx, cur, fc), gm) : ggml_add(ctx, ggml_sub(ctx, cur, fc), gm);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.5f, 0.5f);
        }
    }
};

struct test_snake_fuse : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;   // [T, C, D2, D3]

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SNAKE_FUSE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        // BF16 epsilon ~ 7.8e-3, F16 epsilon ~ 9.7e-4: relax tolerance to match
        // the natural roundoff drift between the naive CPU chain and the fused
        // CUDA kernel. F32 keeps the default tight bound.
        switch (type) {
            case GGML_TYPE_BF16: return 5e-3;
            case GGML_TYPE_F16:  return 5e-5;
            default:             return 1e-7;
        }
    }

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_snake_fuse(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {256, 192, 1, 1})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(a, "a");

        ggml_tensor * inv_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ne[1]);
        ggml_set_name(inv_b, "inv_b");

        // exact 5-op chain that BigVGAN / Vocos frontends emit
        ggml_tensor * ax     = ggml_mul(ctx, x, a);
        ggml_tensor * sin_ax = ggml_sin(ctx, ax);
        ggml_tensor * sin_sq = ggml_sqr(ctx, sin_ax);
        ggml_tensor * scaled = ggml_mul(ctx, sin_sq, inv_b);
        ggml_tensor * out    = ggml_add(ctx, x, scaled);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // x in [-pi, pi] to exercise sin periodicity, params in default [-1, 1]
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (name == "x") {
                init_tensor_uniform(t, -3.14159f, 3.14159f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


struct test_dsv4_hc : public test_case {
    static constexpr int64_t hc = 4;

    ggml_tensor * out = nullptr;

    static uint32_t tensor_seed(const ggml_tensor * t) {
        uint32_t seed = 2166136261u;
        for (const char * p = ggml_get_name(t); *p; ++p) {
            seed ^= (uint8_t) *p;
            seed *= 16777619u;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            seed ^= (uint32_t) t->ne[i];
            seed *= 16777619u;
        }
        return seed;
    }

    static bool tensor_range(const std::string & name, float & lo, float & hi) {
        if (name == "mixes") {
            lo = -2.0f; hi = 2.0f; return true;
        }
        if (name == "scale") {
            lo = -0.5f; hi = 0.5f; return true;
        }
        if (name == "base") {
            lo = -0.25f; hi = 0.25f; return true;
        }
        if (name == "weights" || name == "comb") {
            lo = 0.0f; hi = 1.0f; return true;
        }
        if (name == "post") {
            lo = 0.0f; hi = 2.0f; return true;
        }
        if (name == "gate") {
            lo = -4.0f; hi = 4.0f; return true;
        }
        if (name == "x" || name == "residual") {
            lo = -1.0f; hi = 1.0f; return true;
        }
        return false;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            const std::string name = ggml_get_name(t);
            float lo;
            float hi;
            if (!tensor_range(name, lo, hi)) {
                init_tensor_uniform(t);
                continue;
            }

            GGML_ASSERT(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16);
            std::mt19937 rng(tensor_seed(t));
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) {
                v = dist(rng);
            }
            if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> data_bf16(data.size());
                ggml_fp32_to_bf16_row(data.data(), data_bf16.data(), data.size());
                ggml_backend_tensor_set(t, data_bf16.data(), 0, data_bf16.size()*sizeof(ggml_bf16_t));
            } else {
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            }
        }
    }
};

struct test_dsv4_hc_comb : public test_dsv4_hc {
    const int64_t n_tokens;
    const int32_t n_iter;
    const float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_COMB";
    }

    std::string vars() override {
        return VARS_TO_STR3(n_tokens, n_iter, eps);
    }

    test_dsv4_hc_comb(int64_t n_tokens = 17, int32_t n_iter = 4, float eps = 1e-6f)
        : n_tokens(n_tokens), n_iter(n_iter), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 + hc)*hc, n_tokens);
        ggml_set_name(mixes, "mixes");

        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_set_name(scale, "scale");

        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (2 + hc)*hc);
        ggml_set_name(base, "base");

        out = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, n_iter);
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_pre : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_hc;
    const int64_t n_tokens;
    const bool    gated;
    const ggml_type type;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_PRE";
    }

    std::string vars() override {
        return VARS_TO_STR5(type, n_embd, n_hc, n_tokens, gated);
    }

    test_dsv4_hc_pre(int64_t n_embd = 31, int64_t n_hc = 4, int64_t n_tokens = 17, bool gated = false, ggml_type type = GGML_TYPE_F32)
        : n_embd(n_embd), n_hc(n_hc), n_tokens(n_tokens), gated(gated), type(type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, type, n_embd, n_hc, n_tokens);
        ggml_set_name(x, "x");

        if (gated) {
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, type, n_embd, n_hc, n_tokens);
            ggml_set_name(gate, "gate");

            out = ggml_dsv4_hc_pre_gated(ctx, x, gate, 1.0f/n_hc);
        } else {
            ggml_tensor * weights = ggml_new_tensor_2d(ctx, type, n_hc, n_tokens);
            ggml_set_name(weights, "weights");

            out = ggml_dsv4_hc_pre(ctx, x, weights);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_post : public test_dsv4_hc {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    identity;
    const bool    gated;
    const bool    gate_prescaled;
    const ggml_type type;
    const bool    merged;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR7(type, n_embd, n_tokens, identity, gated, gate_prescaled, merged);
    }

    // gated: post = 2*sigmoid(post/hc) if gate_prescaled, else post = 2*sigmoid(post) as qwen4exp builds it now, so backends can fuse the chain
    // merged: post is a strided view of a wider tensor, as qwen4exp builds it with merged down_inject weights
    bool run_whole_graph() override { return gated; }

    double max_nmse_err() override {
        // with BF16 the CPU rounds the gate chain after each op, a fused kernel keeps it in F32
        return type == GGML_TYPE_BF16 && gated ? 1e-4 : test_case::max_nmse_err();
    }

    test_dsv4_hc_post(int64_t n_embd = 31, int64_t n_tokens = 17, bool identity = false, bool gated = false, bool gate_prescaled = true, ggml_type type = GGML_TYPE_F32, bool merged = false)
        : n_embd(n_embd), n_tokens(n_tokens), identity(identity), gated(gated), gate_prescaled(gate_prescaled), type(type), merged(merged) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, type, n_embd, n_tokens);
        ggml_set_name(x, "x");

        ggml_tensor * residual = ggml_new_tensor_3d(ctx, type, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");

        ggml_tensor * post;
        if (merged) {
            // the last hc columns of each row of [32 + hc, n_tokens]
            ggml_tensor * down_inject = ggml_new_tensor_2d(ctx, type, 32 + hc, n_tokens);
            ggml_set_name(down_inject, "post");
            post = ggml_view_2d(ctx, down_inject, hc, n_tokens, down_inject->nb[1], ggml_row_size(type, 32));
        } else {
            post = ggml_new_tensor_2d(ctx, type, hc, n_tokens);
            ggml_set_name(post, "post");
        }

        if (gated) {
            ggml_tensor * gate_in = gate_prescaled ? ggml_scale(ctx, post, 1.0f / (float) hc) : post;
            post = ggml_scale(ctx, ggml_sigmoid(ctx, gate_in), 2.0f);
        }

        ggml_tensor * comb = nullptr;
        if (!identity) {
            comb = ggml_new_tensor_3d(ctx, type, hc, hc, n_tokens);
            ggml_set_name(comb, "comb");
        }

        out = ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        ggml_set_name(out, "out");
        return out;
    }
};

// MUL -> ADD -> SIGMOID -> SCALE of the pre/post weights, used by HC_PRE and HC_POST
struct test_dsv4_hc_weights : public test_case {
    const int64_t n_embd;
    const int64_t n_tokens;
    const bool    add_self;   // ADD(m, m) of the MUL output, must not be fused
    const bool    pre_shared; // the HC_PRE weights have another use, so HC_PRE must not compute them

    test_dsv4_hc_weights(int64_t n_embd = 31, int64_t n_tokens = 17, bool add_self = false, bool pre_shared = false)
        : n_embd(n_embd), n_tokens(n_tokens), add_self(add_self), pre_shared(pre_shared) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_WEIGHTS";
    }

    std::string vars() override {
        return VARS_TO_STR4(n_embd, n_tokens, add_self, pre_shared);
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc  = 4;
        constexpr int64_t n_mix = (2 + n_hc)*n_hc;

        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
        ggml_tensor * mixes = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_mix, n_tokens), 0.5f);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mix);

        ggml_tensor * w[2];
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * cur = ggml_view_2d(ctx, mixes, n_hc, n_tokens, mixes->nb[1], i*n_hc*sizeof(float));
            cur  = ggml_mul(ctx, cur, ggml_view_1d(ctx, scale, 1, i*sizeof(float)));
            cur  = ggml_add(ctx, cur, add_self ? cur : ggml_view_1d(ctx, base, n_hc, i*n_hc*sizeof(float)));
            cur  = ggml_sigmoid(ctx, cur);
            w[i] = i == 0 ? ggml_scale_bias(ctx, cur, 1.0f, 0.25f) : ggml_scale(ctx, cur, 2.0f);
        }

        ggml_tensor * comb = ggml_dsv4_hc_comb(ctx, mixes, scale, base, 1e-6f, 4);
        ggml_tensor * out  = ggml_dsv4_hc_post(ctx, ggml_dsv4_hc_pre(ctx, x, w[0]), x, w[1], comb);
        if (pre_shared) {
            out = ggml_add(ctx, out, ggml_sum(ctx, w[0]));
        }
        ggml_set_name(out, "out");
        return out;
    }
};

struct test_dsv4_hc_chain : public test_case {
    const ggml_type wtype;
    const int64_t   n_embd;
    const int64_t   n_tokens;
    const bool      gated_pre;
    const bool      identity_post;

    test_dsv4_hc_chain(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 96, int64_t n_tokens = 1,
                       bool gated_pre = true, bool identity_post = true)
        : wtype(wtype), n_embd(n_embd), n_tokens(n_tokens), gated_pre(gated_pre), identity_post(identity_post) {}

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST";
    }

    std::string vars() override {
        return VARS_TO_STR5(wtype, n_embd, n_tokens, gated_pre, identity_post);
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t n_hc    = 4;
        constexpr int64_t n_vocab = 64;

        ggml_tensor * tok_embd   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_vocab);
        ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_tensor * embd       = ggml_get_rows(ctx, tok_embd, inp_tokens);
        ggml_tensor * res_hc     = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, embd, n_embd, 1, n_tokens), n_embd, n_hc, n_tokens, 1);

        for (int l = 0; l < 2; ++l) {
            ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_hc);
            ggml_tensor * xn     = ggml_mul(ctx, ggml_rms_norm(ctx, res_hc, 1e-5f), w_norm);
            ggml_tensor * xn_2d  = ggml_reshape_2d(ctx, xn, n_hc * n_embd, n_tokens);

            ggml_tensor * mixed = nullptr;
            if (gated_pre) {
                ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, wtype, n_hc * n_embd, n_hc * n_embd);
                ggml_tensor * gate   = ggml_mul_mat(ctx, w_gate, xn_2d);
                mixed = ggml_dsv4_hc_pre_gated(ctx, xn, ggml_reshape_3d(ctx, gate, n_embd, n_hc, n_tokens), 1.0f / (float) n_hc);
            } else {
                ggml_tensor * w_pre = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
                ggml_tensor * pre_w = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_pre, xn_2d));
                mixed = ggml_dsv4_hc_pre(ctx, xn, pre_w);
            }

            ggml_tensor * w_blk   = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);
            ggml_tensor * blk_out = ggml_mul_mat(ctx, w_blk, mixed);

            ggml_tensor * w_post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc);
            ggml_tensor * post_w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_post, xn_2d), 1.0f / (float) n_hc)), 2.0f);

            ggml_tensor * comb_w = nullptr;
            if (!identity_post) {
                ggml_tensor * w_comb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc * n_embd, n_hc * n_hc);
                comb_w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, ggml_mul_mat(ctx, w_comb, xn_2d)), n_hc, n_hc, n_tokens);
            }

            res_hc = ggml_dsv4_hc_post(ctx, blk_out, res_hc, post_w, comb_w);
        }

        ggml_set_name(res_hc, "out");
        return res_hc;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); ++i) {
                    data[i] = (int32_t) (i % 64);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t, -0.1f, 0.1f);
            }
        }
    }
};


// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool non_cont;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, non_cont);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1},
            bool non_cont = false)
        : type(type), ne_a(ne_a), ne_b(ne_b), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b   = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        return out;
    }
};

// GGML_OP_SSM_CONV + GGML_OP_ADD (channel-wise bias, optional) + GGML_OP_UNARY(SILU) (fused operation)
struct test_ssm_conv_bias_silu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool fuse_bias;
    const bool non_cont;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_BIAS_SILU";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, ne_b, fuse_bias, non_cont);
    }

    double max_nmse_err() override {
        // the fused kernel rounds the result once, the CPU after each op
        return type != GGML_TYPE_F32 ? 1e-4 : test_case::max_nmse_err();
    }

    test_ssm_conv_bias_silu(ggml_type type, std::array<int64_t, 4> ne_a, std::array<int64_t, 4> ne_b,
            bool fuse_bias, bool non_cont = false)
        : type(type), ne_a(ne_a), ne_b(ne_b), fuse_bias(fuse_bias), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            ggml_set_name(a_full, "a_full");
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);

        if (fuse_bias) {
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out->ne[0]);
            ggml_set_name(bias, "bias");
            out = ggml_add(ctx, out, bias);
        }

        out = ggml_silu(ctx, out);

        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT(conv_state, transpose(x), 0) + optional GGML_OP_CPY(state_out) + GGML_OP_SSM_CONV + optional GGML_OP_UNARY(SILU)
struct test_ssm_conv_concat_fusion : public test_case {
    const ggml_type type;
    const int64_t   d_conv;
    const int64_t   d_inner;
    const int64_t   n_t;
    const int64_t   n_s;
    const bool      use_silu;
    const bool      has_state_cpy;

    ggml_tensor * conv_out_node  = nullptr;
    ggml_tensor * state_out_node = nullptr;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_CONCAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR7(type, d_conv, d_inner, n_t, n_s, use_silu, has_state_cpy);
    }

    test_ssm_conv_concat_fusion(ggml_type type, int64_t d_conv, int64_t d_inner, int64_t n_t, int64_t n_s,
                                bool use_silu, bool has_state_cpy)
        : type(type), d_conv(d_conv), d_inner(d_inner), n_t(n_t), n_s(n_s),
          use_silu(use_silu), has_state_cpy(has_state_cpy) {}

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (has_state_cpy && state_out_node) {
            return { conv_out_node, state_out_node };
        }
        return { conv_out_node };
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t s_cols = d_conv - 1;

        ggml_tensor * state = ggml_new_tensor_3d(ctx, type, s_cols, d_inner, n_s);
        ggml_set_name(state, "state");

        ggml_tensor * x_raw = ggml_new_tensor_3d(ctx, type, d_inner, n_t, n_s);
        ggml_set_name(x_raw, "x_raw");

        // Feed rms_norm output into concat/ssm_conv so internal activations can be lowered while state stays F32
        ggml_tensor * x = ggml_rms_norm(ctx, x_raw, 1e-5f);
        ggml_set_name(x, "x");

        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, d_conv, d_inner);
        ggml_set_name(weight, "weight");

        ggml_tensor * conv_x = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
        ggml_set_name(conv_x, "conv_x");

        if (has_state_cpy) {
            const int64_t mem_size = n_s + 2;
            const int64_t kv_head  = 1;

            ggml_tensor * last = ggml_view_3d(ctx, conv_x,
                    s_cols, d_inner, n_s,
                    conv_x->nb[1], conv_x->nb[2],
                    ggml_row_size(conv_x->type, n_t));
            ggml_set_name(last, "conv_x_tail");

            ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, s_cols * d_inner, mem_size);
            ggml_set_name(cache, "cache");

            ggml_tensor * cell = ggml_view_2d(ctx, cache,
                    s_cols * d_inner, n_s,
                    cache->nb[1], kv_head * cache->nb[1]);
            ggml_set_name(cell, "cell");

            state_out_node = ggml_cpy(ctx, last, cell);
            ggml_set_name(state_out_node, "state_cpy");
            ggml_build_forward_expand(gf, state_out_node);
        }

        ggml_tensor * out = ggml_ssm_conv(ctx, conv_x, weight);
        ggml_set_name(out, "conv_raw");

        if (use_silu) {
            out = ggml_silu(ctx, out);
            ggml_set_name(out, "conv_silu");
        }

        // Consume conv output via rms_norm so conv output is an internal activation
        conv_out_node = ggml_rms_norm(ctx, out, 1e-5f);
        ggml_set_name(conv_out_node, "out");
        return conv_out_node;
    }
};

// GGML_OP_SSM_SCAN
// xbc_graph: x, B and C are views of one tensor with rows [xbc_off | x | B | C | pad], as in the Mamba-2 graph.
// off: s, dt, A and ids start off elements into their tensors.
struct test_ssm_scan : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    xbc_overlap;
    const int64_t K;
    const bool    weak_decay;
    const bool    xbc_graph;
    const int64_t off;
    const int64_t xbc_off;
    const int64_t pad;
    const bool    seq_major;

    std::string vars() override {
        return VARS_TO_STR15(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, xbc_overlap, K, weak_decay,
                             xbc_graph, off, xbc_off, pad, seq_major);
    }

    test_ssm_scan(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 1, // 1 = Mamba-1; > 1 = Mamba-2 (scalar A per head)
            int64_t n_head  = 32,
            int64_t n_group = 1,
            int64_t n_seq_tokens = 32,
            int64_t n_seqs = 32,
            bool xbc_overlap = false,
            int64_t K = 1,
            bool weak_decay = false,
            bool xbc_graph = false,
            int64_t off = 0,
            int64_t xbc_off = 0,
            int64_t pad = 0,
            bool seq_major = false)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), xbc_overlap(xbc_overlap), K(K), weak_decay(weak_decay),
          xbc_graph(xbc_graph), off(off), xbc_off(xbc_off), pad(pad), seq_major(seq_major) {}

    double max_nmse_err() override {
        // SSD path (head_dim > 1) uses FP16 intermediates (M matrix, X_dt); Mamba-1 is pure FP32.
        return (head_dim > 1) ? 2e-7 : 1e-7;
    }

    int64_t n_slots() const {
        return xbc_graph ? n_seqs + 2 : n_seqs;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t f = ggml_type_size(type);
        ggml_tensor * x;
        ggml_tensor * B;
        ggml_tensor * C;

        if (xbc_graph) {
            const int64_t d_inner = head_dim * n_head;
            const int64_t row = xbc_off + d_inner + 2 * n_group * d_state + pad;
            ggml_tensor * xbc = seq_major ? ggml_new_tensor_3d(ctx, type, row, n_seqs, n_seq_tokens)
                                          : ggml_new_tensor_3d(ctx, type, row, n_seq_tokens, n_seqs);
            const size_t nb_tok = seq_major ? xbc->nb[2] : xbc->nb[1];
            const size_t nb_seq = seq_major ? xbc->nb[1] : xbc->nb[2];
            x = ggml_view_4d(ctx, xbc, head_dim, n_head,  n_seq_tokens, n_seqs, head_dim * f, nb_tok, nb_seq, xbc_off * f);
            B = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner) * f);
            C = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner + n_group * d_state) * f);
        } else if (xbc_overlap) {
            ggml_tensor * xbc = ggml_new_tensor_4d(ctx, type, d_state, n_head, n_seq_tokens, 2 * n_seqs);
            x = ggml_view_4d(ctx, xbc, head_dim, n_head, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], xbc->nb[3]);
            B = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 0);
            C = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 2 * xbc->nb[3]);
        } else {
            x = ggml_new_tensor_4d(ctx, type, head_dim, n_head, n_seq_tokens, n_seqs);
            B = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
            C = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
        }

        const int64_t A_ne0 = (head_dim > 1) ? 1 : d_state;
        ggml_tensor * s_all   = ggml_new_tensor_1d(ctx, type, off + d_state * head_dim * n_head * n_slots());
        ggml_tensor * dt_all  = ggml_new_tensor_1d(ctx, type, off + n_head * n_seq_tokens * n_seqs);
        ggml_tensor * A_all   = ggml_new_tensor_1d(ctx, type, off + A_ne0 * n_head);
        ggml_tensor * ids_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, off + n_seqs);
        ggml_set_name(A_all, "A");
        ggml_tensor * s   = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, n_slots(),
                                         d_state * f, d_state * head_dim * f, d_state * head_dim * n_head * f, off * f);
        ggml_tensor * dt  = ggml_view_3d(ctx, dt_all, n_head, n_seq_tokens, n_seqs, n_head * f, n_head * n_seq_tokens * f, off * f);
        ggml_tensor * A   = ggml_view_2d(ctx, A_all, A_ne0, n_head, A_ne0 * f, off * f);
        ggml_tensor * ids = ggml_view_1d(ctx, ids_all, n_seqs, off * sizeof(int32_t));

        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        return out;
    }


    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // ids: distinct random state slots
                std::vector<int32_t> slots(n_slots());
                for (size_t i = 0; i < slots.size(); i++) {
                    slots[i] = (int32_t) i;
                }
                std::shuffle(slots.begin(), slots.end(), rng);
                std::vector<int32_t> data(ggml_nelements(t), 0);
                for (int64_t i = 0; i < n_seqs; i++) {
                    data[off + i] = slots[i];
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "A") == 0) {
                // negative decay
                init_tensor_uniform(t, weak_decay ? -0.02f : -1.0f, weak_decay ? -0.005f : -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_ssm_scan_rollback : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_ROLLBACK";
    }

    bool run_whole_graph() override {
        return true;
    }

    double max_err() override {
        return 1e-6;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            result = std::max(result, (double) fabsf(a[i]));
            result = std::max(result, (double) fabsf(b[i]));
        }
        return result;
    }

    test_ssm_scan_rollback(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 64,
            int64_t n_head  = 16,
            int64_t n_group = 2,
            int64_t n_seq_tokens = 8,
            int64_t n_seqs = 2,
            int64_t K = 3)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);

        ggml_tensor * full = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);

        const int64_t y_elems     = head_dim * n_head * n_seq_tokens * n_seqs;
        const int64_t state_elems = d_state  * head_dim * n_head      * n_seqs;

        ggml_tensor * out = nullptr;
        for (int64_t slot = 0; slot < K; ++slot) {
            const int64_t prefix_tokens = n_seq_tokens - slot;

            ggml_tensor * x_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, x,  head_dim, n_head,  prefix_tokens, n_seqs, x->nb[1],  x->nb[2],  x->nb[3],  0));
            ggml_tensor * dt_prefix = ggml_cont(ctx, ggml_view_3d(ctx, dt, n_head,   prefix_tokens, n_seqs, dt->nb[1], dt->nb[2], 0));
            ggml_tensor * B_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, B,  d_state,  n_group, prefix_tokens, n_seqs, B->nb[1],  B->nb[2],  B->nb[3],  0));
            ggml_tensor * C_prefix  = ggml_cont(ctx, ggml_view_4d(ctx, C,  d_state,  n_group, prefix_tokens, n_seqs, C->nb[1],  C->nb[2],  C->nb[3],  0));

            ggml_tensor * prefix = ggml_ssm_scan(ctx, s, x_prefix, dt_prefix, A, B_prefix, C_prefix, ids, /*K=*/1);

            ggml_tensor * full_state   = ggml_view_1d(ctx, full,   state_elems, (y_elems + slot*state_elems)*ggml_element_size(full));
            ggml_tensor * prefix_state = ggml_view_1d(ctx, prefix, state_elems, (head_dim*n_head*prefix_tokens*n_seqs)*ggml_element_size(prefix));
            ggml_tensor * diff         = ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, full_state, prefix_state)));

            out = out == nullptr ? diff : ggml_add(ctx, out, diff);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else if (ggml_is_view_op(t->op)) {
                continue;
            } else if (t->ne[1] == n_head && t->ne[2] == 1) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_SSM_SCAN + GGML_OP_CPY (recurrent cache fusion)
struct test_ssm_scan_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int64_t K; // snapshot slot count (1 = final state only)

    ggml_tensor * cpy_node = nullptr;

    std::string vars() override {
        return VARS_TO_STR8(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, K);
    }

    test_ssm_scan_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 128, int64_t head_dim = 64, int64_t n_head = 16, int64_t n_group = 2,
            int64_t n_seq_tokens = 4, int64_t n_seqs = 1, int64_t K = 4)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group),
          n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), K(K) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t D         = d_state * head_dim * n_head;
        const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

        // more cache rows per slot than seqs and a non-zero first row, so a wrong slot stride or offset shows up
        const int64_t mem_size = n_seqs + 2;
        const int64_t kv_head  = 1;

        ggml_tensor * s   = ggml_new_tensor_4d(ctx, type, d_state,  head_dim,     n_head,       n_seqs);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, type, head_dim, n_head,       n_seq_tokens, n_seqs);
        ggml_tensor * dt  = ggml_new_tensor_3d(ctx, type, n_head,   n_seq_tokens, n_seqs);
        ggml_tensor * A   = ggml_new_tensor_2d(ctx, type, 1,        n_head);
        ggml_tensor * B   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * C   = ggml_new_tensor_4d(ctx, type, d_state,  n_group,      n_seq_tokens, n_seqs);
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_seqs);
        ggml_set_name(A,   "A");
        ggml_set_name(ids, "ids");

        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        ggml_set_name(out, "ssm_out");

        // snapshot tail view [D, n_seqs, n_written]
        ggml_tensor * src = ggml_view_3d(ctx, out,
                D, n_seqs, n_written,
                ggml_row_size(out->type, D),
                ggml_row_size(out->type, D * n_seqs),
                ggml_row_size(out->type, ggml_nelements(x)));

        // recurrent cache view [D, n_seqs, n_written]
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, mem_size * n_written);
        ggml_set_name(cache, "cache");
        ggml_tensor * dst = ggml_view_3d(ctx, cache,
                D, n_seqs, n_written,
                cache->nb[1],
                mem_size * cache->nb[1],
                kv_head * cache->nb[1]);

        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "ssm_cache_cpy");
        cpy_node = cpy;

        // read the cpy output so that neither the scan nor the cpy is the graph output (cont, since the cache view is strided)
        ggml_tensor * res = ggml_sum(ctx, ggml_cont(ctx, cpy));
        return res;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_SCAN_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { cpy_node }; }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "ids") == 0) {
                std::vector<int32_t> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = i;
                }
                ggml_backend_tensor_set(t, data.data(), 0, t->ne[0] * sizeof(int32_t));
            } else if (strcmp(t->name, "A") == 0) {
                init_tensor_uniform(t, -1.0f, -0.5f);
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_RWKV_WKV6
struct test_rwkv_wkv6 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv6(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * tf  = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size, head_count }.data());
        ggml_tensor * td  = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, s);
        return out;
    }
};

// GGML_OP_GATED_DELTA_NET
struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const bool    correlated;
    const bool    padded_v;
    const bool    padded_q;
    const bool    permuted_k;
    // lower bound of the log-gate; a mild gate keeps the state alive over the whole sequence
    const float   g_min;

    const ggml_type type_qkv; // type of q, k and v

    std::string vars() override {
        std::string s = VARS_TO_STR12(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, correlated, padded_v, padded_q, permuted_k);
        if (g_min != -20.0f) {
            s += "," + VAR_TO_STR(g_min);
        }
        if (type_qkv != type) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, bool correlated = false, bool padded_v = false, bool padded_q = false, bool permuted_k = false, float g_min = -20.0f,
            ggml_type type_qkv = GGML_TYPE_F32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), correlated(correlated), padded_v(padded_v), padded_q(padded_q), permuted_k(permuted_k), g_min(g_min),
          type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            // l2_norm below makes q and k contiguous again, so only v keeps this layout
            q = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, n_seq_tokens, head_count * v_repeat, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, head_count * v_repeat, n_seq_tokens, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
        }
        if (padded_v) {
            v = ggml_view_4d(ctx, v, head_size, head_count * v_repeat, n_seq_tokens, n_seqs, v->nb[1], v->nb[2], v->nb[3], 0);
        }

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != type) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }
        // Set layouts after normalization, which produces contiguous tensors.
        if (padded_q) {
            ggml_tensor * q_padded = ggml_new_tensor_4d(ctx, type_qkv, head_size + 1, head_count, n_seq_tokens, n_seqs);
            q_padded = ggml_view_4d(ctx, q_padded, head_size, head_count, n_seq_tokens, n_seqs, q_padded->nb[1], q_padded->nb[2], q_padded->nb[3], 0);
            q = ggml_cpy(ctx, q, q_padded);
        }
        if (permuted_k) {
            ggml_tensor * k_permuted = ggml_new_tensor_4d(ctx, type_qkv, head_size, n_seq_tokens, head_count, n_seqs);
            k_permuted = ggml_permute(ctx, k_permuted, 0, 2, 1, 3);
            k = ggml_cpy(ctx, k, k_permuted);
        }
        ggml_tensor * out   = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, correlated ? -1e-4f : g_min, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, correlated ? 0.9f : 0.0f, correlated ? 0.9f : 1.0f);
            } else if (correlated && strcmp(t->name, "k") == 0) {
                // Identical unit keys and weak decay stress cancellation in the triangular solve.
                GGML_ASSERT(t->type == GGML_TYPE_F32);
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i += size_t(t->ne[0])) {
                    data[i] = 1.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)
struct test_gated_delta_net_replay : public test_case {
    const int64_t head_count; // k heads
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    kda;
    const int64_t n_pend;
    const bool    keep;

    const ggml_type type_qkv; // type of q, k and v, the other inputs are F32

    std::string vars() override {
        std::string s = VARS_TO_STR8(head_count, head_size, n_seq_tokens, n_seqs, v_repeat, kda, n_pend, keep);
        if (type_qkv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_replay(int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 4, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int64_t n_pend = 4, bool keep = true, ggml_type type_qkv = GGML_TYPE_F32)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), n_pend(n_pend), keep(keep), type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S   = head_size;
        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t g0  = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, type_qkv, S, H,   n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,  n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        // one spare token per seq in pend_k, so that its seq stride is not the dense one
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H_k, n_pend + 1, n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H,   n_pend,     n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,   2*n_pend,   n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(v,     "v");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != GGML_TYPE_F32) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }

        ggml_tensor * pk_tok = ggml_view_4d(ctx, pk, S, H_k, n_pend, n_seqs, pk->nb[1], pk->nb[2], pk->nb[3], 0);

        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk_tok, pv, pgb, n_rep, keep);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t S  = head_size;
        const int64_t H  = head_count * v_repeat;
        const int64_t g0 = kda ? S : 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // Keep the effect of replay visible in the first chunk.
                init_tensor_uniform(t, n_seq_tokens >= 64 ? -0.125f : -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = n_seq_tokens >= 64
                        ? (i % 2 == 0 ? n_pend : 0)
                        : std::uniform_int_distribution<int32_t>(0, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1] (element 0 of each gate group)
                // Gates down to -20 leave almost nothing of the state for the replayed
                // updates to depend on. Keep them mild with prefill sizes, like g.
                const float g_min = n_seq_tokens >= 64 ? -0.125f : -20.0f;
                std::vector<float> data(ggml_nelements(t), 0.0f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t s = 0; s < n_seqs; ++s) {
                    for (int64_t r = 0; r < 2*n_pend; ++r) {
                        float * row = data.data() + (s*2*n_pend + r)*g0*H;
                        for (int64_t h = 0; h < H; ++h) {
                            if (r < n_pend) {
                                for (int64_t j = 0; j < g0; ++j) { row[h*g0 + j] = g_min*u(rng) - 1e-4f; }
                            } else {
                                row[h*g0] = u(rng);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// the conv state of a recurrent layer, then silu(ssm_conv), with the nodes in the order of the CUDA graph_optimize
// replay: the window columns gathered from the history, the new columns appended and stored back (build_conv_state_replay)
// else:   the state concatenated with the new columns, the last columns stored back (build_conv_state)
struct test_ssm_conv_state : public test_case {
    const int64_t C, Ts, S;
    const bool    replay;
    const bool    keep; // replay: store the new columns behind the window, else only the last window

    static constexpr int64_t n_conv = 3;
    static constexpr int64_t n_hist = n_conv + 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SSM_CONV_STATE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        return VARS_TO_STR5(C, Ts, S, replay, keep);
    }

    test_ssm_conv_state(int64_t C = 1024, int64_t Ts = 4, int64_t S = 1, bool replay = true, bool keep = true)
        : C(C), Ts(Ts), S(S), replay(replay), keep(keep) {}

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != NULL) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // the window of each sequence starts at another column
                std::vector<int32_t> cols(n_conv*S);
                for (int64_t i = 0; i < n_conv*S; ++i) {
                    cols[i] = (int32_t) ((i/n_conv) % (n_hist - n_conv + 1) + i % n_conv);
                }
                ggml_backend_tensor_set(t, cols.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t n_cols = replay ? n_hist : n_conv;

        // the cells of the ubatch start at cell 1
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C*n_cols, S + 2);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, Ts, S);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);
        ggml_set_name(state, "state");

        ggml_tensor * rows = ggml_view_2d(ctx, state, C*n_cols, S, state->nb[1], state->nb[1]);

        ggml_tensor * conv_x;
        ggml_tensor * st;
        if (replay) {
            ggml_tensor * cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
            ggml_tensor * hist = ggml_reshape_3d(ctx, rows, C, n_hist, S);
            ggml_tensor * cat  = ggml_concat(ctx, ggml_get_rows(ctx, hist, cols), x, 1);

            const int64_t n_dst = keep ? n_conv + Ts : n_conv;
            GGML_ASSERT(n_dst <= n_hist);

            ggml_tensor * tail     = ggml_view_3d(ctx, cat, C, n_dst, S, cat->nb[1], cat->nb[2], (n_conv + Ts - n_dst)*cat->nb[1]);
            ggml_tensor * hist_all = ggml_reshape_3d(ctx, state, C, n_hist, S + 2);
            ggml_tensor * hist_dst = ggml_view_3d(ctx, hist_all, C, n_dst, S, hist_all->nb[1], hist_all->nb[2], hist_all->nb[2]);
            st     = ggml_cpy(ctx, tail, hist_dst);
            conv_x = ggml_cont(ctx, ggml_transpose(ctx, cat));
        } else {
            conv_x = ggml_concat(ctx, ggml_reshape_3d(ctx, rows, n_conv, C, S), ggml_transpose(ctx, x), 0);

            ggml_tensor * last = ggml_view_3d(ctx, conv_x, n_conv, C, S, conv_x->nb[1], conv_x->nb[2], ggml_row_size(conv_x->type, Ts));
            ggml_tensor * cell = ggml_view_2d(ctx, state, n_conv*C, S, state->nb[1], state->nb[1]);
            st = ggml_cpy(ctx, last, cell);
        }
        if (gf) {
            ggml_build_forward_expand(gf, st);
        }
        verify.push_back(st);

        ggml_tensor * out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_x, w));
        ggml_set_name(out, "out");
        verify.push_back(out);
        return out;
    }
};

// the gated delta net of a recurrent layer and its inputs (build_recurrent_attn), with the nodes in the order of the
// CUDA graph_optimize: q, k = rms_norm + scale of the conv output, the gate = softplus(alpha + dt)*a, beta = sigmoid
// of its logits, the gdn, then the store of the new state and, with replay rollback, of the inputs
struct test_gdn_prologue : public test_case {
    const int64_t head_count; // k heads
    const int     v_repeat;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    replay;
    const bool    keep;
    const bool    merged; // beta and alpha are the rows of one matmul

    const ggml_type type_conv; // type of the conv output, so of q, k and v

    static constexpr int64_t S      = 128;
    static constexpr int64_t n_pend = 4;

    std::vector<ggml_tensor *> verify;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GDN_PROLOGUE";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return verify; }

    std::string vars() override {
        std::string s = VARS_TO_STR7(head_count, v_repeat, n_seq_tokens, n_seqs, replay, keep, merged);
        if (type_conv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_conv);
        }
        return s;
    }

    test_gdn_prologue(int64_t head_count = 2, int v_repeat = 2, int64_t n_seq_tokens = 4, int64_t n_seqs = 1, bool replay = true, bool keep = true, bool merged = false,
            ggml_type type_conv = GGML_TYPE_F32)
        : head_count(head_count), v_repeat(v_repeat), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), replay(replay), keep(keep), merged(merged), type_conv(type_conv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        verify.clear();

        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t T   = n_seq_tokens;
        const float   eps = 1e-6f;

        ggml_tensor * conv  = ggml_new_tensor_3d(ctx, type_conv, (2*H_k + H)*S, T, n_seqs);
        ggml_tensor * ba    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*H, T*n_seqs);
        ggml_tensor * am    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * bm    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T*n_seqs);
        ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend,   n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H,   n_pend,   n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   2*n_pend, n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        // the caches, the cells of the ubatch start at cell 1
        ggml_tensor * cs    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*S*H,        n_seqs + 1);
        ggml_tensor * spk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H_k*n_pend, n_seqs + 1);
        ggml_tensor * spv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S*H*n_pend,   n_seqs + 1);
        ggml_tensor * spgb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*2*n_pend,   n_seqs + 1);
        ggml_set_name(a,     "a");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");
        ggml_set_name(cs,    "cache_s");

        const size_t row = ggml_row_size(conv->type, S);

        ggml_tensor * q_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], 0);
        ggml_tensor * k_raw = ggml_view_4d(ctx, conv, S, H_k, T, n_seqs, row, conv->nb[1], conv->nb[2], H_k*row);
        ggml_tensor * v     = ggml_view_4d(ctx, conv, S, H,   T, n_seqs, row, conv->nb[1], conv->nb[2], 2*H_k*row);

        ggml_tensor * alpha;
        ggml_tensor * beta;
        if (merged) {
            beta  = ggml_view_4d(ctx, ba, 1, H, T, n_seqs, ggml_element_size(ba), ba->nb[1], ba->nb[1]*T, 0);
            alpha = ggml_view_3d(ctx, ba, H, T, n_seqs, ba->nb[1], ba->nb[1]*T, ggml_row_size(ba->type, H));
        } else {
            beta  = ggml_reshape_4d(ctx, bm, 1, H, T, n_seqs);
            alpha = ggml_reshape_3d(ctx, am, H, T, n_seqs);
        }

        ggml_tensor * state = ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]);
        state = ggml_reshape_4d(ctx, state, S, S, H, n_seqs);

        ggml_tensor * q = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * k = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, eps/S), 1.0f/sqrtf((float) S));
        ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
        g = ggml_reshape_4d(ctx, g, 1, H, T, n_seqs);
        ggml_tensor * b = ggml_sigmoid(ctx, beta);
        if (gf) {
            for (ggml_tensor * t : { q_raw, k_raw, v, alpha, beta, state, q, k, g, b }) {
                ggml_build_forward_expand(gf, t);
            }
        }

        ggml_tensor * out = replay
            ? ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, pk, pv, pgb, n_rep, keep)
            : ggml_gated_delta_net_ext(ctx, q, k, v, g, b, state, nullptr, nullptr, nullptr, nullptr, false);

        const auto add_store = [&](ggml_tensor * src, ggml_tensor * dst) {
            ggml_tensor * st = ggml_cpy(ctx, src, dst);
            if (gf) {
                ggml_build_forward_expand(gf, st);
            }
            verify.push_back(st);
        };

        add_store(ggml_view_2d(ctx, out, S*S*H, n_seqs, ggml_row_size(out->type, S*S*H), ggml_row_size(out->type, S*H*T*n_seqs)),
                  ggml_view_2d(ctx, cs, S*S*H, n_seqs, cs->nb[1], cs->nb[1]));

        const int64_t n_st = std::min(T, n_pend);
        const auto store = [&](ggml_tensor * x, ggml_tensor * cache, int64_t n_slots, int64_t t0) {
            ggml_tensor * c = ggml_reshape_4d(ctx, cache, x->ne[0], x->ne[1], n_slots, n_seqs + 1);
            add_store(ggml_view_4d(ctx, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0),
                      ggml_view_4d(ctx, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3], c->nb[3] + t0*c->nb[2]));
        };
        if (replay) {
            store(k, spk,  n_pend,   0);
            store(v, spv,  n_pend,   0);
            store(g, spgb, 2*n_pend, 0);
            store(b, spgb, 2*n_pend, n_pend);
        }

        ggml_tensor * attn = ggml_view_4d(ctx, out, S, H, T, n_seqs, ggml_row_size(out->type, S), ggml_row_size(out->type, S*H), ggml_row_size(out->type, S*H*T), 0);
        attn = ggml_dup(ctx, attn);
        ggml_set_name(attn, "attn");
        verify.push_back(attn);
        return attn;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t H = head_count * v_repeat;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr) {
                continue;
            }
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -2.0f, -0.1f);
            } else if (strcmp(t->name, "cache_s") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = std::uniform_int_distribution<int32_t>(1, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1]
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    data[i] = (i/H) % (2*n_pend) < n_pend ? -2.0f*u(rng) - 1e-4f : u(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET + GGML_OP_CPY (recurrent cache fusion)
struct test_gated_delta_net_cache_fusion : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    kda;
    const int64_t n_slots; // >0: use GET_ROWS(state_cache, s_copy) with non-zero slot index

    ggml_tensor * cpy_node      = nullptr;
    ggml_tensor * attn_out_node = nullptr;

    std::string vars() override {
        std::string s = VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
        if (kda) {
            s += "," + VAR_TO_STR(kda);
        }
        if (n_slots > 0) {
            s += "," + VAR_TO_STR(n_slots);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 64) {
            return 2e-2;
        }
        return is_htp_backend(backend) ? 1e-4 : test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_cache_fusion(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 2, int64_t n_seqs = 1,
            bool kda = false, int64_t n_slots = 0)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          kda(kda), n_slots(n_slots) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S_v = head_size;
        const int64_t H_v = head_count;
        const int64_t H_k = head_count;
        const int64_t D   = S_v * S_v * H_v;

        ggml_tensor * q = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, type, head_size, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type, head_size, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, H_v, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, H_v, n_seq_tokens, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");

        ggml_tensor * state = nullptr;
        if (n_slots > 0) {
            ggml_tensor * state_cache = ggml_new_tensor_2d(ctx, type, D, n_slots);
            ggml_tensor * s_copy      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(state_cache, "state_cache");
            ggml_set_name(s_copy,      "s_copy");
            ggml_tensor * states_all  = ggml_get_rows(ctx, state_cache, s_copy);
            ggml_tensor * states_view = ggml_view_2d(ctx, states_all, D, n_seqs, states_all->nb[1], 0);
            state = ggml_reshape_4d(ctx, states_view, head_size, head_size, H_v, n_seqs);
        } else {
            state = ggml_new_tensor_4d(ctx, type, head_size, head_size, H_v, n_seqs);
        }
        ggml_set_name(state, "state");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);

        ggml_tensor * gdn_out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        ggml_set_name(gdn_out, "gdn_out");

        // attn scores view (first part of the gdn output)
        ggml_tensor * attn = ggml_view_4d(ctx, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens), 0);
        ggml_set_name(attn, "attn");

        // state tail view [D, n_seqs]
        const int64_t attn_score_elems = S_v * H_v * n_seq_tokens * n_seqs;
        ggml_tensor * src = ggml_view_2d(ctx, gdn_out,
                D, n_seqs,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, attn_score_elems));

        // recurrent cache view [D, n_seqs]
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, D, n_seqs);
        ggml_set_name(cache, "cache");
        ggml_tensor * dst = ggml_view_2d(ctx, cache,
                D, n_seqs,
                ggml_row_size(cache->type, D), 0);

        ggml_tensor * cpy = ggml_cpy(ctx, src, dst);
        ggml_set_name(cpy, "gdn_cache_cpy");
        cpy_node = cpy;

        ggml_tensor * attn_out = ggml_dup(ctx, attn);
        ggml_set_name(attn_out, "attn_out");
        ggml_set_output(attn_out);
        attn_out_node = attn_out;

        // read both cpy and attn_out so that cpy immediately follows gdn_out and attn view is live
        ggml_tensor * out = ggml_add(ctx, ggml_sum(ctx, cpy), ggml_sum(ctx, attn_out));
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GATED_DELTA_NET_CACHE_FUSION";
    }

    bool run_whole_graph() override { return true; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { cpy_node, attn_out_node }; }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        const uint64_t S_v = head_size;
        const uint64_t H_v = head_count;
        const uint64_t T   = n_seq_tokens;
        const uint64_t B   = n_seqs;
        return (4ull*S_v + 2ull*S_v*S_v) * H_v * T * B;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "s_copy") == 0) {
                std::vector<int32_t> ids(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    ids[i] = (int32_t) ((2 + i) % n_slots);
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "cache") == 0) {
                init_tensor_uniform(t, 0.0f, 0.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_LINEAR_ATTN
struct test_gla : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_gla(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * q   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * g   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_gated_linear_attn(ctx, k, v, q, g, s, pow(head_size, -0.5));
        return out;
    }
};

// GGML_OP_RWKV_WKV7
struct test_rwkv_wkv7 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv7(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * w   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        // Outputs may become NaN with long seqlen without these normalization
        a = ggml_l2_norm(ctx, a, 1e-7F);
        b = ggml_l2_norm(ctx, b, 1e-7F);
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, s);
        return out;
    }
};

static int32_t test_get_op_params_i32(const ggml_tensor * tensor, uint32_t i) {
    GGML_ASSERT(i < GGML_MAX_OP_PARAMS / sizeof(int32_t));
    return tensor->op_params[i];
}

// true if any node of the given op requests 8-bit src1 (GGML_PREC_Q8)
static bool graph_mul_mat_hi_prec_act(ggml_cgraph * gf, ggml_op op) {
    if (gf == nullptr) {
        return false;
    }

    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (nodes[i]->op == op && test_get_op_params_i32(nodes[i], 3) == GGML_PREC_Q8) {
            return true;
        }
    }

    return false;
}

// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const int64_t k_v; // size of k in memory, resulting in a non-contiguous view for k_v > k, no view for k_v == 0
    const uint32_t o; // number of outputs
    const bool src_overlap; // a and b are overlapping views of the same tensor
    const int64_t m_v; // rows of a in memory, the batches of a are strided for m_v > m, no view for m_v == 0
    const int64_t pad; // bytes after the m_v rows of each batch of a, so nb[2] of a is not a multiple of nb[1]
    const size_t offset_a; // byte offset of the a view when k_v > k or m_v > m
    const bool weights; // a in a weights buffer (CUDA with PDL reads weights early)
    const int scale_gran; // weight scale granularity: 0=default, 1=per-tensor, 2=per-output-channel
    const bool scale_view;

    std::string vars() override {
        std::string s = VARS_TO_STR16(type_a, type_b, m, n, k, bs, nr, per, k_v, o, src_overlap, m_v, pad, offset_a, scale_gran, scale_view);
        if (weights) {
            s += ",weights=1";
        }
        return s;
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    int64_t grad_nmax() override {
        return 20000;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * n * k * bs[0] * nr[0] * bs[1] * nr[1];
    }

    test_mul_mat(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            int64_t k_v = 0, uint32_t o = 1, bool src_overlap = false, int64_t m_v = 0, int64_t pad = 0, size_t offset_a = 0, bool weights = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), per(per), k_v(k_v), o(o), src_overlap(src_overlap), m_v(m_v), pad(pad), offset_a(offset_a), weights(weights), scale_gran(scale_gran), scale_view(scale_view) {}

    bool use_weight_context() override {
        return weights;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        return build_graph(ctx, ctx);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_context * ctx_a = weights ? ctx_weights : ctx;
        GGML_ASSERT(ctx_a);

        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(k_v == 0); // not handled
            GGML_ASSERT(m_v == 0); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx_a, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);
            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else if (src_overlap) {
            GGML_ASSERT(type_a == type_b);
            GGML_ASSERT(k_v == 0);
            GGML_ASSERT(m_v == 0);
            GGML_ASSERT(ctx_a == ctx); // not handled: b is a view of the same tensor

            // a and b are interleaved views of the same tensor: (e.g. fused QKV in MiniMax-01)
            ggml_tensor * base = ggml_new_tensor_4d(ctx, type_a, 2*k, std::max(m, n), bs[0]*nr[0], bs[1]*nr[1]);
            ggml_set_name(base, "base");

            a = ggml_view_4d(ctx, base, k, m, bs[0],       bs[1],       base->nb[1], base->nb[2], base->nb[3], 0);
            b = ggml_view_4d(ctx, base, k, n, bs[0]*nr[0], bs[1]*nr[1], base->nb[1], base->nb[2], base->nb[3], k*ggml_type_size(type_a));
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        } else {
            const int64_t k_physical = k_v == 0 ? k : k_v;
            const int64_t m_physical = m_v == 0 ? m : m_v + (pad != 0);
            a = ggml_new_tensor_4d(ctx_a, type_a, k_physical, m_physical, bs[0], bs[1]);
            b = ggml_new_tensor_4d(ctx, type_b, k_physical, n,          bs[0]*nr[0], bs[1]*nr[1]);

            if (!ggml_is_quantized(type_a)) {
                // with weights, a is not a param: the backends do not treat params as constant weights
                if (bs[1] == 1 && nr[1] == 1 && !weights) {
                    ggml_set_param(a);
                }
                ggml_set_param(b);
            }

            if (k_v != 0) {
                GGML_ASSERT(k_v > k);
                GGML_ASSERT(offset_a <= ggml_row_size(type_a, k_v) - ggml_row_size(type_a, k));
                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], offset_a);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            }
            if (m_v != 0) {
                GGML_ASSERT(m_v > m);
                GGML_ASSERT(pad < (int64_t) a->nb[1]);
                GGML_ASSERT(k_v != 0 || offset_a <= (m_v - m)*a->nb[1]);
                a = ggml_view_4d(ctx, a, k, m, bs[0], bs[1], a->nb[1], m_v*a->nb[1] + pad, a->nb[3], k_v == 0 ? offset_a : 0);
            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * s = nullptr;
        if (scale_gran == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
        ggml_set_name(out, "out");
        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * out2 = ggml_mul_mat_ext(ctx, a, b, s, nullptr);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        return out;
    }

    bool run_whole_graph() override { return o > 1; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ggml_op_name(GGML_OP_MUL_MAT);
    }
};

// MUL_MAT with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_compute_type : public test_mul_mat {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int64_t m, int64_t n, int64_t k,
            std::array<int64_t, 2> bs = {1, 1}, std::array<int64_t, 2> nr = {1, 1}, int scale_gran = 0,
            ggml_type set_type = GGML_TYPE_COUNT)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    using test_mul_mat::build_graph;
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// GGML_HINT_SRC0_IS_HADAMARD
struct test_mul_mat_hadamard : public test_mul_mat {
    const ggml_type type_dst;

    test_mul_mat_hadamard(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_type type_dst = GGML_TYPE_F32)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), type_dst(type_dst) {
            GGML_ASSERT(type_a == GGML_TYPE_F32);
        }

    std::string vars() override {
        std::string s = test_mul_mat::vars();
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        // Find the mul_mat op in the graph and set the hint
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
            }
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                const int64_t n_cols = t->ne[0];
                const int64_t n_rows = ggml_nrows(t);
                std::vector<float> data(n_cols * n_rows);
                float scale = 1.0f / sqrtf((float)n_cols);
                for (int64_t r = 0; r < n_rows; r++) {
                    float * row_data = data.data() + r * n_cols;
                    for (int64_t i = 0; i < n_cols; i++) {
                        int pop = 0;
                        int64_t val = r & i;
                        while (val) {
                            pop += (val & 1);
                            val >>= 1;
                        }
                        row_data[i] = (pop % 2 == 0) ? scale : -scale;
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) {
                init_tensor_uniform(t);
            }
        }
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_HADAMARD";
    }
};

// FP4 W4A8 path (GGML_PREC_Q8 on src1 disallows 4-bit activations), or with prec = GGML_PREC_Q4 the W4A4 path requested by the graph
struct test_mul_mat_w4a8 : public test_mul_mat {
    const ggml_prec prec;

    test_mul_mat_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1},
            ggml_prec prec = GGML_PREC_Q8)
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr), prec(prec) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, prec, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return prec == GGML_PREC_Q4 ? "MUL_MAT_W4A4_REQ" : "MUL_MAT_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16,
// which cannot hold the src1 values that the BF16 range allows
struct test_mul_mat_prec_src1_bf16 : public test_mul_mat {
    test_mul_mat_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16";
    }
};

// src1 GGML_PREC_F32: the implementation can not convert src1 or the F32 src0 tiles down to F16 or TF32
struct test_mul_mat_prec_src1_f32 : public test_mul_mat {
    test_mul_mat_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, GGML_TYPE_F32, m, n, k, bs, nr) {}
    double max_nmse_err() override {
        return 1e-10;
    }
    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_F32";
    }
};

// src1 GGML_PREC_BF16 with src0 values outside the F16 range: the F32 src0 tiles must not be downcast to F16
struct test_mul_mat_prec_src1_bf16_src0 : public test_mul_mat_prec_src1_bf16 {
    test_mul_mat_prec_src1_bf16_src0(ggml_type type_a = GGML_TYPE_F32, int64_t m = 64, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat_prec_src1_bf16(type_a, m, n, k, bs, nr) {}
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_PREC_SRC1_BF16_SRC0";
    }
};

// FP4 native W4A4 path (default precision)
struct test_mul_mat_w4a4 : public test_mul_mat {
    test_mul_mat_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 256,
            std::array<int64_t, 2> bs = {1, 1},
            std::array<int64_t, 2> nr = {1, 1})
        : test_mul_mat(type_a, type_b, m, n, k, bs, nr) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_W4A4";
    }
};

static void init_mul_mat_id_ids(ggml_context * ctx, int n_mats, bool skip = false) {

    std::random_device rd;
    std::default_random_engine rng(rd());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type != GGML_TYPE_I32 || ggml_is_view_op(t->op)) {
            continue;
        }
        for (int64_t r = 0; r < ggml_nrows(t); r++) {
            std::vector<int32_t> data(t->ne[0]);
            for (int i = 0; i < t->ne[0]; i++) {
                data[i] = i % n_mats;
            }
            std::shuffle(data.begin(), data.end(), rng);
            if (skip) {
                mask_skipped_ids(data, r);
            }
            ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
        }
    }
}

static void init_mul_mat_id_tensors(ggml_context * ctx, int n_mats, bool skip = false) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (skip && t->op != GGML_OP_NONE && !ggml_is_view_op(t->op) && t->type == GGML_TYPE_F32) {
            // a result row of a skipped slot that is not written stays NaN
            std::vector<float> data(ggml_nelements(t), NAN);
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else if (skip && t->op != GGML_OP_NONE && !ggml_is_view_op(t->op) && t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> data(ggml_nelements(t), ggml_fp32_to_bf16(NAN));
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else if (t->type != GGML_TYPE_I32) {
            init_tensor_uniform(t);
        }
    }
    init_mul_mat_id_ids(ctx, n_mats, skip);
}

// GGML_OP_MUL_MAT_ID
struct test_mul_mat_id : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const int64_t m_v; // rows of as in memory, the experts of as are strided for m_v > m, no view for m_v == 0
    const bool ids_offset;
    const bool skip; // set some ids to a negative value
    const int scale_gran; // weight scale granularity: 0=default, 1=per-expert scalar, 2=per-channel-per-expert, 3=per-tensor +inf
    const bool scale_view;

    std::string vars() override {
        return VARS_TO_STR13(type_a, type_b, n_mats, n_used, b, m, n, k, m_v, ids_offset, skip, scale_gran, scale_view);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // for blackwell we quantize activations to mxfp4 instead of q8_1 so we add higher tolerance
        if ((type_a == GGML_TYPE_MXFP4 || type_a == GGML_TYPE_NVFP4) &&
                !graph_mul_mat_hi_prec_act(gf, GGML_OP_MUL_MAT_ID) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        // src1 may be converted to FP8 (cuBLASLt above 8 columns, Vulkan fp8 matmul at any n)
        if (type_a == GGML_TYPE_F8_E4M3 && backend_has_feature(backend, "NATIVE_FP8")) {
            return 5e-3;
        }
        return max_nmse_err();
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            int64_t m_v = 0, bool ids_offset = false, bool skip = false, int scale_gran = 0, bool scale_view = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), m_v(m_v), ids_offset(ids_offset), skip(skip), scale_gran(scale_gran), scale_view(scale_view) {
            GGML_ASSERT(n_used <= n_mats);
            GGML_ASSERT(m_v == 0 || m_v > m);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m_v == 0 ? m : m_v, n_mats);
        if (m_v != 0) {
            as = ggml_view_3d(ctx, as, k, m, n_mats, as->nb[1], as->nb[2], 0);
        }
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats + int(ids_offset), n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats || ids_offset) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], ids_offset ? sizeof(int32_t) : 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        ggml_tensor * s = nullptr;
        if (scale_gran == 3) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_gran == 2) {
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n_mats);
        } else if (scale_gran == 1 || ggml_needs_scale(type_a)) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats);
        }
        if (s && skip && !scale_view && scale_gran != 3) {
            const int64_t n_channels = scale_gran == 2 ? m : 1;
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_channels, n_mats + 1);
            ggml_set_name(storage, "scale_storage");
            s = scale_gran == 2 ? ggml_view_2d(ctx, storage, m, n_mats, storage->nb[1], storage->nb[1]) :
                ggml_view_1d(ctx, storage, n_mats, sizeof(float));
        }
        if (s && scale_view) {
            s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, s->ne[0], s->ne[1]);
            s = ggml_view_3d(ctx, s, 1, s->ne[1], s->ne[2], s->nb[1], s->nb[2], sizeof(float));
            s = ggml_permute(ctx, s, 2, 0, 1, 3);
        }
        if (s) {
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, s, nullptr);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
        if (ggml_tensor * storage = ggml_get_tensor(ctx, "scale_storage")) {
            // A skipped expert must not read the scale row before the view.
            std::vector<float> prefix(storage->ne[0], NAN);
            ggml_backend_tensor_set(storage, prefix.data(), 0, prefix.size()*sizeof(float));
        }
        if (scale_gran == 3) {
            // skipped slots stay zero with an infinite scale, positive inputs keep the other slots at +inf
            for (const char * name : {"as", "b"}) {
                init_tensor_uniform(ggml_get_tensor(ctx, name), 0.1f, 1.0f);
            }
            const float inf = INFINITY;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "s"), &inf, 0, sizeof(float));
        }
    }

    void reinit_perf_iter(ggml_context * ctx) override {
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
};

// MUL_MAT_ID with the result type set by ggml_set_compute_type, then changed by ggml_set_type if set_type is given
struct test_mul_mat_id_compute_type : public test_mul_mat_id {
    const ggml_type type_dst;
    const ggml_type set_type; // GGML_TYPE_COUNT: no ggml_set_type

    test_mul_mat_id_compute_type(ggml_type type_dst, ggml_type type_a, ggml_type type_b, int n_mats, int n_used, bool b,
            int64_t m, int64_t n, int64_t k, int scale_gran = 0, ggml_type set_type = GGML_TYPE_COUNT, bool skip = false)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k, 0, false, skip, scale_gran),
          type_dst(type_dst), set_type(set_type) {}

    std::string vars() override {
        std::string s = test_mul_mat_id::vars() + "," + VAR_TO_STR(type_dst);
        if (set_type != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(set_type);
        }
        return s;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        if (set_type != GGML_TYPE_COUNT) {
            ggml_set_type(out, set_type);
        }
        return out;
    }
};

// MUL_MAT_ID with expert ids repeated within a token's row
struct test_mul_mat_id_dup : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",dup=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        std::default_random_engine rng(1234);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                if (ggml_is_view_op(t->op)) { continue; }
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (rng() % 4 == 0) ? (int32_t) (rng() % n_mats) : 0;   // repeated ids, mostly expert 0
                    }
                    if (r == ggml_nrows(t) - 1) {
                        data[ids_offset ? 1 : 0] = n_mats - 1;
                    }
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// MUL_MAT_ID with weights beyond the f16 range (|w| up to 1e5), which a BF16 weight can hold
struct test_mul_mat_id_wide_range : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",wide_range=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "as"), -1e5f, 1e5f);
    }
};

// MUL_MAT_ID with all slots skipped, the result is all zeros
struct test_mul_mat_id_skip_all : public test_mul_mat_id {
    using test_mul_mat_id::test_mul_mat_id;
    std::string vars() override { return test_mul_mat_id::vars() + ",skip_all=1"; }
    void initialize_tensors(ggml_context * ctx) override {
        test_mul_mat_id::initialize_tensors(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32 && !ggml_is_view_op(t->op)) {
                std::vector<int32_t> data(ggml_nelements(t), -1);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            }
        }
    }
};

// FP4 W4A8 path on the MoE path (GGML_PREC_Q8 on src1 disallows 4-bit activations)
struct test_mul_mat_id_w4a8 : public test_mul_mat_id {
    test_mul_mat_id_w4a8(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A8";
    }
};

// src1 GGML_PREC_BF16: the implementation may keep src1 in F32 or BF16, but must not convert it down to F16
struct test_mul_mat_id_prec_src1_bf16 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_bf16(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_BF16, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_BF16";
    }
};

struct test_mul_mat_id_prec_src1_f32 : public test_mul_mat_id {
    test_mul_mat_id_prec_src1_f32(ggml_type type_a = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, GGML_TYPE_F32, n_mats, n_used, b, m, n, k) {}
    double max_nmse_err() override {
        if (type_a == GGML_TYPE_F32 || type_a == GGML_TYPE_F16) {
            return 1e-10;
        }
        return test_mul_mat_id::max_nmse_err();
    }
    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_mul_mat_id::build_graph(ctx);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_F32, 1);
            }
        }
        return out;
    }
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                continue;
            }
            if (strcmp(t->name, "b") == 0) {
                init_tensor_uniform(t, -1e6f, 1e6f);
            } else {
                init_tensor_uniform(t);
            }
        }
        init_mul_mat_id_ids(ctx, n_mats, skip);
    }
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_PREC_SRC1_F32";
    }
};

// FP4 native W4A4 path on the MoE path (default precision)
struct test_mul_mat_id_w4a4 : public test_mul_mat_id {
    test_mul_mat_id_w4a4(ggml_type type_a = GGML_TYPE_NVFP4, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 256)
        : test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k) {}
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_W4A4";
    }
};

// GGML_OP_MUL_MAT_ID + GGML_OP_ADD or GGML_OP_MUL
struct test_mul_mat_id_fusion : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int n_mats;
    const int n_used;
    const bool b; // broadcast b matrix
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const uint32_t o; // number of outputs
    const bool mul;
    const bool skip; // set some ids to a negative value

    std::string vars() override {
        return VARS_TO_STR11(type_a, type_b, n_mats, n_used, b, m, n, k, o, mul, skip);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2 * m * k * n * n_used;
    }

    test_mul_mat_id_fusion(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int n_mats = 8, int n_used = 2, bool b = false,
            int64_t m = 32, int64_t n = 32, int64_t k = 32, uint32_t o = 1, bool mul = false, bool skip = false)
        : type_a(type_a), type_b(type_b), n_mats(n_mats), n_used(n_used), b(b),
            m(m), n(n), k(k), o(o), mul(mul), skip(skip) {
            GGML_ASSERT(n_used <= n_mats);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * as = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
        ggml_set_name(as, "as");

        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, n);
        ggml_set_name(ids, "ids");
        if (n_used != n_mats) {
            ids = ggml_view_2d(ctx, ids, n_used, n, ids->nb[1], 0);
            ggml_set_name(ids, "view_of_ids");
        }

        ggml_tensor * b = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, n);
        ggml_set_name(b, "b");

        auto build_mul_mat_id = [&](ggml_tensor * a) {
            ggml_tensor * s = ggml_needs_scale(type_a) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats) : nullptr;
            return ggml_mul_mat_id_ext(ctx, a, b, ids, s, nullptr);
        };

        ggml_tensor * out = build_mul_mat_id(as);
        ggml_set_name(out, "out");

        for (uint32_t i = 1; i < o; ++i) {
            ggml_tensor * a2 = ggml_new_tensor_3d(ctx, type_a, k, m, n_mats);
            ggml_tensor * out2 = build_mul_mat_id(a2);
            ggml_set_name(out2, "out2");
            out = ggml_add(ctx, out, out2);
        }

        if (mul) {
            std::array<int64_t, 4> ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ne[0] = 1;
            ggml_tensor * m = ggml_new_tensor(ctx, out->type, 4, ne.data());
            out = ggml_mul(ctx, out, m);
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, n_mats, skip);
    }

    bool run_whole_graph() override { return true; }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ID_FUSION";
    }
};

struct test_mul_mat_id_shared : public test_case {
    const ggml_type type;
    const int64_t n;
    const bool skip; // set some ids to a negative value
    const ggml_type type_dst;
    ggml_tensor * routed = nullptr;
    ggml_tensor * shared = nullptr;

    test_mul_mat_id_shared(ggml_type type, int64_t n, bool skip = false, ggml_type type_dst = GGML_TYPE_F32) :
        type(type), n(n), skip(skip), type_dst(type_dst) {}

    std::string vars() override {
        std::string s = VARS_TO_STR3(type, n, skip);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }
    std::string op_desc(ggml_tensor *) override { return "MUL_MAT_ID_SHARED"; }
    bool run_whole_graph() override { return true; }
    double max_nmse_err() override { return 5e-4; }
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { routed, shared }; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, n);
        ggml_tensor * input_ids = ggml_reshape_3d(ctx, input, 512, 1, n);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, n);
        ggml_set_name(ids, "ids");
        ggml_tensor * up = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, type, 512, 128, 8);
        ggml_tensor * shared_up = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_tensor * shared_gate = ggml_new_tensor_2d(ctx, type, 512, 128);
        ggml_set_compute_type(ctx, type_dst);
        routed = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate, input_ids, ids), ggml_mul_mat_id(ctx, up, input_ids, ids));
        shared = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, shared_gate, input), ggml_mul_mat(ctx, shared_up, input));
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return ggml_add(ctx, routed, ggml_reshape_3d(ctx, shared, 128, 1, n));
    }

    void initialize_tensors(ggml_context * ctx) override {
        init_mul_mat_id_tensors(ctx, 8, skip);
    }
};

// GGML_OP_OUT_PROD
struct test_out_prod : public test_case {
    const ggml_type type_a;
    const ggml_type type_b;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs; // dims 3 and 4
    const std::array<int64_t, 2> nr; // repeat in dims 3 and 4
    const bool trans_b;
    const bool view_a;

    std::string vars() override {
        return VARS_TO_STR9(type_a, type_b, m, n, k, bs, nr, trans_b, view_a);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_out_prod(ggml_type type_a = GGML_TYPE_F32, ggml_type type_b = GGML_TYPE_F32,
            int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            bool trans_b = false, bool view_a = false)
        : type_a(type_a), type_b(type_b), m(m), n(n), k(k), bs(bs), nr(nr), trans_b(trans_b), view_a(view_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type_a, m + (view_a ? 1 : 0), k, bs[0], bs[1]);
        if (view_a) {
            a = ggml_view_4d(ctx, a, m, k, bs[0], bs[1], a->nb[1], a->nb[2], a->nb[3], ggml_type_size(type_a));
        }
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (trans_b) {
            b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);
            b = ggml_transpose(ctx, b);
        } else {
            b = ggml_new_tensor_4d(ctx, type_b, n, k, bs[0]*nr[0], bs[1]*nr[1]);
        }
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_out_prod(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SQR
struct test_sqr : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqr(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqr(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * 0.25f*ne[0]*ne[1]*ne[2]*ne[3]; // 10% of expected value of sum.
    }
};

// GGML_OP_SQRT
struct test_sqrt : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sqrt(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 3, 3, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sqrt(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // fill with positive values
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 50.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 20.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_LOG
struct test_log : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_log(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_log(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            // log(1) == 0, cluster values there to keep the sum low for better precision in the backward pass:
            init_tensor_uniform(t, 0.9f, 1.1f);
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SIN
struct test_sin : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_sin(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sin(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_COS
struct test_cos : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cos(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_cos(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -6.5f, 6.5f); // Covers interval [-2*pi, 2*pi].
        }
    }

    double max_maa_err() override {
        return 1e-3;
    }

    float grad_eps() override {
        return 0.2f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CLAMP
struct test_clamp : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    float min;
    float max;
    int v; // view (1 : non-contiguous a)

    std::string vars() override {
        return VARS_TO_STR5(type, ne, min, max, v);
    }

    test_clamp(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float min = -0.5f, float max = 0.5f, int v = 0)
        : type(type), ne(ne), min(min), max(max), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne_a = ne;
            ne_a[0] *= 3;
            ne_a[1] *= 2;
            ne_a[2] *= 5;
            ne_a[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_clamp(ctx, a, min, max);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 1e-2f;
    }

    std::vector<float> grad_expect() override {
        return {0.0f, 1.0f};
    }
};

// GGML_OP_FLOOR
struct test_floor : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_floor(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_floor(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_CEIL
struct test_ceil : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_ceil(ggml_type type = GGML_TYPE_F32,
              std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_ceil(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_ROUND
struct test_round : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_round(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_round(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_TRUNC
struct test_trunc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_trunc(ggml_type type = GGML_TYPE_F32,
               std::array<int64_t, 4> ne = {10, 2, 2, 2})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_trunc(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -10.0f, 10.0f);
        }
    }
};

// GGML_OP_SOFT_MAX
struct test_soft_max : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool mask;
    const bool sinks;
    const ggml_type m_prec;
    const std::array<int64_t, 2> nr23; // broadcast only dims 2 and 3
    const float scale;
    const float max_bias;
    const bool inplace;

    std::string vars() override {
        return VARS_TO_STR9(type, ne, mask, sinks, m_prec, nr23, scale, max_bias, inplace);
    }

    // the 1024 test with bias occasionally fails:
    // SOFT_MAX(type=f32,ne=[1024,16,1,1],mask=1,scale=1.000000,max_bias=8.000000): [SOFT_MAX] NMSE = 0.000000103 > 0.000000100 FAIL
    virtual double max_nmse_err() override {
        return 1e-6;
    }

    test_soft_max(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool mask = false,
            bool sinks = false,
            ggml_type m_prec = GGML_TYPE_F32,
            std::array<int64_t, 2> nr23 = {1, 1},
            float scale = 1.0f,
            float max_bias = 0.0f,
            bool inplace = false)
        : type(type), ne(ne), mask(mask), sinks(sinks), m_prec(m_prec), nr23(nr23), scale(scale), max_bias(max_bias), inplace(inplace) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2]*nr23[0], ne[3]*nr23[1]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * mask = nullptr;
        if (this->mask) {
            mask = ggml_new_tensor_4d(ctx, m_prec, ne[0], ne[1], ne[2], ne[3]);
            ggml_set_name(mask, "mask");
        }

        ggml_tensor * sinks = nullptr;
        if (this->sinks) {
            sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[2]*nr23[0]);
            ggml_set_name(sinks, "sinks");
        }

        ggml_tensor * out;
        if (inplace) {
            out = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);
        } else {
            out = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);
        }
        ggml_soft_max_add_sinks(out, sinks);
        ggml_set_name(out, "out");

        return out;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_SOFT_MAX_BACK
struct test_soft_max_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float scale;
    const float max_bias;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, scale, max_bias);
    }

    test_soft_max_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            float scale = 1.0f,
            float max_bias = 0.0f)
        : type(type), ne(ne), scale(scale), max_bias(max_bias) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROPE + GGML_OP_ROPE_BACK
struct test_rope : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    int n_dims;
    int mode;
    int n_ctx; // used to generate positions
    float fs; // freq_scale
    float ef; // ext_factor
    float af; // attn_factor
    bool ff;
    int v; // view (1 : non-contiguous a)
    bool forward;
    bool inplace;
    int n_offs; // offset of the rotated dims window, set via ggml_rope_set_offset()
    int n_ctx_orig;
    float freq_base;
    float beta_fast;
    bool truncate;
    ggml_type type_cast; // the rope result is cast to this type, GGML_TYPE_COUNT = no cast

    std::string vars() override {
        // forward can be inferred from the op, does not need to be printed
        std::string s = VARS_TO_STR16(type, ne_a, n_dims, mode, n_ctx, fs, ef, af, ff, v, inplace, n_offs, n_ctx_orig, freq_base, beta_fast, truncate);
        if (type_cast != GGML_TYPE_COUNT) {
            s += "," + VAR_TO_STR(type_cast);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        return type_cast != GGML_TYPE_COUNT ? "ROPE_CPY" : test_case::op_desc(t);
    }

    bool run_whole_graph() override { return type_cast != GGML_TYPE_COUNT; }

    test_rope(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 3, 1},
            int n_dims = 10, int mode = GGML_ROPE_TYPE_NORMAL, int n_ctx = 512, float fs = 1.0f,
            float ef = 0.0f, float af = 0.0f, bool ff = false, int v = 0, bool forward = true, bool inplace = false,
            int n_offs = 0, int n_ctx_orig = 0, float freq_base = 10000.0f, float beta_fast = 1.0f, bool truncate = true,
            ggml_type type_cast = GGML_TYPE_COUNT)
        : type(type), ne_a(ne_a), n_dims(n_dims), mode(mode), n_ctx(n_ctx), fs(fs), ef(ef), af(af), ff(ff), v(v), forward(forward), inplace(inplace), n_offs(n_offs),
          n_ctx_orig(n_ctx_orig), freq_base(freq_base), beta_fast(beta_fast), truncate(truncate), type_cast(type_cast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v == 2) {
            // second-half slice along dim 0 (mimics build_rope_2d in tools/mtmd/mtmd-graph.cpp).
            // The non-zero view offset (ne_a[0] * elem_size) often produces a
            // non-aligned buffer offset, which exercises backends' alignment paths.
            auto ne = ne_a; ne[0] *= 2;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3],
                             a->nb[1], a->nb[2], a->nb[3],
                             ne_a[0] * ggml_element_size(a));
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            if (forward && n_offs == 0) {
                // FIXME: support gradients with n_offs > 0
                ggml_set_param(a);
            }
            ggml_set_name(a, "a");
        }

        const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
        const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

        ggml_tensor * pos;
        if (is_mrope || is_vision) {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2] * 4);
        } else {
            pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ne_a[2]);
        }
        ggml_set_name(pos, "pos");

        ggml_tensor * freq = nullptr;
        if (ff) {
            freq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2);
            ggml_set_name(freq, "freq");
        }

        ggml_tensor * out;
        if (is_mrope) {
            if (is_vision) {
                GGML_ASSERT(n_dims/4 > 0);
                int rope_sections[4] = {n_dims/4, n_dims/4, 0, 0}; // Vision-RoPE only use first two dimension for image (x, y) coordinate
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims/2, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                GGML_ASSERT(n_dims/3 > 0);
                int rope_sections[4] = {n_dims/3, n_dims/3, n_dims/3, 0};
                if (forward) {
                    if (inplace) {
                        out = ggml_rope_multi_inplace(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    } else {
                        out = ggml_rope_multi(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                    }
                } else {
                    out = ggml_rope_multi_back(ctx, a, pos, freq, n_dims, rope_sections, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            }
        } else {
            if (forward) {
                if (inplace) {
                    out = ggml_rope_ext_inplace(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                } else {
                    out = ggml_rope_ext(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
                }
            } else {
                out = ggml_rope_ext_back(ctx, a, pos, freq, n_dims, mode, n_ctx_orig, freq_base, fs, ef, af, beta_fast, 1.0f);
            }
        }
        ggml_rope_set_truncate(out, truncate);
        if (n_offs != 0) {
            out = ggml_rope_set_offset(out, n_offs);
        }
        if (type_cast != GGML_TYPE_COUNT) {
            out = ggml_cast(ctx, out, type_cast);
        }
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                const int num_pos_ids = (mode & GGML_ROPE_TYPE_MROPE) ? ne_a[2] * 4 : ne_a[2];
                std::vector<int> data(num_pos_ids);
                for (int i = 0; i < num_pos_ids; i++) {
                    data[i] = rand() % n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, num_pos_ids * sizeof(int));
            } else {
                if (t->ne[0] == n_dims/2) {
                    // frequency factors in the range [0.9f, 1.1f]
                    init_tensor_uniform(t, 0.9f, 1.1f);
                } else {
                    init_tensor_uniform(t);
                }
            }
        }
    }

    double max_nmse_err() override {
        // the f32 rotation angle of a position below n_ctx carries a rounding error of up to n_ctx*FLT_EPSILON radians
        // backends compute the angle with different rounding sequences, so their agreement is bounded by that error
        const double eps_theta = n_ctx * FLT_EPSILON;
        if (type == GGML_TYPE_BF16 && type_cast == GGML_TYPE_F32) {
            // the reference rounds the rope result to BF16 before the cast, the fused rope + cast does not
            return 1e-5;
        }
        if (type == GGML_TYPE_BF16) {
            // with BF16 output that error can also change the rounding: a step of 2^-7 with a chance of about eps_theta/2^-7
            return std::max(test_case::max_nmse_err(), eps_theta / 128.0);
        }
        return std::max(test_case::max_nmse_err(), eps_theta * eps_theta);
    }

    double max_maa_err() override {
        return 1e-3;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_POOL2D
struct test_pool2d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    // kernel size
    const int k0;
    const int k1;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;

    std::string vars() override {
        return VARS_TO_STR9(pool_type, type_input, ne_input, k0, k1, s0, s1, p0, p1);
    }

    test_pool2d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
            ggml_type type_input = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            int k0 = 3, int k1 = 3,
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), k1(k1), s0(s0), s1(s1), p0(p0), p1(p1) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_2d(ctx, input, pool_type, k0, k1, s0, s1, p0, p1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_POOL1D
struct test_pool1d : public test_case {
    enum ggml_op_pool pool_type;
    const ggml_type type_input;
    const std::array<int64_t, 4> ne_input;
    const int k0;
    const int s0;
    const int p0;

    std::string vars() override {
        return VARS_TO_STR6(pool_type, type_input, ne_input, k0, s0, p0);
    }

    test_pool1d(ggml_op_pool pool_type = GGML_OP_POOL_AVG,
                ggml_type type_input = GGML_TYPE_F32,
                std::array<int64_t,4> ne_input = {10, 1, 1, 1},
                int k0 = 3, int s0 = 3, int p0 = 0)
        : pool_type(pool_type), type_input(type_input), ne_input(ne_input), k0(k0), s0(s0), p0(p0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * out = ggml_pool_1d(ctx, input, pool_type, k0, s0, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_1D
struct test_conv_transpose_1d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;

    const int s0; // stride
    const int p0; // padding
    const int d0; // dilation

    std::string vars() override {
        return VARS_TO_STR5(ne_input, ne_kernel, s0, p0, d0);
    }

    test_conv_transpose_1d(std::array<int64_t, 4> ne_input = {197, 32, 1, 1}, // [input_width, input_channels, 1 /* assert in cpu kernel*/, 1 (should be batch)]
                           std::array<int64_t, 4> ne_kernel = {16, 32, 32, 1}, // [kernel_width, output_channels, input_channels, 1 (should be batch)]
                           int s0 = 1, int p0 = 0, int d0 = 1)
        : ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), p0(p0), d0(d0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_1d(ctx, kernel, input, s0, p0, d0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_COL2IM_1D
struct test_col2im_1d : public test_case {
    const ggml_type type;
    const int64_t K;    // kernel size
    const int64_t OC;   // output channels
    const int64_t T_in; // input length (number of columns)
    const int s0;       // stride
    const int p0;       // padding cropped from both sides
    const bool view;

    std::string vars() override {
        return VARS_TO_STR7(type, K, OC, T_in, s0, p0, view);
    }

    double max_nmse_err() override {
        return type == GGML_TYPE_F32 ? 1e-7 : 5e-4;
    }

    test_col2im_1d(ggml_type type = GGML_TYPE_F32,
            int64_t K = 4, int64_t OC = 3, int64_t T_in = 7,
            int s0 = 2, int p0 = 0, bool view = false)
        : type(type), K(K), OC(OC), T_in(T_in), s0(s0), p0(p0), view(view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cols;
        if (view) {
            ggml_tensor * base = ggml_new_tensor_1d(ctx, type, K * OC * T_in + 1);
            cols = ggml_view_2d(ctx, base, K * OC, T_in, K * OC * ggml_type_size(type), ggml_type_size(type));
        } else {
            cols = ggml_new_tensor_2d(ctx, type, K * OC, T_in);
        }
        ggml_set_name(cols, "cols");

        ggml_tensor * out = ggml_col2im_1d(ctx, cols, s0, (int) OC, p0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CONV_TRANSPOSE_2D
struct test_conv_transpose_2d : public test_case {
    // Dimensions
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const int stride;
    // Types
    const ggml_type kernel_type;

    std::string vars() override {
        return VARS_TO_STR4(kernel_type, ne_input, ne_kernel, stride);
    }

    double max_nmse_err() override {
        return 5e-4; // The default 1e-7 is too small for Vulkan.
    }

    test_conv_transpose_2d(
        std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
        std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
        int stride = 1,
        ggml_type kernel_type = GGML_TYPE_F16
    ) : ne_input(ne_input), ne_kernel(ne_kernel), stride(stride), kernel_type(kernel_type) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, kernel_type, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_transpose_2d_p0(ctx, kernel, input, stride);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL
struct test_im2col : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    // padding
    const int p0;
    const int p1;
    // dilation
    const int d0;
    const int d1;
    // mode
    const bool is_2D;

    std::string vars() override {
        return VARS_TO_STR12(type_input, type_kernel, dst_type, ne_input, ne_kernel, s0, s1, p0, p1, d0, d1, is_2D);
    }

    test_im2col(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_input = {10, 10, 3, 1}, // [input_width, input_height, input_channels, 1]
            std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [kernel_width, kernel_height, input_channels, 1]
            int s0 = 1, int s1 = 1,
            int p0 = 1, int p1 = 1,
            int d0 = 1, int d1 = 1,
            bool is_2D = true)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), p0(p0), p1(p1), d0(d0), d1(d1), is_2D(is_2D) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col(ctx, kernel, input, s0, s1, p0, p1, d0, d1, is_2D, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_IM2COL_3D
struct test_im2col_3d : public test_case {
    const ggml_type type_input;
    const ggml_type type_kernel;
    const ggml_type dst_type;
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    // stride
    const int s0;
    const int s1;
    const int s2;
    // padding
    const int p0;
    const int p1;
    const int p2;
    // dilation
    const int d0;
    const int d1;
    const int d2;

    const int64_t IC;
    const bool v;

    std::string vars() override {
        return VARS_TO_STR16(type_input, type_kernel, dst_type, ne_input, ne_kernel, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v);
    }

    test_im2col_3d(ggml_type type_input = GGML_TYPE_F32, ggml_type type_kernel = GGML_TYPE_F16, ggml_type dst_type = GGML_TYPE_F32,
                std::array<int64_t, 4> ne_input = {10, 10, 10, 9}, // [OC*IC, KD, KH, KW]
                std::array<int64_t, 4> ne_kernel = {3, 3, 3, 1}, // [N*IC, ID, IH, IW]
                int64_t IC = 3,
                int s0 = 1, int s1 = 1, int s2 = 1,
                int p0 = 1, int p1 = 1, int p2 = 1,
                int d0 = 1, int d1 = 1, int d2 = 1,
                bool v = false)
        : type_input(type_input), type_kernel(type_kernel), dst_type(dst_type), ne_input(ne_input), ne_kernel(ne_kernel), s0(s0), s1(s1), s2(s2), p0(p0), p1(p1), p2(p2), d0(d0), d1(d1), d2(d2), IC(IC), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, type_input, 4, ne_input.data());
        ggml_set_param(input);
        ggml_set_name(input, "input");

        if (v) {
            input = ggml_view_4d(ctx, input, ne_input[0] - 2, ne_input[1] - 2, ne_input[2] - 2, ne_input[3] - 2, input->nb[1], input->nb[2], input->nb[3], 0);
            ggml_set_name(input, "view_of_input");
        }

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_im2col_3d(ctx, kernel, input, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, dst_type);
        ggml_set_name(out, "out");

        return out;
    }
};

// CONV_2D
struct test_conv_2d : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type              type_kernel;
    const int                    stride0;
    const int                    stride1;
    const int                    padding0;
    const int                    padding1;
    const int                    dilation0;
    const int                    dilation1;
    // Whether the inputs are contiguous in the channel dim or the width dim
    const bool                   cwhn;
    const int                    kernel_offset;

    std::string vars() override {
        return VARS_TO_STR11(ne_input, ne_kernel, type_kernel, stride0, stride1, padding0, padding1, dilation0, dilation1, cwhn, kernel_offset);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // KxCRS @ CRSxNPQ = KxNPQ --> KxNPQx(CRS+CRS-1) flops

        // Copied from ggml.c: int64_t ggml_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d)
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };

        int64_t W    = ne_input[0];
        int64_t H    = ne_input[1];
        int64_t KW   = ne_kernel[0];
        int64_t KH   = ne_kernel[1];
        int64_t Cin  = ne_kernel[2];
        int64_t Cout = ne_kernel[3];
        int64_t N    = ne_input[3];
        int64_t OH   = calc_conv_output_size(H, KH, stride0, padding0, dilation0);
        int64_t OW   = calc_conv_output_size(W, KW, stride0, padding0, dilation0);

        int64_t K   = Cout;
        int64_t CRS = Cin * KH * KW;
        int64_t NPQ = N * OH * OW;

        return K * NPQ * (2 * CRS - 1);
    }

    test_conv_2d(std::array<int64_t, 4> ne_input  = { 64, 64, 16, 1 },
                 std::array<int64_t, 4> ne_kernel = { 3, 3, 1, 16 }, ggml_type type_kernel = GGML_TYPE_F32, int stride0 = 1,
                 int stride1 = 1, int padding0 = 0, int padding1 = 0, int dilation0 = 1, int dilation1 = 1, bool cwhn = false,
                 int kernel_offset = 0) :
        ne_input(ne_input),
        ne_kernel(ne_kernel),
        type_kernel(type_kernel),
        stride0(stride0),
        stride1(stride1),
        padding0(padding0),
        padding1(padding1),
        dilation0(dilation0),
        dilation1(dilation1),
        cwhn(cwhn),
        kernel_offset(kernel_offset) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel;
        if (kernel_offset == 0) {
            kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        } else {
            const int64_t nelem = ne_kernel[0] * ne_kernel[1] * ne_kernel[2] * ne_kernel[3];
            ggml_tensor * storage = ggml_new_tensor_1d(ctx, type_kernel, nelem + kernel_offset);
            const size_t element_size = ggml_type_size(type_kernel);
            kernel = ggml_view_4d(ctx, storage, ne_kernel[0], ne_kernel[1], ne_kernel[2], ne_kernel[3],
                                 ne_kernel[0] * element_size, ne_kernel[0] * ne_kernel[1] * element_size,
                                 ne_kernel[0] * ne_kernel[1] * ne_kernel[2] * element_size,
                                 kernel_offset * element_size);
        }
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input  = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input  = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out =
            ggml_conv_2d_direct(ctx, kernel, input, stride0, stride1, padding0, padding1, dilation0, dilation1);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_IM2COL + GGML_OP_MUL_MAT
// the im2col of a BF16 kernel is F32, which puts F32 in src0 and BF16 in src1 of the mul_mat
struct test_conv_1d_dw : public test_case {
    const std::array<int64_t, 4> ne_input;  // T, C
    const std::array<int64_t, 4> ne_kernel; // K, 1, C
    const ggml_type type_kernel;
    const int stride;
    const int padding;
    const int dilation;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_1D_DW";
    }

    std::string vars() override {
        return VARS_TO_STR6(ne_input, ne_kernel, type_kernel, stride, padding, dilation);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_conv_1d_dw(
            std::array<int64_t, 4> ne_input = {64, 16, 1, 1},
            std::array<int64_t, 4> ne_kernel = {3, 1, 16, 1},
            ggml_type type_kernel = GGML_TYPE_F32,
            int stride = 1, int padding = 0, int dilation = 1)
        : ne_input(ne_input), ne_kernel(ne_kernel), type_kernel(type_kernel), stride(stride), padding(padding), dilation(dilation) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_1d_dw(ctx, kernel, input, stride, padding, dilation);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_2D_DW
struct test_conv_2d_dw : public test_case {
    const std::array<int64_t, 4> ne_input;
    const std::array<int64_t, 4> ne_kernel;
    const ggml_type type_kernel;
    const int stride;
    const int padding;
    const int dilation;
    const bool cwhn;

    std::string vars() override {
        return VARS_TO_STR7(ne_input, ne_kernel, type_kernel, stride, padding, dilation, cwhn);
    }

    test_conv_2d_dw(
            std::array<int64_t, 4> ne_input = {64, 64, 16, 1},
            std::array<int64_t, 4> ne_kernel = {3, 3, 1, 16},
            ggml_type type_kernel = GGML_TYPE_F32,
            int stride = 1, int padding = 0, int dilation = 1, bool cwhn = false)
        : ne_input(ne_input), ne_kernel(ne_kernel), type_kernel(type_kernel), stride(stride), padding(padding), dilation(dilation), cwhn(cwhn) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input.data());
        ggml_set_name(input, "input");

        ggml_tensor * kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel.data());
        ggml_set_name(kernel, "kernel");

        if (cwhn) {
            // change memory layout to channel-most-contiguous (CWHN),
            // then permute it back so NE matches the original input
            input = ggml_cont(ctx, ggml_permute(ctx, input, 1, 2, 0, 3));
            input = ggml_permute(ctx, input, 2, 0, 1, 3);
            kernel = ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
            kernel = ggml_permute(ctx, kernel, 3, 2, 0, 1);
        }

        ggml_tensor * out = ggml_conv_2d_dw_direct(
            ctx, kernel, input,
            stride, stride, padding, padding, dilation, dilation);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONV_3D
struct test_conv_3d : public test_case {
    // Logical 5D dimensions
    const int64_t N, IC, ID, IH, IW;
    const int64_t OC, KD, KH, KW;
    // Conv params
    const int s0, s1, s2;
    const int p0, p1, p2;
    const int d0, d1, d2;
    // Types
    const ggml_type type_kernel;
    const int kernel_offset;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONV_3D";
    }

    std::string vars() override {
        return VARS_TO_STR11(N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1) + "," +
               VARS_TO_STR9(s2, p0, p1, p2, d0, d1, d2, type_kernel, kernel_offset);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
            return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
        };
        const int64_t OD = calc_conv_output_size(ID, KD, s2, p2, d2);
        const int64_t OH = calc_conv_output_size(IH, KH, s1, p1, d1);
        const int64_t OW = calc_conv_output_size(IW, KW, s0, p0, d0);

        return (uint64_t)N * OC * OD * OH * OW * std::max<int64_t>(0, 2 * IC * KD * KH * KW - 1);
    }

    test_conv_3d(
        int64_t N, int64_t IC, int64_t ID, int64_t IH, int64_t IW,
        int64_t OC, int64_t KD, int64_t KH, int64_t KW,
        int s0, int s1, int s2,
        int p0, int p1, int p2,
        int d0, int d1, int d2,
        ggml_type type_kernel, int kernel_offset = 0
    ) : N(N), IC(IC), ID(ID), IH(IH), IW(IW),
        OC(OC), KD(KD), KH(KH), KW(KW),
        s0(s0), s1(s1), s2(s2),
        p0(p0), p1(p1), p2(p2),
        d0(d0), d1(d1), d2(d2),
        type_kernel(type_kernel), kernel_offset(kernel_offset) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        // GGML input tensor is packed as [W, H, D, C*N]
        const int64_t ne_input[] = {IW, IH, ID, IC * N};
        ggml_tensor * input = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_input);
        ggml_set_name(input, "input");

        // GGML kernel tensor is packed as [KW, KH, KD, IC*OC]
        const int64_t ne_kernel[] = {KW, KH, KD, IC * OC};
        ggml_tensor * kernel;
        if (kernel_offset == 0) {
            kernel = ggml_new_tensor(ctx, type_kernel, 4, ne_kernel);
        } else {
            ggml_tensor * storage = ggml_new_tensor_1d(ctx, type_kernel, KW * KH * KD * IC * OC + kernel_offset);
            const size_t element_size = ggml_type_size(type_kernel);
            kernel = ggml_view_4d(ctx, storage, KW, KH, KD, IC * OC,
                                 KW * element_size, KW * KH * element_size, KW * KH * KD * element_size,
                                 kernel_offset * element_size);
        }
        ggml_set_name(kernel, "kernel");

        ggml_tensor * out = ggml_conv_3d_direct(ctx, kernel, input, s0, s1, s2, p0, p1, p2, d0, d1, d2, (int)IC, (int)N, (int)OC);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_CONCAT
struct test_concat : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int64_t ne_b_d;
    const int dim;
    const int v; // view (1 << 0: non-cont a (first 3 dim), 1 << 1: non-cont b (first 3 dim), 1 << 2: non-cont a (last 2 dim), 1 << 3: non-cont b (last 2 dim), 1 << 4: transposed b)

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, ne_b_d, dim, v);
    }

    int64_t grad_nmax() override {
        return 40000;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "CONCAT";
    }

    // the weighted loss is linear in a and b, so a large eps is exact and keeps f32 rounding small
    float grad_eps() override {
        return 1.0f;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            // keep weights away from 0 because a near-zero gradient makes the relative error of the grad check blow up
            if (strcmp(t->name, "w") == 0) {
                init_tensor_uniform(t, 1.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    test_concat(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 5, 5},
            int64_t ne_b_d = 5,
            int dim = 2, int v = 0)
        : type(type), ne_a(ne_a), ne_b_d(ne_b_d), dim(dim), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto ne_b = ne_a;
        ne_b[dim] = ne_b_d;
        ggml_tensor * a;
        if (v & 1) {
            auto ne = ne_a; ne[0] *= 2; ne[1] *= 4; ne[2] *= 3;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
            ggml_set_param(a);

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else if (v & 4) {
            auto ne = ne_a; ne[2] *= 2; ne[3] *= 4;
            a = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(a, "a");
            ggml_set_param(a);

            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
            // the transposed b cases target the forward kernel, a grad check of a there takes minutes
            if (!(v & 16)) {
                ggml_set_param(a);
            }
        }
        ggml_tensor * b;
        if (v & 2) {
            auto ne = ne_b; ne[0] *= 3; ne[1] *= 2; ne[2] *= 4;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            ggml_set_param(b);

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else if (v & 8) {
            auto ne = ne_b; ne[2] *= 3; ne[3] *= 2;
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");
            ggml_set_param(b);

            b = ggml_view_4d(ctx, b, ne_b[0], ne_b[1], ne_b[2], ne_b[3], b->nb[1], b->nb[2], b->nb[3], 0);
            ggml_set_name(b, "view_of_b");
        } else if (v & 16) {
            auto ne = ne_b; std::swap(ne[0], ne[1]);
            b = ggml_new_tensor(ctx, type, 4, ne.data());
            ggml_set_name(b, "b");

            b = ggml_transpose(ctx, b);
            ggml_set_name(b, "transpose_of_b");
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_name(b, "b");
            ggml_set_param(b);
        }

        ggml_tensor * out = ggml_concat(ctx, a, b, dim);
        ggml_set_name(out, "out");

        if (mode == MODE_GRAD) {
            // with sum(out) as the loss every element has the same gradient, so a wrong view offset in the
            // backward pass would go unnoticed; random weights make the gradient differ per element
            ggml_tensor * w = ggml_new_tensor(ctx, type, 4, out->ne);
            ggml_set_name(w, "w");
            out = ggml_mul(ctx, out, w);
            ggml_set_name(out, "out_weighted");
        }

        return out;
    }
};

// GGML_OP_ARGSORT
struct test_argsort : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    ggml_sort_order order;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, order);
    }

    test_argsort(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            ggml_sort_order order = GGML_SORT_ORDER_ASC)
        : type(type), ne(ne), order(order) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_argsort(ctx, a, order);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // indices
                std::vector<int> data(ggml_nelements(t));
                for (int i = 0; i < ggml_nelements(t); i++) {
                    data[i] = rand();
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), 0, ne[0]*ne[1]*ne[2]*ne[3] * sizeof(int));
            } else if (t->type == GGML_TYPE_F32) {
                // initialize with unique values to avoid ties
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<float> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = i;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
                }
            } else {
                GGML_ABORT("fatal error");
            }
        }
    }
};

// GGML_OP_TOP_K
struct test_top_k : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int k;
    const bool ties;
    ggml_tensor * input {};

    std::string vars() override {
        return VARS_TO_STR4(type, ne, k, ties);
    }

    test_top_k(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {16, 10, 10, 10},
            int k = 4, bool ties = false)
        : type(type), ne(ne), k(k), ties(ties) {}

    double max_err() override {
        return 0.0;
    }

    // When there are ties, only validate the final result.
    // The logic in err can't handle the sentinel tensors.
    bool run_whole_graph() override { return ties; }

    // the backends may break ties in different ways, but each backend must break them in the same way in each run
    bool deterministic(ggml_backend_t backend) override {
        // TODO: SYCL is not deterministic yet, it gathers the ties with an atomic counter
        const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
        // ROCm and Vulkan have no cub::DeviceTopK, every row goes through their own deterministic paths
        if (strcmp(name, "ROCm") == 0 || strcmp(name, "Vulkan") == 0) {
            return ties;
        }
        if (strcmp(name, "CUDA") != 0 && strcmp(name, "MTL") != 0) {
            return false;
        }
        // CUDA uses cub::DeviceTopK for 1 or 2 rows, which does not guarantee deterministic ties (CCCL <= 3.5)
        return ties && ne[1]*ne[2]*ne[3] > 2;
    }

    // the order in a row is not specified, so compare the sets
    bool same_output(ggml_tensor * t1, ggml_tensor * t2) override {
        std::vector<int32_t> i1(ggml_nelements(t1));
        std::vector<int32_t> i2(ggml_nelements(t2));
        ggml_backend_tensor_get(t1, i1.data(), 0, ggml_nbytes(t1));
        ggml_backend_tensor_get(t2, i2.data(), 0, ggml_nbytes(t2));
        for (size_t r = 0; r < i1.size(); r += k) {
            std::sort(i1.begin() + r, i1.begin() + r + k);
            std::sort(i2.begin() + r, i2.begin() + r + k);
        }
        return i1 == i2;
    }

    double err(const float * a, const float * b, size_t n) override {
        // When there are no ties, we expect the exact same set of indices,
        // but possibly in a different order. When there are ties, the indices
        // can be different but the input values they correspond to should be
        // the same. The logic for ties could work for non-ties, but only for
        // the output tensor, not for the sentinel tensors.
        if (ties) {
            std::vector<float> src(ggml_nelements(input));

            ggml_backend_tensor_get(input, src.data(), 0, ggml_nelements(input) * ggml_type_size(type));

            double diff = 0.0f;

            GGML_ASSERT(n == (size_t)(ggml_nrows(input) * k));
            int64_t cols = input->ne[0];
            std::vector<int32_t> ia(k);
            std::vector<int32_t> ib(k);
            std::vector<float> asrc(k);
            std::vector<float> bsrc(k);
            for (int64_t r = 0; r < ggml_nrows(input); r++) {
                // Convert indices for the row back to integer
                for (int64_t c = 0; c < k; c++) {
                    ia[c] = (int32_t)a[r * k + c];
                    ib[c] = (int32_t)b[r * k + c];
                }
                // The src values for each row should match.
                for (int64_t c = 0; c < k; c++) {
                    asrc[c] = src[r * cols + ia[c]];
                    bsrc[c] = src[r * cols + ib[c]];
                }
                diff += jdst(asrc.data(), bsrc.data(), k);
                // There should be no duplicate indices
                std::sort(ia.begin(), ia.end());
                std::sort(ib.begin(), ib.end());
                if (std::adjacent_find(ia.begin(), ia.end()) != ia.end()) {
                    diff += 1;
                }
                if (std::adjacent_find(ib.begin(), ib.end()) != ib.end()) {
                    diff += 1;
                }
            }
            return diff;
        } else {
            std::vector<int32_t> ia(n);
            std::vector<int32_t> ib(n);

            double diff = 0.0f;

            for (size_t i = 0; i < n; i++) {
                ia[i] = (int32_t) a[i];
                ib[i] = (int32_t) b[i];

                // penalize the result if the data is not integer valued
                diff += std::fabs(a[i] - ia[i]);
                diff += std::fabs(b[i] - ib[i]);
            }

            return diff + jdst(ia.data(), ib.data(), n);
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        // Save 'a' for err()
        input = a;

        ggml_tensor * out = ggml_top_k(ctx, a, k);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            int tie_denom = std::max(1, std::min(10, k / 2));
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    if (ties) {
                        // integer division to introduce duplicates
                        data[i] = i / tie_denom;
                    } else {
                        data[i] = i;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

// top_k over rows like log-probabilities: distinct negative values, fewer
// than k +inf (none for k = 1, so the expected indices are unique) and many
// -inf (masked tokens)
struct test_top_k_inf : public test_top_k {
    test_top_k_inf(std::array<int64_t, 4> ne, int k)
        : test_top_k(GGML_TYPE_F32, ne, k, false) {}

    std::string vars() override {
        return test_top_k::vars() + ",inf=1";
    }

    // compare only the output: the input holds infinities, which err() would
    // read as indices
    bool run_whole_graph() override { return true; }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            for (int64_t r = 0; r < ggml_nrows(t); r++) {
                std::vector<float> data(t->ne[0]);
                for (int i = 0; i < t->ne[0]; i++) {
                    data[i] = -1.0f - i;
                }
                std::shuffle(data.begin(), data.end(), rng);
                const int n_pinf = k / 2;
                for (int i = 0; i < t->ne[0]; i++) {
                    if (i < n_pinf) {
                        data[i] = INFINITY;
                    } else if (i % 3 == 0) {
                        data[i] = -INFINITY;
                    }
                }
                std::shuffle(data.begin(), data.end(), rng);
                ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(float));
            }
        }
    }
};

// MoE router pattern: MUL_MAT[prec=F32] -> SOFT_MAX -> ARGSORT -> VIEW
struct test_moe_router_prec_f32 : public test_case {
    const int64_t k_dim;
    const int64_t n_exp;
    const int64_t n_tok;
    const int64_t top_k;

    test_moe_router_prec_f32(int64_t k_dim = 128, int64_t n_exp = 64, int64_t n_tok = 4, int64_t top_k = 8)
        : k_dim(k_dim), n_exp(n_exp), n_tok(n_tok), top_k(top_k) {}

    std::string vars() override {
        return VARS_TO_STR4(k_dim, n_exp, n_tok, top_k);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "ARGSORT";
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_exp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_tok);
        ggml_set_name(w, "gate_inp_w");
        ggml_set_name(x, "ffn_norm");

        ggml_tensor * logits = ggml_mul_mat(ctx, w, x);
        ggml_prec_set_acc(logits, GGML_PREC_F32);
        ggml_set_name(logits, "router_logits");

        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        ggml_set_name(probs, "router_probs");

        ggml_tensor * sorted = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
        ggml_set_name(sorted, "router_sorted");

        ggml_tensor * top = ggml_view_2d(ctx, sorted, top_k, n_tok, sorted->nb[1], 0);
        ggml_tensor * out = ggml_cont(ctx, top);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "gate_inp_w") == 0) {
                std::vector<float> data(k_dim * n_exp, 0.0f);
                for (int64_t r = 0; r < n_exp; ++r) {
                    data[r * k_dim + (r % k_dim)] = 1.0f + 0.03125f * (float) (r + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "ffn_norm") == 0) {
                std::vector<float> data(k_dim * n_tok);
                for (int64_t tok = 0; tok < n_tok; ++tok) {
                    for (int64_t c = 0; c < k_dim; ++c) {
                        data[tok * k_dim + c] = 1.0f + 0.015625f * (float) ((c + tok * 7) % k_dim);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t), 0);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t);
            }
        }
    }
};

// Two-block pre-norm FFN residual chain: rms_norm -> mul -> mul_mat -> silu -> mul_mat -> add
struct test_ffn_residual_fusion : public test_case {
    const ggml_type wtype;
    const int64_t n_embd;
    const int64_t n_ff;
    const int64_t n_tok;

    test_ffn_residual_fusion(ggml_type wtype = GGML_TYPE_Q4_0, int64_t n_embd = 128, int64_t n_ff = 256, int64_t n_tok = 4)
        : wtype(wtype), n_embd(n_embd), n_ff(n_ff), n_tok(n_tok) {}

    std::string vars() override {
        return VARS_TO_STR4(wtype, n_embd, n_ff, n_tok);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err(ggml_backend_t backend) override {
        return is_htp_backend(backend) ? 5e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor * nw0  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu0  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_ff);
        ggml_tensor * wd0  = ggml_new_tensor_2d(ctx, wtype, n_ff, n_embd);
        ggml_tensor * nw1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_tensor * wu1  = ggml_new_tensor_2d(ctx, wtype, n_embd, n_embd);

        ggml_tensor * cur0 = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, 1e-5f), nw0);
        cur0 = ggml_silu(ctx, ggml_mul_mat(ctx, wu0, cur0));
        cur0 = ggml_mul_mat(ctx, wd0, cur0);
        ggml_tensor * res0 = ggml_add(ctx, cur0, inpL);

        ggml_tensor * cur1 = ggml_mul(ctx, ggml_rms_norm(ctx, res0, 1e-5f), nw1);
        cur1 = ggml_mul_mat(ctx, wu1, cur1);
        ggml_tensor * out = ggml_add(ctx, cur1, res0);
        ggml_set_name(out, "out");
        return out;
    }
};

// qwen4exp QSA indexer top-k fusion: expand per-block scores to cells, add the f16 mask, top-k.
struct test_topk_qsa : public test_case {
    const int64_t n_blocks;
    const int64_t n_kv;
    const int64_t n_tps;
    const int64_t n_stream;
    const int     width;
    ggml_tensor * out {};

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_QSA";
    }

    std::string vars() override {
        return VARS_TO_STR6(n_blocks, n_kv, n_tps, n_stream, width, tied);
    }

    const bool tied;
    test_topk_qsa(int64_t n_blocks = 512, int64_t n_kv = 2048, int64_t n_tps = 2, int64_t n_stream = 1, int width = 1500, bool tied = false)
        : n_blocks(n_blocks), n_kv(n_kv), n_tps(n_tps), n_stream(n_stream), width(width), tied(tied) {}

    double max_err() override { return 0.0; }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        ggml_set_name(score, "score");
        ggml_tensor * cell_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_name(cell_blk, "cell_blk");
        ggml_tensor * kq_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_kv, n_tps, n_stream);
        ggml_set_name(kq_mask, "kq_mask");

        ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
        ggml_tensor * e = ggml_get_rows(ctx, a, cell_blk);
        e = ggml_cont(ctx, ggml_permute(ctx, e, 1, 0, 2, 3));
        ggml_tensor * m = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        e = ggml_add(ctx, e, ggml_reshape_3d(ctx, m, n_kv, n_tps, n_stream));
        out = ggml_top_k(ctx, e, width);
        ggml_set_name(out, "out");
        return out;
    }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return { out }; }

    // distinct mask ramp + small scores keep every cell value unique, so no top-k ties
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> data(ggml_nelements(t));
                for (size_t i = 0; i < data.size(); i++) { data[i] = tied ? (int32_t) ((i % n_kv) * n_blocks / n_kv) : rand() % n_blocks; }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> data(ggml_nelements(t));
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    for (int64_t i = 0; i < n_kv; i++) {
                        data[r * n_kv + i] = ggml_fp32_to_fp16(tied ? 0.0f : (float) i);
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t, 0.0f, 0.5f);
            }
        }
    }

    // top-k output order is unspecified; compare as a set of indices
    double err(const float * a, const float * b, size_t n) override {
        std::vector<int32_t> ia(n), ib(n);
        double diff = 0.0;
        for (size_t i = 0; i < n; i++) {
            ia[i] = (int32_t) a[i];
            ib[i] = (int32_t) b[i];
            diff += std::fabs(a[i] - ia[i]) + std::fabs(b[i] - ib[i]);
        }
        return diff + jdst(ia.data(), ib.data(), n);
    }
};

enum MoeGatingFunc {
    GATING_FUNC_SOFTMAX,
    GATING_FUNC_SIGMOID,
    GATING_FUNC_SOFTMAX_WEIGHT,
    GATING_FUNC_SQRT_SOFTPLUS,
};

struct test_topk_moe : public test_case {
    const std::array<int64_t, 4> ne;
    const int n_expert_used;
    const bool with_norm;
    const bool bias_probs;
    const MoeGatingFunc gating_func;
    const float scale_w;
    const int n_expert_groups;
    ggml_tensor * logits {};
    ggml_tensor * exp_probs_b {};
    const bool norm_bias;
    ggml_tensor * weights {};
    ggml_tensor * selected_experts {};

    test_topk_moe(std::array<int64_t, 4> ne              = { 10, 5, 1, 1 },
                  int                    n_expert_used   = 1,
                  bool                   with_norm       = false,
                  bool                   bias_probs      = false,
                  MoeGatingFunc          gating_func     = GATING_FUNC_SOFTMAX,
                  float                  scale_w         = 0.0f,
                  int                    n_expert_groups = 1,
                  bool                   norm_bias       = false) :
        ne(ne),
        n_expert_used(n_expert_used),
        with_norm(with_norm),
        bias_probs(bias_probs),
        gating_func(gating_func),
        scale_w(scale_w),
        n_expert_groups(n_expert_groups),
        norm_bias(norm_bias) {
        GGML_ASSERT(n_expert_used <= ne[0]);
        GGML_ASSERT(ne[0] % n_expert_groups == 0);
        GGML_ASSERT(n_expert_used <= ne[0] / n_expert_groups);
        GGML_ASSERT(!norm_bias || with_norm);
    }

    std::string vars() override { return VARS_TO_STR8(ne, n_expert_used, with_norm, norm_bias, bias_probs, gating_func, scale_w, n_expert_groups); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "TOPK_MOE";
    }

    bool run_whole_graph() override { return true; }

    // the selection scores (probs plus bias) of a row are a random permutation of a grid, and the experts of
    // the n_group_used best groups move up by half a step, so every expert and group decision is one step
    // apart; the logits are the inverse of the gating function at these scores
    void initialize_tensors(ggml_context * ctx) override {
        const int  n_expert        = ne[0];
        const int  n_exp_per_group = n_expert / n_expert_groups;
        const int  n_group_used    = n_expert_groups / 2;
        const bool softmax         = gating_func == GATING_FUNC_SOFTMAX;

        // softmax probs sum to one, so its grid step and bias scale with 1/n_expert
        const double step = softmax ? 1.0 / ((double) n_expert * n_expert) : 0.5 / n_expert;
        const double bmax = softmax ? 0.125 / n_expert : 0.2;

        std::default_random_engine             rng(std::random_device{}());
        std::uniform_real_distribution<double> dist(-bmax, bmax);

        std::vector<float> bias(n_expert, 0.0f);
        if (exp_probs_b) {
            for (float & v : bias) {
                v = dist(rng);
            }
            ggml_backend_tensor_set(exp_probs_b, bias.data(), 0, ggml_nbytes(exp_probs_b));
        }

        std::vector<int> perm(n_expert);
        for (int i = 0; i < n_expert; ++i) {
            perm[i] = i;
        }

        std::vector<double> rank(n_expert);
        std::vector<int>    score(n_expert_groups);
        std::vector<int>    order(n_expert_groups);
        std::vector<float>  x(ggml_nelements(logits));
        for (int64_t r = 0; r < ggml_nrows(logits); ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int i = 0; i < n_expert; ++i) {
                rank[i] = perm[i];
            }

            if (n_expert_groups > 1) {
                for (int g = 0; g < n_expert_groups; ++g) {
                    const int * grp = perm.data() + g*n_exp_per_group;
                    int         r0  = -1;
                    int         r1  = -1;
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        if (grp[i] > r0) {
                            r1 = r0;
                            r0 = grp[i];
                        } else if (grp[i] > r1) {
                            r1 = grp[i];
                        }
                    }
                    score[g] = r0 + r1;
                    order[g] = g;
                }
                std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                for (int k = 0; k < n_group_used; ++k) {
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        rank[order[k]*n_exp_per_group + i] += 0.5;
                    }
                }
            }

            // probs = scores - bias, with softmax probs shifted to sum to one
            double c = 0.25;
            if (softmax) {
                double sum = 0.0;
                for (int i = 0; i < n_expert; ++i) {
                    sum += rank[i]*step - bias[i];
                }
                c = (1.0 - sum) / n_expert;
            }

            float * row = x.data() + r*n_expert;
            for (int i = 0; i < n_expert; ++i) {
                const double p = c + rank[i]*step - bias[i];
                row[i] = gating_func == GATING_FUNC_SOFTMAX       ? std::log(p) :
                         gating_func == GATING_FUNC_SIGMOID       ? std::log(p / (1.0 - p)) :
                         gating_func == GATING_FUNC_SQRT_SOFTPLUS ? std::log(std::expm1(p*p)) :
                                                                    p;
            }
        }
        ggml_backend_tensor_set(logits, x.data(), 0, ggml_nbytes(logits));

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const ggml_tensor * src = t->view_src ? t->view_src : t;
            if (src != logits && src != exp_probs_b) {
                init_tensor_uniform(t);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int n_expert = ne[0];
        const int n_tokens = ne[1];
        const int n_exp_per_group = n_expert / n_expert_groups;
        const int n_group_used = n_expert_groups / 2;

        logits      = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne.data());
        exp_probs_b = nullptr;
        ggml_tensor * probs            =
            (gating_func == GATING_FUNC_SOFTMAX) ? ggml_soft_max(ctx, logits) :
            (gating_func == GATING_FUNC_SIGMOID) ? ggml_sigmoid(ctx, logits) :
            (gating_func == GATING_FUNC_SQRT_SOFTPLUS) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
        ggml_set_name(probs, "probs");

        ggml_tensor * selection_probs = probs;
        if (bias_probs) {
            exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]);
            ggml_set_name(exp_probs_b, "exp_probs_b");
            selection_probs = ggml_add(ctx, probs, exp_probs_b);
            ggml_set_name(selection_probs, "selection_probs");
        }

        if (n_expert_groups > 1) {
            ggml_tensor * selection_groups = ggml_reshape_3d(ctx, selection_probs, n_exp_per_group, n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

            ggml_tensor * group_scores = ggml_argsort_top_k(ctx, selection_groups, 2); // [2, n_expert_groups, n_tokens]
            group_scores = ggml_get_rows(ctx, ggml_reshape_4d(ctx, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

            group_scores = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
            group_scores = ggml_reshape_2d(ctx, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

            ggml_tensor * expert_groups = ggml_argsort_top_k(ctx, group_scores, n_group_used); // [n_group_used, n_tokens]
            ggml_set_name(expert_groups, "ffn_moe_group_topk");

            selection_probs = ggml_get_rows(ctx, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
            selection_probs = ggml_set_rows(ctx, ggml_fill(ctx, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
            selection_probs = ggml_reshape_2d(ctx, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
            ggml_set_name(selection_probs, "ffn_moe_probs_masked");
        }

        selected_experts = ggml_argsort_top_k(ctx, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        ggml_set_name(selected_experts, "selected_experts");

        weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), selected_experts); // [1, n_expert_used, n_tokens]
        ggml_set_name(weights, "weights");

        if (gating_func == GATING_FUNC_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx, weights);  // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (with_norm) {
            weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights); // [1, n_tokens]
            ggml_set_name(weights_sum, "weights_sum");

            if (norm_bias) {
                weights_sum = ggml_scale_bias(ctx, weights_sum, 1.0f, 1e-20f);
            } else {
                weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
            }
            weights = ggml_div(ctx, weights, weights_sum); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
        }

        if (scale_w) {
            weights = ggml_scale(ctx, weights, scale_w);
        }

        ggml_set_name(weights, "weights");
        return weights;
    }
    // Verify two outputs
    std::vector<ggml_tensor *> fusion_test_nodes() override { return { selected_experts, weights }; }

    // allow output in arbitrary order
    double err(const float * a, const float * b, size_t n) override {
        std::vector<float> a2(n);
        std::vector<float> b2(n);
        for (size_t i = 0; i < n; ++i) {
            a2[i] = a[i];
            b2[i] = b[i];
        }
        std::sort(a2.begin(), a2.end());
        std::sort(b2.begin(), b2.end());
        return nmse(a2.data(), b2.data(), n);
    }
};

struct test_moe_reduce : public test_case {
    const int64_t n_embd;
    const int64_t n_expert_used;
    const int64_t n_tokens;
    const bool unaligned_experts;
    const bool with_expert_scale;
    const bool interleaved_views_adds;
    const ggml_type type; // type of the experts (the MUL_MAT_ID result)

    test_moe_reduce(
            int64_t n_embd, int64_t n_expert_used, int64_t n_tokens,
            bool unaligned_experts = false, bool with_expert_scale = false, bool interleaved_views_adds = false,
            ggml_type type = GGML_TYPE_F32) :
        n_embd(n_embd), n_expert_used(n_expert_used), n_tokens(n_tokens),
        unaligned_experts(unaligned_experts), with_expert_scale(with_expert_scale),
        interleaved_views_adds(interleaved_views_adds), type(type) {}

    std::string vars() override {
        std::string s = VARS_TO_STR6(n_embd, n_expert_used, n_tokens, unaligned_experts, with_expert_scale, interleaved_views_adds);
        if (type != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MOE_REDUCE";
    }

    double max_nmse_err() override {
        // BF16: the fused CUDA kernel rounds the F32 sum once, the CPU rounds every product and partial sum
        return type == GGML_TYPE_BF16 ? 1e-4 : test_case::max_nmse_err();
    }

    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * experts;
        if (unaligned_experts) {
            const size_t ts = ggml_type_size(type);
            ggml_tensor * storage = ggml_new_tensor_1d(
                ctx, type, n_embd * n_expert_used * n_tokens + 1);
            ggml_set_name(storage, "experts_storage");
            experts = ggml_view_3d(ctx, storage, n_embd, n_expert_used, n_tokens,
                n_embd * ts, n_embd * n_expert_used * ts, ts);
        } else {
            experts = ggml_new_tensor_3d(ctx, type, n_embd, n_expert_used, n_tokens);
        }
        ggml_set_name(experts, "experts");
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
        ggml_set_name(weights, "weights");

        ggml_tensor * scaled = experts;
        if (with_expert_scale) {
            ggml_tensor * expert_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_expert_used, n_tokens);
            ggml_set_name(expert_scale, "expert_scale");
            scaled = ggml_mul(ctx, experts, expert_scale);
            ggml_set_name(scaled, "scaled_experts");
        }

        ggml_tensor * weighted = ggml_mul(ctx, scaled, weights);
        ggml_set_name(weighted, "weighted_experts");

        std::vector<ggml_tensor *> views(n_expert_used);
        for (int64_t expert = 0; expert < n_expert_used; ++expert) {
            views[expert] = ggml_view_2d(
                ctx, weighted, n_embd, n_tokens, weighted->nb[2], expert * weighted->nb[1]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, views[expert]);
            }
        }

        ggml_tensor * out = views[0];
        for (int64_t expert = 1; expert < n_expert_used; ++expert) {
            out = ggml_add(ctx, out, views[expert]);
            if (!interleaved_views_adds && mode == MODE_TEST) {
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_set_name(out, "moe_reduce");
        return out;
    }
};

// mul_mat with src1 in [0, 1]: a zero-mean src1 hides errors in the zero point or the min of a quantized src0
struct test_mul_mat_pos : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=[0,1]";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_F32) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// mul_mat with 4-bit src1 requested by the graph (GGML_PREC_Q4): the FP4 W4A4 path also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_src1_q4 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=q4";
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }
};

// mul_mat with 4-bit src1 and the src1 rows scaled by 1, 5, ..., 25 (period 7): with a src1 scale per row (FP4 W4A4) the scale of a wrong row changes the result.
// Period 7 does not divide the row offsets of other channels and samples for the shapes used here, so a wrong channel or sample also changes it.
struct test_mul_mat_rows_scaled : public test_mul_mat_src1_q4 {
    using test_mul_mat_src1_q4::test_mul_mat_src1_q4;

    std::string vars() override {
        return test_mul_mat_src1_q4::vars() + ",src1_rows=x1..x25";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] *= 1.0f + 4.0f*((int64_t) i / t->ne[0] % 7);
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

// mul_mat with the default src1 precision and at most 8 columns: CUDA keeps 8-bit src1 there (MMVQ or few-row MMQ W4A8), so the W4A8 tolerance applies also on Blackwell.
// Checks that the default does not switch to 4-bit src1.
struct test_mul_mat_8bit_default : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1_prec=default_8bit";
    }

    double max_nmse_err(ggml_backend_t backend) override {
        GGML_UNUSED(backend);
        GGML_ASSERT(n <= 8);
        return test_mul_mat::max_nmse_err();
    }
};

// mul_mat with the src1 values scaled by 2^(r % 3 + u % 3), r the src1 row and u the block of 256 values in the row.
// CUDA few-row MMQ for F8_E4M3 converts src1 to F16 with a power of 2 scale per 256 values and src1 row. With these values the scales differ, so a wrong or missing scale changes the result.
struct test_mul_mat_src1_pow2 : public test_mul_mat {
    using test_mul_mat::test_mul_mat;

    std::string vars() override {
        return test_mul_mat::vars() + ",src1=x2^(r%3+u%3)";
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t);
            if (std::string(ggml_get_name(t)) != "b") {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < data.size(); ++i) {
                const int64_t r = (int64_t) i / t->ne[0];
                const int64_t u = (int64_t) i % t->ne[0] / 256;
                data[i] = ldexpf(data[i], (int) (r % 3 + u % 3));
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
};

enum mul_mat_add_mode {
    MUL_MAT_ADD_MM_RES,     // mm + res
    MUL_MAT_ADD_RES_MM,     // res + mm
    MUL_MAT_ADD_ROW,        // mm + a one-row res, which a same-shape fusion must leave alone
    MUL_MAT_ADD_RES_INPLACE, // res += mm
    MUL_MAT_ADD_B_INPLACE,   // b += mm: the sum overwrites the mat-mul input (m == k)
    MUL_MAT_ADD_MM_MM,       // mm2 + mm: the residual is itself a mat-mul output, so both operands are MUL_MAT
};

static std::string var_to_str(mul_mat_add_mode mode) {
    switch (mode) {
        case MUL_MAT_ADD_MM_RES:      return "mm+res";
        case MUL_MAT_ADD_RES_MM:      return "res+mm";
        case MUL_MAT_ADD_ROW:         return "mm+row";
        case MUL_MAT_ADD_RES_INPLACE: return "res+=mm";
        case MUL_MAT_ADD_B_INPLACE:   return "b+=mm";
        case MUL_MAT_ADD_MM_MM:       return "mm2+mm";
    }
    return "unknown";
}

// mul_mat followed by an add of a residual, which backends may fuse into the mat-mul
struct test_mul_mat_add : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const mul_mat_add_mode mode;
    const ggml_type type_dst; // type of the mat-mul results
    const ggml_type type_res; // type of the residual

    test_mul_mat_add(ggml_type type_a, int64_t m, int64_t n, int64_t k, mul_mat_add_mode mode = MUL_MAT_ADD_MM_RES,
            ggml_type type_dst = GGML_TYPE_F32, ggml_type type_res = GGML_TYPE_F32)
        : type_a(type_a), m(m), n(n), k(k), mode(mode), type_dst(type_dst), type_res(type_res) {
        GGML_ASSERT(mode != MUL_MAT_ADD_B_INPLACE || m == k);
    }

    std::string vars() override {
        std::string s = VARS_TO_STR5(type_a, m, n, k, mode);
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        if (type_res != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_res);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_ADD";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, type_a,        k, m);
        ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * res = ggml_new_tensor_2d(ctx, type_res, m, mode == MUL_MAT_ADD_ROW ? 1 : n);

        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * mm  = ggml_mul_mat(ctx, a, b);
        ggml_tensor * out = nullptr;
        switch (mode) {
            case MUL_MAT_ADD_MM_RES:
            case MUL_MAT_ADD_ROW:         out = ggml_add(ctx, mm, res);         break;
            case MUL_MAT_ADD_RES_MM:      out = ggml_add(ctx, res, mm);         break;
            case MUL_MAT_ADD_RES_INPLACE: out = ggml_add_inplace(ctx, res, mm); break;
            case MUL_MAT_ADD_B_INPLACE:   out = ggml_add_inplace(ctx, b, mm);   break;
            case MUL_MAT_ADD_MM_MM:
                {
                    ggml_tensor * a2  = ggml_new_tensor_2d(ctx, type_a, k, m);
                    ggml_tensor * mm2 = ggml_mul_mat(ctx, a2, b);
                    out = ggml_add(ctx, mm2, mm);
                } break;
        }
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        ggml_set_name(out, "out");

        return out;
    }
};

// A mul_mat followed by a chain of elementwise ops (bias, activation, gate, ...), which a backend
// may fuse into the mat-mul. Each entry of ops is one of:
// - add, sub, mul, div: x op o, with a new operand o; rsub and rdiv compute o - x and o / x
// - scale, reshape, or the name of a unary op
// - the name of a GLU op (split form), with x as the activated input, or with a "b:" prefix as
//   the multiplier
// - set_rows or set_rows_f32 (last): store the columns of x as rows of an f16 or f32 tensor
struct test_mul_mat_epilogue : public test_case {
    const ggml_type type_a;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::vector<std::string> ops;
    const ggml_type type_operand;
    const bool broadcast; // the operands have one column, which is broadcast to all n
    // The weight scale: 0 none, 1 one value, 2 one per row, 3 one per row in a strided view. The
    // mat-vec applies 1 and 2 before the epilogue; 3 is applied by a later dispatch.
    const int weight_scale;

    test_mul_mat_epilogue(ggml_type type_a, int64_t m, int64_t n, int64_t k, std::vector<std::string> ops,
                          ggml_type type_operand = GGML_TYPE_F32, bool broadcast = false, int weight_scale = 0)
        : type_a(type_a), m(m), n(n), k(k), ops(std::move(ops)), type_operand(type_operand), broadcast(broadcast),
          weight_scale(weight_scale) {}

    std::string vars() override {
        std::string chain;
        for (const std::string & op : ops) {
            chain += (chain.empty() ? "" : "+") + op;
        }
        return VARS_TO_STR8(type_a, m, n, k, chain, type_operand, broadcast, weight_scale);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_EPILOGUE";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // The rounding error of the mat-mul (e.g. of f16 weights) grows with the size of its results,
        // and exp turns it into a relative error of the same size. So with exp the inputs are smaller,
        // which keeps the results near 1.
        const float range = std::find(ops.begin(), ops.end(), "exp") != ops.end() ? 0.25f : 1.0f;
        const bool rdiv = std::find(ops.begin(), ops.end(), "rdiv") != ops.end();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I64) {
                // distinct destination rows for set_rows
                std::vector<int64_t> rows(ggml_nelements(t));
                for (size_t i = 0; i < rows.size(); ++i) {
                    rows[i] = 2 * i + 1;
                }
                ggml_backend_tensor_set(t, rows.data(), 0, ggml_nbytes(t));
                continue;
            }
            // keep the operands away from zero, since some ops divide by them
            if (strncmp(t->name, "operand", 7) == 0) {
                init_tensor_uniform(t, 0.5f, 1.0f);
            } else if (rdiv) {
                // The matmul is the denominator. Positive inputs prevent cancellation.
                init_tensor_uniform(t, 0.125f, 0.25f);
            } else {
                init_tensor_uniform(t, -range, range);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * s = nullptr;
        if (weight_scale == 1) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (weight_scale == 2) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
        } else if (weight_scale == 3) {
            // every other float of a [2, m] tensor (from the start, since Vulkan binds the scale unaligned)
            s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, m);
            s = ggml_view_2d(ctx, s, 1, m, s->nb[1], 0);
            s = ggml_permute(ctx, s, 1, 0, 2, 3);
        }
        ggml_tensor * x = ggml_mul_mat_ext(ctx, a, b, s, nullptr);

        for (const std::string & op : ops) {
            if (op == "reshape") {
                // [m, n] -> [m, 1, n], like the GDN gate projections
                x = ggml_reshape_3d(ctx, x, x->ne[0], 1, ggml_nelements(x) / x->ne[0]);
                continue;
            }
            if (op == "sqr") {
                x = ggml_sqr(ctx, x);
                continue;
            }
            if (op == "scale") {
                x = ggml_scale_bias(ctx, x, 0.75f, 0.25f);
                continue;
            }
            if (op == "set_rows" || op == "set_rows_f32") {
                ggml_tensor * dst  = ggml_new_tensor_4d(ctx, op == "set_rows" ? GGML_TYPE_F16 : GGML_TYPE_F32,
                                                        x->ne[0], 2 * x->ne[1] + 1, x->ne[2], x->ne[3]);
                ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, x->ne[1], x->ne[2], x->ne[3]);
                x = ggml_set_rows(ctx, dst, x, rows);
                continue;
            }
            ggml_unary_op unary = GGML_UNARY_OP_COUNT;
            for (int u = 0; u < GGML_UNARY_OP_COUNT; ++u) {
                std::string name = ggml_unary_op_name((ggml_unary_op) u);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == op) {
                    unary = (ggml_unary_op) u;
                }
            }
            if (unary != GGML_UNARY_OP_COUNT) {
                x = ggml_unary(ctx, x, unary);
                continue;
            }
            const bool x_is_b = op.rfind("b:", 0) == 0;
            const std::string glu_name = x_is_b ? op.substr(2) : op;
            ggml_glu_op glu = GGML_GLU_OP_COUNT;
            for (int g = 0; g < GGML_GLU_OP_COUNT; ++g) {
                std::string name = ggml_glu_op_name((ggml_glu_op) g);
                std::transform(name.begin(), name.end(), name.begin(), ::tolower);
                if (name == glu_name) {
                    glu = (ggml_glu_op) g;
                }
            }
            if (glu != GGML_GLU_OP_COUNT) {
                ggml_tensor * o = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, x->ne);
                ggml_set_name(o, "glu_operand");
                ggml_tensor * a = x_is_b ? o : x;
                ggml_tensor * b = x_is_b ? x : o;
                x = glu == GGML_GLU_OP_SWIGLU_OAI ? ggml_swiglu_oai(ctx, a, b, 1.702f, 7.0f) : ggml_glu_split(ctx, a, b, glu);
                continue;
            }
            int64_t ne[GGML_MAX_DIMS] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
            if (broadcast) {
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    ne[d] = 1;
                }
            }
            ggml_tensor * o = ggml_new_tensor(ctx, type_operand, GGML_MAX_DIMS, ne);
            ggml_set_name(o, "operand");
            if      (op == "add")  { x = ggml_add(ctx, x, o); }
            else if (op == "sub")  { x = ggml_sub(ctx, x, o); }
            else if (op == "mul")  { x = ggml_mul(ctx, x, o); }
            else if (op == "div")  { x = ggml_div(ctx, x, o); }
            else if (op == "rsub") { x = ggml_sub(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else if (op == "rdiv") { x = ggml_div(ctx, ggml_cast(ctx, ggml_repeat(ctx, o, x), GGML_TYPE_F32), x); }
            else { GGML_ABORT("unknown op %s", op.c_str()); }
        }
        ggml_set_name(x, "out");
        return x;
    }
};

// Mat-vecs whose result is split into parts (slices, permutations) that are processed and stored
// separately, as when a fused projection is split up afterwards. A backend may fuse each part's ops
// into the mat-vec.
struct test_mul_mat_branches : public test_case {
    const ggml_type type_a;
    const int64_t n;
    const std::string pattern;
    std::vector<ggml_tensor *> outputs;

    test_mul_mat_branches(ggml_type type_a, int64_t n, std::string pattern)
        : type_a(type_a), n(n), pattern(std::move(pattern)) {}

    std::string vars() override { return VARS_TO_STR3(type_a, n, pattern); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_BRANCHES";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    double max_nmse_err() override {
        // with a quantized a, the CPU also quantizes b, which shows with k = 256 (also unfused)
        return ggml_is_quantized(type_a) ? 2e-3 : 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t k = 256;
        outputs.clear();
        auto output = [&](ggml_tensor * t, const char * name) {
            ggml_set_name(t, name);
            outputs.push_back(t);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        if (pattern == "permute") {
            // per-head projections [m, n, h] made contiguous as [m, h, n] (MLA)
            const int64_t m = 64, h = 6;
            ggml_tensor * a = ggml_new_tensor_3d(ctx, type_a, k, m, h);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, h);
            ggml_tensor * x = ggml_mul_mat(ctx, a, b);
            return output(ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)), "out");
        }
        const int64_t m = 160;
        ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, k, m);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * x = ggml_mul_mat(ctx, a, b);
        const size_t f = sizeof(float);
        if (pattern == "slices") {
            // split like Mamba-2's in_proj into z | xbc | dt, where xbc is read by an op that
            // can't be fused
            output(ggml_cont(ctx, ggml_view_2d(ctx, x, 64, n, x->nb[1], 0)), "z");
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            output(ggml_add(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, 16, n, x->nb[1], 144 * f)), bias), "dt");
            return output(ggml_sin(ctx, ggml_view_2d(ctx, x, 80, n, x->nb[1], 64 * f)), "out");
        }
        if (pattern == "heads") {
            // per-head slices of a [128 + 32, n] projection, viewed as strided [32, 4, n] and made contiguous
            output(ggml_cont(ctx, ggml_view_3d(ctx, x, 32, 4, n, 32 * f, x->nb[1], 0)), "q");
            return output(ggml_cont(ctx, ggml_view_2d(ctx, x, 32, n, x->nb[1], 128 * f)), "out");
        }
        if (pattern == "cpy") {
            // copied into a strided f16 view of a bigger tensor, like a cache
            ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * m, n + 1);
            ggml_tensor * view  = ggml_view_2d(ctx, cache, m, n, cache->nb[1], m * ggml_type_size(GGML_TYPE_F16));
            ggml_tensor * o     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_cpy(ctx, ggml_add(ctx, x, o), view), "out");
        }
        if (pattern == "inplace") {
            // an in-place op, whose output is a view of x
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_add_inplace(ctx, ggml_scale(ctx, x, 0.5f), o), "out");
        }
        if (pattern == "cpy_transposed") {
            // copied into a transposed view
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m);
            return output(ggml_cpy(ctx, x, ggml_transpose(ctx, dst)), "out");
        }
        if (pattern == "concat_conv") {
            // the conv input of a Mamba or GDN layer: the state, followed by xbc transposed, along dim 0
            ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 128);
            ggml_tensor * xbc   = ggml_transpose(ctx, ggml_view_2d(ctx, x, 128, n, x->nb[1], 0));
            return output(ggml_concat(ctx, state, xbc, 0), "out");
        }
        if (pattern == "concat_rows") {
            // x first, then the other rows; x is the bigger part, so some threads copy nothing
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, 2);
            ggml_tensor * o    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            return output(ggml_concat(ctx, ggml_add(ctx, x, o), rows, 1), "out");
        }
        if (pattern == "multi_use") {
            // a value that is also read by another node, so it is stored and also processed further
            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
            ggml_tensor * y = ggml_add(ctx, x, o);
            output(ggml_mul(ctx, y, o), "z");
            return output(ggml_sin(ctx, y), "out");
        }
        GGML_ABORT("unknown pattern %s", pattern.c_str());
    }
};

// Graphs where fusing nodes would be wrong or tricky, mostly because outputs share memory with inputs
// or with each other. A backend must give the same result as without fusion, or not fuse.
struct test_epilogue_alias : public test_case {
    const std::string mode;
    std::vector<ggml_tensor *> outputs;

    test_epilogue_alias(std::string mode) : mode(std::move(mode)) {}

    std::string vars() override { return VARS_TO_STR1(mode); }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "EPILOGUE_ALIAS";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return outputs; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        outputs.clear();
        ggml_tensor * out = nullptr;
        if (mode == "scatter") {
            // set_rows(b, relu(a) * b, reversed rows) writes rows of b that other threads still read.
            // With many long rows, the threads that write the last rows run before the ones that read
            // them, so the race shows.
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 64);
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 64);
            ggml_set_name(ids, "ids");
            out = ggml_set_rows(ctx, b, ggml_mul(ctx, ggml_relu(ctx, a), b), ids);
        } else if (mode == "double_store") {
            // two copies into the same tensor; the second copy's values must remain
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * c = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, x->nb[1]), d);
            out = ggml_cpy(ctx, ggml_view_1d(ctx, x, 64, 0), c);
        } else if (mode == "empty_concat") {
            // an empty anchor
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 0, 4);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "reshape_rms") {
            // add, reshape to one row, rms_norm: the add's rows differ from the norm's row
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1024);
            ggml_tensor * x = ggml_scale(ctx, ggml_reshape_1d(ctx, ggml_add(ctx, a, b), 512 * 1024), 0.5f);
            out = ggml_rms_norm(ctx, x, 1e-6f);
        } else if (mode == "concat_rms") {
            // add, concat, rms_norm: the concat makes the norm's row longer than the add's
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            out = ggml_rms_norm(ctx, ggml_concat(ctx, ggml_add(ctx, a, b), c, 0), 1e-6f);
        } else if (mode == "inplace_branch") {
            // one branch scales x in place, and another branch then reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_scale(ctx, x, 3.0f);
        } else if (mode == "inplace_reader") {
            // a branch scales x in place, and a later node reads x, which must be the scaled value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * y = ggml_relu(ctx, ggml_scale_inplace(ctx, x, 5.0f));
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_sum_rows(ctx, x);
        } else if (mode == "empty_concat_operand") {
            // a concat whose other part is empty (only Vulkan validation shows a wrong binding)
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 0);
            out = ggml_concat(ctx, ggml_relu(ctx, a), b, 0);
        } else if (mode == "empty_view_concat") {
            // an empty view of the anchor's value
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
            ggml_tensor * x = ggml_relu(ctx, a);
            out = ggml_concat(ctx, ggml_view_1d(ctx, x, 0, 0), b, 0);
        } else if (mode == "matvec_cpy_misaligned" || mode == "matvec_id_cpy_misaligned") {
            // a mat-vec's result copied to a view at an unaligned byte offset
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 1);
            ggml_tensor * x = nullptr;
            if (mode == "matvec_cpy_misaligned") {
                x = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64), b);
            } else {
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
                ggml_set_name(ids, "ids");
                x = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 64, 4), b, ids);
                ggml_set_name(x->src[0], "copy_weights");
                ggml_set_name(b, "copy_input");
            }
            ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 65);
            out = ggml_cpy(ctx, x, ggml_view_1d(ctx, d, 64, sizeof(float)));
        } else if (mode == "rope_ff_alias") {
            // rope's result copied over its own frequency factors, which every row reads. With many
            // rows, some threads read them after others have overwritten them, so the race shows.
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 64, 64);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
            ggml_tensor * ff  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128 * 64 * 64);
            ggml_set_name(pos, "pos");
            ggml_set_name(ff, "ff");
            ggml_tensor * r = ggml_rope_ext(ctx, x, pos, ff, 128, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_cpy(ctx, r, ff);
        } else if (mode == "branch_store_operand") {
            // in graph order, y reads b before the copy overwrites it; the copy's branch is found first
            ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * x = ggml_relu(ctx, a);
            ggml_tensor * v = ggml_scale(ctx, x, 2.0f);
            ggml_build_forward_expand(gf, v);
            ggml_tensor * y = ggml_mul(ctx, x, b);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
            out = ggml_cpy(ctx, v, b);
        } else if (mode == "permuted_view") {
            // An in-place add into a permuted tensor ends the trunk, so a view of the result's memory
            // isn't a range of the trunk's elements. The view has a reader outside the fusion.
            ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 64);
            ggml_tensor * x = ggml_add_inplace(ctx, ggml_permute(ctx, t, 0, 2, 1, 3), ggml_add(ctx, a, b));
            ggml_tensor * v = ggml_view_1d(ctx, x, 1024, 0);
            out = ggml_scale(ctx, v, 2.0f);
            ggml_build_forward_expand(gf, out);
            ggml_tensor * y = ggml_sum_rows(ctx, v);
            ggml_set_name(y, "y");
            outputs.push_back(y);
            ggml_build_forward_expand(gf, y);
        }
        ggml_set_name(out, "out");
        outputs.push_back(out);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue; // e.g. a copy's result: initializing it would overwrite the tensor it views
            }
            if (t->type == GGML_TYPE_I64) {
                std::vector<int64_t> ids(t->ne[0]);
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    ids[i] = t->ne[0] - 1 - i;
                }
                ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
            } else if (t->type == GGML_TYPE_I32) {
                // an expert id, or a position
                std::vector<int32_t> v(ggml_nelements(t), strcmp(t->name, "pos") == 0 ? 3 : 1);
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "copy_weights") == 0 || strcmp(t->name, "copy_input") == 0) {
                // The input selects column zero. Each weight row produces its exact 1-based row number.
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (int64_t row = 0; row < ggml_nrows(t); ++row) {
                    data[row * t->ne[0]] = float(row + 1);
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "ff") == 0) {
                init_tensor_uniform(t, 1.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

struct test_mul_mat_fusion : public test_case {
    const ggml_type type;
    const ggml_glu_op glu_op;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const bool use_id;
    const int n_mats;
    const int n_used;
    const bool b;        // broadcast b matrix (only for use_id)
    const bool with_bias;
    const bool with_gate;
    const bool with_lane_scale;
    std::array<int64_t, 2> batch_dims;
    const bool skip; // set some ids to a negative value (only for use_id)
    const ggml_type type_b; // type of the input
    const ggml_type type_dst; // type of the mat-mul results

    test_mul_mat_fusion(ggml_type type, ggml_glu_op op, int64_t m, int64_t n, int64_t k,
                        bool use_id = false, int n_mats = 1, int n_used = 1, bool b = false, bool with_bias = false, bool with_gate = true,
                        bool with_lane_scale = false, std::array<int64_t, 2> batch_dims = {4, 2}, bool skip = false,
                        ggml_type type_b = GGML_TYPE_F32, ggml_type type_dst = GGML_TYPE_F32)
    : type(type), glu_op(op), m(m), n(n), k(k), use_id(use_id), n_mats(n_mats), n_used(n_used), b(b), with_bias(with_bias),
        with_gate(with_gate), with_lane_scale(with_lane_scale), batch_dims(batch_dims), skip(skip), type_b(type_b), type_dst(type_dst) {
        if (use_id) {
            GGML_ASSERT(n_used <= n_mats);
        }
    }

    std::string vars() override {
        std::string s = VARS_TO_STR14(type, glu_op, m, n, k, use_id, n_mats, n_used, b, with_bias, with_gate, with_lane_scale, batch_dims, skip);
        if (type_b != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_b);
        }
        if (type_dst != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_dst);
        }
        return s;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION";
    }

    bool run_whole_graph() override { return true; }
    bool use_weight_context() override { return use_id && (with_lane_scale || ggml_needs_scale(type)); }

    ggml_tensor * build_gate(ggml_context * ctx, ggml_tensor * ffn_gate, ggml_tensor * ffn_up) {
        ggml_tensor * out = nullptr;
        if (with_gate) {
            if (glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                out = ggml_swiglu_oai(ctx, ffn_gate, ffn_up, alpha, limit);
            } else if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
                constexpr float limit = 10.0f;
                out                   = ggml_swiglu_clamp(ctx, ffn_gate, ffn_up, limit);
            } else {
                out = ggml_glu_split(ctx, ffn_gate, ffn_up, glu_op);
            }
        }
        return out;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(!use_weight_context());
        return build_graph(ctx, nullptr);
    }

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_set_compute_type(ctx, type_dst);
        ggml_tensor * out = build_graph_impl(ctx, ctx_weights);
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
        return out;
    }

    ggml_tensor * build_graph_impl(ggml_context * ctx, ggml_context * ctx_weights) {
        if (!use_id) {
            const int              channels = batch_dims[0];
            const int              samples  = batch_dims[1];
            std::array<int64_t, 4> ne       = { k, m, channels, samples };
            std::array<int64_t, 4> ne0      = { k, n, channels, samples };

            ggml_tensor * cur  = ggml_new_tensor(ctx, type_b, 4, ne.data());
            ggml_tensor * gate = with_gate ? ggml_new_tensor(ctx, type, 4, ne0.data()) : nullptr;
            ggml_tensor * up   = ggml_new_tensor(ctx, type, 4, ne0.data());

            auto build_lane_up = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(up->type))
                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_tensor * ffn_up = ggml_mul_mat_ext(ctx, up, cur, scale, nullptr);
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne = { ffn_up->ne[0], 1, channels, samples };
                    ggml_tensor * up_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_up = ggml_add(ctx, ffn_up, up_bias);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(gate->type))
                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_tensor * ffn_gate = ggml_mul_mat_ext(ctx, gate, cur, scale, nullptr);
                if (with_bias) {
                    std::array<int64_t, 4> bias_ne   = { ffn_gate->ne[0], 1, channels, samples };
                    ggml_tensor * gate_bias = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias_ne.data());
                    ffn_gate = ggml_add(ctx, ffn_gate, gate_bias);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> bias2_ne   = { out->ne[0], 1, channels, samples };
            ggml_tensor * bias2 = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, bias2_ne.data());
            out = ggml_add(ctx, out, bias2);

            ggml_set_name(out, "out");
            return out;
        } else {
            ggml_tensor * gates = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ups   = ggml_new_tensor_3d(ctx, type, k, n, n_mats);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mats, m);

            if (n_used != n_mats) {
                ids = ggml_view_2d(ctx, ids, n_used, m, ids->nb[1], 0);
            }

            ggml_tensor * cur = ggml_new_tensor_3d(ctx, type_b, k, this->b ? 1 : n_used, m);
            ggml_set_name(cur, "cur");

            auto build_lane_up = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(ups->type))
                    ? ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats) : nullptr;
                ggml_tensor * ffn_up = ggml_mul_mat_id_ext(ctx, ups, cur, ids, scale, nullptr);
                if (with_bias) {
                    ggml_tensor * up_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_up->ne[0], n_mats);
                    ffn_up = ggml_add_id(ctx, ffn_up, up_bias_param, ids);
                }
                return ffn_up;
            };

            auto build_lane_gate = [&]() {
                ggml_tensor * scale = (with_lane_scale || ggml_needs_scale(gates->type))
                    ? ggml_new_tensor_1d(ctx_weights, GGML_TYPE_F32, n_mats) : nullptr;
                ggml_tensor * ffn_gate = ggml_mul_mat_id_ext(ctx, gates, cur, ids, scale, nullptr);
                if (with_bias) {
                    ggml_tensor * gate_bias_param = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ffn_gate->ne[0], n_mats);
                    ffn_gate = ggml_add_id(ctx, ffn_gate, gate_bias_param, ids);
                }
                return ffn_gate;
            };

            ggml_tensor * ffn_up = build_lane_up();
            ggml_tensor * ffn_gate = with_gate ? build_lane_gate() : nullptr;

            ggml_tensor * out = with_gate ? build_gate(ctx, ffn_gate, ffn_up) : ffn_up;

            std::array<int64_t, 4> scale_ne { 1, out->ne[1], out->ne[2], out->ne[3] };
            ggml_tensor * scale = ggml_new_tensor(ctx, out->type, 4, scale_ne.data());
            out = ggml_mul(ctx, out, scale);

            ggml_set_name(out, "out");
            return out;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (!use_id) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
                init_tensor_uniform(t);
            }
        } else {
            init_mul_mat_id_tensors(ctx, n_mats, skip);
        }
    }

    double max_nmse_err() override {
        return 5e-3;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        // 4-bit activations on Blackwell, see test_mul_mat
        if (type == GGML_TYPE_NVFP4 && !graph_mul_mat_hi_prec_act(gf, use_id ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT) &&
                backend_has_feature(backend, "BLACKWELL_NATIVE_FP4")) {
            return 2e-2;
        }
        return max_nmse_err();
    }
};

// Fused gate/up/GLU with GGML_PREC_Q8 on src1, e.g. a W4A16 NVFP4 checkpoint (W4A8, see test_mul_mat_w4a8)
struct test_mul_mat_fusion_w4a8 : public test_mul_mat_fusion {
    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q8, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A8";
    }
};

// FP4 W4A4 path requested by the graph (GGML_PREC_Q4 on src1), also where the default src1 is 8-bit (CUDA few-row MMQ)
struct test_mul_mat_fusion_w4a4_req : public test_mul_mat_fusion {
    using test_mul_mat_fusion::test_mul_mat_fusion;
    using test_mul_mat_fusion::build_graph;

    ggml_tensor * build_graph(ggml_context * ctx, ggml_context * ctx_weights) override {
        ggml_tensor * out = test_mul_mat_fusion::build_graph(ctx, ctx_weights);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                ggml_prec_set_src(t, GGML_PREC_Q4, 1);
            }
        }
        return out;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "MUL_MAT_FUSION_W4A4_REQ";
    }
};

// GGML_OP_SUM
struct test_sum : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> permute;
    bool _use_permute;
    const bool slice;

    std::string vars() override {
        std::string v = VARS_TO_STR2(type, ne);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        if (slice) v += "," + VAR_TO_STR(slice);
        return v;
    }

    test_sum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            std::array<int64_t, 4> permute = {0, 0, 0, 0},
            bool slice = false)
        : type(type), ne(ne), permute(permute),
            _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0),
            slice(slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());

        // the backward pass of a sliced view scatters the gradient via GGML_OP_ACC,
        // whose CPU implementation requires contiguous rows; a row-breaking permute
        // (permute[0] != 0) on top of a slice violates that, so skip grad there
        const bool grad_supported = !(slice && _use_permute && permute[0] != 0);
        if (grad_supported) {
            ggml_set_param(a);
        }

        ggml_set_name(a, "a");

        if (slice) {
            a = ggml_view_4d(ctx, a,
                             ne[0], ne[1], ne[2] / 2, ne[3] - 1,
                             a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
            ggml_set_name(a, "a_sliced");
        }

        if (_use_permute) {
            a = ggml_permute(ctx, a, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_sum(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * sqrtf(ne[0]*ne[1]*ne[2]*ne[3]);
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_SUM_ROWS
struct test_sum_rows : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool permute;
    const bool slice;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, permute, slice);
    }

    test_sum_rows(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool permute = false, bool slice = false)
        : type(type), ne(ne), permute(permute), slice(slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (slice) {
            a = ggml_view_4d(ctx, a,
                             ne[0], ne[1], ne[2] / 2, ne[3] - 1,
                             a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
        }
        if (permute) {
            a = ggml_permute(ctx, a, 0, 2, 3, 1);
        }

        ggml_tensor * out = ggml_sum_rows(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_MEAN
struct test_mean : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool permute;
    const bool slice;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, permute, slice);
    }

    test_mean(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool permute = false, bool slice = false)
        : type(type), ne(ne), permute(permute), slice(slice) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        if (slice) {
            a = ggml_view_4d(ctx, a,
                             ne[0], ne[1], ne[2] / 2, ne[3] - 1,
                             a->nb[1], a->nb[2] * 2, a->nb[3], /*offset=*/a->nb[3]);
        }
        if (permute) {
            a = ggml_permute(ctx, a, 0, 2, 3, 1);
        }

        ggml_tensor * out = ggml_mean(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }

    float grad_eps() override {
        return 0.1f * ne[0]*ne[1]*ne[2]*ne[3];
    }

    // Don't center the distribution around zero. Helps to avoid catastrophic cancellation.
    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -0.9f, 1.1f);
        }
    }
};

// GGML_OP_UPSCALE
struct test_upscale : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t scale_factor;
    const bool transpose;
    const ggml_scale_mode mode;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, scale_factor, mode, transpose);
    }

    test_upscale(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {512, 512, 3, 1},
            int32_t scale_factor = 2, ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST, bool transpose = false)
        : type(type), ne(ne), scale_factor(scale_factor), transpose(transpose), mode(mode) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        if (transpose) {
            a = ggml_transpose(ctx, a);
            ggml_set_name(a, "a_transposed");
        }

        ggml_tensor * out = ggml_upscale(ctx, a, scale_factor, mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_UPSCALE (via ggml_interpolate)
struct test_interpolate : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int64_t, 4> ne_tgt;
    const ggml_scale_mode mode = GGML_SCALE_MODE_NEAREST;
    const std::array<int64_t, 4> permute;
    bool _use_permute;

    std::string vars() override {
        std::string v = VARS_TO_STR4(type, ne, ne_tgt, mode);
        if (_use_permute) v += "," + VAR_TO_STR(permute);
        return v;
    }

    test_interpolate(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne      = {2, 5,  7, 11},
            std::array<int64_t, 4> ne_tgt  = {5, 7, 11, 13},
            ggml_scale_mode mode           = GGML_SCALE_MODE_NEAREST,
            std::array<int64_t, 4> permute = {0, 0, 0, 0})
        : type(type), ne(ne), ne_tgt(ne_tgt), mode(mode), permute(permute),
          _use_permute(permute[0] + permute[1] + permute[2] + permute[3] > 0) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        if (_use_permute) {
            a = ggml_permute(ctx, a, permute[0], permute[1], permute[2], permute[3]);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_interpolate(ctx, a, ne_tgt[0], ne_tgt[1],ne_tgt[2], ne_tgt[3], mode);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM
struct test_group_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const int32_t num_groups;
    const float eps;

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            int32_t num_groups = 32,
            float eps = 1e-6f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_GROUP_NORM + GGML_OP_MUL + GGML_OP_ADD
struct test_group_norm_mul_add : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    int num_groups;
    float eps;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "GROUP_NORM_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR4(type, ne, num_groups, eps);
    }

    test_group_norm_mul_add(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {128, 1, 1, 1},
            int num_groups = 4,
            float eps = 1e-5f)
        : type(type), ne(ne), num_groups(num_groups), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * w = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(a); ggml_set_param(w); ggml_set_param(b);
        ggml_set_name(a, "a"); ggml_set_name(w, "w"); ggml_set_name(b, "b");

        // Use a, w and b early to avoid OP_NONE in graph
        a = ggml_add(ctx, ggml_add(ctx, a, w), b);

        ggml_tensor * n = ggml_group_norm(ctx, a, num_groups, eps);
        ggml_tensor * m = ggml_mul(ctx, n, w);
        ggml_tensor * out = ggml_add(ctx, m, b);
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM x N: independent same-shape norms in one graph (strided qkv views or
// contiguous), consuming adds nested so the norms stay adjacent in the graph.
struct test_l2_norm_batch : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const int                    n_norms;
    const float                  eps;
    const bool                   strided;

    std::string vars() override { return VARS_TO_STR5(type, ne, n_norms, eps, strided); }
    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "L2_NORM_BATCH"; }
    bool run_whole_graph() override { return true; }

    test_l2_norm_batch(ggml_type type = GGML_TYPE_F32, std::array<int64_t, 4> ne = { 128, 16, 16, 1 },
                       int n_norms = 4, float eps = 1e-12f, bool strided = true)
        : type(type), ne(ne), n_norms(n_norms), eps(eps), strided(strided) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(n_norms >= 2 && n_norms <= 8);
        ggml_tensor * parent = nullptr;
        if (strided) {
            parent = ggml_new_tensor_4d(ctx, type, ne[0], ne[1] * n_norms, ne[2], ne[3]);  // qkv buffer
        }
        ggml_tensor * norms[8] = {};
        for (int t = 0; t < n_norms; ++t) {
            ggml_tensor * src;
            if (strided) {
                src = ggml_view_4d(ctx, parent, ne[0], ne[1], ne[2], ne[3], parent->nb[1], parent->nb[2],
                                   parent->nb[3], t * ne[1] * parent->nb[1]);
            } else {
                src = ggml_new_tensor(ctx, type, 4, ne.data());
            }
            norms[t] = ggml_l2_norm(ctx, src, eps);
        }
        ggml_tensor * out = norms[n_norms - 1];
        for (int t = n_norms - 2; t >= 0; --t) {
            out = ggml_add(ctx, norms[t], out);
        }
        ggml_set_name(out, "out");
        return out;
    }
};

// GGML_OP_L2_NORM
struct test_l2_norm : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const float eps;
    bool v;
    bool noncontig_rows;

    std::string vars() override {
        return VARS_TO_STR5(type, ne, eps, v, noncontig_rows);
    }

    test_l2_norm(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {64, 64, 320, 1},
            float eps = 1e-12f,
            bool v = false,
            bool noncontig_rows = false)
        : type(type), ne(ne), eps(eps), v(v), noncontig_rows(noncontig_rows) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const std::array<int64_t, 4> ne_a = noncontig_rows ?
            std::array<int64_t, 4>{ ne[1], ne[0], ne[2], ne[3] } : ne;
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (noncontig_rows) {
            a = ggml_permute(ctx, a, 1, 0, 2, 3);
            ggml_set_name(a, "permuted a");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = ggml_l2_norm(ctx, a, eps);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ACC
struct test_acc : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const int64_t stride_dim;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, stride_dim);
    }

    test_acc(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {256, 17, 2, 3},
            std::array<int64_t, 4> ne_b = {256, 16, 2, 3},
            uint64_t stride_dim = -1)
        : type(type), ne_a(ne_a), ne_b(ne_b), stride_dim(stride_dim) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b;
        if (stride_dim == 1 || stride_dim == 2 || stride_dim == 3) {
            // Create a larger tensor and take a view at a non-zero offset.
            // This tests that the backend correctly handles b's data offset
            std::array<int64_t, 4> ne_b_pad = {ne_b[0], ne_b[1], ne_b[2], ne_b[3]};
            ne_b_pad[stride_dim] += 1;
            ggml_tensor * b_pad = ggml_new_tensor(ctx, type, 4, ne_b_pad.data());
            ggml_set_param(b_pad);
            ggml_set_name(b_pad, "b_pad");
            // View that skips the first row, so b has a non-zero byte offset
            b = ggml_view_4d(ctx, b_pad,
                ne_b[0], ne_b[1], ne_b[2], ne_b[3],
                b_pad->nb[1], b_pad->nb[2], b_pad->nb[3],
                b_pad->nb[1]);
        } else {
            b = ggml_new_tensor(ctx, type, 4, ne_b.data());
            ggml_set_param(b);
        }
        ggml_set_name(b, "b");

        // When ne_b[0] < ne_a[0], a->nb[1] != b->nb[1], so the stride
        // parameters to ggml_acc don't match b's natural stride.
        ggml_tensor * out = ggml_acc(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD
struct test_pad : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, pad_0, pad_1, circular);
    }

    test_pad(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 1, 1},
            int pad_0 = 1, int pad_1 = 1, bool circular = false)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = circular
            ? ggml_pad_circular(ctx, a, pad_0, pad_1, 0, 0)
            : ggml_pad(ctx, a, pad_0, pad_1, 0, 0);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD (with extension)
struct test_pad_ext : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int lp0;
    const int rp0;
    const int lp1;
    const int rp1;
    const int lp2;
    const int rp2;
    const int lp3;
    const int rp3;
    const int tfrm; // 0 - none, 1 - non-cont, 2 - perm
    const bool circular;

    std::string vars() override {
        return VARS_TO_STR12(type, ne_a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, tfrm, circular);
    }

    test_pad_ext(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 512, 3, 1},
            int lp0 = 1, int rp0 = 1, int lp1 = 1, int rp1 = 1,
            int lp2 = 1, int rp2 = 1, int lp3 = 1, int rp3 = 1,
            int tfrm = 0, bool circular = false)
        : type(type), ne_a(ne_a), lp0(lp0), rp0(rp0), lp1(lp1), rp1(rp1), lp2(lp2), rp2(rp2), lp3(lp3), rp3(rp3),
          tfrm(tfrm), circular(circular) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (tfrm == 1) {
            a = ggml_view_4d(ctx, a, (a->ne[0] + 1) / 2, (a->ne[1] + 1) / 2, (a->ne[2] + 1) / 2, (a->ne[3] + 1) / 2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        } else if (tfrm == 2) {
            a = ggml_permute(ctx, a, 2, 1, 0, 3);
            ggml_set_name(a, "permuted a");
        }

        ggml_tensor * out = circular
            ? ggml_pad_ext_circular(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3)
            : ggml_pad_ext         (ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_PAD_REFLECT_1D
struct test_pad_reflect_1d : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int pad_0;
    const int pad_1;
    const bool view;

    std::string vars() override {
        return VARS_TO_STR5(type, ne_a, pad_0, pad_1, view);
    }

    test_pad_reflect_1d(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {512, 34, 2, 1},
            int pad_0 = 10, int pad_1 = 9, bool view = false)
        : type(type), ne_a(ne_a), pad_0(pad_0), pad_1(pad_1), view(view) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (view) {
            const size_t nb1 = ggml_row_size(type, ne_a[0]);
            const size_t nb2 = nb1 * ne_a[1];
            const size_t nb3 = nb2 * ne_a[2];
            ggml_tensor * base = ggml_new_tensor_1d(ctx, type, ne_a[0] * ne_a[1] * ne_a[2] * ne_a[3] + 1);
            a = ggml_view_4d(ctx, base, ne_a[0], ne_a[1], ne_a[2], ne_a[3], nb1, nb2, nb3, ggml_type_size(type));
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_pad_reflect_1d(ctx, a, pad_0, pad_1);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ROLL
struct test_roll : public test_case {
    const int shift0;
    const int shift1;
    const int shift3;
    const int shift4;
    const bool permute;
    const std::array<int64_t, 4> ne_a;

    std::string vars() override {
        return VARS_TO_STR6(shift0, shift1, shift3, shift4, permute, ne_a);
    }

    test_roll(int shift0 = 3, int shift1 = -2, int shift3 = 1, int shift4 = -1, bool permute = false,
            std::array<int64_t, 4> ne_a = {10, 5, 4, 3})
        : shift0(shift0), shift1(shift1), shift3(shift3), shift4(shift4), permute(permute), ne_a(ne_a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_a.data());
        ggml_set_name(a, "a");

        if (permute) {
            // ggml_roll only requires nb[0] == type size, so a permuted src is valid
            a = ggml_permute(ctx, a, 0, 2, 1, 3);
            ggml_set_name(a, "a_permuted");
        }

        ggml_tensor * out = ggml_roll(ctx, a, shift0, shift1, shift3, shift4);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_ARANGE
struct test_arange : public test_case {
    const ggml_type type;
    const float start;
    const float stop;
    const float step;

    std::string vars() override {
        return VARS_TO_STR4(type, start, stop, step);
    }

    test_arange(ggml_type type = GGML_TYPE_F32,
            float start = 0.f, float stop = 10.f, float step = 1.f)
        : type(type), start(start), stop(stop), step(step)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = ggml_arange(ctx, start, stop, step);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_TIMESTEP_EMBEDDING
struct test_timestep_embedding : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const int dim;
    const int max_period;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, dim, max_period);
    }

    test_timestep_embedding(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {2, 1, 1, 1},
            int dim = 320, int max_period=10000)
        : type(type), ne_a(ne_a), dim(dim), max_period(max_period)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_timestep_embedding(ctx, a, dim, max_period);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LEAKY_RELU
struct test_leaky_relu : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const float negative_slope;
    const bool v; // non-contiguous a, not in-place

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, negative_slope, v);
    }

    test_leaky_relu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 5, 4, 3},
            float negative_slope = 0.1f,
            bool v = false)
        : type(type), ne_a(ne_a), negative_slope(negative_slope), v(v)  {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (v) {
            a = ggml_new_tensor_4d(ctx, type, ne_a[0]*2, ne_a[1], ne_a[2], ne_a[3]);
            ggml_set_name(a, "a");
            a = ggml_view_4d(ctx, a, ne_a[0], ne_a[1], ne_a[2], ne_a[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
            ggml_set_name(a, "a");
        }

        ggml_tensor * out = ggml_leaky_relu(ctx, a, negative_slope, !v);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_FLASH_ATTN_EXT
struct test_flash_attn_ext : public test_case {
    const int64_t hsk; // K head size
    const int64_t hsv; // V head size
    const int64_t nh; // num heads
    const std::array<int64_t, 2> nr23; // repeat in dim 2 and 3, tests for grouped-query attention
    const int64_t kv; // kv size
    const int64_t nb; // batch size

    const bool mask; // use mask
    const bool sinks; // use sinks

    const float max_bias; // ALiBi
    const float logit_softcap; // Gemma 2

    const ggml_prec prec;
    const ggml_type type_K;
    const ggml_type type_V;
    std::array<int32_t, 4> permute;
    const bool kv_view; // create K/V as views of a larger buffer (like a KV cache)
    const bool v_is_view_of_k;
    const int64_t n_kv_max;
    const int64_t q_head_padding;
    const int64_t mask_heads;
    const bool mask_padded;

    std::string vars() override {
        return VARS_TO_STR20(hsk, hsv, nh, nr23, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_K, type_V, permute, kv_view, v_is_view_of_k, n_kv_max, q_head_padding, mask_heads, mask_padded);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        // Just counting matmul costs:
        // Q*K^T is nb x hsk x kv, P*V is nb x kv x hsv, per head
        return (2 * nh*nr23[0] * nb * (hsk + hsv) * kv)*nr23[1];
    }

    test_flash_attn_ext(int64_t hsk = 128, int64_t hsv = 128, int64_t nh = 32, std::array<int64_t, 2> nr23 = {1, 1}, int64_t kv = 96, int64_t nb = 8,
                        bool mask = true, bool sinks = false, float max_bias = 0.0f, float logit_softcap = 0.0f, ggml_prec prec = GGML_PREC_F32,
                        ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, std::array<int32_t, 4> permute = {0, 1, 2, 3},
                        bool kv_view = true, bool v_is_view_of_k = false, int64_t n_kv_max = 0, int64_t q_head_padding = 0, int64_t mask_heads = 1, bool mask_padded = false)
        : hsk(hsk), hsv(hsv), nh(nh), nr23(nr23), kv(kv), nb(nb), mask(mask), sinks(sinks), max_bias(max_bias), logit_softcap(logit_softcap), prec(prec),
          type_K(type_K), type_V(type_V), permute(permute), kv_view(kv_view), v_is_view_of_k(v_is_view_of_k), n_kv_max(n_kv_max), q_head_padding(q_head_padding), mask_heads(mask_heads), mask_padded(mask_padded) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t hsk_padded = GGML_PAD(hsk, ggml_blck_size(type_K));
        const int64_t hsv_padded = GGML_PAD(hsv, ggml_blck_size(type_V));

        auto const &create_permuted = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool is_view) -> ggml_tensor * {
            int64_t ne[4] = {ne0, ne1, ne2, ne3};
            int64_t ne_perm[4];
            for (int i = 0; i < 4; ++i) {
                ne_perm[permute[i]] = ne[i];
            }
            ggml_tensor * t;
            if (is_view) {
                ggml_tensor * t0 = ggml_new_tensor_4d(ctx, type, ne_perm[0], 2*ne_perm[1], ne_perm[2], ne_perm[3]);
                t = ggml_view_4d(ctx, t0, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3], t0->nb[1], t0->nb[2], t0->nb[3], 0);
            } else {
                t = ggml_new_tensor_4d(ctx, type, ne_perm[0], ne_perm[1], ne_perm[2], ne_perm[3]);
            }
            if (permute != std::array<int32_t, 4>{0, 1, 2, 3}) {
                t = ggml_permute(ctx, t, permute[0], permute[1], permute[2], permute[3]);
            }
            return t;
        };

        ggml_tensor * q = create_permuted(GGML_TYPE_F32, hsk_padded + q_head_padding, nb, nh*nr23[0], nr23[1], false);
        if (q_head_padding > 0) {
            ggml_set_name(q, "q_padded");
            q = ggml_view_4d(ctx, q, hsk_padded, q->ne[1], q->ne[2], q->ne[3], q->nb[1], q->nb[2], q->nb[3], 0);
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = create_permuted(type_K,        hsk_padded, kv, nh,         nr23[1], kv_view); // the K tensor is usually a view of the K cache
        ggml_set_name(k, "k");

        ggml_tensor * v = nullptr;
        if (v_is_view_of_k) {
            // the V cache is a sub-view of the K cache. this is used by some MLA-based models
            // for more info:
            //   - https://github.com/ggml-org/llama.cpp/pull/13435
            //   - https://github.com/ggml-org/llama.cpp/pull/18953#issuecomment-3774948392
            //   - https://github.com/ggml-org/llama.cpp/pull/18986
            GGML_ASSERT(type_K == type_V && hsv_padded <= hsk_padded);

            v = ggml_view_4d(ctx, k, hsv_padded, kv, nh, nr23[1], k->nb[1], k->nb[2], k->nb[3], 0);
        } else {
            v = create_permuted(type_V,        hsv_padded, kv, nh,         nr23[1], kv_view); // the V tensor is usually a view of the V cache
        }
        ggml_set_name(v, "v");

        ggml_tensor * m = nullptr;
        if (mask) {
            m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, mask_padded ? GGML_PAD(nb, 32) : nb, mask_heads, nr23[1]);
            ggml_set_name(m, "m");
        }

        ggml_tensor * s = nullptr;
        if (sinks) {
            s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q->ne[2]);
            ggml_set_name(s, "s");
        }

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, s);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "s") == 0) {
                // make the sink values more noticeable in order to trigger a test failure when the implementation is wrong
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "m") == 0) {
                if (mask_heads > 1) {
                    std::vector<ggml_fp16_t> data(ggml_nelements(t));
                    for (int64_t b = 0; b < t->ne[3]; ++b) {
                        for (int64_t h = 0; h < t->ne[2]; ++h) {
                            for (int64_t q = 0; q < t->ne[1]; ++q) {
                                for (int64_t k = 0; k < t->ne[0]; ++k) {
                                    const int64_t i = ((b*t->ne[2] + h)*t->ne[1] + q)*t->ne[0] + k;
                                    const float bias = 0.125f*((k + 3*q + 5*h + 7*b) % 17 - 8);
                                    data[i] = ggml_fp32_to_fp16(k < (h + 1)*kv/mask_heads ? bias : -INFINITY);
                                }
                            }
                        }
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
                } else if (n_kv_max > 0) {
                    init_tensor_kq_mask_sparse(t, n_kv_max);
                } else {
                    init_tensor_kq_mask(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }

    bool grad_precise() override {
        return true;
    }
};

struct test_flash_attn_ext_swa : public test_flash_attn_ext {
    const int64_t n_swa;
    const int64_t pos_shift;
    const bool hole_blocks;

    test_flash_attn_ext_swa(int64_t nh, int64_t gqa, int64_t kv, int64_t nb, int64_t n_swa, int64_t pos_shift = 0, bool hole_blocks = false)
        : test_flash_attn_ext(128, 128, nh, {gqa, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}),
          n_swa(n_swa), pos_shift(pos_shift), hole_blocks(hole_blocks) {
        GGML_ASSERT(kv > 0 && nb > 0 && nb <= kv);
        GGML_ASSERT(n_swa >= 0 && n_swa <= kv && pos_shift >= 0 && pos_shift < kv);
    }

    std::string vars() override {
        return test_flash_attn_ext::vars() + "," + VARS_TO_STR3(n_swa, pos_shift, hole_blocks);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * m = ggml_get_tensor(ctx, "m");
        std::vector<ggml_fp16_t> data(ggml_nelements(m), ggml_fp32_to_fp16(-INFINITY));

        // Rotate logical key positions into physical cache slots without a sparse attention hint.
        for (int64_t iq = 0; iq < nb; ++iq) {
            const int64_t pos_q = kv - nb + iq;
            for (int64_t ik = std::max<int64_t>(0, pos_q - n_swa + 1); ik <= pos_q; ++ik) {
                if (hole_blocks && (ik/64)%3 == 1) {
                    continue;
                }
                data[iq*kv + (ik + pos_shift)%kv] = ggml_fp32_to_fp16(0.0f);
            }
        }

        ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// With one KV row, attention must return V for every query. Three queries exercise
// tiled attention on RDNA3, which converts contiguous Q8_0 values to FP16.
struct test_flash_attn_ext_q8_signed_values : public test_flash_attn_ext {
    test_flash_attn_ext_q8_signed_values()
        : test_flash_attn_ext(64, 64, 1, {1, 1}, 1, 3, false, false, 0, 0, GGML_PREC_F32,
                              GGML_TYPE_F16, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false) {}

    std::string vars() override { return test_flash_attn_ext::vars() + ",signed_values=1"; }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * v = ggml_get_tensor(ctx, "v");
        // Set the raw codes: quantizing floats with the reference encoder never emits -128.
        constexpr int8_t codes[] = {-128, -1, 0, 127};
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f);
        std::vector<int8_t> block(ggml_type_size(GGML_TYPE_Q8_0));
        memcpy(block.data(), &scale, sizeof(scale));
        for (size_t i = 0; i < block.size() - sizeof(scale); ++i) {
            block[sizeof(scale) + i] = codes[i % 4];
        }
        for (size_t offset = 0; offset < ggml_nbytes(v); offset += block.size()) {
            ggml_backend_tensor_set(v, block.data(), offset, block.size());
        }
    }
};

// large Q values, so the online softmax has to rescale the partial results
struct test_flash_attn_ext_large_logits : public test_flash_attn_ext {
    static constexpr int q_range = 20;

    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",q_range=" + std::to_string(q_range);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        init_tensor_uniform(ggml_get_tensor(ctx, "q"), -(float) q_range, (float) q_range);
    }
};

// mask with 2 heads and 2 batches, broadcast over the Q heads and batches
struct test_flash_attn_ext_mask_bcast : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_ne23=[2,2]";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 2, 2);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_flash_attn_ext_set_sinks(out, ref->src[4]);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }
};

// one mask (ne[3] == 1) shared by every Q sequence, viewed as slice 0 of a tensor whose other slices are +inf,
// so a sequence that reads its mask past slice 0 skips every key and the result differs
struct test_flash_attn_ext_mask_shared : public test_flash_attn_ext {
    using test_flash_attn_ext::test_flash_attn_ext;

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",mask_shared";
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");

        ggml_tensor * mb = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nr23[1]);
        ggml_set_name(mb, "mb");

        ggml_tensor * m = ggml_view_4d(ctx, mb, kv, nb, 1, 1, mb->nb[1], mb->nb[2], mb->nb[3], 0);

        ggml_tensor * out = ggml_flash_attn_ext(ctx, ref->src[0], ref->src[1], ref->src[2], m, 1.0f/sqrtf(hsk), max_bias, logit_softcap);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);

        ggml_tensor * mb = ggml_get_tensor(ctx, "mb");
        std::vector<ggml_fp16_t> data(ggml_nelements(mb), ggml_fp32_to_fp16(INFINITY));
        for (int64_t i = 0; i < mb->ne[0]*mb->ne[1]; ++i) {
            data[i] = ggml_fp32_to_fp16(0.0f);
        }
        ggml_backend_tensor_set(mb, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }
};

// GGML_OP_FLASH_ATTN_EXT with kv_rows: each q slice attends to its own list of K/V cache rows
struct test_flash_attn_ext_kv_rows : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t n_cells;  // rows of the K/V cache
    const int64_t kv;       // list length per slice
    const int64_t nb;       // queries per slice
    const int64_t n_slices;
    const ggml_type type_KV;
    const bool empty_slice;
    const bool v_is_view_of_k;
    const bool widening;    // query j of a slice sees only the first (j+1)/nb of its list

    std::vector<int32_t> rows;

    std::string vars() override {
        return VARS_TO_STR11(hs, nh, gqa, n_cells, kv, nb, n_slices, type_KV, empty_slice, v_is_view_of_k, widening);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_kv_rows(int64_t hs = 256, int64_t nh = 2, int64_t gqa = 8, int64_t n_cells = 2048, int64_t kv = 512,
                                int64_t nb = 8, int64_t n_slices = 4, ggml_type type_KV = GGML_TYPE_F16, bool empty_slice = false, bool v_is_view_of_k = false,
                                bool widening = false)
        : hs(hs), nh(nh), gqa(gqa), n_cells(n_cells), kv(kv), nb(nb), n_slices(n_slices), type_KV(type_KV), empty_slice(empty_slice), v_is_view_of_k(v_is_view_of_k),
          widening(widening) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_slices);
        ggml_set_name(q, "q");

        // cache layout [hs, nh, n_cells], shared by all slices
        ggml_tensor * k0 = ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        ggml_set_name(k0, "k0");

        ggml_tensor * v0 = v_is_view_of_k ? k0 : ggml_new_tensor_3d(ctx, type_KV, hs, nh, n_cells);
        if (!v_is_view_of_k) {
            ggml_set_name(v0, "v0");
        }

        ggml_tensor * k = ggml_permute(ctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx, v0, 0, 2, 1, 3);

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_slices);
        ggml_set_name(m, "m");

        ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_slices);
        ggml_set_name(r, "r");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x6B76);

        // per slice: distinct random cells, the tail of the list is padding
        rows.assign(kv*n_slices, -1);
        std::vector<int32_t> order(n_cells);
        for (int64_t s = 0; s < n_slices - empty_slice; ++s) {
            for (int64_t i = 0; i < n_cells; ++i) {
                order[i] = i;
            }
            std::shuffle(order.begin(), order.end(), gen);
            const int64_t n_used = std::min<int64_t>(n_cells, kv - (s*37) % std::max<int64_t>(1, kv/2));
            for (int64_t i = 0; i < n_used; ++i) {
                rows[s*kv + i] = order[i];
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue;
            }
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_slices; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool pad = rows[s*kv + i] < 0;
                            const bool drop = (i + 3*j + 5*s) % 11 == 0 || (widening && i >= kv*(j + 1)/nb);
                            f[(s*nb + j)*kv + i] = pad || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_FLASH_ATTN_EXT with an indexed bias: mask[key, query] += bias[bias_idxs[key, query], head, query]
struct test_flash_attn_ext_bias_indexed : public test_case {
    const int64_t hs;
    const int64_t nh;       // K/V heads
    const int64_t gqa;
    const int64_t kv;       // mask columns
    const int64_t nb;       // queries per stream
    const int64_t n_stream;
    const int64_t n_bins;
    const bool kv_rows;     // all streams read one K/V cache of 2*kv rows through kv_rows
    const bool sinks;
    const ggml_type type_KV;
    const float logit_softcap;
    const bool mask_row;    // query 0 of each stream sees no key
    const bool causal;      // prefix of 0 per query, -inf after, distance bins
    const int64_t n_kv_max; // sparse hint

    std::vector<int32_t> rows;
    std::vector<int64_t> visible;

    std::string vars() override {
        return VARS_TO_STR14(hs, nh, gqa, kv, nb, n_stream, n_bins, kv_rows, sinks, type_KV, logit_softcap, mask_row, causal, n_kv_max);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    test_flash_attn_ext_bias_indexed(int64_t hs = 128, int64_t nh = 2, int64_t gqa = 3, int64_t kv = 768, int64_t nb = 7, int64_t n_stream = 2,
                                     int64_t n_bins = 17, bool kv_rows = false, bool sinks = true, ggml_type type_KV = GGML_TYPE_F16,
                                     float logit_softcap = 0.0f, bool mask_row = false, bool causal = false, int64_t n_kv_max = 0)
        : hs(hs), nh(nh), gqa(gqa), kv(kv), nb(nb), n_stream(n_stream), n_bins(n_bins), kv_rows(kv_rows), sinks(sinks), type_KV(type_KV),
          logit_softcap(logit_softcap), mask_row(mask_row), causal(causal), n_kv_max(n_kv_max) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh*gqa, n_stream);
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, type_KV, hs, kv_rows ? 2*kv : kv, nh, kv_rows ? 1 : n_stream);
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, n_stream);
        ggml_set_name(m, "m");

        ggml_tensor * r = nullptr;
        if (kv_rows) {
            r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, n_stream);
            ggml_set_name(r, "r");
        }

        ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bins, nh*gqa, nb*n_stream);
        ggml_set_name(bias, "bias");

        ggml_tensor * bias_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, nb*n_stream);
        ggml_set_name(bias_idxs, "bias_idxs");

        ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f/sqrtf(hs), 0.0f, logit_softcap);
        if (sinks) {
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh*gqa);
            ggml_set_name(s, "s");
            ggml_flash_attn_ext_set_sinks(out, s);
        }
        ggml_flash_attn_ext_set_bias(out, bias, bias_idxs);
        ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x1B1A);

        // distinct random cells per stream, some of them padding
        rows.assign(kv*n_stream, -1);
        if (kv_rows) {
            std::vector<int32_t> order(2*kv);
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t i = 0; i < 2*kv; ++i) {
                    order[i] = i;
                }
                std::shuffle(order.begin(), order.end(), gen);
                for (int64_t i = 0; i < kv; ++i) {
                    rows[s*kv + i] = i % 19 == 7 ? -1 : order[i];
                }
            }
        }

        visible.assign(nb*n_stream, kv);
        if (causal) {
            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t j = 0; j < nb; ++j) {
                    visible[s*nb + j] = kv/2 + (j + 1)*(kv/2)/nb - 37*s;
                }
            }
        }

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "r") == 0) {
                ggml_backend_tensor_set(t, rows.data(), 0, rows.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "m") == 0 && n_kv_max > 0) {
                init_tensor_kq_mask_sparse(t, n_kv_max);
            } else if (strcmp(t->name, "m") == 0) {
                std::vector<float> f(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (int64_t s = 0; s < n_stream; ++s) {
                    for (int64_t j = 0; j < nb; ++j) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const bool masked = (kv_rows && rows[s*kv + i] < 0) || (mask_row && j == 0);
                            if (causal) {
                                f[(s*nb + j)*kv + i] = masked || i >= visible[s*nb + j] ? -INFINITY : 0.0f;
                                continue;
                            }
                            const bool drop = (i + 3*j + 5*s) % 11 == 0;
                            f[(s*nb + j)*kv + i] = masked || drop ? -INFINITY : dis(gen);
                        }
                    }
                }
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (strcmp(t->name, "bias_idxs") == 0) {
                std::vector<int32_t> idx(ggml_nelements(t));
                std::uniform_int_distribution<int32_t> dis(0, n_bins - 1);
                for (auto & i : idx) {
                    i = dis(gen);
                }
                if (causal) {
                    for (int64_t q = 0; q < nb*n_stream; ++q) {
                        for (int64_t i = 0; i < kv; ++i) {
                            const int64_t dist = visible[q] - 1 - i;
                            idx[q*kv + i] = dist < 0 ? n_bins - 1 : (int32_t) std::min<int64_t>(dist, n_bins - 1);
                        }
                    }
                }
                ggml_backend_tensor_set(t, idx.data(), 0, idx.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "bias") == 0) {
                init_tensor_uniform(t, -4.0f, 4.0f);
            } else if (strcmp(t->name, "s") == 0) {
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS
struct test_cross_entropy_loss : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const bool non_cont;

    std::string vars() override {
        return VARS_TO_STR3(type, ne, non_cont);
    }

    test_cross_entropy_loss(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3},
            bool non_cont = false)
        : type(type), ne(ne), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * logits = non_cont
            ? ggml_new_tensor_2d(ctx, type, ne[0]*2, ne[1])
            : ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_param(logits);
        ggml_set_name(logits, "logits");

        if (non_cont) {
            logits = ggml_view_2d(ctx, logits, ne[0], ne[1], logits->nb[1], 0);
            ggml_set_name(logits, "view_of_logits");
        }

        ggml_tensor * labels = non_cont
            ? ggml_new_tensor_2d(ctx, type, ne[0], ne[1]*2)
            : ggml_new_tensor(ctx, type, 4, ne.data());
        // The labels are assumed to be constant -> no gradients.
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        if (non_cont) {
            labels = ggml_view_2d(ctx, labels, ne[0], ne[1], labels->nb[1]*2, 0);
            ggml_set_name(labels, "view_of_labels");
        }

        ggml_tensor * out = ggml_cross_entropy_loss(ctx, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        // For larger abs. diffs between logits softmax is more linear, therefore more precise num. gradients.
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -100.0f, 100.0f);
        }
    }

    float grad_eps() override {
        return 1.0f;
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CROSS_ENTROPY_LOSS_BACK
struct test_cross_entropy_loss_back : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_cross_entropy_loss_back(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_name(grad, "grad");

        ggml_tensor * logits = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(logits, "logits");

        ggml_tensor * labels = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(labels, "labels");

        // Ensure labels add up to 1:
        labels = ggml_soft_max(ctx, labels);
        ggml_set_name(labels, "labels_normalized");

        ggml_tensor * out = ggml_cross_entropy_loss_back(ctx, grad, logits, labels);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_OPT_STEP_ADAMW
struct test_opt_step_adamw : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne;

    std::string vars() override {
        return VARS_TO_STR2(type, ne);
    }

    test_opt_step_adamw(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = {10, 5, 4, 3})
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a); // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * grad_m = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_m, "grad_m");

        ggml_tensor * grad_v = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad_v, "grad_v");

        ggml_tensor * adamw_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
        ggml_set_name(adamw_params, "adamw_params");

        ggml_tensor * out = ggml_opt_step_adamw(ctx, a, grad, grad_m, grad_v, adamw_params);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f); // grad_v and adamw_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_OPT_STEP_SGD
struct test_opt_step_sgd : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_opt_step_sgd(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);  // Despite tensor a having gradients the output tensor will not.
        ggml_set_name(a, "a");

        ggml_tensor * grad = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(grad, "grad");

        ggml_tensor * sgd_params = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        ggml_set_name(sgd_params, "sgd_params");

        ggml_tensor * out = ggml_opt_step_sgd(ctx, a, grad, sgd_params);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, 0.0f, 1.0f);  // sgd_params need non-negative values.
        }
    }

    bool grad_precise() override {
        return true;
    }
};

// GGML_OP_CUMSUM
struct test_cumsum : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const bool v; // non-contiguous rows in a

    std::string vars() override { return VARS_TO_STR3(type, ne, v); }

    test_cumsum(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 },
            bool v = false)
        : type(type), ne(ne), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, v ? ne[0]*2 : ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");
        if (v) {
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        }

        ggml_tensor * out = ggml_cumsum(ctx, a);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_XIELU
struct test_xielu : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const bool v; // non-contiguous a

    std::string vars() override { return VARS_TO_STR3(type, ne, v); }

    test_xielu(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 5, 4, 3 },
            bool v = false)
        : type(type), ne(ne), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, v ? ne[0]*2 : ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");
        if (v) {
            a = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view_of_a");
        }

        float alpha_n = 4.0f;
        float alpha_p = 20.0f;
        float beta = 0.5f;
        float eps = 0.0000001f;

        ggml_tensor * out = ggml_xielu(ctx, a, alpha_n, alpha_p, beta, eps);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// GGML_OP_TRI
struct test_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const ggml_tri_type          tri_type;

    std::string vars() override { return VARS_TO_STR3(type, ne, tri_type); }

    test_tri(ggml_tri_type tri_type, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), tri_type(tri_type) {
            GGML_ASSERT(ne[0] == ne[1]);
        }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_tri(ctx, a, tri_type);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            init_tensor_uniform(t, -1.0f, 1.0f);
        }
    }
};

// ggml_tri where the values that have to be discarded are not finite: they must come back as a plain
// zero. A backend that scales by the comparison instead of selecting turns them into NaN.
struct test_tri_special : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const ggml_tri_type          tri_type;

    std::string vars() override { return VARS_TO_STR3(type, ne, tri_type); }

    test_tri_special(ggml_tri_type tri_type, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 16, 16, 2, 2 })
        : type(type), ne(ne), tri_type(tri_type) {
            GGML_ASSERT(type == GGML_TYPE_F32);
            GGML_ASSERT(ne[0] == ne[1]);
        }

    bool keeps(int64_t i, int64_t r) const {
        switch (tri_type) {
            case GGML_TRI_TYPE_LOWER:      return i <  r;
            case GGML_TRI_TYPE_LOWER_DIAG: return i <= r;
            case GGML_TRI_TYPE_UPPER:      return i >  r;
            case GGML_TRI_TYPE_UPPER_DIAG: return i >= r;
        }
        return false;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_tri(ctx, a, tri_type);

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        static const float discarded[] = { 0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY };

        int64_t k = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type != type || t->ne[0] != ne[0] || t->ne[1] != ne[1]) {
                init_tensor_uniform(t, -1.0f, 1.0f);
                continue;
            }
            std::vector<float> data(ggml_nelements(t));
            for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                            const int64_t off = ((i3*t->ne[2] + i2)*t->ne[1] + i1)*t->ne[0] + i0;
                            data[off] = keeps(i0, i1) ? 1.0f : discarded[k++ % (int64_t) (sizeof(discarded)/sizeof(discarded[0]))];
                        }
                    }
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
        }
    }
};

// GGML_OP_FILL
struct test_fill : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    float                        c;
    const int64_t                offset; // > 0: fill in place a view that starts offset elements into its buffer

    std::string vars() override {
        std::string s = VARS_TO_STR3(type, ne, c);
        if (offset != 0) {
            s += "," + VAR_TO_STR(offset);
        }
        return s;
    }

    test_fill(float c, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 }, int64_t offset = 0)
        : type(type), ne(ne), c(c), offset(offset) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        if (offset != 0) {
            ggml_tensor * a = ggml_new_tensor_1d(ctx, type, offset + ne[0]*ne[1]*ne[2]*ne[3]);
            ggml_set_name(a, "a");

            ggml_tensor * v = ggml_view_4d(ctx, a, ne[0], ne[1], ne[2], ne[3],
                    ne[0]*ggml_type_size(type), ne[0]*ne[1]*ggml_type_size(type), ne[0]*ne[1]*ne[2]*ggml_type_size(type),
                    offset*ggml_type_size(type));

            ggml_tensor * out = ggml_fill_inplace(ctx, v, c);
            ggml_set_name(out, "out");
            return out;
        }

        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_fill(ctx, a, c);

        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SLEEP (for scheduler testing only)
struct test_sleep : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;
    const int32_t                us;

    std::string vars() override { return VARS_TO_STR3(type, ne, us); }

    // the op only delays, the output aliases the input and must match it exactly
    double max_nmse_err() override { return 0.0; }

    test_sleep(int32_t us = 100, ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 10, 4, 3 })
        : type(type), ne(ne), us(us) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_sleep(ctx, a, us);

        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_CUSTOM: an internal op (see ggml_custom_4d)
struct test_internal_saxpy : public test_case {
    const std::array<int64_t, 4> ne;
    const float                  a;

    std::string vars() override { return VARS_TO_STR2(ne, a); }

    test_internal_saxpy(std::array<int64_t, 4> ne = { 10, 5, 4, 3 }, float a = 2.0f)
        : ne(ne), a(a) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(x, "x");

        ggml_tensor * y = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_name(y, "y");

        // no function: the backends find the op by its id, the params follow the custom op params
        ggml_tensor * args[] = { x, y };
        ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3], args, 2, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_saxpy"));
        memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], &a, sizeof(a));

        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_SOLVE_TRI
struct test_solve_tri : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne_lhs;
    const std::array<int64_t, 4> ne_rhs;
    const bool                   nan_out; // fill the output with NaN before the op runs

    std::string vars() override { return VARS_TO_STR4(type, ne_lhs, ne_rhs, nan_out); }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        int64_t n = ne_lhs[0];
        int64_t k = ne_rhs[0];
        int64_t batch = ne_lhs[2] * ne_lhs[3];
        // n * (n + 1) / 2 non-zero elements of lhs, 2 flops each, for each col of rhs
        return n * (n + 1) * k * batch;
    }

    test_solve_tri(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_lhs = { 10, 10, 4, 3 },
            std::array<int64_t, 4> ne_rhs = { 3, 10, 4, 3 },
            bool nan_out = false
        )
        : type(type), ne_lhs(ne_lhs), ne_rhs(ne_rhs), nan_out(nan_out) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne_lhs[0], ne_lhs[1], ne_lhs[2], ne_lhs[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * b = ggml_new_tensor_4d(ctx, type, ne_rhs[0], ne_rhs[1], ne_rhs[2], ne_rhs[3]);
        ggml_set_param(b);
        ggml_set_name(b, "b");

        ggml_tensor * out = ggml_solve_tri(ctx, a, b, true, true, false);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "a") == 0) {
                // note: avoid zeros in the diagonal
                init_tensor_tril(t, 0.1, 1.0f);
            } else if (nan_out && strcmp(t->name, "out") == 0) {
                std::vector<float> data(ggml_nelements(t), NAN);
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else {
                init_tensor_uniform(t, -1.0f, 1.0f);
            }
        }
    }
};

// GGML_OP_DIAG
struct test_diag : public test_case {
    const ggml_type              type;
    const std::array<int64_t, 4> ne;

    std::string vars() override { return VARS_TO_STR2(type, ne); }

    test_diag(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne = { 10, 1, 4, 3 })
        : type(type), ne(ne) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        GGML_ASSERT(ne[1] == 1);
        ggml_tensor * a = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        ggml_set_param(a);
        ggml_set_name(a, "a");

        ggml_tensor * out = ggml_diag(ctx, a);
        ggml_set_name(out, "out");

        return out;
    }
};

// GGML_OP_LIGHTNING_INDEXER
struct test_lightning_indexer : public test_case {
    const int64_t hsk; // indexer K head size
    const int64_t nh; // num indexer heads
    const int64_t kv; // kv size
    const int64_t nb; // batch size
    const int64_t ns; // num streams
    const int64_t nm; // ne[3] of mask

    const ggml_type type_K;
    const int pad;

    std::string vars() override {
        return VARS_TO_STR7(hsk, nh, kv, nb, ns, nm, type_K) + (pad ? ",pad=" + std::to_string(pad) : "");
    }

    double max_nmse_err() override {
        return 1e-6;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (nb >= 8 && pad % 8 == 0 && strcmp(ggml_backend_reg_name(reg), "SYCL") == 0) {
            // BF16 XMX rounds both operands before the F32 accumulation.
            const int type_bit = type_K == GGML_TYPE_F32 ? 1 : type_K == GGML_TYPE_F16 ? 2 : type_K == GGML_TYPE_BF16 ? 4 : 0;
            const char * enabled   = std::getenv("GGML_SYCL_LIGHTNING_INDEXER");
            const char * precision = std::getenv("GGML_SYCL_DYNAMIC_PRECISION");
            const char * types     = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES");
            const char * shapes    = std::getenv("GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES");
            static const std::regex bf16("BF16", std::regex::icase);
            if (enabled && std::atoi(enabled) && precision && std::regex_match(precision, bf16) &&
                    ((types ? std::atoi(types) : 7) & type_bit) && (!shapes || (std::atoi(shapes) & (64 | 128)))) {
                return 1e-5;
            }
        }
        return test_case::max_nmse_err(backend);
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return ((2 * hsk + 2) * nh + 1) * kv * nb * ns;
    }

    test_lightning_indexer(int64_t hsk = 128, int64_t nh = 64, int64_t kv = 256, int64_t nb = 128, int64_t ns = 1, int64_t nm = 1, ggml_type type_K = GGML_TYPE_F16, int pad = 0)
        : hsk(hsk), nh(nh), kv(kv), nb(nb), ns(ns), nm(nm), type_K(type_K), pad(pad) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk + pad, nh, nb, ns);
        ggml_set_param(q);
        if (pad) {
            ggml_set_name(q, "q_base");
            q = ggml_view_4d(ctx, q, hsk, nh, nb, ns, q->nb[1], q->nb[2], q->nb[3], pad * sizeof(float));
        }
        ggml_set_name(q, "q");

        ggml_tensor * k = ggml_new_tensor_4d(ctx, type_K, hsk + pad, 1, kv, ns);
        ggml_set_param(k);
        if (pad) {
            ggml_set_name(k, "k_base");
            k = ggml_view_4d(ctx, k, hsk, 1, kv, ns, k->nb[1], k->nb[2], k->nb[3], pad * ggml_type_size(type_K));
        }
        ggml_set_name(k, "k");

        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, nb, 1, ns);
        ggml_set_param(w);
        ggml_set_name(w, "w");

        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nm);
        ggml_set_param(m);
        ggml_set_name(m, "m");

        ggml_tensor * out = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                init_tensor_kq_mask(t);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_TOP_K_MASK
struct test_top_k_mask : public test_case {
    const ggml_type type;
    const int64_t n_kv;
    const int64_t n_blk;   // 0: no blocks, a pick is a cell
    const int64_t n_pick;  // number of blocks, ignored without blocks
    const int64_t n_top;
    const int64_t n_extra; // 0: no extra cells
    const bool    score;   // false: every pick is live
    const int64_t nb;      // rows per stream
    const int64_t nh;      // rows of top_k per mask row, broadcast over ne2
    const int64_t ns;      // streams
    const bool    real;    // blocks of consecutive cells, live picks, as in a real cache
    const bool    bcast;   // one mask row for all rows and streams

    std::string vars() override {
        return VARS_TO_STR12(type, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, nh, ns, real, bcast);
    }

    // the result is a copy of the mask or -inf, the harness checks the -inf pattern, the finite values must match exactly
    double max_err() override {
        return 0.0;
    }

    double err(const float * a, const float * b, size_t n) override {
        double result = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isfinite(a[i]) && std::isfinite(b[i])) {
                result = std::max(result, (double) fabsf(a[i] - b[i]));
            }
        }
        return result;
    }

    size_t op_size(ggml_tensor * t) override {
        const size_t ts = ggml_type_size(type);
        const size_t nc = std::max<int64_t>(n_blk, 1);
        return ggml_nbytes(t) + nb*nh*ns*(n_top*(sizeof(int32_t) + (score ? sizeof(float) : 0) + nc*(sizeof(int32_t) + 2*ts)) + n_extra*(sizeof(int32_t) + 2*ts));
    }

    test_top_k_mask(ggml_type type = GGML_TYPE_F16, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t nh = 1, int64_t ns = 1, bool real = false,
            bool bcast = false)
        : type(type), n_kv(n_kv), n_blk(n_blk), n_pick(n_blk ? n_pick : n_kv), n_top(n_top), n_extra(n_extra), score(score),
          nb(nb), nh(nh), ns(ns), real(real), bcast(bcast) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * m = bcast ? ggml_new_tensor_1d(ctx, type, n_kv) : ggml_new_tensor_4d(ctx, type, n_kv, nb, 1, ns);
        ggml_set_name(m, "m");

        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, nh, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, nh, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, nh, ns);
            ggml_set_name(extra, "extra");
        }

        ggml_tensor * out = ggml_top_k_mask(ctx, m, top_k, s, blocks, extra);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 gen(0x4B50);

        // cells and picks sometimes fall out of range, the op skips them
        auto init_cells = [&](ggml_tensor * t) {
            std::vector<int32_t> data(ggml_nelements(t));
            if (real) {
                // block p holds cells p*n_blk..p*n_blk + n_blk - 1, the extra cells are the last cells
                const bool is_blocks = strcmp(t->name, "blocks") == 0;
                for (int64_t i = 0; i < (int64_t) data.size(); ++i) {
                    const int64_t c = is_blocks ? i : n_kv - 1 - i % t->ne[0];
                    data[i] = c < n_kv ? (int32_t) c : (int32_t) n_kv;
                }
            } else {
                std::uniform_int_distribution<int32_t> cell(0, n_kv - 1);
                for (auto & c : data) {
                    const uint32_t r = gen() % 16;
                    c = r == 0 ? (int32_t) n_kv : r == 1 ? -1 : cell(gen);
                }
            }
            ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
        };

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (strcmp(t->name, "m") == 0) {
                if (type == GGML_TYPE_F16) {
                    init_tensor_kq_mask(t);
                } else {
                    std::vector<float> data(ggml_nelements(t));
                    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                    for (auto & v : data) {
                        v = gen() % 4 == 0 ? -INFINITY : dis(gen);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
                }
            } else if (strcmp(t->name, "score") == 0) {
                // -inf marks the picks a row cannot see
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for (auto & v : data) {
                    v = !real && gen() % 4 == 0 ? -INFINITY : dis(gen);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "top_k") == 0) {
                std::vector<int32_t> data(ggml_nelements(t));
                std::vector<int32_t> order(n_pick);
                for (int64_t r = 0; r < ggml_nrows(t); ++r) {
                    for (int64_t i = 0; i < n_pick; ++i) {
                        order[i] = i;
                    }
                    std::shuffle(order.begin(), order.end(), gen);
                    for (int64_t j = 0; j < n_top; ++j) {
                        const bool out = !real && j == 0 && r % 5 == 0;
                        data[r*n_top + j] = out ? (r % 2 ? -1 : (int32_t) n_pick) : order[j % n_pick];
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
            } else if (strcmp(t->name, "blocks") == 0 || strcmp(t->name, "extra") == 0) {
                init_cells(t);
            } else {
                // the harness sentinels and the output, the callback checks the sentinels for NaN
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_CUSTOM: the internal op "ggml_internal_top_k_rows" (qwen4exp QSA), the inputs of test_top_k_mask,
// the result is a list of cells per group of n_group rows or the mask of each row over its group's list
struct test_top_k_rows : public test_top_k_mask {
    const ggml_type type_res;
    const int64_t   n_pad;
    const int64_t   n_group;

    std::string vars() override {
        return VARS_TO_STR11(type_res, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, ns, n_pad, n_group);
    }

    test_top_k_rows(ggml_type type_res = GGML_TYPE_I32, int64_t n_kv = 256, int64_t n_blk = 4, int64_t n_pick = 64,
            int64_t n_top = 16, int64_t n_extra = 3, bool score = true, int64_t nb = 32, int64_t ns = 1, int64_t n_pad = 5,
            bool real = false, int64_t n_group = 1)
        : test_top_k_mask(GGML_TYPE_F16, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, 1, ns, real), type_res(type_res), n_pad(n_pad),
          n_group(n_group) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, nb, 1, ns);
        ggml_set_name(top_k, "top_k");

        ggml_tensor * s = nullptr;
        if (score) {
            s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, nb, 1, ns);
            ggml_set_name(s, "score");
        }

        ggml_tensor * blocks = nullptr;
        if (n_blk > 0) {
            blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pick);
            ggml_set_name(blocks, "blocks");
        }

        ggml_tensor * extra = nullptr;
        if (n_extra > 0) {
            extra = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_extra, nb, 1, ns);
            ggml_set_name(extra, "extra");
        }

        const int64_t n_list = n_group == 1 ? n_top : std::min(n_pick, n_group*n_top);
        const int64_t n_res  = n_list*std::max<int64_t>(n_blk, 1) + n_group*n_extra + n_pad;

        const int64_t n_grp1 = (nb + n_group - 1)/n_group;
        const int64_t ne1    = type_res == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

        ggml_tensor * args[] = { top_k, s, blocks, extra };
        ggml_tensor * out = ggml_custom_4d(ctx, type_res, n_res, ne1, 1, ns, args, 4, nullptr, GGML_N_TASKS_MAX,
                const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
        memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        ggml_set_name(out, "out");

        return out;
    }
};

// Deserializable generic test case
struct input_tensor {
    ggml_type type;
    std::array<int64_t, 4> ne;
    std::array<size_t, 4> nb; // strides (0 = use default contiguous strides)
};

static bool is_non_contiguous(const input_tensor & src) {
    if (src.nb[0] == 0) {
        return false;
    }
    const size_t default_nb0 = ggml_type_size(src.type);
    const size_t default_nb1 = default_nb0 * (src.ne[0] / ggml_blck_size(src.type));
    const size_t default_nb2 = default_nb1 * src.ne[1];
    const size_t default_nb3 = default_nb2 * src.ne[2];
    return src.nb[0] != default_nb0 ||
           src.nb[1] != default_nb1 ||
           src.nb[2] != default_nb2 ||
           src.nb[3] != default_nb3;
}

static std::string var_to_str(const std::vector<input_tensor>& sources) {
    std::ostringstream oss;
    bool first = true;
    for (const auto& src : sources) {
        if (!first) oss << ",";
        oss << ggml_type_name(src.type) << "[" << src.ne[0] << "," << src.ne[1] << "," << src.ne[2] << "," << src.ne[3] << "]";
        if (is_non_contiguous(src)) {
            oss << "nb[" << src.nb[0] << "," << src.nb[1] << "," << src.nb[2] << "," << src.nb[3] << "]";
        }
        first = false;
    }
    return oss.str();
}

static std::string var_to_str(const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)>& params) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i] != 0) {
            if (!first) oss << ",";
            oss << i << ":" << params[i];
            first = false;
        }
    }
    oss << "]";
    return oss.str();
}


struct test_generic_op : public test_case {
    const ggml_op op;
    const ggml_type type;
    const std::array<int64_t, 4> ne;
    const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params;

    const std::vector<input_tensor> sources;
    const std::string name;

    std::string vars() override {
        if (name.empty()) {
            return VARS_TO_STR4(type, ne, op_params, sources);
        }

        return VARS_TO_STR5(name, type, ne, op_params, sources);
    }

    test_generic_op(ggml_op op, ggml_type type, std::array<int64_t, 4> ne,
                    std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params,
                    std::vector<input_tensor> sources, std::string name = "")
        : op(op), type(type), ne(ne), op_params(op_params), sources(sources), name(std::move(name)) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t source_count = std::min(sources.size(), (size_t)GGML_MAX_SRC);

        std::array<ggml_tensor *, GGML_MAX_SRC> source_tensors;
        for (size_t i = 0; i < source_count; ++i) {
            const input_tensor& src = sources[i];

            if (is_non_contiguous(src)) {
                size_t total_size;
                const size_t blck_size = ggml_blck_size(src.type);
                if (blck_size == 1) {
                    total_size = ggml_type_size(src.type);
                    for (int d = 0; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                } else {
                    total_size = src.ne[0] * src.nb[0] / blck_size;
                    for (int d = 1; d < 4; d++) {
                        total_size += (src.ne[d] - 1) * src.nb[d];
                    }
                }

                // Convert bytes to elements, padded to block size for quantized types
                const size_t type_size = ggml_type_size(src.type);
                size_t backing_elements = (total_size * blck_size + type_size - 1) / type_size;
                backing_elements = ((backing_elements + blck_size - 1) / blck_size) * blck_size;
                ggml_tensor * backing = ggml_new_tensor_1d(ctx, src.type, backing_elements);
                source_tensors[i] = ggml_view_4d(ctx, backing,
                    src.ne[0], src.ne[1], src.ne[2], src.ne[3],
                    src.nb[1], src.nb[2], src.nb[3], 0);
                // nb[0] does not get set by view_4d, so set it manually
                source_tensors[i]->nb[0] = src.nb[0];
            } else {
                source_tensors[i] = ggml_new_tensor_4d(ctx, src.type, src.ne[0], src.ne[1], src.ne[2], src.ne[3]);
            }
        }

        // Ops with an inplace flag create a view of src[0] as their output.
        bool inplace = false;
        if (op == GGML_OP_SET || op == GGML_OP_ACC) {
            inplace = op_params[4] != 0;
        } else if (op == GGML_OP_ADD_REL_POS) {
            inplace = op_params[0] != 0;
        }

        ggml_tensor * out;
        if (inplace && source_count > 0) {
            out = ggml_view_tensor(ctx, source_tensors[0]);
        } else {
            out = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        }
        out->op = op;
        for (size_t i = 0; i < source_count; ++i) {
            out->src[i] = source_tensors[i];
        }

        memcpy(out->op_params, op_params.data(), GGML_MAX_OP_PARAMS);
        ggml_set_name(out, "out");

        return out;
    }

    double max_nmse_err() override {
        switch (op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_IM2COL:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
            return 5e-4;
        case GGML_OP_SOFT_MAX:
            return 1e-6;
        case GGML_OP_RWKV_WKV7:
            return 5e-3;
        case GGML_OP_FLASH_ATTN_EXT:
        {
            // Scale error with kv length to account for accumulating floating point error
            const int64_t kv = sources[1].ne[1];
            return 5e-4 * std::max(1.0, kv / 20000.0);
        }
        default:
            return 1e-7;
        }
    }

    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * out = ggml_get_tensor(ctx, "out");

        std::random_device rd;
        std::default_random_engine rng(rd());

        for (size_t i = 0; i < sources.size() && i < GGML_MAX_SRC; i++) {
            ggml_tensor * t = out->src[i];
            if (!t) {
                break;
            }

            // FLASH_ATTN_EXT: src[3] is the KQ mask
            if (op == GGML_OP_FLASH_ATTN_EXT && i == 3) {
                init_tensor_kq_mask(t);
                continue;
            }

            if (t->type == GGML_TYPE_I32 || t->type == GGML_TYPE_I64) {
                if (op == GGML_OP_GET_ROWS || op == GGML_OP_GET_ROWS_BACK) {
                    const int64_t num_rows = sources[0].ne[1];
                    const int64_t nels = ggml_nelements(t);
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, num_rows - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_SET_ROWS) {
                    init_set_rows_row_ids(t, ne[1]);
                } else if (op == GGML_OP_ROPE) {
                    const int mode = op_params[2];
                    const int64_t nels = (mode & GGML_ROPE_TYPE_MROPE) ? ne[2] * 4 : ne[2];
                    std::vector<int32_t> data(nels);
                    std::uniform_int_distribution<int32_t> dist(0, ne[2] - 1);
                    for (int64_t i = 0; i < nels; i++) {
                        data[i] = dist(rng);
                    }
                    ggml_backend_tensor_set(t, data.data(), 0, nels * sizeof(int32_t));
                } else if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_ADD_ID) {
                    const int64_t n_expert = (op == GGML_OP_MUL_MAT_ID) ? sources[0].ne[2] : sources[1].ne[1];
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i % n_expert;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else if (op == GGML_OP_SSM_SCAN) {
                    for (int64_t r = 0; r < ggml_nrows(t); r++) {
                        std::vector<int32_t> data(t->ne[0]);
                        for (int32_t i = 0; i < t->ne[0]; i++) {
                            data[i] = i;
                        }
                        std::shuffle(data.begin(), data.end(), rng);
                        ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                    }
                } else {
                    init_tensor_uniform(t);
                }
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

struct llama_hparams {
    uint32_t n_vocab;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    static constexpr uint32_t n_layer = 1;
    uint32_t n_rot;
    uint32_t n_embd_head; // dimension of values (d_v)
    uint32_t n_ff;

    float f_norm_eps;
    float f_norm_rms_eps;

    // cparams
    static constexpr uint32_t n_ctx = 512; // user-specified context size
    static constexpr uint32_t n_ctx_orig = n_ctx;

    // batch
    int32_t n_tokens;

    // llm_build_context
    static constexpr int32_t n_kv    = 32; // size of KV cache to consider (n_kv <= n_ctx
    static constexpr int32_t kv_head = 1;  // index of where we store new KV data in the cache

    uint32_t n_embd_gqa() const { // dimension of key embeddings across all k-v heads
        return n_embd_head * n_head_kv;
    }
};

// LLM base class
struct test_llm : public test_case {
    llama_hparams hp;

protected:
    test_llm(llama_hparams hp)
        : hp(std::move(hp)) {
    }

public:
    struct ggml_tensor * llm_build_norm(
            struct ggml_context * ctx,
             struct ggml_tensor * cur,
             struct ggml_tensor * mw,
             struct ggml_tensor * mb,
                  llm_norm_type   type) {
        switch (type) {
            case LLM_NORM:     cur = ggml_norm    (ctx, cur, hp.f_norm_eps); break;
            case LLM_NORM_RMS: cur = ggml_rms_norm(ctx, cur, hp.f_norm_rms_eps); break;
        }
        cur = ggml_mul(ctx, cur, mw);
        if (mb) {
            cur = ggml_add(ctx, cur, mb);
        }
        return cur;
    }

    void llm_build_kv_store(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * k_cur,
             struct ggml_tensor * v_cur) {
        // compute the transposed [n_tokens, n_embd] V matrix
        struct ggml_tensor * v_cur_t = ggml_transpose(ctx, ggml_reshape_2d(ctx, v_cur, hp.n_embd_gqa(), hp.n_tokens));

        struct ggml_tensor * k_cache_view = ggml_view_1d(ctx, k_l, hp.n_tokens*hp.n_embd_gqa(),
                (ggml_row_size(k_l->type, hp.n_embd_gqa()))*hp.kv_head);

        struct ggml_tensor * v_cache_view = ggml_view_2d(ctx, v_l, hp.n_tokens, hp.n_embd_gqa(),
                (  hp.n_ctx)*ggml_element_size(v_l),
                (hp.kv_head)*ggml_element_size(v_l));

        // important: storing RoPE-ed version of K in the KV cache!
        ggml_cpy(ctx, k_cur,   k_cache_view);
        ggml_cpy(ctx, v_cur_t, v_cache_view);
    }

    struct ggml_tensor * llm_build_kqv(
            struct ggml_context * ctx,
             struct ggml_tensor * k_l,
             struct ggml_tensor * v_l,
             struct ggml_tensor * q_cur,
             struct ggml_tensor * kq_mask,
                        float     kq_scale) {
        struct ggml_tensor * q = ggml_permute(ctx, q_cur, 0, 2, 1, 3);

        struct ggml_tensor * k =
            ggml_view_3d(ctx, k_l,
                    hp.n_embd_head, hp.n_kv, hp.n_head_kv,
                    ggml_row_size(k_l->type, hp.n_embd_gqa()),
                    ggml_row_size(k_l->type, hp.n_embd_head),
                    0);

        struct ggml_tensor * kq = ggml_mul_mat(ctx, k, q);

        kq = ggml_soft_max_ext(ctx, kq, kq_mask, kq_scale, 0.0f);

        // split cached v into n_head heads
        struct ggml_tensor * v =
            ggml_view_3d(ctx, v_l,
                    hp.n_kv, hp.n_embd_head, hp.n_head_kv,
                    ggml_element_size(v_l)*hp.n_ctx,
                    ggml_element_size(v_l)*hp.n_ctx*hp.n_embd_head,
                    0);

        struct ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);

        struct ggml_tensor * kqv_merged = ggml_permute(ctx, kqv, 0, 2, 1, 3);

        struct ggml_tensor * cur = ggml_cont_2d(ctx, kqv_merged, hp.n_embd_head*hp.n_head, hp.n_tokens);

        struct ggml_tensor * wo = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
        cur = ggml_mul_mat(ctx, wo, cur);

        return cur;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->type == GGML_TYPE_I32) {
                // pos
                std::vector<int> data(hp.n_tokens);
                for (int i = 0; i < hp.n_tokens; i++) {
                    data[i] = rand() % hp.n_ctx;
                }
                ggml_backend_tensor_set(t, data.data(), 0, hp.n_tokens * sizeof(int));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// Llama
struct test_llama : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;
    bool fused;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "LLAMA";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    bool run_whole_graph() override { return fused; }

    test_llama(int n_tokens = 1, bool fused = false)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 32,
            /*n_head_kv      =*/ 32,
            /*n_rot          =*/ 100,
            /*n_embd_head    =*/ 100,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 0.f,
            /*f_norm_rms_eps =*/ 1e-5f,
            /*n_tokens       =*/ n_tokens,
        })
        , fused(fused)
    {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            struct ggml_tensor * inpSA = inpL;

            // norm
            ggml_tensor * attn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, inpL, attn_norm, nullptr, LLM_NORM_RMS);

            // self-attention
            {
                ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd);
                ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());
                ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd_gqa());

                // compute Q and K and RoPE them
                struct ggml_tensor * Qcur = ggml_mul_mat(ctx, wq, cur);
                struct ggml_tensor * Kcur = ggml_mul_mat(ctx, wk, cur);
                struct ggml_tensor * Vcur = ggml_mul_mat(ctx, wv, cur);

                Qcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens), inp_pos, nullptr,
                    hp.n_rot, 0, hp.n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);

            // feed-forward network
            ggml_tensor * ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            cur = llm_build_norm(ctx, ffn_inp, ffn_norm, nullptr, LLM_NORM_RMS);

            ggml_tensor * ffn_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff,   hp.n_embd);
            ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
            struct ggml_tensor * tmp = ggml_mul_mat(ctx, ffn_up, cur);
            cur = ggml_mul_mat(ctx, ffn_gate, cur);
            cur = ggml_silu(ctx, cur);
            cur = ggml_mul(ctx, cur, tmp);
            cur = ggml_mul_mat(ctx, ffn_down, cur);

            cur = ggml_add(ctx, cur, ffn_inp);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, nullptr, LLM_NORM_RMS);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};

// Falcon
struct test_falcon : public test_llm {
    static constexpr float freq_base = 10000.0f;
    static constexpr float freq_scale = 1.0f;
    static constexpr float ext_factor = 0.0f;
    static constexpr float attn_factor = 1.0f;
    static constexpr float beta_fast = 32.0f;
    static constexpr float beta_slow = 1.0f;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "FALCON";
    }

    std::string vars() override {
        auto n_tokens = hp.n_tokens;
        return VARS_TO_STR1(n_tokens);
    }

    double max_nmse_err() override {
        return 2e-3;
    }

    test_falcon(int n_tokens = 1)
        : test_llm({
            /*n_vocab        =*/ 32000,
            /*n_embd         =*/ 3200,
            /*n_head         =*/ 50,
            /*n_head_kv      =*/ 1,
            /*n_rot          =*/ 64,
            /*n_embd_head    =*/ 64,
            /*n_ff           =*/ 8640,
            /*f_norm_eps     =*/ 1e-5f,
            /*f_norm_rms_eps =*/ 0.f,
            /*n_tokens       =*/ n_tokens,
        }) {
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        struct ggml_tensor * cur;
        struct ggml_tensor * inpL;

        inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_tokens);

        // inp_pos - contains the positions
        struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hp.n_tokens);

        // KQ_mask (mask for 1 head, it will be broadcasted to all heads)
        struct ggml_tensor * KQ_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hp.n_kv, hp.n_tokens, 1);

        ggml_tensor * k_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);
        ggml_tensor * v_l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1638400);

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            // norm
            ggml_tensor * attn_norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
            ggml_tensor * attn_norm = llm_build_norm(ctx, inpL, attn_norm_w, attn_norm_b, LLM_NORM);

            // self-attention
            {
                cur = attn_norm;

                ggml_tensor * wqkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_embd + 2*hp.n_embd_gqa());

                cur = ggml_mul_mat(ctx, wqkv, cur);

                struct ggml_tensor * Qcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd,     hp.n_tokens, cur->nb[1], 0*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Kcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd)));
                struct ggml_tensor * Vcur = ggml_cont(ctx, ggml_view_2d(ctx, cur, hp.n_embd_gqa(), hp.n_tokens, cur->nb[1], 1*sizeof(float)*(hp.n_embd + hp.n_embd_gqa())));

                Qcur = ggml_reshape_3d(ctx, Qcur, hp.n_embd_head, hp.n_head,    hp.n_tokens);
                Kcur = ggml_reshape_3d(ctx, Kcur, hp.n_embd_head, hp.n_head_kv, hp.n_tokens);

                // using mode = 2 for neox mode
                Qcur = ggml_rope_ext(
                    ctx, Qcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                Kcur = ggml_rope_ext(
                    ctx, Kcur, inp_pos, nullptr, hp.n_rot, 2, hp.n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
                );

                llm_build_kv_store(ctx, k_l, v_l, Kcur, Vcur);

                cur = llm_build_kqv(ctx, k_l, v_l, Qcur, KQ_mask, 1.0f/sqrtf(float(hp.n_embd_head)));
            }

            struct ggml_tensor * ffn_inp = cur;

            // feed forward
            {
                ggml_tensor * ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_embd, hp.n_ff);
                ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, hp.n_ff, hp.n_embd);
                cur = attn_norm;
                cur = ggml_mul_mat(ctx, ffn_up, cur);
                cur = ggml_gelu(ctx, cur);
                cur = ggml_mul_mat(ctx, ffn_down, cur);
            }

            cur = ggml_add(ctx, cur, ffn_inp);

            cur = ggml_add(ctx, cur, inpL);

            // input for next layer
            inpL = cur;
        }

        cur = inpL;

        ggml_tensor * output_norm   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_tensor * output_norm_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        cur = llm_build_norm(ctx, cur, output_norm, output_norm_b, LLM_NORM);

        // lm_head
        ggml_tensor * output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hp.n_embd, hp.n_vocab);
        cur = ggml_mul_mat(ctx, output, cur);

        return cur;
    }
};


// ###########################################
// ## Section 3: GGML Op Test Instantiation ##
// ###########################################
static const ggml_type all_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
};

static const ggml_type base_types[] = {
    GGML_TYPE_F32, GGML_TYPE_F16,
    GGML_TYPE_Q8_0, // for I8MM tests
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1, // for I8MM tests
    GGML_TYPE_Q4_K,
    GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, // TODO: or "other"
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_IQ2_XXS
};

static const ggml_type other_types[] = {
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_BF16,
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

// Test cases for evaluation: should try to cover edge cases while using small input sizes to keep the runtime low
static std::vector<std::unique_ptr<test_case>> make_test_cases_eval() {
    std::vector<std::unique_ptr<test_case>> test_cases;
    std::default_random_engine rng(0);

    // unary ops
    test_cases.emplace_back(new test_unary_softplus_neg());
    test_cases.emplace_back(new test_unary_elu_small(-1e-5f));
    test_cases.emplace_back(new test_unary_elu_small(-1.0f));
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_UNARY_OP_COUNT; op++) {
                if (op == GGML_UNARY_OP_XIELU) {
                    continue; // need extra params, separate test
                }
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 128, 2, 2, 2 }, v, true));
                test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 5, 7, 11, 13 }, v));
                if (v == 1) {
                    test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 5, 7, 2, 2 }, v, true));
                }
                if (type == GGML_TYPE_F16) {
                    test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 33, 2, 2, 2 }, v));
                    test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 65, 2, 2, 2 }, v));
                    test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 127, 2, 2, 2 }, v));
                    if (v == 0) {
                        test_cases.emplace_back(new test_unary((ggml_unary_op) op, type, { 65536, 2, 1, 1 }, v));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_unary(GGML_UNARY_OP_SIGMOID, GGML_TYPE_F32, { 16, 4, 1, 1 }));
    test_cases.emplace_back(new test_unary(GGML_UNARY_OP_TANH, GGML_TYPE_F32, { 16, 4, 1, 1 }));

    // fused relu + sqr (squared ReLU)
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_relu_sqr(type, { 128, 2, 2, 2 }));
        test_cases.emplace_back(new test_relu_sqr(type, { 5, 7, 11, 13 }));
    }

    // fused unary + mul (gated activations that are not expressed as GGML_OP_GLU)
    for (ggml_unary_op op : { GGML_UNARY_OP_GELU, GGML_UNARY_OP_SILU, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16 }) {
            for (bool swap : { false, true }) {
                test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, swap));
            }
            test_cases.emplace_back(new test_unary_mul(op, type, { 5, 7, 11, 13 }));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "pad_unary"));
            // a view only stays out from between the two ops when the unary result is second
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "pad_other"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, true, "halves"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "consumer"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "bcast"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "rep_ne0"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "view_mid"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "gate"));
            // must not fuse
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "strided_dim1"));
            test_cases.emplace_back(new test_unary_mul(op, type, { 128, 2, 2, 2 }, false, "packed", "reuse"));
        }
    }

    // fused add + unary + mul: the delta-net alpha gate, bias and scale broadcast over dim 0
    for (ggml_unary_op op : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 512, 1, 1 }));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 5, 7, 11, 13 }));
        // one token: no broadcast left, and the unary result may be either MUL operand
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 1, 1, 1 }, true, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "consumer"));
        // must not fuse
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "same_shape"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "rep_ne0"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F32, { 32, 7, 1, 1 }, false, "bcast", "reuse"));
        test_cases.emplace_back(new test_add_unary_mul(op, GGML_TYPE_F16, { 32, 7, 1, 1 }));
    }
    // a unary op with no fused kernel must fall back to the three-op chain
    test_cases.emplace_back(new test_add_unary_mul(GGML_UNARY_OP_GELU, GGML_TYPE_F32, { 32, 7, 1, 1 }));

    // fused [SCALE ->] UNARY [-> SCALE] chains
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_EXP,        type, { 256, 16, 1, 1 }, -0.5f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 133,  7, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "pre"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID,    type, { 256, 16, 1, 1 }, 1.0f,  0.0f, 1.0f, 1e-4f, "post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_QUICK, type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU_ERF,   type, { 256, 16, 1, 1 }, 0.5f,  0.1f, 1.5f, -0.1f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SOFTPLUS,   type, { 256, 16, 1, 1 }, 0.69314718f, 0.0f, 1.44269504f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 256, 16, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 32768, 2, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_TANH,       type, { 100032, 8, 1, 1 }, 1.0f / 30.0f, 0.0f, 30.0f, 0.0f, "pre_post"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SILU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
        test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_GELU,       type, { 256, 16, 1, 1 }, 0.25f, 0.0f, 1.0f, 0.0f, "glu_guard"));
    }
    test_cases.emplace_back(new test_unary_scale_fusion(GGML_UNARY_OP_SIGMOID, GGML_TYPE_F32, { 256, 16, 1, 1 }, 0.25f, 0.0f, 2.0f, 0.0f, "lower"));

    // SNAKE activation fusion: x + sin(a*x)^2 * inv_b
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_snake_fuse(type, {   5,   7, 1, 1}));   // primes sub-block
        test_cases.emplace_back(new test_snake_fuse(type, {  33,  32, 1, 1}));   // boundary
        test_cases.emplace_back(new test_snake_fuse(type, {1025,  13, 1, 1}));   // large prime, grid-stride
        test_cases.emplace_back(new test_snake_fuse(type, { 128,  16, 1, 1}));   // power-of-two
        test_cases.emplace_back(new test_snake_fuse(type, { 256, 192, 1, 1}));   // BigVGAN-ish
        test_cases.emplace_back(new test_snake_fuse(type, {   3, 65537, 1, 1}));
        // higher-rank shapes: matcher must reject fusion, fallback to naive chain
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 1}));   // ne[2] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 1, 2}));   // ne[3] > 1
        test_cases.emplace_back(new test_snake_fuse(type, {  64,  32, 2, 3}));   // ne[2] > 1 and ne[3] > 1
    }
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32, {16776961, 1, 1, 1}));

    // the fused op chains of the Inkling 2 graph
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_situ({1152, 8, n_tokens}, 4.0f, 25.0f));
    }
    test_cases.emplace_back(new test_situ({64, 2, 5}, 2.0f, 10.0f));
    for (bool with_w : { false, true }) {
        for (bool with_f : { false, true }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {128, 24, 1, 1}, {128, 4, 7, 1}, {16, 24, 3, 1}, {1500, 2, 3, 2} }) {
                test_cases.emplace_back(new test_l2_clip(ne, with_w, with_f, ne[0] == 16 ? 8.0f : 22.6f));
            }
        }
    }
    for (int64_t n_tokens : { 1, 3, 32 }) {
        test_cases.emplace_back(new test_rel_bias(16, 1024, 1, 24, n_tokens));
    }
    test_cases.emplace_back(new test_rel_bias(16, 33, 0, 3, 2));
    test_cases.emplace_back(new test_rel_bias(4, 7, 4, 63, 8201));     // several column tiles per block and a partial last tile
    test_cases.emplace_back(new test_rel_bias(5, 37, 1, 6, 11));       // K < 16 and a partial last column tile
    test_cases.emplace_back(new test_rel_bias(17, 50, 1, 6, 3));       // K > 16 takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 1));    // a zero row before w takes the unfused path, the case checks only the result
    test_cases.emplace_back(new test_rel_bias(16, 50, 1, 6, 3, 0, 1)); // a zero column after the K values of w takes the unfused path, the case checks only the result
    for (int64_t H : { 0, 8 }) {
        for (int64_t n_slots : { 0, 4 }) {
            for (bool res : { false, true }) {
                for (int64_t Ts : { 1, 3, 5, 33 }) {
                    for (int64_t S : { 1, 2 }) {
                        test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, n_slots, res));
                    }
                }
            }
        }
    }
    for (int64_t K : { 2, 3, 8 }) {
        test_cases.emplace_back(new test_short_conv(256, 5, 2, 4, 0, true, K));
        test_cases.emplace_back(new test_short_conv(256, 3, 1, 0, 6, false, K));
    }
    // past read in place from the state cell
    for (int64_t H : { 0, 8 }) {
        for (int64_t Ts : { 1, 3, 33 }) {
            for (int64_t S : { 1, 2 }) {
                test_cases.emplace_back(new test_short_conv(1024, Ts, S, H, 0, true, 4, true));
            }
        }
    }
    for (int64_t T : { 1, 3 }) {
        for (int64_t Q : { 1, 3, 4 }) {
            for (int64_t B : { 1, 3, 12, 16 }) {
                test_cases.emplace_back(new test_depth_mix(2304, B, Q, T));
            }
        }
        test_cases.emplace_back(new test_depth_mix(2304, 5, 3, T, true));
        test_cases.emplace_back(new test_depth_mix(100, 2, 2, T));
        // around one block of elements, with and without n % 4 == 0
        for (int64_t n : { 256, 257, 1001 }) {
            test_cases.emplace_back(new test_depth_mix(n, 4, 1, T));
            test_cases.emplace_back(new test_depth_mix(n, 4, 3, T));
        }
    }
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 1, true));
    // rows of cur that are not 16 byte aligned
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 1));
    // rows of cur that are 16 byte apart but start 4 bytes off a 16 byte boundary: the scalar fallback on the base address
    test_cases.emplace_back(new test_depth_mix(2304, 4, 1, 3, false, 4, 1));
    test_cases.emplace_back(new test_depth_mix(2304, 4, 3, 3, false, 4, 1));
    for (int64_t T : { 1, 4, 8 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, T));
    }
    test_cases.emplace_back(new test_loop_ctrl(256, 40, 3));
    // n = 257: the last pass of the down kernel and the last block of the up kernel are partial
    test_cases.emplace_back(new test_loop_ctrl(257, 40, 3));
    for (int views : { 1, 2 }) {
        for (int64_t T : { 1, 4 }) {
            test_cases.emplace_back(new test_loop_ctrl(2304, 64, T, views));
        }
        test_cases.emplace_back(new test_loop_ctrl(257, 40, 3, views));
    }
    // dst is cur itself, with cur read directly and msg read directly or from its column
    for (int views : { 0, 1 }) {
        test_cases.emplace_back(new test_loop_ctrl(2304, 64, 4, views, true));
    }

    test_cases.emplace_back(new test_dsv4_hc_comb(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_comb(17, 4));
    test_cases.emplace_back(new test_dsv4_hc_comb(257, 8));
    test_cases.emplace_back(new test_dsv4_hc_comb(17, 20));
    // production n_iter (DeepSeek-V4 uses 20) across batch sizes that cross
    // subgroup and workgroup boundaries; 1 = single-token decode
    for (int64_t n_tokens : {1, 256, 336, 512, 513, 1024, 2048}) {
        test_cases.emplace_back(new test_dsv4_hc_comb(n_tokens, 20));
    }

    test_cases.emplace_back(new test_dsv4_hc_pre(1, 4, 1));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 4, 17));
    test_cases.emplace_back(new test_dsv4_hc_pre(128, 4, 257));
    test_cases.emplace_back(new test_dsv4_hc_pre(4096, 4, 21));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 4, 17, true));
    test_cases.emplace_back(new test_dsv4_hc_pre(4096, 4, 21, true));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 4, 17, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_dsv4_hc_pre(31, 4, 17, true,  GGML_TYPE_BF16));
    for (int64_t n_hc : {1, 2, 3, 5, 8, 65}) {
        test_cases.emplace_back(new test_dsv4_hc_pre(128, n_hc, 17));
        test_cases.emplace_back(new test_dsv4_hc_pre(128, n_hc, 17, true));
    }

    for (int64_t n_tokens : { 1, 7, 257 }) {
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(4096, n_tokens));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, true));
        test_cases.emplace_back(new test_dsv4_hc_weights(31,   n_tokens, false, true));
    }
    test_cases.emplace_back(new test_dsv4_hc_post(1, 1));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17));
    test_cases.emplace_back(new test_dsv4_hc_post(128, 257));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 21, true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true, true));
    test_cases.emplace_back(new test_dsv4_hc_post(2560, 21, true, true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, false, true));
    test_cases.emplace_back(new test_dsv4_hc_post(4096, 1));             // DeepSeek-V4-Flash decode
    test_cases.emplace_back(new test_dsv4_hc_post(2560, 1, true, true)); // Qwen4-Exp decode
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true, true, false));   // sigmoid -> scale gate chain
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, false, true, false));
    test_cases.emplace_back(new test_dsv4_hc_post(2048, 21, true, true, false)); // Qwen4-35B-A3B prompt
    test_cases.emplace_back(new test_dsv4_hc_post(2048, 1, true, true, false));  // Qwen4-35B-A3B decode
    for (bool identity : {false, true}) {
        for (bool gated : {false, true}) {
            test_cases.emplace_back(new test_dsv4_hc_post(31, 17, identity, gated, true, GGML_TYPE_BF16));
        }
    }
    // the sigmoid -> scale gate chain on a strided post, as qwen4exp builds it
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true, true, false, GGML_TYPE_F32,  true));
    test_cases.emplace_back(new test_dsv4_hc_post(31, 17, true, true, false, GGML_TYPE_BF16, true));
    for (int64_t n_embd : {96, 256}) {
        for (int64_t n_tokens : {1, 64}) {
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, true,  true));
            test_cases.emplace_back(new test_dsv4_hc_chain(GGML_TYPE_Q4_0, n_embd, n_tokens, false, false));
        }
    }

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        // blocks with extra cells and scores (k-pool)
        test_cases.emplace_back(new test_top_k_mask(type));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 4, 64, 64, 0, true, 33));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 4, 1024, 512, 3, true, 64, 1, 2));
        // cells without scores (DSA)
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 16, 0, false, 32));
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 64, 0, false, 7, 1, 3));
        test_cases.emplace_back(new test_top_k_mask(type, 4096, 0, 0, 2048, 0, false, 5));
        // one row, no blocks, fewer than 128 picks: no read past the pick list
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 0, 0, 16, 3, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 256, 0, 0, 40, 0, true, 1));
        // one row (single-row kernel) with each optional input combination: no score and no extra, blocks only, blocks and extra without score
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 16, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 0, false, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 4, 200, 32, 5, false, 1));
        // cells with scores and extra cells
        test_cases.emplace_back(new test_top_k_mask(type, 512, 0, 0, 32, 5, true, 9));
        // blocks picked per head, the mask broadcast over the heads
        test_cases.emplace_back(new test_top_k_mask(type, 512, 16, 32, 4, 0, true, 6, 4, 1));
        test_cases.emplace_back(new test_top_k_mask(type, 1024, 8, 128, 16, 8, false, 3, 2, 2));
        // one mask row for all rows and streams (QSA)
        test_cases.emplace_back(new test_top_k_mask(type, 1001, 4, 70, 16, 3, true, 7, 1, 1, false, true));
        test_cases.emplace_back(new test_top_k_mask(type, 512, 8, 16, 32, 7, true, 5, 1, 4, false, true));
    }

    for (ggml_type type : {GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_top_k_rows(type));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 7, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 5, 4, 37));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 3, 2, 11));
        // QSA decode: 512 pools of 4 cells and 3 tail cells, padded to 2304
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 1, 1, 253, true));
        test_cases.emplace_back(new test_top_k_rows(type, 8192, 4, 2048, 512, 3, true, 4, 1, 253));
        // one list per group of rows
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 32, 1, 5, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 8, 1, 0, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 512, 8, 16, 32, 7, true, 10, 4, 37, false, 2));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 0, false, 32, 1, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 1024, 4, 200, 32, 5, false, 6, 2, 11, false, 3));
        test_cases.emplace_back(new test_top_k_rows(type, 4096, 4, 1024, 16, 3, true, 64, 1, 7, false, 32));
        // a partial last group
        test_cases.emplace_back(new test_top_k_rows(type, 256, 4, 64, 16, 3, true, 10, 1, 5, false, 4));
        test_cases.emplace_back(new test_top_k_rows(type, 1001, 4, 70, 16, 3, true, 13, 2, 0, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 256, 0, 0, 16, 2, false, 3, 1, 1, false, 8));
        // QSA prefill: 8 tokens per list
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 64, 1, 232, false, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 16, 1, 232, true, 8));
        test_cases.emplace_back(new test_top_k_rows(type, 32768, 4, 8192, 512, 3, true, 21, 1, 232, true, 8));
    }

    // glu ops
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int v : {0, 1}) {
            for (int op = 0; op < GGML_GLU_OP_COUNT; op++) {
                if (op == GGML_GLU_OP_SWIGLU_OAI || op == GGML_GLU_OP_SWIGLU_CLAMP) {
                    continue;
                }

                for (bool swapped : {false, true}) {
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v, swapped));
                    test_cases.emplace_back(new test_glu((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v, swapped));
                }

                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 128, 2, 2, 2 }, v));
                test_cases.emplace_back(new test_glu_split((ggml_glu_op) op, type, { 5, 7, 11, 13 }, v));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int v : {0, 1}) {
            for (float alpha : {.5f, 1.702f}) {
                for (float limit : {2.0f, 7.0f}) {
                    test_cases.emplace_back(new test_swiglu_oai(type, { 128, 2, 2, 2 }, v, alpha, limit));
                }
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int v : {0, 1}) {
            for (float limit : {2.0f, 10.0f}) {
                test_cases.emplace_back(new test_swiglu_clamp(type, { 128, 2, 2, 2 }, v, limit));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_get_rows(type, 300*256,   5,         4,   1,   2, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   80000, 70000,   2,   1, false));
        test_cases.emplace_back(new test_get_rows(type,     256,   5,         4, 700, 100, false));
    }

    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 1, 8, 2, 1, 1, false));
    // many short rows: one work-group per row pushes the launch range above INT_MAX work-items;
    // keep rows minimal (2 cols for float, one block for quants) so dst stays small
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32,  2, 64, 8500000, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16,  2, 64, 8500000, 1, 1, false));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_Q4_0, 32, 64, 8500000, 1, 1, false));
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                          GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_get_rows_after_mul_mat(type));
    }
    for (ggml_type type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type));
    }
    for (int n : {1, 3, 257}) {
        test_cases.emplace_back(new test_get_rows(GGML_TYPE_F8_E4M3, n, 5, 3, 1, 1, false));
    }
    // many rows of a wide table, as a per-layer embedding lookup does
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F8_E4M3, 160, 100000, 32768, 1, 1, false));
    // past the fused dequant GEMM's column limit the reordered weight goes through the conversion kernels
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_reorder_then_big_batch(type, 128));
    }
    for (ggml_type type : all_types) {
        for (int b : {1, 7}) {
            for (bool v : {false, true}) {
                for (bool vs0 : {false, true}) {
                    test_cases.emplace_back(new test_get_rows(type, 256, 5, 4, b, 1, v, vs0));
                }
            }
        }
    }
    for (int b : {1, 7}) {
        for (bool v : {false, true}) {
            for (bool vs0 : {false, true}) {
                test_cases.emplace_back(new test_get_rows(GGML_TYPE_I32, 256, 5, 4, b, 1, v, vs0));
            }
        }
    }
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F32, 256, 8, 2, 1, 1, false, true, 3));
    test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 256, 8, 2, 1, 1, false, true, 3));
    for (int n : { 31, 33, 64, 128, 256 }) {
        test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, n, 8, 5, 3, 2, false, false));
        test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, n, 8, 5, 3, 2, false, true, 4));
    }

    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 8, 2, 1, false));
    test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_F32, 1, 70000, 4, 1, false)); // row count > CUDA grid-y limit (65535)
    for (ggml_type type : all_types) {
        for (bool v : {false, true}) {
            test_cases.emplace_back(new test_get_rows_back(type, 256, 5, 4, 1, v));
        }
    }
    for (bool v : {false, true}) {
        test_cases.emplace_back(new test_get_rows_back(GGML_TYPE_I32, 256, 5, 4, 1, v));
    }

    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_I64, { 512, 256, 1, 1 }, { 1, 1 }, 128, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_I32, { 256, 5, 1, 3 }, { 1, 1, }, 1, false));
    for (ggml_type src_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type : all_types) {
            for (int b : {1, 7}) {
                for (bool v : {false, true}) {
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 5,  b, 3 }, { 1, 1, }, 1, v));
                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 256, 11, 1, b }, { 2, 3, }, 7, v));

                    test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 3*ggml_blck_size(type), 3, b, 1 }, { 2, 3, }, 2, v));

                    if (ggml_blck_size(type) == 1) {
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 31, 3, b, 1 }, { 2, 3, }, 2, v));
                        test_cases.emplace_back(new test_set_rows(src_type, type, GGML_TYPE_I64, { 33, 5, 1, b }, { 2, 3, }, 1, v));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_I32, { 1, 8, 1, 3 }, { 1, 1 }, 2, true));
    // BF16 source: one case per type covers batch dims, broadcast indices and gaps between rows
    for (ggml_type type : all_types) {
        test_cases.emplace_back(new test_set_rows(GGML_TYPE_BF16, type, GGML_TYPE_I64, { 256, 11, 1, 1 }, { 2, 3, }, 7, true));
    }
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_I32, { 256, 5, 1, 3 }, { 1, 1, }, 1, false));
    test_cases.emplace_back(new test_set_rows(GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_I64, { 1, 8, 1, 3 }, { 1, 1 }, 2, false));
    for (ggml_type dst_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type idx_type : {GGML_TYPE_I32, GGML_TYPE_I64}) {
            for (int64_t ne0 : {31, 33, 64, 128, 256}) {
                for (bool v : {false, true}) {
                    test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, dst_type, idx_type, { ne0, 5, 2, 2 }, { 1, 1 }, 4, v));
                }
            }
        }
    }
    for (ggml_type idx_type : {GGML_TYPE_I32, GGML_TYPE_I64}) {
        for (int64_t ne0 : {64, 128, 256}) {
            for (bool v : {false, true}) {
                test_cases.emplace_back(new test_set_rows(GGML_TYPE_F16, GGML_TYPE_Q8_0, idx_type, { ne0, 5, 2, 2 }, { 1, 1 }, 4, v));
            }
        }
    }

    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode));
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 3 }, mode));
            }
        }
    }
    test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F32, GGML_TYPE_I32, { 128, 32, 8, 1 }, GGML_ROPE_TYPE_IMROPE));
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (int ne2 : {1, 8, 512}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 128, 32, ne2, 1 }, mode, 128, false, true, GGML_TYPE_BF16));
            }
        }
    }
    // partial rotation
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64));
        }
        test_cases.emplace_back(new test_rope_set_rows(GGML_TYPE_F16, GGML_TYPE_I64, { 256, 4, 8, 1 }, mode, 64, false, true, GGML_TYPE_BF16));
    }

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rope_set_rows(type, GGML_TYPE_I64, {128, 2, 3, 2}, mode, 128, true, truncate));
            }
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 3}) {
                for (int k1 : {1, 3}) {
                    for (int s0 : {1, 2}) {
                        for (int s1 : {1, 2}) {
                            for (int p0 : {0, 1}) {
                                for (int p1 : {0, 1}) {
                                    test_cases.emplace_back(new test_pool2d(pool_type, type_input, {10, 10, 3, 1}, k0, k1, s0, s1, p0, p1));
                                }
                            }
                        }
                    }
                }
            }
            // MSA indexer block-max shape: wide 1-D window along ne0, no padding, non-divisible width
            for (int64_t iw : {4096, 4160}) {
                for (int blk : {32, 64, 128}) {
                    test_cases.emplace_back(new test_pool2d(pool_type, type_input, {iw, 2, 1, 1}, blk, 1, blk, 1, 0, 0));
                }
            }
            test_cases.emplace_back(new test_pool2d(pool_type, type_input, {259, 5, 3, 2}, 128, 3, 64, 2, 64, 1));
            test_cases.emplace_back(new test_pool2d(pool_type, type_input, {193, 2, 1, 1}, 128, 1, 128, 1, 128, 2));
        }
    }

    for (ggml_type type_input : {GGML_TYPE_F32}) {
        for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
            for (int k0 : {1, 2, 3}) {
                for (int s0 : {1, 2, 3}) {
                    for (int p0 : {0, 1, 2, 3}) {
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 10,  3, 2, 1 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 11,  1, 3, 2 }, k0, s0, p0));
                        test_cases.emplace_back(new test_pool1d(pool_type, type_input, { 128, 2, 1, 3 }, k0, s0, p0));
                    }
                }
            }
            // one window over the whole row (a row reduction)
            for (int64_t iw : {10, 128, 256, 1000, 2048, 4099}) {
                test_cases.emplace_back(new test_pool1d(pool_type, type_input, { iw, 3, 2, 1 }, (int) iw, (int) iw, 0));
                test_cases.emplace_back(new test_pool1d(pool_type, type_input, { iw, 1024, 1, 1 }, (int) iw, (int) iw, 0));
            }
        }
    }

#if 0
    // >4GB im2col destination. Too slow to run by default.
    // Test cases taken from Wan2.1 T2V 1.3B.
    test_cases.emplace_back(new test_im2col   (GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {832, 480, 192, 4}, {3, 3, 192, 96}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {834, 482, 6, 96},  {3, 3,3, 9216}, 96, 1, 1, 1, 0, 0, 0, 1, 1, 1, false));
#endif

    // im2col 1D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    // deepseek4v / deepseek41v aligner: 3x3 stride-3 unfold (F.unfold == im2col)
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {48, 33, 1024, 1}, {3, 3, 1024, 1}, 3, 3, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 128, 1, 1}, {3, 128, 1280, 1}, 1, 0, 1, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {3000, 384, 1, 1}, {3, 384,  384, 1}, 1, 0, 1, 0, 1, 0, false));
    // 1D convs of an audio decoder: long sequences, dilated taps, pointwise kernels
    for (int d0 : {1, 3, 9}) {
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {2000 + 6 * d0, 96, 1, 1}, {7, 96, 96, 1}, 1, 0, 0, 0, d0, 0, false));
    }
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {1500, 192, 1, 1}, {1, 192, 192, 1}, 1, 0, 0, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {1001, 64, 1, 1}, {5, 64, 64, 1}, 2, 0, 2, 0, 1, 0, false));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {777, 48, 2, 1}, {3, 48, 48, 1}, 1, 0, 4, 0, 3, 0, false));
    // several rows of a few output-col blocks each: a thread's range of blocks can start mid-row
    for (int64_t n : {5, 7}) {
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {600, 8, n, 1}, {3, 8, 8, 1}, 1, 0, 1, 0, 1, 0, false));
    }
    // depthwise dilated conv of qwen4exp PLE: one channel, so a CUDA block covers many output positions, the last one partly
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {2050, 1, 16, 1}, {4, 1, 1, 1}, 1, 0, 0, 0, 3, 0, false));
    // OW 200000 needs more than 65535 CUDA blocks of 3 output positions, so the blocks loop over OW
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F16, {200064, 1, 1, 1}, {65, 1, 1, 1}, 1, 0, 0, 0, 1, 0, false));
    // 2D with a kernel one row tall: with p1 > 0 some output rows fall outside the input height
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {40, 6, 8, 1}, {3, 1, 8, 4}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {40, 6, 8, 1}, {3, 1, 8, 4}, 1, 1, 1, 0, 1, 1, true));
    for (int s0 : {1, 3}) {
        for (int p0 : {0, 3}) {
            for (int d0 : {1, 3}) {
                test_cases.emplace_back(new test_im2col(
                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 2, 2, 1}, {3, 2, 2, 1},
                    s0, 0, p0, 0, d0, 0, false));
            }
        }
    }

    // im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F16));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int p0 : {0, 3}) {
                for (int p1 : {0, 3}) {
                    for (int d0 : {1, 3}) {
                        for (int d1 : {1, 3}) {
                            test_cases.emplace_back(new test_im2col(
                                GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 2, 2}, {3, 3, 2, 2},
                                s0, s1, p0, p1, d0, d1, true));
                        }
                    }
                }
            }
        }
    }

    // extra tests for im2col 2D
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 32}, {3, 3, 1, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 32}, {3, 3, 2, 32}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 1024}, {3, 3, 1, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 1024}, {3, 3, 2, 1024}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2048}, {3, 3, 1, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2048}, {3, 3, 2, 2048}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 1, 2560}, {3, 3, 1, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {12, 12, 2, 2560}, {3, 3, 2, 2560}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {5, 5, 1, 32}, {3, 4, 1, 32}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 1536, 729}, {2, 2, 1536, 4096}, 1, 1, 0, 0, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 1, 2}, {32, 33, 1, 2}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {128, 128, 2, 1}, {33, 34, 2, 1}, 1, 1, 1, 1, 1, 1, true));
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, {128, 128, 1, 2}, {32, 33, 1, 2}, 1, 1, 1, 1, 1, 1, true));
    // non-overlapping (stride == kernel, no pad/dilation) with IC*KH well above 256, e.g. SD1.5 1x1 convs
    for (ggml_type dst_type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type, {64, 64, 320, 1},  {1, 1, 320, 1},  1, 1, 0, 0, 1, 1, true));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type, {16, 16, 1280, 2}, {1, 1, 1280, 1}, 1, 1, 0, 0, 1, 1, true));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type, {8, 8, 2560, 1},   {1, 1, 2560, 1}, 1, 1, 0, 0, 1, 1, true));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type, {32, 32, 192, 1},  {2, 2, 192, 1},  2, 2, 0, 0, 1, 1, true));
        test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, dst_type, {64, 512, 1, 1},   {2, 512, 1, 1},  2, 0, 0, 0, 1, 0, false));
    }

    // im2col 3D
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_im2col_3d(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    for (int s0 : {1, 3}) {
        for (int s1 : {1, 3}) {
            for (int s2 : {1, 3}) {
                for (int p0 : {0, 3}) {
                    for (int p1 : {0, 3}) {
                        for (int p2 : {0, 3}) {
                            for (int d0 : {1, 3}) {
                                for (int d1 : {1, 3}) {
                                    for (int d2 : {1, 3}) {
                                        for (int IC : {1, 3}) {
                                            for (bool v : {false, true}) {
                                                test_cases.emplace_back(new test_im2col_3d(
                                                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {20, 20, 10, 3}, {3, 3, 3, 3},
                                                    IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, v));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

// Conv_2D test cases
#ifdef DETAILED_TESTS
    // Probably we do not have enough time to execute these in the pipeline.
    uint32_t iwh_idx  = 0;
    uint32_t kwh_idx  = 1;
    uint32_t Cout_idx = 2;
    uint32_t Cin_idx  = 3;
    uint32_t B_idx    = 4;

    std::vector<std::array<int, 5>> cases = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv_2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 256,  128, 8 }
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));  // bool cwhn = false
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, true));  // bool cwhn = true
        }
    }
#endif

    // CONV_2D:
    auto calc_conv_output_size = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    //uint32_t s0 = 3;
    uint32_t s1 = 5;
    uint32_t p0 = 5;
    //uint32_t p1 = 2;
    uint32_t d0 = 2;
    uint32_t d1 = 4;

    for (uint32_t s0 : { 1, 3 }) {
        for (uint32_t p1 : { 2, 5 }) {
            for (uint32_t Cin : { 1, 25 }) {
                for (uint32_t Cout : { 1, 12 }) {
                    for (uint32_t KH : { 1, 2, 3, 11 }) {
                        for (uint32_t KW : { 1, 2, 3, 11 }) {
                            for (uint32_t H : { 1, 133 }) {
                                for (uint32_t W : { 1, 141 }) {
                                    if (calc_conv_output_size(W, KW, s0, p0, d0) > 0 &&
                                        calc_conv_output_size(H, KH, s1, p1, d1) > 0) {
                                        for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                            test_cases.emplace_back(new test_conv_2d(
                                                { W, H, Cin, 2 }, { KW, KH, Cin, Cout }, kernel_type, s0, s1, p0, p1, d0, d1, false)); // bool cwhn = false
                                            test_cases.emplace_back(new test_conv_2d(
                                                { W, H, Cin, 2 }, { KW, KH, Cin, Cout }, kernel_type, s0, s1, p0, p1, d0, d1, true));  // bool cwhn = true
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_2d({ 256, 256, 192, 1 }, { 3, 3, 192, 96 }, kernel_type, 1, 1, 1, 1, 1, 1, false)); // bool cwhn = false
        test_cases.emplace_back(new test_conv_2d({ 256, 256, 192, 1 }, { 3, 3, 192, 96 }, kernel_type, 1, 1, 1, 1, 1, 1, true));  // bool cwhn = true
        test_cases.emplace_back(new test_conv_2d({ 54, 78, 32, 3 }, { 3, 3, 32, 128 }, kernel_type, 1, 1, 0, 0, 1, 1));
        test_cases.emplace_back(new test_conv_2d({ 40, 24, 32, 1 }, { 3, 3, 32, 112 }, kernel_type, 1, 1, 1, 1, 1, 1));
    }
    test_cases.emplace_back(new test_conv_2d({ 19, 17, 8, 2 }, { 3, 3, 8, 65 }, GGML_TYPE_F16, 1, 1, 1, 1, 1, 1));
    test_cases.emplace_back(new test_conv_2d({ 19, 17, 16, 3 }, { 3, 3, 16, 33 }, GGML_TYPE_F16, 2, 3, 4, 2, 2, 1));
    test_cases.emplace_back(new test_conv_2d({ 13, 11, 16, 3 }, { 1, 1, 16, 33 }, GGML_TYPE_F16, 1, 1, 0, 0, 1, 1));
    test_cases.emplace_back(new test_conv_2d({ 19, 17, 8, 2 }, { 3, 3, 8, 17 }, GGML_TYPE_F16, 1, 1, 1, 1, 1, 1, false, 1));
    // short output rows: 32 output pixels span more than 4 rows
    for (int64_t W : { 2, 3, 5, 7, 9, 10, 11, 12, 20 }) {
        test_cases.emplace_back(new test_conv_2d({ W, 8, 3, 2 }, { 3, 3, 3, 32 }, GGML_TYPE_F16, 1, 1, 1, 1, 1, 1, false));
        test_cases.emplace_back(new test_conv_2d({ W, 8, 3, 2 }, { 3, 3, 3, 32 }, GGML_TYPE_F16, 1, 1, 1, 1, 1, 1, true));
    }

    // Small versions of diffusion model convolutions (UNet and VAE blocks):
    // channel counts that are multiples of 16, odd spatial sizes and output
    // channel counts, asymmetric padding, stride-2 downsampling, 1x1 shortcuts.
    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto c : std::vector<std::array<int64_t, 11>>{
                // W, H, Cin, Cout, N, KW, KH, s, s, p0, p1
                { 23, 19,  16, 128, 1, 3, 3, 1, 1, 1, 1 },   // VAE conv_in from a 16-channel latent
                { 23, 19,  64,  40, 2, 3, 3, 1, 1, 1, 1 },
                {  9,  7, 320, 320, 1, 3, 3, 1, 1, 1, 1 },
                {  7,  7, 512,  64, 2, 3, 3, 1, 1, 1, 1 },
                { 70, 37,  64,  32, 1, 3, 3, 1, 1, 1, 1 },
                { 13, 11, 128,   3, 1, 3, 3, 1, 1, 1, 1 },   // VAE conv_out
                { 30, 17,  32,  65, 2, 3, 3, 1, 1, 1, 2 },
                { 40,  9,  64,  64, 3, 4, 3, 1, 1, 2, 1 },
                { 21, 21,  64,  17, 2, 4, 4, 1, 1, 1, 1 },
                { 80, 80,  64, 192, 1, 4, 4, 1, 1, 1, 1 },  // many output tiles with a 16-tap filter
                {  9, 11,  16,  24, 1, 2, 3, 1, 1, 1, 0 },
                { 17, 17,  64,  64, 1, 3, 3, 2, 2, 1, 1 },   // downsample
                { 33,  7,  96,  48, 2, 1, 1, 1, 1, 0, 0 },   // 1x1 shortcut
                // deep, low-resolution layers: few output tiles, long CRS loop
                // (split-K candidates)
                { 12, 12, 1280, 192, 1, 3, 3, 1, 1, 1, 1 },
                { 26, 26, 2048, 256, 1, 3, 3, 1, 1, 1, 1 },
                { 32, 32,  640, 640, 1, 3, 3, 2, 2, 1, 1 },  // SD 1.5 UNet downsample from 32x32 to 16x16
            }) {
            test_cases.emplace_back(new test_conv_2d({ c[0], c[1], c[2], c[4] }, { c[5], c[6], c[2], c[3] }, kernel_type,
                                                     (int)c[7], (int)c[8], (int)c[9], (int)c[10], 1, 1, false));
        }
        // VAE conv_out again, with the filter at an odd offset in its buffer
        test_cases.emplace_back(new test_conv_2d({ 13, 11, 128, 1 }, { 3, 3, 128, 3 }, kernel_type, 1, 1, 1, 1, 1, 1, false, 1));
    }

    // sycl backend will limit task global_range < MAX_INT
    // test cases for 2D im2col with large input W and H (occurs in stable-diffusion)
    // however these cases need to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // these cases are verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));
    // test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {1024, 1024, 256, 1}, {3, 3, 256, 1}, 1, 1, 1, 1, 1, 1, true));

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_conv_1d_dw({64, 16, 1, 1}, {3, 1, 16, 1}, kernel_type, 1, 0, 1));
        test_cases.emplace_back(new test_conv_1d_dw({64, 16, 1, 1}, {7, 1, 16, 1}, kernel_type, 1, 3, 1));
        test_cases.emplace_back(new test_conv_1d_dw({97, 33, 1, 1}, {5, 1, 33, 1}, kernel_type, 2, 2, 2));
    }

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F32, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F32, 2, 1, 1, true));

    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_F16, 1, 0, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_BF16, 1, 0, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({17, 34, 9, 1}, {3, 3, 1, 9},  GGML_TYPE_BF16, 1, 0, 1, true));
    // dilated kernel, as used by the qwen4exp PLE conv
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_BF16, 1, 0, 3, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 1, 0, 3, false));
    // one-row images and a 4x1 kernel, the shape of the qwen4exp PLE conv
    test_cases.emplace_back(new test_conv_2d_dw({41, 1, 64, 2}, {4, 1, 1, 64}, GGML_TYPE_F16, 1, 0, 3, false));
    // 5x5 s=1 p=2 d=1 (dedicated HTP kernel)
    test_cases.emplace_back(new test_conv_2d_dw({32, 24, 16, 1}, {5, 5, 1, 16}, GGML_TYPE_F16, 1, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({33, 17, 9, 2},  {5, 5, 1, 9},  GGML_TYPE_F16, 1, 2, 1, false));
    // batched, fewer channels than HVX threads
    test_cases.emplace_back(new test_conv_2d_dw({16, 16, 2, 4},  {5, 5, 1, 2},  GGML_TYPE_F16, 1, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({16, 16, 1, 4},  {5, 5, 1, 1},  GGML_TYPE_F16, 1, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({104, 80, 32, 1}, {5, 5, 1, 32}, GGML_TYPE_F16, 1, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({32, 8, 64, 1}, {3, 3, 1, 64}, GGML_TYPE_F16, 2, 1, 1, true));

    // CONV_3D
    auto calc_conv_output_size_3d = [](int64_t ins, int64_t ks, int s, int p, int d) -> int64_t {
        return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_3d(1, 4, 6, 78, 54, 512, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 16, 4, 64, 64, 256, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        for (int N : {1, 2}) {
            for (int IC : {1, 3}) {
                for (int OC : {1, 4}) {
                    for (int s0 : {1, 2}) {
                        for (int p1 : {0, 1}) {
                            for (int d2 : {1, 2}) {
                                int64_t IW = 20, IH = 22, ID = 18;
                                int64_t KW = 3,  KH = 3,  KD = 3;
                                int s1 = s0, s2 = s0;
                                int p0 = p1, p2 = p1;
                                int d0 = d2, d1 = d2;

                                if (calc_conv_output_size_3d(IW, KW, s0, p0, d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, KH, s1, p1, d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, KD, s2, p2, d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, KD, KH, KW,
                                    s0, s1, s2, p0, p1, p2, d0, d1, d2,
                                    kernel_type));

                                // Asymmetric kernel and params
                                int64_t asym_KW = 5, asym_KH = 1, asym_KD = 3;
                                int asym_s0 = 2, asym_s1 = 1, asym_s2 = 1;
                                int asym_p0 = 2, asym_p1 = 0, asym_p2 = 1;
                                int asym_d0 = 1, asym_d1 = 1, asym_d2 = 2;

                                if (calc_conv_output_size_3d(IW, asym_KW, asym_s0, asym_p0, asym_d0) <= 0 ||
                                    calc_conv_output_size_3d(IH, asym_KH, asym_s1, asym_p1, asym_d1) <= 0 ||
                                    calc_conv_output_size_3d(ID, asym_KD, asym_s2, asym_p2, asym_d2) <= 0) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_conv_3d(
                                    N, IC, ID, IH, IW,
                                    OC, asym_KD, asym_KH, asym_KW,
                                    asym_s0, asym_s1, asym_s2, asym_p0, asym_p1, asym_p2, asym_d0, asym_d1, asym_d2,
                                    kernel_type));
                            }
                        }
                    }
                }
            }
        }
        test_cases.emplace_back(new test_conv_3d(2, 4097, 2, 32, 16, 128, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        // Case with kernel size 1
        test_cases.emplace_back(new test_conv_3d(1, 4, 8, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 8, 5, 11, 9, 65, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 5, 7, 9, 13, 17, 2, 3, 4, 2, 1, 3, 3, 2, 2, 2, 1, 2, kernel_type));
        test_cases.emplace_back(new test_conv_3d(3, 16, 3, 7, 9, 33, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 8, 7, 5, 9, 33, 3, 1, 1, 1, 1, 2, 0, 0, 2, 1, 1, 2, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 3, 1, 2, 1, 7, 1, 1, 1, 1, 1, 1, 3, 4, 2, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 32, 6, 78, 54, 128, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 32, 4, 20, 36, 96, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 16, 3, 18, 34, 80, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 8, 5, 7, 9, 17, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type, 1));
        test_cases.emplace_back(new test_conv_3d(1, 1, 2, 2, 2, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 1, 2, 2, 2, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 1, 2, 2, 2, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        // input and output channel strides just over 16 MB, beyond the 24-bit DMA stride field
        test_cases.emplace_back(new test_conv_3d(1, 2, 65, 256, 256, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        // KD * KH = 127, 128, 255, 256 around the HTP DMA queue limits
        test_cases.emplace_back(new test_conv_3d(1, 2, 127, 1, 40, 3, 127, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 2, 64, 2, 40, 3, 64, 2, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 2, 85, 3, 40, 3, 85, 3, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 2, 16, 16, 40, 3, 16, 16, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        // Small versions of video VAE convolutions: causal 3x3x3 with the
        // padding applied beforehand (one output frame from three input
        // frames, as in single-image Wan VAE decoding), and operator padding.
        test_cases.emplace_back(new test_conv_3d(1, 32, 3, 12, 10, 48, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 64, 5, 9, 11, 64, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(2, 16, 4, 8, 13, 40, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 128, 3, 7, 9, 96, 3, 3, 3, 1, 1, 1, 1, 1, 0, 1, 1, 1, kernel_type));
        // Large enough (64 or more channels, 4K output pixels) for the faster
        // paths: the Wan 2.1 VAE decoder at full resolution (96 channels) on a
        // 64x64 crop, and 8 frames with zero padding on all sides
        test_cases.emplace_back(new test_conv_3d(1, 96, 3, 66, 66, 96, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, kernel_type));
        test_cases.emplace_back(new test_conv_3d(1, 64, 8, 16, 32, 64, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel_type));
    }

    for(uint32_t Cout : {1, 9}){
        for(uint32_t Cin : {1, 7}){
            for(uint32_t K : {1, 3, 1337}){
                for(uint32_t L : {1, 2, 13}){
                    for(uint32_t s0: {1, 2, 3}){
                        test_cases.emplace_back(new test_conv_transpose_1d({L,Cin,1,1}, {K,Cout,Cin,1}, s0, 0, 1));
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_conv_transpose_1d());
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 3, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {2,3,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 2, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,2,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({3,2,1,1}, {3,1,2,1}, 1, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({2,1,1,1}, {3,1,1,1}, 1, 0, 1));

    test_cases.emplace_back(new test_conv_transpose_1d({33,32,1,1}, {20,24,32,1}, 10, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({35,33,1,1}, {11,17,33,1}, 5, 0, 1));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        // ConvTranspose1d expressed as mul_mat + col2im (DAC decoder upsampling)
        test_cases.emplace_back(new test_col2im_1d(type, 16, 32, 197, 8, 0)); // kernel = 2*stride
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 7, 2, 0));
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 1, 0));    // stride 1, no overlap
        test_cases.emplace_back(new test_col2im_1d(type, 6, 4, 11, 3, 1));    // with cropping
        test_cases.emplace_back(new test_col2im_1d(type, 2, 3, 9, 3, 0));     // kernel < stride, gap positions are zeroed
        test_cases.emplace_back(new test_col2im_1d(type, 5, 4, 11, 2, 0));    // kernel not a multiple of stride, alternating overlap
        test_cases.emplace_back(new test_col2im_1d(type, 8, 4, 13, 4, 2));    // padding = stride/2 (DAC causal cropping)
        test_cases.emplace_back(new test_col2im_1d(type, 4, 3, 1, 2, 0));     // single column, pure kernel unfold
        test_cases.emplace_back(new test_col2im_1d(type, 16, 1, 197, 8, 0));   // OC = 1, mono output stage
        test_cases.emplace_back(new test_col2im_1d(type, 1, 5, 13, 3, 0));     // K = 1 with stride > 1, sparse scatter
        test_cases.emplace_back(new test_col2im_1d(type, 8, 2, 3, 2, 5));      // cropping eats most of the signal, T_out = 2
    }

    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 5, 3, 17, 2, 1, true));
    for (int64_t n : {255, 256, 257, 16777217}) {
        test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 1, 1, n, 1, 0));
    }

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({3, 2, 3, 1}, {2, 2, 1, 3}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({129, 63, 35, 1}, {3, 3, 48, 35}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 2}, {3, 3, 1, 9}, 2, kernel_type)); // for multiple batches
    }

    for (bool same_src : {false, true}) {
        test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4,  500, 1, 1}, same_src));
        test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4, 5000, 1, 1}, same_src));
    }

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,    1, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32,  513, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {100,  10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 12, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {2000, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {5438,  3, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1,     1, 1, 1}, true));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {512,   4, 1, 1}, true));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {5438,  3, 1, 1}, true));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {100,  10, 1, 1}, false, true));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {5438,  3, 1, 1}, false, true));

    for (int ne3 : {1, 3}) { // CUDA backward pass only supports ne3 == 1
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 2, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 2, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F32, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_F16, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I32, {10, 5, 4, ne3}, {2, 1, 1, 1}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_I16, {10, 5, 4, ne3}, {1, 1, 1, 2}));
        test_cases.emplace_back(new test_repeat(GGML_TYPE_BF16, {10, 5, 4, ne3}, {2, 1, 1, 1}));
    }

    for (bool view : {false, true}) {
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {2, 1, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 2, 1, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 2, 1}, view));
        test_cases.emplace_back(new test_repeat_back(GGML_TYPE_F32, {8, 6, 4, 2}, {1, 1, 1, 2}, view));
    }

    test_cases.emplace_back(new test_dup(GGML_TYPE_F32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I32));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {0, 2, 1, 3})); // dup by rows
    test_cases.emplace_back(new test_dup(GGML_TYPE_F32, {10, 10, 5, 1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_F16, {10, 10, 5, 1}, {1, 0, 2, 3})); // dup dst not-contiguous
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_dup(GGML_TYPE_I16, {10,  8, 3, 1}, {1, 2, 0, 3}));

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_F32, GGML_TYPE_F32, {6, 5, 4, 3}, dim, true));
    }

    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, false));
        test_cases.emplace_back(new test_set(GGML_TYPE_I32, GGML_TYPE_I32, {6, 5, 4, 3}, dim, true));
    }

    // same-type copy
    for (ggml_type type : all_types) {
        const auto nk = ggml_blck_size(type);

        for (int k = 1; k < 4; ++k) {
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
            test_cases.emplace_back(new test_cpy(type, type, {k*nk, 2, 3, 4}, {-1,-1,-1,-1}, {0, 3, 1, 2}, {0, 2, 1, 3}));
        }
    }

    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : all_types) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : all_types) {
        for (ggml_type type_dst : {GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 4, 4, 4}));
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // cpy by rows
        }
    }
    for (ggml_type type_src : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (ggml_type type_dst : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            test_cases.emplace_back(new test_cpy(type_src, type_dst, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3})); // cpy not-contiguous
        }
    }
    // transposed copy over several 32x32 tiles, with partial tiles at the edges
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32, GGML_TYPE_I16}) {
        test_cases.emplace_back(new test_cpy(type, type, {100, 70, 3, 2}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    }
    // smallest transposed matrix that takes the tiled path
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {32, 8, 2, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    for (ggml_type type_src : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_cpy(type_src, GGML_TYPE_F8_E4M3, {32, 2, 3, 4}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {64, 2, 3, 4}));
        test_cases.emplace_back(new test_cpy(type_src, GGML_TYPE_F8_E4M3, {32, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {1, 0, 2, 3}));
        test_cases.emplace_back(new test_cpy(type_src, GGML_TYPE_F8_E4M3, {32, 2, 3, 4}, {16, 4, 3, 4}, {1, 0, 2, 3}, {0, 2, 1, 3}));
    }

    for (ggml_type type_dst : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_cpy(GGML_TYPE_F8_E4M3, type_dst, {33, 2, 3, 4}));
        test_cases.emplace_back(new test_cpy(GGML_TYPE_F8_E4M3, type_dst, {32, 2, 3, 4}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {64, 2, 3, 4}));
        test_cases.emplace_back(new test_cpy(GGML_TYPE_F8_E4M3, type_dst, {32, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {1, 0, 2, 3}));
        test_cases.emplace_back(new test_cpy(GGML_TYPE_F8_E4M3, type_dst, {32, 2, 3, 4}, {16, 4, 3, 4}, {1, 0, 2, 3}, {0, 2, 1, 3}));
    }

    // quant block count not a multiple of the kernel block size
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_Q4_0, {96, 1, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_F32, {96, 1, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_I32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_F32, {256, 2, 3, 4}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 3, 3}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 3, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 4, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_I32, GGML_TYPE_I32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {256, 1, 4, 1}, {-1,-1,-1,-1}, {1, 2, 0, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2097121, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {1, 64, 48, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // ne[0] == 1 permute
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {1, 64, 48, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3})); // ne[0] == 1 permute
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 524281, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {128, 2, 3, 1}, {128, 2, 3, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}, false, {128, 4, 3, 1})); // strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {64, 16, 1, 1}, {1, 64, 16, 1}, {1, 2, 0, 3}, {0, 0, 0, 0}, false, {32, 64, 16, 1})); // permuted src, strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {64, 16, 1, 1}, {1, 64, 16, 1}, {1, 2, 0, 3}, {0, 0, 0, 0}, false, {32, 64, 16, 1})); // permuted src, strided dst
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {2, 2, 524281, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}));
    // CPY - different src/dst shapes (reshaping via CPY)
    // Use permutations of {3, 5, 7, 32}. Total elements: 3*5*7*32 = 3360.
    // Each src permutation is tested against canonical sorted and reverse dst (skip self).
    {
        std::array<int64_t, 4> dims = {3, 5, 7, 32};
        std::sort(dims.begin(), dims.end());
        std::array<int64_t, 4> canonical = dims;
        std::array<int64_t, 4> reversed  = {32, 7, 5, 3};
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::array<int64_t, 4> cur = dims;
            do {
                if (cur != canonical) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, canonical));
                }
                if (cur != reversed) {
                    test_cases.emplace_back(new test_cpy(type, type, cur, reversed));
                }
                if (cur[0] == 32 && type == GGML_TYPE_F32) {
                    if (canonical[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, canonical));
                    }
                    if (reversed[0] == 32) {
                        test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cur, reversed));
                    }
                }
                std::next_permutation(cur.begin(), cur.end());
            } while (cur != canonical);
        }
    }

    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool use_view_slice : { true, false }) {
            for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{ {2, 1, 1, 1}, {2, 1, 3, 5},
                {2, 3, 5, 7}, {1, 4, 4, 1}, {1, 8, 17, 1}, {10, 10, 10, 1} }) {
                if (use_view_slice && (type_dst == GGML_TYPE_F16 || type_dst == GGML_TYPE_BF16)) {
                    continue; // TODO: add after WebGPU is fixed
                }
                test_cases.emplace_back(new test_cont(type_dst, ne, use_view_slice));
            }
        }
    }

    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (std::array<int64_t, 4> ne : std::initializer_list<std::array<int64_t, 4>>{
                {10, 10, 10, 1}, {33, 5, 7, 1}, {64, 3, 65, 1}, {2, 3, 5, 7},
                // large, tile-aligned and tile-unaligned, matching the perf cases
                {1024, 64, 64, 1}, {2304, 64, 64, 1}, {1000, 33, 65, 1} }) {
            for (std::array<int64_t, 4> perm : std::initializer_list<std::array<int64_t, 4>>{
                    {2, 1, 0, 3},   // 0<->2 swap
                    {1, 2, 0, 3},   // 3-cycle
                    {0, 2, 1, 3} }) {
                test_cases.emplace_back(new test_cont(type_dst, ne, false, perm));
            }
        }
    }

    // source strides over 16 MB (24-bit DMA descriptor limit)
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {512, 8193, 2, 1}, false, {2, 1, 0, 3}));
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {256, 16385, 2, 1}, false, {0, 2, 1, 3}));

    // channel swap with sizes not multiples of 32/64 tile
    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_cont(type_dst, {33, 17, 5, 19}, false, {1, 2, 3, 0}));
    }

    // small channel dims and extent-1 dims
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {8, 104, 60, 13}, false, {1, 2, 3, 0}));
    test_cases.emplace_back(new test_cont(GGML_TYPE_F16, {8, 104, 60, 13}, false, {1, 2, 3, 0}));
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {16, 1, 50, 7}, false, {1, 2, 3, 0}));

    // full reversal: contiguous src dim lands on dst dim 3
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {33, 5, 7, 9}, false, {3, 2, 1, 0}));
    test_cases.emplace_back(new test_cont(GGML_TYPE_F32, {33, 64, 32, 16}, false, {3, 2, 1, 0}));

    // permutes that move dense blocks (ne[0] stays dim 0)
    for (ggml_type type_dst : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_cont(type_dst, {4, 65, 9, 2}, false, {0, 2, 1, 3}));
    }
    test_cases.emplace_back(new test_cont(GGML_TYPE_F16, {64, 9, 7, 1}, false, {0, 2, 1, 3}));

    // transpose with i32 and CPY with reshape
    test_cases.emplace_back(new test_cont(GGML_TYPE_I32, {33, 17, 5, 19}, false, {1, 2, 3, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {33, 17, 5, 1}, {17, 33, 5, 1}, {0, 0, 0, 0}, {1, 0, 2, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {8, 52, 39, 1}, {8, 39, 52, 1}, {0, 0, 0, 0}, {0, 2, 1, 3}));

    auto add_test_bin_bcast = [&](ggml_type type, std::array<int64_t, 4> ne, std::array<int, 4> nr, bool perm1 = false, bool src_overlap = false) {
        for (auto op : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
            test_cases.emplace_back(new test_bin_bcast(op, type, ne, nr, 1, perm1, src_overlap));
        }
    };
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (bool perm1 : {false, true}) {
            add_test_bin_bcast(type, {1,  1,   8,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1,   1,   1}, {32, 1, 1, 1}, perm1);
            add_test_bin_bcast(type, {1,  1, 320, 320}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   1,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   1}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  1, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 1, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 1}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 1, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  1, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {1,  2, 2, 2}, perm1);
            add_test_bin_bcast(type, {10, 5,   4,   3}, {2,  2, 2, 2}, perm1);
        }

        // src_overlap
        add_test_bin_bcast(type, {10, 5, 4, 6}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {10, 5, 4, 5}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 120, 120}, {1, 1, 1, 1}, false, true);
        add_test_bin_bcast(type, {1, 1, 4, 320}, {1, 1, 1, 1}, false, true);

        // test case for k_bin_bcast_unravel in CUDA backend
        add_test_bin_bcast(type, {1, 1, 65536, 1}, {256, 1, 1, 1});

        // stable diffusion
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 16, 16, 1});
        add_test_bin_bcast(type, {1280, 16, 16, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1280, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {16, 16, 1280, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 2560, 1}, {16, 16, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1280, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 1920, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {1, 1, 640, 1}, {32, 32, 1, 1});
        add_test_bin_bcast(type, {5120, 1, 1, 1}, {1, 256, 1, 1});
        add_test_bin_bcast(type, {640, 1, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {64, 262144, 1, 1}, {1, 1, 1, 1});
        add_test_bin_bcast(type, {128, 1, 8, 1}, {1, 4, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {1, 1, 1, 1});
        //add_test_bin_bcast(type, {3, 3, 2560, 1280}, {2, 1, 1, 1});
    }

    for (auto op : {ggml_add, ggml_add_inplace}) {
        for (int64_t n : {1, 7, 33}) {
            test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F8_E4M3, {n, 5, 2, 1}, {1, 1, 1, 1}, 1, false, false, GGML_TYPE_F32));
        }
    }

    for (auto op : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {33, 5, 2, 1}, {1, 1, 1, 1}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {127, 1, 1, 1}, {1, 5, 2, 1}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {1, 1, 1, 1}, {256, 5, 2, 1}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {33, 2, 1, 1}, {2, 3, 1, 1}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {33, 5, 4, 3}, {1, 1, 1, 1}, 1, true, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F16, {256, 3, 2, 1}, {1, 1, 1, 1}, 1, false, false, GGML_TYPE_F32));
    }
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F16, {127, 5, 2, 1}, {1, 1, 1, 1}, 1, false, false, GGML_TYPE_F32, false, GGML_TYPE_F32));

    for (auto op : {ggml_add, ggml_mul}) {
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_F32, {1, 2, 2, 2}, {17, 1, 1, 1}, 1, false, false, GGML_TYPE_COUNT, true));
    }
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {2, 2, 2, 2}, {17, 1, 1, 1}, 1, false, false, GGML_TYPE_COUNT, true));

    // single inplace tests, especially important for WebGPU backend since kernels for inplace vs. not are different
    test_cases.emplace_back(new test_bin_bcast(ggml_add_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_mul_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_sub_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));
    test_cases.emplace_back(new test_bin_bcast(ggml_div_inplace, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    // BF16 activations with F32 weights
    for (auto op : {ggml_add, ggml_sub, ggml_mul, ggml_div}) {
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_BF16, {10, 5, 4, 3}, {1, 1, 1, 1}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_BF16, {10, 5, 4, 3}, {2, 2, 2, 2}, 1, false, false, GGML_TYPE_F32));
        test_cases.emplace_back(new test_bin_bcast(op, GGML_TYPE_BF16, {5120, 1, 1, 1}, {1, 32, 1, 1}, 1, false, false, GGML_TYPE_F32));
    }

    // fusion
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {2, 1, 1, 1}, 2));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F16, {10, 5, 4, 3}, {2, 1, 1, 1}, 2));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_BF16, {10, 5, 4, 3}, {2, 1, 1, 1}, 2));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_BF16, {16, 5, 4, 3}, {1, 2, 1, 1}, 3));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 2, true));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 2, 1, 1}, 3));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 1}, 4));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 2}, 5));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 1, 2, 2}, 6));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {10, 5, 4, 3}, {1, 2, 2, 2}, 7));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {2, 2, 2, 2}, 8));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {16, 5, 4, 3}, {1, 1, 1, 1}, 16));

    test_cases.emplace_back(new test_scale());
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f, true)); // inplace test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {100, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_BF16, {10, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_BF16, {10, 10, 10, 10}, 2.0f, 1.0f, true)); // inplace test
    test_cases.emplace_back(new test_scale(GGML_TYPE_BF16, {100, 10, 10, 10}, 0.5f, 0.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F16, {10, 10, 10, 10}, 2.0f, 1.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F16, {10, 10, 10, 10}, 2.0f, 1.0f, true)); // inplace test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F16, {100, 10, 10, 10}, 0.5f, 0.0f));
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 0.0f, false, 1)); // view test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f, false, 1)); // view test
    test_cases.emplace_back(new test_scale(GGML_TYPE_F32, {10, 10, 10, 10}, 2.0f, 1.0f, true, 1));  // view test, inplace
    test_cases.emplace_back(new test_scale(GGML_TYPE_BF16, {10, 10, 10, 10}, 2.0f, 1.0f, true, 1)); // view test, inplace
    test_cases.emplace_back(new test_scale(GGML_TYPE_F16, {10, 10, 10, 10}, 2.0f, 1.0f, false, 1)); // view test
    test_cases.emplace_back(new test_softcap(GGML_TYPE_F32, {10, 10, 10, 10}, 50.0f));
    test_cases.emplace_back(new test_silu_back());
    test_cases.emplace_back(new test_sigmoid_back());

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 10.f }) {
        for (uint32_t n : { 64, 1025 }) {
            for (bool v : { false, true }) {
                test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_BF16, { n, 5, 4, 3 }, v, eps));
            }
            test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, false, eps, true));
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, 1.5f));
            test_cases.emplace_back(new test_norm_scale(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true, 1.5f));
            test_cases.emplace_back(new test_rms_norm_back(GGML_TYPE_F32, { n, 5, 4, 3 }, eps));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, true));
            // sibling batching: strided (production shape) and contiguous, 2 and 4 wide
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 2, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, true));
            test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 5, 4, 3 }, 4, eps, false));
        }
        // row lengths that are not a multiple of 32, for the scalar (33) and float4 (132, 260) paths
        for (uint32_t n : { 33, 132, 260 }) {
            for (bool v : { false, true }) {
                test_cases.emplace_back(new test_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, v, eps));
                test_cases.emplace_back(new test_rms_norm(GGML_TYPE_BF16, { n, 5, 4, 3 }, v, eps));
            }
        }
    }

    // in-place tests
    test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, {64, 5, 4, 3}, false, 1e-6f, true));
    test_cases.emplace_back(new test_rms_norm(GGML_TYPE_BF16, {64, 5, 4, 3}, false, 1e-6f, true));
    // shapes below exceed the CUDA gridDim.y/gridDim.z limit of 65535 (#27901)
    test_cases.emplace_back(new test_norm        (GGML_TYPE_F32, {4, 1, 65536, 1}, false, 1e-6f));
    test_cases.emplace_back(new test_rms_norm    (GGML_TYPE_F32, {4, 1, 65536, 1}, false, 1e-6f, false));
    test_cases.emplace_back(new test_rms_norm    (GGML_TYPE_F32, {4, 1, 1, 65536}, false, 1e-6f, false));
    test_cases.emplace_back(new test_l2_norm     (GGML_TYPE_F32, {4, 1, 65536, 1}, 1e-12f, false, false));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {4, 1, 65536, 1}, 1e-6f, false, false));

    for (uint32_t n : {1, 127, 129, 511, 513, 2816, 4096, 16385}) {
        test_cases.emplace_back(new test_rms_norm(GGML_TYPE_F32, {n, 3, 2, 1}));
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1));
    }

    // BF16 x with F32 weights, n > 1 because the NMSE of a single BF16 output is too noisy
    // the widths cover every CUDA block size, with and without 4-value loads
    for (uint32_t n : {127, 128, 512, 1024, 2048, 2816, 4096, 8192, 16385}) {
        test_cases.emplace_back(new test_rms_norm(GGML_TYPE_BF16, {n, 3, 2, 1}));
        test_cases.emplace_back(new test_rms_norm_mul_rope({n, 3, 2, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false, GGML_TYPE_F16, false, true, GGML_TYPE_BF16));
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32));
        // BF16 residual added after the norm (post-norm models, e.g. Gemma)
        test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 3, 2, 1}, 1e-6f, false, false, false, false, 1, GGML_TYPE_F32, GGML_TYPE_BF16));
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, {n, 1, 1, 1}, 1e-6f, false, multi_add, false, false, 0, GGML_TYPE_F32));
        }
    }

    for (ggml_type set_rows_type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 256, 1, 1, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        test_cases.emplace_back(new test_rms_norm_mul_rope({ 128, 4, 3, 1 }, 1e-6f, false, true, false, GGML_ROPE_TYPE_NORMAL, false, false, set_rows_type));
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (int64_t n : {64, 256, 512, 1024}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 4, 3, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type));
            }
        }
        // mrope/imrope that rotates only part of each head (Qwen3.5: 64 of 256), with and without the cache store
        for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
            for (bool set_rows : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, 4, 3, 1}, 1e-6f, false, set_rows, true, mode, true, true,
                                                                   set_rows_type, true, true, GGML_TYPE_F32, 64));
            }
        }
    }
    // BF16 x with the rope: 3 and 5 ops for one token, an F16 cache for more tokens (also with freq factors), M-RoPE with partial rotation, and an F32 cache (not fused)
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_BF16, false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 3, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F32,  false, true, GGML_TYPE_BF16));
    // the same cast to F32 (CUDA fuses the cast too), and a cast to F16, which does not fuse
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 5, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 64, "contiguous", GGML_OP_NONE, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX,   true, true, GGML_TYPE_F16,  false, true, GGML_TYPE_BF16, 0,  "contiguous", GGML_OP_NONE, GGML_TYPE_F16));

    // Qwen3.5/3.6 attention: 256-wide heads, partial rotation (64 dims), q without and k with the KV cache write
    for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n_head : {2, 16}) {
            for (int64_t n_tokens : {1, 5}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64));
                for (ggml_type set_rows_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({256, n_head, n_tokens, 1}, 1e-6f, false, true, true, mode, true, true, set_rows_type, false, true, GGML_TYPE_F32, 64));
                }
            }
        }
    }
    for (bool set_rows : {false, true}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned"));
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "transposed_weight"));

    for (ggml_op reused_op : {GGML_OP_RMS_NORM, GGML_OP_MUL}) {
        test_cases.emplace_back(new test_rms_norm_mul_rope({64, 1, 1, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_IMROPE, true, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 0, "contiguous", reused_op));
    }
    for (bool mul : {false, true}) {
        for (bool set_rows : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({256, 2, 5, 1}, 1e-6f, false, set_rows, true, GGML_ROPE_TYPE_IMROPE, mul, true, GGML_TYPE_F32, false, true, GGML_TYPE_F32, 64, "unaligned_rope"));
        }
    }

    for (float eps : { 0.0f, 1e-6f, 1e-4f, 1e-1f, 1.0f }) {
        for (uint32_t n : { 64, 1025 }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_COUNT, GGML_TYPE_COUNT, true));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, false, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { n, 5, 4, 3 }, eps, true, false, false, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, false));
            test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, { n, 5, 4, 3 }, eps, true));
        }
    }
    for (uint32_t n : {1, 511, 1025, 8192, 33*512}) {
        for (bool multi_add : {false, true}) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false, multi_add));
        }
        test_cases.emplace_back(new test_add_rms_norm(GGML_TYPE_F32, {n, 1, 1, 1}, 1e-6f, false));
    }
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 1025, 2, 3, 2 }, 1e-5f, false, true));
    test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { 8192, 1, 1, 1 }, 1e-5f, false, true));
    for (uint32_t n : { 768, 1024, 1280 }) {
        for (bool bias : { false, true }) {
            test_cases.emplace_back(new test_norm_mul_add(GGML_TYPE_F32, { n, 257, 1, 1 }, 1e-5f, false, true, bias));
        }
    }

    // decode-shaped residual rows: below, at and above the fused path's limits, odd row counts, batches
    for (int64_t n : { 1020, 1024, 4096, 5120, 8192, 8196, 16384 }) {
        for (int64_t rows : { 1, 3, 4 }) {
            test_cases.emplace_back(new test_add_rms_norm_mul({ n, rows, 1, 1 }, 1e-6f));
        }
        test_cases.emplace_back(new test_add_rms_norm_mul({ n, 2, 3, 1 }, 1e-6f));
    }
    for (uint32_t n : {64, 1025}) {
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F32, GGML_TYPE_F32, { n, 5, 4, 3 }, false, true));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F16, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, false, false));
        test_cases.emplace_back(new test_add_add(GGML_TYPE_F16, GGML_TYPE_F32, { n, 5, 4, 3 }, true, false));
    }

    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, true, false, 1));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 1, 1 }, 1e-6f, false, false, false, true));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, true, false, 0, GGML_TYPE_F32, GGML_TYPE_BF16));
    // the ADD operand is the BF16 input itself, added in place
    test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 1536, 1, 1, 1 }, 1e-6f, false, false, false, true, 0, GGML_TYPE_F32));
    // dim-1 broadcast weights [ne0, ne1, 1, 1] across [ne0, ne1, ne2, ne3]
    for (bool has_add : { false, true }) {
        for (bool post_mul : { false, true }) {
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 2560, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 5120, 4, 33, 1 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_F32, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_COUNT, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_COUNT, false, has_add));
            if (has_add) {
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 4, 3, 2 }, 1e-6f, false, false, post_mul, false, 4, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
                test_cases.emplace_back(new test_rms_norm_mul_add(GGML_TYPE_BF16, { 256, 3, 5, 2 }, 1e-6f, false, false, post_mul, false, 3, GGML_TYPE_F32, GGML_TYPE_BF16, false, true));
            }
        }
    }


    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 7, 2}, 1e-6f, false, true));

    for (auto multi_add : {false, true}) {
        for (auto set_rows : {false, true}) {
            for (auto broadcast : {false, true}) {
                for (auto rope : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 1, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 1, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({768, 3, 5, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 4, 50, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                    test_cases.emplace_back(new test_rms_norm_mul_rope({8192, 2, 2, 1}, 1e-6f, multi_add, set_rows, broadcast, rope));
                }
            }
        }
    }
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
    test_cases.emplace_back(new test_rms_norm_mul_rope({256, 8, 1, 1}, 1e-6f, false, true,  true, GGML_ROPE_TYPE_NEOX));

    // ne[2] > 65535 exceeds the CUDA gridDim.y limit (#27901)
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, false, false, GGML_ROPE_TYPE_NORMAL));
    test_cases.emplace_back(new test_rms_norm_mul_rope({4, 1, 65536, 1}, 1e-6f, false, true,  false, GGML_ROPE_TYPE_NEOX));

    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (int64_t n : {64, 128, 256, 1024}) {
            for (bool truncate : {false, true}) {
                test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, true, truncate));
                for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                    test_cases.emplace_back(new test_rms_norm_mul_rope({n, 2, 3, 1}, 1e-6f, false, true, true, mode, true, true, type, true, truncate));
                }
            }
        }
        // partial rotation (e.g. Qwen3.5 rotates 64 of 256 or 128 head dims)
        for (int64_t n : {128, 256}) {
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, false, true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
            test_cases.emplace_back(new test_rms_norm_mul_rope({n, 8, 5, 1}, 1e-6f, false, true,  true, mode, true, true, GGML_TYPE_F16, false, true, GGML_TYPE_F32, 64));
        }
    }

    for (int64_t d_conv : {2, 3, 4, 7, 9}) {
        for (int64_t d_inner: {1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }

    // BF16 input and result: short and long token kernels
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}));

    // fused ssm_conv + (optional) bias_add + silu. The bias-only graph (no silu) is intentionally
    // not tested since there's no fusion for that pattern in ggml_cuda_can_fuse.
    for (int64_t d_conv : {3, 4, 7, 9}) {
        for (int64_t d_inner : {1024, 1536, 2048}) {
            for (bool fuse_bias : {false, true}) {
                // short token path (n_t <= 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                // long token path (n_t > 32)
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
                test_cases.emplace_back(new test_ssm_conv_bias_silu(
                    GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}, fuse_bias));
            }
        }
    }
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}, true));
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}, false));

    for (bool use_silu : {false, true}) {
        for (bool has_state_cpy : {false, true}) {
            for (int64_t n_t : {1, 2, 64, 200}) {
                for (int64_t n_s : {1, 2}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, 4, 256, n_t, n_s, use_silu, has_state_cpy));
                }
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 160, n_t, 1, use_silu, has_state_cpy));
                test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                    GGML_TYPE_F32, 4, 144, n_t, 2, use_silu, has_state_cpy));
            }
            for (int64_t d_conv : {3, 5}) {
                for (int64_t n_t : {1, 2, 64}) {
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 256, n_t, 1, use_silu, has_state_cpy));
                    test_cases.emplace_back(new test_ssm_conv_concat_fusion(
                        GGML_TYPE_F32, d_conv, 160, n_t, 2, use_silu, has_state_cpy));
                }
            }
        }
    }


    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 16, 1, 1024, 1, 32, 4)); // Mamba-1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 32, 4)); // Zamba2 (real hparams: d_inner=7168, dt_rank=112, n_group=2 -> head_dim=7168/112=64)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 1, 1)); // Zamba2 decode (single-token, matches real per-token decode workload)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1, 1)); // Nemotron-3-Puzzle decode (scan path, unused warp in last block)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 300, 2, false, /*K=*/1, /*weak_decay=*/true)); // d_state=96 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 96, 64, 16, 8, 8, 2, /*K=*/3)); // d_state=96 rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 32, 4)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 32, 4)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 31, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 9, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 128, 4, 4, 16, 2, true)); // x/B/C overlap
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 256, 1)); // Nemotron-9B SSD path
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B SSD multi-chunk (2 aligned chunks)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 80, 8, 300, 2)); // Mamba-2 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 4, 2, false, /*K=*/4)); // Mamba-2 rollback snapshots
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, false, /*K=*/3)); // Mamba-2 rollback overflow
    test_cases.emplace_back(new test_ssm_scan_rollback(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, /*K=*/3)); // rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 64, 4)); // Metal SSD one chunk MMA only, no seq tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 65, 2)); // SSD one chunk + 1-token sequential tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2)); // SSD multi-chunk, no tail (exercises the chunk-to-chunk state handoff)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2, false, /*K=*/1, /*weak_decay=*/true)); // SSD multi-chunk, carried state not numerically negligible
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 2048, 1)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 300, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 16, 16, 2, 64, 2)); // head_dim 16
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 48, 16, 2, 64, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 16, 2)); // Nemotron-3-Puzzle
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 16, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 64, 2)); // head_dim 48

    // Mamba-2 with the inputs laid out like the model graph, then with unaligned offsets and strides.
    for (int64_t n_tok : {4, 16, 100}) {
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, /*xbc_graph=*/true));
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, /*off=*/1));        // s, dt, A and ids
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, /*xbc_off=*/1)); // x, B and C
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, 0, /*pad=*/1));  // token stride
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 3, false, 1, false, true, 0, 0, 0, /*seq_major=*/true));
    }
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 40, 2, false, 1, false, true, 1));        // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 8, 1, 40, 2, false, 1, false, true, 1, 4, 4)); // Nemotron-9B
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 40, 2, false, 1, false, true, 1));        // Nemotron-3-Puzzle

    // ssm_scan + cache cpy fusion
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 4)); // n_seq_tokens < K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 8, 1, 3)); // n_seq_tokens > K
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  64, 64, 112, 2, 4, 1, 4)); // Zamba2
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32,  96, 64, 16, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 256, 64,  8, 2, 4, 1, 4));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 1, 1, 1)); // K == 1, final state only
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 4, 1, 1));
    test_cases.emplace_back(new test_ssm_scan_cache_fusion(GGML_TYPE_F32, 128, 64, 16, 2, 300, 1, 1)); // K == 1, SSD path over two chunks

    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 128, 4));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 32, 1, 32)); // too small (N<64)
    test_cases.emplace_back(
        new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 16384, 1, 16384));               // too big (N>8192)
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 1, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 4, 128, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 512, 256)); // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 1024, 7, 1024));  // many rows
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 1, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 2048, 1, 2048));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 1, 8192));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 7, 1024));  // many rows

    // src1 precision: few-row paths, aligned tiles, partial tiles (K and output), broadcast batches
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        // Q8_0 requires K to be a multiple of its block size (32)
        const int64_t k_partial = type_a == GGML_TYPE_Q8_0 ? 96 : 100;
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  67,  33, k_partial));
        test_cases.emplace_back(new test_mul_mat_prec_src1_bf16(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src1 precision: same shapes with GGML_PREC_F32, which the backends must not round down to F16 or TF32
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,   8, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a, 128, 512, 512));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  67,  33, 100));
        test_cases.emplace_back(new test_mul_mat_prec_src1_f32(type_a,  64,  32, 256, {2, 3}, {2, 1}));
    }

    // src0 range: an F32 src0 must not be downcast to F16 when src1 requests BF16
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   1, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,   8, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32, 128, 512, 512));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  67,  33, 100));
    test_cases.emplace_back(new test_mul_mat_prec_src1_bf16_src0(GGML_TYPE_F32,  64,  32, 256, {2, 3}, {2, 1}));

    // src1 precision on the MoE path: mm_id (n >= 32) and mv_id (n < 32), broadcast and partial K
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_bf16(type_a,  4, 2, false,  67, 100, 256));
    }

    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_MXFP4}) {
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,   1, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64,  32, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  8, 2, false,  64, 512, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a, 16, 4, true,   72,  33, 256));
        test_cases.emplace_back(new test_mul_mat_id_prec_src1_f32(type_a,  4, 2, false,  67, 100, 256));
    }

    // FP4 activation precision (default = native W4A4, src1 GGML_PREC_Q8 = W4A8)
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32,  1, 256));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, true,  64, 16, 256));
    // stream-k fixup with a partial column tile
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 4, false, 32, 17, 1024));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 64, 16, 512));
    test_cases.emplace_back(new test_mul_mat_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a8(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));
    test_cases.emplace_back(new test_mul_mat_id_w4a4(GGML_TYPE_MXFP4, GGML_TYPE_F32, 8, 2, false, 32, 32, 256));

    // small K at batch > 8, e.g. LoRA B matrices with K = rank
    for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t k : {16, 32, 48}) {
            for (int64_t n : {9, 33, 128}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, k, {1, 1}, {1, 1}));
            }
        }
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
        for (int64_t n : {1, 9}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, n, 32, 0, false, true, 3));
        }
        test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, 3));
    }

    for (int scale_gran : {1, 2}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 1, 1, false, 32, 4, 32, 0, false, false, scale_gran));
            for (int64_t n : {1, 4}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 4, false, 64, n, 256, 0, false, true, scale_gran));
            }
            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 32, 4, 32, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 4, 32, 0, false, false, scale_gran, true));
            // misaligned ids view
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 4, 2, false, 32, 9, 32, 0, true, true, scale_gran));
        }
        for (int64_t n : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 32, n, 256, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran));
        }
    }
    // per-tensor weight scale applied by cuBLAS as alpha (strided batched GEMM)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 256, 64, 1024, {2, 3}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, 1));

    for (int64_t n : {1, 16}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4, GGML_TYPE_F32, 4, 2, false, 32, n, 256, 0, false, false, 0, true));
    }

#if 0
    // > 2^31-element dst (8.9 GB), about 45 GB peak memory. Too large to be enabled by default.
    // kernel_mul_mm dst offset of the last batch is past INT32_MAX: rows 0-31 use full tiles, rows 32-39 use edge tiles.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1048576, 40, 64, {1, 1}, {53, 1}));
    // CUDA mul_mat_q: > 2^31-element dst (8.9 GB), the dst offset of column tiles starting past column 8648 does not fit in 32 bits
    // (same shape class as a 248k-vocab output head with a 16k ubatch of outputs)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1}));

    // kernel_mul_mm_id: the index of tokens 32768-33791 does not fit in 16 bits (about 0.3 GB peak memory).
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 64, 33792, 64));
    // kernel_mul_mm_id: > 2^31-element dst (8.7 GB), about 45 GB peak memory. Tokens 32514+ have a dst offset past INT32_MAX, tokens 32768+ also need a 32-bit token index.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64));
    // CUDA mul_mat_f_ids: 160 F16 experts of 4096 x 7168 (9.4 GB), about 36 GB peak memory. Experts 147-159 start past INT32_MAX half2 values, 32 tokens x 8 random experts.
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 160, 8, true, 4096, 32, 7168));
#endif

#if 0
    // > 4GB A matrix. Too slow to be enabled by default.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16,  900000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000, 96, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  3, 2592, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1700000,  1, 2592, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 2, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 128, false, 8192, 1, 5120)); // Llama-4-Maverick-17B-128E-PAB-Q8_0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 1, 5120, {128, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 8192, 512, 5120, {128, 1}, {1, 1}));
#endif

    for (ggml_type type_a : all_types) {
        for (int i = 1; i < 10; ++i) {
            test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  i, 1*256, { 1,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 12,  i, 2*256, { 2,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 11,  i, 3*256, { 1,  3}, {5, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 13,  i, 4*256, { 2,  3}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 17,  i, 31*256, { 4,  1}, {1, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 18,  i, 32*256, { 1,  1}, {8, 1}));
            //test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 19,  i, 33*256, { 1,  1}, {1, 1}));
        }
        // mat-vec shaders split k across lanes and loop over the blocks in strides. k must be
        // long enough that the loop wraps, else the stride is never exercised
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  1, 16*256, { 1,  1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a,    GGML_TYPE_F32, 16,  8, 16*256, { 1,  1}, {1, 1}));
    }

    // Multi-column MMVQ coverage for the Q4_K and IQ4 weight-reuse paths and a Q5_K control.
    for (ggml_type type_a : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        for (int n = 1; n <= 8; ++n) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4096, n, 1024, { 1, 1 }, { 1, 1 }));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1023, n, 4096, { 1, 1 }, { 1, 1 }));
        }
    }

    // The SYCL backend picks between one and two output rows per subgroup by row count when there
    // are two destination columns (Q4_K_MMVQ_ROW_PAIR_MIN_NROWS in ggml-sycl/mmvq.cpp). Cover both
    // sides of that boundary, including an odd row count above it for the row-pair tail.
    for (int64_t m : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, 2, 1024, { 1, 1 }, { 1, 1 }));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_F32, 2880, 32, 2880, {1, 1}, {1, 1}));


    // m == 1, with n on both sides of MMVF_MAX_BATCH_SIZE (8): mmvf below, operand swap above
    for (int64_t n : {1, 7, 8, 9, 16, 127, 128, 511, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 1, n, 2048, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 512, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 509, 2051, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 1, 509, 2051, {1, 1}, {1, 1}));
    // f32 -> f16 convert of src1 with a launch range past INT_MAX (qwen4 PLE conv shape, n_tokens = 2048)
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1, 2048, 4, {8192, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 3, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 4, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 65, 13, 33, {1, 1}, {2, 1}));
    // FP8 views with an odd byte offset must use the cuBLAS fallback instead of MMVF.
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 2, n, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 66, 1, false, 0, 0, 1));
    }
    // Native FP8 cuBLASLt requires 16-byte alignment, including each batch pointer.
    for (size_t offset_a : {1, 2, 4, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 0, offset_a));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 16, 16, 64, {2, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 17, 4));
    // scaled weights sliced out of a larger tensor
    for (ggml_type type : {GGML_TYPE_F8_E4M3, GGML_TYPE_NVFP4}) {
        for (int scale_gran : {1, 2}) {
            for (int64_t n : {1, 16}) {
                for (int64_t bs : {1, 2}) {
                    test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 16, n, 64, {bs, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 20, 0, 3*ggml_row_size(type, 64), false, scale_gran));
                }
            }
        }
    }

    // testing very large N
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16, 2105344, 32, {1, 1}, {1, 1}));

#if 0
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {1, 1}));
    // same shapes with a repeat in dim 3
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 16, 8400000, 32, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 8400000, 32, {1, 1}, {2, 1}));
#endif

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 31, 509, 2051, {1, 1}, {1, 1}));

    // a few rows of a few columns against many rows, batched (the weighted sum over the depth states of Inkling 2)
    for (int64_t m : {1, 3, 8, 33}) {
        for (int64_t k : {2, 5, 24, 31}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 2304, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, m, 97, k, {7, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, m, 33, k, {2, 3}, {2, 1}));
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 32, 509, 2112, {1, 1}, {1, 1}));

    // few src1 rows (speculative verify): odd m, a single K block, long K, every tile width, broadcast batches
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16}) {
        for (auto [m, k] : std::vector<std::pair<int64_t, int64_t>>{{40, 32}, {100, 96}, {1000, 5120}, {3000, 1024}, {6144, 5120}, {17408, 512}}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, m, n, k, {1, 1}, {1, 1}));
        }
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 64, n, 256, {3, 2}, {2, 1}));
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                 GGML_TYPE_Q8_0, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ2_0,
                                 GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                 GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 48,  n, 2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3000, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 4100, n, 256,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64,  n, 256,  {3, 2}, {2, 1}));
            // a K that is not a multiple of the 64-weight chunk takes the other kernels
            if (96 % ggml_blck_size(type_a) == 0) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 100, n, 96, {1, 1}, {1, 1}));
            }
        }
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_F16}) {
            for (mul_mat_add_mode mode : {MUL_MAT_ADD_MM_RES, MUL_MAT_ADD_RES_MM, MUL_MAT_ADD_ROW, MUL_MAT_ADD_RES_INPLACE, MUL_MAT_ADD_MM_MM}) {
                test_cases.emplace_back(new test_mul_mat_add(type_a, 1000, n, 1024, mode));
            }
            test_cases.emplace_back(new test_mul_mat_add(type_a, 2048, n, 2048, MUL_MAT_ADD_B_INPLACE));
        }
        // the widest tiles with two src1 tiles, and src1 rows padded in memory
        for (ggml_type type_a : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 8192, n, 512,  {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}, {0, 1, 2, 3}, 1280));
        }
        // a src1 with a nonzero mean, for the zero points and mins of quantized src0 types
        for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) {
            test_cases.emplace_back(new test_mul_mat_pos(type_a, GGML_TYPE_F32, 1000, n, 1024, {1, 1}, {1, 1}));
        }
    }
    // fusable ops after a mat-vec: every kind, with full and broadcast operands
    for (int64_t n : {1, 3, 5}) {
        for (bool broadcast : {false, true}) {
            for (std::vector<std::string> ops : std::vector<std::vector<std::string>>{
                    {"add"}, {"add", "add"}, {"sub"}, {"mul"}, {"div"}, {"rsub"}, {"rdiv"}, {"scale"},
                    {"add", "softplus", "mul"}, {"reshape", "add", "softplus", "mul"},
                    {"sigmoid"}, {"silu", "mul"}, {"gelu"}, {"gelu_erf"}, {"tanh"}, {"relu", "scale"}, {"relu", "sqr"}, {"exp", "add"},
                    {"swiglu"}, {"b:swiglu"}, {"geglu", "add"}, {"reglu"}, {"geglu_erf"}, {"geglu_quick"}, {"swiglu_oai"}, {"b:swiglu_oai"},
                    {"set_rows"}, {"add", "set_rows_f32"}}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_F16, 96, n, 256, ops, GGML_TYPE_F32, broadcast));
            }
            test_cases.emplace_back(new test_mul_mat_epilogue(GGML_TYPE_Q4_K, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, broadcast));
        }
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 1000, n, 1024, {"add", "sigmoid", "mul"}));
        }
        for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3}) {
            for (int weight_scale : {1, 2, 3}) {
                test_cases.emplace_back(new test_mul_mat_epilogue(type_a, 96, n, 256, {"add", "silu", "mul"}, GGML_TYPE_F32, false, weight_scale));
            }
        }
        for (const char * pattern : {"permute", "slices", "heads", "cpy", "multi_use", "inplace", "cpy_transposed", "concat_conv", "concat_rows"}) {
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_F16, n, pattern));
            test_cases.emplace_back(new test_mul_mat_branches(GGML_TYPE_Q4_K, n, pattern));
        }
    }
    for (const char * mode : {"scatter", "double_store", "empty_concat", "reshape_rms", "concat_rms", "inplace_branch",
                              "inplace_reader", "empty_view_concat", "matvec_cpy_misaligned", "matvec_id_cpy_misaligned",
                              "rope_ff_alias", "branch_store_operand", "empty_concat_operand",
                              "permuted_view"}) {
        test_cases.emplace_back(new test_epilogue_alias(mode));
    }
    // CUDA few-row MMQ: 1-3 column groups, 32-row tiles (6170 rows), K = 18 units (uneven over the warps) and 9 units (one unit per ring stage)
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
        for (int64_t k : {4608, 2304}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000,  8, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 6170, 13, k, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1000, 21, k, {1, 1}, {1, 1}));
        }
        // MUL_MAT_ID: K = 8 units (the warps split K, broadcast src1), K = 2 units (the warps split the rows, more than 8 tokens per expert, unaligned experts)
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 16, 4, true,   72, 13, 2048));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32,  4, 2, false, 202, 24,  512));
    }
    // permuted and broadcast src0/src1 for the 2 byte aligned types
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 64, 13, 2304, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K,  GGML_TYPE_F32, 63,  5, 2304, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q3_K,  GGML_TYPE_F32, 64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_IQ3_S, GGML_TYPE_F32, 63,  5, 4608, {3, 2}, {2, 2}));
    // partial column group, broadcast, padded rows, src1 in [0, 1], src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000,  5, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q4_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat_pos(GGML_TYPE_Q5_K, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q6_K, GGML_TYPE_F32, 1000, 21, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // CUDA few-row MMQ for MUL_MAT_ID: strided experts, more than 32 experts
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32,  16, 4, true,  72, 13, 2048, 80));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 8, false, 72, 16, 2048));
    // CUDA few-row MMQ for NVFP4 (also in the loop above): 8-bit src1 (by default and with GGML_PREC_Q8) from 7 tokens (DGX Spark: 9),
    // 4-bit src1 only with GGML_PREC_Q4, from 6 tokens (DGX Spark: 8), K = 8 units and not a multiple of 256
    for (int64_t n : {7, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608));
        if (n <= 8) {
            test_cases.emplace_back(new test_mul_mat_8bit_default(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        } else {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 2048, {1, 1}, {1, 1}));
        }
    }
    for (int64_t n : {6, 8, 9, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}, GGML_PREC_Q4));
    }
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 21, 2304));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000,  8, 4160));
    test_cases.emplace_back(new test_mul_mat_w4a8(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    // 4-bit src1 with broadcast: src1 rows of different magnitudes, so a wrong row, channel or sample of the src1 scales changes the result
    test_cases.emplace_back(new test_mul_mat_rows_scaled(GGML_TYPE_NVFP4, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // 8-bit and 4-bit src1 with the weights in a WEIGHTS buffer (with PDL the kernel reads them before the wait)
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // 4-bit and 8-bit src1 with padded and permuted rows of src0 and src1
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    // BF16 src1: 8-bit (NVFP4 value order) and 4-bit src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat        (GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
        test_cases.emplace_back(new test_mul_mat_src1_q4(GGML_TYPE_NVFP4, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // CUDA few-row MMQ for F8_E4M3 with F16 src1 (Blackwell): 2-24 columns, 1-3 column groups, partial row tiles, K = 18 units (uneven over the warps) and K = 9 units (odd, one unit per ring stage)
    for (int64_t n : {2, 3, 5, 8, 9, 13, 16, 17, 21, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}));
    for (int64_t n : {8, 13, 21}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 2304, {1, 1}, {1, 1}));
    }
    // src1 scales that differ per src1 row and 256 values, also with broadcast
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_src1_pow2(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 63, 13, 4608, {3, 2}, {2, 2}));
    // broadcast, permuted src0 and src1, padded src0 rows, src0 in a weights buffer
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32,   64, 13, 4608, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 6170, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, true));
    // BF16 src1, contiguous and as a permuted view (rows 4*k values apart)
    for (int64_t n : {4, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 1000, n, 4608, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // weight scale as a strided view: per tensor (applied in the few-row write-back) and per output channel (a separate pass)
    for (int scale_gran : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 1000, 13, 4608, {1, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 0, 0, 0, false, scale_gran, true));
    }
    // KQV with an F8_E4M3 V cache without flash attention: V^T rows padded to the cache size (8192 > n_kv 4096), GQA broadcast 6
    for (int64_t n : {8, 16}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 256, n, 4096, {4, 1}, {6, 1}, {0, 1, 2, 3}, 8192));
    }
    // MUL_MAT_ID with more than 8 tokens runs a MUL_MAT per expert, few-row MMQ for the experts with 2-24 tokens: all experts with all tokens, random routing, strided experts with per-channel scales
    for (int64_t n : {9, 16, 24}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, n, 2304));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 8, 2, false, 72, 16, 2304));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 4, 4, false, 72, 16, 2304, 80, false, false, 2));

#if 0
    {
        // Test paths in OpenCL
        std::vector<int> ns = {32, 64, 128, 256, 512, 1024, 4096};
        std::vector<int> ks = {896, 1536, 4096};
        for (auto n : ns) {
            for (auto k : ks) {
                test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 1024, n, k, {1, 1}, {1, 1}));
            }
        }
    }
#endif

#if 1
    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            std::vector<int> ks = { 256 };
            if (ggml_blck_size(type_a) == 1) {
                ks.push_back(4);
            }
            for (auto k : ks) {
                // test cases without permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {3, 2}, {2, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {3, 2}, {2, 2}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {1, 1}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 1}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {1, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {3, 2}, {2, 2}));

                // test cases with permutation
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  4, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 1, 3, 2}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, k, {2, 3}, {1, 1}, {0, 3, 2, 1}));

                // test cases with permutation and a broadcast of a in dim 3 (e.g. a weight against a per-stream attention output)
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {1, 2}, {0, 2, 1, 3}));
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, k, {1, 1}, {4, 2}, {0, 2, 1, 3}));
            }

            // test cases with large ne00/ne10 to cover stream-k fixup
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  1, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16,  8, 1024, {3, 2}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 16, 1024, {3, 2}, {1, 1}));

            // test cases with large batch size
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 8, 256, {1536, 1}, {1, 1}));
        }
    }

    // stream-k with more tiles than SMs, also batched
    for (ggml_type type_a : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 3968, 512, 1024, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 2688, 384, 1024, {3, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1025, 383, 1024, {2, 2}, {1, 1}));
    }

    // F32 and BF16 matrices of few rows and a long K at small batch sizes (MMVF instead of MMF)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int n : {2, 3, 4, 5, 8}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  320, n, 10240, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  512, n,  2560, {1, 1}, {1, 1}));
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32,  128, n,  2560, {1, 1}, {1, 1}));
        }
    }

    // BF16 mat-vec with short rows (CUDA: one warp per row): nw 2..8, partial last chunks (K 96, 300, 350), a partial last block
    for (int k : {96, 192, 256, 300, 350, 448, 512}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, k, {1, 1}, {1, 1}));
    }
    // the same with a row stride longer than the row
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 1003, 1, 192, {1, 1}, {1, 1}, {0, 1, 2, 3}, 256));
    // the same with the fused bias written in place (x_bias == dst)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 256, MUL_MAT_ADD_RES_INPLACE));

    // BF16 is absent from base_types: add the 3 standard non-contig permutations explicitly
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  1, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16,  8, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, 256, {2, 3}, {1, 1}, {0, 3, 2, 1}));

    // BF16 in src1, as ggml_conv_1d_dw emits it for a BF16 kernel
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 1, 256, {3, 2}, {2, 2}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_BF16, 16, 8, 256, {1, 1}, {1, 1}));

    // BF16 in src1 (activations): MMVQ, few-row MMQ, MMQ with each layout of the Q8_1 src1 and the FP4 src1,
    // cuBLAS for F16 weights, MMVF for BF16 weights and the transposed F32 vector
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K,  GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_MXFP4, GGML_TYPE_BF16, 256, 64, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16,   GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  1, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048, {1, 1}, {1, 1}));
    // FP8 weights with more tokens than MMVF takes: src1 quantized to FP8 for cuBLASLt
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 16, 16, 64, {1, 1}, {1, 1}));
    // BF16 src1 as a permuted view (rows 4*k values apart, channels k apart): MMVQ, few-row MMQ, MMQ with the Q8_1 and the FP4 src1,
    // FP8 on cuBLASLt, MMVF for BF16 and FP8 weights
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 64, 13, 4608, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 16, 64,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16, 16,   64, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_BF16,     GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 16,  3,  256, {1, 1}, {4, 2}, {0, 2, 1, 3}));
    // MUL_MAT_ID: MMVQ, MMQ without and with a broadcast src1 (quantized once per token), MMVF with several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    // MUL_MAT_ID few-row MMQ (CUDA, from MMVQ's max. batch size up to 24 tokens)
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K,     GGML_TYPE_BF16, 16, 4, false, 72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_NVFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4,    GGML_TYPE_BF16, 8, 2, true,  256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3,  GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 4, 4, true, 65, 13, 33));
    // float experts (MMF reads only an F32 src1): MMVF for BF16 experts up to 8 tokens, the fallback that sorts src1 by expert for F16
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16,     GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,      GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));

    // BF16 result (ggml_set_compute_type): MMVF for BF16 weights (also a transposed vector), MMF, MMVQ, few-row MMQ, MMQ (stream-k fixup, batched and with a partial row tile; native FP4), few-row MMQ for NVFP4 and F8_E4M3 (weight scale in the kernel)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_BF16,   1, 16, 2048));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_F32,  256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_0,  GGML_TYPE_BF16, 256,  3, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K,  GGML_TYPE_BF16, 256,  8, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 256, 64, 4096, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q8_0,  GGML_TYPE_BF16, 1000, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 64, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4, GGML_TYPE_BF16, 256, 16, 4096));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 16, 4096));
    // BF16 result: cuBLAS with BF16 compute (single, strided batched, broadcast batched), with F16 and F32 compute (FP8 cuBLASLt: the weight-scale case below)
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,  256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 3}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,  GGML_TYPE_F32,   64, 32,  256, {2, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,   GGML_TYPE_BF16, 256, 64, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F32,   GGML_TYPE_F32,  256, 64, 1024));
    // BF16 result of a Hadamard-hinted MUL_MAT: the FWHT writes only F32, so the general path runs
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 4, 128, {1, 1}, {1, 1}, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ, MMQ, MMVF (BF16 experts), MMF and the fallback that sorts src1 by expert
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_F32,   8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F16,  GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024));
    // BF16 result of MUL_MAT_ID with skipped slots (id -1), zeroed by MMVQ (1 token, and 4 tokens except on DGX Spark), few-row MMQ and MMQ
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  1, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256,  4, 1024, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 16, 4, false,  72, 13, 2048, 0, GGML_TYPE_COUNT, true));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_BF16,  8, 2, false, 256, 32, 1024, 0, GGML_TYPE_COUNT, true));
    // BF16 result with a weight scale: per-expert NVFP4 scale applied by MMQ, per-tensor scale applied by cuBLAS as alpha (BF16 weights); on routes that do not apply it (FP8 per channel on MMVF and cuBLASLt, per expert on MMVF, per channel and expert in the fallback) the BF16 result is scaled afterwards
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_NVFP4,   GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_BF16,    GGML_TYPE_F32,  256, 64, 1024, {1, 1}, {1, 1}, 1));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256,  4, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 256, 64, 1024, {1, 1}, {1, 1}, 2));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256,  4, 1024));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 8, 2, false, 256, 32, 1024, 2));
    // ggml_set_type: an F32 result in a BF16 context (the logits), a BF16 result of MUL_MAT_ID in an F32 context
    test_cases.emplace_back(new test_mul_mat_compute_type(GGML_TYPE_BF16, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 256, 8, 1024, {1, 1}, {1, 1}, 0, GGML_TYPE_F32));
    test_cases.emplace_back(new test_mul_mat_id_compute_type(GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_F32, 8, 2, false, 256, 32, 1024, 0, GGML_TYPE_BF16));

    // token-tile boundary coverage. With n_used == n_mats every token routes to every expert, so
    // each expert receives exactly n rows, with no dependence on the random draw. mul_mm_id is used
    // from 32 tokens up: n = 32, 33, 47, 48, 49 reach it, leaving a last tile of 32, 1, 15, 16 and
    // 17 rows - 16 and 17 straddle the point where the upper half stops being skipped. The smaller
    // n cover the same row counts on the mat-vec path.
    for (ggml_type type_a : {GGML_TYPE_Q4_K, GGML_TYPE_IQ2_XS, GGML_TYPE_F16}) {
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 512, n, 256));
        }
        // experts that receive no rows at all
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 1, false, 512, 1, 256));
    }

    // K-quant mat-vec with less superblocks per row than groups of threads, m = 70 leaves a partial last workgroup
    for (ggml_type type_a : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int64_t k : {256, 512, 768}) {
            for (int n : {1, 2, 8}) {
                test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 70, n, k, {1, 1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, false, 70, 2, k));
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            if (ggml_blck_size(type_a) != 256) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, ggml_blck_size(type_a), {1,  1}, {1, 1}));
            }
            test_cases.emplace_back(new test_mul_mat(type_a, type_b, 16, 1, 256, {1,  1}, {1, 1}));
        }
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 16, 10, 256, {1, 1}, {1, 1}));
    }

    // Tile-aligned shapes for NVFP4 and IQ2_XXS across GEMV (n=1, 2) and HMX (n=16, 64) paths
    for (ggml_type type_a : {GGML_TYPE_NVFP4, GGML_TYPE_IQ2_XXS}) {
        for (int n : {1, 2, 16, 64}) {
            test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 64, n, 256, {1, 1}, {1, 1}));
        }
    }
#else
    // m = a rows
    // n = b rows
    // k = cols
    std::uniform_int_distribution<> dist_m(1, 128);
    std::uniform_int_distribution<> dist_n(16, 128);
    std::uniform_int_distribution<> dist_k(1, 16);
    for (int i = 0; i < 1000; i++) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                int m = dist_m(rng);
                int n = dist_n(rng);
                int k = dist_k(rng) * ggml_blck_size(type_a);
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, m, n, k, { 1,  1}, {1, 1}));
            }
        }
    }
#endif

    // Exercise both small and larger batches with negative Q8 codes.
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128,  8, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q2_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 43, 4096, {1, 1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,  128, { 8,  1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,  128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  83, 2,   64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  64, 45, 128, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 45,  64, { 8,  1}, {4, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 193, {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 1056, 1, 67,  {1,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 16, 32, 32, { 1,  1}, {1, 1}, {0, 1, 2, 3}, 64, 3));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, 77, {12,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 96, {3, 2}, {1, 1}, {0, 1, 2, 3}, 0, 1, true));
    // the first rows of a KV cache: a is a view whose batches are strided by the cache length
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8,  1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 5120));
    // the batches of a are padded, nb[2] is not a multiple of nb[1]
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 8, 1, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 8, 16, 64, {8, 1}, {1, 1}, {0, 1, 2, 3}, 0, 1, false, 16, 16));
    // Ragged expert slices, strided routing IDs and broadcast activations.
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS}) {
        for (int n : {3, 17, 33}) {
            for (bool broadcast : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, broadcast, 65, n, 256));
            }
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 37, 2, false, 65, n, 256, 0, false, true));
        }
    }

    // Both experts receive every token
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int n : {64, 65}) {
            test_cases.emplace_back(new test_mul_mat_id(type, GGML_TYPE_F32, 2, 2, false, 33, n, 512));
        }
    }

    // as is a view whose experts are strided by more rows than it uses
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 8,  1, 64, 64));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 2, false, 8, 16, 64, 64));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 576, 512, 576, {1,1}, {1,1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 1, 2048, 8192, {1,  1}, {1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128,  4352, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32,  64, 192, 17664, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_0, GGML_TYPE_F32, 128, 128, 4096, {1, 1}, {2, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 256, 4096, {1, 1}, {1, 1}));

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat(type_a, GGML_TYPE_F32, 1, 64, 256, {1,  1}, {1, 1}));
    }

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6, 4096, 5120, {1, 1}, {1, 1}));

    // SIMD K boundaries, including tails shorter than one vector.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (int k : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48}) {
            test_cases.emplace_back(new test_mul_mat(type, type, 64, 17, k, {1, 1}, {1, 1}));
            if (type != GGML_TYPE_F32) {
                test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 64, 17, k, {1, 1}, {1, 1}));
            }
        }
    }
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  65, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 131, 137, 80, {2, 1}, {2, 1}, {0, 1, 2, 3}, 0, 1, false, 133, 4));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32,  80, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 588, {1, 1}, {1, 1})); // 14*14*3, e.g. conv_2d im2col
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 64, 32,  80, {4, 1}, {1, 1}));

#if 0
    // test the mat-mat path for Metal
    for (int k = 1; k < 512; ++k) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 127, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 77, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F32, GGML_TYPE_F32, 64, 128, k, {12,1}, {1,1}));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, false, 50, 200, k));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 16, 16, true, 50, 200, k));
    }
#endif

    for (auto bs2 : {1,3}) {
        for (auto bs : {1,2,4,8}) {
            for (auto nr : {1,4}) {
                for (uint32_t m = 0; m < 2; ++m) {
                    for (uint32_t k = 0; k < 2; ++k) {
                        for (ggml_type type: {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 1056 + m, 1, 128 + k,  {bs,  bs2}, {nr, 1}, {0, 2, 1, 3}));
                            test_cases.emplace_back(new test_mul_mat(type, GGML_TYPE_F32, 128 + m,  1, 1056 + k, {bs,  bs2}, {nr, 1}, {0, 1, 2, 3}, 2*1056 + k));
                        }
                    }
                }
            }
        }
    }

    // sycl backend will limit task global_range < MAX_INT
    // test case for f16-type-convert-to-fp32 kernel with large k under fp32 compute dtype (occurs in stable-diffusion)
    // however this case needs to alloc more memory which may fail in some devices (Intel Arc770, etc.)
    // this case is verified (pass) in Intel(R) Data Center GPU Max 1100 (sycl backend) and NV A30 (cuda backend)
    // test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F16, 512, 262144, 9216, {1, 1}, {1, 1}));

    // test large experts*tokens
    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 2, 2, b, 32, 8192, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 32, 1024, 16));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_F32, 16, 16, b, 50, 200, 64));
    }

    // One very large one to trigger a code path in CUDA requiring >1 pass over expert IDs due to shared memory limits:
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 16, false, 32, 65536, 256));

    // For issue 27873
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ2_XXS, GGML_TYPE_F32, 1, 1, false, 1, 8192, 4096));

    for (int k : {1, 63, 65}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, k));
    }
    // odd k with few tokens, e.g. lora_b of a rank 1 LoRA on expert weights
    for (int n : {1, 2}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, n, 1));
    }
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3));
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 1, 2, 3, 4, 8, 9 }) {
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n));
            test_cases.emplace_back(new test_mul_mat_id_shared(type, n, true));
        }
    }

    // gpt-oss issue with Vulkan mmq_id
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_MXFP4, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));
    // more than 256 experts (hoisted row-id path): 512 as in Qwen3.8-Flash-Next,
    // and 1024 at the LLAMA_MAX_EXPERTS limit
    for (int n : {1, 5, 64, 300}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32,  512, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32,  512, 10, false, 256, n, 128));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_IQ3_S,  GGML_TYPE_F32, 1024, 10, false, 128, n, 512));
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0,   GGML_TYPE_F32, 1024, 10, false, 256, n, 128));
    }
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 32, 2, false, 2880, 32, 2880));

    // multiple blocks per row: exercises the block-stride loop and the
    // per-expert base offset, which k == 256 alone leaves untested
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 28, 10, false, 1024, 1, 4096));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_TQ1_0, GGML_TYPE_F32, 128, 8, false, 1024, 1, 2048));

    // repeated expert ids within a row
    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int n : {9, 16, 33, 64}) {
            test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 28, 10, false, 1024, n, 256));
        }
    }

    for (ggml_type ta : {GGML_TYPE_F16, GGML_TYPE_Q4_0}) {
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 1025, 10, false, 64, 33, 256, 0, true));
        test_cases.emplace_back(new test_mul_mat_id_dup(ta, GGML_TYPE_F32, 2050, 10, true, 64, 33, 256));
    }

    for (ggml_type type_a : all_types) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 64, 16, 3*ggml_blck_size(type_a)));
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 2, false, 96, 1, 256));
    }

    // one token, short K (several rows per block), rows not a multiple of the block: the last block of an expert slot must not write into the next slot
    for (ggml_type type_a : all_types) {
        if (ggml_blck_size(type_a) < 32) {
            continue;
        }
        for (int n_used : {2, 4}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, n_used, false, 67, 1, 2*ggml_blck_size(type_a)));
        }
        // the same with skipped experts (id < 0): their zero rows must not go into the next slot either
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 67, 1, 2*ggml_blck_size(type_a), 0, false, true));
    }

    // Test IQP panel path for all grid IQ types
    for (ggml_type type_a : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                             GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 4, false, 16, 10, 256));
    }

    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (bool b : {false, true}) {
                        for (int n : {1, 4, 5, 17, 32, 129}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    for (ggml_type type_a : other_types) {
        for (ggml_type type_b : {GGML_TYPE_F32 /*, GGML_TYPE_F16 */}) {
            for (int n_mats : {4}) {
                for (int n_used : {2}) {
                    for (bool b : {false}) {
                        for (int n : {1, 32}) {
                            int m = 512;
                            int k = 256;
                            test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, n_mats, n_used, b, m, n, k));
                        }
                    }
                }
            }
        }
    }

    // skipped slots (negative ids)
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_used : {1, 2, 4}) {
            for (bool b : {false, true}) {
                for (int n : {1, 4, 33, 129}) {
                    test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, n_used, b, 512, n, 256, 0, false, true));
                }
            }
        }
    }
    // skipped slots at 2 to 32 tokens with K = 2 units of 256 values, e.g. for the CUDA few-row MMQ, and with all slots skipped
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
                             GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
        for (bool b : {false, true}) {
            for (int n : {2, 3, 5, 8, 9, 16, 32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, b, 96, n, 512, 0, false, true));
            }
        }
        for (int n : {1, 2, 8, 9, 33}) {
            test_cases.emplace_back(new test_mul_mat_id_skip_all(type_a, GGML_TYPE_F32, 8, 4, false, 96, n, 512, 0, false, true));
        }
    }
    // BF16 src1, CUDA takes MMVF for these
    for (int n : {1, 2, 8}) {
        test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
        test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_BF16, 8, 4, false, 96, n, 512, 0, false, true));
    }
    // BF16 weights beyond the f16 range keep it in the grouped paths
    for (int n : {8, 64, 256}) {
        test_cases.emplace_back(new test_mul_mat_id_wide_range(GGML_TYPE_BF16, GGML_TYPE_F32, 8, 2, false, 256, n, 1024));
    }
    // more tokens than the CUDA MMF takes, the experts are done one by one
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, false, 32, 600, 64, 0, false, true));
    // more tokens than a GPU has SMs, a CUDA block zeroes the rows of several tokens
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 8, 4, false, 96, 600, 512, 0, false, true));
    // single-expert prefill (n_used == 1): exercises mm_ids_helper<1> in both MMF and MMQ, with skipped slots
    for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0}) {
        test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    }
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_BF16, GGML_TYPE_F32, 4, 1, false, 64, 512, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_0, GGML_TYPE_F32, 16, 1, false, 96, 600, 512, 0, false, true));
    // large n_mats (e.g. MoE cache bank with >6143 slots): exercises hash mmq-few and tiles_by_col mm_ids_helper paths
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, false));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, true,  16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_Q4_K, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_dup(GGML_TYPE_Q8_0, GGML_TYPE_F32, 6400, 10, false, 16, 16, 512));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, false, 32, 16, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16,  GGML_TYPE_F32, 6400, 10, true,  32, 32, 512, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_skip_all(GGML_TYPE_F16, GGML_TYPE_F32, 6400, 10, false, 32, 32, 512, 0, false, true));
    // nentries > 1024 with few-row MMQ: exercises the non-hash fallback quantizer
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_Q4_K, GGML_TYPE_F32, 128, 128, false, 16, 9, 512, 0, false, true));
    // n_used == n_mats, so every expert can be skipped
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 4, 4, false, 512, 64, 256, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F16, GGML_TYPE_F32, 1, 1, false, 8, 16, 1, 0, false, true));
    test_cases.emplace_back(new test_mul_mat_id_fusion(GGML_TYPE_F16, GGML_TYPE_F32, 16, 16, false, 32, 32, 32, 3, false, true));

    // multi-token (2 <= n <= 8) MoE MMVQ edge cases: strided experts (m_v > m), ids_offset, skip, and non-512-multiple k
    for (ggml_type type_a : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n : {2, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 0, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 2, false, 128, n, 256, 256, true, true));
            test_cases.emplace_back(new test_mul_mat_id(type_a, GGML_TYPE_F32, 8, 4, true, 128, n, 768, 0, false, false));
        }
    }

    for (int bs : {1, 4, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                // test with mul after (ffn_moe_weighted)
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1, true));
            }
        }
    }


    for (ggml_type type_a : base_types) {
        for (ggml_type type_b : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (int n : {1, 16}) {
                for (int k : {1, 16}) {
                    for (int bs2 : {1, 3}) {
                        for (int bs3 : {1, 3}) {
                            for (int nr2 : {1, 2}) {
                                for (int nr3 : {1, 2}) {
                                    test_cases.emplace_back(new test_out_prod(type_a, type_b, 256, n, k, {bs2, bs3}, {nr2, nr3}));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32, 32, 13, 17, {2, 2}, {2, 1}, true, true));

    // ne2 sweep to cover the cublasSgemmStridedBatched path (dps2 == 1, ne2 > 1)
    for (int64_t ne2 : {1, 8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {ne2, 1}, {1, 1}));
    }

    // nr2 sweep to cover the cublasSgemmBatched pointer-array path (dps2 > 1)
    for (int64_t nr2 : {8, 16, 32}) {
        test_cases.emplace_back(new test_out_prod(GGML_TYPE_F32, GGML_TYPE_F32,
                                                  256, 16, 16, {1, 1}, {nr2, 1}));
    }

    // add_id
    for (ggml_type type_a : {GGML_TYPE_F32}) {
        for (ggml_type type_b : {GGML_TYPE_F32}) {
            for (int n_mats : {4, 8}) {
                for (int n_used : {1, 2, 4}) {
                    for (int n_embd : {32, 129}) {
                        for (int n_token : {1, 32, 129}) {
                            test_cases.emplace_back(new test_add_id(type_a, type_b, n_embd, n_mats, n_used, n_token));
                            test_cases.emplace_back(new test_add_id(type_a, type_b, n_embd, n_mats, n_used, n_token, true));
                        }
                    }
                }
            }
        }
    }

    // add_id with more than 65535 tokens, exercises the gridDim.y limit
    test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 32, 4, 2, 70000));

    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
        test_cases.emplace_back(new test_sqr       (type));
        test_cases.emplace_back(new test_sqrt      (type));
        test_cases.emplace_back(new test_log       (type));
        test_cases.emplace_back(new test_sin       (type));
        test_cases.emplace_back(new test_cos       (type));
        test_cases.emplace_back(new test_clamp     (type));
        test_cases.emplace_back(new test_clamp     (type, {10, 5, 4, 3}, -0.5f, 0.5f, 1));
        test_cases.emplace_back(new test_leaky_relu(type));
        test_cases.emplace_back(new test_floor     (type));
        test_cases.emplace_back(new test_ceil      (type));
        test_cases.emplace_back(new test_round     (type));
        test_cases.emplace_back(new test_trunc     (type));
        test_cases.emplace_back(new test_sqr       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqr       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sqrt      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sqrt      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_log       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_log       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_sin       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_sin       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_cos       (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_cos       (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_clamp     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_clamp     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_leaky_relu(type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_leaky_relu(type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_leaky_relu(type, {7, 1, 5, 3}, 0.1f, true));
        if (type == GGML_TYPE_F16) {
            test_cases.emplace_back(new test_leaky_relu(type, {33, 2, 2, 2}));
            test_cases.emplace_back(new test_leaky_relu(type, {65, 2, 2, 2}));
            test_cases.emplace_back(new test_leaky_relu(type, {127, 2, 2, 2}));
            test_cases.emplace_back(new test_leaky_relu(type, {65536, 2, 1, 1}));
        }
        test_cases.emplace_back(new test_floor     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_floor     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_ceil      (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_ceil      (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_round     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_round     (type, {1024, 1024, 1, 1}));
        test_cases.emplace_back(new test_trunc     (type, {7, 1, 5, 3}));
        test_cases.emplace_back(new test_trunc     (type, {1024, 1024, 1, 1}));
    }

#if 0
    std::uniform_int_distribution<> dist_ne1(1, 50);
    int exponent = 1;
    while (exponent < (1 << 17)) {
        std::uniform_int_distribution<> dist_ne0(exponent, 2*exponent);

        for (int n = 0; n < 10; ++n) {
            int64_t ne0 = dist_ne0(rng);
            int64_t ne1 = dist_ne1(rng);
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, GGML_TYPE_F32, {ne0, ne1, 1, 1}, n/2 == 0, 0.1f, ne0 < 1000 ? 4.0f : 0.0f));
        }

        exponent <<= 1;
    }
#endif
    for (int64_t ne0 : {1, 3, 4, 8}) {
        for (bool mask : {false, true}) {
            for (bool sinks : {false, true}) {
                for (float max_bias : {0.0f, 8.0f}) {
                    if (!mask && max_bias > 0.0f) continue;
                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0, 37, 2, 3}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, max_bias));
                }
            }
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 37, 2, 3}, true, true, GGML_TYPE_F16, {2, 3}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4, 300000, 1, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    for (bool mask : {false, true}) {
        for (bool sinks : {false, true}) {
            for (float max_bias : {0.0f, 8.0f}) {
                if (!mask && max_bias > 0.0f) continue;
                for (float scale : {1.0f, 0.1f}) {
                    for (int64_t ne0 : {16, 1024}) {
                        for (int64_t ne1 : {16, 1024}) {
                            if (mask) {
                                for (ggml_type m_prec : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));
                                    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {1, 1}, scale, max_bias));

                                    if (ne0 <= 32 && ne1 <= 32) {
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 3}, mask, sinks, m_prec, {3, 1}, scale, max_bias));
                                        test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, m_prec, {2, 3}, scale, max_bias));
                                    }
                                }
                            } else {
                                /* The precision of mask here doesn't matter as boolean mask is false */
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                                test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, scale, max_bias));
                            }
                        }
                    }
                }
            }
            // inplace tests
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f, true));
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, mask, sinks, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f, true));
        }
    }
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 2, 32, 1}, false, true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  false, GGML_TYPE_F16, {1, 1}, 0.1f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {32, 2, 32, 1}, true,  true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F32, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200001, 2, 3, 1}, true,   true,  GGML_TYPE_F16, {1, 1}, 0.1f, 8.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {200000, 4, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,      1, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4,   1023, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {643251, 3, 1, 1}, false,  false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));


    for (float max_bias : {0.0f, 8.0f}) {
        for (float scale : {1.0f, 0.1f}) {
            for (int64_t ne0 : {16, 1024}) {
                for (int64_t ne1 : {16, 1024}) {
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0-1, ne1-1, 1, 1}, scale, max_bias));
                    test_cases.emplace_back(new test_soft_max_back(GGML_TYPE_F32, {ne0,   ne1,   2, 3}, scale, max_bias));
                }
            }
        }
    }

    for (bool fw : {true, false}) { // fw == forward
        bool all = true;

        for (float fs : { 1.0f, 1.4245f }) {
            for (float ef : { 0.0f, 0.7465f }) {
                for (float af : { 1.0f, 1.4245f }) {
                    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                        for (bool ff : {false, true}) { // freq_factors
                            for (float v : { 0, 1 }) {
                                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 7B

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  40, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 13B
                                    test_cases.emplace_back(new test_rope(type, {128,  52, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 30B
                                    test_cases.emplace_back(new test_rope(type, {128,  64, 2, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw)); // llama 65B
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, { 64,   1, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,  71, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 7B)
                                    test_cases.emplace_back(new test_rope(type, { 64,   8, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, fs, ef, af, ff, v, fw));

                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  20, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (stablelm)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 2, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 80,  32, 4, 1},  32, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (phi-2)
                                    test_cases.emplace_back(new test_rope(type, { 16, 16, 8192, 1},  16, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw));
                                }

                                if (all) {
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_MROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw)); // rope_multi,imrope (qwen3vl 7B)
                                    test_cases.emplace_back(new test_rope(type, {128,  12, 2, 1},  20, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, {128,  28, 2, 1},  32, GGML_ROPE_TYPE_IMROPE,  512, fs, ef, af, ff, v, fw));
                                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                                    test_cases.emplace_back(new test_rope(type, {128,  16, 2, 1}, 128, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw)); // rope_multi,m-rope (qwen3vl)
                                    test_cases.emplace_back(new test_rope(type, {16, 16, 8192, 1}, 16, GGML_ROPE_TYPE_IMROPE, 512, fs, ef, af, ff, v, fw));
                                }

                                test_cases.emplace_back(new test_rope(type, { 64, 128, 2, 1},  64, GGML_ROPE_TYPE_NEOX, 512, fs, ef, af, ff, v, fw)); // neox (falcon 40B)
                            }

                            // build_rope_2d-style: ROPE on a non-contiguous view
                            // that starts at a non-zero offset along dim 0
                            // (e.g. gemma4v vision second-half view).
                            for (int rmode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION }) {
                                test_cases.emplace_back(new test_rope(type, { 36, 16, 2457, 1}, 36, rmode, 512, fs, ef, af, ff, 2, fw));
                            }
                        }
                    }

                    all = false;
                }
            }
        }
    }

    // single inplace test per type/mode/ff
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
                test_cases.emplace_back(new test_rope(type, {128,  32, 2, 3}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, true));
            }
        }
    }

    // BF16: each mode forward on a strided view and backward on an offset view, with and without freq factors, and one in place
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true));
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 2, false));
        }
        test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true));
    }

    // BF16 rope cast to F32 (CUDA fuses the two): norm/neox/multi with and without freq factors, partial rotation (also at an offset), and a cast to F16, which does not fuse
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_IMROPE}) {
        for (bool ff : {false, true}) {
            test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, mode, 512, 1.4245f, 0.7465f, 1.4245f, ff, 1, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
        }
    }
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  64, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false,  0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1},  32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 12, 2, 1},  24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 32, 0, 10000.0f, 1.0f, true, GGML_TYPE_F32));
    test_cases.emplace_back(new test_rope(GGML_TYPE_BF16, {128, 32, 2, 1}, 128, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, false, 0, 0, 10000.0f, 1.0f, true, GGML_TYPE_F16));

    // rotated dims window at an offset (ggml_rope_set_offset), not supported for vision mode
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (bool fw : {true, false}) { // fw == forward
            for (bool ff : {false, true}) {
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NORMAL, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX,   512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_MROPE,  512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
                test_cases.emplace_back(new test_rope(type, {128, 12, 2, 1}, 24, GGML_ROPE_TYPE_IMROPE, 512, 1.4245f, 0.7465f, 1.4245f, ff, 0, fw, false, 32));
            }
        }
        // inplace with an offset
        test_cases.emplace_back(new test_rope(type, {128, 32, 2, 1}, 32, GGML_ROPE_TYPE_NEOX, 512, 1.4245f, 0.7465f, 1.4245f, false, 0, true, true, 32));
    }

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_VISION}) {
            for (bool truncate : {false, true}) {
                for (bool fw : {false, true}) {
                    test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, false, 0, fw, false, 0, 4096, 1000000.0f, 32.0f, truncate));
                }
                test_cases.emplace_back(new test_rope(type, {128, 2, 3, 1}, 128, mode, 8192, 1.0f/256, 1.0f, 1.0f, true, 1, true, true, 0, 4096, 1000000.0f, 32.0f, truncate));
            }
        }
    }

    // Partial n_dims < ne0 (e.g. Qwen3.5 partial RoPE: n_dims = 64, 96 with ne0 = 128) across modes, freq_factors, and strided views.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int n_dims : {64, 96}) {
            for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
                for (bool ff : {false, true}) {
                    for (int v : {0, 1, 2}) {
                        test_cases.emplace_back(new test_rope(type, {128, 16, 2, 1}, n_dims, mode, 512, 1.0f, 0.0f, 1.0f, ff, v, true));
                    }
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    for (int v : { 0, 1, 2, 3, 16 }) {
        for (int dim : { 0, 1, 2, 3, }) {
            test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_F16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_BF16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I8, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I16, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I32, {11, 12, 13, 14}, 7, dim, v));
            test_cases.emplace_back(new test_concat(GGML_TYPE_I64, {11, 12, 13, 14}, 7, dim, v));
        }
    }

    for (ggml_type type_a : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
        for (int v : { 0, 4, 8, 12 }) {
            for (int dim : { 0, 1, 2, 3, }) {
                test_cases.emplace_back(new test_concat(type_a, {128, 12, 13, 14}, dim == 0 ? 256 : 7, dim, v));
            }
        }
    }

    // few long rows, which backends may split across workgroups
    for (int dim : { 0, 1 }) {
        test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {98304, 8, 1, 1}, dim == 0 ? 288 : 2, dim, 0));
        test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {20000, 3, 2, 1}, dim == 0 ? 333 : 1, dim, 1));
        test_cases.emplace_back(new test_concat(GGML_TYPE_Q8_0, {8192, 2, 1, 1}, dim == 0 ? 4096 : 1, dim, 0));
    }

    // contiguous with ne[3] > 65535 (CUDA grid y limit)
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {4, 2, 1, 70000}, 2, 2, 0));

    // non-contiguous with ne[2] or ne[3] > 65535 (CUDA grid y/z limit)
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {4, 2, 70000, 1}, 4, 0, 1));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {4, 2, 40000, 1}, 30000, 2, 1));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F16, {4, 2, 1, 70000}, 4, 0, 1));
    // transposed b with ne[2] > 65535 (tiled launch limit in z)
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {4, 8, 70000, 1}, 4, 0, 16));

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        test_cases.emplace_back(new test_concat(type, {64, 4, 512, 1}, 512, 2, 0));
        test_cases.emplace_back(new test_concat(type, {66, 4, 512, 1}, 512, 2, 0));
        test_cases.emplace_back(new test_concat(type, {128, 4, 512, 1}, 512, 2, 1));

        for (int dim : { 0, 1, 3 }) {
            test_cases.emplace_back(new test_concat(type, {300, 4, 5, 1}, 300, dim, 0));
        }
        test_cases.emplace_back(new test_concat(type, {1025, 4, 512, 1}, 1025, 0, 0));
        test_cases.emplace_back(new test_concat(type, {3, 4, 512, 1}, 5, 0, 0));
    }

    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {98306, 8, 1, 1}, 286, 0, 0));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F16, {98306, 8, 1, 1}, 286, 0, 0));

    // GDN conv_input
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int64_t ne_b_d : { 31, 32, 33, 64 }) {
            test_cases.emplace_back(new test_concat(type, {3, 10240, 1, 1}, ne_b_d, 0, 16));
            test_cases.emplace_back(new test_concat(type, {1, 37, 1, 1}, ne_b_d, 0, 16));
        }
        test_cases.emplace_back(new test_concat(type, {64, 37, 1, 1}, 32, 0, 16));
        // Empty src0
        test_cases.emplace_back(new test_concat(type, {0, 64, 1, 1}, 33, 0, 16));
    }


    for (ggml_sort_order order : {GGML_SORT_ORDER_ASC, GGML_SORT_ORDER_DESC}) {
        for (uint32_t i = 4; i <= 1024*1024; i *= 2) {
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i-1, 1, 1, 1}));
            test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {i, 1, 1, 1}));
        }
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {16, 10, 10, 10}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {60, 10, 10, 10}, order)); // qwen
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1023, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1024, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {1025, 256, 1, 1}, order)); // test ceildiv in CUDA's CUB's DeviceSegmentedSort
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2047, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2049, 2, 1, 3}, order));
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2, 8, 8192, 1}, order)); // bailingmoe2 (group selection)
        test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {2048, 512, 1, 1}, order)); // test CUDA dispatching to radix sort for nrows > = 1 in graph mode
    }

    for (int n = 1; n < 5; ++n) {
        for (int k = 1; k <= n; ++k) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {n, 2, 1, 3}, k, true));
        }
    }
    for (int k : {1, 10, 40}) {
        test_cases.emplace_back(new test_top_k_inf({4096, 2, 1, 1}, k));
        test_cases.emplace_back(new test_top_k_inf({248320, 1, 1, 1}, k));
    }
    // a selection of the indexer of sparse attention, with more ties at the threshold than slots
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1088, 2048, 1, 1}, 512, true));

    for (int i = 0; i < 20; ++i) {
        for (int k : {1, 2, 3, 7, 15, 100, 500, 1023, 9999}) {
            if (k <= 1<<i) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i), 1, 1, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k));
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {(1<<i) + 11, 1, 2, 1}, k, true));
            }
        }
    }
    for (int k : {4, 8, 16, 32}) {
        for (int nrows : {1, 8, 16}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {202048, nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {151936, nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8192,   nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8193,   nrows, 1, 1}, k));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {8192,   nrows, 1, 1}, k, true));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {202048, nrows, 1, 1}, k, true));
        }
    }

    for (int k : {1, 2, 3, 7, 15}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {60, 10, 10, 10}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1023, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1024, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {1025, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {16384, 1, 1, 1}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2047, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2048, 2, 1, 3}, k));
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2049, 2, 1, 3}, k));
    }

    // Large-k, including multi-row and ties (qwen4exp)
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 1024,  1, 1, 1 }, 1024));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 2048,  2, 1, 1 }, 1024));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 4096,  1, 1, 1 }, 2048));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 8192,  2, 1, 1 }, 2051));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 33024, 1, 1, 1 }, 2051));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 33024, 4, 1, 1 }, 2051));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 8192,  2, 1, 1 }, 2051, true));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 33024, 4, 1, 1 }, 2051, true));

    // rows that CUDA processes in several chunks (bitonic, radix)
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 500,  40000, 1, 1 }, 16));
    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, { 1100, 33000, 1, 1 }, 16));

    // qwen4exp QSA indexer top-k fusion (get_rows + f16 mask + top_k)
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  1, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(512,  2048,  2, 1, 1500));
    test_cases.emplace_back(new test_topk_qsa(256,  2048,  4, 2, 2000));
    test_cases.emplace_back(new test_topk_qsa(64,   256,   2, 1, 200));  // small k: unfused fallback


    // exhaustive top_k tests
    //for (int i = 1; i < 9999; ++i) {
    //    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {i, 2, 1, 3}, rand() % i + 1));
    //}

    for (ggml_scale_mode mode : {GGML_SCALE_MODE_NEAREST, GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC, ggml_scale_mode(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS)}) {
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode));
        test_cases.emplace_back(new test_upscale(GGML_TYPE_F32, {512, 512, 3, 2}, 2, mode, true));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5,  7, 11}, {5, 7, 11, 13}, mode));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {5, 7, 11, 13}, {2, 5,  7, 11}, mode));
    }
    for (ggml_scale_mode mode : {GGML_SCALE_MODE_BILINEAR, GGML_SCALE_MODE_BICUBIC}) {
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {2, 5, 7, 11}, {5, 7, 11, 13}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {1, 4, 3, 2}, {2, 8, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {4, 1, 3, 2}, {1, 1, 3, 2}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS)));
        test_cases.emplace_back(new test_interpolate(GGML_TYPE_F32, {64, 48, 48, 1}, {156, 104, 64, 1}, (ggml_scale_mode)(mode | GGML_SCALE_FLAG_ALIGN_CORNERS), {2, 0, 1, 3}));
    }

    test_cases.emplace_back(new test_sum());
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 2, 1, 3}));  // row-contiguous but non-contiguous
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 3, 2, 1}));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 1, 3, 2}));
    test_cases.emplace_back(new test_mean());
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 4, 37, 2, 3 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32769, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32, 256, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 32768, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 11, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 1, 7, 3, 2 }));
    for (int64_t n : {1023, 1024, 1025}) {
        test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { n, 5, 1, 1 }));
    }
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 17, 65537, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 512, 1, 1, 1 }));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, { 281, 1536, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 33, 256, 1, 1 }, { 1, 0, 2, 3 })); // sum dst not-contiguous
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 10,  5,  4, 3 }, { 1, 0, 2, 3 })); // non-contiguous rows, 4D
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, { 11,  5,  6, 3 }, { 2, 0, 1, 3 })); // rotated dims, nb[0] != sizeof(float)
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {0, 0, 0, 0}, true)); // sliced view (gaps)
    test_cases.emplace_back(new test_sum(GGML_TYPE_F32, {11, 5, 6, 3}, {1, 0, 2, 3}, true)); // sliced + non-contiguous rows
    test_cases.emplace_back(new test_sum_rows());
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 11, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, false));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, false, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 16, 5, 6, 3 }, true, true));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 1024, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 33, 256, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 1, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 4, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 8, 37, 2, 3 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 4, 300000, 1, 1 }));
    test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, { 17, 65537, 1, 1 }));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {3, 1, 1, 65537}, 1));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {8, 8, 64, 2}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {16, 16, 320, 2}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {64, 64, 320, 2}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm_mul_add(GGML_TYPE_F32, {64, 64, 320, 2}));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    test_cases.emplace_back(new test_pad());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {33, 17, 2, 1}, 4, 3, true)); // circular
    test_cases.emplace_back(new test_pad_ext());
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 2, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1024, 16, 1, 1}, 0, 1, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1023, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {1025, 8, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2048, 4, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {2049, 1, 1, 1}, 1, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 100, 0, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 1, 1, 1}, 0, 100, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {100, 100, 1, 1}, 50, 50, false));
    // more than 65535 rows or slices, beyond the CUDA grid.y/grid.z limit
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {4, 70000, 1, 1}, 1, 1, false));
    test_cases.emplace_back(new test_pad(GGML_TYPE_F32, {4, 70000, 1, 1}, 1, 1, true));
    test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {4, 2, 300, 300}, 1, 1, 0, 0, 0, 0, 0, 0, 0, false));
    test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {3, 2, 2, 1}, 5, 4, 3, 2, 3, 0, 0, 0, 0, true));
    test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {6, 4, 2, 1}, 5, 4, 3, 2, 0, 0, 0, 0, 1, true));

    test_cases.emplace_back(new test_pad_reflect_1d());
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {1, 3, 2, 2}, 0, 0));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {5, 3, 2, 2}, 4, 1, true));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {281, 128, 1, 1}, 2, 2));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {257, 7, 1, 1}, 0, 256));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {2, 16777217, 1, 1}, 1, 1));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));
    test_cases.emplace_back(new test_roll());
    test_cases.emplace_back(new test_roll(3, -2, 1, -1, true));
    test_cases.emplace_back(new test_roll(0, 0, 0, 0, false, {1, 1, 1, 1}));
    test_cases.emplace_back(new test_roll(0, 0, 0, 0, true));
    test_cases.emplace_back(new test_roll(256, 0, 0, 0, false, {257, 1, 1, 1}));
    test_cases.emplace_back(new test_roll(-16, 6, -2, 1, false, {17, 7, 3, 2}));
    test_cases.emplace_back(new test_roll(0, 32768, 0, 0, false, {2, 32770, 1, 1}));
    test_cases.emplace_back(new test_roll(0, 0, -32769, 0, false, {1, 1, 32770, 1}));
    test_cases.emplace_back(new test_roll(4, 0, 0, 0, false, {42, 512, 1, 1}));
    test_cases.emplace_back(new test_roll(4, 0, 0, 0, false, {380, 512, 1, 1}));
    test_cases.emplace_back(new test_arange());
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, 3.0f, 3.5f, 1.0f));
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, -10.0f, 10.0f, 0.3f));
    for (float n : {255.0f, 256.0f, 257.0f, 1023.0f, 1024.0f, 1025.0f}) {
        test_cases.emplace_back(new test_arange(GGML_TYPE_F32, -1.0f, -1.0f + n * 0.25f, 0.25f));
    }
    test_cases.emplace_back(new test_arange(GGML_TYPE_F32, 0.0f, 1048576.0f, 1.0f));
    test_cases.emplace_back(new test_timestep_embedding());
    // Exceeds 65535 workgroups even with 1024 invocations per workgroup.
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {32769, 1, 1, 1}, 4096, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 1, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 2, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 7, 1000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 256, 10000));
    test_cases.emplace_back(new test_leaky_relu());

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 10, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 127, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 255, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 256, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 511, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 512, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1023, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 1024, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2047, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 5, 4, 3 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 201*1204, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 312*1205, 1, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20481, 4, 1, 1 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 10, 5, 4, 3 }, true));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 5, 4, 3 }, true));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 8194, 2, 1, 1 }, true));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20481, 4, 1, 1 }, true));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 201*1204, 1, 1, 1 }, true));
    // more rows than fit in one workgroup dimension (65535)
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 4, 300, 300, 1 }));

    test_cases.emplace_back(new test_xielu());
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_BF16));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F32, { 512, 16, 1, 1 }));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16, { 512, 16, 1, 1 }));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_BF16, { 512, 16, 1, 1 }));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F32, { 10, 5, 4, 3 }, true));
    test_cases.emplace_back(new test_xielu(GGML_TYPE_F16, { 10, 5, 4, 3 }, true));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER, type));
        test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER_DIAG, type));
        test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER, type));
        test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG, type));
    }
    test_cases.emplace_back(new test_tri_special(GGML_TRI_TYPE_LOWER));
    test_cases.emplace_back(new test_tri_special(GGML_TRI_TYPE_LOWER_DIAG));
    test_cases.emplace_back(new test_tri_special(GGML_TRI_TYPE_UPPER));
    test_cases.emplace_back(new test_tri_special(GGML_TRI_TYPE_UPPER_DIAG));

    test_cases.emplace_back(new test_fill(0.0f));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F32, { 303, 207, 11, 3 }));
    test_cases.emplace_back(new test_fill(-152.0f, GGML_TYPE_F32, { 800, 600, 4, 4 }));
    test_cases.emplace_back(new test_fill(3.5f, GGML_TYPE_F32, { 2048, 512, 2, 2 }));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F16, { 303, 207, 11, 3 }));
    test_cases.emplace_back(new test_fill(-152.0f, GGML_TYPE_F16, { 800, 600, 4, 4 }));
    test_cases.emplace_back(new test_fill(3.5f, GGML_TYPE_F16, { 2048, 512, 2, 2 }));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_BF16, { 303, 207, 11, 3 }));
    test_cases.emplace_back(new test_fill(0.0f, GGML_TYPE_F32, { 303, 7, 1, 1 }, 1));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F32, { 96, 4, 1, 1 }, 37));
    test_cases.emplace_back(new test_fill(2.0f, GGML_TYPE_F16, { 303, 7, 1, 1 }, 3));

    test_cases.emplace_back(new test_internal_saxpy());
    test_cases.emplace_back(new test_internal_saxpy({ 1000, 3, 1, 1 }, -0.5f));

    test_cases.emplace_back(new test_sleep(0));
    test_cases.emplace_back(new test_sleep(10, GGML_TYPE_F16, { 128, 4, 2, 2 }));
    test_cases.emplace_back(new test_sleep(10, GGML_TYPE_F32, { 128, 4, 2, 2 }));

    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        test_cases.emplace_back(new test_diag(type));
        test_cases.emplace_back(new test_diag(type, { 79, 1, 19, 13 }));
        test_cases.emplace_back(new test_diag(type, { 256, 1, 8, 16 }));
    }

    test_cases.emplace_back(new test_solve_tri());
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 11, 11, 1, 1 }, { 5, 11, 1, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 17, 17, 2, 4 }, { 9, 17, 2, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 30, 30, 7, 1 }, { 8, 30, 7, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 42, 42, 5, 2 }, { 10, 42, 5, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 10, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 2, 2 }, { 64, 64, 2, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 79, 79, 5, 3 }, { 417, 79, 5, 3 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 80, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 79, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 2, 8 }, { 81, 80, 2, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 80, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 79, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 80, 80, 8, 8 }, { 81, 80, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 84, 84, 4, 4 }, { 32, 84, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 95, 95, 8, 8 }, { 40, 95, 8, 8 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 100, 100, 4, 4 }, { 41, 100, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 31, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 4 }, { 32, 128, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 3, 4 }, { 32, 128, 3, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 1 }, { 32, 128, 4, 1 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 200, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 384, 64, 4, 4 }));
    // n % 32 != 0, output prefilled with NaN
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 34, 34, 1, 1 }, { 256, 34, 1, 1 }, true));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 79, 79, 5, 3 }, { 417, 79, 5, 3 }, true));

    for (int tfrm : {0, 1, 2}) {
        for (bool circular : {false, true}) {
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {512, 512, 1, 1}, 0, 1, 0, 1, 0, 0, 0, 0, tfrm, circular));
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {11, 22, 33, 44}, 1, 2, 3, 4, 5, 6, 7, 8, tfrm, circular));
            test_cases.emplace_back(new test_pad_ext(GGML_TYPE_F32, {11, 22, 33, 44}, 0, 2, 0, 4, 0, 6, 0, 8, tfrm, circular));
        }
    }

    // prefill-shaped cases with long KV (nb >= 32, kv >= 1024): covers the
    // XMX/GEMM-accelerated SYCL FA path which only activates for these shapes.
    for (int kv : { 1024, 2048, }) {
        for (int hs : { 64, 128, 256, }) {
            for (int nb : { 32, 64, }) {
                for (ggml_type type_KV : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 8, {4, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV));
                }
            }
        }
    }

    // KV-head counts that do not divide the device count
    for (int hs : { 128, 256, 512, }) {
        for (int nh : { 1, 2, 6, }) {
            for (int nr2 : { 4, 8, }) {
                for (int nb : { 75, 1024, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, nh, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
                }
            }
        }
    }

    for (int hsk : { 40, 64, 72, 80, 96, 128, 192, 256, 320, 512, 576 }) {
        for (int hsv : { 40, 64, 72, 80, 96, 128, 192, 256, 512 }) {
            if (hsk != 96 && hsk != 192 && hsk != 320 && hsk != 576 && hsk != hsv) continue;
            if (hsk ==  96 && (hsv !=  64 && hsv !=  96)) continue; // MiniCPM3
            if (hsk == 192 && (hsv != 128 && hsv != 192)) continue;
            if (hsk == 576 && hsv != 512) continue; // DeepSeek MLA
            if (hsk == 320 && hsv != 256) continue; // Mistral4 MLA

            for (bool mask : { true, false } ) {
                for (bool sinks : { true, false } ) {
                    for (float max_bias : { 0.0f, 8.0f }) {
                        if (!mask && max_bias > 0.0f) continue;
                        for (float logit_softcap : {0.0f, 10.0f}) {
                            if (hsk != 128 && logit_softcap != 0.0f) continue;
                            for (int nh : { 1, 4 }) {
                                if (nh == 1 && hsk != 320 && hsk != 576) continue;
                                for (int nr3 : { 1, 3, }) {
                                    if (hsk > 64 && nr3 > 1) continue; // skip broadcast for large head sizes
                                    for (int nr2 : { 1, 2, 3, 4, 8, 12, 16, 20, 32 }) {
                                        if ((nr2 == 2 || nr2 == 3) && hsk != 576) continue; // MLA with a GQA ratio below 4
                                        if (nr2 ==  8 && hsk != 192) continue;
                                        if (nr2 == 12 && hsk != 128) continue;
                                        if (nr2 == 16 && hsk != 192) continue;
                                        if (nr2 == 20 && (nh != 1 || hsk != 576)) continue;
                                        if (nr2 == 32 && (nh != 1 || hsk != 320)) continue;
                                        //for (int kv : { 1, 17, 31, 33, 61, 113, 65, 127, 129, 130, 255, 260, 371, 380, 407, 512, 1024, }) {
                                        for (int kv : { 113, 512, 1024, }) {
                                            if (nr2 != 1 && kv != 512) continue;
                                            for (int nb : { 1, 3, 32, 75, }) {
                                                for (ggml_prec prec : {GGML_PREC_F32, GGML_PREC_BF16, GGML_PREC_UNDEFINED}) {
                                                    if (hsk != 128 && prec != GGML_PREC_F32) continue;
                                                    for (ggml_type type_KV : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                                                        if (type_KV != GGML_TYPE_F16 && hsk != 64 && hsk != 72) continue;
                                                        // DeepSeek MLA: the V cache is a sub-view of the K cache
                                                        const bool v_is_view_of_k = hsk == 576;
                                                        test_cases.emplace_back(new test_flash_attn_ext(
                                                                    hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 1, 2, 3}, true, v_is_view_of_k));
                                                        // run fewer test cases permuted
                                                        if (mask == true && max_bias == 0.0f && logit_softcap == 0 && kv == 512) {
                                                            test_cases.emplace_back(new test_flash_attn_ext(
                                                                        hsk, hsv, nh, {nr2, nr3}, kv, nb, mask, sinks, max_bias, logit_softcap, prec, type_KV, type_KV, {0, 2, 1, 3}, true, v_is_view_of_k));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Small head sizes can need fewer threads than the default scalar Vulkan workgroup.
    for (int h : {8, 16}) {
        for (int nb : {1, 5}) {
            test_cases.emplace_back(new test_flash_attn_ext(h, h, 4, {2, 1}, 128, nb));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext_q8_signed_values());

    // asymmetric head_dim (hsk != hsv) with one or both sides not 64-aligned
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 72, 4, {1, 1}, 256, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, true, true, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 17, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));
    test_cases.emplace_back(new test_flash_attn_ext(65, 67, 4, {1, 1}, 113, 75, false, false, 0, 1.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 3));

    // mixed quant and Q1_0 test cases
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 256, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 96, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 128, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 64, 4, {1, 1}, 64, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {1, 1}, 128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {1, 1}, 256, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 128, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0));
    // prefill over a quantized cache in the cache layout, long enough that coopmat2 converts it to f16 first
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));

    for (int hs : {32, 64, 96, 128, 192, 256, 512}) {
        for (ggml_type type_K : {GGML_TYPE_F16, GGML_TYPE_F8_E4M3}) {
            test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, type_K, GGML_TYPE_F8_E4M3));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext( 96,  64, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(128,  96, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, {1, 1}, 256, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));

    // bidirectional (unmasked) square self-attention (n_q == n_kv > 1, mask == nullptr)
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1}, 64, 64, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // q8_0 KV cases: decode and prompt batches, KV pad, permuted KV, feature flags, and long context
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 2},  1025,   1, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1025,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 16384,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // Dense Q8 KV pre-dequantization: both query thresholds and a partial final tile.
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 4096, 1024, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8192,  512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {8, 1}, 8193,  513, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // Grouped decode uses Q's head stride, which is not eight-element aligned here.
    for (int nb : {1, 3}) {
        for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {2, 1}, 512, nb, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false, false, 0, 4));
        }
    }

    // q4_0 and q8_0 KV in the tile kernel: 256 at 32 Q columns per block (nbatch_K 64), and large heads under the 64 column cap
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 8, 1}, 512, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, { 8, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, { 4, 1}, 512, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, true));

    // MLA shape: the V cache is a sub-view of the K cache, with quantized KV
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  113,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1},  129,  75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // Quantized and asymmetric KV tiled prefill (nb >= 64)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, true,  8, 30, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1},  113,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F16,  GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 128, 2, {4, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q1_0, GGML_TYPE_Q1_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_Q2_0, GGML_TYPE_Q2_0));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {1, 1},  129,  75, true, false, 0,  0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 1024,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {8, 1}, 4096,  24, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false));

    // Sparse mask hint: supported decode/prefill layouts and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 2}, 4096, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  768));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 2}, 4096, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   768));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2304));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // flash attention over a list of K/V rows per slice (unified KV cache)
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F16, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 8, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(96, 2, 1, 1000, 512, 256, 2, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256, 256, 2, GGML_TYPE_F8_E4M3));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 257, 3, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(64, 2, 1, 1000, 257, 256, 2, GGML_TYPE_F8_E4M3, true, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 2, 1000, 256, 64, 2, GGML_TYPE_F8_E4M3));
    for (int64_t nb : {1, 3, 8, 64, 512}) {
        for (int64_t n_slices : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 8, 4, 4096, 512,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 1000, 256,  nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q5_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_1));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_IQ4_NL));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 4096, 1280, nb, n_slices));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(512, 2, 8, 4096, 1024, nb, n_slices, GGML_TYPE_Q8_0));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 8, 2, 8192, 1280, nb, n_slices, GGML_TYPE_Q8_0));
        }
    }
    // 8-row lists shorter than the cache but long enough for the mask opt
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 1, 8192, 4608, 8, 4, GGML_TYPE_Q8_0));
    // later queries need K/V blocks that the first ones mask out
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(40, 2, 2, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8192, 4608, 8, 4, GGML_TYPE_F16, false, false, true));
    // decode: one token per slice, non-f16 K/V take the vec kernel
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t n_slices : {1, 3, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 8192, 2304, 1, n_slices, type_KV));
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(128, 4, 4, 5000, 512, 2, n_slices, type_KV));
        }
    }
    // QSA prefill: a few tokens per slice over their group's cells
    for (ggml_type type_KV : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {2, 7, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 12, 32768, nb*2304, nb, 4, type_KV));
        }
    }
    // many lists over a short quantized cache (f16 copy of the whole cache)
    for (ggml_type type_KV : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (int64_t nb : {1, 8}) {
            test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 3000, 2304, nb, 16, type_KV));
        }
    }

    // flash attention with an indexed bias (Inkling 2 relative-position bias)
    for (bool kv_rows : {false, true}) {
        for (int64_t nb : {1, 7, 65}) {
            for (int64_t n_stream : {1, 2}) {
                test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, n_stream, 17, kv_rows));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 3, 768,  7, 2,   17, kv_rows, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 512, 65, 1, 1025, kv_rows));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, GGML_TYPE_F8_E4M3));
        for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 1, 1, 17, kv_rows, true, type));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, 7, 2, 17, kv_rows, true, type));
        }
        // q4_0 KV with a partial last KV tile (700 is not a multiple of nbatch_fa 64)
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, 7, 2, 17, kv_rows, true, GGML_TYPE_Q4_0));
        for (int64_t nb : {1, 7}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 700, nb, 2, 17, kv_rows));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, true,  GGML_TYPE_F16, 10.0f));
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, kv_rows, false, GGML_TYPE_F16, 0.0f, true));
        }
    }
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0}) {
        for (int64_t nb : {1, 4, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 2048, nb, 2, 33, false, true, type, 0.0f, false, true));
        }
    }
    for (int64_t nb : {1, 4}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 4096, nb, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, false, 512));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(256, 2, 3, 768, 65, 2, 17));
    for (int64_t hs : {128, 256}) {
        for (int64_t nb : {1, 7, 65}) {
            test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(hs, 2, 3, 1000, nb, 2, 17));
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 8, 3, 1100, 256, 2, 33, false, true, GGML_TYPE_F16, 0.0f, false, true));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1100,   7, 2, 33, false, true, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(72, 2, 3, 545, 65, 1, 17, false, true, GGML_TYPE_F16, 10.0f, true));
    // the CUDA mma kernel is used from 64 queries on NVIDIA and from 9 or 17 queries on AMD, an even GQA ratio must not group the Q heads
    for (int64_t nb : {12, 20, 64}) {
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 4, 768, nb, 2, 17));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed( 64, 2, 2, 768, nb, 2, 17, false, false));
        test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 768, nb, 2, 17, false, true, GGML_TYPE_F16, 10.0f));
    }
    test_cases.emplace_back(new test_flash_attn_ext_bias_indexed(128, 2, 3, 1000, 65, 2, 17, false, true, GGML_TYPE_F16, 10.0f, true));

    // Head and KV tails in non-causal vision attention.
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 64, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 4, {1, 1}, 65, 65, false, false));
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 4, {1, 1}, 65, 65, false, false));

    // Sliding windows without the sparse hint: circular cache slots, empty splits, and partial blocks.
    for (int64_t gqa : {1, 6}) {
        for (int64_t nb : {1, 4}) {
            for (int64_t shift : {0, 129}) {
                test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, nb, 512, shift));
            }
        }
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,  512, 29));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2573, 4,    1));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 1,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,    0));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4, 2560));
        test_cases.emplace_back(new test_flash_attn_ext_swa(2, gqa, 2560, 4,  512, 129, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext_swa(2, 6, 2048, 8, 512, 129));

    // sparse mask with large batch size
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // sparse attn (qwen4 shape - gqa 12)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {12, 2}, 8192, 67, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // sparse mask + quantized cache
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 4096, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096,  1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, true,  512));

    // Qwen QSA: 256/256, gqa 12, budget 2048.
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // quantized cache, deep enough to take the sparse path
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
    // single head with quantized K (MMQ on Vulkan)
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 512));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 1, 1}, 8192, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, {0, 1, 2, 3}, true, false, 512));
    // KV not a multiple of the compaction workgroup size.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, { 8, 1}, 5003, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));

    // Long-context sparse attention selection: sparse tiles and dense fallbacks.
    test_cases.emplace_back(new test_flash_attn_ext( 72,  72, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext( 80,  80, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 2, {32, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, { 2, 1}, 32768, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {64, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, {16, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {32, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  256));

    // GCN sparse attention with independent masks for multiple query tokens.
    for (int64_t nq : {2, 4, 8, 9, 16}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 16384, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    }
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 8192,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {12, 1}, 32768,  8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 2}, 16384,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));

    // Sparse gather: native block sizes, padded slots, and head/batch strides.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, type, type, {0, 1, 2, 3}, true, false, 257));
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F32, {0, 1, 2, 3}, true, false, 257));
    test_cases.emplace_back(new test_flash_attn_ext(128, 96, 2, {8, 2}, 5003, 3, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 257));

    // more V-is-sub-view-of-K cases: other head shapes, and full views with equal head sizes
    test_cases.emplace_back(new test_flash_attn_ext(320, 256, 1, {32, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, {8, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1},  512, 8, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(64,  64,  4, {1, 1},  512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, true));

    // large-KV F16 cases (Qwen3.6-27B geometry and a llama-class control): the upstream matrix
    // stops at kv=1024, blind to long-context FA bugs (e.g. the oneDNN SDPA ordering race on BMG).
    for (int64_t kv : { 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 512, true, false, 0, 0,
                                                        GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // one mask shared by every Q sequence
    for (int64_t nb : { 1, 32 }) {
        test_cases.emplace_back(new test_flash_attn_ext_mask_shared(128, 128, 4, {1, 4}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    // mask broadcast over Q heads and batches
    for (bool sinks : { false, true }) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            test_cases.emplace_back(new test_flash_attn_ext_mask_bcast(128, 128, 4, {8, 4}, 1024, 32, true, sinks, 0, 0, GGML_PREC_F32, type, type));
        }
    }

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},   512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1},  4096,  16, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {4, 1},  4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // GQA with 2-8 query tokens (speculative decoding verify); Vulkan puts several tokens in one GQA row tile
    for (int nr2 : { 2, 3, 4, 5, 8 }) {
        for (int nb : { 5, 8 }) {
            test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {nr2, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        }
    }
    // folded tiles without a mask, with ALiBi, with sinks
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 4, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {3, 1}, 4096, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // many KV heads: split_k is 0 or 1 on small GPUs, so folded rows take the direct store
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 80, {4, 1}, 512, 8, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // Folded CM2 rows: large GQA groups, padded masks, permuted Q, and padded head dimensions.
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {16, 1}, 4096, 5, true, true, 8.0f, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 64, {16, 1}, 512, 5, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(72, 64, 4, {3, 1}, 113, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 2}, 4096, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 4096, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, { 3, 1},  512,  32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // GQA with more query tokens than tile rows still uses split_k; one KV head so devices with few cores split too
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 1024, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // dense-allocated (non-view) quant K/V at batch >= 64, in cache and native layouts
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    // q8_0 K/V prefill on the dequant scratch: head sizes, gqa, unaligned kv and query tails, sinks
    for (int hs : { 64, 128, 256 }) {
        for (int nr2 : { 1, 4 }) {
            for (int kv : { 512, 1057 }) {
                for (int nb : { 64, 300 }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 128, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 2, {8, 1}, 1024, 64, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    // quantized K/V decode: gqa above 16 and 32, batch 8, unaligned kv tail with gqa, mixed K/V types, sinks
    for (int hs : { 128, 256 }) {
        for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0 }) {
            for (int nr2 : { 4, 24, 48 }) {
                for (int nb : { 1, 8 }) {
                    for (int kv : { 300, 1057 }) {
                        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, t, t, {0, 2, 1, 3}));
                    }
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_F16, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 300, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 1057, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}));

    // dense quant K/V at batch >= 64 for the remaining dequant+transpose types: prefill, the model-shaped 256/256 shape, and mixed pairs with different block layouts
    for (ggml_type type_KV : {GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL}) {
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 1024, 512, true, false, 0, 0, GGML_PREC_F32, type_KV, type_KV, {0, 2, 1, 3}, false));
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));

    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 8, {4, 1}, 512, 256, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 512, 288, true, false, 0, 30.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, 1024, 320, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {8, 1}, 512, 259, true, false, 8.0f, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, false));

    // FLASH_ATTN_EXT MMA: non-pow2 head size and MLA K/V view.
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 8, {8, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT decode with more q heads per kv head than one workgroup's rows (MLA with 128 heads; large GQA)
    for (int kv : { 113, 512, 4096 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {64, 1}, kv, 2, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {48, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 1, {64, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {40, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    }

    test_cases.emplace_back(new test_flash_attn_ext(576, 64, 1, {32, 1}, 1024, 1, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, false));

    // FLASH_ATTN_EXT MMA, swizzled K/V tiles, power-of-two stride: nbatch_K2 = 32, 64, 128, 256.
    test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, 4096,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, 4096,  8, true,  true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {2, 1}, 1024, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, {2, 1}, 1024,  4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    // BF16 K/V for the other head sizes of the Metal tensor API kernel
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {12, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(192, 128, 4, { 8, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 4, { 4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, true));

    // FLASH_ATTN_EXT: per-head mask (mask->ne[2] > 1) with sinks
    for (int hs : {64, 80, 128, 256}) {
        for (int nq : {1, 3, 35}) {
            for (int mh : {2, 8}) {
                for (ggml_type tv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 2, {4, 2}, 512, nq, true, true, 0, 0, GGML_PREC_F32,
                        GGML_TYPE_F16, tv, {0, 2, 1, 3}, true, false, 0, 0, mh));
                }
            }
        }
    }
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 1, {4, 1}, 512, 1024, true, true, 0, 0, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 1, {4, 1}, 512, 3, true, true, 8, 10, GGML_PREC_F32,
        GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 0, 0, 4));

    // FLASH_ATTN_EXT: large logits
    test_cases.emplace_back(new test_flash_attn_ext_large_logits( 64,  64, 16, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  8, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 10.0f, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(256, 256,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext_large_logits(128, 128,  4, {4, 1}, 1024, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));

    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {30000, 1, 1, 1}));
    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {   10, 5, 1, 1}, true));
    test_cases.emplace_back(new test_cross_entropy_loss     (GGML_TYPE_F32, {30000, 2, 1, 1}, true));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {   10, 5, 4, 3}));
    test_cases.emplace_back(new test_cross_entropy_loss_back(GGML_TYPE_F32, {30000, 1, 1, 1}));

    test_cases.emplace_back(new test_opt_step_adamw(GGML_TYPE_F32, {10, 5, 4, 3}));
    test_cases.emplace_back(new test_opt_step_sgd(GGML_TYPE_F32, {10, 5, 4, 3}));

    for (bool with_bias : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
            false, 1, 1, false, with_bias, false, true, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 32, 256,
        false, 1, 1, false, false, false, true, {2, 1}));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3, GGML_GLU_OP_SWIGLU, 16, 31, 257,
        false, 1, 1, false, false, false, true, {1, 1}));
    // BF16 mat-vec with short rows and a fused bias (CUDA: one warp per row)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16, GGML_GLU_OP_SWIGLU, 1, 1003, 256,
        false, 1, 1, false, true, false, false, {1, 1}));

    for (ggml_type type : base_types) {
        for (bool with_gate : {false, true}) {
            for (bool use_id : {false, true}) {
                for (bool b : {false, true}) {
                    if (!use_id && b) {
                        continue;
                    }
                    for (bool with_bias : {false, true}) {
                        if (!with_gate && !with_bias) {
                            continue;
                        }
                        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_CLAMP}) {
                            if (!with_bias && glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                                continue;
                            }
                            if (!with_gate && glu_op != GGML_GLU_OP_SWIGLU) {
                                continue;
                            }
                            for (bool with_lane_scale : {false, true}) {
                                if (with_lane_scale && !ggml_needs_scale(type)) {
                                    continue;
                                }
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale));
                                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, 1, 32, 256,
                                    use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                // multi-token batches (spec decoding)
                                for (int64_t m_batch : { 2, 4, 8 }) {
                                    test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                        use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}));
                                }
                                // the lane scale does a GET_ROWS on the ids, which does not accept -1
                                if (use_id && !with_lane_scale) {
                                    for (int64_t m_batch : { 1, 8 }) {
                                        test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 32, 256,
                                            use_id, 16, 8, b, with_bias, with_gate, with_lane_scale, {1, 1}, true));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // single-column gate fusion with K around the CUDA small-K limit, n is not a multiple of the rows per block
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        for (int64_t k : {1792, 2048, 2304}) {
            test_cases.emplace_back(new test_mul_mat_fusion(type, GGML_GLU_OP_SWIGLU, 1, 30, k,
                false, 1, 1, false, false, true, false, {1, 1}));
        }
    }

    for (bool b : {false, true}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ2_S, GGML_GLU_OP_SWIGLU_CLAMP, 1, 32, 256,
            true, 16, 8, b, false, true, false));
    }

    // Gate and up on the SYCL XMX kernels: rows long enough for 2D block loads, a last tile of 8 rows, and
    // columns on both sides of the 8 and 16 column tiles
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                           GGML_TYPE_Q8_0}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            for (int64_t m_batch : {1, 2, 3, 5, 8, 9, 16, 17}) {
                test_cases.emplace_back(new test_mul_mat_fusion(type, glu_op, m_batch, 1000, 1024,
                    false, 16, 8, false, false, true, false, { 1, 1 }));
            }
        }
    }

    for (int64_t k : {96, 896, 1024, 2880}) {
        for (ggml_glu_op glu_op : {GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU}) {
            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0, glu_op, 1, 32, k,
                false, 16, 8, false, false, true, false, {1, 1}));
        }
    }

    // Fused row-pair coverage: minimum rows, an even pair, and an odd tail.
    // TODO: the max_nmse_err() for these cases is not estimated correctly causing sporadic false failures.
    //for (ggml_glu_op glu_op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU }) {
    //    for (int64_t m_batch : { 2, 3, 4 }) {
    //        for (int64_t rows : { 1, 2, 3 }) {
    //            test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, glu_op, m_batch, rows, 256,
    //                false, 16, 8, false, false, true, false, { 1, 1 }));
    //        }
    //    }
    //}

    // Both sides of the same row-count boundary as above, on the fused path.
    for (int64_t rows : {6271, 6272, 6273}) {
        test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K, GGML_GLU_OP_SWIGLU, 2, rows, 256,
            false, 16, 8, false, false, true, false, { 1, 1 }));
    }

    // Fused gate/up + GLU on the MMQ path, only used if its tiling is efficient: ~1280 tiles per case, one case per type and GLU op.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17, 81920, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q5_K,   GGML_GLU_OP_GEGLU,        150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q6_K,   GGML_GLU_OP_SWIGLU_OAI,   150, 40960, 256, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU_CLAMP, 150,  6912, 256, false, 1, 1, false, false, true, false, { 2, 3 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_IQ4_XS, GGML_GLU_OP_SWIGLU,       150, 40960, 512, false, 1, 1, false, false, true, false, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912, 256, false, 1, 1, false, false, true, true,  { 2, 3 }));
    // NVFP4 weight scale without gate/up: MMQ applies it in the write-back, the trailing bias add stays a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // Same pattern with broadcast input, 4 of 16 experts used, 8-bit activations (W4A8), and Q4_K, which keeps the scale as a separate node
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, true,  false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 4, false, false, false, true));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    150,  2560, 256, true, 16, 8, false, false, false, true));
    // Few columns (more than few-row MMQ takes) and tiles with a long K: split-K through the stream-k fixup, the scale is applied to the partial sums
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU,    32,    64, 2048, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, false, 1, 1, false, false, false, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false, false, false, true));
    // The same with experts (~1280 tiles each): 17 tokens with broadcast input (one MMA tile per warp), 2048 tokens without (two, several column tiles per expert).
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q8_0,   GGML_GLU_OP_SWIGLU,      2048,   128, 256, true, 40, 8, false));
    // with skipped slots
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true, false, true, false, { 4, 2 }, true));
    // NVFP4 with experts, without and with per-expert weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,        17,  5120, 256, true, 16, 8, true,  false, true, true));
    // NVFP4 with 8-bit activations requested (W4A16 checkpoints), without and with weight scales.
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150, 40960, 256, false, 1, 1, false, false, true, true, { 1, 1 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 150,  2560, 256, true, 16, 8, false, false, true, true));
    // K = 2048: few-row MMQ, where enabled, takes the gate and up matmuls instead of the fused MMQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         9,   128, 2048, false, 1, 1, false, false, true, false, { 1, 1 }));
    // on DGX Spark also the expert gate and up matmuls at 8 tokens, instead of the fused MMVQ path
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         8,   128, 2048, true, 16, 4, true));
    // NVFP4 gate and up with weight scales at 8-24 tokens: few-row MMQ, where enabled, takes each matmul with its weight scale
    for (int64_t m : {8, 13, 24}) {
        test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a8    (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
        test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, m, 1000, 4096, false, 1, 1, false, false, true, true, { 1, 1 }));
    }
    test_cases.emplace_back(new test_mul_mat_fusion         (GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    test_cases.emplace_back(new test_mul_mat_fusion_w4a4_req(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 64, 4096, false, 1, 1, false, false, true, true, { 3, 2 }));
    // 8-bit src1 with 32-row tiles and the weight scale
    test_cases.emplace_back(new test_mul_mat_fusion_w4a8(GGML_TYPE_NVFP4, GGML_GLU_OP_SWIGLU, 13, 6170, 4096, false, 1, 1, false, false, false, true, { 1, 1 }));
    // BF16 input to MUL_MAT_ID: fused gate/up + GLU on MMVF (BF16 experts with more than 512 rows) and on MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,  1024,  256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,        17,  5120,  256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16));
    // BF16 input: fused gate/up + GLU on MMVQ, MMVF and MMQ (NVFP4 with weight scales), and the NVFP4 weight scale on MMQ
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,   GGML_GLU_OP_SWIGLU,         1,    32,  256, false, 1, 1, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  6912,  256, false, 1, 1, false, false, true, true,  { 2, 3 }, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,  GGML_GLU_OP_SWIGLU,       150,  2560,  256, false, 1, 1, false, false, false, true, { 1, 1 }, false, GGML_TYPE_BF16));
    // BF16 result: fused gate/up + GLU on MMVQ (with bias), MMVF and MMQ (NVFP4 with weight scales); NVFP4 weight scale applied by MMVQ and MMQ, FP8 one by cuBLASLt
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, true,  true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1,   32, 256, false, 1, 1, false, false, true,  false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 6912, 256, false, 1, 1, false, false, true,  true,  { 2, 3 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU,   1, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_NVFP4,    GGML_GLU_OP_SWIGLU, 150, 2560, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_F8_E4M3,  GGML_GLU_OP_SWIGLU,  16,  256, 256, false, 1, 1, false, false, false, true,  { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result of MUL_MAT_ID: fused gate/up + GLU on MMVQ, MMVF (BF16 experts) and MMQ (broadcast input)
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,   1,  256, 256, true, 16, 8, true,  false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_BF16,     GGML_GLU_OP_SWIGLU,   1, 1024, 256, true, 16, 8, false, false, true, false, { 1, 1 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_fusion(GGML_TYPE_Q4_K,     GGML_GLU_OP_SWIGLU,  17, 5120, 256, true, 16, 8, true,  false, true, false, { 4, 2 }, false, GGML_TYPE_BF16, GGML_TYPE_BF16));
    // BF16 result plus an F32 residual and plus another BF16 result (both fused into MMVQ/MMVF)
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_MM,  GGML_TYPE_BF16));
    // BF16 result plus a BF16 residual, fused into MMVQ/MMVF. An F32 result plus a BF16 residual is not fused.
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_BF16, 1000, 1, 1024, MUL_MAT_ADD_MM_RES, GGML_TYPE_BF16, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_mul_mat_add(GGML_TYPE_Q4_0, 1000, 1, 1024, MUL_MAT_ADD_RES_MM, GGML_TYPE_F32,  GGML_TYPE_BF16));
    // BF16 results of the routed and the shared expert, fused into one MMVQ launch
    test_cases.emplace_back(new test_mul_mat_id_shared(GGML_TYPE_Q4_K, 1, false, GGML_TYPE_BF16));

    for (int64_t n_tok : {1, 4, 16}) {
        test_cases.emplace_back(new test_moe_router_prec_f32(128, 64, n_tok, 8));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q4_0, 128, 256, n_tok));
        test_cases.emplace_back(new test_ffn_residual_fusion(GGML_TYPE_Q8_0, 128, 256, n_tok));
    }

    for (auto gate : {GATING_FUNC_SOFTMAX, GATING_FUNC_SIGMOID, GATING_FUNC_SOFTMAX_WEIGHT, GATING_FUNC_SQRT_SOFTPLUS}) {
        for (bool with_norm : {false, true}) {
            for (bool bias_probs : {false, true}) {
                for (float scale_w : {0.0f, 2.0f}) {
                    test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({31, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({40, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({71, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({129, 1, 1, 1}, 128, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({160, 4, 1, 1}, 160, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4
                    test_cases.emplace_back(new test_topk_moe({288, 22, 1, 1}, 8, with_norm, bias_probs, gate, scale_w)); // Used by StepFun 3.7
                    test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, with_norm, bias_probs, gate, scale_w)); // Used by DeepSeek-V4.1
                    test_cases.emplace_back(new test_topk_moe({384,  8, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({384, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w));
                    // rows at and just past the limit where one block still covers all rows
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 4, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 8, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));
                    test_cases.emplace_back(new test_topk_moe({32, 9, 1, 1}, 8, with_norm, bias_probs, gate, scale_w));

                    // grouped experts
                    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 16));
                    test_cases.emplace_back(new test_topk_moe({256, 22, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 32));
                    test_cases.emplace_back(new test_topk_moe({256, 7, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 8)); // DeepSeek V3
                    test_cases.emplace_back(new test_topk_moe({128, 5, 1, 1}, 6, with_norm, bias_probs, gate, scale_w, 8));
                    test_cases.emplace_back(new test_topk_moe({512, 3, 1, 1}, 8, with_norm, bias_probs, gate, scale_w, 4));
                }
            }
        }
    }

    // the sum is adjusted with an additive bias instead of a lower clamp (DeepSeek-V4.1)
    for (bool bias_probs : {false, true}) {
        for (float scale_w : {0.0f, 2.0f}) {
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SOFTMAX, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, true));
            test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, bias_probs, GATING_FUNC_SQRT_SOFTPLUS, scale_w, 1, true));
        }
    }

    // sigmoid scoring always ranks a selection bias (GLM, DeepSeek-V2/V3.2)
    for (float scale_w : {0.0f, 2.0f}) {
        test_cases.emplace_back(new test_topk_moe({8, 22, 1, 1}, 4, true, true, GATING_FUNC_SIGMOID, scale_w, 1, true));
        test_cases.emplace_back(new test_topk_moe({384,  1, 1, 1}, 6, true, true, GATING_FUNC_SIGMOID, scale_w, 1, true));
    }

    test_cases.emplace_back(new test_topk_moe({384, 1, 1, 1}, 6, true, true, GATING_FUNC_SQRT_SOFTPLUS, 1.5f, 1, true)); // DeepSeek-V4.1
    test_cases.emplace_back(new test_topk_moe({128, 1, 1, 1}, 8, true, true, GATING_FUNC_SIGMOID, 8.0f, 1, true)); // Inkling 2 Mini

    // Cover the supported boundaries, common k = 8 shapes, interleaved views and adds, and k = 16 fallback.
    test_cases.emplace_back(new test_moe_reduce(63,  2, 17));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true));
    test_cases.emplace_back(new test_moe_reduce(63,   12, 33, true,  true, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 15, 40, false, true));
    test_cases.emplace_back(new test_moe_reduce(2048, 16, 32, false, true));
    // BF16 experts (a BF16 MUL_MAT_ID result), with and without the expert scale
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, false, false, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_moe_reduce(2048, 8, 128, false, true,  false, GGML_TYPE_BF16));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    // BF16 q, k, v: one token at a time and the chunked kernel (both with a strided v), KDA, replay (KDA too) with both
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 65, 1, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, false, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, true, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 65, 1, 2, false, 4, false, GGML_TYPE_BF16));
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  4, 1, 1, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  2, 3, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 1, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 2, 3, false, 8, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  1, 2, 2, false, 3, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  3, 2, 1, true,  4, keep));
    }
    // Prefill sized to exercise chunked kernels that support replay.
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   65, 1, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  257, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  513, 2, 2, false, 8, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 2048, 1, 3, false, 4, false));
    // RDNA3 needs at least 4096 tokens for the chunked kernel.
    test_cases.emplace_back(new test_gated_delta_net_replay( 4, 128, 4097, 2, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));

    // KDA at D=128: decode, prefill, tails, strides, and snapshots.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128,   1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 2, 2, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 1, 1, false, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, true,  true, true, true));

    // MMA-eligible GDN shapes: whole heads, value slices, tails, and the HIP prefill threshold.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 3, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   64, 1, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  257, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 2));
    // Keep the WebGPU dispatch below 65535 workgroups (32 per token for this shape).
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2047, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4097, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 2, 2));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 257, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 129, 1, 1, false, false, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4095, 1, 2));

    // Correlated keys, high beta, and weak decay stress the chunked triangular solve.
    for (int64_t n_tokens : {64, 65, 257}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1, 1, false, false, true));
    }

    // Odd V strides require element loads instead of aligned matrix loads.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 65, 1, 1, false, false, false, true));

    // Q and K can have different strides in both scalar and chunked paths.
    for (int64_t n_tokens : {4, 65}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, false, true));
    }
    // mild decay keeps the state alive across the sequence; qwen35 prefill layout
    for (int64_t n : { 5, 300, 2048 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3, false, false, false, false, false, false, /*g_min=*/-0.05f));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 300, 2, 2, true,  false, false, false, false, false, /*g_min=*/-0.05f));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4,  64, 200, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
    // a backend may pick its kernel by head count: few and many heads, per head size, plain and KDA
    for (int64_t s : { 16, 32, 64, 128 }) {
        for (int64_t h : { 4 * 128 / s, 64 * 128 / s }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, true,  false, false, false, false, /*g_min=*/-0.05f));
        }
    }

    // conv state + store + ssm_conv + silu fusion; with 40 tokens it is not fused
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024,  1, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(1024,  4, 1, true, keep));
        test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, true, keep));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 4, 1, true, true));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 32, 2, true, false));
    test_cases.emplace_back(new test_ssm_conv_state(1024, 40, 1, true, false));
    for (int64_t Ts : { 1, 2, 8, 32, 40 }) {
        test_cases.emplace_back(new test_ssm_conv_state(1024, Ts, 1, false, false));
    }
    test_cases.emplace_back(new test_ssm_conv_state(10240, 1, 1, false, false));
    test_cases.emplace_back(new test_ssm_conv_state(256,   3, 5, false, false));

    // gdn + its inputs + the stores fusion; with replay and 5 tokens, or without it and 65 tokens, it is not fused
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  4, 1, true,  true,  false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  2, 3, true,  true,  true));
    test_cases.emplace_back(new test_gdn_prologue(4,  1,  3, 2, true,  false, true));
    test_cases.emplace_back(new test_gdn_prologue(2,  2,  5, 1, true,  false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  1, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(16, 3,  8, 1, false, false, false));
    test_cases.emplace_back(new test_gdn_prologue(4,  3,  3, 2, false, false, true));
    test_cases.emplace_back(new test_gdn_prologue(16, 3, 65, 1, false, false, false));
    // BF16 q, k, v: the prologue is not fused, the stores are
    test_cases.emplace_back(new test_gdn_prologue(16, 2,  4, 1, true,  true,  false, GGML_TYPE_BF16));

    // gdn + cache cpy fusion
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   2, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 8, 32,   4, 2));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 128, 64,   4, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 32,   8, 1));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,   1, 1, false, 4));
    test_cases.emplace_back(new test_gated_delta_net_cache_fusion(GGML_TYPE_F32, 4, 64,  64, 1, false, 4));

#if 0
    // these tests are disabled to save execution time, sbut they can be handy for debugging
    test_cases.emplace_back(new test_llama(2, true));
    test_cases.emplace_back(new test_llama(1));
    test_cases.emplace_back(new test_llama(2));
    test_cases.emplace_back(new test_falcon(1));
    test_cases.emplace_back(new test_falcon(2));
#endif

    // lightning_indexer
    for (int kv : { 256 }) {
        for (int bs : { 1, 512 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (auto [ns, nm] : { std::pair{1, 1}, std::pair{4, 4}, std::pair{4, 1} }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, nm, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 1, 7, 8, 63, 64, 65 }) {
        for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0}) {
            test_cases.emplace_back(new test_lightning_indexer(128, 64, kv, 32, 4, 1, type_K));
        }
    }

    // Token and key tails of the vector (batch < 8) and XMX indexer kernels; 129 tokens span two work-groups.
    for (int kv : { 255, 4097 }) {
        for (int bs : { 1, 7, 8, 33, 129 }) {
            for (int ns : { 1, 2 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, ns, ns, GGML_TYPE_F32));
            }
        }
    }
    for (ggml_type type_K : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 1000, 33, 2, 1, type_K));
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 4097, 33, 1, 1, type_K));
    }

    // Aligned strided views use the fast kernels; unaligned views use the fallback.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 1, 2, 1, GGML_TYPE_F32, 16));
    for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, type_K, 16));
    }
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 65, 33, 2, 1, GGML_TYPE_F32, 1));

    return test_cases;
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

// Test cases for performance evaluation: should be representative of real-world use cases
static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    test_cases.emplace_back(new test_timestep_embedding());
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {32769, 1, 1, 1}, 4096, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 1, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 2, 10000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 7, 1000));
    test_cases.emplace_back(new test_timestep_embedding(GGML_TYPE_F32, {65, 1, 1, 1}, 256, 10000));
    for (float n : {128.0f, 4096.0f, 32768.0f, 1048576.0f}) {
        test_cases.emplace_back(new test_arange(GGML_TYPE_F32, 0.0f, n, 1.0f));
    }

    test_cases.emplace_back(new test_roll(4, 0, 0, 0, false, {42, 512, 1, 1}));
    test_cases.emplace_back(new test_roll(4, 0, 0, 0, false, {380, 512, 1, 1}));

    // embedding lookups: one token (decode) and one batch of 2048 tokens (prefill)
    for (int r : {16, 32768}) {
        test_cases.emplace_back(new test_get_rows(GGML_TYPE_F8_E4M3, 160, 2000000, r, 1, 1, false)); // Qwen4-Exp n-gram table, 16 rows per token
    }
    for (int r : {1, 2048}) {
        test_cases.emplace_back(new test_get_rows(GGML_TYPE_F16, 2560, 65536, r, 1, 1, false));
    }

    // Qwen3.8 27B: PAD of the decode row and of a batch
    for (int n : {1, 4, 512}) {
        test_cases.emplace_back(new test_pad(GGML_TYPE_F32, { 5120, n, 1, 1 }, 3, 0, false));
    }

    // LoRA at prefill: B is [rank, n_out], so K = rank
    for (int64_t k : {16, 32, 48, 64}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 2048, 512, k, {1, 1}, {1, 1}));
    }

    // DSV4_HC_PRE: n_tokens 1 is decode, 128 and 512 are prompt batches
    for (int64_t n_tokens : {1, 128, 512}) {
        test_cases.emplace_back(new test_dsv4_hc_pre(4096, 4, n_tokens));       // DeepSeek-V4-Flash
        test_cases.emplace_back(new test_dsv4_hc_pre(4096, 4, n_tokens, true)); // synthetic, no gated model uses this width
        test_cases.emplace_back(new test_dsv4_hc_pre(2560, 4, n_tokens, true)); // Qwen4-Exp (Qwen3.8-Flash-Next)
    }

    // DSV4_HC_POST: n_tokens 1 is decode, 128 and 512 are prompt batches
    for (int64_t n_tokens : {1, 128, 512}) {
        test_cases.emplace_back(new test_dsv4_hc_post(4096, n_tokens));             // DeepSeek-V4-Flash
        test_cases.emplace_back(new test_dsv4_hc_post(7168, n_tokens));             // DeepSeek-V4-Pro
        test_cases.emplace_back(new test_dsv4_hc_post(2560, n_tokens, true, true)); // Qwen4-Exp, with the post gate chain
        test_cases.emplace_back(new test_dsv4_hc_post(2048, n_tokens, true, true, false)); // Qwen4-35B-A3B, sigmoid -> scale gate chain
        test_cases.emplace_back(new test_dsv4_hc_post(2560, n_tokens, true));       // synthetic, Qwen4-Exp kernel without the gate chain
    }

    // Qwen3.8-Flash-Next pooled indexer prefill.
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F32));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_lightning_indexer(128, 4, 1088, 1024, 1, 1, GGML_TYPE_F8_E4M3));
    // SWIGLU at a 27B-class FFN width, fused [gate|up] vs split operands
    // note: same bytes either way, so a backend that indexes them differently shows it here
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (int64_t n_tokens : {512, 2048}) {
            test_cases.emplace_back(new test_glu(GGML_GLU_OP_SWIGLU, type, { 2*17408, n_tokens, 1, 1 }, 0, false));
            test_cases.emplace_back(new test_glu_split(GGML_GLU_OP_SWIGLU, type, { 17408, n_tokens, 1, 1 }, 0));
        }
    }

    // GDN conv_input shapes
    for (int64_t channels : {8192, 10240}) {
        for (int64_t n_tokens : {512, 2048, 4096}) {
            test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, channels, 1, 1}, n_tokens, 0, 16));
        }
    }

    // small-ne0 non-contiguous shapes
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 8192, 4, 1}, 1, 0, 1));
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {3, 8192, 1, 1}, 61, 0, 16));

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int64_t ne0 : { 64, 1024, 4096, 16384 }) {
            test_cases.emplace_back(new test_concat(type, {ne0, 8, 256, 1}, 256, 2, 0));
        }
        test_cases.emplace_back(new test_concat(type, {2050, 8, 256, 1}, 256, 2, 0));
        test_cases.emplace_back(new test_concat(type, {1024, 8, 2048, 1}, 2048, 2, 0));

        for (int64_t ne0 : { 64, 1024, 4096, 16384 }) {
            test_cases.emplace_back(new test_concat(type, {ne0, 8, 256, 1}, 256, 0, 0));
        }
        test_cases.emplace_back(new test_concat(type, {2050, 8, 256, 1}, 255, 0, 0));
    }

    for (int64_t ne3 : { 1, 128, 1024 }) {
        test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {32, 18, 2, ne3}, 5, 2, 0));
    }
    test_cases.emplace_back(new test_concat(GGML_TYPE_F32, {64, 36, 2, 128}, 5, 2, 0));
    test_cases.emplace_back(new test_concat(GGML_TYPE_Q8_0, {512, 1, 2, 1024}, 5, 2, 0));

    // CONT of a 0<->2 permute at DeepSeek-V4 lightning-indexer shapes:
    // indexer_kq is [n_kv, n_tokens, n_head=64] and gets ggml_cont(ggml_permute(.., 2,1,0,3)).
    for (int64_t n_kv : { 1024, 1280, 2048, 2304 }) {
        test_cases.emplace_back(new test_cont(
            GGML_TYPE_F32, {n_kv, 64, 64, 1}, false, {2, 1, 0, 3}));
    }
    for (int64_t n_kv : { 2048, 2304 }) {
        test_cases.emplace_back(new test_cont(
            GGML_TYPE_F32, {n_kv, 512, 64, 1}, false, {2, 1, 0, 3}));
    }

    // POOL_2D max over MiniMax-M3 indexer block scores:
    // sc is [n_ps, n_head=4, n_tokens] and gets ggml_pool_2d(.., MAX, blk=128, 1, blk=128, 1, 0, 0).
    for (int64_t n_ps : { 8192, 32768 }) {
        for (int64_t n_tokens : { 1, 512 }) {
            test_cases.emplace_back(new test_pool2d(
                GGML_OP_POOL_MAX, GGML_TYPE_F32, {n_ps, 4, n_tokens, 1}, 128, 1, 128, 1, 0, 0));
        }
    }

    // RMS_NORM and fused variants at decode and prefill shapes
    for (int64_t n_tokens : {1, 512}) {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
            test_cases.emplace_back(new test_rms_norm(type, {4096, n_tokens, 1, 1}));
            test_cases.emplace_back(new test_rms_norm(type, {128, 32*n_tokens, 1, 1}));
        }
        test_cases.emplace_back(new test_rms_norm_mul_rope({4096, n_tokens, 1, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NORMAL, true, false));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 32, n_tokens, 1}, 1e-6f, false, false, true, GGML_ROPE_TYPE_NEOX));
        test_cases.emplace_back(new test_rms_norm_mul_rope({128, 8, n_tokens, 1}, 1e-6f, false, true, true, GGML_ROPE_TYPE_NEOX));
    }

    // POOL_1D max over MoE down-projection amax shapes:
    // amax is [1, n_expert, n_tokens] after reducing the whole intermediate dim.
    for (int64_t n_ff : { 2048, 4096, 8192 }) {
        for (int64_t n_expert : { 8, 16 }) {
            for (int64_t n_tokens : { 1, 512 }) {
                test_cases.emplace_back(new test_pool1d(
                    GGML_OP_POOL_MAX, GGML_TYPE_F32, {n_ff, n_expert, n_tokens, 1}, n_ff, n_ff, 0));
            }
        }
    }
    // POOL_1D whole-row reduction with short rows and many rows
    for (ggml_op_pool pool_type : {GGML_OP_POOL_AVG, GGML_OP_POOL_MAX}) {
        test_cases.emplace_back(new test_pool1d(pool_type, GGML_TYPE_F32, {16, 65536, 1, 1}, 16, 16, 0));
    }

    // LEAKY_RELU at FFN activation width, for direct comparison with RELU
    for (int64_t n_tokens : {512, 2048}) {
        test_cases.emplace_back(new test_leaky_relu(GGML_TYPE_F32, { 17408, n_tokens, 1, 1 }, 0.1f));
    }

    // Conv2d: K=CRS=NPQ=4096 matmul performance
    uint32_t                        iwh_idx  = 0;
    uint32_t                        kwh_idx  = 1;
    uint32_t                        Cout_idx = 2;
    uint32_t                        Cin_idx  = 3;
    uint32_t                        B_idx    = 4;
    std::vector<std::array<int, 5>> cases    = {
  //{IWH, KWH, Cout, Cin, B}
  // K=CRS=NPQ=4096 conv2d matmul performance
        {19,   4, 4096, 256, 16},
 // K=128, CRS=128, NPQ=4096
        { 19,  4, 128,  8,   16},
 // K=130, CRS=128, NPQ=4096
        { 19,  4, 130,  8,   16},
 // Edge case: K x CRS is small
        { 19,  2, 4,    4,   16},
 // A ConvNet's first layer
        { 224, 3, 8,    3,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel
        { 224, 2, 8,    1,   1 },
 // A ConvNet's first layer with 2x2 convolution, and 1 channel, several images in the batch
        { 224, 2, 8,    1,   8 },
 // A middle layer of a ConvNet
        { 58,  3, 64,   32,  1 },
 // A middle layer of a ConvNet, several images in the batch
        { 58,  3, 64,   32,  8 },
 // A deep layer of a ConvNet, several images in the batch
        { 16,  3, 512,  128, 8 },
 // High resolution output (large NPQ)
        {1536, 3, 64,   32,  1 },
    };

    for (auto kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (auto act_case : cases) {
            // Direct CONV_2D
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, false));   // bool cwhn = false
            test_cases.emplace_back(new test_conv_2d(
                { act_case[iwh_idx], act_case[iwh_idx], act_case[Cin_idx], act_case[B_idx] },
                { act_case[kwh_idx], act_case[kwh_idx], act_case[Cin_idx], act_case[Cout_idx] },
                kernel_type, 1, 1, 0, 0, 1, 1, true));    // bool cwhn = true
        }
    }

    // 2D convolutions from diffusion models, as stable-diffusion.cpp runs them
    // with direct convolution: f16 filters, WHCN, batch 1.
    struct conv2d_diffusion_case {
        int IW, IH, Cin, Cout, K, s, p;
    };
    const std::vector<conv2d_diffusion_case> conv2d_diffusion_cases = {
        // SD 1.5 UNet, 512x512 image (64x64 latent)
        {   64,   64,  320,  320, 3, 1, 1 },  // resnet, 64x64 level
        {   32,   32,  640,  640, 3, 1, 1 },  // resnet, 32x32 level
        {   16,   16, 1280, 1280, 3, 1, 1 },  // resnet, 16x16 level
        {    8,    8, 1280, 1280, 3, 1, 1 },  // resnet, 8x8 level and mid block
        {   64,   64,  320,  320, 3, 2, 1 },  // downsample from 64x64 to 32x32
        // SDXL UNet, 1024x1024 image (128x128 latent)
        {  128,  128,  320,  320, 3, 1, 1 },  // resnet, 128x128 level
        {   64,   64,  640,  640, 3, 1, 1 },  // resnet, 64x64 level
        {   32,   32, 1280, 1280, 3, 1, 1 },  // resnet, 32x32 level and mid block
        {   64,   64,  320,  640, 3, 1, 1 },  // first resnet of the 64x64 down block
        {   32,   32, 2560, 1280, 3, 1, 1 },  // 32x32 up block resnet, skip connection concatenated
        {   32,   32, 2560, 1280, 1, 1, 0 },  // and its 1x1 shortcut
        // VAE decoder, 1024x1024 image (SDXL, SD3 and Flux share these layers)
        {  128,  128,   16,  512, 3, 1, 1 },  // conv_in from a 16-channel latent (SD3, Flux)
        {  128,  128,  512,  512, 3, 1, 1 },  // mid block and first up block, 128x128
        {  256,  256,  512,  512, 3, 1, 1 },  // up block at 256x256
        {  512,  512,  256,  256, 3, 1, 1 },  // up block at 512x512
        { 1024, 1024,  128,  128, 3, 1, 1 },  // up block at 1024x1024
        { 1024, 1024,  128,    3, 3, 1, 1 },  // conv_out to RGB
    };
    for (const conv2d_diffusion_case & c : conv2d_diffusion_cases) {
        test_cases.emplace_back(new test_conv_2d({ c.IW, c.IH, c.Cin, 1 }, { c.K, c.K, c.Cin, c.Cout }, GGML_TYPE_F16,
                                                 c.s, c.s, c.p, c.p, 1, 1, false));
    }

    struct conv3d_perf_case {
        int N, IC, ID, IH, IW, OC, KD, KH, KW, s0, s1, s2, p0, p1, p2, d0, d1, d2;
    };

    const std::vector<conv3d_perf_case> conv3d_cases = {
        {1,  320, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  38,  26, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1280, 8,  76,  52, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        // Wan VAE pads spatial borders and temporal history before conv3d; operator padding is zero.
        {1,  384, 3,  40,  28,  384, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,  192, 4,  78,  54,  192, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,   96, 6, 154, 106,   96, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,   96, 6, 306, 210,    3, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1, 1024, 3,  40,  28, 1024, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,  256, 6, 154, 106,  256, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,  384, 3,  38,  26,  768, 3, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        {1,  192, 2,  76,  52,   96, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1},
        // Wan 2.1 VAE decoder (also used by Qwen-Image), one 1024x1024 image.
        // Each causal 3x3x3 conv makes one output frame from the frame plus
        // two padding frames; the spatial padding is applied beforehand.
        {1,  384, 3, 130, 130,  384, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 128x128 (1/8 resolution)
        {1,  192, 3, 514, 514,  192, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 512x512 (1/2 resolution)
        // HunyuanVideo VAE decoder, 33 frames of 480x848 (9 latent frames of 60x106)
        {1,  512, 11, 62, 108,  512, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at latent resolution
        // Wan 2.1 VAE decoder, 832x480 video. It decodes one latent frame at a
        // time, so each causal 3x3x3 conv gets the chunk's frames (doubled by
        // each temporal upsample) plus two cached frames; the spatial padding
        // is applied beforehand.
        {1,  384, 3,  62, 106,  384, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 104x60, 1 frame per chunk
        {1,  384, 4, 122, 210,  384, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 208x120, 2 frames per chunk
        {1,  192, 6, 242, 418,  192, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 416x240, 4 frames per chunk
        {1,   96, 6, 482, 834,   96, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1},  // at 832x480, 4 frames per chunk
#if 0
        // too slow on some devices
        {1, 1280, 8, 152, 104, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  320, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1,  640, 4, 304, 208, 1280, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
#endif
    };

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const conv3d_perf_case & c : conv3d_cases) {
            test_cases.emplace_back(new test_conv_3d(
                c.N, c.IC, c.ID, c.IH, c.IW,
                c.OC, c.KD, c.KH, c.KW,
                c.s0, c.s1, c.s2, c.p0, c.p1, c.p2, c.d0, c.d1, c.d2,
                kernel_type));
        }
    }

    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1,   1, 1, 1}));
    test_cases.emplace_back(new test_bin_bcast(ggml_add, GGML_TYPE_F32, {4096, 1, 1, 1}, {1, 512, 1, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F16,  {512, 3072, 1, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {8192, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_F32,  {3072, 512, 2, 1}, {-1,-1,-1,-1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32,  GGML_TYPE_Q4_0, {8192, 512, 2, 1}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_Q4_0, GGML_TYPE_F32,  {8192, 512, 2, 1}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {1, 0, 2, 3}, {0, 0, 0, 0}));

    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F32, GGML_TYPE_F32, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768*1024, 256, 1, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_F16, GGML_TYPE_F16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));
    test_cases.emplace_back(new test_cpy(GGML_TYPE_BF16, GGML_TYPE_BF16, {768, 1024, 256, 1}, {-1,-1,-1,-1}, {0, 0, 0, 0}, {0, 0, 0, 0}, true));

    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {4096, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {12888, 256, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 4096, 5, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {1024, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 1024, 10, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {256, 256, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {64, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {77, 64, 20, 1}, false, false, GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
    test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {16, 65537, 1, 1}));


    for (int64_t n : {256, 1024}) {
        test_cases.emplace_back(new test_count_equal(GGML_TYPE_F32, {4, n, 1, 1}));
    }

    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {1024, 10, 1, 1}));
    test_cases.emplace_back(new test_argmax(GGML_TYPE_F32, {32000, 512, 1, 1}));

    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {512, 34, 2, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 80, 4, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 1, 1}));
    test_cases.emplace_back(new test_pad_reflect_1d(GGML_TYPE_F32, {3000, 384, 4, 1}));

    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {64, 64, 320, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {9, 9, 1280, 1}));
    test_cases.emplace_back(new test_group_norm(GGML_TYPE_F32, {3, 1, 1, 65537}, 1));

    // SNAKE activation fusion at BigVGAN scale (T=7680 = 24 kHz x 320 ms, C=192)
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F32,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_F16,  {7680, 192, 1, 1}));
    test_cases.emplace_back(new test_snake_fuse(GGML_TYPE_BF16, {7680, 192, 1, 1}));

    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 16416, 1, 128, {8,  1}, {4, 1}, {0, 2, 1, 3}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 128, 1, 16416, {8,  1}, {4, 1}, {0, 1, 2, 3}, 2*16416));

    // FWHT tests
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F32, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 1, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 1, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 1, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 32, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 64, 2048, 64));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 128, 2048, 128));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 256, 2048, 256));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 512, 2048, 512));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 1024, 2048, 1024));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 4096, 2048, 4096));
    test_cases.emplace_back(new test_mul_mat_hadamard(GGML_TYPE_F32, GGML_TYPE_F16, 8192, 2048, 8192));

    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 4, 4 }, { 32, 64, 4, 4 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 2 }, { 32, 128, 4, 2 }));
    // qwen3next with CHUNK_SIZE 64
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 64, 64, 8, 32 }, { 64, 64, 8, 32 }));
    // qwen3next with CHUNK_SIZE 128
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 128, 128, 4, 32 }, { 128, 128, 4, 32 }));
    test_cases.emplace_back(new test_solve_tri(GGML_TYPE_F32, { 256, 256, 4, 2 }, { 128, 256, 4, 2 }));

    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_LOWER, GGML_TYPE_F32, { 256, 256, 4, 4 }));
    test_cases.emplace_back(new test_tri(GGML_TRI_TYPE_UPPER_DIAG, GGML_TYPE_F32, { 1024, 1024, 8, 4 }));

    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 128, 128, 4, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 2048, 16, 5, 4 }));
    test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, { 20000, 10, 4, 1 }));

    for (int bs : {1, 2, 3, 4, 5, 8, 512}) {
        for (ggml_type type_a : all_types) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat(type_a, type_b, 4096, bs, 14336, {1,  1}, {1, 1}));
            }
        }
    }

    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, 14336, n, 4096, {1, 1}, {1, 1}));
    }

    // Q4_K multi-column mat-vec
    for (int64_t m : {4096, 6144, 6272, 14336}) {
        for (int bs : {1, 2, 3, 4, 8}) {
            test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q4_K, GGML_TYPE_F32, m, bs, 4096, {1, 1}, {1, 1}));
        }
    }

    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 64, 2048));
    test_cases.emplace_back(new test_mul_mat_id(GGML_TYPE_F8_E4M3, GGML_TYPE_F32, 128, 8, false, 768, 512, 2048));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 64, 2048, {1, 1}, {1, 1}));
    test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F8_E4M3, GGML_TYPE_BF16, 768, 512, 2048, {1, 1}, {1, 1}));

    // qwen3-30b-a3b
    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 128, 8, false, 768, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 128, 8, false, 768, bs, 2048, 1));
            }
        }
    }

    for (int bs : {1, 4, 8, 32, 64, 128, 256, 512}) {
        for (ggml_type type_a : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_XS}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 1792, bs, 2048));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 1792, bs, 2048, 1));
            }
        }
    }


    // gpt-oss-20b
    for (int bs : {1, 4, 8, 512}) {
        for (ggml_type type_a : {GGML_TYPE_MXFP4}) {
            for (ggml_type type_b : {GGML_TYPE_F32}) {
                test_cases.emplace_back(new test_mul_mat_id(type_a, type_b, 32, 4, false, 2880, bs, 2880));
                test_cases.emplace_back(new test_mul_mat_id_fusion(type_a, type_b, 32, 4, false, 2880, bs, 2880, 1));
            }
        }
    }

    for (int K : {3, 5}) {
        for (int IC : {256, 2560}) {
            for (int IW_IH : {32, 64, 256}) {
                if (IC == 2560 && IW_IH == 256) {
                    // too big
                    continue;
                }
                test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F32, {IW_IH, IW_IH, IC, 1}, {K, K, IC, 1}, 1, 1, 1, 1, 1, 1, true));
            }
        }
    }

    // qwen4exp PLE depthwise conv at ubatch 2048: 4 dilated taps over 8192 channels
    test_cases.emplace_back(new test_im2col(GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, {2057, 1, 8192, 1}, {4, 1, 1, 1}, 1, 0, 0, 0, 3, 0, false));

    // Qwen3-VL-8B https://github.com/ggml-org/llama.cpp/issues/17012
    test_cases.emplace_back(new test_flash_attn_ext(72, 72, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same non-causal vision-encoder shape for the other head size padded in-kernel by the CUDA MMA kernels
    test_cases.emplace_back(new test_flash_attn_ext(40, 40, 16, {1, 1}, 5776, 5776, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Same for the Qwen2.5-VL head size
    test_cases.emplace_back(new test_flash_attn_ext(80, 80, 16, {1, 1}, 4096, 4096, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    // Image diffusion self-attention, FLUX.2 klein at 1024x1024 and smaller
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 4608, 4608, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 24, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 8, {1, 1}, 1152, 1152, false, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F32, GGML_TYPE_F32));

    // GCN sparse attention break-even for multiple query tokens.
    for (int64_t kv : {16384, 32768, 65536}) {
        for (int64_t nq : {1, 2, 4, 8, 16, 32, 64}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        }
    }

    // Sliding-window and dense causal masks at the same decode shapes, without the sparse hint.
    for (int64_t kv : {2560, 16384}) {
        for (int64_t nb : {1, 4}) {
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb, 512));
            test_cases.emplace_back(new test_flash_attn_ext_swa(8, 6, kv, nb,  kv));
        }
    }

    // Sparse flash attention (n_kv_max hint) decode across KV depths.
    // Shapes: 576/512 DeepSeek MLA, 512/512 DeepSeek-V4/GLM-5.2, 256/256 gqa12 Qwen QSA.
    for (int64_t kv : {4096, 16384, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,  512));
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,   512));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 2048));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 1, 2, 3}, true, false, 0));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {12, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3, {0, 1, 2, 3}, true, false, 0));
    }

    // qwen4exp QSA flash attention over K/V row lists. A token's list holds 512 pools of 4 cells and a 3-cell tail,
    // padded to 2304 rows. A prompt shares one list per 8 tokens, 8 times as long.
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 2304, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16)); // dense, same length
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64)); // 32k prefill, 512 tokens
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 512, 6144, 8, 64));    // first prompt: 128 pools, mostly padding
    // the same with a quantized cache
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 2304, 1, 1, GGML_TYPE_Q8_0));   // 32k decode
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 8704, 18432, 8, 64, GGML_TYPE_Q8_0));  // 8k prefill
    test_cases.emplace_back(new test_flash_attn_ext_kv_rows(256, 2, 8, 33024, 18432, 8, 64, GGML_TYPE_Q8_0)); // 32k prefill

    // prefill over a quantized K/V cache in the cache layout, which flash attention converts to f16 first
    for (int64_t kv : {8192, 32768}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, kv, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, {0, 2, 1, 3}, false));
    }

    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 4, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680,   1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 8, {8, 1}, 7680, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));

    // sparse decode at long context
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 1, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    // gemma-4-26b-a4b global-attn layers: head_count_kv=2, 16 query heads (gqa_ratio=8)
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false,    0));
    test_cases.emplace_back(new test_flash_attn_ext(512, 512, 2, { 8, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, false, 2048));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,     0));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 49152, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true,  2048));

    // GLM 4.7 Flash gqa20
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 32, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 8192, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));

    test_cases.emplace_back(new test_flash_attn_ext(96, 96, 2, {8, 1}, 8192, 128, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    for (int64_t kv : {8192, 32768}) {
        for (int64_t nq : {128, 256, 512, 1024}) {
            test_cases.emplace_back(new test_flash_attn_ext(192, 192, 2, {8, 1}, kv, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
        }
    }
    // MLA uses V as a view of the compressed K cache.
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 32768, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false, true));
    for (int64_t nq : {256, 512, 1024, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {8, 1}, 32768, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }
    for (int64_t nq : {512, 1024}) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, 4096, nq, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, false));
    }

    // q8_0 KV cases with long context (decode and prompt)
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   128, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},   512, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  1024, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  2048, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1},  4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 10000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {16, 1}, 20000, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 16384, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 65536, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));

    for (int kv : { 4096, 8192, 16384,32768, 65536, }) {
        for (int hs : { 64, 128, 256, 512, 576, }) {
            const int  hsv    = hs == 576 ? 512 : hs;
            const bool v_view = hs == 576;
            for (int nr : { 1, 4, 8, }) {
                for (int nb : { 1, 4096, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(hs, hsv, 8, {nr, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, v_view));
                }
            }
        }
    }

    // speculative decoding verify: a few query tokens against a long KV cache
    for (int hs : { 128, 256 }) {
        for (int nr2 : { 2, 4, 6, 8 }) {
            for (int nb : { 2, 5, 8 }) {
                test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {nr2, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
            }
        }
    }

    // Padded masks also exercise mask-opt with folded CM2 rows.
    for (int hs : {128, 256}) {
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {3, 1}, 32768, 7, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {16, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_UNDEFINED, GGML_TYPE_F16, GGML_TYPE_F16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
        test_cases.emplace_back(new test_flash_attn_ext(hs, hs, 4, {4, 1}, 32768, 5, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_BF16, GGML_TYPE_BF16, {0, 2, 1, 3}, true, false, 0, 0, 1, true));
    }

    // MLA decode (GLM-4.7-Flash / DeepSeek: 20 q heads on one latent kv head, head size 576/512)
    for (int kv : { 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {20, 1}, 4096, 512, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {128, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    test_cases.emplace_back(new test_flash_attn_ext(576, 512, 1, {16, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    for (int hsv : { 128, 256 }) {
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 4096, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
        test_cases.emplace_back(new test_flash_attn_ext(576, hsv, 1, {20, 1}, 16384, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0, 1, 2, 3}, true, true));
    }
    // regular GQA decode: Qwen3-30B-A3B (4 kv heads x 8), Llama-3-8B (8 x 4), gpt-oss (8 x 8, head 64, sinks), Nemotron (2 x 16)
    for (int kv : { 256, 512, 1024, 4096, 16384 }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {8, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 8, {4, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext( 64,  64, 8, {8, 1}, kv, 1, true, true, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {16, 1}, kv, 1, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

    for (int col : {8192, 16384, 32768, 65536, 131072, 262144, 524288}) {
        for (int rows : {1, 4, 16}){
            test_cases.emplace_back(new test_soft_max(GGML_TYPE_F32, {col, rows, 1, 1}, false,  false,  GGML_TYPE_F32, {1, 1}, 1.0f, 0.0f));
        }
    }

    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({512, 512, 256, 1}, {3, 3, 1, 256}, GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 32,  1}, {3, 3, 1, 32},  GGML_TYPE_F32, 1, 1, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F32, 2, 2, 1, true));
    test_cases.emplace_back(new test_conv_2d_dw({56,  56,  128, 1}, {5, 5, 1, 128}, GGML_TYPE_F16, 1, 2, 1, false));
    test_cases.emplace_back(new test_conv_2d_dw({112, 112, 64,  1}, {5, 5, 1, 64},  GGML_TYPE_F16, 1, 2, 1, false));

    for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_conv_transpose_2d({256, 256, 256, 1}, {3, 3, 16, 256}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({16, 16, 16, 1}, {3, 3, 8, 16}, 1, kernel_type));
        test_cases.emplace_back(new test_conv_transpose_2d({10, 10, 9, 1}, {3, 3, 1, 9}, 2, kernel_type));
    }

    // Memory bound overlap-add of the GEMM + col2im_1d transposed conv path, real vocoder stage shapes
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 16, 512, 2048, 8, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F32, 4, 128, 65536, 2, 0));
    test_cases.emplace_back(new test_col2im_1d(GGML_TYPE_F16, 16, 512, 2048, 8, 0));

    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, {256, 256, 3, 1}));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, {512, 1, 1, 1}));
    test_cases.emplace_back(new test_mean(GGML_TYPE_F32, {281, 1536, 1, 1}));


    for (int n_token : {1, 512}) {
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 128, 4, n_token));
        test_cases.emplace_back(new test_add_id(GGML_TYPE_F32, GGML_TYPE_F32, 2880, 32, 4, n_token));
    }

    for (bool fw : {true, false}) { // fw == forward
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
            for (bool ff : {false, true}) { // freq_factors
                for (float v : { 0, 1 }) {
                    test_cases.emplace_back(new test_rope(type, {128,  32, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 7B
                    test_cases.emplace_back(new test_rope(type, {128,  64, 512, 1}, 128, GGML_ROPE_TYPE_NORMAL, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // llama 65B
                    test_cases.emplace_back(new test_rope(type, { 80,  32, 512, 1},  20, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (stablelm)
                    test_cases.emplace_back(new test_rope(type, { 64,   8, 512, 1},  64, GGML_ROPE_TYPE_NEOX, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // neox (falcon 40B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_MROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl 2B)
                    test_cases.emplace_back(new test_rope(type, {128,  12, 512, 1}, 128, GGML_ROPE_TYPE_IMROPE,  512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,imrope (qwen3vl 2B)
                    test_cases.emplace_back(new test_rope(type, { 80,  16, 2, 1},  80, GGML_ROPE_TYPE_VISION, 512, 1.0f, 0.0f, 1.0f, ff, v, fw)); // rope_multi,m-rope (qwen2vl ViT)
                }
            }
        }
    }

    // Real-model RoPE: F32/F16 forward, packed Q, 512-token prefill.
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 0.8B
        test_cases.emplace_back(new test_rope(type, {256, 16, 512, 1},  64, GGML_ROPE_TYPE_IMROPE, 512, 1.0f, 0.0f, 1.0f, false, 0, true)); // qwen3.5 4B
        test_cases.emplace_back(new test_rope(type, {256,  8, 512, 1}, 256, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, false, 0, true)); // gemma4 E2B sliding
        test_cases.emplace_back(new test_rope(type, {512,  8, 512, 1}, 128, GGML_ROPE_TYPE_NEOX,   512, 1.0f, 0.0f, 1.0f, true,  0, true)); // gemma4 E4B global
    }

    std::vector<std::array<int64_t, 4>> reduce_rows_cases = {
        { 8192, 1,    1, 1 },
        { 8192, 8192, 1, 1 },
        { 128,  8192, 1, 1 },
    };

    for (auto it: reduce_rows_cases){
        test_cases.emplace_back(new test_mean(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum_rows(GGML_TYPE_F32, it));
        test_cases.emplace_back(new test_sum(GGML_TYPE_F32, it));
    }

    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {65000,  16, 1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 1,  1, 1}));
    test_cases.emplace_back(new test_argsort(GGML_TYPE_F32, {200000, 16, 1, 1}));

    // Independent perf cases using upsampling layer shapes from the Drama 3 audio codec decoder.
    test_cases.emplace_back(new test_conv_transpose_1d({16,   1536, 1, 1}, {16, 768, 1536, 1}, 8, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({128,  768,  1, 1}, {16, 384, 768,  1}, 8, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({1024, 384,  1, 1}, {8,  192, 384,  1}, 4, 0, 1));
    test_cases.emplace_back(new test_conv_transpose_1d({4096, 192,  1, 1}, {4,  96,  192,  1}, 2, 0, 1));

    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {2, 1, 1, 1}, 1));
    // widths around the tiling threshold
    for (auto cols : {4096, 8192, 12288, 16384, 24576, 32768, 65536, 131072}) {
        for (auto nrows : {1, 16}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 16));
        }
    }
    for (auto k : {1, 4, 8, 10, 16, 32, 40, 400}) {
        for (auto nrows : {1, 16}) {
            for (auto cols : {k, 1000, 65000, 200000}) {
                test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, k));
            }
        }
    }

    // qwen4exp sparse-attention indexer: nrows = n_tokens/n_stream, so tg gives nrows==1.
    // Sweep nrows to expose how much of the device a single row leaves idle.
    for (auto cols : {8192, 32768, 131072}) {
        for (auto nrows : {1, 2, 4, 8, 16, 32}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 2048));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 2048, true));
        }
    }
    for (int n_tps : {1, 16, 64}) {
        test_cases.emplace_back(new test_topk_qsa(516, 33024, n_tps, 1, 2051, true));
        test_cases.emplace_back(new test_topk_qsa(2064, 132096, n_tps, 1, 2051, true));
    }
    // bitonic vs radix crossover
    for (auto cols : {520, 1000, 2048, 3000, 4096}) {
        for (auto nrows : {2, 16, 32, 48, 64, 128, 256, 512}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, 16));
        }
    }
    // backend sampler: one row of the vocab (llama-sampler.cpp top_k)
    for (auto k : {20, 40}) {
        test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {151936, 1, 1, 1}, k));
    }

    // short rows, many of them: MoE routing and group selection. The opposite corner from
    // the indexer, and the one where a work-group per row is the wasteful choice.
    for (auto cols : {2, 16, 128, 1024}) {
        for (auto nrows : {1024, 8192}) {
            for (auto k : {1, 2, 8, 16, 32}) {
                if (k <= cols) {
                    test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, nrows, 1, 1}, k));
                }
            }
        }
    }

    for (auto nrows : {1, 4, 8, 16}) {
        for (auto cols : {128, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000, 2000000}) {
            test_cases.emplace_back(new test_cumsum(GGML_TYPE_F32, {cols, nrows, 1, 1}));
        }
    }

    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1})); // generate
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1}, true));  // prefill
    test_cases.emplace_back(new test_ssm_conv_bias_silu(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}, true));  // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 512, 1)); // Nemotron-3-Puzzle prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1,   1)); // Nemotron-3-Puzzle generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 512, 1)); // prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 1,   1)); // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 1,   1)); // Nemotron-9B generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 512, 1));	// Mamba-2 prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2,   1, 1));	// Mamba-2 generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8, 512, 1));	// Nemotron-3.5-Lightning prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8,   1, 1));	// Nemotron-3.5-Lightning generate

    // acc
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 1, 1}, {256, 16, 1, 1}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, -1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {256, 16, 2, 3}, 1));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {128, 16, 2, 3}, 2));
    test_cases.emplace_back(new test_acc(GGML_TYPE_F32, {256, 17, 2, 3}, {64, 16, 2, 3}, 3));

    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // Qwen3.8 27B decode and MTP verify: 16 q/k heads, 48 v heads, d=128
    for (int n : { 1, 2, 4 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3));
    }
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // MMA-eligible prefill sweep (16 heads, d=128, K=1): Vulkan cm2 vs CUDA MMA
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 128, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 512, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1024, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4096, 1));
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1, 1, false, true));
    // GDN model shapes: 35B (v_repeat=2), 27B (v_repeat=3), batch sweep
    for (int T : { 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 2));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 3));
    }

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4096, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 8192, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 1536, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 2048, 1));
    // GDN replay of pending tokens (27B shape): decode, MTP verify (keep), prefill
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   1, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   4, 1, 3, false, 4, true));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 512, 1, 3, false, 4, false));

    // lightning_indexer
    for (int kv : { 256, 4096, 65536 }) {
        for (int bs : { 1, 512, 2048 }) {
            for (int nh : { 4, 16, 32, 64 }) {
                for (int ns : { 1, 4 }) {
                    for (ggml_type type_K : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL}) {
                        test_cases.emplace_back(new test_lightning_indexer(128, nh, kv, bs, ns, ns, type_K));
                    }
                }
            }
        }
    }

    for (int kv : { 512, 2048, 4096, 8192, 16384, 26112 }) {
        for (int bs : { 1, 512, 1024 }) {
            for (ggml_type type_K : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
                test_cases.emplace_back(new test_lightning_indexer(128, 4, kv, bs, 1, 1, type_K));
            }
        }
    }

    // top_k_mask, Flash-Next QSA shapes: 512 pools of 4 + a 3-cell tail, and DSA shapes: 2048 cells
    for (int64_t n_kv : { 18432, 131072 }) {
        for (int64_t nb : { 1, 2048 }) {
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 4, n_kv/4, 512, 3, true, nb, 1, 1, true));
            test_cases.emplace_back(new test_top_k_mask(GGML_TYPE_F16, n_kv, 0, 0, 2048, 0, false, nb, 1, 1, true));
        }
    }

    // top_k_rows, qwen4exp QSA shapes at 4k, 32k and 128k context. The model builds an I32 list and an F16 mask over it.
    // Decode lists one token: 512 pools of 4 cells and a 3-cell tail, padded to 2304 rows. Prefill lists groups of 8
    // tokens in 8*2304 rows.
    for (ggml_type type : { GGML_TYPE_I32, GGML_TYPE_F16 }) {
        for (int64_t n_kv : { 4352, 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 1, 1, 253, true));
        }
        for (int64_t n_kv : { 33024, 131328 }) {
            test_cases.emplace_back(new test_top_k_rows(type, n_kv, 4, n_kv/4, 512, 3, true, 512, 1, 2024, true, 8));
        }
    }

    // launch-overhead isolation: single L2_NORM launch vs batched siblings at the GDN
    // production shape (strided qkv views) -- perf-mode only, the eval list has its own
    // 2/4-wide coverage
    for (int n : { 128, 256 }) {
        test_cases.emplace_back(new test_l2_norm(GGML_TYPE_F32, { n, 16, 16, 1 }, 1e-12f, false, false));
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 2, 1e-12f, true));
        test_cases.emplace_back(new test_l2_norm_batch(GGML_TYPE_F32, { n, 16, 16, 1 }, 4, 1e-12f, true));
    }


    return test_cases;
}

static std::vector<std::unique_ptr<test_case>> make_test_cases_from_file(const char * path) {
    std::ifstream f(path);

    if (!f.is_open()) {
        throw std::runtime_error("Unable to read test file");
    }

    std::vector<std::unique_ptr<test_case>> test_cases;

    std::string line;

    while (std::getline(f, line)) {
        std::istringstream iss(line);

        ggml_op op;
        ggml_type type;
        std::array<int64_t, 4> ne;
        std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> op_params = {};
        std::string name;
        uint64_t tmp;

        iss >> tmp;
        op = (ggml_op)tmp;
        iss >> tmp;
        type = (ggml_type)tmp;

        for (size_t i = 0; i < 4; i++) {
            iss >> ne[i];
        }

        iss >> tmp;
        for (size_t i = 0; i < tmp && i < op_params.size(); i++) {
            iss >> op_params[i];
        }

        iss >> tmp;

        size_t num_src = std::min((uint64_t)GGML_MAX_SRC, tmp);
        std::vector<input_tensor> sources(num_src);
        for (size_t i = 0; i < num_src; i++) {
            input_tensor& src = sources[i];
            iss >> tmp;
            src.type = (ggml_type)tmp;

            for (size_t i = 0; i < 4; i++) {
                iss >> src.ne[i];
            }
            for (size_t i = 0; i < 4; i++) {
                iss >> src.nb[i];
            }
        }

        iss >> name;

        if (name.length() == 1 && name[0] == '-') {
            name = "";
        }

        test_cases.emplace_back(new test_generic_op(op, type, ne, op_params, sources, std::move(name)));
    }

    return test_cases;
}

// ---- FA vec (Q,NE): forced-config numerical slice (Metal only) ----
using set_fa_vec_override_t   = void (*)(int, int);
using clear_fa_vec_override_t = void (*)(void);

// NL = 32/NE must divide both dk/4 and dv/4.
static std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : {1, 2, 4}) {
        const int nl = 32 / ne;
        if ((dk/4) % nl == 0 && (dv/4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

static bool op_names_filter_selects(const char * op_names_filter, const char * op_name) {
    if (op_names_filter == nullptr) {
        return true;
    }
    for (const auto & entry : op_filter_entries(op_names_filter)) {
        // a full test case string is matched by its op name prefix
        const auto lparen_pos = entry.find_first_of('(');
        const auto op_entry = lparen_pos != std::string_view::npos ? entry.substr(0, lparen_pos) : entry;
        if (op_filter_entry_matches(op_entry, op_name)) {
            return true;
        }
    }
    return false;
}

// Covers padded rows, sinks, kvpad, multi-SIMDgroup reduction, quantized K/V, and MLA views.
// The override is backend-global, so this runs after all parallel workers have joined.
static bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter, const char * params_filter, const char * test_file_path) {
    const char * LLAMA_TEST_FA_VEC_DISABLE = getenv("LLAMA_TEST_FA_VEC_DISABLE");
    if (LLAMA_TEST_FA_VEC_DISABLE) {
        return true;
    }

    if (test_file_path != nullptr || !op_names_filter_selects(op_names_filter, "FLASH_ATTN_EXT")) {
        return true;
    }

    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_ov   = (set_fa_vec_override_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    auto clear_ov = (clear_fa_vec_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    if (!set_ov || !clear_ov) {
        return true;  // not the Metal backend: nothing to force
    }

    std::regex params_filter_regex;
    if (params_filter != nullptr) { params_filter_regex = std::regex(params_filter); }

    struct shape_t { int dk, dv; };
    const shape_t   shapes[] = { { 128, 128 }, { 576, 512 } };  // mainstream head size + MLA shared K/V view
    const int       ne01_pts[] = { 1, 3 };                      // decode, and padded rows for Q=2 and Q=4
    const int       ne11_pts[] = { 512, 4097 };                 // nsg=1, and nsg>=2 together with kvpad
    const ggml_type types[]    = { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_BF16 };

    int n_run = 0;
    int n_fail = 0;
    for (auto s : shapes) {
        for (int ne : fa_vec_legal_ne(s.dk, s.dv)) {
            for (int Q : { 1, 2, 4 }) {
                for (ggml_type type_kv : types) {
                    for (bool sinks : { false, true }) {
                        for (int ne01 : ne01_pts) {
                            for (int ne11 : ne11_pts) {
                                test_flash_attn_ext tc(s.dk, s.dv, /*nh=*/4, { 1, 1 }, /*kv=*/ne11, /*nb=*/ne01,
                                                       /*mask=*/true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                                                       type_kv, type_kv);
                                if (params_filter != nullptr && !std::regex_search(tc.vars(), params_filter_regex)) { continue; }
                                if (n_run == 0) { printf("Running FA vec slice tests (env LLAMA_TEST_FA_VEC_DISABLE=1 to skip)\n"); }

                                set_ov(Q, ne);
                                auto st = tc.eval(backend, backend_cpu, "FLASH_ATTN_EXT", nullptr);
                                clear_ov();

                                if (st == test_status_t::FAIL) {
                                    printf("  FAIL fa_vec slice: dk=%d dv=%d Q=%d ne=%d type=%s ne01=%d ne11=%d sinks=%d\n",
                                           s.dk, s.dv, Q, ne, ggml_type_name(type_kv), ne01, ne11, (int) sinks);
                                    n_fail++;
                                }
                                n_run++;
                            }
                        }
                    }
                }
            }
        }
    }

    if (n_run > 0) { printf("  fa_vec (Q,NE) slice: %d cases run, %d failed\n", n_run, n_fail); }

    return n_fail == 0;
}

// Covers CUDA_Mapped zero-copy K/V decode (kv_rows), multi-slice kv_rows, and sparse/dense prefill paths.
static bool run_cuda_mapped_fa(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter, const char * params_filter, const char * test_file_path) {
    if (test_file_path != nullptr || !op_names_filter_selects(op_names_filter, "FLASH_ATTN_EXT")) {
        return true;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    using cuda_mapped_buft_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    using cuda_set_max_scratch_t = void (*)(size_t);
    auto get_mapped_buft = (cuda_mapped_buft_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dev_mapped_buffer_type");
    auto set_max_scratch = (cuda_set_max_scratch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_mapped_fa_max_scratch");
    if (!get_mapped_buft) {
        return true;
    }
    ggml_backend_buffer_type_t mapped_buft = get_mapped_buft(dev);
    if (!mapped_buft) {
        return true;
    }

    std::regex params_filter_regex;
    if (params_filter != nullptr) { params_filter_regex = std::regex(params_filter); }

    struct mapped_case_t {
        const char * label;
        int64_t hs;
        int64_t nh;
        int64_t gqa;
        int64_t n_cells;
        int64_t kv;
        int64_t nb;
        int64_t n_slices;
        int64_t n_kv_max;
        int64_t mask_heads;
        ggml_type type_k;
        ggml_type type_v;
        bool use_kv_rows;
        bool use_mask;
        bool empty_slice;
        bool all_masked;
        bool v_is_k_view;
        size_t max_scratch_bytes;
    };

    const mapped_case_t cases[] = {
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 0 },
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 0 },
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, true,  true,  false, false, false, 0 },
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, true,  true,  false, false, false, 0 },
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, true,  0 },
        { "decode_kv_rows",  256, 2, 8, 1024,  256,   1, 1,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, true,  0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  256,   4, 4,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  256,   4, 4,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  256,   4, 4,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, true,  true,  false, false, false, 0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  256,   4, 4,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, true,  0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  256,   4, 4,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  true,  false, false, 0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  300,   4, 4,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 0 },
        { "multi_kv_rows",   256, 2, 8, 1024,  300,   4, 4,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 0 },
        { "multi_kv_nb1",    256, 2, 8, 1024,  256,   1, 4,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 0 },
        { "multi_kv_nb1",    256, 2, 8, 1024,  256,   1, 4,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 0 },
        { "multi_kv_sparse", 256, 2, 8, 8192,  256,   8, 8,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 0 },
        { "multi_kv_sparse", 256, 2, 8, 8192,  256,   8, 8,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 0 },
        { "multi_kv_macro",  256, 2, 8, 4096,  512,   8, 8,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  true,  false, false, false, 2ULL << 20 },
        { "multi_kv_macro",  256, 2, 8, 4096,  512,   8, 8,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  false, false, false, 2ULL << 20 },
        { "multi_kv_macro",  256, 2, 8, 4096,  512,   8, 8,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  true,  true,  false, false, 2ULL << 20 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,   8, 1, 256, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,   8, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,   8, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,   8, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, true,  0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, true,  0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096, 128, 1, 256, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true,  false, false, false, 0 },
        { "prefill_sparse",  256, 2, 8, 4096, 4096, 128, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 0 },
        { "prefill_empty",   256, 2, 8, 4096, 4096,   8, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, true,  false, 0 },
        { "prefill_dense",   256, 2, 8,  300,  300,  16, 1,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true,  false, false, false, 0 },
        { "prefill_dense",   256, 2, 8,  300,  300,  16, 1,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 0 },
        { "prefill_nomask",  256, 2, 8,  512,  512,  16, 1,   0, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false, false, false, false, 0 },
        { "prefill_nomask",  256, 2, 8,  512,  512,  16, 1,   0, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, false, false, false, 0 },
        { "prefill_mhead",   256, 2, 8,  300,  300,  16, 1,   0, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 0 },
        { "prefill_macro",   256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true,  false, false, false, 2ULL << 20 },
        { "prefill_macro",   256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, false, 2ULL << 20 },
        { "prefill_macro",   256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, false, true,  false, false, false, 2ULL << 20 },
        { "prefill_macro",   256, 2, 8, 4096, 4096,  64, 1, 256, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  false, false, true,  2ULL << 20 },
    };

    int n_run = 0;
    int n_fail = 0;

    for (const auto & tc : cases) {
        std::string var_str = std::string("mapped_fa=") + tc.label +
            ",type_k=" + ggml_type_name(tc.type_k) +
            ",type_v=" + ggml_type_name(tc.type_v) +
            ",kv=" + std::to_string(tc.kv) +
            ",nb=" + std::to_string(tc.nb) +
            ",n_slices=" + std::to_string(tc.n_slices) +
            ",v_is_k_view=" + std::to_string((int) tc.v_is_k_view);
        if (params_filter != nullptr && !std::regex_search(var_str, params_filter_regex)) {
            continue;
        }
        if (n_run == 0) {
            printf("Running CUDA_Mapped FLASH_ATTN_EXT tests\n");
        }

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_context_ptr ctx_kv(ggml_init(params));
        GGML_ASSERT(ctx && ctx_kv);

        ggml_tensor * k0 = ggml_new_tensor_3d(ctx_kv.get(), tc.type_k, tc.hs, tc.nh, tc.n_cells);
        ggml_set_name(k0, "k0");
        ggml_tensor * v0 = tc.v_is_k_view ? k0 : ggml_new_tensor_3d(ctx_kv.get(), tc.type_v, tc.hs, tc.nh, tc.n_cells);
        if (!tc.v_is_k_view) {
            ggml_set_name(v0, "v0");
        }

        ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, tc.hs, tc.nb, tc.nh*tc.gqa, tc.n_slices);
        ggml_set_name(q, "q");
        ggml_tensor * k = ggml_permute(ctx.get(), k0, 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx.get(), v0, 0, 2, 1, 3);
        ggml_tensor * m = tc.use_mask ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, tc.kv, tc.nb, tc.mask_heads, tc.n_slices) : nullptr;
        if (m) {
            ggml_set_name(m, "m");
        }
        ggml_tensor * r = tc.use_kv_rows ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, tc.kv, tc.n_slices) : nullptr;
        if (r) {
            ggml_set_name(r, "r");
        }

        ggml_tensor * out = tc.use_kv_rows
            ? ggml_flash_attn_ext_rows(ctx.get(), q, k, v, m, r, 1.0f/sqrtf((float)tc.hs), 0.0f, 0.0f)
            : ggml_flash_attn_ext(ctx.get(), q, k, v, m, 1.0f/sqrtf((float)tc.hs), 0.0f, 0.0f);
        if (!tc.use_kv_rows && tc.n_kv_max > 0) {
            ggml_flash_attn_ext_set_n_kv_max(out, tc.n_kv_max);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_set_name(out, "out");

        if (!ggml_backend_supports_op(backend, out) || !ggml_backend_supports_op(backend_cpu, out)) {
            continue;
        }

        ggml_backend_buffer_ptr buf_kv(ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv.get(), mapped_buft));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buf_kv || !buf) {
            printf("  FAIL %s: buffer allocation failed\n", var_str.c_str());
            n_fail++;
            n_run++;
            continue;
        }

        init_tensor_uniform(k0);
        if (!tc.v_is_k_view) {
            init_tensor_uniform(v0);
        }
        init_tensor_uniform(q);

        if (tc.use_kv_rows) {
            std::mt19937 gen(0x6B76);
            std::vector<int32_t> rows(tc.kv*tc.n_slices, -1);
            std::vector<int32_t> order(tc.n_cells);
            for (int64_t s = 0; s < tc.n_slices - tc.empty_slice; ++s) {
                for (int64_t i = 0; i < tc.n_cells; ++i) {
                    order[i] = (int32_t) i;
                }
                std::shuffle(order.begin(), order.end(), gen);
                const int64_t n_used = std::min<int64_t>(tc.n_cells, tc.kv - (s*37) % std::max<int64_t>(1, tc.kv/2));
                for (int64_t i = 0; i < n_used; ++i) {
                    rows[s*tc.kv + i] = order[i];
                }
            }
            ggml_backend_tensor_set(r, rows.data(), 0, rows.size()*sizeof(int32_t));

            std::vector<float> f(ggml_nelements(m));
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            for (int64_t s = 0; s < tc.n_slices; ++s) {
                for (int64_t j = 0; j < tc.nb; ++j) {
                    for (int64_t i = 0; i < tc.kv; ++i) {
                        const bool pad = rows[s*tc.kv + i] < 0;
                        const bool drop = (i + 3*j + 5*s) % 11 == 0;
                        f[(s*tc.nb + j)*tc.kv + i] = pad || drop ? -INFINITY : dis(gen);
                    }
                }
            }
            std::vector<ggml_fp16_t> h(f.size());
            ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
            ggml_backend_tensor_set(m, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
        } else if (m != nullptr) {
            if (tc.all_masked) {
                std::vector<float> f(ggml_nelements(m), -INFINITY);
                std::vector<ggml_fp16_t> h(f.size());
                ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
                ggml_backend_tensor_set(m, h.data(), 0, h.size()*sizeof(ggml_fp16_t));
            } else if (tc.mask_heads > 1) {
                std::vector<ggml_fp16_t> data(ggml_nelements(m));
                for (int64_t b = 0; b < m->ne[3]; ++b) {
                    for (int64_t h = 0; h < m->ne[2]; ++h) {
                        for (int64_t qi = 0; qi < m->ne[1]; ++qi) {
                            for (int64_t ki = 0; ki < m->ne[0]; ++ki) {
                                const int64_t idx = ((b*m->ne[2] + h)*m->ne[1] + qi)*m->ne[0] + ki;
                                const float bias = 0.125f*((ki + 3*qi + 5*h + 7*b) % 17 - 8);
                                data[idx] = ggml_fp32_to_fp16(ki < (h + 1)*tc.kv/tc.mask_heads ? bias : -INFINITY);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(m, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
            } else if (tc.n_kv_max > 0) {
                init_tensor_kq_mask_sparse(m, tc.n_kv_max);
            } else {
                init_tensor_kq_mask(m);
            }
        }

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);

        struct cmp_state {
            bool ok = true;
            double err = 0.0;
        } state;

        auto cb = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            GGML_UNUSED(index);
            auto * st = (cmp_state *) user_data;
            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);
            double max_abs = 0.0;
            double ref_norm = 0.0;
            for (size_t i = 0; i < f1.size(); ++i) {
                if (std::isnan(f1[i]) || std::isnan(f2[i]) || isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    st->ok = false;
                    return true;
                }
                max_abs = std::max<double>(max_abs, std::fabs(f1[i] - f2[i]));
                ref_norm += (double) f2[i] * f2[i];
            }
            if (ref_norm == 0.0) {
                st->err = max_abs;
                if (max_abs > 1e-6) {
                    st->ok = false;
                }
            } else {
                st->err = nmse(f2.data(), f1.data(), f1.size());
                if (st->err > 5e-4) {
                    st->ok = false;
                }
            }
            return true;
        };

        const ggml_tensor * test_node = out;
        if (set_max_scratch && tc.max_scratch_bytes > 0) {
            set_max_scratch(tc.max_scratch_bytes);
        }
        const bool cmp_ok = ggml_backend_compare_graph_backend(backend, backend_cpu, gf, cb, &state, &test_node, 1);
        if (set_max_scratch && tc.max_scratch_bytes > 0) {
            set_max_scratch(0);
        }
        if (!cmp_ok || !state.ok) {
            printf("  FAIL %s (err=%.9f)\n", var_str.c_str(), state.err);
            n_fail++;
        }
        n_run++;
    }

    if (n_run > 0) {
        printf("  CUDA_Mapped FLASH_ATTN_EXT: %d cases run, %d failed\n", n_run, n_fail);
    }

    return n_fail == 0;
}

static std::vector<std::unique_ptr<test_case>> make_test_cases(test_mode mode, const char * params_filter, const char * test_file_path) {
    std::vector<std::unique_ptr<test_case>> test_cases;

    if (test_file_path == nullptr) {
        switch (mode) {
        case MODE_TEST:
        case MODE_GRAD:
        case MODE_SUPPORT:
            test_cases = make_test_cases_eval();
            break;
        case MODE_PERF:
            test_cases = make_test_cases_perf();
            break;
        }
    } else {
        test_cases = make_test_cases_from_file(test_file_path);
    }

    if (params_filter != nullptr) {
        std::regex params_filter_regex(params_filter);
        test_cases.erase( std::remove_if(test_cases.begin(), test_cases.end(),
            [&](const std::unique_ptr<test_case> & tc) { return !std::regex_search(tc->vars(), params_filter_regex); }),
            test_cases.end());
    }

    if (mode == MODE_GRAD || mode == MODE_SUPPORT) {
        test_cases.erase(std::remove_if(test_cases.begin(), test_cases.end(),
            [](const std::unique_ptr<test_case> & tc) { return tc->run_whole_graph(); }),
            test_cases.end());
    }

    return test_cases;
}

static bool test_case_selected(const test_mode mode, const char * op_names_filter, const char * params_filter, const char * test_file_path) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };

    for (auto & tc : make_test_cases(mode, params_filter, test_file_path)) {
        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        ggml_context_ptr ctx_weights(tc->use_weight_context() ? ggml_init(params) : nullptr);

        tc->mode = mode;
        tc->gf   = ggml_new_graph(ctx.get());
        if (tc->matches_filter(tc->build_graph(ctx.get(), ctx_weights.get()), op_names_filter)) { return true; }
    }

    return false;
}

static bool test_backend(ggml_backend_t backend, ggml_backend_dev_t dev, test_mode mode, const char * op_names_filter, const char * params_filter,
                         printer * output_printer, const char * test_file_path, int parallel_workers, const bool must_run) {
    std::vector<std::unique_ptr<test_case>> test_cases = make_test_cases(mode, params_filter, test_file_path);

    if (mode == MODE_TEST) {
        ggml_backend_ptr backend_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
        if (backend_cpu == NULL) {
            test_operation_info info("", "", "CPU");
            info.set_error("backend", "Failed to initialize CPU backend");
            output_printer->print_operation(info);
            return false;
        }
        // Use reference implementation on the CPU backend for comparison
        using ggml_backend_cpu_set_use_ref_t = void (*)(ggml_backend_t, bool);
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu.get()));
        auto * set_use_ref = (ggml_backend_cpu_set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
        if (set_use_ref) {
            set_use_ref(backend_cpu.get(), true);
        }

        std::atomic<size_t> n_ok = 0;
        std::atomic<size_t> tests_run = 0;
        std::vector<std::string> failed_tests;
        std::mutex failed_tests_mutex;

        // Each worker grabs a chunk of cases at a time. The chunk shrinks as we
        // run out of work so that a few slow tests at the tail get spread across
        // workers instead of landing on one unlucky thread.
        constexpr size_t MAX_TESTS_PER_ITER = 100;
        std::atomic<size_t> test_idx = 0;

        const auto & next_chunk = [&](size_t & my_begin, size_t & my_end) {
            const size_t cur = test_idx.load(std::memory_order_relaxed);
            const size_t remaining = cur < test_cases.size() ? test_cases.size() - cur : 0;
            const size_t chunk = std::max<size_t>(1, std::min<size_t>(MAX_TESTS_PER_ITER, remaining / parallel_workers));
            my_begin = test_idx.fetch_add(chunk);
            my_end = std::min(my_begin + chunk, test_cases.size());
        };

        const auto & run_tests = [&](ggml_backend_t b, ggml_backend_t b_cpu) {
            size_t my_begin, my_end;
            next_chunk(my_begin, my_end);
            while (my_begin < test_cases.size()) {
                for (size_t i = my_begin; i < my_end; ++i) {
                    auto & test = test_cases[i];
                    test_status_t status = test->eval(b, b_cpu, op_names_filter, output_printer);
                    if (status == test_status_t::SKIPPED || status == test_status_t::NOT_SUPPORTED) { continue; }
                    tests_run++;
                    if (status == test_status_t::OK) {
                        n_ok++;
                    } else if (status == test_status_t::FAIL) {
                        std::lock_guard<std::mutex> guard(failed_tests_mutex);
                        failed_tests.push_back(test->current_op_name + "(" + test->vars() + ")");
                    }
                }
                next_chunk(my_begin, my_end);
            }
        };

        if (parallel_workers <= 1) {
            // Reuse the outer backend / backend_cpu so we don't pay an
            // extra CPU backend init.
            run_tests(backend, backend_cpu.get());
        } else {
            std::atomic<size_t> workers_started = 0;

            const auto & eval_worker = [&]() {
                ggml_backend_ptr b(ggml_backend_dev_init(dev, NULL));
                if (b == NULL) {
                    return;
                }

                ggml_backend_ptr b_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
                if (b_cpu == NULL) {
                    return;
                }

                if (set_use_ref) {
                    set_use_ref(b_cpu.get(), true);
                }
                workers_started++;
                run_tests(b.get(), b_cpu.get());
            };

            std::vector<std::thread> threads;
            threads.reserve(parallel_workers);
            for (int i = 0; i < parallel_workers; ++i) {
                threads.emplace_back(eval_worker);
            }
            for (auto & t : threads) {
                t.join();
            }

            if (workers_started == 0 && !test_cases.empty()) {
                return false;
            }
        }

        output_printer->print_summary(test_summary_info(n_ok, tests_run, false));
        output_printer->print_failed_tests(failed_tests);

        bool ran_any = true;
        if (tests_run == 0 && must_run) {
            printf("  no test case ran: the selected test cases are not supported\n");
            ran_any = false;
        }

        const bool slice_ok  = run_fa_vec_slice(backend, backend_cpu.get(), op_names_filter, params_filter, test_file_path);
        const bool mapped_ok = run_cuda_mapped_fa(backend, backend_cpu.get(), op_names_filter, params_filter, test_file_path);

        return n_ok == tests_run && slice_ok && mapped_ok && ran_any;
    }

    if (mode == MODE_GRAD) {
        size_t n_ok = 0;
        for (auto & test : test_cases) {
            if (test->eval_grad(backend, op_names_filter, output_printer)) { n_ok++; }
        }
        output_printer->print_summary(test_summary_info(n_ok, test_cases.size(), false));

        return n_ok == test_cases.size();
    }

    if (mode == MODE_PERF) {
        for (auto & test : test_cases) {
            test->eval_perf(backend, op_names_filter, output_printer);
        }
        return true;
    }

    if (mode == MODE_SUPPORT) {
        for (auto & test : test_cases) {
            test->eval_support(backend, op_names_filter, output_printer);
        }
        return true;
    }

    GGML_ABORT("fatal error");
}

static void list_all_ops() {
    printf("GGML operations:\n");
    std::set<std::string> all_ops;

    for (int i = 1; i < GGML_OP_COUNT; i++) {
        all_ops.insert(ggml_op_name((enum ggml_op)i));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    for (const auto & op : all_ops) {
        printf("  %s\n", op.c_str());
    }
    printf("\nTotal: %zu operations\n", all_ops.size());
}

static void show_test_coverage() {
    std::set<std::string> all_ops;
    for (int i = 1; i < GGML_OP_COUNT; i++) {
        auto op = (enum ggml_op)i;
        if (op == GGML_OP_VIEW      ||
            op == GGML_OP_RESHAPE   ||
            op == GGML_OP_PERMUTE   ||
            op == GGML_OP_TRANSPOSE ||
            op == GGML_OP_CONT      ||
            op == GGML_OP_GLU       ||
            op == GGML_OP_UNARY) {
            continue;
        }
        all_ops.insert(ggml_op_name(op));
    }
    for (int i = 0; i < GGML_UNARY_OP_COUNT; i++) {
        all_ops.insert(ggml_unary_op_name((enum ggml_unary_op)i));
    }
    for (int i = 0; i < GGML_GLU_OP_COUNT; i++) {
        all_ops.insert(ggml_glu_op_name((enum ggml_glu_op)i));
    }
    auto test_cases = make_test_cases_eval();
    // Filter out fusion cases
    test_cases.erase(
        std::remove_if(test_cases.begin(), test_cases.end(), [](const std::unique_ptr<test_case> & tc) {
            return tc->run_whole_graph();
        }),
        test_cases.end()
    );

    std::set<std::string> tested_ops;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };

    for (auto & test_case : test_cases) {
        ggml_context_ptr ctx(ggml_init(params));
        if (ctx) {
            test_case->mode = MODE_TEST;
            ggml_tensor * out = test_case->build_graph(ctx.get());
            if (out && out->op != GGML_OP_NONE) {
                if (out->op == GGML_OP_UNARY) {
                    tested_ops.insert(ggml_unary_op_name(ggml_get_unary_op(out)));
                } else if (out->op == GGML_OP_GLU) {
                    tested_ops.insert(ggml_glu_op_name(ggml_get_glu_op(out)));
                } else {
                    tested_ops.insert(ggml_op_name(out->op));
                }
            }
        }
    }
    std::set<std::string> covered_ops;
    std::set<std::string> uncovered_ops;
    for (const auto & op : all_ops) {
        if (tested_ops.count(op) > 0) {
            covered_ops.insert(op);
        } else {
            uncovered_ops.insert(op);
        }
    }

    printf("Operations covered by tests (%zu):\n", covered_ops.size());
    for (const auto & op : covered_ops) {
        printf("  ✓ %s\n", op.c_str());
    }
    printf("\nOperations without tests (%zu):\n", uncovered_ops.size());
    for (const auto & op : uncovered_ops) {
        printf("  ✗ %s\n", op.c_str());
    }

    printf("\nCoverage Summary:\n");
    printf("  Total operations: %zu\n", all_ops.size());
    printf("  Tested operations: %zu\n", covered_ops.size());
    printf("  Untested operations: %zu\n", uncovered_ops.size());
    printf("  Coverage: %.1f%%\n", (double)covered_ops.size() / all_ops.size() * 100.0);
}

static void usage(char ** argv) {
    printf("Usage: %s [mode] [options]\n\n", argv[0]);
    printf("Valid modes:\n");
    printf("  test     (default) compare with CPU backend for correctness\n");
    printf("  grad     compare gradients from backpropagation with method of finite differences\n");
    printf("  perf     performance evaluation\n");
    printf("  support  probe backend operation support\n\n");
    printf("Options:\n");
    printf("  -o <op|regex,..>            comma separated list of exact op names (as given by ggml_op_desc()),\n");
    printf("                              full test case strings, and/or regexes matched against the op name\n");
    printf("  -b <backend>                run tests on the given backend (e.g. CPU, MTL0, CUDA0)\n");
    printf("  -p <params regex>           filter test cases by a regex matched against their params\n");
    printf("  --output <console|sql|csv>  output format (default: console)\n");
    printf("  --list-ops                  list all available GGML operations\n");
    printf("  --show-coverage             show test coverage\n");
    printf("  --test-file <path>          read test operators from a test file generated by test-export-graph-ops\n");
    printf("  -j <n>                      run tests using <n> parallel worker threads (default: 1, test mode only)\n\n");
    printf("Examples:\n");
    printf("  %s -j 8\n", argv[0]);
    printf("  %s -o ADD,MUL_MAT\n", argv[0]);
    printf("  %s -o ADD -p 'type=f16.*perm1=0'\n", argv[0]);
    printf("  %s -b MTL0 -o 'DSV4.*'\n", argv[0]);
    printf("  %s -b CUDA0 -o 'ADD(type=f16,ne=[1,1,1,1],nr=[32,1,1,1],nf=1,perm1=0,src_overlap=0)'\n", argv[0]);
    printf("  %s perf -o 'MUL_MAT.*'\n", argv[0]);
}

int main(int argc, char ** argv) {
    test_mode mode = MODE_TEST;
    output_formats output_format = CONSOLE;
    const char * op_names_filter = nullptr;
    const char * backend_filter = nullptr;
    const char * params_filter = nullptr;
    const char * test_file_path = nullptr;
    int parallel_workers = test_parallel_workers(1);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "test") == 0) {
            mode = MODE_TEST;
        } else if (strcmp(argv[i], "perf") == 0) {
            mode = MODE_PERF;
        } else if (strcmp(argv[i], "grad") == 0) {
            mode = MODE_GRAD;
        } else if (strcmp(argv[i], "support") == 0) {
            mode = MODE_SUPPORT;
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 < argc) {
                op_names_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0) {
            if (i + 1 < argc) {
                backend_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-p") == 0) {
            if (i + 1 < argc) {
                params_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--output") == 0) {
            if (i + 1 < argc) {
                if (!output_format_from_str(argv[++i], output_format)) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--list-ops") == 0) {
            list_all_ops();
            return 0;
        } else if (strcmp(argv[i], "--show-coverage") == 0) {
            show_test_coverage();
            return 0;
        } else if (strcmp(argv[i], "--test-file") == 0) {
            if (i + 1 < argc) {
                test_file_path = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-j") == 0) {
            if (i + 1 < argc) {
                parallel_workers = atoi(argv[++i]);
                if (parallel_workers < 1) {
                    usage(argv);
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else {
            usage(argv);
            return 1;
        }
    }

    // load and enumerate backends
    ggml_backend_load_all();

    if (backend_filter != NULL) {
        bool found = false;
        std::string names;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            const char * name = ggml_backend_dev_name(ggml_backend_dev_get(i));
            found = found || strcmp(backend_filter, name) == 0;
            if (!names.empty()) { names += ", "; }
            names += name;
        }

        if (!found) {
            fprintf(stderr, "error: no device named '%s' (devices: %s)\n", backend_filter, names.c_str());
            return 1;
        }
    }

    if (!test_case_selected(mode, op_names_filter, params_filter, test_file_path)) {
        fprintf(stderr, "error: no test case matches the filters\n");
        return 1;
    }

    // Create printer for output format
    std::unique_ptr<printer> output_printer = create_printer(output_format);
    if (output_printer) {
        output_printer->print_header();
    }

    output_printer->print_testing_start(testing_start_info(ggml_backend_dev_count()));

    size_t n_ok = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        if (backend_filter != NULL && strcmp(backend_filter, ggml_backend_dev_name(dev)) != 0) {
            output_printer->print_backend_init(
                backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping"));
            n_ok++;
            continue;
        }

        if (backend_filter == NULL && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && mode != MODE_GRAD) {
            output_printer->print_backend_init(backend_init_info(
                i, ggml_backend_dev_count(), ggml_backend_dev_name(dev), true, "Skipping CPU backend"));
            n_ok++;
            continue;
        }

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, NULL));
        GGML_ASSERT(backend != NULL);

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(backend.get(), std::max<int>(1, N_THREADS/2));
        }

        size_t free, total;  // NOLINT
        ggml_backend_dev_memory(dev, &free, &total);
        output_printer->print_backend_init(backend_init_info(i, ggml_backend_dev_count(), ggml_backend_dev_name(dev),
                                                             false, "", ggml_backend_dev_description(dev),
                                                             total / 1024 / 1024, free / 1024 / 1024, true));

        bool ok = test_backend(backend.get(), dev, mode, op_names_filter, params_filter, output_printer.get(), test_file_path, parallel_workers, backend_filter != NULL);

        if (ok) { n_ok++; }
        output_printer->print_backend_status(backend_status_info(ggml_backend_name(backend.get()), ok ? test_status_t::OK : test_status_t::FAIL));
    }

    ggml_quantize_free();

    if (output_printer) {
        output_printer->print_footer();
    }

    output_printer->print_overall_summary(
        overall_summary_info(n_ok, ggml_backend_dev_count(), n_ok == ggml_backend_dev_count()));

    if (n_ok != ggml_backend_dev_count()) {
        return 1;
    }

    return 0;
}

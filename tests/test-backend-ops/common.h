#pragma once

// This file declares common test helpers.

#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

extern const std::array<ggml_type, 30> all_types;

extern const std::array<ggml_type, 12> base_types;

#ifdef __EMSCRIPTEN__
#   define N_THREADS 1
#else
unsigned test_hardware_concurrency();
#   define N_THREADS test_hardware_concurrency()
#endif

int test_parallel_workers(int default_workers);

void init_tensor_uniform(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f);
void init_tensor_kq_mask(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f);
void init_tensor_kq_mask_sparse(ggml_tensor * tensor, int64_t n_kv_max);
void init_tensor_tril(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f);
std::vector<float> tensor_to_float(const ggml_tensor * t);
double nmse(const float * a, const float * b, size_t n);
template <typename T>
double jdst(const T * a, const T * b, size_t n);
double mean_abs_asymm(const float * a, const float * b, const size_t n, const std::vector<float> & expected_vals);

// utils for printing the variables of the test cases

std::string var_to_str(const std::string & x);
std::string var_to_str(ggml_type type);
std::string var_to_str(ggml_prec prec);
std::string var_to_str(ggml_op_pool pool);
std::string var_to_str(ggml_scale_mode mode);
std::string var_to_str(const std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> & params);

template<typename T>
static inline std::string var_to_str(const T & x) {
    return std::to_string(x);
}

template<typename T, size_t N>
static inline std::string var_to_str(const T (&x)[N]) {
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
static inline std::string var_to_str(const std::array<T, N> & x) {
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

bool ggml_is_view_op(enum ggml_op op);

bool backend_has_feature(ggml_backend_t backend, const char * feature_name);

enum test_mode {
    MODE_TEST,
    MODE_PERF,
    MODE_GRAD,
    MODE_SUPPORT,
};

// Output format support similar to llama-bench
enum output_formats { CONSOLE, SQL, CSV };

const char * output_format_str(output_formats format);
bool output_format_from_str(const std::string & s, output_formats & format);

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

    test_result();
    test_result(const std::string & backend_name, const std::string & op_name, const std::string & op_params,
                const std::string & test_mode, bool supported, bool passed, const std::string & error_message = "",
                double time_us = 0.0, double flops = 0.0, double bandwidth_gb_s = 0.0, size_t memory_kb = 0,
                int n_runs = 0, const std::string & device_description = "", const std::string & backend_reg_name = "");

    static const std::vector<std::string> & get_fields();

    enum field_type { STRING, BOOL, INT, FLOAT };

    static field_type get_field_type(const std::string & field);

    std::vector<std::string> get_values() const;
};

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
                        test_status_t status = test_status_t::OK, const std::string & failure_reason = "");

    void set_error(const std::string & component, const std::string & details);
    void set_gradient_info(int64_t index, const std::string & param_name, float value);
    void set_maa_error(double error, double threshold);
    void set_compare_failure();
    void set_large_tensor_skip();
};

struct test_summary_info {
    size_t tests_passed;
    size_t tests_total;
    bool   is_backend_summary = false;  // true for backend summary, false for test summary

    test_summary_info() = default;

    test_summary_info(size_t tests_passed, size_t tests_total, bool is_backend_summary = false);
};

struct testing_start_info {
    size_t device_count;

    testing_start_info() = default;

    testing_start_info(size_t device_count);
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
                      size_t memory_total_mb = 0, size_t memory_free_mb = 0, bool has_memory_info = false);
};

struct backend_status_info {
    std::string   backend_name;
    test_status_t status;

    backend_status_info() = default;

    backend_status_info(const std::string & backend_name, test_status_t status);
};

struct overall_summary_info {
    size_t backends_passed;
    size_t backends_total;
    bool   all_passed;

    overall_summary_info() = default;

    overall_summary_info(size_t backends_passed, size_t backends_total, bool all_passed);
};

struct printer {
    virtual ~printer() {}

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

std::unique_ptr<printer> create_printer(output_formats format);

std::vector<std::string_view> op_filter_entries(const char * op_names_filter);
bool op_filter_entry_matches(std::string_view entry, std::string_view op_name);

// Test groups: every test case lives in the file of its group, tests/test-backend-ops/<group>.cpp.
// A test that checks a fused graph (run_whole_graph()) belongs in fusion.cpp. Any other test
// belongs in the group of the op of its output tensor (the op that -o matches). A test whose
// cases do not all fall in one group overrides test_case::group(). `test-backend-ops
// --check-groups` (a ctest) fails when a test is registered from the wrong file.
enum test_group {
    TEST_GROUP_GEMM,
    TEST_GROUP_CONV,
    TEST_GROUP_ATTENTION,
    TEST_GROUP_RECURRENT,
    TEST_GROUP_FUSION,
    TEST_GROUP_OTHER,
    TEST_GROUP_COUNT,
};

const char * test_group_name(test_group group);

// when adding a ggml op: list it here if its tests belong in a group other than TEST_GROUP_OTHER,
// then update the count
static_assert(GGML_OP_COUNT == 101, "GGML_OP_COUNT changed: check the group of the new op in test_op_group()");

test_group test_op_group(ggml_op op);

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

    static bool is_htp_backend(ggml_backend_t backend);

    virtual double max_nmse_err() {
        return 1e-7;
    }

    virtual double max_nmse_err(ggml_backend_t backend);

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

    virtual void initialize_tensors(ggml_context * ctx);

    // re-draw data-dependent inputs between timed perf iterations
    virtual void reinit_perf_iter(ggml_context * ctx) {
        GGML_UNUSED(ctx);
    }

    virtual size_t op_size(ggml_tensor * t);

    virtual uint64_t op_flops(ggml_tensor * t) {
        GGML_UNUSED(t);
        return 0;
    }

    virtual bool run_whole_graph() { return false; }

    virtual bool supports_backend(ggml_backend_t backend) {
        GGML_UNUSED(backend);
        return true;
    }
    // the output must be the same in each run on the same backend
    virtual bool deterministic(ggml_backend_t backend) {
        GGML_UNUSED(backend);
        return false;
    }
    virtual bool same_output(ggml_tensor * t1, ggml_tensor * t2);
    virtual std::vector<ggml_tensor *> fusion_test_nodes() { return {}; }
    virtual bool use_weight_context() { return false; }

    ggml_cgraph * gf = nullptr;
    ggml_cgraph * gb = nullptr;

    // the group whose file registered this test, set by make_test_cases_eval/perf
    test_group registered_group = TEST_GROUP_COUNT;

    // the group, and so the file, this test belongs to: see test_group
    virtual test_group group(ggml_tensor * out) {
        return run_whole_graph() ? TEST_GROUP_FUSION : test_op_group(out->op);
    }

    static const int sentinel_size = 1024;

    test_mode mode = MODE_TEST;

    std::vector<ggml_tensor *> sentinels;

    std::string current_op_name;
    bool contains_f16 = false;

    // Used by the WebGPU backend to relax error thresholds on ops on f16 tensors
    void check_for_f16_tensor(ggml_context * ctx);

    void add_sentinel(ggml_context * ctx);

    // hijack ggml_new_tensor to add sentinels after each tensor to check for overflows in the backend

    ggml_tensor * ggml_new_tensor(ggml_context * ctx, ggml_type type, int n_dims, const int64_t * ne);

    ggml_tensor * ggml_new_tensor_1d(ggml_context * ctx, ggml_type type, int64_t ne0);

    ggml_tensor * ggml_new_tensor_2d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1);

    ggml_tensor * ggml_new_tensor_3d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2);

    ggml_tensor * ggml_new_tensor_4d(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

    // Checks an op against the test filter, which is a comma separated list of OP names, regexes, or specific variations
    bool matches_filter(ggml_tensor * op, const char * op_names_filter);

    test_status_t eval(ggml_backend_t backend1,
                       ggml_backend_t backend2,
                       const char *   op_names_filter,
                       printer *      output_printer);

    bool eval_perf(ggml_backend_t backend, const char * op_names_filter, printer * output_printer);

    bool eval_support(ggml_backend_t backend, const char * op_names_filter, printer * output_printer);

    bool eval_grad(ggml_backend_t backend, const char * op_names_filter, printer * output_printer);
};

// the test cases of each group, defined in tests/test-backend-ops/<group>.cpp
using test_cases_t = std::vector<std::unique_ptr<test_case>>;

void add_eval_cases_gemm     (test_cases_t & test_cases);
void add_eval_cases_conv     (test_cases_t & test_cases);
void add_eval_cases_attention(test_cases_t & test_cases);
void add_eval_cases_recurrent(test_cases_t & test_cases);
void add_eval_cases_fusion   (test_cases_t & test_cases);
void add_eval_cases_other    (test_cases_t & test_cases);

void add_perf_cases_gemm     (test_cases_t & test_cases);
void add_perf_cases_conv     (test_cases_t & test_cases);
void add_perf_cases_attention(test_cases_t & test_cases);
void add_perf_cases_recurrent(test_cases_t & test_cases);
void add_perf_cases_fusion   (test_cases_t & test_cases);
void add_perf_cases_other    (test_cases_t & test_cases);

// FA vec (Q,NE) forced-config slice on Metal, in attention.cpp
bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * op_names_filter, const char * params_filter, const char * test_file_path);

void init_set_rows_row_ids(ggml_tensor * t, int num_rows);

// set some ids to -1, so that MUL_MAT_ID and ADD_ID skip those slots
// every 4th row skips all of its slots, the other rows skip only some of them
void mask_skipped_ids(std::vector<int32_t> & ids, int64_t row);

// true if any node of the given op requests 8-bit src1 (GGML_PREC_Q8)
bool graph_mul_mat_hi_prec_act(ggml_cgraph * gf, ggml_op op);

void init_mul_mat_id_ids(ggml_context * ctx, int n_mats, bool skip = false);

void init_mul_mat_id_tensors(ggml_context * ctx, int n_mats, bool skip = false);

// GGML_OP_TOP_K
struct test_top_k : public test_case {
    // lives in other.cpp, its fused cases too
    test_group group(ggml_tensor *) override { return TEST_GROUP_OTHER; }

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
            int k = 4, bool ties = false);

    double max_err() override {
        return 0.0;
    }

    // When there are ties, only validate the final result.
    // The logic in err can't handle the sentinel tensors.
    bool run_whole_graph() override { return ties; }

    // the backends may break ties in different ways, but each backend must break them in the same way in each run
    bool deterministic(ggml_backend_t backend) override;

    // the order in a row is not specified, so compare the sets
    bool same_output(ggml_tensor * t1, ggml_tensor * t2) override;

    double err(const float * a, const float * b, size_t n) override;

    ggml_tensor * build_graph(ggml_context * ctx) override;

    void initialize_tensors(ggml_context * ctx) override;
};

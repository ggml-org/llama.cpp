#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>

static const char * g_expected_assert = NULL;

static void abort_callback(const char * message) {
    _exit(g_expected_assert && strstr(message, g_expected_assert) ? 42 : 43);
}

static bool run_in_child(void (*fn)(), const char * expected_assert, int expected_status) {
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return false;
    }
    if (pid == 0) {
        g_expected_assert = expected_assert;
        ggml_set_abort_callback(abort_callback);
        fn();
        _exit(0);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        perror("waitpid");
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == expected_status;
}

static bool expect_clean_abort(void (*fn)(), const char * expected_assert) {
    return run_in_child(fn, expected_assert, 42);
}

static void run_flash_attn_zero_head() {
    struct ggml_init_params params = { 32u << 20, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 2, 1);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 2, 0);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 2, 0);
    ggml_flash_attn_ext(ctx, q, k, v, NULL, 0.125f, 0.0f, 0.0f);
    ggml_free(ctx);
}

static void run_flash_attn_zero_slice() {
    struct ggml_init_params params = { 32u << 20, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 2, 1, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 2, 1, 0);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 2, 1, 0);
    ggml_flash_attn_ext(ctx, q, k, v, NULL, 0.125f, 0.0f, 0.0f);
    ggml_free(ctx);
}

static void run_mul_mat_zero_head() {
    struct ggml_init_params params = { 32u << 20, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 0);
    struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 1);
    ggml_mul_mat(ctx, a, b);
    ggml_free(ctx);
}
#endif

struct mul_mat_zero_case {
    const char * name;
    int64_t a[4];
    int64_t b[4];
    int64_t out[4];
};

struct flash_attn_zero_case {
    const char * name;
    int64_t q_ne2;
    int64_t q_ne3;
    int64_t kv_ne2;
    int64_t kv_ne3;
    int64_t out[4];
};

static bool run_graph(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * gf, const char * name) {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "FAIL: %s: allocation failed\n", name);
        return false;
    }
    const ggml_status status = ggml_backend_graph_compute(backend, gf);
    ggml_backend_buffer_free(buf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: %s: graph compute failed: %s\n", name, ggml_status_to_string(status));
        return false;
    }
    return true;
}

static bool run_mul_mat_zero_case(ggml_backend_t backend, const mul_mat_zero_case & c) {
    struct ggml_init_params params = { 32u << 20, NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    // keep the context non-empty so the backend allocates a buffer for the all-empty cases
    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.a[0], c.a[1], c.a[2], c.a[3]);
    struct ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.b[0], c.b[1], c.b[2], c.b[3]);
    struct ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    if (!out || out->op != GGML_OP_MUL_MAT ||
        out->ne[0] != c.out[0] || out->ne[1] != c.out[1] || out->ne[2] != c.out[2] || out->ne[3] != c.out[3]) {
        fprintf(stderr, "FAIL: mul_mat %s: unexpected output shape\n", c.name);
        ggml_free(ctx);
        return false;
    }
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const bool ok = run_graph(backend, ctx, gf, c.name);
    ggml_free(ctx);
    return ok;
}

static bool run_flash_attn_zero_case(ggml_backend_t backend, const flash_attn_zero_case & c) {
    struct ggml_init_params params = { 32u << 20, NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    // keep the context non-empty so the backend allocates a buffer for the all-empty cases
    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 2, c.q_ne2, c.q_ne3);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 2, c.kv_ne2, c.kv_ne3);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 2, c.kv_ne2, c.kv_ne3);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, NULL, 0.125f, 0.0f, 0.0f);
    if (!out || out->op != GGML_OP_FLASH_ATTN_EXT ||
        out->ne[0] != c.out[0] || out->ne[1] != c.out[1] || out->ne[2] != c.out[2] || out->ne[3] != c.out[3]) {
        fprintf(stderr, "FAIL: flash_attn_ext %s: unexpected output shape\n", c.name);
        ggml_free(ctx);
        return false;
    }
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const bool ok = run_graph(backend, ctx, gf, c.name);
    ggml_free(ctx);
    return ok;
}

int main() {
    int n_failed = 0;

#ifndef _WIN32
    const char * assert_attn = "GGML_ASSERT(ggml_can_mul_mat(k, q)) failed";
    const char * assert_mul  = "GGML_ASSERT(ggml_can_mul_mat(a, b)) failed";

    struct {
        const char * name;
        void (*fn)();
        const char * expected_assert;
    } abort_cases[] = {
        { "flash_attn_ext zero head count", run_flash_attn_zero_head, assert_attn },
        { "flash_attn_ext zero slice count", run_flash_attn_zero_slice, assert_attn },
        { "mul_mat zero broadcast head count", run_mul_mat_zero_head, assert_mul },
    };

    for (const auto & c : abort_cases) {
        if (!expect_clean_abort(c.fn, c.expected_assert)) {
            fprintf(stderr, "FAIL: %s did not reach expected GGML_ABORT\n", c.name);
            n_failed++;
        }
    }
#endif

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!backend) {
        fprintf(stderr, "FAIL: CPU backend unavailable\n");
        return 1;
    }

    static const mul_mat_zero_case mul_mat_cases[] = {
        { "dim2 both zero",        { 32, 4, 0, 1 }, { 32, 5, 0, 2 }, { 4, 5, 0, 2 } },
        { "dim3 both zero",        { 32, 4, 2, 0 }, { 32, 5, 4, 0 }, { 4, 5, 4, 0 } },
        { "dim2 and dim3 zero",    { 32, 4, 0, 0 }, { 32, 5, 0, 0 }, { 4, 5, 0, 0 } },
        { "zero output rows",      { 32, 0, 1, 1 }, { 32, 5, 1, 1 }, { 0, 5, 1, 1 } },
        { "right dim2 zero",       { 32, 4, 1, 1 }, { 32, 5, 0, 1 }, { 4, 5, 0, 1 } },
        { "right dim3 zero",       { 32, 4, 1, 1 }, { 32, 5, 1, 0 }, { 4, 5, 1, 0 } },
    };
    for (const auto & c : mul_mat_cases) {
        if (!run_mul_mat_zero_case(backend, c)) {
            n_failed++;
        }
    }

    static const flash_attn_zero_case flash_attn_cases[] = {
        { "head dim both zero", 0, 1, 0, 1, { 64, 0, 2, 1 } },
        { "query head zero",    0, 1, 4, 1, { 64, 0, 2, 1 } },
        { "slice dim both zero", 2, 0, 2, 0, { 64, 2, 2, 0 } },
    };
    for (const auto & c : flash_attn_cases) {
        if (!run_flash_attn_zero_case(backend, c)) {
            n_failed++;
        }
    }

    ggml_backend_free(backend);

    if (n_failed == 0) {
        printf("ok\n");
    }
    return n_failed == 0 ? 0 : 1;
}

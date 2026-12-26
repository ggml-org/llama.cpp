// test-get-rows-back.cpp: ggml_get_rows_back must abort when the gradient has fewer rows than there are indices.
//
// Each backend reads row i of the gradient for every index i in b. ggml_abort is fatal, so the test catches it with setjmp.
//
// ref: https://github.com/ggml-org/llama.cpp/issues/35347

#include "ggml.h"

#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>

static jmp_buf g_abort_jmp;
static char    g_abort_message[2048];

[[noreturn]] static void on_abort(const char * message) {
    snprintf(g_abort_message, sizeof(g_abort_message), "%s", message);
    longjmp(g_abort_jmp, 1);
}

static bool get_rows_back_aborts(int64_t ncols, int64_t grad_rows, int64_t n_ids) {
    ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * grad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, grad_rows);
    ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    ggml_tensor * ref  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, 2);

    g_abort_message[0] = 0;

    bool aborted;
    ggml_abort_callback_t prev_cb = ggml_set_abort_callback(on_abort);
    if (setjmp(g_abort_jmp) == 0) {
        ggml_get_rows_back(ctx, grad, ids, ref);
        aborted = false;
    } else {
        aborted = true;
    }
    ggml_set_abort_callback(prev_cb);

    ggml_free(ctx);
    return aborted;
}

static bool check_abort(const char * name, int64_t ncols, int64_t grad_rows, int64_t n_ids, bool expect_abort) {
    const bool aborted = get_rows_back_aborts(ncols, grad_rows, n_ids);
    if (aborted != expect_abort) {
        fprintf(stderr, "%s: expected %s, got %s\n", name,
                expect_abort ? "an abort" : "no abort",
                aborted ? "an abort" : "no abort");
        if (aborted) {
            fprintf(stderr, "abort message: %s\n", g_abort_message);
        }
        return false;
    }
    if (aborted && strstr(g_abort_message, "GGML_ASSERT(a->ne[1] >= b->ne[0])") == nullptr) {
        fprintf(stderr, "%s: unexpected abort message: %s\n", name, g_abort_message);
        return false;
    }
    return true;
}

int main() {
    int ret = 0;

    if (!check_abort("one row short", 4, 3, 4, true)) {
        ret = 1;
    }
    if (!check_abort("issue reproducer shape", 256, 1, 4096, true)) {
        ret = 1;
    }
    if (!check_abort("as many gradient rows as indices", 4, 4, 4, false)) {
        ret = 1;
    }
    if (!check_abort("more gradient rows than indices", 4, 6, 4, false)) {
        ret = 1;
    }

    if (ret == 0) {
        printf("ok\n");
    }
    return ret;
}

#include "ggml.h"
#include "ggml-cpu.h"

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

static void run_mul_mat(int64_t k) {
    ggml_init_params ip = {
        /*.mem_size   =*/ 4u << 20,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, 4);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  k, 2);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, c);
    ggml_graph_compute_with_ctx(ctx, g, 1);
    ggml_free(ctx);
}

int main(void) {
    run_mul_mat(32);

#ifndef _WIN32
    const pid_t pid = fork();
    if (pid == 0) {
        run_mul_mat(33);
        _exit(1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) {
        return 1;
    }
#endif

    return 0;
}

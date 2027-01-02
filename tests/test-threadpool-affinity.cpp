#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <sched.h>
#include <thread>

static void check_affinity(ggml_tensor *, const ggml_tensor *, int ith, int, void * data) {
    GGML_ASSERT(ith == 0);
    GGML_ASSERT(sched_getaffinity(0, sizeof(cpu_set_t), static_cast<cpu_set_t *>(data)) == 0);
}

int main() {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || CPU_COUNT(&allowed) < 2) {
        return 77;
    }

    int cpu = 0;
    while (cpu < GGML_MAX_N_THREADS && cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed)) {
        ++cpu;
    }
    if (cpu == GGML_MAX_N_THREADS || cpu == CPU_SETSIZE) {
        return 77;
    }

    auto params = ggml_threadpool_params_default(1);
    params.cpumask[cpu] = true;

    cpu_set_t observed;
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, false });
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_build_forward_expand(graph, ggml_map_custom1(ctx, input, check_affinity, 1, &observed));

    // Create and use the pool on another thread so this caller keeps its original mask.
    ggml_threadpool_t pool = nullptr;
    std::thread creator([&]() {
        pool = ggml_threadpool_new(&params);
        auto plan = ggml_graph_plan(graph, 1, pool);
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    });
    creator.join();

    cpu_set_t expected = observed;
    auto plan = ggml_graph_plan(graph, 1, pool);
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    ggml_threadpool_free(pool);
    ggml_free(ctx);

    if (CPU_COUNT(&expected) != 1 || !CPU_ISSET(cpu, &expected)) {
        return 77; // The OS did not allow pinning the creator.
    }
    if (!CPU_EQUAL(&observed, &expected)) {
        fprintf(stderr, "worker 0 did not retain the pool mask on the second caller (expected CPU %d)\n", cpu);
        return 1;
    }
    return 0;
}

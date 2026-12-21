#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

using allocation_deps = std::vector<std::pair<ggml_tensor *, ggml_tensor *>>;

// Independent metadata must not cause an early join or shorten its owner's lifetime.
static bool check_metadata(ggml_backend_dev_t device, bool reshape, bool unrelated, bool probe = false) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    GGML_ASSERT(backend && backend->iface.graph_optimize);
    ggml_init_params init = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(init);
    GGML_ASSERT(ctx);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
    ggml_tensor * owner = ggml_dup(ctx, input);
    ggml_build_forward_expand(graph, owner);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_tensor * root = ggml_rms_norm(ctx, x, 1e-6f);
    ggml_set_name(root, "attn_norm.metadata");
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 512);
    ggml_tensor * q = ggml_dup(ctx, root);
    ggml_build_forward_expand(graph, q);
    if (unrelated) {
        ggml_build_forward_expand(graph, ggml_scale(ctx, input, 2.0f));
    }
    ggml_tensor * k = ggml_mul_mat(ctx, weights, root);
    ggml_tensor * metadata = ggml_view_1d(ctx, owner, 512, 0);
    if (reshape) {
        metadata = ggml_reshape_2d(ctx, metadata, 512, 1);
    }
    if (probe) {
        metadata = ggml_scale(ctx, k, 2.0f);
    }
    ggml_tensor * k2 = ggml_add(ctx, k, metadata);
    ggml_build_forward_expand(graph, k2);
    ggml_tensor * v = ggml_mul_mat(ctx, weights, root);
    ggml_tensor * v2 = ggml_dup(ctx, v);
    ggml_build_forward_expand(graph, v2);
    ggml_tensor * join = ggml_concat(ctx, q, k2, 0);
    ggml_build_forward_expand(graph, ggml_concat(ctx, join, v2, 0));

    const std::vector<ggml_tensor *> before(graph->nodes, graph->nodes + graph->n_nodes);
    allocation_deps deps;
    ggml_backend_graph_optimize_params params = {};
    params.user_data = &deps;
    params.add_alloc_dep = [](void * data, ggml_tensor * tensor, ggml_tensor * until) {
        static_cast<allocation_deps *>(data)->emplace_back(tensor, until);
    };
    params.add_scratch = [](void *, size_t, ggml_tensor *, ggml_tensor *) -> ggml_tensor * {
        GGML_ABORT("unexpected scratch allocation");
    };
    backend->iface.graph_optimize(backend, graph, &params);
    std::vector<ggml_tensor *> after(graph->nodes, graph->nodes + graph->n_nodes);
    bool ok;
    if (probe) {
        ok = after != before || q->buffer != nullptr;
    } else if (unrelated) {
        ok = after == before && deps.empty();
    } else {
        const auto position = [&](ggml_tensor * tensor) {
            return std::find(after.begin(), after.end(), tensor) - after.begin();
        };
        ok = std::find(deps.begin(), deps.end(), std::make_pair(owner, join)) != deps.end();
        for (size_t i = 0; i < after.size(); ++i) {
            for (ggml_tensor * src : after[i]->src) {
                const auto pos = position(src);
                ok &= pos == (ptrdiff_t) after.size() || pos < (ptrdiff_t) i;
            }
        }
        std::vector<ggml_tensor *> sorted = before;
        std::sort(sorted.begin(), sorted.end(), std::less<ggml_tensor *>());
        std::sort(after.begin(), after.end(), std::less<ggml_tensor *>());
        ok &= sorted == after;
    }
    if (!probe) {
        std::printf("%s metadata, unrelated compute %d: %s\n", reshape ? "VIEW/RESHAPE" : "VIEW", unrelated, ok ? "OK" : "FAIL");
    }
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

int main() {
    const char * enabled = std::getenv("GGML_CUDA_GRAPH_OPT");
    if (!enabled || std::strcmp(enabled, "1") != 0 || std::getenv("GGML_CUDA_DISABLE_GRAPHS")) {
        std::fprintf(stderr, "Requires GGML_CUDA_GRAPH_OPT=1 and graphs enabled\n");
        return 1;
    }
    ggml_backend_load_all();
    int tested = 0;
    int failures = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
        if (std::strcmp(name, "CUDA") != 0 && std::strcmp(name, "ROCm") != 0) {
            continue;
        }
        // The metadata-free control also works before this regression fix.
        if (!check_metadata(device, false, false, true)) {
            std::fprintf(stderr, "SKIP: %s concurrent planner unavailable\n", ggml_backend_dev_name(device));
            continue;
        }
        ++tested;
        std::printf("Backend: %s\n", ggml_backend_dev_name(device));
        for (bool reshape : {false, true}) {
            failures += !check_metadata(device, reshape, false);
            failures += !check_metadata(device, reshape, true);
        }
    }
    if (!tested) {
        std::fprintf(stderr, "SKIP: no CUDA/HIP graph optimizer\n");
        return 77;
    }
    return failures ? 1 : 0;
}

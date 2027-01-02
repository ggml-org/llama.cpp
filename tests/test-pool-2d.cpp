#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <initializer_list>

static ggml_tensor * make_view(ggml_context * ctx, ggml_type type, int n, bool permute) {
    ggml_tensor * base = ggml_new_tensor_4d(ctx, type, n + 1, n, 2, 2);
    for (int i = 0; i < ggml_nelements(base); ++i) {
        ggml_set_f32_1d(base, i, (i * 17) % 53 - 26);
    }

    ggml_tensor * view = ggml_view_4d(ctx, base, n, n, 2, 2, base->nb[1], base->nb[2], base->nb[3], base->nb[0]);
    return permute ? ggml_permute(ctx, view, 1, 0, 3, 2) : view;
}

static bool check(ggml_op_pool op, ggml_type type, bool permute) {
    ggml_context * ctx = ggml_init({ 4*1024*1024, nullptr, false });
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_tensor * x = make_view(ctx, type, 3, permute);
    ggml_tensor * g = make_view(ctx, GGML_TYPE_F32, 2, permute);
    ggml_tensor * xc = ggml_cont(ctx, x);
    ggml_tensor * gc = ggml_cont(ctx, g);

    auto compare = [&](ggml_tensor * a, ggml_tensor * b) {
        ggml_build_forward_expand(graph, a);
        ggml_build_forward_expand(graph, b);
        if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS) {
            return false;
        }
        for (int i = 0; i < ggml_nelements(a); ++i) {
            if (ggml_get_f32_1d(a, i) != ggml_get_f32_1d(b, i)) {
                fprintf(stderr, "%s op=%d type=%s permute=%d index=%d\n",
                        ggml_op_name(a->op), op, ggml_type_name(type), permute, i);
                return false;
            }
        }
        return true;
    };

    bool ok = compare(ggml_pool_2d(ctx, x, op, 2, 2, 1, 1, 0, 0),
                      ggml_pool_2d(ctx, xc, op, 2, 2, 1, 1, 0, 0));
    if (type == GGML_TYPE_F32 || op == GGML_OP_POOL_AVG) {
        ok &= compare(ggml_pool_2d_back(ctx, g, x, op, 2, 2, 1, 1, 0, 0),
                      ggml_pool_2d_back(ctx, gc, xc, op, 2, 2, 1, 1, 0, 0));
    }
    ggml_free(ctx);
    return ok;
}

int main() {
    bool ok = true;
    for (auto op : { GGML_OP_POOL_MAX, GGML_OP_POOL_AVG }) {
        for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            for (bool permute : { false, true }) {
                ok &= check(op, type, permute);
            }
        }
    }
    return ok ? 0 : 1;
}

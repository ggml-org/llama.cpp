#include "ggml-cpp.h"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <vector>

static bool test_capability(ggml_backend_dev_t dev, size_t max_pitch) {
    ggml_context_ptr ctx(ggml_init({64 * ggml_tensor_overhead(), nullptr, true}));
    ggml_context * c = ctx.get();
    ggml_tensor * a = ggml_new_tensor_1d(c, GGML_TYPE_I64, 4096);
    ggml_tensor * b = ggml_new_tensor_2d(c, GGML_TYPE_I64, 32, 64);
    ggml_tensor * padded = ggml_view_2d(c, a, 32, 64, 320, 8);

    bool ok = true;
    auto check = [&](const char * name, ggml_tensor * src, ggml_tensor * dst, bool expected) {
        ggml_tensor * op = ggml_cpy(c, src, dst);
        if (ggml_backend_dev_supports_op(dev, op) != expected) {
            fprintf(stderr, "%s: expected supports_op=%d\n", name, expected);
            ok = false;
        }
    };
    check("pitched source", padded, b, true);
    check("pitched destination", b, padded, true);
    check("overlap", padded, ggml_view_2d(c, a, 32, 64, 320, 16), false);
    check("transpose", ggml_transpose(c, b), ggml_new_tensor_2d(c, GGML_TYPE_I64, 64, 32), false);
    check("irregular", ggml_view_3d(c, a, 19, 9, 3, 192, 1928, 8), ggml_new_tensor_3d(c, GGML_TYPE_I64, 19, 9, 3), false);
    check("conversion", padded, ggml_new_tensor_2d(c, GGML_TYPE_I32, 32, 64), false);
    check("reshape", padded, ggml_reshape_2d(c, b, 64, 32), false);

    // Only create metadata for the two rows at the device pitch limit.
    ggml_tensor * storage = ggml_new_tensor_1d(c, GGML_TYPE_I64, max_pitch / sizeof(int64_t) + 4);
    ggml_tensor * two_rows = ggml_new_tensor_2d(c, GGML_TYPE_I64, 2, 2);
    ggml_tensor * at_limit = ggml_view_2d(c, storage, 2, 2, max_pitch, 0);
    ggml_tensor * over_limit = ggml_view_2d(c, storage, 2, 2, max_pitch + 1, 0);
    check("source at limit", at_limit, two_rows, true);
    check("destination at limit", two_rows, at_limit, true);
    check("source over limit", over_limit, two_rows, false);
    check("destination over limit", two_rows, over_limit, false);
    return ok;
}

static bool test_copy(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    ggml_tensor * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 9);
    ggml_tensor * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 12);
    ggml_tensor * src = ggml_view_2d(ctx.get(), a, 3, 2, 5 * sizeof(int64_t), sizeof(int64_t));
    ggml_tensor * dst = ggml_view_2d(ctx.get(), b, 3, 2, 6 * sizeof(int64_t), 2 * sizeof(int64_t));
    ggml_tensor * op = ggml_cpy(ctx.get(), src, dst);
    if (!ggml_backend_supports_op(backend, op)) {
        return false;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, op);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    const uint64_t sentinel = UINT64_C(0xa5a5a5a5a5a5a5a5);
    std::vector<uint64_t> input(9), actual(12, sentinel), expected = actual;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = UINT64_C(0xfedcba9876543210) + i;
    }
    for (size_t row = 0; row < 2; ++row) {
        for (size_t col = 0; col < 3; ++col) {
            expected[2 + 6 * row + col] = input[1 + 5 * row + col];
        }
    }
    ggml_backend_tensor_set(a, input.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, actual.data(), 0, ggml_nbytes(b));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(b, actual.data(), 0, ggml_nbytes(b));
    return actual == expected;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) {
        return 77;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !test_capability(dev, prop.memPitch)) {
        return 1;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    return backend && test_copy(backend.get()) ? 0 : 1;
}

// A single live weight per output gives an exact FP32 oracle for FP16 activations.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <vector>

static bool check(ggml_backend_t backend, bool routed) {
    const int k = 256, rows = 16, tokens = routed ? 32 : 33, experts = routed ? 2 : 1;
    auto * ctx = ggml_init({ggml_graph_overhead() + 4 * ggml_tensor_overhead(), nullptr, true});
    GGML_ASSERT(ctx);
    auto * a = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, k, rows, experts);
    auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, routed ? 1 : tokens, routed ? tokens : 1);
    auto * ids = routed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, tokens) : nullptr;
    auto * out = routed ? ggml_mul_mat_id(ctx, a, b, ids) : ggml_mul_mat(ctx, a, b);
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    // 1 is exactly representable in both tile formats, 65536 exceeds the FP16 range.
    std::vector<uint8_t> wire(ggml_nbytes(a), 0);
    for (size_t off = 0; off < wire.size(); off += ggml_type_size(a->type)) {
        wire[off] = 127;
    }
    for (int ex = 0; ex < experts; ++ex) {
        for (int row = 0; row < rows; ++row) {
            const size_t off = ex * a->nb[2] + row * a->nb[1];
            wire[off] = row % 2 ? 143 : 127;
            wire[off + 1] = ex ? 10 : 2;  // -1 or +1 in the low E2M1 nibble
        }
    }
    GGML_ASSERT(ggml_validate_row_data(a->type, wire.data(), wire.size()));
    ggml_backend_tensor_set(a, wire.data(), 0, wire.size());
    constexpr float next_half = 1.f + 0x1p-10f;
    std::vector<ggml_fp16_t> activation(k * tokens, ggml_fp32_to_fp16(0.f));
    std::vector<int32_t> routes(tokens);
    for (int token = 0; token < tokens; ++token) {
        activation[token * k] = ggml_fp32_to_fp16(token % 2 ? -next_half : next_half);
        routes[token] = routed && token % 3 == 1;
    }
    ggml_backend_tensor_set(b, activation.data(), 0, ggml_nbytes(b));
    if (routed) {
        ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(ggml_nelements(out));
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    int wrong = 0;
    for (int token = 0; token < tokens; ++token) {
        const float signed_input = token % 2 ? -next_half : next_half;
        for (int row = 0; row < rows; ++row) {
            const float magnitude = row % 2 ? 65536.f : 1.f;
            const float expected = signed_input * (routes[token] ? -magnitude : magnitude);
            wrong += actual[token * rows + row] != expected;
        }
    }
    std::printf("%s FP16: %d/%zu incorrect\n", ggml_op_name(out->op), wrong, actual.size());
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return wrong == 0;
}

int main() {
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("MTL0");
    if (!device) {
        return 77;  // CTest skip when the Metal device is absent.
    }
    auto * backend = ggml_backend_dev_init(device, nullptr);
    GGML_ASSERT(backend);
    const bool dense = check(backend, false);
    const bool routed = check(backend, true);
    ggml_backend_free(backend);
    return dense && routed ? 0 : 1;
}

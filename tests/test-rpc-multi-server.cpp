#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <cstring>

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    ggml_backend_load_all();

    const char * endpoint_a = argv[1];
    const char * endpoint_b = argv[2];

    ggml_backend_t backend_a = ggml_backend_rpc_init(endpoint_a, 0);
    ggml_backend_t backend_b = ggml_backend_rpc_init(endpoint_b, 0);
    GGML_ASSERT(backend_a != nullptr);
    GGML_ASSERT(backend_b != nullptr);

    ggml_init_params params = {
        /* .mem_size   = */ 24*ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend_a);
    GGML_ASSERT(buffer != nullptr);

    // A remote pointer allocated by server A is not meaningful to server B.
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1, false);
    graph->nodes[0] = tensor;
    graph->n_nodes = 1;

    GGML_ASSERT(ggml_backend_graph_compute(backend_b, graph) == GGML_STATUS_SUCCESS);
    // Wait for server B to finish the graph before the script checks its log.
    size_t free_mem;
    size_t total_mem;
    ggml_backend_rpc_get_device_memory(endpoint_b, 0, &free_mem, &total_mem);
    GGML_ASSERT(total_mem > 0);
    ggml_backend_buffer_free(buffer);

    // Two tensors with the same ne[] but different nb[] must not share a cached alloc size.
    // ref: https://github.com/ggml-org/llama.cpp/issues/28360
    ggml_backend_buffer_type_t buft = ggml_backend_rpc_buffer_type(endpoint_a, 0);
    GGML_ASSERT(buft != nullptr);

    // MUL_MAT may need extra memory, so the size is read from the server [TAG_ALLOC_SIZE_EXPAND]
    ggml_tensor * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    packed->op = GGML_OP_MUL_MAT;

    // same ne[], twice the row stride
    ggml_tensor * strided = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    strided->op = GGML_OP_MUL_MAT;
    strided->nb[1] = 2*strided->nb[1];
    strided->nb[2] = strided->ne[1]*strided->nb[1];
    strided->nb[3] = strided->nb[2];
    GGML_ASSERT(ggml_nbytes(strided) > ggml_nbytes(packed));

    // ask for the packed tensor first, so a cache keyed without nb[] holds the smaller size
    GGML_ASSERT(ggml_backend_buft_get_alloc_size(buft, packed)  >= ggml_nbytes(packed));
    GGML_ASSERT(ggml_backend_buft_get_alloc_size(buft, strided) >= ggml_nbytes(strided));

    // Two TOP_K tensors with the same output layout but different srcs must not share a cached alloc size.
    // ref: https://github.com/ggml-org/llama.cpp/issues/30794
    ggml_tensor * src_small = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_tensor * top_k_small = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    top_k_small->op = GGML_OP_TOP_K;
    top_k_small->src[0] = src_small;

    ggml_tensor * src_large = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096*8);
    ggml_tensor * top_k_large = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    top_k_large->op = GGML_OP_TOP_K;
    top_k_large->src[0] = src_large;

    // uncached baseline for the large src: a different op_params value gives a separate cache entry
    ggml_tensor * top_k_large_probe = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    top_k_large_probe->op = GGML_OP_TOP_K;
    top_k_large_probe->src[0] = src_large;
    top_k_large_probe->op_params[0] = 1;
    size_t size_large_uncached = ggml_backend_buft_get_alloc_size(buft, top_k_large_probe);

    // ask for the small src first, so a cache keyed without srcs holds the smaller size
    size_t size_small = ggml_backend_buft_get_alloc_size(buft, top_k_small);
    size_t size_large = ggml_backend_buft_get_alloc_size(buft, top_k_large);
    GGML_ASSERT(size_large >= size_large_uncached);
    GGML_ASSERT(size_small <= size_large);

    // the small src must not be affected by the larger one
    size_t size_small_again = ggml_backend_buft_get_alloc_size(buft, top_k_small);
    GGML_ASSERT(size_small_again >= size_small);

    // A zero-byte async read must not leave its reply on the socket, the next command would read it.
    {
        ggml_context * ctx_get = ggml_init(params);
        ggml_tensor * src = ggml_new_tensor_1d(ctx_get, GGML_TYPE_F32, 4);
        ggml_backend_buffer_t buffer_get = ggml_backend_alloc_ctx_tensors(ctx_get, backend_a);
        GGML_ASSERT(buffer_get != nullptr);

        const float data[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        ggml_backend_tensor_set(src, data, 0, sizeof(data));

        // e.g. a split input with no rows, the destination can be null
        ggml_backend_tensor_get_async(backend_a, src, nullptr, 0, 0);

        float result[4] = {};
        ggml_backend_tensor_get(src, result, 0, sizeof(result));
        GGML_ASSERT(memcmp(data, result, sizeof(data)) == 0);

        ggml_backend_buffer_free(buffer_get);
        ggml_free(ctx_get);
    }

    // Freeing a buffer drops the server's cached graphs, so the next compute of a cached graph
    // must resend it instead of asking the server to recompute a graph it no longer has.
    {
        ggml_init_params params_graph = {
            /* .mem_size   = */ 4*ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ggml_context * ctx_graph = ggml_init(params_graph);
        ggml_tensor * a = ggml_new_tensor_1d(ctx_graph, GGML_TYPE_F32, 4);
        ggml_tensor * b = ggml_new_tensor_1d(ctx_graph, GGML_TYPE_F32, 4);
        ggml_tensor * c = ggml_add(ctx_graph, a, b);
        ggml_backend_buffer_t buffer_graph = ggml_backend_alloc_ctx_tensors(ctx_graph, backend_a);
        GGML_ASSERT(buffer_graph != nullptr);

        const float data_a[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        const float data_b[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
        ggml_backend_tensor_set(a, data_a, 0, sizeof(data_a));
        ggml_backend_tensor_set(b, data_b, 0, sizeof(data_b));

        ggml_cgraph * graph_add = ggml_new_graph_custom(ctx_graph, 4, false);
        ggml_build_forward_expand(graph_add, c);
        graph_add->uid = 0x7e57; // any nonzero uid makes the client cache the graph

        // the first compute caches the graph on the server, the second one reuses it
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);

        // an unrelated buffer is freed, e.g. a temporary allocation of another model
        ggml_context * ctx_tmp = ggml_init(params);
        ggml_new_tensor_1d(ctx_tmp, GGML_TYPE_F32, 4);
        ggml_backend_buffer_t buffer_tmp = ggml_backend_alloc_ctx_tensors(ctx_tmp, backend_a);
        GGML_ASSERT(buffer_tmp != nullptr);
        ggml_backend_buffer_free(buffer_tmp);
        ggml_free(ctx_tmp);

        const float data_b2[4] = { 100.0f, 200.0f, 300.0f, 400.0f };
        ggml_backend_tensor_set(b, data_b2, 0, sizeof(data_b2));
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);

        float result[4] = {};
        ggml_backend_tensor_get(c, result, 0, sizeof(result));
        for (int i = 0; i < 4; i++) {
            GGML_ASSERT(result[i] == data_a[i] + data_b2[i]);
        }

        // The server and the client must also agree on the number of cached graphs after a buffer is freed:
        // both evict all of their graphs when GRAPH_CACHE_MAX (1024) is reached. Cache graphs, free a buffer,
        // cache graph X and enough other graphs to reach the limit only with the graphs from before the free.
        // The server must not drop X while the client still counts it as cached.
        for (int i = 0; i < 600; i++) {
            graph_add->uid = 0x10000 + i;
            GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);
        }
        {
            ggml_context * ctx_tmp2 = ggml_init(params);
            ggml_new_tensor_1d(ctx_tmp2, GGML_TYPE_F32, 4);
            ggml_backend_buffer_t buffer_tmp2 = ggml_backend_alloc_ctx_tensors(ctx_tmp2, backend_a);
            GGML_ASSERT(buffer_tmp2 != nullptr);
            ggml_backend_buffer_free(buffer_tmp2);
            ggml_free(ctx_tmp2);
        }
        const uint64_t uid_x = 0x20000;
        graph_add->uid = uid_x;
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < 500; i++) {
            graph_add->uid = 0x30000 + i;
            GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);
        }

        const float data_b3[4] = { 1000.0f, 2000.0f, 3000.0f, 4000.0f };
        ggml_backend_tensor_set(b, data_b3, 0, sizeof(data_b3));
        graph_add->uid = uid_x;
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, graph_add) == GGML_STATUS_SUCCESS);

        ggml_backend_tensor_get(c, result, 0, sizeof(result));
        for (int i = 0; i < 4; i++) {
            GGML_ASSERT(result[i] == data_a[i] + data_b3[i]);
        }

        ggml_backend_buffer_free(buffer_graph);
        ggml_free(ctx_graph);
    }

    // Two FLASH_ATTN_EXT tensors with the same output layout but different KV lengths must not
    // share a cached alloc size (CUDA/HIP/SYCL reserve extra space for F16 copies of quantized K/V).
    // ref: https://github.com/ggml-org/llama.cpp/issues/30794
    ggml_tensor * fa_q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  128, 32, 4, 1);
    ggml_tensor * fa_k_small = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 64, 4, 1);
    ggml_tensor * fa_v_small = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 64, 4, 1);
    ggml_tensor * fa_small   = ggml_flash_attn_ext(ctx, fa_q, fa_k_small, fa_v_small, nullptr, 1.0f, 0.0f, 0.0f);

    ggml_tensor * fa_k_large = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 4096, 4, 1);
    ggml_tensor * fa_v_large = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 4096, 4, 1);
    ggml_tensor * fa_large   = ggml_flash_attn_ext(ctx, fa_q, fa_k_large, fa_v_large, nullptr, 1.0f, 0.0f, 0.0f);

    // uncached baseline for the large KV: a different scale (op_params[0]) gives a separate cache entry
    ggml_tensor * fa_large_probe = ggml_flash_attn_ext(ctx, fa_q, fa_k_large, fa_v_large, nullptr, 0.5f, 0.0f, 0.0f);
    size_t fa_size_large_uncached = ggml_backend_buft_get_alloc_size(buft, fa_large_probe);

    // ask for the small KV first, so a cache keyed without srcs holds the smaller size
    size_t fa_size_small = ggml_backend_buft_get_alloc_size(buft, fa_small);
    size_t fa_size_large = ggml_backend_buft_get_alloc_size(buft, fa_large);
    GGML_ASSERT(fa_size_large >= fa_size_large_uncached);
    GGML_ASSERT(fa_size_small <= fa_size_large);

    // the small KV must not be affected by the larger one
    size_t fa_size_small_again = ggml_backend_buft_get_alloc_size(buft, fa_small);
    GGML_ASSERT(fa_size_small_again >= fa_size_small);

    ggml_free(ctx);
    ggml_backend_free(backend_b);
    ggml_backend_free(backend_a);
    return 0;
}

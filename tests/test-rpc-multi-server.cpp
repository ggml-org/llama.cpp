#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-rpc.h"
#include "ggml.h"

#include <arpa/inet.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

// Wire-level regression tests for tensor stride, data pointer, and view bounds validation in ggml-rpc-server (must match packed structs in ggml-rpc.cpp).
#pragma pack(push, 1)
struct rpc_tensor_wire {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char     name[GGML_MAX_NAME];
    int32_t  use_count;
};

struct rpc_alloc_req_wire {
    uint32_t device;
    uint64_t size;
};

struct rpc_graph_hdr_wire {
    uint32_t device;
    uint64_t uid;
    uint32_t n_nodes;
};
#pragma pack(pop)

static_assert(sizeof(rpc_tensor_wire) == 296, "unexpected rpc_tensor_wire size");

static int rpc_wire_connect(const std::string & host, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    GGML_ASSERT(fd >= 0);

    timeval tv = { 5, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) port);
    GGML_ASSERT(inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1);
    GGML_ASSERT(connect(fd, (sockaddr *) &addr, sizeof(addr)) == 0);
    return fd;
}

static bool rpc_wire_send_all(int fd, const void * data, size_t len) {
    const char * p = (const char *) data;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            return false;
        }
        p   += n;
        len -= (size_t) n;
    }
    return true;
}

static bool rpc_wire_recv_all(int fd, void * data, size_t len) {
    char * p = (char *) data;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            return false;
        }
        p   += n;
        len -= (size_t) n;
    }
    return true;
}

static bool rpc_wire_call(int fd, uint8_t cmd, const void * body, uint64_t body_len, std::vector<uint8_t> * rsp = nullptr) {
    if (!rpc_wire_send_all(fd, &cmd, sizeof(cmd)) ||
        !rpc_wire_send_all(fd, &body_len, sizeof(body_len)) ||
        (body_len > 0 && !rpc_wire_send_all(fd, body, body_len))) {
        return false;
    }
    if (rsp != nullptr) {
        uint64_t rsp_len = 0;
        if (!rpc_wire_recv_all(fd, &rsp_len, sizeof(rsp_len))) {
            return false;
        }
        rsp->resize((size_t) rsp_len);
        if (rsp_len > 0 && !rpc_wire_recv_all(fd, rsp->data(), (size_t) rsp_len)) {
            return false;
        }
    }
    return true;
}

static void rpc_wire_hello(int fd) {
    const uint8_t caps[24] = {};
    std::vector<uint8_t> rsp;
    GGML_ASSERT(rpc_wire_call(fd, 14 /* RPC_CMD_HELLO */, caps, sizeof(caps), &rsp));
    GGML_ASSERT(rsp.size() == 28);
}

static void rpc_wire_alloc(int fd, uint64_t size, uint64_t & handle, uint64_t & base, uint64_t & actual_size) {
    const rpc_alloc_req_wire req = { 0, size };
    std::vector<uint8_t> rsp;
    GGML_ASSERT(rpc_wire_call(fd, 0 /* RPC_CMD_ALLOC_BUFFER */, &req, sizeof(req), &rsp));
    GGML_ASSERT(rsp.size() == 16);
    memcpy(&handle, rsp.data(), 8);
    memcpy(&actual_size, rsp.data() + 8, 8);
    GGML_ASSERT(handle != 0);

    GGML_ASSERT(rpc_wire_call(fd, 3 /* RPC_CMD_BUFFER_GET_BASE */, &handle, sizeof(handle), &rsp));
    GGML_ASSERT(rsp.size() == 8);
    memcpy(&base, rsp.data(), 8);
    GGML_ASSERT(base != 0);
}

static std::vector<uint8_t> rpc_wire_graph(const std::vector<uint64_t> & nodes, const std::vector<rpc_tensor_wire> & tensors) {
    const rpc_graph_hdr_wire hdr = { 0, 0, (uint32_t) nodes.size() };
    const uint32_t n_tensors = (uint32_t) tensors.size();

    std::vector<uint8_t> buf;
    auto append = [&](const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        buf.insert(buf.end(), b, b + n);
    };
    append(&hdr, sizeof(hdr));
    if (!nodes.empty()) {
        append(nodes.data(), nodes.size() * sizeof(uint64_t));
    }
    append(&n_tensors, sizeof(n_tensors));
    if (!tensors.empty()) {
        append(tensors.data(), tensors.size() * sizeof(rpc_tensor_wire));
    }
    return buf;
}

static rpc_tensor_wire rpc_wire_tensor(uint64_t id, ggml_type type, uint64_t buffer,
                                       uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3,
                                       uint32_t nb0, uint32_t nb1, uint32_t nb2, uint32_t nb3,
                                       ggml_op op, int32_t flags, uint64_t src0, uint64_t data,
                                       uint64_t view_src = 0, uint64_t view_offs = 0) {
    rpc_tensor_wire t = {};
    t.id        = id;
    t.type      = (uint32_t) type;
    t.buffer    = buffer;
    t.ne[0]     = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    t.nb[0]     = nb0; t.nb[1] = nb1; t.nb[2] = nb2; t.nb[3] = nb3;
    t.op        = (uint32_t) op;
    t.flags     = flags;
    t.src[0]    = src0;
    t.view_src  = view_src;
    t.view_offs = view_offs;
    t.data      = data;
    return t;
}

static bool rpc_wire_graph_accepted(int fd, const std::vector<uint8_t> & graph) {
    std::vector<uint8_t> rsp;
    // GRAPH_COMPUTE has no reply; a follow-up DEVICE_COUNT succeeds only if the server kept the connection open.
    return rpc_wire_call(fd, 10 /* RPC_CMD_GRAPH_COMPUTE */, graph.data(), graph.size()) &&
           rpc_wire_call(fd, 15 /* RPC_CMD_DEVICE_COUNT */, nullptr, 0, &rsp) &&
           rsp.size() == 4;
}

static void rpc_wire_assert_alive(const std::string & host, int port) {
    int fd = rpc_wire_connect(host, port);
    rpc_wire_hello(fd);
    std::vector<uint8_t> rsp;
    GGML_ASSERT(rpc_wire_call(fd, 15 /* RPC_CMD_DEVICE_COUNT */, nullptr, 0, &rsp));
    GGML_ASSERT(rsp.size() == 4);
    close(fd);
}

static void test_tensor_bounds_validation(const char * endpoint) {
    const char * colon = strrchr(endpoint, ':');
    GGML_ASSERT(colon != nullptr);
    const std::string host(endpoint, (size_t) (colon - endpoint));
    const int port = atoi(colon + 1);

    auto run_rejected = [&](auto build_graph) {
        int fd = rpc_wire_connect(host, port);
        rpc_wire_hello(fd);
        uint64_t handle = 0, base = 0, actual_size = 0;
        rpc_wire_alloc(fd, 0x4000, handle, base, actual_size);
        const std::vector<uint8_t> graph = build_graph(handle, base, actual_size);
        GGML_ASSERT(!rpc_wire_graph_accepted(fd, graph));
        close(fd);
        rpc_wire_assert_alive(host, port);
    };

    // 1. Q8_0 with nb[0] == 0 and out-of-buffer data pointer (used to compute nbytes == 0 and skip bounds check)
    run_rejected([](uint64_t h, uint64_t base, uint64_t) {
        rpc_tensor_wire src = rpc_wire_tensor(1, GGML_TYPE_Q8_0, h, 32, 1, 1, 1, 0, 0, 0, 0, GGML_OP_NONE, 0, 0, base - 0x40);
        rpc_tensor_wire dst = rpc_wire_tensor(2, GGML_TYPE_Q8_0, h, 32, 1, 1, 1, 34, 34, 34, 34, GGML_OP_DUP, GGML_TENSOR_FLAG_COMPUTE, 1, base + 0x400);
        return rpc_wire_graph({ 2 }, { src, dst });
    });

    // 2. Q8_0 with 0 < nb[0] < ggml_type_size(Q8_0) at the end of the buffer
    run_rejected([](uint64_t h, uint64_t base, uint64_t sz) {
        rpc_tensor_wire src = rpc_wire_tensor(1, GGML_TYPE_Q8_0, h, 32, 1, 1, 1, 1, 34, 34, 34, GGML_OP_NONE, 0, 0, base + sz - 1);
        rpc_tensor_wire dst = rpc_wire_tensor(2, GGML_TYPE_Q8_0, h, 32, 1, 1, 1, 34, 34, 34, 34, GGML_OP_DUP, GGML_TENSOR_FLAG_COMPUTE, 1, base + 0x400);
        return rpc_wire_graph({ 2 }, { src, dst });
    });

    // 3. F32 with nb[0] == 0 at the end of the buffer (non-quantized type_size check)
    run_rejected([](uint64_t h, uint64_t base, uint64_t sz) {
        rpc_tensor_wire src = rpc_wire_tensor(1, GGML_TYPE_F32, h, 256, 1, 1, 1, 4, 1024, 1024, 1024, GGML_OP_NONE, 0, 0, base);
        rpc_tensor_wire dst = rpc_wire_tensor(2, GGML_TYPE_F32, h, 256, 1, 1, 1, 0, 0, 0, 0, GGML_OP_RMS_NORM, GGML_TENSOR_FLAG_COMPUTE, 1, base + sz - 4);
        const float eps = 1e-5f;
        memcpy(dst.op_params, &eps, sizeof(eps));
        return rpc_wire_graph({ 2 }, { src, dst });
    });

    // 4. Empty tensor with valid buffer and out-of-buffer non-null data pointer
    run_rejected([](uint64_t h, uint64_t base, uint64_t) {
        rpc_tensor_wire t = rpc_wire_tensor(1, GGML_TYPE_F32, h, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_NONE, 0, 0, base - 0x40);
        return rpc_wire_graph({ 1 }, { t });
    });

    // 5. Empty view with out-of-buffer view_offs
    run_rejected([](uint64_t h, uint64_t base, uint64_t sz) {
        rpc_tensor_wire vs = rpc_wire_tensor(1, GGML_TYPE_F32, h, 16, 1, 1, 1, 4, 64, 64, 64, GGML_OP_NONE, 0, 0, base);
        rpc_tensor_wire v  = rpc_wire_tensor(2, GGML_TYPE_F32, h, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_VIEW, 0, 1, base, 1, sz + 1);
        return rpc_wire_graph({ 2 }, { vs, v });
    });

    // 6. Non-empty view of a null-data empty view_src with view_offs == base
    run_rejected([](uint64_t h, uint64_t base, uint64_t) {
        rpc_tensor_wire vs = rpc_wire_tensor(1, GGML_TYPE_F32, h, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_NONE, 0, 0, 0);
        rpc_tensor_wire v  = rpc_wire_tensor(2, GGML_TYPE_F32, h, 4, 1, 1, 1, 4, 16, 16, 16, GGML_OP_VIEW, 0, 1, base, 1, base);
        return rpc_wire_graph({ 2 }, { vs, v });
    });

    // Positive controls: valid empty tensors (null, base, end, transposed) and valid transposed F32 DUP
    {
        int fd = rpc_wire_connect(host, port);
        rpc_wire_hello(fd);
        uint64_t handle = 0, base = 0, sz = 0;
        rpc_wire_alloc(fd, 0x4000, handle, base, sz);
        rpc_tensor_wire e_null  = rpc_wire_tensor(1, GGML_TYPE_F32, handle, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_NONE, 0, 0, 0);
        rpc_tensor_wire e_base  = rpc_wire_tensor(2, GGML_TYPE_F32, handle, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_NONE, 0, 0, base);
        rpc_tensor_wire e_end   = rpc_wire_tensor(3, GGML_TYPE_F32, handle, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_NONE, 0, 0, base + sz);
        rpc_tensor_wire e_trans = rpc_wire_tensor(4, GGML_TYPE_F32, handle, 4, 0, 1, 1, 0, 4, 0, 0, GGML_OP_NONE, 0, 0, base);
        rpc_tensor_wire v_null  = rpc_wire_tensor(5, GGML_TYPE_F32, handle, 0, 1, 1, 1, 4, 0, 0, 0, GGML_OP_VIEW, 0, 1, 0, 1, 0);
        rpc_tensor_wire src_t   = rpc_wire_tensor(6, GGML_TYPE_F32, handle, 4, 4, 1, 1, 16, 4, 64, 64, GGML_OP_NONE, 0, 0, base);
        rpc_tensor_wire dst_t   = rpc_wire_tensor(7, GGML_TYPE_F32, handle, 4, 4, 1, 1, 4, 16, 64, 64, GGML_OP_DUP, GGML_TENSOR_FLAG_COMPUTE, 6, base + 0x200);
        const std::vector<uint8_t> graph = rpc_wire_graph({ 1, 2, 3, 4, 5, 7 }, { e_null, e_base, e_end, e_trans, v_null, src_t, dst_t });
        GGML_ASSERT(rpc_wire_graph_accepted(fd, graph));
        close(fd);
    }
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 3);
    ggml_backend_load_all();

    const char * endpoint_a = argv[1];
    const char * endpoint_b = argv[2];

    // must run before ggml_backend_rpc_init(): the dispatcher holds a persistent connection on the single-threaded server
    test_tensor_bounds_validation(endpoint_a);

    ggml_backend_t backend_a = ggml_backend_rpc_init(endpoint_a, 0);
    ggml_backend_t backend_b = ggml_backend_rpc_init(endpoint_b, 0);
    GGML_ASSERT(backend_a != nullptr);
    GGML_ASSERT(backend_b != nullptr);

    ggml_init_params params = {
        /* .mem_size   = */ 10*ggml_tensor_overhead() + ggml_graph_overhead_custom(1, false),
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

    ggml_free(ctx);
    ggml_backend_free(backend_b);
    ggml_backend_free(backend_a);
    return 0;
}

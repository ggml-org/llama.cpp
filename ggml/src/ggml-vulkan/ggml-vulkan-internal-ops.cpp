#include "ggml-vulkan-common.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

// the internal ops, see ggml_internal_op_id

// the MoE expert cache: ggml-cuda/internal-ops.cu describes the three ops and their tensors, tests/test-moe-cache-ops.cpp has a reference
// the shaders read and write all the tensors through buffer device addresses, the one binding is not used

#define VK_CACHE_MAX_EXPERT 1024 // see cache_assign.comp
#define VK_CACHE_MAX_IDS    256
#define VK_CACHE_MAX_CLASS  32
#define VK_CACHE_FILL_WG    2
#define VK_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share, see cache_assign.comp

static uint64_t ggml_vk_tensor_bda(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const vk_subbuffer buf = ggml_vk_tensor_subbuffer(ctx, t, true);
    GGML_ASSERT(buf.buffer->bda_addr != 0);
    return buf.buffer->bda_addr + buf.offset + get_misalign_bytes(ctx, t);
}

// op: params layer, n_slots, n_class; map is NULL for book
static bool ggml_vk_cache_state_supported(
        const vk_device & device, const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    if (device->pipeline_cache_assign == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= VK_CACHE_MAX_CLASS && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static bool ggml_vk_cache_assign_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !ggml_vk_cache_state_supported(device, op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const int64_t n_ids    = ggml_nelements(ids);
    const int64_t n_expert = op->src[3]->ne[0];
    const int64_t n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int64_t n_log    = (ggml_nelements(op->src[2]) - (4*n_slots + 2*n_class + 4))/2;

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != op->src[3]->ne[1] ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > VK_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min(n_ids, n_expert) <= std::min(n_slots, n_log) &&
        n_expert <= VK_CACHE_MAX_EXPERT && n_ids <= VK_CACHE_MAX_IDS;
}

static void ggml_vk_cache_assign(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * ids     = dst->src[0];
    const ggml_tensor * crf     = dst->src[3];
    const ggml_tensor * decay   = dst->src[6];
    const ggml_tensor * carry   = dst->src[7];
    const int32_t       n_class = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const vk_op_cache_assign_push_constants pc = {
        ggml_vk_tensor_bda(ctx, ids), ggml_vk_tensor_bda(ctx, dst), ggml_vk_tensor_bda(ctx, dst->src[1]), ggml_vk_tensor_bda(ctx, dst->src[2]),
        ggml_vk_tensor_bda(ctx, crf), ggml_vk_tensor_bda(ctx, dst->src[4]), ggml_vk_tensor_bda(ctx, dst->src[5]), ggml_vk_tensor_bda(ctx, decay),
        carry != nullptr ? ggml_vk_tensor_bda(ctx, carry) : 0,
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], (int32_t) crf->ne[0],
        n_class, (int32_t) (decay->ne[0] - n_class), (int32_t) ggml_nelements(ids), (int32_t) ggml_nrows(ids),
        carry != nullptr ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] : 0, carry != nullptr ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] : 0,
    };

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_assign, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_assign, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

static bool ggml_vk_cache_book_supported(const vk_device & device, const ggml_tensor * op) {
    return ggml_vk_cache_state_supported(device, op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// in place on lru
static void ggml_vk_cache_book(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * crf     = dst->src[2];
    const ggml_tensor * decay   = dst->src[5];
    const int32_t       n_class = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const vk_op_cache_book_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst), ggml_vk_tensor_bda(ctx, crf), ggml_vk_tensor_bda(ctx, dst->src[3]), ggml_vk_tensor_bda(ctx, dst->src[4]),
        ggml_vk_tensor_bda(ctx, decay),
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], (int32_t) crf->ne[0], (int32_t) crf->ne[1],
        n_class, (int32_t) (decay->ne[0] - n_class),
    };

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_book, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_book, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

static const void * ggml_vk_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const void *) (intptr_t) addr;
}

// the buffer device address of host memory of the device, 0 if the device cannot read it
static uint64_t ggml_vk_cache_fill_host_bda(const vk_device & device, const ggml_tensor * op) {
    vk_buffer buf    = nullptr;
    size_t    offset = 0;
    ggml_vk_host_get(device, ggml_vk_cache_fill_host(op), buf, offset);
    return buf != nullptr && buf->bda_addr != 0 ? buf->bda_addr + offset : 0;
}

static bool ggml_vk_cache_fill_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (device->pipeline_cache_fill_u32 == nullptr || fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }
    // the copy is in units of 4 bytes
    if (rows->nb[dim] % 4 != 0 || rows->nb[dim]/4 > UINT32_MAX) {
        return false;
    }

    // the device must be able to read the host memory, a graph that is only measured has none
    if (ggml_vk_cache_fill_host(op) == nullptr) {
        return true;
    }
    const uint64_t host = ggml_vk_cache_fill_host_bda(device, op);
    return host != 0 && host % 4 == 0;
}

// the result is the list, in place: no barrier until a node takes the result, see ggml_vk_build_graph
static void ggml_vk_cache_fill(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const uint64_t host      = ggml_vk_cache_fill_host_bda(ctx->device, dst);
    const uint64_t rows_addr = ggml_vk_tensor_bda(ctx, rows);
    const uint64_t row_size  = rows->nb[dim];
    GGML_ASSERT(host != 0);

    const bool    v4       = ((host | rows_addr | row_size) & 15) == 0;
    vk_pipeline & pipeline = v4 ? ctx->device->pipeline_cache_fill_v4 : ctx->device->pipeline_cache_fill_u32;

    const vk_op_cache_fill_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst), host, rows_addr, row_size, (uint32_t) dst->ne[0], (uint32_t) (row_size/(v4 ? 16 : 4)),
    };

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { VK_CACHE_FILL_WG, 1, 1 });
}

static bool ggml_vk_internal_op_is(const ggml_tensor * node, const char * id) {
    const char * node_id = ggml_internal_op_id(node);
    return node_id != nullptr && strcmp(node_id, id) == 0;
}

// a function of the host called from within the graph: ggml-cuda/internal-ops.cu describes the two ops
//
// ggml_internal_host_call: a shader copies the tensors to the host memory. The commands up to it are submitted, and a thread of
// the backend calls the function when they are done, while the thread of the application records and submits the nodes that follow.
// The commands from the first node that takes the result of the call on are submitted when the function has returned.
// The thread of the backend spins while a graph with calls is computed: an application is slowed down by it when its own
// threads or other programs use all the CPUs
#define VK_HOST_CALL_MAX_ARGS 4
#define VK_HOST_CALL_IDLE_US  2000 // the thread sleeps when no call came for this long

struct vk_host_caller {
    std::thread             thread;
    std::mutex              mutex;
    std::condition_variable cv;
    bool                    stop = false;

    std::atomic<int64_t> n_posted{0};
    std::atomic<int64_t> n_served{0};

    // of the call posted last
    void (*fn)(void *) = nullptr;
    void * user        = nullptr;

    vk::Device device;
    vk::Fence  fence; // signaled when the commands up to the call posted last are done
};

static void ggml_vk_host_caller_main(vk_host_caller * hc) {
    int64_t n_served = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(hc->mutex);
            hc->cv.wait(lock, [&] { return hc->stop || hc->n_posted.load() != n_served; });
            if (hc->stop) {
                return;
            }
        }
        // the calls of a graph follow each other closely: spin between them
        auto t_last = std::chrono::steady_clock::now();
        for (int64_t i = 1; ; ++i) {
            if (hc->n_posted.load() == n_served) {
                YIELD();
                if (i % 1024 == 0 && std::chrono::steady_clock::now() - t_last > std::chrono::microseconds(VK_HOST_CALL_IDLE_US)) {
                    break;
                }
                continue;
            }
            for (;;) {
                const vk::Result result = hc->device.getFenceStatus(hc->fence);
                if (result == vk::Result::eSuccess) {
                    break;
                }
                GGML_ASSERT(result == vk::Result::eNotReady);
                for (int k = 0; k < 64; ++k) {
                    YIELD();
                }
            }
            hc->device.resetFences({ hc->fence });
            hc->fn(hc->user);
            hc->n_served.store(++n_served);
            t_last = std::chrono::steady_clock::now();
        }
    }
}

static void * ggml_vk_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

// the buffer device address of host memory of the device, 0 if the device cannot access it
static uint64_t ggml_vk_host_bda(const vk_device & device, const void * ptr) {
    vk_buffer buf    = nullptr;
    size_t    offset = 0;
    ggml_vk_host_get(device, ptr, buf, offset);
    return buf != nullptr && buf->bda_addr != 0 ? buf->bda_addr + offset : 0;
}

static bool ggml_vk_host_call_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->pipeline_host_call == nullptr || device->serialize_submissions) {
        return false;
    }
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        const size_t size = ggml_nbytes(op->src[n_args]);
        if (!ggml_is_contiguous(op->src[n_args]) || size % 4 != 0 || size/4 > UINT32_MAX) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > VK_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_vk_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_vk_host_bda(device, host) != 0 && ggml_vk_internal_address(op, 1) != nullptr);
}

static void ggml_vk_host_call(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    vk_op_host_call_push_constants pc = {};
    while (pc.n_args < VK_HOST_CALL_MAX_ARGS && dst->src[pc.n_args] != nullptr) {
        pc.src[pc.n_args]    = ggml_vk_tensor_bda(ctx, dst->src[pc.n_args]);
        pc.n_unit[pc.n_args] = (uint32_t) (ggml_nbytes(dst->src[pc.n_args])/4);
        pc.n_args++;
    }
    pc.host = ggml_vk_host_bda(ctx->device, ggml_vk_internal_address(dst, 0));
    pc.dst  = ggml_vk_tensor_bda(ctx, dst);
    GGML_ASSERT(pc.host != 0);

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_host_call, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_host_call, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

void ggml_vk_host_call_post(ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    GGML_ASSERT(!ctx->host_call_pending);
    if (ctx->host_caller == nullptr) {
        ctx->host_caller = new vk_host_caller;
        ctx->host_caller->device = ctx->device->device;
        ctx->host_caller->fence  = ctx->device->device.createFence({});
        ctx->host_caller->thread = std::thread(ggml_vk_host_caller_main, ctx->host_caller);
    }
    vk_host_caller * hc = ctx->host_caller;

    // signaled when all the commands submitted so far are done
    ctx->device->compute_queue->handle->submit({}, hc->fence);

    hc->fn   = (void (*)(void *)) ggml_vk_internal_address(node, 1);
    hc->user = ggml_vk_internal_address(node, 2);
    {
        std::lock_guard<std::mutex> lock(hc->mutex);
        hc->n_posted.fetch_add(1);
    }
    hc->cv.notify_one();
    ctx->host_call_pending = true;
}

void ggml_vk_host_call_join(ggml_backend_vk_context * ctx) {
    if (ctx->host_call_pending) {
        vk_host_caller * hc = ctx->host_caller;
        const int64_t n = hc->n_posted.load();
        while (hc->n_served.load() != n) {
            YIELD();
        }
    }
    ctx->host_call_pending = false;
    ctx->host_call_gated   = false;
}

void ggml_vk_host_call_free(ggml_backend_vk_context * ctx) {
    vk_host_caller * hc = ctx->host_caller;
    if (hc == nullptr) {
        return;
    }
    ggml_vk_host_call_join(ctx);
    {
        std::lock_guard<std::mutex> lock(hc->mutex);
        hc->stop = true;
    }
    hc->cv.notify_one();
    hc->thread.join();
    ctx->device->device.destroyFence(hc->fence);
    delete hc;
    ctx->host_caller = nullptr;
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
static bool ggml_vk_host_add_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (device->pipeline_host_add_f32 == nullptr ||
            x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x))) ||
            x->ne[0] > UINT32_MAX || ggml_nrows(x) > 65535 || ggml_nelements(x) > UINT32_MAX) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_vk_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_vk_host_bda(device, host) != 0);
}

static void ggml_vk_host_add(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];

    const uint64_t host     = ggml_vk_host_bda(ctx->device, ggml_vk_internal_address(dst, 0));
    const uint64_t dst_addr = ggml_vk_tensor_bda(ctx, dst);
    GGML_ASSERT(host != 0);

    const bool    v4       = dst->ne[0] % 4 == 0 && ((host | dst_addr) & 15) == 0;
    const int64_t n        = v4 ? dst->ne[0]/4 : dst->ne[0];
    vk_pipeline & pipeline = v4 ? ctx->device->pipeline_host_add_v4 : ctx->device->pipeline_host_add_f32;

    const vk_op_host_add_push_constants pc = {
        ggml_vk_tensor_bda(ctx, ticket), rows != nullptr ? ggml_vk_tensor_bda(ctx, rows) : 0, host, dst_addr, (uint32_t) n,
    };

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { (uint32_t) ggml_nrows(dst), (uint32_t) ((n + 255)/256), 1 });
}

bool ggml_vk_internal_op_is_host_call(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_host_call");
}

bool ggml_vk_internal_op_reads_host_call(const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr;
                src = (src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE || src->op == GGML_OP_PERMUTE || src->op == GGML_OP_TRANSPOSE) ? src->src[0] : nullptr) {
            if (ggml_vk_internal_op_is_host_call(src)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_vk_internal_op_is_cache_fill(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_cache_fill");
}

std::vector<const ggml_tensor *> ggml_vk_internal_op_writes(const ggml_tensor * node) {
    if (ggml_vk_internal_op_is(node, "ggml_internal_cache_assign")) {
        if (node->src[7] != nullptr) {
            return { node->src[1], node->src[2], node->src[3], node->src[4], node->src[7] }; // and carry
        }
        return { node->src[1], node->src[2], node->src[3], node->src[4] }; // map, lru, crf, last_use
    }
    if (ggml_vk_internal_op_is(node, "ggml_internal_cache_book")) {
        return { node->src[2], node->src[3], node->src[4] }; // crf, last_use, clock
    }
    return {};
}

struct ggml_vk_internal_op {
    const char * id;
    bool (*supported)(const vk_device & device, const ggml_tensor * op);
    void (*forward)(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst);
};

static const ggml_vk_internal_op ggml_vk_internal_ops[] = {
    { "ggml_internal_cache_assign", ggml_vk_cache_assign_supported, ggml_vk_cache_assign },
    { "ggml_internal_cache_book",   ggml_vk_cache_book_supported,   ggml_vk_cache_book   },
    { "ggml_internal_cache_fill",   ggml_vk_cache_fill_supported,   ggml_vk_cache_fill   },
    { "ggml_internal_host_call",    ggml_vk_host_call_supported,    ggml_vk_host_call    },
    { "ggml_internal_host_add",     ggml_vk_host_add_supported,     ggml_vk_host_add     },
};

static const ggml_vk_internal_op * ggml_vk_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_vk_internal_op & iop : ggml_vk_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_vk_internal_op_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

bool ggml_vk_op_internal(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, subctx, dst);
    return true;
}

#include "ggml-vulkan-common.h"

#include <algorithm>
#include <cstring>

// the internal ops, see ggml_internal_op_id

// the MoE expert cache: ggml-cuda/internal-ops.cu describes the three ops and their tensors, tests/test-moe-cache-ops.cpp has a reference
// the shaders read and write all the tensors through buffer device addresses, the one binding is not used

#define VK_CACHE_MAX_EXPERT 1024 // see cache_assign.comp and cache_lru.glsl
#define VK_CACHE_MAX_IDS    256
#define VK_CACHE_MAX_CLASS  32
#define VK_CACHE_FILL_WG    4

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

// ids, dst and map are NULL for book
static vk_op_cache_lru_push_constants ggml_vk_cache_lru_push_constants(
        const ggml_backend_vk_context * ctx, const ggml_tensor * op, const ggml_tensor * ids, const ggml_tensor * dst, const ggml_tensor * map,
        const ggml_tensor * lru, const ggml_tensor * crf, const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    const auto bda = [&](const ggml_tensor * t) { return t != nullptr ? ggml_vk_tensor_bda(ctx, t) : 0; };

    const int32_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return {
        bda(ids), bda(dst), bda(map), bda(lru), bda(crf), bda(last_use), bda(clock), bda(decay),
        op->op_params[GGML_INTERNAL_OP_PARAMS + 0], op->op_params[GGML_INTERNAL_OP_PARAMS + 1],
        (int32_t) crf->ne[0], (int32_t) crf->ne[1], n_class, (int32_t) (decay->ne[0] - n_class),
        ids != nullptr ? (int32_t) ggml_nelements(ids) : 0, ids != nullptr ? (int32_t) ggml_nrows(ids) : 0,
    };
}

static bool ggml_vk_cache_assign_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    // not with a share (the carry), see ggml-cuda/internal-ops.cu: that lookup stays on the host
    if (op->src[7] != nullptr) {
        return false;
    }
    if (ids == nullptr || op->src[1] == nullptr || !ggml_vk_cache_state_supported(device, op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const int64_t n_ids    = ggml_nelements(ids);
    const int64_t n_expert = op->src[3]->ne[0];
    const int64_t n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int64_t n_log    = (ggml_nelements(op->src[2]) - (4*n_slots + 2*n_class + 4))/2;

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == 4 && n_ids > 0 &&
        std::min(n_ids, n_expert) <= std::min(n_slots, n_log) &&
        n_expert <= VK_CACHE_MAX_EXPERT && n_ids <= VK_CACHE_MAX_IDS;
}

static void ggml_vk_cache_assign(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_op_cache_lru_push_constants pc = ggml_vk_cache_lru_push_constants(
        ctx, dst, dst->src[0], dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_assign, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_assign, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

static bool ggml_vk_cache_book_supported(const vk_device & device, const ggml_tensor * op) {
    return ggml_vk_cache_state_supported(device, op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->src[1] != nullptr && op->src[1]->ne[0] <= VK_CACHE_MAX_IDS;
}

// in place on lru
static void ggml_vk_cache_book(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_op_cache_lru_push_constants pc = ggml_vk_cache_lru_push_constants(
        ctx, dst, nullptr, nullptr, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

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
    if (rows->view_offs % 4 != 0 || rows->nb[dim] % 4 != 0 || rows->nb[dim]/4 > UINT32_MAX) {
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

struct ggml_vk_internal_op {
    const char * id;
    bool (*supported)(const vk_device & device, const ggml_tensor * op);
    void (*forward)(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst);
    uint32_t src_write_mask;
};

static const ggml_vk_internal_op ggml_vk_internal_ops[] = {
    { "ggml_internal_cache_assign", ggml_vk_cache_assign_supported, ggml_vk_cache_assign, 1u << 1 | 1u << 2 | 1u << 3 | 1u << 4 }, // map, lru, crf, last_use
    { "ggml_internal_cache_book",   ggml_vk_cache_book_supported,   ggml_vk_cache_book,   1u << 2 | 1u << 3 | 1u << 4           }, // crf, last_use, clock
    { "ggml_internal_cache_fill",   ggml_vk_cache_fill_supported,   ggml_vk_cache_fill,   0                                     },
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

uint32_t ggml_vk_internal_op_src_write_mask(const ggml_tensor * node) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(node);
    return iop != nullptr ? iop->src_write_mask : 0;
}

bool ggml_vk_internal_op_is_cache_fill(const ggml_tensor * node) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(node);
    return iop != nullptr && iop->forward == ggml_vk_cache_fill;
}

bool ggml_vk_internal_op_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

void ggml_vk_op_internal(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(dst);
    GGML_ASSERT(iop != nullptr);
    iop->forward(ctx, subctx, dst);
}

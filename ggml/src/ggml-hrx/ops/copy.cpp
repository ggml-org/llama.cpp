#include "ggml-hrx-common.h"
#include "ggml-hrx-ops.h"

#include <climits>
#include <string>

// Must match the dst type codes in copy/cpy_f32.loom and rows/set_rows_f32.loom.
static int ggml_hrx_cpy_dst_code(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        default:            return -1;
    }
}

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    if (src == nullptr || src->type != GGML_TYPE_F32 || ggml_hrx_cpy_dst_code(op->type) < 0 ||
        ggml_nelements(src) != ggml_nelements(op)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_launch_strides(src, s) || !ggml_hrx_launch_strides(op, s)) {
        return false;
    }
    return ggml_hrx_fits_i32(src) && ggml_hrx_fits_i32(op);
}

bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx,
                     const ggml_tensor *        node,
                     const char *               copy_kernel,
                     const char *               stream_kernel) {
    const ggml_tensor * src    = node->src[0];
    const ggml_tensor * dst    = node;
    const int64_t       n      = ggml_nelements(dst);
    const bool          stream = dst->type == GGML_TYPE_F32 && n % 4 == 0 && ggml_is_contiguous(src) && ggml_is_contiguous(dst);
    const int64_t       groups = stream ? ggml_hrx_stream_groups(ctx->device, n) : 0;
    if (groups > 0) {
        ggml_hrx_kernel_desc desc;
        desc.symbol = stream_kernel;
        desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { groups }, { n, groups }, { src, dst });
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t ts[GGML_MAX_DIMS];
    ggml_hrx_launch_strides(src, ss);
    ggml_hrx_launch_strides(dst, ts);

    ggml_hrx_kernel_desc desc;
    desc.symbol = copy_kernel;
    desc.config = { { "ggml.cpy.dst_type", std::to_string(ggml_hrx_cpy_dst_code(dst->type)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // src and dst can have different shapes. Both use logical element order.
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n,
            src->ne[0], src->ne[1], src->ne[2], ss[0], ss[1], ss[2], ss[3], ggml_hrx_span(src),
            dst->ne[0], dst->ne[1], dst->ne[2], ts[0], ts[1], ts[2], ts[3], ggml_hrx_span(dst),
        },
        { src, dst });
}

bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    if (src->type != GGML_TYPE_F32 || ggml_hrx_cpy_dst_code(op->type) < 0 || ids->type != GGML_TYPE_I64) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, s) || !ggml_hrx_elem_strides(ids, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    return ggml_hrx_fits_i32(op) && ggml_hrx_fits_i32(src) && ggml_hrx_fits_i32(ids);
}

bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * rows_kernel) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];

    const int64_t n = ggml_nelements(src);
    if (n == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_elem_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.symbol = rows_kernel;
    desc.config = { { "ggml.set_rows.dst_type", std::to_string(ggml_hrx_cpy_dst_code(node->type)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // node is the dst view. Its binding covers only the rows that the kernel can write.
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, src->ne[0], src->ne[1], src->ne[2],
            ss[0], ss[1], ss[2], ss[3], ggml_hrx_span(src),
            ids->ne[1], ids->ne[2], is[0], is[1], is[2], ggml_hrx_span(ids),
            node->ne[1], ds[0], ds[1], ds[2], ds[3], ggml_hrx_span(node),
        },
        { src, ids, node });
}

// A transposed source goes through a square tile. This makes reads and writes coalesce.
static bool ggml_hrx_concat_tiled(const ggml_tensor * node, const int64_t as[GGML_MAX_DIMS], const int64_t bs[GGML_MAX_DIMS]) {
    return node->ne[1] > 1 && ((as[0] > 1 && as[1] == 1) || (bs[0] > 1 && bs[1] == 1));
}

bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a   = op->src[0];
    const ggml_tensor * b   = op->src[1];
    const int32_t       dim = ggml_get_op_params_i32(op, 0);
    if (a == nullptr || b == nullptr || dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_is_empty(op) || ggml_is_empty(a) || ggml_is_empty(b)) {
        return false;
    }
    int64_t as[GGML_MAX_DIMS];
    int64_t bs[GGML_MAX_DIMS];
    if (!ggml_hrx_launch_strides(a, as) || !ggml_hrx_launch_strides(b, bs)) {
        return false;
    }
    if (ggml_hrx_concat_tiled(op, as, bs)) {
        const int64_t tile = dev->tune->concat_tile;
        if (!ggml_hrx_launch_fits(dev, (op->ne[1] + tile - 1) / tile, (op->ne[0] + tile - 1) / tile, op->ne[2] * op->ne[3])) {
            return false;
        }
    }
    return ggml_hrx_fits_i32(op) && ggml_hrx_fits_i32(a) && ggml_hrx_fits_i32(b);
}

bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx,
                        const ggml_tensor *        node,
                        const char *               concat_kernel,
                        const char *               tiled_kernel) {
    const ggml_tensor * a   = node->src[0];
    const ggml_tensor * b   = node->src[1];
    const int32_t       dim = ggml_get_op_params_i32(node, 0);

    int64_t as[GGML_MAX_DIMS];
    int64_t bs[GGML_MAX_DIMS];
    ggml_hrx_launch_strides(a, as);
    ggml_hrx_launch_strides(b, bs);

    int64_t b_off[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    b_off[dim] = a->ne[dim];

    const bool tiled = ggml_hrx_concat_tiled(node, as, bs);

    ggml_hrx_kernel_desc desc;
    desc.symbol        = tiled ? tiled_kernel : concat_kernel;
    const int64_t tile = ctx->device->tune->concat_tile;
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    desc.config.push_back({ "ggml.concat.tile", std::to_string(tile) });
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    const int64_t n = ggml_nelements(node);
    const std::vector<int64_t> workload = tiled ?
        std::vector<int64_t>{ (node->ne[1] + tile - 1) / tile, (node->ne[0] + tile - 1) / tile, node->ne[2] * node->ne[3] } :
        std::vector<int64_t>{ n };
    return ggml_hrx_dispatch(ctx, kernel, workload,
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            a->ne[0], a->ne[1], a->ne[2], a->ne[3], as[0], as[1], as[2], as[3], (int64_t) (ggml_nbytes(a) / 4),
            b_off[0], b_off[1], b_off[2], b_off[3], bs[0], bs[1], bs[2], bs[3], (int64_t) (ggml_nbytes(b) / 4),
        },
        { a, b, node });
}

bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    if (src == nullptr || op->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 8) != 0) {
        return false;
    }
    for (int i = 0; i < 2 * GGML_MAX_DIMS; ++i) {
        if (ggml_get_op_params_i32(op, i) < 0) {
            return false;
        }
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_is_empty(src) && (!ggml_hrx_launch_strides(src, s) || !ggml_hrx_fits_i32(src))) {
        return false;
    }
    return ggml_hrx_fits_i32(op);
}

bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * pad_kernel) {
    const ggml_tensor * src = node->src[0];

    // An empty src has no data range to bind. Bind dst instead. The kernel does not read it.
    const bool          empty = ggml_is_empty(src);
    const ggml_tensor * bound = empty ? node : src;
    int64_t ss[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    if (!empty) {
        ggml_hrx_launch_strides(src, ss);
    }

    ggml_hrx_kernel_desc desc;
    desc.symbol = pad_kernel;
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    const int64_t n = ggml_nelements(node);
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            src->ne[0], src->ne[1], src->ne[2], src->ne[3],
            ggml_get_op_params_i32(node, 0), ggml_get_op_params_i32(node, 2),
            ggml_get_op_params_i32(node, 4), ggml_get_op_params_i32(node, 6),
            ss[0], ss[1], ss[2], ss[3], (int64_t) (ggml_nbytes(bound) / sizeof(float)),
        },
        { bound, node });
}

#include "ggml-hrx-common.h"
#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>
#include <vector>

static bool ggml_hrx_supports_row_norm(const ggml_tensor * op, bool elem_strided) {
    const ggml_tensor * src = op->src[0];
    if (src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    if (!ggml_hrx_launch_strides(src, ss) || !ggml_hrx_launch_strides(op, ds)) {
        return false;
    }
    if (!elem_strided && (!ggml_hrx_unit_stride0(src, ss) || !ggml_hrx_unit_stride0(op, ds))) {
        return false;
    }
    float eps;
    memcpy(&eps, op->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    // Sizes, counts, strides and spans are 32-bit launch scalars.
    return ggml_nrows(op) < INT_MAX && ss[0] < INT_MAX && ds[0] < INT_MAX &&
           ggml_nbytes(src) / 4 < INT_MAX && ggml_nbytes(op) / 4 < INT_MAX;
}

static bool ggml_hrx_row_norm(ggml_backend_hrx_context * ctx,
                              const ggml_tensor *        node,
                              const char *               symbol,
                              const char *               rows_kernel,
                              const char *               wg_kernel,
                              bool                       elem_strided) {
    const ggml_tensor * src = node->src[0];
    if (ggml_nelements(node) == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_launch_strides(src, ss);
    ggml_hrx_launch_strides(node, ds);

    uint32_t eps_bits;
    memcpy(&eps_bits, node->op_params, sizeof(uint32_t));

    const auto & tune = *ctx->device->tune;
    const auto & norm = node->op == GGML_OP_RMS_NORM ? tune.rms_norm : tune.norm;
    const int64_t wg_size = node->op == GGML_OP_L2_NORM ? tune.l2_norm_wg_size : norm.wg_size;

    const int64_t rows = ggml_nrows(node);
    const int64_t ne0  = src->ne[0];
    std::vector<int64_t> workload = { rows };
    ggml_hrx_kernel_desc desc;
    desc.symbol = symbol;
    desc.config = { { "ggml.norm.wg_size", std::to_string(wg_size) } };
    // The vector kernels require adjacent elements and spare range for tail offsets.
    const int64_t max_elems = INT_MAX - 4 * wg_size;
    const bool vec = wg_kernel != nullptr && ne0 <= 32 * wg_size && ne0 % 4 == 0 && ss[0] == 1 && ds[0] == 1 && rows <= max_elems &&
                     (int64_t) (ggml_nbytes(src) / 4) <= max_elems && (int64_t) (ggml_nbytes(node) / 4) <= max_elems;
    if (vec && ne0 <= norm.rows_max) {
        int64_t lanes = 16;
        while (lanes < norm.lanes_max && 4 * lanes < ne0) {
            lanes *= 2;
        }
        const int64_t vecs  = (ne0 + 4 * lanes - 1) / (4 * lanes);
        const int64_t rows_per_group = wg_size / lanes;
        desc.symbol = rows_kernel;
        desc.config.push_back({ "ggml.norm.lanes", std::to_string(lanes) });
        desc.config.push_back({ "ggml.norm.vecs", std::to_string(vecs) });
        workload    = { (rows + rows_per_group - 1) / rows_per_group };
    } else if (vec) {
        const int64_t step = 4 * wg_size;
        desc.symbol = wg_kernel;
        desc.config.push_back({ "ggml.norm.vecs", std::to_string((ne0 + step - 1) / step) });
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    std::vector<int64_t> scalars = {
        rows, src->ne[0], src->ne[1], src->ne[2],
        ss[1], ss[2], ss[3], (int64_t) (ggml_nbytes(src) / 4),
        ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / 4),
        (int64_t) eps_bits,
    };
    if (elem_strided && !vec) {
        scalars.push_back(ss[0]);
        scalars.push_back(ds[0]);
    }
    return ggml_hrx_dispatch(ctx, kernel, workload, scalars, { src, node });
}

bool ggml_hrx_supports_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return op->src[0] != nullptr && ggml_are_same_shape(op->src[0], op) && ggml_hrx_supports_row_norm(op, true);
}

bool ggml_hrx_op_norm(ggml_backend_hrx_context * ctx,
                      const ggml_tensor *        node,
                      const char *               norm_kernel,
                      const char *               rows_kernel,
                      const char *               wg_kernel) {
    return ggml_hrx_row_norm(ctx, node, norm_kernel, rows_kernel, wg_kernel, true);
}

bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_hrx_supports_row_norm(op, false);
}

bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx,
                          const ggml_tensor *        node,
                          const char *               rms_norm_kernel,
                          const char *               rows_kernel,
                          const char *               wg_kernel) {
    return ggml_hrx_row_norm(ctx, node, rms_norm_kernel, rows_kernel, wg_kernel, false);
}

bool ggml_hrx_supports_l2_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_hrx_supports_row_norm(op, true);
}

bool ggml_hrx_op_l2_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const char * l2_norm_kernel) {
    return ggml_hrx_row_norm(ctx, node, l2_norm_kernel, nullptr, nullptr, true);
}

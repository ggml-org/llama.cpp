#include "ggml-hrx-common.h"
#include "ggml-hrx-ops.h"

#include <climits>
#include <string>

// The matrix-op kernel (kernels/matmul/mul_mat_wmma.loom) gets wave32 providers for gfx11 and gfx12 from motifs/wmma.loom.
// Other archs use the tiled kernel without matrix ops until their layout is validated.
static bool ggml_hrx_mul_mat_wmma_arch(const ggml_hrx_device_context * dev) {
    const ggml_hrx_matrix_op op = dev->arch->matrix_op;
    return (op == GGML_HRX_MATRIX_OP_WMMA_GFX11 || op == GGML_HRX_MATRIX_OP_WMMA_GFX12) && dev->arch->wave32;
}

// Weight type config value of kernels/matmul/lib/mm_core.loom. The value is -1 if the type is not supported.
static int ggml_hrx_mul_mat_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:    return 0;
        case GGML_TYPE_F16:    return 1;
        case GGML_TYPE_Q4_0:   return 2;
        case GGML_TYPE_BF16:   return 3;
        case GGML_TYPE_Q8_0:   return 4;
        case GGML_TYPE_Q5_K:   return 5;
        case GGML_TYPE_Q6_K:   return 6;
        case GGML_TYPE_Q4_K:   return 7;
        default:               return -1;
    }
}

// The blocks of Q4_0, Q8_0 and Q6_K have only 2-byte alignment.
static size_t ggml_hrx_mul_mat_weight_unit(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:   return 4;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:   return 2;
        default:               return ggml_type_size(type);
    }
}

// F32, F16 and BF16 rows must be contiguous.
static bool ggml_hrx_mul_mat_weight_strides(const ggml_tensor * w, int64_t s[GGML_MAX_DIMS]) {
    const size_t unit = ggml_hrx_mul_mat_weight_unit(w->type);
    if (w->view_offs % unit != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (w->nb[i] % unit != 0) {
            return false;
        }
        s[i] = (int64_t) (w->nb[i] / unit);
    }
    return ggml_is_quantized(w->type) || s[0] == 1;
}

static int64_t ggml_hrx_mul_mat_weight_span(const ggml_tensor * w) {
    return (int64_t) (ggml_nbytes(w) / ggml_hrx_mul_mat_weight_unit(w->type));
}

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    // Neither kernel applies the optional weight and activation scales.
    if (op->src[2] || op->src[3]) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    if (ggml_hrx_mul_mat_weight_type(w->type) < 0 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // graph_compute skips an empty dst (for example no output rows).
    if (ggml_is_empty(op)) {
        return true;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(w, s) || !ggml_hrx_elem_strides(x, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    if (x->view_offs % sizeof(float) != 0 || op->nb[0] != sizeof(float)) {
        return false;
    }
    // An empty tensor cannot be a buffer binding.
    if (ggml_is_empty(w) || ggml_is_empty(x)) {
        return false;
    }
    // The tiled kernels use one workgroup in y for each 32 rows or columns.
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    if ((w->ne[1] + 31) / 32 > max_yz || (x->ne[1] + 31) / 32 > max_yz || x->ne[2] * x->ne[3] > max_yz) {
        return false;
    }
    // Indices, strides and spans are 32-bit launch scalars.
    return ggml_nbytes(w) <= INT_MAX && ggml_nbytes(x) <= INT_MAX && ggml_nbytes(op) <= INT_MAX;
}

// The matrix-op kernel needs K in steps of 32 and contiguous input rows.
// It converts src1 to F16. The src1 precision request must allow this.
static bool ggml_hrx_mul_mat_use_wmma(const ggml_tensor * node, const ggml_tensor * w, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_prec prec_src1 = ggml_prec_get_src(node, 1);
    if (prec_src1 != GGML_PREC_UNDEFINED && prec_src1 < GGML_PREC_F16) {
        return false;
    }
    switch (w->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }
    return w->ne[0] % 32 == 0 && xs[0] == 1;
}

bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx,
                         const ggml_tensor *        node,
                         const char *               vec_xs_kernel,
                         const char *               tiled_kernel,
                         const char *               wmma_kernel,
                         const char *               vec_kernel,
                         const char *               wmma128_kernel,
                         const char *               wmma256c_kernel,
                         const char *               x_f16_kernel) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];

    int64_t ws[GGML_MAX_DIMS];
    int64_t xs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);

    const ggml_hrx_mul_mat_vec_tune & mv = ctx->device->tune->mul_mat_vec[w->type];
    // The vector kernels read K in 256-value superblocks with 4-wide activation loads.
    // The choice does not depend on the column count. Thus a column gets the same result for each batch size.
    const bool k_tail = w->ne[0] % 256 != 0;
    // The vec_xs kernel reads a partial last superblock only for quantized weights.
    const bool vec_xs = x->ne[1] <= mv.max_cols && w->ne[0] <= mv.xs_max_k && xs[0] == 1 &&
                        (!k_tail || ggml_is_quantized(w->type));
    const bool vec    = !vec_xs && x->ne[1] <= mv.max_cols && !k_tail && xs[0] == 1;
    const bool wmma   = x->ne[1] > mv.max_cols && ggml_hrx_mul_mat_wmma_arch(ctx->device) &&
                        ggml_hrx_mul_mat_use_wmma(node, w, xs);

    const int64_t n_batch = x->ne[2] * x->ne[3];

    // The matrix-op kernels read the input as F16. One pass rounds it for all row tiles.
    const ggml_tensor * x_bind = x;
    int64_t             x_s[GGML_MAX_DIMS] = { xs[0], xs[1], xs[2], xs[3] };
    int64_t             x_span             = (int64_t) (ggml_nbytes(x) / sizeof(float));
    if (wmma) {
        const int64_t k    = w->ne[0];
        const int64_t rows = x->ne[1] * n_batch;
        const ggml_tensor * x16 = ggml_hrx_scratch(ctx, (size_t) (rows * k * sizeof(ggml_fp16_t)));
        if (x16 == nullptr) {
            return false;
        }
        ggml_hrx_kernel_desc cdesc;
        cdesc.symbol = x_f16_kernel;
        cdesc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        ggml_hrx_kernel * ckernel = ggml_hrx_get_kernel(ctx->device, cdesc);
        const int64_t     chunks  = k / 8;
        if (!ggml_hrx_dispatch(ctx, ckernel, { rows * chunks },
                { rows * chunks, chunks, x->ne[1], x->ne[2], xs[1], xs[2], xs[3], x_span }, { x, x16 })) {
            return false;
        }
        x_bind = x16;
        x_s[0] = 1;
        x_s[1] = k;
        x_s[2] = x->ne[1] * k;
        x_s[3] = x->ne[1] * k * x->ne[2];
        x_span = rows * k;
    }
    ggml_hrx_kernel_desc desc;
    const int64_t wide_min = ctx->device->tune->mul_mat_wmma_wide_min_cols;
    // A tile that leaves compute units without a workgroup is replaced by a narrower tile.
    const int64_t row_tiles = (w->ne[1] + 127) / 128;
    const int64_t n_cu      = ctx->device->n_cu;
    const bool    wide     = wmma && x->ne[1] >= wide_min && row_tiles * ((x->ne[1] + 127) / 128) * n_batch >= n_cu;
    const bool c256 = wide && ctx->device->tune->mul_mat_wmma_c256 != 0 && x->ne[1] >= 256 &&
                      row_tiles * ((x->ne[1] + 255) / 256) * n_batch >= n_cu;
    desc.symbol = c256   ? wmma256c_kernel :
                  wide   ? wmma128_kernel :
                  wmma   ? wmma_kernel :
                  vec_xs ? vec_xs_kernel :
                  vec    ? vec_kernel : tiled_kernel;
    desc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) } };
    if (vec_xs || vec) {
        desc.config.push_back({ "ggml.mul_mat.vec_cols", std::to_string(x->ne[1]) });
    }
    if (vec_xs) {
        desc.config.push_back({ "ggml.mul_mat.vec_xs_workgroups", std::to_string(mv.xs_wg_per_cu * ctx->device->n_cu) });
        desc.config.push_back({ "ggml.mul_mat.vec_xs_depth", std::to_string(mv.xs_depth) });
        desc.config.push_back({ "ggml.mul_mat.vec_k_tail", k_tail ? "1" : "0" });
    } else if (vec) {
        desc.config.push_back({ "ggml.mul_mat.vec_rows", std::to_string(mv.rows) });
        desc.config.push_back({ "ggml.mul_mat.vec_read_ahead_cols", std::to_string(mv.read_ahead_cols) });
        desc.config.push_back({ "ggml.mul_mat.vec_depth", std::to_string(mv.vec_depth) });
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    std::vector<int64_t> workload;
    if (vec_xs) {
        workload = { w->ne[1], w->ne[0], n_batch };
    } else if (vec) {
        workload = { w->ne[1], n_batch };
    } else {
        workload = { w->ne[1], x->ne[1], n_batch };
    }

    return ggml_hrx_dispatch(ctx, kernel, workload,
        {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
            x_s[0], x_s[1], x_s[2], x_s[3], x_span,
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w, x_bind, node });
}

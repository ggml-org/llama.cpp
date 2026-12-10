#include "ggml-kunlun-ops.h"

#include <xpu/refactor/aten_api.h>
#include <xpu/refactor/context/newcontext.h>
#include <xpu/refactor/math.h>
#include <xpu/refactor/paddle_api.h>
#include <xpu/runtime.h>

#include <cstring>
#include <vector>

namespace xdnn = baidu::xpu::api;

xdnn::Context * ggml_kunlun_xdnn_init(void * stream) {
    xdnn::Context * ctx = xdnn::create_context();
    if (ctx != nullptr) {
        ctx->set_stream(stream);
    }
    return ctx;
}

void ggml_kunlun_xdnn_free(xdnn::Context * ctx) {
    if (ctx != nullptr) {
        xdnn::destroy_context(ctx);
    }
}

static bool ggml_kunlun_is_float(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_F32;
}

static float ggml_kunlun_norm_eps(const ggml_tensor * op) {
    float eps;
    std::memcpy(&eps, op->op_params, sizeof(eps));
    return eps;
}

static bool ggml_kunlun_supports_binary(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (src1->ne[i] != 1 && src1->ne[i] != src0->ne[i]) {
            return false;
        }
    }
    return true;
}

static bool ggml_kunlun_supports_set_rows(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (ggml_is_empty(src0)) {
        return true;
    }
    return ggml_kunlun_is_float(src0->type) && ggml_kunlun_is_float(op->type) &&
           (src1->type == GGML_TYPE_I32 || src1->type == GGML_TYPE_I64) &&
           ggml_is_contiguous_to_2(src0) && ggml_is_contiguous_to_2(op) && ggml_is_contiguous_rows(src1);
}

bool ggml_kunlun_xdnn_supports_op(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    if (op->op == GGML_OP_SET_ROWS) {
        return ggml_kunlun_supports_set_rows(op);
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:      return ggml_kunlun_supports_binary(op);
        case GGML_OP_RMS_NORM: return op->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) &&
                                       ggml_kunlun_norm_eps(op) > 0.0f;
        case GGML_OP_UNARY:
            return op->type == GGML_TYPE_F32 && ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && ggml_is_contiguous(src0);
        case GGML_OP_GLU:
            return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && op->src[1] != nullptr &&
                   ggml_kunlun_supports_binary(op) && ggml_are_same_shape(src0, op->src[1]);
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return ggml_kunlun_is_float(op->type) && ggml_kunlun_is_float(src0->type) && ggml_is_contiguous(src0);
        default: return false;
    }
}

static std::vector<int64_t> ggml_kunlun_shape(const ggml_tensor * tensor) {
    return { tensor->ne[3], tensor->ne[2], tensor->ne[1], tensor->ne[0] };
}

static int ggml_kunlun_op_copy(xdnn::Context * ctx, const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const int64_t len = ggml_nelements(op);
    if (src->type == op->type) {
        if (src->data == op->data) {
            return 0;
        }
        if (op->type == GGML_TYPE_F32) {
            return xdnn::copy(ctx, (const float *) src->data, (float *) op->data, len);
        }
        return xdnn::copy(ctx, (const float16 *) src->data, (float16 *) op->data, len);
    }
    if (src->type == GGML_TYPE_F32) {
        return xdnn::cast(ctx, (const float *) src->data, (float16 *) op->data, len);
    }
    return xdnn::cast(ctx, (const float16 *) src->data, (float *) op->data, len);
}

template <typename T, typename I>
static bool ggml_kunlun_op_set_rows(xdnn::Context * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const bool cast = src0->type != op->type;
    const int64_t len = src0->ne[0] * src0->ne[1];
    xdnn::ctx_guard guard(ctx);
    T * tmp = cast ? guard.alloc_l3_or_gm<T>(len) : nullptr;
    if (cast && tmp == nullptr) {
        return false;
    }
    // XDNN reads the indices on the host when it prepares a scatter.
    std::vector<I> host_indices(src1->ne[0]);
    if (!GGML_KUNLUN_CHECK(xpu_wait(ctx->get_stream()))) {
        return false;
    }
    for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
            const void * src = (const char *) src0->data + i3 * src0->nb[3] + i2 * src0->nb[2];
            T * dst = (T *) ((char *) op->data + i3 * op->nb[3] + i2 * op->nb[2]);
            I * idx = (I *) ((char *) src1->data +
                (i3 % src1->ne[2]) * src1->nb[2] + (i2 % src1->ne[1]) * src1->nb[1]);
            if (!GGML_KUNLUN_CHECK(xpu_memcpy(host_indices.data(), idx, host_indices.size() * sizeof(I), XPU_DEVICE_TO_HOST))) {
                return false;
            }
            for (I row : host_indices) {
                if (row < 0 || row >= op->ne[1]) {
                    return false;
                }
            }
            const xdnn::VectorParam<I> indices = { host_indices.data(), src1->ne[0], idx };
            const T * updates = (const T *) src;
            if (cast) {
                const int status = src0->type == GGML_TYPE_F32 ?
                    xdnn::cast(ctx, (const float *) src, tmp, len) :
                    xdnn::cast(ctx, (const float16 *) src, tmp, len);
                if (!GGML_KUNLUN_CHECK(status)) {
                    return false;
                }
                updates = tmp;
            }
            if (!GGML_KUNLUN_CHECK(xdnn::scatter(ctx, updates, dst, indices, op->ne[1], op->ne[0], true))) {
                return false;
            }
        }
    }
    return true;
}

template <typename T>
static bool ggml_kunlun_op_set_rows(xdnn::Context * ctx, const ggml_tensor * op) {
    return op->src[1]->type == GGML_TYPE_I32 ?
        ggml_kunlun_op_set_rows<T, int32_t>(ctx, op) : ggml_kunlun_op_set_rows<T, int64_t>(ctx, op);
}

bool ggml_kunlun_xdnn_compute(xdnn::Context * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const auto * x = (const float *) src0->data;
    auto * dst = (float *) op->data;
    switch (op->op) {
        case GGML_OP_ADD:
            return GGML_KUNLUN_CHECK(xdnn::broadcast_add(ctx, x, (const float *) src1->data, dst,
                ggml_kunlun_shape(src0), ggml_kunlun_shape(src1)));
        case GGML_OP_MUL:
            return GGML_KUNLUN_CHECK(xdnn::broadcast_mul(ctx, x, (const float *) src1->data, dst,
                ggml_kunlun_shape(src0), ggml_kunlun_shape(src1)));
        case GGML_OP_RMS_NORM:
            return GGML_KUNLUN_CHECK((xdnn::rms_layer_norm<float, float, float>(ctx, x, dst, ggml_nrows(op), op->ne[0],
                ggml_kunlun_norm_eps(op), nullptr, nullptr, nullptr)));
        case GGML_OP_UNARY:
            return GGML_KUNLUN_CHECK(xdnn::silu(ctx, x, dst, ggml_nelements(op)));
        case GGML_OP_GLU:
            return GGML_KUNLUN_CHECK(xdnn::swiglu(ctx, x, (const float *) src1->data, dst,
                ggml_kunlun_shape(src0), GGML_MAX_DIMS - 1, /* turn = */ true));
        case GGML_OP_SET_ROWS:
            if (ggml_is_empty(src0)) {
                return true;
            }
            return op->type == GGML_TYPE_F32 ?
                ggml_kunlun_op_set_rows<float>(ctx, op) : ggml_kunlun_op_set_rows<float16>(ctx, op);
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return GGML_KUNLUN_CHECK(ggml_kunlun_op_copy(ctx, op));
        default:
            return false;
    }
}

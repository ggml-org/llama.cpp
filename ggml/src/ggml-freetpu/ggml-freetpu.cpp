#include "ggml-freetpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freetpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr size_t  FREETPU_BUFFER_ALIGNMENT  = 64;
constexpr int64_t FREETPU_MUL_MAT_MIN_BATCH = 16;
// Worst-case INT8 dot product (127 * 127 * K) must stay within int32_t accumulator range.
constexpr int64_t FREETPU_MUL_MAT_MAX_K     = std::numeric_limits<int32_t>::max() / (127 * 127);

struct ggml_backend_freetpu_buffer_context {
    void * data = nullptr;
    size_t size = 0;
};

struct ggml_backend_freetpu_context {
    freetpu_context_t * freetpu_ctx = nullptr;

    // Reusable scratch buffers for dynamic per-row INT8 quantization.
    std::vector<int8_t>  q_a;
    std::vector<int8_t>  q_b;
    std::vector<float>   scale_a;
    std::vector<float>   scale_b;
    std::vector<int32_t> c_i32;

    ~ggml_backend_freetpu_context() {
        if (freetpu_ctx != nullptr) {
            freetpu_context_destroy(freetpu_ctx);
            freetpu_ctx = nullptr;
        }
    }
};

static void quantize_f32_rows_to_i8(
        const float * src,
        uint32_t      rows,
        uint32_t      cols,
        int8_t *      dst_q,
        float *       dst_scales) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = src   + static_cast<size_t>(r) * cols;
        int8_t *      q   = dst_q + static_cast<size_t>(r) * cols;

        float amax = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            const float a = std::fabs(row[c]);
            if (a > amax) {
                amax = a;
            }
        }

        if (amax == 0.0f) {
            dst_scales[r] = 0.0f;
            std::memset(q, 0, cols);
            continue;
        }

        const float scale     = amax / 127.0f;
        const float inv_scale = 127.0f / amax;
        dst_scales[r]         = scale;

        for (uint32_t c = 0; c < cols; ++c) {
            const int32_t v = static_cast<int32_t>(std::lrintf(row[c] * inv_scale));
            q[c]            = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

// =========================================================================
// Buffer Interface
// =========================================================================

static void ggml_backend_freetpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    if (ctx != nullptr) {
        if (ctx->data != nullptr) {
            ggml_aligned_free(ctx->data, ctx->size);
        }
        delete ctx;
    }
}

static void * ggml_backend_freetpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    return ctx != nullptr ? ctx->data : nullptr;
}

static void ggml_backend_freetpu_buffer_memset_tensor(
        ggml_backend_buffer_t buffer,
        ggml_tensor *         tensor,
        uint8_t               value,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_freetpu_buffer_set_tensor(
        ggml_backend_buffer_t buffer,
        ggml_tensor *         tensor,
        const void *          data,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_freetpu_buffer_get_tensor(
        ggml_backend_buffer_t buffer,
        const ggml_tensor *   tensor,
        void *                data,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static bool ggml_backend_freetpu_buffer_cpy_tensor(
        ggml_backend_buffer_t buffer,
        const ggml_tensor *   src,
        ggml_tensor *         dst) {
    GGML_UNUSED(buffer);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void ggml_backend_freetpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    if (ctx != nullptr && ctx->data != nullptr && ctx->size > 0) {
        std::memset(ctx->data, value, ctx->size);
    }
}

static const ggml_backend_buffer_i ggml_backend_freetpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_freetpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_freetpu_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_freetpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_freetpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_freetpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ ggml_backend_freetpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_freetpu_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

// =========================================================================
// Buffer Type Interface
// =========================================================================

static const char * ggml_backend_freetpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "FreeTPU";
}

static ggml_backend_buffer_t ggml_backend_freetpu_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft,
        size_t                     size) {
    const size_t alloc_size = size == 0 ? FREETPU_BUFFER_ALIGNMENT : size;
    void * data = ggml_aligned_malloc(alloc_size);
    if (data == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, alloc_size);
        return nullptr;
    }
    auto * ctx = new ggml_backend_freetpu_buffer_context{data, alloc_size};
    return ggml_backend_buffer_init(buft, ggml_backend_freetpu_buffer_i, ctx, size);
}

static size_t ggml_backend_freetpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return FREETPU_BUFFER_ALIGNMENT;
}

static bool ggml_backend_freetpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

// =========================================================================
// Compute (F32 MUL_MAT only)
// =========================================================================

static ggml_status ggml_backend_freetpu_compute_mul_mat(
        ggml_backend_freetpu_context * ctx,
        ggml_tensor *                  dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t N = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t M = static_cast<uint32_t>(src1->ne[1]);

    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    ctx->q_a.resize(static_cast<size_t>(M) * K);
    ctx->q_b.resize(static_cast<size_t>(N) * K);
    ctx->scale_a.resize(M);
    ctx->scale_b.resize(N);
    ctx->c_i32.resize(static_cast<size_t>(M) * N);

    int64_t last_i02 = -1;
    int64_t last_i03 = -1;

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        const int64_t i03 = i13 / r3;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i02 = i12 / r2;

            const auto * src1_ptr = reinterpret_cast<const float *>(
                static_cast<const char *>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3]);
            auto * dst_ptr = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);

            quantize_f32_rows_to_i8(src1_ptr, M, K, ctx->q_a.data(), ctx->scale_a.data());
            if (i02 != last_i02 || i03 != last_i03) {
                const auto * src0_ptr = reinterpret_cast<const float *>(
                    static_cast<const char *>(src0->data) + i02 * src0->nb[2] + i03 * src0->nb[3]);
                quantize_f32_rows_to_i8(src0_ptr, N, K, ctx->q_b.data(), ctx->scale_b.data());
                last_i02 = i02;
                last_i03 = i03;
            }

            freetpu_invoke_stats_t stats{};
            const freetpu_status_t st = freetpu_gemm_matmul_int8(
                ctx->freetpu_ctx,
                ctx->q_a.data(),
                ctx->q_b.data(),
                nullptr,
                ctx->c_i32.data(),
                M, K, N,
                0, 0,
                &stats);
            if (st != FREETPU_OK) {
                const char * err = freetpu_context_last_error(ctx->freetpu_ctx);
                GGML_LOG_ERROR("ggml-freetpu: freetpu_gemm_matmul_int8(M=%u,K=%u,N=%u) failed: %s (%s)\n",
                               M, K, N, freetpu_status_string(st), err != nullptr ? err : "");
                return GGML_STATUS_FAILED;
            }

            for (uint32_t m = 0; m < M; ++m) {
                const float     sa      = ctx->scale_a[m];
                const int32_t * c_row   = ctx->c_i32.data() + static_cast<size_t>(m) * N;
                float *         out_row = dst_ptr + static_cast<size_t>(m) * N;
                for (uint32_t n = 0; n < N; ++n) {
                    out_row[n] = static_cast<float>(c_row[n]) * (sa * ctx->scale_b[n]);
                }
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

// =========================================================================
// Backend Interface
// =========================================================================

static const char * ggml_backend_freetpu_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "FreeTPU";
}

static void ggml_backend_freetpu_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_freetpu_context *>(backend->context);
    delete ctx;
    delete backend;
}

static ggml_status ggml_backend_freetpu_graph_compute(
        ggml_backend_t backend,
        ggml_cgraph *  cgraph) {
    auto * ctx = static_cast<ggml_backend_freetpu_context *>(backend->context);
    if (ctx == nullptr || ctx->freetpu_ctx == nullptr) {
        return GGML_STATUS_FAILED;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                break;

            case GGML_OP_MUL_MAT: {
                const ggml_status st = ggml_backend_freetpu_compute_mul_mat(ctx, node);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                break;
            }

            default:
                GGML_LOG_ERROR("ggml-freetpu: unsupported op %s\n", ggml_op_name(node->op));
                return GGML_STATUS_FAILED;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i ggml_backend_freetpu_i = {
    /* .get_name                = */ ggml_backend_freetpu_get_name,
    /* .free                    = */ ggml_backend_freetpu_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_freetpu_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_freetpu_guid(void) {
    static ggml_guid guid = {
        0x46, 0x52, 0x45, 0x45, 0x54, 0x50, 0x55, 0x01,
        0x47, 0x47, 0x4d, 0x4c, 0x42, 0x41, 0x43, 0x4b
    };
    return &guid;
}

// =========================================================================
// Device Interface
// =========================================================================

static const char * ggml_backend_freetpu_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "FreeTPU";
}

static const char * ggml_backend_freetpu_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "FreeTPU Accelerator (libfreetpu)";
}

static void ggml_backend_freetpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_freetpu_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_freetpu_device_get_props(
        ggml_backend_dev_t       dev,
        ggml_backend_dev_props * props) {
    props->name        = ggml_backend_freetpu_device_get_name(dev);
    props->description = ggml_backend_freetpu_device_get_description(dev);
    props->type        = ggml_backend_freetpu_device_get_type(dev);
    ggml_backend_freetpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_freetpu_device_init_backend(
        ggml_backend_dev_t dev,
        const char *       params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_freetpu_init();
}

static ggml_backend_buffer_type_t ggml_backend_freetpu_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_freetpu_buffer_type();
}

static bool ggml_backend_freetpu_device_supports_op(
        ggml_backend_dev_t  dev,
        const ggml_tensor * op) {
    GGML_UNUSED(dev);

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;

        case GGML_OP_MUL_MAT: {
            if (ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr) {
                return false;
            }

            // Tensor G5 EdgeTPU systolic array is INT8; reject ops requiring full-precision src1.
            if (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
                return false;
            }

            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];

            if (op->type   != GGML_TYPE_F32 ||
                src0->type != GGML_TYPE_F32 ||
                src1->type != GGML_TYPE_F32) {
                return false;
            }

            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
                return false;
            }

            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) {
                return false;
            }

            if (src0->ne[0] > FREETPU_MUL_MAT_MAX_K ||
                src0->ne[1] > std::numeric_limits<uint32_t>::max() ||
                src1->ne[1] > std::numeric_limits<uint32_t>::max()) {
                return false;
            }

            // Offload small batches to CPU where per-call quantization/dispatch overhead dominates.
            if (src1->ne[1] < FREETPU_MUL_MAT_MIN_BATCH) {
                return false;
            }

            if (src0->ne[0] != src1->ne[0]) {
                return false;
            }

            if (src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
                src1->ne[2] % src0->ne[2] != 0 ||
                src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }

            return true;
        }

        default:
            return false;
    }
}

static bool ggml_backend_freetpu_device_supports_buft(
        ggml_backend_dev_t         dev,
        ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_freetpu_device_i = {
    /* .get_name             = */ ggml_backend_freetpu_device_get_name,
    /* .get_description      = */ ggml_backend_freetpu_device_get_description,
    /* .get_memory           = */ ggml_backend_freetpu_device_get_memory,
    /* .get_type             = */ ggml_backend_freetpu_device_get_type,
    /* .get_props            = */ ggml_backend_freetpu_device_get_props,
    /* .init_backend         = */ ggml_backend_freetpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freetpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_freetpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freetpu_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// =========================================================================
// Registry Interface
// =========================================================================

static const char * ggml_backend_freetpu_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "FreeTPU";
}

static size_t ggml_backend_freetpu_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return freetpu_is_available() ? 1 : 0;
}

static ggml_backend_dev_t ggml_backend_freetpu_reg_get_device(ggml_backend_reg_t reg, size_t index);

static const ggml_backend_reg_i ggml_backend_freetpu_reg_i = {
    /* .get_name         = */ ggml_backend_freetpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_freetpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_freetpu_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

static ggml_backend_reg g_ggml_backend_freetpu_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ ggml_backend_freetpu_reg_i,
    /* .context     = */ nullptr,
};

static ggml_backend_device g_ggml_backend_freetpu_device = {
    /* .iface   = */ ggml_backend_freetpu_device_i,
    /* .reg     = */ &g_ggml_backend_freetpu_reg,
    /* .context = */ nullptr,
};

static ggml_backend_dev_t ggml_backend_freetpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_UNUSED(reg);
    GGML_ASSERT(index == 0);
    return &g_ggml_backend_freetpu_device;
}

} // namespace

// =========================================================================
// Public C API
// =========================================================================

ggml_backend_buffer_type_t ggml_backend_freetpu_buffer_type(void) {
    static ggml_backend_buffer_type ggml_backend_freetpu_buft = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_freetpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freetpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_freetpu_buffer_type_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_freetpu_buffer_type_is_host,
        },
        /* .device  = */ &g_ggml_backend_freetpu_device,
        /* .context = */ nullptr,
    };
    return &ggml_backend_freetpu_buft;
}

ggml_backend_t ggml_backend_freetpu_init(void) {
    freetpu_config_t    cfg         = freetpu_config_default();
    freetpu_context_t * freetpu_ctx = nullptr;
    const freetpu_status_t st       = freetpu_context_create(&cfg, &freetpu_ctx);
    if (st != FREETPU_OK || freetpu_ctx == nullptr) {
        GGML_LOG_ERROR("ggml-freetpu: freetpu_context_create failed: %s\n", freetpu_status_string(st));
        return nullptr;
    }

    GGML_LOG_WARN("%s: FreeTPU dynamically quantizes F32 MUL_MAT to INT8, which causes noticeable quality loss. "
                  "Read more: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/FreeTPU.md\n", __func__);

    auto * ctx       = new ggml_backend_freetpu_context();
    ctx->freetpu_ctx = freetpu_ctx;

    auto * backend = new ggml_backend{
        /* .guid    = */ ggml_backend_freetpu_guid(),
        /* .iface   = */ ggml_backend_freetpu_i,
        /* .device  = */ &g_ggml_backend_freetpu_device,
        /* .context = */ ctx,
    };
    return backend;
}

bool ggml_backend_is_freetpu(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_freetpu_guid());
}

ggml_backend_reg_t ggml_backend_freetpu_reg(void) {
    return &g_ggml_backend_freetpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freetpu_reg)

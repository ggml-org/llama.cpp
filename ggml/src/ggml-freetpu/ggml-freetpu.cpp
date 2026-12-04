#include "ggml-freetpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freetpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

constexpr size_t FREETPU_BUFFER_ALIGNMENT = 64;

struct ggml_backend_freetpu_buffer_context {
    void * data = nullptr;
    size_t size = 0;
    bool   owned = true;
};

struct ggml_backend_freetpu_context {
    ob_context_t * ob_ctx = nullptr;

    // Reusable scratch buffers for dynamic per-row INT8 quantization.
    std::vector<int8_t>  q_a;
    std::vector<int8_t>  q_b;
    std::vector<float>   scale_a;
    std::vector<float>   scale_b;
    std::vector<int32_t> c_i32;

    ~ggml_backend_freetpu_context() {
        if (ob_ctx != nullptr) {
            ob_context_destroy(ob_ctx);
            ob_ctx = nullptr;
        }
    }
};

static void * aligned_alloc_bytes(size_t alignment, size_t size) {
    const size_t alloc_size = size == 0 ? alignment : size;
    void * ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(alloc_size, alignment);
#else
    if (posix_memalign(&ptr, alignment, alloc_size) != 0) {
        ptr = nullptr;
    }
#endif
    return ptr;
}

static void aligned_free_bytes(void * ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

static void quantize_f32_rows_to_i8(
        const float * src,
        uint32_t      rows,
        uint32_t      cols,
        int8_t *      dst_q,
        float *       dst_scales) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float * row = src + static_cast<size_t>(r) * cols;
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
        if (ctx->owned && ctx->data != nullptr) {
            aligned_free_bytes(ctx->data);
        }
        delete ctx;
    }
}

static void * ggml_backend_freetpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_freetpu_buffer_context *>(buffer->context);
    return ctx ? ctx->data : nullptr;
}

static void ggml_backend_freetpu_buffer_memset_tensor(
        ggml_backend_buffer_t buffer,
        struct ggml_tensor *  tensor,
        uint8_t               value,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_freetpu_buffer_set_tensor(
        ggml_backend_buffer_t buffer,
        struct ggml_tensor *  tensor,
        const void *          data,
        size_t                offset,
        size_t                size) {
    GGML_UNUSED(buffer);
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_freetpu_buffer_get_tensor(
        ggml_backend_buffer_t      buffer,
        const struct ggml_tensor * tensor,
        void *                     data,
        size_t                     offset,
        size_t                     size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static bool ggml_backend_freetpu_buffer_cpy_tensor(
        ggml_backend_buffer_t      buffer,
        const struct ggml_tensor * src,
        struct ggml_tensor *       dst) {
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

static const struct ggml_backend_buffer_i ggml_backend_freetpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_freetpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_freetpu_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_freetpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_freetpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_freetpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_freetpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_freetpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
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
    void * data = aligned_alloc_bytes(FREETPU_BUFFER_ALIGNMENT, size);
    if (data == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, size);
        return nullptr;
    }
    auto * ctx = new ggml_backend_freetpu_buffer_context{data, size, true};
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

static enum ggml_status ggml_backend_freetpu_compute_mul_mat(
        ggml_backend_freetpu_context * ctx,
        struct ggml_tensor *           dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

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

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        const int64_t i03 = i13 / r3;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i02 = i12 / r2;

            const auto * src0_ptr = reinterpret_cast<const float *>(
                static_cast<const char *>(src0->data) + i02 * src0->nb[2] + i03 * src0->nb[3]);
            const auto * src1_ptr = reinterpret_cast<const float *>(
                static_cast<const char *>(src1->data) + i12 * src1->nb[2] + i13 * src1->nb[3]);
            auto * dst_ptr = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i12 * dst->nb[2] + i13 * dst->nb[3]);

            quantize_f32_rows_to_i8(src1_ptr, M, K, ctx->q_a.data(), ctx->scale_a.data());
            quantize_f32_rows_to_i8(src0_ptr, N, K, ctx->q_b.data(), ctx->scale_b.data());

            ob_invoke_stats_t stats{};
            const ob_status_t st = ob_gemm_matmul_int8(
                ctx->ob_ctx,
                ctx->q_a.data(),
                ctx->q_b.data(),
                nullptr,
                ctx->c_i32.data(),
                M, K, N,
                0, 0,
                &stats);
            if (st != OB_OK) {
                GGML_LOG_ERROR("ggml-freetpu: ob_gemm_matmul_int8(M=%u,K=%u,N=%u) failed: %s (%s)\n",
                               M, K, N, ob_status_string(st), ob_context_last_error(ctx->ob_ctx));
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

static enum ggml_status ggml_backend_freetpu_graph_compute(
        ggml_backend_t      backend,
        struct ggml_cgraph * cgraph) {
    auto * ctx = static_cast<ggml_backend_freetpu_context *>(backend->context);
    if (ctx == nullptr || ctx->ob_ctx == nullptr) {
        return GGML_STATUS_FAILED;
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) ||
            node->op == GGML_OP_NONE ||
            node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT) {
            GGML_LOG_ERROR("ggml-freetpu: unsupported op %s\n", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }

        const enum ggml_status st = ggml_backend_freetpu_compute_mul_mat(ctx, node);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_freetpu_i = {
    /* .get_name                = */ ggml_backend_freetpu_get_name,
    /* .free                    = */ ggml_backend_freetpu_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_freetpu_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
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
        ggml_backend_dev_t             dev,
        struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_freetpu_device_get_name(dev);
    props->description = ggml_backend_freetpu_device_get_description(dev);
    props->memory_free = 0;
    props->memory_total = 0;
    props->type        = ggml_backend_freetpu_device_get_type(dev);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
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

static ggml_backend_buffer_t ggml_backend_freetpu_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev,
        void *             ptr,
        size_t             size,
        size_t             max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    auto * ctx = new ggml_backend_freetpu_buffer_context{ptr, size, false};
    return ggml_backend_buffer_init(ggml_backend_freetpu_buffer_type(), ggml_backend_freetpu_buffer_i, ctx, size);
}

static bool ggml_backend_freetpu_device_supports_op(
        ggml_backend_dev_t         dev,
        const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }

    if (op->type != GGML_TYPE_F32 ||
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

static bool ggml_backend_freetpu_device_supports_buft(
        ggml_backend_dev_t         dev,
        ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return buft == ggml_backend_freetpu_buffer_type() || ggml_backend_buft_is_host(buft);
}

static const struct ggml_backend_device_i ggml_backend_freetpu_device_i = {
    /* .get_name             = */ ggml_backend_freetpu_device_get_name,
    /* .get_description      = */ ggml_backend_freetpu_device_get_description,
    /* .get_memory           = */ ggml_backend_freetpu_device_get_memory,
    /* .get_type             = */ ggml_backend_freetpu_device_get_type,
    /* .get_props            = */ ggml_backend_freetpu_device_get_props,
    /* .init_backend         = */ ggml_backend_freetpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freetpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_freetpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_freetpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freetpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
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
#if defined(__linux__)
    return access("/dev/edgetpu-soc", R_OK | W_OK) == 0 ? 1 : 0;
#else
    return 0;
#endif
}

static ggml_backend_dev_t ggml_backend_freetpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static struct ggml_backend_device ggml_backend_freetpu_device = {
        /* .iface   = */ ggml_backend_freetpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ NULL,
    };
    return &ggml_backend_freetpu_device;
}

static const struct ggml_backend_reg_i ggml_backend_freetpu_reg_i = {
    /* .get_name         = */ ggml_backend_freetpu_reg_get_name,
    /* .get_device_count = */ ggml_backend_freetpu_reg_get_device_count,
    /* .get_device       = */ ggml_backend_freetpu_reg_get_device,
    /* .get_proc_address = */ NULL,
};

} // namespace

// =========================================================================
// Public C API
// =========================================================================

ggml_backend_buffer_type_t ggml_backend_freetpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_freetpu_buft = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_freetpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freetpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ ggml_backend_freetpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL,
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ ggml_backend_freetpu_buffer_type_is_host,
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_freetpu_reg(), 0),
        /* .context = */ NULL,
    };
    return &ggml_backend_freetpu_buft;
}

ggml_backend_t ggml_backend_freetpu_init(void) {
    ob_config_t ob_cfg = ob_config_default();
    ob_context_t * ob_ctx = nullptr;
    const ob_status_t st = ob_context_create(&ob_cfg, &ob_ctx);
    if (st != OB_OK || ob_ctx == nullptr) {
        GGML_LOG_ERROR("ggml-freetpu: ob_context_create failed: %s\n", ob_status_string(st));
        return nullptr;
    }

    auto * ctx = new ggml_backend_freetpu_context();
    ctx->ob_ctx = ob_ctx;

    auto * backend = new struct ggml_backend{
        /* .guid    = */ ggml_backend_freetpu_guid(),
        /* .iface   = */ ggml_backend_freetpu_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_freetpu_reg(), 0),
        /* .context = */ ctx,
    };
    return backend;
}

bool ggml_backend_is_freetpu(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_freetpu_guid());
}

ggml_backend_reg_t ggml_backend_freetpu_reg(void) {
    static struct ggml_backend_reg ggml_backend_freetpu_reg_instance = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_freetpu_reg_i,
        /* .context     = */ NULL,
    };
    return &ggml_backend_freetpu_reg_instance;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freetpu_reg)

#include "ggml-kunlun.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-kunlun-ops.h"

#include <cuda_runtime_api.h>
#include <xpu/runtime.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

bool ggml_kunlun_check(int status, const char * expr, const char * file, int line) {
    if (status != 0) {
        GGML_LOG_ERROR("Kunlun: %s failed with status %d at %s:%d\n", expr, status, file, line);
    }
    return status == 0;
}

struct ggml_kunlun_device_context {
    int                      index;
    std::string              name;
    ggml_backend_device      device;
    ggml_backend_buffer_type buft;
};

struct ggml_backend_kunlun_context {
    int                       device;
    XPUStream                 stream = nullptr;
    xblasContext *            xblas  = nullptr;
    baidu::xpu::api::Context * xdnn   = nullptr;

    explicit ggml_backend_kunlun_context(int device) : device(device) {}

    ~ggml_backend_kunlun_context() {
        if (stream == nullptr || !GGML_KUNLUN_CHECK(xpu_set_device(device))) {
            return;
        }
        GGML_KUNLUN_CHECK(xpu_wait(stream));
        ggml_kunlun_xdnn_free(xdnn);
        ggml_kunlun_xblas_free(xblas);
        GGML_KUNLUN_CHECK(xpu_stream_destroy(stream));
    }
};

static bool ggml_kunlun_set_device(ggml_backend_buffer_type_t buft) {
    const auto * dev = static_cast<const ggml_kunlun_device_context *>(buft->context);
    return GGML_KUNLUN_CHECK(xpu_set_device(dev->index));
}

static void * ggml_backend_kunlun_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void ggml_backend_kunlun_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context != nullptr && ggml_kunlun_set_device(buffer->buft)) {
        GGML_KUNLUN_CHECK(xpu_free(buffer->context));
    }
}

static void ggml_backend_kunlun_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
                                                  size_t offset, size_t size) {
    if (!ggml_kunlun_set_device(buffer->buft) ||
        !GGML_KUNLUN_CHECK(xpu_memcpy((char *) tensor->data + offset, data, size, XPU_HOST_TO_DEVICE))) {
        GGML_ABORT("Kunlun: tensor upload failed");
    }
}

static void ggml_backend_kunlun_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
                                                  size_t offset, size_t size) {
    if (!ggml_kunlun_set_device(buffer->buft) ||
        !GGML_KUNLUN_CHECK(xpu_memcpy(data, (const char *) tensor->data + offset, size, XPU_DEVICE_TO_HOST))) {
        GGML_ABORT("Kunlun: tensor download failed");
    }
}

static void ggml_backend_kunlun_buffer_fill(ggml_backend_buffer_type_t buft, void * data, uint8_t value, size_t size) {
    if (size == 0) {
        return;
    }
    if (!ggml_kunlun_set_device(buft) ||
        !GGML_KUNLUN_CHECK(cudaMemsetAsync(data, value, size, nullptr)) ||
        !GGML_KUNLUN_CHECK(cudaStreamSynchronize(nullptr))) {
        GGML_ABORT("Kunlun: buffer fill failed");
    }
}

static void ggml_backend_kunlun_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                     size_t offset, size_t size) {
    ggml_backend_kunlun_buffer_fill(buffer->buft, (char *) tensor->data + offset, value, size);
}

static bool ggml_backend_kunlun_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    const ggml_backend_buffer_t src_buffer = src->view_src ? src->view_src->buffer : src->buffer;
    if (src_buffer->buft != buffer->buft) {
        return false;
    }
    if (src->data == dst->data || ggml_is_empty(src)) {
        return true;
    }
    if (!ggml_kunlun_set_device(buffer->buft) ||
        !GGML_KUNLUN_CHECK(xpu_memcpy(dst->data, src->data, ggml_nbytes(src), XPU_DEVICE_TO_DEVICE))) {
        GGML_ABORT("Kunlun: tensor copy failed");
    }
    return true;
}

static void ggml_backend_kunlun_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_kunlun_buffer_fill(buffer->buft, buffer->context, value, buffer->size);
}

static const char * ggml_backend_kunlun_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_name(buft->device);
}

static ggml_backend_buffer_t ggml_backend_kunlun_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = nullptr;
    if (size > 0 && (!ggml_kunlun_set_device(buft) || !GGML_KUNLUN_CHECK(xpu_malloc(&data, size)))) {
        return nullptr;
    }
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = ggml_backend_kunlun_buffer_free_buffer;
    iface.get_base      = ggml_backend_kunlun_buffer_get_base;
    iface.memset_tensor = ggml_backend_kunlun_buffer_memset_tensor;
    iface.set_tensor    = ggml_backend_kunlun_buffer_set_tensor;
    iface.get_tensor    = ggml_backend_kunlun_buffer_get_tensor;
    iface.cpy_tensor    = ggml_backend_kunlun_buffer_cpy_tensor;
    iface.clear         = ggml_backend_kunlun_buffer_clear;
    return ggml_backend_buffer_init(buft, iface, data, size);
}

static size_t ggml_backend_kunlun_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_kunlun_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    const size_t size = ggml_nbytes(tensor);
    // Empty graph inputs still need a data address.
    return size == 0 && tensor->op == GGML_OP_NONE ? 1 : size;
}

static const char * ggml_backend_kunlun_get_name(ggml_backend_t backend) {
    return ggml_backend_dev_name(backend->device);
}

static void ggml_backend_kunlun_free(ggml_backend_t backend) {
    delete static_cast<ggml_backend_kunlun_context *>(backend->context);
    delete backend;
}

static bool ggml_backend_kunlun_compute_node(ggml_backend_kunlun_context * ctx, const ggml_tensor * node) {
    if (node->op == GGML_OP_MUL_MAT) {
        return ggml_kunlun_supports_mul_mat(node) && ggml_kunlun_op_mul_mat(ctx->xblas, node);
    }
    return ggml_kunlun_xdnn_supports_op(node) && ggml_kunlun_xdnn_compute(ctx->xdnn, node);
}

static enum ggml_status ggml_backend_kunlun_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = static_cast<ggml_backend_kunlun_context *>(backend->context);
    if (!GGML_KUNLUN_CHECK(xpu_set_device(ctx->device))) {
        return GGML_STATUS_FAILED;
    }

    bool ok = true;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!ggml_backend_kunlun_compute_node(ctx, node)) {
            GGML_LOG_ERROR("%s: failed to run node %d (%s, %s)\n", __func__, i, ggml_op_desc(node), node->name);
            ok = false;
            break;
        }
    }

    return GGML_KUNLUN_CHECK(xpu_wait(ctx->stream)) && ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const char * ggml_backend_kunlun_device_get_name(ggml_backend_dev_t dev) {
    return static_cast<ggml_kunlun_device_context *>(dev->context)->name.c_str();
}

static const char * ggml_backend_kunlun_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "Kunlun XPU";
}

static void ggml_backend_kunlun_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    const auto * ctx = static_cast<const ggml_kunlun_device_context *>(dev->context);
    *free = *total = 0;
    if (GGML_KUNLUN_CHECK(xpu_set_device(ctx->index))) {
        GGML_KUNLUN_CHECK(cudaMemGetInfo(free, total));
    }
}

static enum ggml_backend_dev_type ggml_backend_kunlun_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_kunlun_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_kunlun_device_get_name(dev);
    props->description = ggml_backend_kunlun_device_get_description(dev);
    props->type        = ggml_backend_kunlun_device_get_type(dev);
    ggml_backend_kunlun_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.mmap_support = true;
}

static ggml_backend_t ggml_backend_kunlun_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    const auto * dev_ctx = static_cast<const ggml_kunlun_device_context *>(dev->context);
    if (!GGML_KUNLUN_CHECK(xpu_set_device(dev_ctx->index))) {
        return nullptr;
    }
    auto ctx = std::make_unique<ggml_backend_kunlun_context>(dev_ctx->index);
    if (!GGML_KUNLUN_CHECK(xpu_stream_create(&ctx->stream))) {
        return nullptr;
    }
    ctx->xblas = ggml_kunlun_xblas_init(ctx->stream);
    ctx->xdnn  = ggml_kunlun_xdnn_init(ctx->stream);
    if (ctx->xblas == nullptr || ctx->xdnn == nullptr) {
        return nullptr;
    }

    static ggml_guid guid = { 0xfd, 0x63, 0xa4, 0x04, 0x45, 0x8d, 0x46, 0x05,
                              0x91, 0x44, 0x7b, 0x1f, 0xff, 0xd6, 0x3a, 0x2e };
    ggml_backend_i iface = {};
    iface.get_name      = ggml_backend_kunlun_get_name;
    iface.free          = ggml_backend_kunlun_free;
    iface.graph_compute = ggml_backend_kunlun_graph_compute;
    return new ggml_backend{ &guid, iface, dev, ctx.release() };
}

static ggml_backend_buffer_type_t ggml_backend_kunlun_device_get_buffer_type(ggml_backend_dev_t dev) {
    return &static_cast<ggml_kunlun_device_context *>(dev->context)->buft;
}

static bool ggml_backend_kunlun_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return true;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return ggml_kunlun_supports_mul_mat(op);
    }
    return ggml_kunlun_xdnn_supports_op(op);
}

static bool ggml_backend_kunlun_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_kunlun_device_get_buffer_type(dev);
}

using ggml_kunlun_devices = std::vector<ggml_kunlun_device_context>;

static const char * ggml_backend_kunlun_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "Kunlun";
}

static size_t ggml_backend_kunlun_reg_get_device_count(ggml_backend_reg_t reg) {
    return static_cast<ggml_kunlun_devices *>(reg->context)->size();
}

static ggml_backend_dev_t ggml_backend_kunlun_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto & devices = *static_cast<ggml_kunlun_devices *>(reg->context);
    GGML_ASSERT(index < devices.size());
    return &devices[index].device;
}

static const ggml_backend_reg_i ggml_backend_kunlun_reg_interface = {
    /* .get_name         = */ ggml_backend_kunlun_reg_get_name,
    /* .get_device_count = */ ggml_backend_kunlun_reg_get_device_count,
    /* .get_device       = */ ggml_backend_kunlun_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

ggml_backend_reg_t ggml_backend_kunlun_reg(void) {
    static ggml_kunlun_devices devices;
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, ggml_backend_kunlun_reg_interface, &devices };
    static std::once_flag once;
    std::call_once(once, [] {
        int count = 0;
        if (!GGML_KUNLUN_CHECK(xpu_device_count(&count)) || count <= 0) {
            return;
        }
        std::vector<int> indices(count);
        if (!GGML_KUNLUN_CHECK(xpu_device_list(indices.data()))) {
            return;
        }
        ggml_backend_device_i device_iface = {};
        device_iface.get_name        = ggml_backend_kunlun_device_get_name;
        device_iface.get_description = ggml_backend_kunlun_device_get_description;
        device_iface.get_memory      = ggml_backend_kunlun_device_get_memory;
        device_iface.get_type        = ggml_backend_kunlun_device_get_type;
        device_iface.get_props       = ggml_backend_kunlun_device_get_props;
        device_iface.init_backend    = ggml_backend_kunlun_device_init_backend;
        device_iface.get_buffer_type = ggml_backend_kunlun_device_get_buffer_type;
        device_iface.supports_op     = ggml_backend_kunlun_device_supports_op;
        device_iface.supports_buft   = ggml_backend_kunlun_device_supports_buft;

        ggml_backend_buffer_type_i buft_iface = {};
        buft_iface.get_name       = ggml_backend_kunlun_buffer_type_get_name;
        buft_iface.alloc_buffer   = ggml_backend_kunlun_buffer_type_alloc_buffer;
        buft_iface.get_alignment  = ggml_backend_kunlun_buffer_type_get_alignment;
        buft_iface.get_alloc_size = ggml_backend_kunlun_buffer_type_get_alloc_size;

        devices.resize(count);
        for (int i = 0; i < count; ++i) {
            auto & dev = devices[i];
            dev.index = indices[i];
            dev.name  = "Kunlun" + std::to_string(i);
            dev.device = { device_iface, &reg, &dev };
            dev.buft = { buft_iface, &dev.device, &dev };
        }
    });
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_kunlun_reg)

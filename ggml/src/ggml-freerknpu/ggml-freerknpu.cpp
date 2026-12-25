#include "ggml-freerknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freerknpu.h>

#include <cerrno>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

std::shared_ptr<freerknpu_device> acquire_device() {
    static std::mutex mu;
    static std::weak_ptr<freerknpu_device> weak;
    std::lock_guard<std::mutex> lock(mu);
    if (auto sp = weak.lock()) {
        return sp;
    }
    freerknpu_device * dev = nullptr;
    if (const int rc = freerknpu_open(&dev, nullptr); rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: failed to open device (%d)\n", rc);
        return nullptr;
    }
    std::shared_ptr<freerknpu_device> sp(dev, freerknpu_close);
    weak = sp;
    return sp;
}

struct freerknpu_buf_ctx {
    struct entry {
        freerknpu_weight * weight;
        uint32_t n, k;
        std::vector<ggml_fp16_t> snapshot;
    };
    std::shared_ptr<freerknpu_device> dev;
    void * base;
    size_t size;
    bool owns_mem;
    bool read_only;
    std::mutex mu;
    std::unordered_map<const void *, entry> weights;

    ~freerknpu_buf_ctx() {
        invalidate();
        if (owns_mem) {
            ggml_aligned_free(base, size ? size : 1);
        }
    }

    void invalidate(const void * ptr = nullptr, size_t len = 0) {
        if (ptr && len == 0) {
            return;
        }
        const uintptr_t beg = reinterpret_cast<uintptr_t>(ptr), end = beg + len;
        for (auto it = weights.begin(); it != weights.end();) {
            const uintptr_t w_beg = reinterpret_cast<uintptr_t>(it->first);
            const uintptr_t w_end = w_beg + size_t(it->second.n) * it->second.k * sizeof(ggml_fp16_t);
            if (!ptr || (w_beg < end && beg < w_end)) {
                freerknpu_weight_free(dev.get(), it->second.weight);
                it = weights.erase(it);
            } else {
                ++it;
            }
        }
    }
};

struct freerknpu_ctx {
    std::shared_ptr<freerknpu_device> dev;
    std::vector<ggml_fp16_t> act_buf;
};

// buffer_from_host_ptr also accepts writable memory. Only skip snapshots for a
// read-only file mapping that covers the entire borrowed range.
bool is_read_only_mapping(const void * base, size_t size) {
#if defined(__linux__)
    std::unique_ptr<FILE, decltype(&std::fclose)> maps(std::fopen("/proc/self/maps", "r"), std::fclose);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
    char * line = nullptr;
    size_t capacity = 0;
    bool read_only = false;
    while (maps && getline(&line, &capacity, maps.get()) >= 0) {
        uintptr_t lo, hi;
        char perms[5];
        unsigned long long inode;
        if (std::sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %*s %*s %llu", &lo, &hi, perms, &inode) == 4 &&
                lo <= addr && addr < hi) {
            read_only = size <= hi - addr && inode != 0 && std::strncmp(perms, "r--", 3) == 0;
            break;
        }
    }
    std::free(line);
    return read_only;
#else
    GGML_UNUSED(base);
    GGML_UNUSED(size);
    return false;
#endif
}

static void ggml_backend_freerknpu_buffer_free(ggml_backend_buffer_t buf) {
    delete static_cast<freerknpu_buf_ctx *>(buf->context);
}

static void * ggml_backend_freerknpu_buffer_get_base(ggml_backend_buffer_t buf) {
    return static_cast<freerknpu_buf_ctx *>(buf->context)->base;
}

static void ggml_backend_freerknpu_buffer_memset_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, uint8_t value, size_t off, size_t len) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memset(dst, value, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freerknpu_buffer_set_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, const void * data, size_t off, size_t len) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memcpy(dst, data, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freerknpu_buffer_get_tensor(
        ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t len) {
    std::memcpy(data, static_cast<const char *>(t->data) + off, len);
}

static void ggml_backend_freerknpu_buffer_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    std::memset(ctx->base, value, ctx->size);
    ctx->invalidate();
}

static void ggml_backend_freerknpu_buffer_reset(ggml_backend_buffer_t buf) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->invalidate();
}

static const ggml_backend_buffer_i ggml_backend_freerknpu_buffer_i = {
    /* .free_buffer   = */ ggml_backend_freerknpu_buffer_free,
    /* .get_base      = */ ggml_backend_freerknpu_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ ggml_backend_freerknpu_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_freerknpu_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_freerknpu_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ ggml_backend_freerknpu_buffer_clear,
    /* .reset         = */ ggml_backend_freerknpu_buffer_reset,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

ggml_backend_buffer_t make_buffer(ggml_backend_buffer_type_t buft, void * base, size_t size, bool owns_mem) {
    auto dev = acquire_device();
    if (owns_mem && dev) {
        base = ggml_aligned_malloc(size ? size : 1);
    }
    if (!dev || !base) {
        return nullptr;
    }
    const bool read_only = !owns_mem && is_read_only_mapping(base, size);
    auto * ctx = new (std::nothrow) freerknpu_buf_ctx { std::move(dev), base, size, owns_mem, read_only, {}, {} };
    if (!ctx) {
        if (owns_mem) {
            ggml_aligned_free(base, size ? size : 1);
        }
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ggml_backend_freerknpu_buffer_i, ctx, size);
    if (!buf) {
        delete ctx;
    }
    return buf;
}

static const char * ggml_backend_freerknpu_buffer_type_get_name(ggml_backend_buffer_type_t) {
    return "FreeRKNPU";
}

static ggml_backend_buffer_t ggml_backend_freerknpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t bt, size_t size) {
    return make_buffer(bt, nullptr, size, true);
}

static size_t ggml_backend_freerknpu_buffer_type_get_alignment(ggml_backend_buffer_type_t) {
    return TENSOR_ALIGNMENT;
}

static bool ggml_backend_freerknpu_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_buffer_type();

const freerknpu_weight * find_or_prepare_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w) {
    freerknpu_device * dev = ctx->dev.get();
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    const auto * data = static_cast<const ggml_fp16_t *>(w->data);
    const size_t count = size_t(n) * k;
    if (auto it = ctx->weights.find(w->data); it != ctx->weights.end()) {
        const auto & cached = it->second;
        if (cached.n == n && cached.k == k &&
                (ctx->read_only || std::memcmp(cached.snapshot.data(), data, count * sizeof(*data)) == 0)) {
            return cached.weight;
        }
        freerknpu_weight_free(dev, cached.weight);
        ctx->weights.erase(it);
    }
    freerknpu_weight * pw = nullptr;
    if (freerknpu_weight_prepare(dev, n, k, data, &pw) != 0) {
        return nullptr;
    }
    try {
        freerknpu_buf_ctx::entry entry { pw, n, k, {} };
        if (!ctx->read_only) {
            entry.snapshot.assign(data, data + count);
        }
        ctx->weights.emplace(w->data, std::move(entry));
    } catch (...) {
        freerknpu_weight_free(dev, pw);
        return nullptr;
    }
    return pw;
}

bool convert_activation_range(const float * src, ggml_fp16_t * dst, uint32_t count) {
    constexpr uint32_t f16_max_bits = 0x477fe000u; // 65504.0f
    uint32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    uint32x4_t peak0 = vdupq_n_u32(0), peak1 = vdupq_n_u32(0);
    for (; count - i >= 8; i += 8) {
        float32x4_t a = vld1q_f32(src + i), b = vld1q_f32(src + i + 4);
        peak0 = vmaxq_u32(peak0, vbicq_u32(vreinterpretq_u32_f32(a), sign_mask));
        peak1 = vmaxq_u32(peak1, vbicq_u32(vreinterpretq_u32_f32(b), sign_mask));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b))));
    }
    if (vmaxvq_u32(vmaxq_u32(peak0, peak1)) > f16_max_bits) {
        return false;
    }
#endif
    for (; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + i, sizeof(bits));
        if ((bits & 0x7fffffffu) > f16_max_bits) {
            return false;
        }
        dst[i] = ggml_compute_fp32_to_fp16(src[i]);
    }
    return true;
}

bool convert_activations(const float * src, ggml_fp16_t * dst, uint32_t count) {
#ifdef GGML_USE_OPENMP
    if (count >= 65536) {
        // Match the four transfer workers and leave the scalar tail to the last range.
        constexpr int workers = 4;
        const uint32_t chunk = (count / workers) & ~7u;
        int invalid = 0;
        #pragma omp parallel for num_threads(workers) reduction(|:invalid)
        for (int i = 0; i < workers; ++i) {
            const uint32_t start = i * chunk;
            const uint32_t length = i == workers - 1 ? count - start : chunk;
            invalid |= !convert_activation_range(src + start, dst + start, length);
        }
        return invalid == 0;
    }
#endif
    return convert_activation_range(src, dst, count);
}

static bool freerknpu_supports_mul_mat(const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (!w || !a || w->type != GGML_TYPE_F16 || a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    return m >= 1 && m <= UINT32_MAX && n >= 1 && n <= UINT32_MAX && k >= 1 && k <= UINT32_MAX &&
           freerknpu_prefers_matmul(static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k)) &&
           a->ne[0] == k && op->ne[0] == n && op->ne[1] == m &&
           ggml_is_matrix(w) && ggml_is_matrix(a) && ggml_is_matrix(op) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(a) && ggml_is_contiguous(op);
}

static ggml_status ggml_backend_freerknpu_compute_mul_mat(freerknpu_ctx * ctx, ggml_tensor * op) {
    if (!freerknpu_supports_mul_mat(op)) {
        GGML_LOG_ERROR("FreeRKNPU: unsupported MUL_MAT configuration\n");
        return GGML_STATUS_FAILED;
    }
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    for (const ggml_tensor * t : { w, a, static_cast<const ggml_tensor *>(op) }) {
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!t->data || (buf && !ggml_backend_buffer_is_host(buf))) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t m = static_cast<uint32_t>(a->ne[1]), n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w->data), out_beg = reinterpret_cast<uintptr_t>(op->data);
    if (w_beg < out_beg ? (out_beg - w_beg) < size_t(n) * k * sizeof(ggml_fp16_t)
                        : (w_beg - out_beg) < size_t(m) * n * sizeof(float)) {
        GGML_LOG_ERROR("FreeRKNPU: weight and output buffers overlap\n");
        return GGML_STATUS_FAILED;
    }
    const uint32_t act_count = m * k;
    if (ctx->act_buf.size() < act_count) {
        try {
            ctx->act_buf.resize(act_count);
        } catch (const std::bad_alloc &) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }
    if (!convert_activations(static_cast<const float *>(a->data), ctx->act_buf.data(), act_count)) {
        GGML_LOG_ERROR("FreeRKNPU: activation outside the finite F16 range\n");
        return GGML_STATUS_FAILED;
    }
    ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
    std::unique_lock<std::mutex> weight_lock;
    const freerknpu_weight * pw = nullptr;
    if (buf && buf->buft == ggml_backend_freerknpu_buffer_type()) {
        auto * c = static_cast<freerknpu_buf_ctx *>(buf->context);
        weight_lock = std::unique_lock<std::mutex>(c->mu);
        if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            pw = find_or_prepare_weight(c, w);
        }
    }
    const int rc = pw
        ? freerknpu_matmul_prepared(dev, m, ctx->act_buf.data(), pw, static_cast<float *>(op->data))
        : freerknpu_matmul(dev, m, n, k, ctx->act_buf.data(), static_cast<const uint16_t *>(w->data),
                           static_cast<float *>(op->data));
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: matmul failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freerknpu_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<freerknpu_ctx *>(backend->context);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * op = graph->nodes[i];
        if (ggml_is_empty(op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        switch (op->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                continue;
            case GGML_OP_MUL_MAT: {
                const ggml_status status = ggml_backend_freerknpu_compute_mul_mat(ctx, op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            default:
                GGML_LOG_ERROR("FreeRKNPU: unsupported op %s\n", ggml_op_name(op->op));
                return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const char * ggml_backend_freerknpu_get_name(ggml_backend_t) {
    return "FreeRKNPU";
}

static void ggml_backend_freerknpu_free(ggml_backend_t backend) {
    delete static_cast<freerknpu_ctx *>(backend->context);
    delete backend;
}

static const ggml_backend_i ggml_backend_freerknpu_i = {
    /* .get_name            = */ ggml_backend_freerknpu_get_name,
    /* .free                = */ ggml_backend_freerknpu_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ ggml_backend_freerknpu_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

static const char * ggml_backend_freerknpu_device_get_name(ggml_backend_dev_t) {
    return "FreeRKNPU";
}

static const char * ggml_backend_freerknpu_device_get_description(ggml_backend_dev_t) {
    return "Rockchip RK3588 NPU";
}

static void ggml_backend_freerknpu_device_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_freerknpu_device_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_freerknpu_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_freerknpu_device_get_name(dev);
    props->description = ggml_backend_freerknpu_device_get_description(dev);
    props->type        = ggml_backend_freerknpu_device_get_type(dev);
    ggml_backend_freerknpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.buffer_from_host_ptr = true;
    props->caps.mmap_support         = true;
}

static ggml_backend_t ggml_backend_freerknpu_device_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x36, 0x33, 0xe3, 0x97, 0x4d, 0x23, 0x48, 0x20, 0x81, 0x6e, 0x6b, 0xec, 0x86, 0xa2, 0x70, 0x50 };
    auto device = acquire_device();
    auto * ctx = device ? new (std::nothrow) freerknpu_ctx { std::move(device), {} } : nullptr;
    if (!ctx) {
        return nullptr;
    }
    auto * backend = new (std::nothrow) ggml_backend { &guid, ggml_backend_freerknpu_i, dev, ctx };
    if (!backend) {
        delete ctx;
    }
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_device_get_buffer_type(ggml_backend_dev_t) {
    return ggml_backend_freerknpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_freerknpu_device_buffer_from_host_ptr(
        ggml_backend_dev_t, void * ptr, size_t size, size_t) {
    return make_buffer(ggml_backend_freerknpu_buffer_type(), ptr, size, false);
}

static bool ggml_backend_freerknpu_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_MUL_MAT:
            return freerknpu_supports_mul_mat(op);
        default:
            return false;
    }
}

static bool ggml_backend_freerknpu_device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_freerknpu_device_i = {
    /* .get_name             = */ ggml_backend_freerknpu_device_get_name,
    /* .get_description      = */ ggml_backend_freerknpu_device_get_description,
    /* .get_memory           = */ ggml_backend_freerknpu_device_get_memory,
    /* .get_type             = */ ggml_backend_freerknpu_device_get_type,
    /* .get_props            = */ ggml_backend_freerknpu_device_get_props,
    /* .init_backend         = */ ggml_backend_freerknpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freerknpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_freerknpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_freerknpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freerknpu_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_freerknpu_reg_get_name(ggml_backend_reg_t) {
    return "FreeRKNPU";
}

static size_t ggml_backend_freerknpu_reg_get_device_count(ggml_backend_reg_t) {
    static const int status = [] {
        const int rc = freerknpu_probe();
        if (rc && rc != -ENODEV) {
            GGML_LOG_ERROR("FreeRKNPU: device probe failed (%d)\n", rc);
        }
        return rc;
    }();
    return status == 0 ? 1 : 0;
}

static ggml_backend_dev_t ggml_backend_freerknpu_reg_get_device(ggml_backend_reg_t, size_t index);

static ggml_backend_reg g_ggml_backend_freerknpu_reg = {
    GGML_BACKEND_API_VERSION,
    {
        /* .get_name         = */ ggml_backend_freerknpu_reg_get_name,
        /* .get_device_count = */ ggml_backend_freerknpu_reg_get_device_count,
        /* .get_device       = */ ggml_backend_freerknpu_reg_get_device,
        /* .get_proc_address = */ nullptr,
    },
    nullptr,
};

static ggml_backend_device g_ggml_backend_freerknpu_device = {
    ggml_backend_freerknpu_device_i,
    &g_ggml_backend_freerknpu_reg,
    nullptr,
};

static ggml_backend_dev_t ggml_backend_freerknpu_reg_get_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return &g_ggml_backend_freerknpu_device;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_buffer_type() {
    static ggml_backend_buffer_type buft = {
        {
            /* .get_name         = */ ggml_backend_freerknpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freerknpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_freerknpu_buffer_type_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_freerknpu_buffer_type_is_host,
        },
        &g_ggml_backend_freerknpu_device,
        nullptr,
    };
    return &buft;
}

} // namespace

ggml_backend_reg_t ggml_backend_freerknpu_reg(void) {
    return &g_ggml_backend_freerknpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freerknpu_reg)

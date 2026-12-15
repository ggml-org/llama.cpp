#include "ggml-freerknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freerknpu.h>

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
    static const ggml_backend_buffer_i iface = [] {
        ggml_backend_buffer_i b = {};
        b.free_buffer = [](ggml_backend_buffer_t buf) { delete static_cast<freerknpu_buf_ctx *>(buf->context); };
        b.get_base    = [](ggml_backend_buffer_t buf) { return static_cast<freerknpu_buf_ctx *>(buf->context)->base; };
        b.set_tensor  = [](ggml_backend_buffer_t buf, ggml_tensor * t, const void * data, size_t off, size_t len) {
            auto * c = static_cast<freerknpu_buf_ctx *>(buf->context);
            std::lock_guard<std::mutex> lock(c->mu);
            void * dst = static_cast<char *>(t->data) + off;
            std::memcpy(dst, data, len);
            c->invalidate(dst, len);
        };
        b.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t len) {
            std::memcpy(data, static_cast<const char *>(t->data) + off, len);
        };
        b.clear = [](ggml_backend_buffer_t buf, uint8_t value) {
            auto * c = static_cast<freerknpu_buf_ctx *>(buf->context);
            std::lock_guard<std::mutex> lock(c->mu);
            std::memset(c->base, value, c->size);
            c->invalidate();
        };
        b.reset = [](ggml_backend_buffer_t buf) {
            auto * c = static_cast<freerknpu_buf_ctx *>(buf->context);
            std::lock_guard<std::mutex> lock(c->mu);
            c->invalidate();
        };
        return b;
    }();
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, iface, ctx, size);
    if (!buf) {
        delete ctx;
    }
    return buf;
}

ggml_backend_buffer_type_t freerknpu_buffer_type() {
    static ggml_backend_buffer_type buft = [] {
        ggml_backend_buffer_type_i iface = {};
        iface.get_name      = [](ggml_backend_buffer_type_t) { return "FreeRKNPU"; };
        iface.alloc_buffer  = [](ggml_backend_buffer_type_t bt, size_t size) { return make_buffer(bt, nullptr, size, true); };
        iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return TENSOR_ALIGNMENT; };
        iface.is_host       = [](ggml_backend_buffer_type_t) { return true; };
        return ggml_backend_buffer_type { iface, nullptr, nullptr };
    }();
    return &buft;
}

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

bool convert_activations(const float * src, ggml_fp16_t * dst, uint32_t count) {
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

} // namespace

static bool freerknpu_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (ggml_op_is_empty(op->op)) {
        return true;
    }
    if (op->op != GGML_OP_MUL_MAT || ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (!w || !a || w->type != GGML_TYPE_F16 || a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    return m >= 1 && m <= 512 && n >= 1 && n <= UINT32_MAX && k >= 1 && k <= 4096 &&
           static_cast<uint64_t>(n) <= SIZE_MAX / (static_cast<size_t>(k) * sizeof(ggml_fp16_t)) &&
           static_cast<uint64_t>(n) <= SIZE_MAX / (static_cast<size_t>(m) * sizeof(float)) &&
           a->ne[0] == k && op->ne[0] == n && op->ne[1] == m &&
           ggml_is_matrix(w) && ggml_is_matrix(a) && ggml_is_matrix(op) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(a) && ggml_is_contiguous(op);
}

static ggml_status freerknpu_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<freerknpu_ctx *>(backend->context);
    freerknpu_device * dev = ctx->dev.get();
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * op = graph->nodes[i];
        if (ggml_op_is_empty(op->op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (!freerknpu_supports_op(backend->device, op)) {
            return GGML_STATUS_FAILED;
        }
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
        if (buf && buf->buft == freerknpu_buffer_type()) {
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
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_t freerknpu_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x36, 0x33, 0xe3, 0x97, 0x4d, 0x23, 0x48, 0x20, 0x81, 0x6e, 0x6b, 0xec, 0x86, 0xa2, 0x70, 0x50 };
    auto device = acquire_device();
    auto * ctx = device ? new (std::nothrow) freerknpu_ctx { std::move(device), {} } : nullptr;
    if (!ctx) {
        return nullptr;
    }
    ggml_backend_i iface = {};
    iface.get_name      = [](ggml_backend_t) { return "FreeRKNPU"; };
    iface.free          = [](ggml_backend_t b) { delete static_cast<freerknpu_ctx *>(b->context); delete b; };
    iface.graph_compute = freerknpu_graph_compute;
    auto * backend = new (std::nothrow) ggml_backend { &guid, iface, dev, ctx };
    if (!backend) {
        delete ctx;
    }
    return backend;
}

static ggml_backend_dev_t freerknpu_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = [reg] {
        ggml_backend_device_i iface = {};
        iface.get_name        = [](ggml_backend_dev_t) { return "FreeRKNPU"; };
        iface.get_description = [](ggml_backend_dev_t) { return "Rockchip RK3588 NPU"; };
        iface.get_memory      = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; };
        iface.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
        iface.get_props       = [](ggml_backend_dev_t dev, ggml_backend_dev_props * p) {
            *p = {};
            p->name = dev->iface.get_name(dev);
            p->description = dev->iface.get_description(dev);
            p->type = dev->iface.get_type(dev);
            p->caps.buffer_from_host_ptr = p->caps.mmap_support = true;
        };
        iface.init_backend         = freerknpu_init_backend;
        iface.get_buffer_type      = [](ggml_backend_dev_t) { return freerknpu_buffer_type(); };
        iface.buffer_from_host_ptr = [](ggml_backend_dev_t, void * ptr, size_t size, size_t) {
            return make_buffer(freerknpu_buffer_type(), ptr, size, false);
        };
        iface.supports_op   = freerknpu_supports_op;
        iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return ggml_backend_buft_is_host(b); };
        return ggml_backend_device { iface, reg, nullptr };
    }();
    static const bool bound = (freerknpu_buffer_type()->device = &device, true);
    (void) bound;
    return &device;
}

ggml_backend_reg_t ggml_backend_freerknpu_reg(void) {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        {
            /* .get_name         = */ [](ggml_backend_reg_t) { return "FreeRKNPU"; },
            /* .get_device_count = */ [](ggml_backend_reg_t) -> size_t { static const size_t n = acquire_device() ? 1 : 0; return n; },
            /* .get_device       = */ freerknpu_get_device,
            /* .get_proc_address = */ nullptr,
        },
        nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freerknpu_reg)

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t MOCK_LAYOUT_SWIZZLE_2D = 1;
constexpr size_t   MOCK_SLICE_PAD_BYTES   = 16;

// Simple reversible transform per 2D [K, N] F32 slice:
// reverses element order and XOR-flips bits with 0x5A5A5A5Au so raw != repacked,
// except all-zero floats stay all-zero (preserving ZERO_IS_ZERO).
static uint32_t swizzle_word(uint32_t x) {
    return x == 0 ? 0 : (x ^ 0x5A5A5A5Au);
}

static void mock_pack_slice_f32(const uint8_t * src, uint8_t * dst, int64_t ne0, int64_t ne1, size_t dst_slice_bytes) {
    const int64_t n = ne0 * ne1;
    std::vector<uint32_t> tmp((size_t) n);
    memcpy(tmp.data(), src, (size_t) n * sizeof(uint32_t));
    memset(dst, 0, dst_slice_bytes);
    auto * out = reinterpret_cast<uint32_t *>(dst);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = swizzle_word(tmp[(size_t) (n - 1 - i)]);
    }
}

static void mock_unpack_slice_f32(const uint8_t * src, uint8_t * dst, int64_t ne0, int64_t ne1) {
    const int64_t n = ne0 * ne1;
    const auto * in = reinterpret_cast<const uint32_t *>(src);
    auto * out      = reinterpret_cast<uint32_t *>(dst);
    for (int64_t i = 0; i < n; ++i) {
        out[n - 1 - i] = swizzle_word(in[i]);
    }
}

struct mock_repack_tensor_state {
    ggml_tensor * tensor = nullptr;
    bool          dirty  = false;
    bool          packed = false;
};

struct mock_repack_buffer_ctx {
    std::vector<uint8_t> data;
    std::unordered_map<const ggml_tensor *, mock_repack_tensor_state> tensors;
};

static bool mock_repack_supports_tensor(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->ne[0] > 0 && t->ne[1] > 1 && t->ne[3] == 1;
}

static size_t mock_repack_slice_bytes(const ggml_tensor * t) {
    return (size_t) t->ne[0] * (size_t) t->ne[1] * sizeof(float) + MOCK_SLICE_PAD_BYTES;
}

static size_t mock_repack_alloc_bytes(const ggml_tensor * t) {
    if (!mock_repack_supports_tensor(t)) {
        return ggml_nbytes(t);
    }
    return (size_t) t->ne[2] * mock_repack_slice_bytes(t);
}

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    delete static_cast<mock_repack_buffer_ctx *>(buffer->context);
}

static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<mock_repack_buffer_ctx *>(buffer->context)->data.data();
}

static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * ctx = static_cast<mock_repack_buffer_ctx *>(buffer->context);
    if (tensor->view_src == nullptr) {
        ctx->tensors[tensor] = { tensor, false, false };
    }
    return GGML_STATUS_SUCCESS;
}

static void mock_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<mock_repack_buffer_ctx *>(buffer->context);
    memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    auto it = ctx->tensors.find(tensor);
    if (it != ctx->tensors.end()) {
        it->second.dirty  = true;
        it->second.packed = false;
    }
}

static void mock_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<mock_repack_buffer_ctx *>(buffer->context);
    auto it = ctx->tensors.find(tensor);
    if (it != ctx->tensors.end() && it->second.packed && mock_repack_supports_tensor(tensor)) {
        const size_t raw_bytes = ggml_nbytes(tensor);
        std::vector<uint8_t> tmp(raw_bytes);
        const size_t raw_slice = (size_t) tensor->ne[0] * (size_t) tensor->ne[1] * sizeof(float);
        const size_t dst_slice = mock_repack_slice_bytes(tensor);
        for (int64_t s = 0; s < tensor->ne[2]; ++s) {
            mock_unpack_slice_f32(
                static_cast<const uint8_t *>(tensor->data) + (size_t) s * dst_slice,
                tmp.data() + (size_t) s * raw_slice,
                tensor->ne[0], tensor->ne[1]);
        }
        memcpy(data, tmp.data() + offset, size);
        return;
    }
    memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft);

// copies the stored bytes, as a device-to-device copy of a real backend does
static bool mock_buf_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    if (src->buffer == nullptr || src->buffer->buft->iface.get_name != mock_buft_get_name) {
        return false;
    }
    memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}

static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_repack_buffer_ctx *>(buffer->context);
    memset(ctx->data.data(), value, ctx->data.size());
    for (auto & kv : ctx->tensors) {
        kv.second.dirty  = false;
        kv.second.packed = (value == 0);
    }
}

static const ggml_backend_buffer_i mock_buf_iface = {
    /* .free_buffer   = */ mock_buf_free,
    /* .get_base      = */ mock_buf_get_base,
    /* .init_tensor   = */ mock_buf_init_tensor,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ mock_buf_set_tensor,
    /* .get_tensor    = */ mock_buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ mock_buf_cpy_tensor,
    /* .clear         = */ mock_buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const ggml_backend_buffer_i mock_buf_no_unpack_iface = {
    /* .free_buffer   = */ mock_buf_free,
    /* .get_base      = */ mock_buf_get_base,
    /* .init_tensor   = */ mock_buf_init_tensor,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ mock_buf_set_tensor,
    /* .get_tensor    = */ nullptr,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ mock_buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

struct mock_buft_ctx {
    const char * name;
    uint32_t     caps;
    bool         has_get_tensor;
};

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<mock_buft_ctx *>(buft->context)->name;
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * bctx = static_cast<mock_buft_ctx *>(buft->context);
    auto * ctx  = new mock_repack_buffer_ctx();
    ctx->data.resize(std::max<size_t>(size, 1), 0);
    return ggml_backend_buffer_init(buft, bctx->has_get_tensor ? mock_buf_iface : mock_buf_no_unpack_iface, ctx, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return alignof(std::max_align_t);
}

static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * bctx = static_cast<mock_buft_ctx *>(buft->context);
    if ((bctx->caps & GGML_BACKEND_REPACK_CAP_REPACK) != 0) {
        return mock_repack_alloc_bytes(tensor);
    }
    return ggml_nbytes(tensor);
}

static const ggml_backend_buffer_type_i mock_buft_iface = {
    /* .get_name         = */ mock_buft_get_name,
    /* .alloc_buffer     = */ mock_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ mock_buft_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ mock_buft_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

struct mock_backend_stats {
    int repack_calls   = 0;
    int unpack_calls   = 0;
    int finalize_calls = 0;
};

static uint32_t mock_repack_buft_get_caps(ggml_backend_buffer_type_t buft) {
    return static_cast<mock_buft_ctx *>(buft->context)->caps;
}

static bool mock_repack_buft_get_info(
        ggml_backend_buffer_type_t  buft,
        const ggml_tensor *         tensor,
        ggml_backend_repack_info *  info) {
    auto * bctx = static_cast<mock_buft_ctx *>(buft->context);
    if ((bctx->caps & GGML_BACKEND_REPACK_CAP_REPACK) == 0 || !mock_repack_supports_tensor(tensor)) {
        return false;
    }
    info->layout_id   = MOCK_LAYOUT_SWIZZLE_2D;
    info->caps        = bctx->caps;
    info->alloc_bytes = mock_repack_alloc_bytes(tensor);
    info->slice_bytes = (bctx->caps & GGML_BACKEND_REPACK_CAP_SLICE_NE2) ? mock_repack_slice_bytes(tensor) : 0;
    info->layout_name = "mock_swizzle_f32";
    return true;
}

static enum ggml_status mock_repack_async(
        ggml_backend_t      backend,
        const ggml_tensor * src,
        ggml_tensor *       dst,
        int64_t             slice_start,
        int64_t             n_slices) {
    auto * stats = static_cast<mock_backend_stats *>(backend->context);
    stats->repack_calls++;

    if (!mock_repack_supports_tensor(dst)) {
        return GGML_STATUS_FAILED;
    }

    const int64_t start     = (n_slices == 0) ? 0 : slice_start;
    const int64_t count     = (n_slices == 0) ? dst->ne[2] : n_slices;
    const size_t  raw_slice = (size_t) dst->ne[0] * (size_t) dst->ne[1] * sizeof(float);
    const size_t  dst_slice = mock_repack_slice_bytes(dst);

    for (int64_t i = 0; i < count; ++i) {
        mock_pack_slice_f32(
            static_cast<const uint8_t *>(src->data) + (size_t) i * raw_slice,
            static_cast<uint8_t *>(dst->data) + (size_t) (start + i) * dst_slice,
            dst->ne[0], dst->ne[1], dst_slice);
    }

    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    auto * bctx = static_cast<mock_repack_buffer_ctx *>(dst_buf->context);
    auto it = bctx->tensors.find(dst);
    if (it != bctx->tensors.end()) {
        it->second.dirty  = false;
        it->second.packed = true;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status mock_unpack_async(
        ggml_backend_t      backend,
        const ggml_tensor * src,
        ggml_tensor *       dst,
        int64_t             slice_start,
        int64_t             n_slices) {
    auto * stats = static_cast<mock_backend_stats *>(backend->context);
    stats->unpack_calls++;

    if (!mock_repack_supports_tensor(src)) {
        return GGML_STATUS_FAILED;
    }

    const int64_t start     = (n_slices == 0) ? 0 : slice_start;
    const int64_t count     = (n_slices == 0) ? src->ne[2] : n_slices;
    const size_t  raw_slice = (size_t) src->ne[0] * (size_t) src->ne[1] * sizeof(float);
    const size_t  src_slice = mock_repack_slice_bytes(src);

    for (int64_t i = 0; i < count; ++i) {
        mock_unpack_slice_f32(
            static_cast<const uint8_t *>(src->data) + (size_t) (start + i) * src_slice,
            static_cast<uint8_t *>(dst->data) + (size_t) i * raw_slice,
            src->ne[0], src->ne[1]);
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status mock_finalize_tensor(mock_repack_tensor_state & st) {
    if (!st.dirty || st.tensor == nullptr || !mock_repack_supports_tensor(st.tensor)) {
        st.dirty = false;
        return GGML_STATUS_SUCCESS;
    }
    ggml_tensor * t = st.tensor;
    const size_t raw_bytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(raw_bytes);
    memcpy(raw.data(), t->data, raw_bytes);

    const size_t raw_slice = (size_t) t->ne[0] * (size_t) t->ne[1] * sizeof(float);
    const size_t dst_slice = mock_repack_slice_bytes(t);
    for (int64_t s = 0; s < t->ne[2]; ++s) {
        mock_pack_slice_f32(
            raw.data() + (size_t) s * raw_slice,
            static_cast<uint8_t *>(t->data) + (size_t) s * dst_slice,
            t->ne[0], t->ne[1], dst_slice);
    }
    st.dirty  = false;
    st.packed = true;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status mock_finalize_async(
        ggml_backend_t        backend,
        ggml_backend_buffer_t buffer,
        ggml_tensor *         tensor) {
    auto * stats = static_cast<mock_backend_stats *>(backend->context);
    stats->finalize_calls++;

    auto * bctx = static_cast<mock_repack_buffer_ctx *>(buffer->context);
    if (tensor != nullptr) {
        auto it = bctx->tensors.find(tensor);
        if (it == bctx->tensors.end()) {
            return GGML_STATUS_FAILED;
        }
        return mock_finalize_tensor(it->second);
    }
    for (auto & kv : bctx->tensors) {
        enum ggml_status st = mock_finalize_tensor(kv.second);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_repack_i mock_repack_iface = {
    /* .struct_size    = */ sizeof(ggml_backend_repack_i),
    /* .buft_get_caps  = */ mock_repack_buft_get_caps,
    /* .buft_get_info  = */ mock_repack_buft_get_info,
    /* .repack_async   = */ mock_repack_async,
    /* .unpack_async   = */ mock_unpack_async,
    /* .finalize_async = */ mock_finalize_async,
};

static const ggml_backend_repack_i * mock_get_repack_iface(void) {
    return &mock_repack_iface;
}

static void * mock_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_repack_get_iface") == 0) {
        return (void *) mock_get_repack_iface;
    }
    return nullptr;
}

static const char * mock_backend_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "MOCK_GPU";
}

static void mock_backend_free(ggml_backend_t backend) {
    GGML_UNUSED(backend);
}

static void mock_backend_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void mock_backend_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static void mock_backend_synchronize(ggml_backend_t backend) {
    GGML_UNUSED(backend);
}

static enum ggml_status mock_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);
    GGML_UNUSED(cgraph);
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_buffer_type_t g_mock_default_buft = nullptr;

static ggml_backend_buffer_type_t mock_dev_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return g_mock_default_buft;
}

static bool test_non_repack_defaults() {
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    if (ggml_backend_buft_repack_caps(cpu_buft) != GGML_BACKEND_REPACK_CAP_NONE) {
        fprintf(stderr, "FAIL: default CPU buft reported non-zero repack caps\n");
        return false;
    }
    if (ggml_backend_buft_is_repack(cpu_buft)) {
        fprintf(stderr, "FAIL: default CPU buft reported is_repack == true\n");
        return false;
    }

    ggml_init_params p = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(p));
    ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);

    ggml_backend_repack_info info;
    info.layout_id = 999;
    if (ggml_backend_buft_get_repack_info(cpu_buft, t, &info) || info.layout_id != 0) {
        fprintf(stderr, "FAIL: default CPU buft get_repack_info should return false and zero info\n");
        return false;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), cpu_buft));
    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu_backend == nullptr) {
        fprintf(stderr, "FAIL: could not initialize CPU backend\n");
        return false;
    }

    if (ggml_backend_buffer_repack_finalize_async(cpu_backend, buf.get()) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_repack_finalize_async(cpu_backend, t) != GGML_STATUS_SUCCESS) {
        ggml_backend_free(cpu_backend);
        fprintf(stderr, "FAIL: finalize_async on non-repack buffer should be a no-op success\n");
        return false;
    }

    ggml_backend_free(cpu_backend);
    return true;
}

static bool test_mock_gpu_repack_contract() {
    ggml_backend_reg mock_reg = {};
    mock_reg.api_version            = GGML_BACKEND_API_VERSION;
    mock_reg.iface.get_proc_address = mock_reg_get_proc_address;

    ggml_backend_device mock_dev = {};
    mock_dev.reg = &mock_reg;

    mock_backend_stats stats;
    ggml_backend mock_backend = {};
    mock_backend.device                = &mock_dev;
    mock_backend.context               = &stats;
    mock_backend.iface.get_name        = mock_backend_get_name;
    mock_backend.iface.free            = mock_backend_free;
    mock_backend.iface.set_tensor_async = mock_backend_set_tensor_async;
    mock_backend.iface.get_tensor_async = mock_backend_get_tensor_async;
    mock_backend.iface.synchronize     = mock_backend_synchronize;
    mock_backend.iface.graph_compute   = mock_backend_graph_compute;

    const uint32_t full_caps =
        GGML_BACKEND_REPACK_CAP_REPACK |
        GGML_BACKEND_REPACK_CAP_HW_ASYNC |
        GGML_BACKEND_REPACK_CAP_UNPACK |
        GGML_BACKEND_REPACK_CAP_SLICE_NE2 |
        GGML_BACKEND_REPACK_CAP_DEFERRED_FINALIZE |
        GGML_BACKEND_REPACK_CAP_ZERO_IS_ZERO;

    mock_buft_ctx repack_buft_ctx    = { "MOCK_GPU_REPACK", full_caps, true };
    mock_buft_ctx default_buft_ctx   = { "MOCK_GPU_DEFAULT", GGML_BACKEND_REPACK_CAP_NONE, true };
    mock_buft_ctx limited_buft_ctx   = { "MOCK_GPU_REPACK_LIMITED", GGML_BACKEND_REPACK_CAP_REPACK, false };

    ggml_backend_buffer_type repack_buft  = { mock_buft_iface, &mock_dev, &repack_buft_ctx };
    ggml_backend_buffer_type default_buft = { mock_buft_iface, &mock_dev, &default_buft_ctx };
    ggml_backend_buffer_type limited_buft = { mock_buft_iface, &mock_dev, &limited_buft_ctx };

    g_mock_default_buft = &default_buft;
    mock_dev.iface.get_buffer_type = mock_dev_get_buffer_type;

    // 1. Capability & info queries
    if (!ggml_backend_buft_is_repack(&repack_buft) || ggml_backend_buft_repack_caps(&repack_buft) != full_caps) {
        fprintf(stderr, "FAIL: repack buft caps mismatch\n");
        return false;
    }
    if (ggml_backend_buft_is_repack(&default_buft)) {
        fprintf(stderr, "FAIL: default buft reported as repack\n");
        return false;
    }

    ggml_init_params p = { ggml_tensor_overhead() * 32 + 4096, nullptr, true };
    ggml_context_ptr ctx_host(ggml_init(p));
    ggml_context_ptr ctx_rep(ggml_init(p));
    ggml_context_ptr ctx_rep2(ggml_init(p));
    ggml_context_ptr ctx_lim(ggml_init(p));

    ggml_tensor * t_1d       = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, 16);
    ggml_tensor * src_2d     = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * out_2d     = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * patch_2s   = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_F32, 4, 3, 2);
    ggml_tensor * out_2s     = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_F32, 4, 3, 2);
    ggml_tensor * out_bank   = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_F32, 4, 3, 6);

    ggml_tensor * dst_2d     = ggml_new_tensor_2d(ctx_rep.get(),  GGML_TYPE_F32, 8, 4);
    ggml_tensor * dst_bank   = ggml_new_tensor_3d(ctx_rep.get(),  GGML_TYPE_F32, 4, 3, 6);
    ggml_tensor * dst_chunk  = ggml_new_tensor_2d(ctx_rep.get(),  GGML_TYPE_F32, 8, 4);

    ggml_tensor * dst_mb_a   = ggml_new_tensor_2d(ctx_rep2.get(), GGML_TYPE_F32, 4, 4);
    ggml_tensor * dst_mb_b   = ggml_new_tensor_2d(ctx_rep2.get(), GGML_TYPE_F32, 4, 4);

    ggml_tensor * dst_lim    = ggml_new_tensor_3d(ctx_lim.get(),  GGML_TYPE_F32, 4, 3, 6);

    ggml_backend_repack_info info = {};
    if (ggml_backend_buft_get_repack_info(&repack_buft, t_1d, &info)) {
        fprintf(stderr, "FAIL: ineligible 1D tensor should not be repacked\n");
        return false;
    }
    if (!ggml_backend_buft_get_repack_info(&repack_buft, dst_bank, &info) ||
        info.layout_id != MOCK_LAYOUT_SWIZZLE_2D ||
        info.slice_bytes != mock_repack_slice_bytes(dst_bank) ||
        info.alloc_bytes != mock_repack_alloc_bytes(dst_bank)) {
        fprintf(stderr, "FAIL: unexpected repack_info for 3D bank tensor\n");
        return false;
    }

    ggml_backend_buffer_ptr host_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_ptr rep_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_rep.get(), &repack_buft));
    ggml_backend_buffer_ptr lim_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_lim.get(), &limited_buft));

    // 2. Path A: Pipelined full-tensor repack_async -> unpack_async & get_tensor
    std::vector<float> ref_2d(32);
    for (size_t i = 0; i < ref_2d.size(); ++i) {
        ref_2d[i] = float(i + 1) * 0.25f;
    }
    memcpy(src_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float));

    if (ggml_backend_tensor_repack_async(&mock_backend, src_2d, dst_2d) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: full-tensor repack_async failed\n");
        return false;
    }
    if (memcmp(dst_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float)) == 0) {
        fprintf(stderr, "FAIL: repacked bytes unexpectedly identical to raw bytes\n");
        return false;
    }

    memset(out_2d->data, 0, ggml_nbytes(out_2d));
    if (ggml_backend_tensor_unpack_async(&mock_backend, dst_2d, out_2d) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: full-tensor unpack_async failed\n");
        return false;
    }
    if (memcmp(out_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: unpack_async did not restore canonical bytes\n");
        return false;
    }

    std::vector<float> get_2d(32, 0.0f);
    ggml_backend_tensor_get(dst_2d, get_2d.data(), 0, ggml_nbytes(dst_2d));
    if (memcmp(get_2d.data(), ref_2d.data(), ref_2d.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: ggml_backend_tensor_get did not restore canonical bytes\n");
        return false;
    }

    // 3. Path B: MoE-cache-style 3D per-slice repack & unpack + ZERO_IS_ZERO
    ggml_backend_buffer_clear(rep_buf.get(), 0);
    // Re-repack dst_2d? Not needed below; focus on dst_bank.
    const size_t slice_elems = 4 * 3;
    std::vector<float> ref_patch(2 * slice_elems);
    for (size_t i = 0; i < ref_patch.size(); ++i) {
        ref_patch[i] = float(i + 10);
    }
    memcpy(patch_2s->data, ref_patch.data(), ref_patch.size() * sizeof(float));

    // Write slices [2, 4) into 6-slice bank
    if (ggml_backend_tensor_repack_slices_async(&mock_backend, patch_2s, dst_bank, 2, 2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: repack_slices_async failed\n");
        return false;
    }

    memset(out_2s->data, 0, ggml_nbytes(out_2s));
    if (ggml_backend_tensor_unpack_slices_async(&mock_backend, dst_bank, out_2s, 2, 2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: unpack_slices_async failed\n");
        return false;
    }
    if (memcmp(out_2s->data, ref_patch.data(), ref_patch.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: unpack_slices_async mismatch on slices [2, 4)\n");
        return false;
    }

    // Verify full bank readback: slices 0,1,4,5 are zero (ZERO_IS_ZERO), slices 2,3 match ref_patch
    std::vector<float> ref_bank(6 * slice_elems, 0.0f);
    memcpy(ref_bank.data() + 2 * slice_elems, ref_patch.data(), ref_patch.size() * sizeof(float));
    ggml_backend_tensor_get(dst_bank, out_bank->data, 0, ggml_nbytes(dst_bank));
    if (memcmp(out_bank->data, ref_bank.data(), ref_bank.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: full bank readback mismatch (slice isolation or ZERO_IS_ZERO violated)\n");
        return false;
    }

    // 4. Path C: Chunked set_tensor_async + tensor_repack_finalize_async & multi-buffer buffer_repack_finalize_async
    const size_t total_bytes = ggml_nbytes(dst_chunk);
    const size_t half_bytes  = total_bytes / 2;
    const auto * raw_bytes   = reinterpret_cast<const uint8_t *>(ref_2d.data());
    ggml_backend_tensor_set_async(&mock_backend, dst_chunk, raw_bytes, 0, half_bytes);
    ggml_backend_tensor_set_async(&mock_backend, dst_chunk, raw_bytes + half_bytes, half_bytes, total_bytes - half_bytes);

    if (ggml_backend_tensor_repack_finalize_async(&mock_backend, dst_chunk) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: tensor_repack_finalize_async failed\n");
        return false;
    }
    if (memcmp(dst_chunk->data, ref_2d.data(), total_bytes) == 0) {
        fprintf(stderr, "FAIL: tensor_repack_finalize_async did not transform raw bytes\n");
        return false;
    }
    std::vector<float> get_chunk(32, 0.0f);
    ggml_backend_tensor_get(dst_chunk, get_chunk.data(), 0, total_bytes);
    if (memcmp(get_chunk.data(), ref_2d.data(), total_bytes) != 0) {
        fprintf(stderr, "FAIL: finalized chunk tensor unpack mismatch\n");
        return false;
    }

    // Multi-buffer finalize forwarding
    ggml_backend_buffer_t sub_a = ggml_backend_buft_alloc_buffer(&repack_buft, ggml_backend_buft_get_alloc_size(&repack_buft, dst_mb_a));
    ggml_backend_buffer_t sub_b = ggml_backend_buft_alloc_buffer(&repack_buft, ggml_backend_buft_get_alloc_size(&repack_buft, dst_mb_b));
    if (ggml_backend_tensor_alloc(sub_a, dst_mb_a, ggml_backend_buffer_get_base(sub_a)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(sub_b, dst_mb_b, ggml_backend_buffer_get_base(sub_b)) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: multi_buffer sub-tensor alloc failed\n");
        ggml_backend_buffer_free(sub_a);
        ggml_backend_buffer_free(sub_b);
        return false;
    }
    ggml_backend_buffer_t subs[2] = { sub_a, sub_b };
    ggml_backend_buffer_ptr multi_buf(ggml_backend_multi_buffer_alloc_buffer(subs, 2));

    std::vector<float> ref_mb(16);
    for (size_t i = 0; i < ref_mb.size(); ++i) {
        ref_mb[i] = float(i + 100);
    }
    ggml_backend_tensor_set(dst_mb_a, ref_mb.data(), 0, ggml_nbytes(dst_mb_a));
    ggml_backend_tensor_set(dst_mb_b, ref_mb.data(), 0, ggml_nbytes(dst_mb_b));

    if (ggml_backend_buffer_repack_finalize_async(&mock_backend, multi_buf.get()) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: multi_buffer repack_finalize_async failed\n");
        return false;
    }
    std::vector<float> out_mb(16, 0.0f);
    ggml_backend_tensor_get(dst_mb_a, out_mb.data(), 0, ggml_nbytes(dst_mb_a));
    if (memcmp(out_mb.data(), ref_mb.data(), ggml_nbytes(dst_mb_a)) != 0 ||
        memcmp(dst_mb_a->data, ref_mb.data(), ggml_nbytes(dst_mb_a)) == 0) {
        fprintf(stderr, "FAIL: multi_buffer sub_a finalize/unpack failed\n");
        return false;
    }
    ggml_backend_tensor_get(dst_mb_b, out_mb.data(), 0, ggml_nbytes(dst_mb_b));
    if (memcmp(out_mb.data(), ref_mb.data(), ggml_nbytes(dst_mb_b)) != 0 ||
        memcmp(dst_mb_b->data, ref_mb.data(), ggml_nbytes(dst_mb_b)) == 0) {
        fprintf(stderr, "FAIL: multi_buffer sub_b finalize/unpack failed\n");
        return false;
    }

    // 5. Capability gating: buft without SLICE_NE2 / UNPACK must reject slice repack and unpack
    if (ggml_backend_tensor_repack_slices_async(&mock_backend, patch_2s, dst_lim, 0, 2) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: buft without SLICE_NE2 should reject slice repack\n");
        return false;
    }
    if (ggml_backend_tensor_unpack_async(&mock_backend, dst_lim, out_bank) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: buft without UNPACK should reject unpack_async\n");
        return false;
    }

    // 6. Regression: canonical default_buft on the SAME device must NOT dispatch to iface->repack_async/unpack_async
    ggml_context_ptr ctx_def(ggml_init(p));
    ggml_tensor * def_2d   = ggml_new_tensor_2d(ctx_def.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * def_bank = ggml_new_tensor_3d(ctx_def.get(), GGML_TYPE_F32, 4, 3, 6);
    ggml_backend_buffer_ptr def_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_def.get(), &default_buft));

    const int repack_before = stats.repack_calls;
    const int unpack_before = stats.unpack_calls;
    if (ggml_backend_tensor_repack_async(&mock_backend, src_2d, def_2d) != GGML_STATUS_SUCCESS ||
        memcmp(def_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: default_buft repack_async should perform canonical copy\n");
        return false;
    }
    memset(out_2d->data, 0, ggml_nbytes(out_2d));
    if (ggml_backend_tensor_unpack_async(&mock_backend, def_2d, out_2d) != GGML_STATUS_SUCCESS ||
        memcmp(out_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: default_buft unpack_async should perform canonical copy\n");
        return false;
    }
    ggml_backend_buffer_clear(def_buf.get(), 0);
    if (ggml_backend_tensor_repack_slices_async(&mock_backend, patch_2s, def_bank, 1, 2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: default_buft repack_slices_async fallback failed\n");
        return false;
    }
    memset(out_2s->data, 0, ggml_nbytes(out_2s));
    if (ggml_backend_tensor_unpack_slices_async(&mock_backend, def_bank, out_2s, 1, 2) != GGML_STATUS_SUCCESS ||
        memcmp(out_2s->data, ref_patch.data(), ref_patch.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: default_buft unpack_slices_async fallback mismatch\n");
        return false;
    }
    if (stats.repack_calls != repack_before || stats.unpack_calls != unpack_before) {
        fprintf(stderr, "FAIL: default_buft erroneously dispatched into repack/unpack hooks\n");
        return false;
    }

    // 7. Regression: ineligible tensor in repack_buft and repack->repack copies must fail cleanly
    ggml_context_ptr ctx_inelig(ggml_init(p));
    ggml_tensor * rep_1d = ggml_new_tensor_1d(ctx_inelig.get(), GGML_TYPE_F32, 16);
    ggml_backend_buffer_ptr inelig_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_inelig.get(), &repack_buft));
    if (ggml_backend_tensor_repack_async(&mock_backend, t_1d, rep_1d) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: ineligible 1D tensor in repack_buft should fail repack_async\n");
        return false;
    }
    if (ggml_backend_tensor_repack_async(&mock_backend, dst_2d, dst_chunk) != GGML_STATUS_FAILED ||
        ggml_backend_tensor_unpack_async(&mock_backend, dst_2d, dst_chunk) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: repack->repack repack_async/unpack_async should fail\n");
        return false;
    }

    if (stats.repack_calls != 2 || stats.unpack_calls != 2 || stats.finalize_calls != 3) {
        fprintf(stderr, "FAIL: unexpected backend call counts (repack=%d unpack=%d finalize=%d)\n",
                stats.repack_calls, stats.unpack_calls, stats.finalize_calls);
        return false;
    }

    // 8. Regression: unpack from a backend on another device must convert through get_tensor;
    //    tensor_copy would use the canonical buffer's cpy_tensor and copy the repacked bytes
    ggml_backend_device other_dev = {};
    other_dev.reg = &mock_reg;
    mock_backend_stats other_stats;
    ggml_backend other_backend = mock_backend;
    other_backend.device  = &other_dev;
    other_backend.context = &other_stats;

    if (ggml_backend_tensor_repack_async(&mock_backend, src_2d, dst_2d) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: repack_async before the cross-device unpack failed\n");
        return false;
    }
    memset(def_2d->data, 0, ggml_nbytes(def_2d));
    if (ggml_backend_tensor_unpack_async(&other_backend, dst_2d, def_2d) != GGML_STATUS_SUCCESS ||
        memcmp(def_2d->data, ref_2d.data(), ref_2d.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: cross-device unpack into a device buffer copied the repacked bytes\n");
        return false;
    }
    if (other_stats.unpack_calls != 0) {
        fprintf(stderr, "FAIL: cross-device unpack dispatched into the repack hooks\n");
        return false;
    }

    // 9. a non-default, non-host buffer type of the device is not assumed to hold plain bytes
    ggml_context_ptr ctx_lim2(ggml_init(p));
    ggml_tensor * lim_2d = ggml_new_tensor_2d(ctx_lim2.get(), GGML_TYPE_F32, 8, 4);
    mock_buft_ctx other_buft_ctx = { "MOCK_GPU_OTHER", GGML_BACKEND_REPACK_CAP_NONE, true };
    ggml_backend_buffer_type other_buft = { mock_buft_iface, &mock_dev, &other_buft_ctx };
    ggml_backend_buffer_ptr other_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_lim2.get(), &other_buft));
    if (ggml_backend_tensor_repack_async(&mock_backend, src_2d, lim_2d) != GGML_STATUS_FAILED ||
        ggml_backend_tensor_unpack_async(&mock_backend, lim_2d, out_2d) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: non-default buffer type should be rejected by the raw fallbacks\n");
        return false;
    }

    g_mock_default_buft = nullptr;
    return true;
}

// the CPU backend's extra buffer types (CPU_REPACK) keep their own layout without exporting the
// repack interface: the fallbacks must fail instead of reading or writing them as plain bytes
static bool test_cpu_extra_buft_rejected() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        fprintf(stderr, "FAIL: no CPU device\n");
        return false;
    }
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack_buft = nullptr;
    for (ggml_backend_buffer_type_t * b = get_extra ? get_extra(dev) : nullptr; b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            repack_buft = *b;
        }
    }
    if (repack_buft == nullptr) {
        printf("test-backend-repack: no CPU_REPACK buffer type, skipping CPU extra buffer test\n");
        return true;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    ggml_init_params p = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context_ptr ctx_rep(ggml_init(p));
    ggml_context_ptr ctx_host(ggml_init(p));
    ggml_tensor * w     = ggml_new_tensor_3d(ctx_rep.get(),  GGML_TYPE_Q4_0, 256, 8, 4);
    ggml_tensor * full  = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_Q4_0, 256, 8, 4);
    ggml_tensor * slice = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_Q4_0, 256, 8, 1);
    ggml_backend_buffer_ptr host_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_ptr rep_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_rep.get(), repack_buft));

    memset(full->data, 0x11, ggml_nbytes(full));
    memset(slice->data, 0x22, ggml_nbytes(slice));
    ggml_backend_tensor_set(w, full->data, 0, ggml_nbytes(w));

    if (ggml_backend_buft_is_repack(repack_buft)) {
        printf("test-backend-repack: CPU_REPACK exports the repack interface, skipping CPU extra buffer test\n");
        return true;
    }
    if (ggml_backend_tensor_unpack_async(backend.get(), w, full) != GGML_STATUS_FAILED ||
        ggml_backend_tensor_unpack_slices_async(backend.get(), w, slice, 1, 1) != GGML_STATUS_FAILED ||
        ggml_backend_tensor_repack_slices_async(backend.get(), slice, w, 1, 1) != GGML_STATUS_FAILED ||
        ggml_backend_tensor_repack_async(backend.get(), full, w) != GGML_STATUS_FAILED) {
        fprintf(stderr, "FAIL: repack/unpack on CPU_REPACK should fail\n");
        return false;
    }
    return true;
}

static const ggml_backend_repack_i mock_deferred_only_iface = {
    /* .struct_size    = */ sizeof(ggml_backend_repack_i),
    /* .buft_get_caps  = */ mock_repack_buft_get_caps,
    /* .buft_get_info  = */ mock_repack_buft_get_info,
    /* .repack_async   = */ nullptr,
    /* .unpack_async   = */ nullptr,
    /* .finalize_async = */ mock_finalize_async,
};

static const ggml_backend_repack_i * mock_get_deferred_only_iface(void) {
    return &mock_deferred_only_iface;
}

static void * mock_deferred_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_repack_get_iface") == 0) {
        return (void *) mock_get_deferred_only_iface;
    }
    return nullptr;
}

// Regression: repack_async fallback on a DEFERRED_FINALIZE-only backend must also finalize dst
static bool test_deferred_only_fallback() {
    ggml_backend_reg reg = {};
    reg.api_version            = GGML_BACKEND_API_VERSION;
    reg.iface.get_proc_address = mock_deferred_reg_get_proc_address;

    ggml_backend_device dev = {};
    dev.reg = &reg;

    mock_backend_stats stats;
    ggml_backend backend = {};
    backend.device              = &dev;
    backend.context             = &stats;
    backend.iface.get_name      = mock_backend_get_name;
    backend.iface.free          = mock_backend_free;
    backend.iface.synchronize   = mock_backend_synchronize;
    backend.iface.graph_compute = mock_backend_graph_compute;

    mock_buft_ctx buft_ctx = {
        "MOCK_DEFERRED_REPACK",
        GGML_BACKEND_REPACK_CAP_REPACK | GGML_BACKEND_REPACK_CAP_UNPACK | GGML_BACKEND_REPACK_CAP_DEFERRED_FINALIZE,
        true,
    };
    ggml_backend_buffer_type buft = { mock_buft_iface, &dev, &buft_ctx };

    ggml_init_params p = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
    ggml_context_ptr ctx_host(ggml_init(p));
    ggml_context_ptr ctx_dst(ggml_init(p));

    ggml_tensor * src = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * out = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx_dst.get(),  GGML_TYPE_F32, 8, 4);

    ggml_backend_buffer_ptr host_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_ptr dst_buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dst.get(), &buft));

    std::vector<float> ref(32);
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] = float(i + 1);
    }
    memcpy(src->data, ref.data(), ref.size() * sizeof(float));

    if (ggml_backend_tensor_repack_async(&backend, src, dst) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: deferred-only repack_async fallback failed\n");
        return false;
    }
    if (stats.finalize_calls != 1 || memcmp(dst->data, ref.data(), ref.size() * sizeof(float)) == 0) {
        fprintf(stderr, "FAIL: deferred-only repack_async fallback did not finalize dst\n");
        return false;
    }
    memset(out->data, 0, ggml_nbytes(out));
    if (ggml_backend_tensor_unpack_async(&backend, dst, out) != GGML_STATUS_SUCCESS ||
        memcmp(out->data, ref.data(), ref.size() * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: deferred-only unpack_async fallback mismatch\n");
        return false;
    }
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();

    if (!test_non_repack_defaults()) {
        return 1;
    }
    if (!test_mock_gpu_repack_contract()) {
        return 1;
    }
    if (!test_deferred_only_fallback()) {
        return 1;
    }
    if (!test_cpu_extra_buft_rejected()) {
        return 1;
    }
    printf("test-backend-repack: all tests passed\n");
    return 0;
}

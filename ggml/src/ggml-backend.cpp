// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <mutex>
#include <atomic>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

// 28 Oct 2026: coalesced fallback for buffers without set/get_tensor_2d (see ggml_backend_tensor_set_2d)
#define GGML_BACKEND_2D_CHUNK ((size_t) 64*1024*1024)
static bool ggml_backend_2d_coalesce_enabled(void) {
    static const bool on = [] { const char * e = getenv("GGML_BACKEND_2D_COALESCE"); return !e || atoi(e) != 0; }();
    return on;
}

// pinned staging for the coalesced copies: one GGML_BACKEND_2D_CHUNK buffer per device, kept for the process
struct ggml_backend_2d_staging {
    std::vector<uint8_t> vec;
    uint8_t * ptr = nullptr;
    std::unique_lock<std::mutex> lock;
};

static void ggml_backend_2d_staging_get(ggml_backend_buffer_t buf, size_t size, ggml_backend_2d_staging & st) {
    static const bool pinned = [] { const char * e = getenv("GGML_BACKEND_2D_PINNED"); return !e || atoi(e) != 0; }();
    static std::mutex mtx;
    static std::unordered_map<ggml_backend_dev_t, ggml_backend_buffer_t> bufs;
    ggml_backend_dev_t dev = pinned && size <= GGML_BACKEND_2D_CHUNK && buf->buft ? ggml_backend_buft_get_device(buf->buft) : nullptr;
    if (dev) {
        st.lock = std::unique_lock<std::mutex>(mtx);
        auto it = bufs.find(dev);
        if (it == bufs.end()) {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
            ggml_backend_buffer_t hb = hbt ? ggml_backend_buft_alloc_buffer(hbt, GGML_BACKEND_2D_CHUNK) : nullptr;
            it = bufs.emplace(dev, hb).first;
        }
        if (it->second) {
            st.ptr = (uint8_t *) ggml_backend_buffer_get_base(it->second);
            return;
        }
        st.lock.unlock();
    }
    st.vec.resize(size);
    st.ptr = st.vec.data();
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        if (n_copies > 1 && size > 0 && stride_tensor == size && ggml_backend_2d_coalesce_enabled()) {
            // device rows are back to back: gather on the host, one transfer per chunk
            const size_t rows_per_chunk = std::max<size_t>(1, GGML_BACKEND_2D_CHUNK / size);
            ggml_backend_2d_staging staging;
            ggml_backend_2d_staging_get(buf, std::min(n_copies, rows_per_chunk) * size, staging);
            for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_chunk) {
                const size_t n = std::min(rows_per_chunk, n_copies - i0);
                for (size_t i = 0; i < n; i++) {
                    memcpy(staging.ptr + i*size, (const char *) data + (i0 + i)*stride_data, size);
                }
                ggml_backend_tensor_set(tensor, staging.ptr, offset + i0*size, n*size);
            }
            return;
        }
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        // one transfer per chunk when the rows are back to back on the device, or the gaps at most double the bytes read
        if (n_copies > 1 && size > 0 && stride_tensor >= size && stride_tensor <= 2*size && ggml_backend_2d_coalesce_enabled()) {
            const size_t rows_per_chunk = std::max<size_t>(1, GGML_BACKEND_2D_CHUNK / stride_tensor);
            ggml_backend_2d_staging staging;
            ggml_backend_2d_staging_get(buf, std::min(n_copies, rows_per_chunk) * stride_tensor, staging);
            for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_chunk) {
                const size_t n = std::min(rows_per_chunk, n_copies - i0);
                ggml_backend_tensor_get(tensor, staging.ptr, offset + i0*stride_tensor, (n - 1)*stride_tensor + size);
                for (size_t i = 0; i < n; i++) {
                    memcpy((char *) data + (i0 + i)*stride_data, staging.ptr + i*stride_tensor, size);
                }
            }
            return;
        }
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

// arc/mask-tail-mem (28 Nov 2026), LLAMA_KQ_MASK_TAIL=2: a host attention mask [ne0, ne1] f16 with this hint in
// op_params[14] and the first tail column col0 in op_params[15] holds valid data only in columns >= col0 of every row
// and in row 0's columns < col0 (a prefix that is the same for every row). Its copy to a device buffer writes the
// tail of every row and row 0's prefix to every row (set_tensor_2d with stride_data 0), so the device tensor is the
// full mask byte for byte while only the tail and one prefix row cross the bus (when the buffer has a 2-D path).
#define GGML_BACKEND_MASK_TAIL_HINT 0x4D4B5432
// ggml-backend-meta.cpp: the same 2-D write to every card of a mirrored meta tensor (false: not one)
bool ggml_backend_meta_mirrored_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies,
                                       size_t stride_tensor, size_t stride_data);

static bool ggml_backend_mask_tail_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (src->op != GGML_OP_NONE || src->op_params[14] != GGML_BACKEND_MASK_TAIL_HINT || src->type != GGML_TYPE_F16 ||
        ggml_backend_buffer_is_host(dst->buffer) || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        src->ne[2] != 1 || src->ne[3] != 1) {
        return false;
    }
    const int64_t col0 = src->op_params[15];
    if (col0 <= 0 || col0 >= src->ne[0]) {
        return false;
    }
    const size_t es   = ggml_element_size(src);
    const size_t nb1  = src->nb[1];
    const size_t nrow = (size_t) src->ne[1];
    {
        static int n_dbg = 0;
        if (n_dbg++ < 4 || (getenv("LLAMA_KQ_MASK_TAIL_LOG") && n_dbg < 2000)) {
            fprintf(stderr, "[backend] LLAMA_KQ_MASK_TAIL=2 upload: %lld x %lld mask, tail from column %lld (%.2f MB of %.2f MB), prefix row broadcast to %s\n",
                    (long long) src->ne[0], (long long) src->ne[1], (long long) col0,
                    (double) (src->ne[0] - col0) * es * nrow / 1e6, (double) ggml_nbytes(src) / 1e6, ggml_backend_buffer_name(dst->buffer));
        }
    }
    // tail of every row, then row 0's prefix to every row (disjoint bytes; each card's writes are queued in order)
    const char * tail = (const char *) src->data + col0*es;
    const size_t tsz  = (src->ne[0] - col0)*es;
    if (!ggml_backend_meta_mirrored_set_2d(dst, tail, col0*es, tsz, nrow, nb1, nb1)) {
        ggml_backend_tensor_set_2d(dst, tail, col0*es, tsz, nrow, nb1, nb1);
    }
    if (!ggml_backend_meta_mirrored_set_2d(dst, src->data, 0, col0*es, nrow, nb1, 0)) {
        ggml_backend_tensor_set_2d(dst, src->data, 0, col0*es, nrow, nb1, 0);
    }
    return true;
}

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer) && ggml_backend_mask_tail_copy(src, dst)) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_sched_gc_entry;
static std::atomic<uint64_t> g_sched_gc_tag_next{1}; // GGML_SCHED_GRAPH_CACHE graph tags, unique across schedulers

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    bool aio_pending[GGML_SCHED_MAX_BACKENDS]; // GGML_SCHED_ASYNC_IO: queued device -> host reads per backend

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them

    // arc/draft-chain (ggml_backend_sched_set_input_nosync): the copies of host inputs into a split are queued behind
    // the split backend's pending work instead of waiting for it (false = wait, as before)
    bool input_nosync;
    // arc/boundary GGML_SCHED_GRAPH_CACHE (unset = off), see ggml_backend_sched_graph_cache_store
    bool                  gc_env;      // switch set: every alloc_graph gets a tag that selects the meta backend's per-graph containers
    int                   gc_max;      // entry limit (0 = no caching on this scheduler)
    uint64_t              gc_tag;      // tag of the graph the scheduler holds now
    struct ggml_cgraph *  gc_last_gf;  // graph of the last alloc_graph / _use
    int                   gc_gen;      // galloc realloc count the entries are valid for
    uint64_t              gc_clock;
    std::vector<struct ggml_sched_gc_entry *> * gc_entries;
    int64_t               gc_n[6];     // hits, misses, stores, evictions, clears, stale
};

// one cached graph (GGML_SCHED_GRAPH_CACHE)
struct ggml_sched_gc_entry {
    uint64_t             key;
    struct ggml_cgraph * gf;
    int                  gf_n_nodes, gf_n_leafs;
    uint64_t             gf_uid;   // set by the split at gf's alloc; a gf rebuilt and allocated again has a new one
    uint64_t             tag;
    int                  gen;
    uint64_t             last_use;
    std::vector<ggml_backend_sched_split>      splits;        // inputs / inputs_capacity fields not used
    std::vector<std::vector<ggml_tensor *>>    split_inputs;
    std::vector<ggml_tensor *>                 gnodes, gleafs; // the scheduler's graph copy
    std::vector<int>                           node_ids, leaf_ids;
    int                                        graph_size;
    std::vector<ggml_tensor *>                 graph_inputs;
    std::vector<char>                          ctxbuf;        // used part of context_buffer (input copies, deps)
    std::vector<size_t>                        h_idx;         // hash entries
    std::vector<ggml_tensor *>                 h_key;
    std::vector<int>                           h_bid;
    std::vector<ggml_tensor *>                 h_copies;      // [entry][n_backends * n_copies]
    std::vector<char>                          h_req;
    std::vector<std::pair<ggml_backend_t, uint64_t>> meta_uids; // meta splits whose plan is kept
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        sched->hv_tensor_requires_copy[src_id] = true;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

// GGML_SCHED_ORDERED=1 (with GGML_SYCL_WORKER=1; 16 Nov 2026, 3 x B70): the GPU backends execute everything that
// touches their memory as jobs in call order (graphs, host writes with the data snapshotted, reads, device-to-device
// copies). The waits below that protect a split's inputs from being overwritten, and the synchronize before a
// re-reservation, are then not needed, and without them the calling thread can hand the next ubatch to the first
// device while later devices still work on the previous one. No input copies (n_copies stays 1).
static bool ggml_sched_ordered_env(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("GGML_SCHED_ORDERED");
        v = e ? atoi(e) : 0;
    }
    return v > 0;
}
static bool ggml_sched_ordered(ggml_backend_t backend) {
    return ggml_sched_ordered_env() && ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

// arc/boundary (26 Nov 2026): GGML_SCHED_INPUT_NOSYNC=1 (unset = off): no host wait for the split backend before the
// user inputs of a split are copied to it. The wait is there because the copy overwrites memory the previous graph
// may still read; it is not needed for a backend that takes a snapshot of the host data when the copy is called and
// runs the device write on the same in-order queue as its kernels (the SYCL upload staging does both: the write is
// queued behind the previous graph, and a staging slot is only reused after its own write is done). Without the wait
// the next graph's inputs, plan and first segments are queued while the cards still compute the previous graph.
static bool ggml_sched_input_nosync(ggml_backend_t backend) {
    static const bool on = [] { const char * e = getenv("GGML_SCHED_INPUT_NOSYNC"); return e && atoi(e) != 0; }();
    return on && ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        if (sched->callback_realloc != NULL) {
            sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
        }

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && !graph_size_changed;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        // (GGML_SCHED_ORDERED: jobs in flight keep the addresses they were given; a backend that has to free a buffer
        // waits for its own jobs)
        for (int i = 0; i < sched->n_backends; i++) {
            if (!ggml_sched_ordered(sched->backends[i])) {
                ggml_backend_synchronize(sched->backends[i]);
            }
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// G3g2: set while a split's inputs are copied after one up-front synchronize of the split backend
static thread_local bool g_sched_split_synced = false;
static thread_local bool g_sched_ran_ahead = false; // G8 run-ahead: a split skipped its wait in this lockstep compute

// G8 lockstep: set while two schedulers are computed split by split (forces the one-sync path and the precopy)
static bool g_sched_lockstep = false;
static ggml_backend_sched_precopy_fn g_sched_precopy_fn = NULL;
void ggml_backend_sched_set_precopy_fn(ggml_backend_sched_precopy_fn fn) {
    g_sched_precopy_fn = fn;
}

static ggml_backend_sched_precopy_ctl_fn g_sched_precopy_ctl_fn = NULL;
void ggml_backend_sched_set_precopy_ctl_fn(ggml_backend_sched_precopy_ctl_fn fn) {
    g_sched_precopy_ctl_fn = fn;
}
static bool ggml_sched_precopy_on() {
    static const bool on = [] { const char * e = getenv("GGML_SCHED_PRECOPY"); return e && atoi(e) != 0; }();
    return on || g_sched_lockstep;
}

// returns true if the copy is reading asynchronously from host memory, to safely write to the memory a synchronization on the split backend is then needed
static bool ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
    const int split_id = (int) (split - sched->splits); // for the GGML_SCHED_WHY debug prints

    // read before the previous split, wait for the copy only
    if (split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    // without pipeline parallelism the input copy has a single slot, so it can be written in order on the split backend
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // arc/prompt-attn: GGML_SCHED_INPUT_TIMING=1 logs host time of the wait + copy of user inputs >= 1 MB
        static const bool in_timing = getenv("GGML_SCHED_INPUT_TIMING") != nullptr;
        const bool    time_it = in_timing && ggml_nbytes(input) >= (1u << 20);
        const int64_t t_in0   = time_it ? ggml_time_us() : 0;
        int64_t       t_in1   = 0;
        struct in_stat { int64_t n = 0, wait_us = 0, copy_us = 0; double mb = 0; };
        static in_stat in_st;
        auto in_done = [&]() {
            if (!time_it) {
                return;
            }
            const int64_t t2 = ggml_time_us();
            in_st.n++; in_st.wait_us += t_in1 - t_in0; in_st.copy_us += t2 - t_in1; in_st.mb += ggml_nbytes(input) / 1e6;
            if (in_st.n % 16 == 0) {
                fprintf(stderr, "[sched] GGML_SCHED_INPUT_TIMING: %lld inputs >= 1 MB, mean wait %.2f ms, mean copy %.2f ms, mean %.1f MB (last %s)\n",
                        (long long) in_st.n, in_st.wait_us / 1000.0 / in_st.n, in_st.copy_us / 1000.0 / in_st.n, in_st.mb / in_st.n, input->name);
                in_st = in_stat();
            }
        };
        if (ggml_sched_ordered(split_backend)) {
            // the backend snapshots the data and queues the write
        } else if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 3 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else if (sched->input_nosync && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer)) {
            // arc/draft-chain: the write is queued behind the backend's pending work (in-order queue)
        } else if (!g_sched_split_synced && !ggml_sched_input_nosync(split_backend)) {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 4 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_synchronize(split_backend);
        }
        ggml_trace("iw1", split_backend_id, 0);   // arc/boundary: waited for the split backend (or not)
        t_in1 = time_it ? ggml_time_us() : 0;
        ggml_backend_tensor_copy(input, input_cpy);
        in_done();
        ggml_trace("iu1", (int64_t) ggml_nbytes(input), strstr(input->name, "mask") != NULL ? 1 : 0);
        return false;
    }

    // GGML_SCHED_ASYNC_IO=1: plain device <-> host copies without blocking waits
    static const bool aio_env = [] { const char * e = getenv("GGML_SCHED_ASYNC_IO"); return e && atoi(e) != 0; }();
    if (aio_env && sched->n_copies == 1 && input->buffer &&
        ggml_backend_buffer_get_usage(input->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_are_same_layout(input, input_cpy)) {
        const bool src_host = ggml_backend_buffer_is_host(input->view_src ? input->view_src->buffer : input->buffer);
        const bool dst_host = ggml_backend_buffer_is_host(input_cpy->buffer);
        if (!src_host && dst_host && input_backend->iface.get_tensor_async &&
            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 5 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_synchronize(split_backend); // CPU: no-op
            ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
            sched->aio_pending[ggml_backend_sched_backend_id(sched, input_backend)] = true;
            return false;
        }
        if (src_host && !dst_host && split_backend->iface.set_tensor_async &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 6 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_synchronize(input_backend); // CPU: no-op
            ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
            return false;
        }
    }

    // arc/boundary: GGML_SCHED_INPUT_NOSYNC=1: the result of a host (CPU) split is copied like a user input: the
    // backend takes a snapshot of the host data now and queues the device write behind what it already runs
    // arc/stack-1126: either switch takes this path (arc/draft-chain: ggml_backend_sched_set_input_nosync)
    if ((ggml_sched_input_nosync(split_backend) || sched->input_nosync) && input_backend != NULL && input->buffer != NULL &&
        sched->events[split_backend_id][sched->cur_copy] == NULL && !ggml_backend_sched_is_host_weight(input) &&
        ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
        ggml_backend_buffer_is_host(input->buffer)) {
        ggml_backend_tensor_copy(input, input_cpy);
        ggml_trace("hu1", (int64_t) ggml_nbytes(input), 0);
        return false; // synchronous copy: no host read left pending
    }

    // wait for the split backend to finish using the input before overwriting it
    if (ggml_sched_ordered(split_backend)) {
        // the write is queued behind the backend's jobs
    } else if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 7 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else if (!g_sched_split_synced) {
        { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 8 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
        ggml_backend_synchronize(split_backend);
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return false;
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        if (ggml_sched_ordered(split_backend) &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            // host -> device: the backend snapshots the data and queues the write
            ggml_backend_tensor_copy(input, input_cpy);
            return false;
        }
        { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 11 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 12 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 13 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
    ggml_trace("hu1", (int64_t) ggml_nbytes(input), 1);   // arc/boundary trace
    return false;
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    // GGML_SCHED_PREFETCH=0 (measurement switch, 18 Nov 2026): no prefetch of the next split's inputs (default: on, as upstream)
    static const bool prefetch_on = [] { const char * e = getenv("GGML_SCHED_PREFETCH"); return !e || atoi(e) != 0; }();
    if (!prefetch_on) {
        return;
    }
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}
// GGML_SCHED_TIMING=1 (27 Oct 2026): CPU time per backend in input copies (incl. waiting for the source) and in
// graph_compute_async (building and submitting a split), printed every 64 graphs.
static bool ggml_sched_timing_on() {
    static const bool on = [] { const char * e = getenv("GGML_SCHED_TIMING"); return e && atoi(e) != 0; }();
    return on;
}
static int64_t g_st_copy_us[GGML_SCHED_MAX_BACKENDS], g_st_comp_us[GGML_SCHED_MAX_BACKENDS], g_st_wall_us;
static int64_t g_st_splits[GGML_SCHED_MAX_BACKENDS], g_st_graphs;

static enum ggml_status ggml_backend_sched_compute_splits_impl(ggml_backend_sched_t sched);

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    if (!ggml_sched_timing_on()) {
        ggml_trace("gr0", sched->n_splits, 0);
        enum ggml_status st0 = ggml_backend_sched_compute_splits_impl(sched);
        ggml_trace("gr1", sched->n_splits, 0);
        return st0;
    }
    const int64_t t0 = ggml_time_us();
    enum ggml_status st = ggml_backend_sched_compute_splits_impl(sched);
    g_st_wall_us += ggml_time_us() - t0;
    if (++g_st_graphs % 64 == 0) {
        fprintf(stderr, "sched timing over %lld graphs (ms per graph): wall %.3f", (long long) g_st_graphs, g_st_wall_us / 1000.0 / g_st_graphs);
        for (int b = 0; b < sched->n_backends; b++) {
            fprintf(stderr, " | %s: splits %.1f copy %.3f compute %.3f", ggml_backend_name(sched->backends[b]),
                (double) g_st_splits[b] / g_st_graphs, g_st_copy_us[b] / 1000.0 / g_st_graphs, g_st_comp_us[b] / 1000.0 / g_st_graphs);
        }
        fprintf(stderr, "\n");
    }
    return st;
}

// MERGE (unified/main): GGML_SCHED_TIMING of the 27B line (synchronizes after every split; =2 averages the small
// graphs), moved out of the per-graph loop into file-scope state because ggml_backend_sched_compute_split_one() runs one
// split per call. The GLM line's own non-synchronizing GGML_SCHED_TIMING counters (g_st_*) run beside it: the same
// switch turns both on.
static double  g_tm_copy[GGML_SCHED_MAX_BACKENDS], g_tm_comp[GGML_SCHED_MAX_BACKENDS];
static double  g_tm_wbytes[GGML_SCHED_MAX_BACKENDS], g_tm_obytes[GGML_SCHED_MAX_BACKENDS];
static int     g_tm_nsplit[GGML_SCHED_MAX_BACKENDS];
static int64_t g_tm_start;

static void ggml_sched_tm_begin() {
    if (!ggml_sched_timing_on()) {
        return;
    }
    for (int b = 0; b < GGML_SCHED_MAX_BACKENDS; b++) {
        g_tm_copy[b] = g_tm_comp[b] = g_tm_wbytes[b] = g_tm_obytes[b] = 0.0;
        g_tm_nsplit[b] = 0;
    }
    g_tm_start = ggml_time_us();
}

static void ggml_sched_tm_end(ggml_backend_sched_t sched) {
    if (!ggml_sched_timing_on()) {
        return;
    }
    const double * tm_copy   = g_tm_copy;
    const double * tm_comp   = g_tm_comp;
    const double * tm_wbytes = g_tm_wbytes;
    const double * tm_obytes = g_tm_obytes;
    const int *    tm_nsplit = g_tm_nsplit;
    // GGML_SCHED_TIMING=2: average the small (decode) graphs, print every 64
    static const int tm_mode = [] { const char * e = getenv("GGML_SCHED_TIMING"); return e ? atoi(e) : 0; }();
    static double tm_acc_copy[GGML_SCHED_MAX_BACKENDS] = {0}, tm_acc_comp[GGML_SCHED_MAX_BACKENDS] = {0}, tm_acc_total = 0;
    static int    tm_acc_split[GGML_SCHED_MAX_BACKENDS] = {0}, tm_acc_n = 0;
    if (tm_mode == 2) {
        const double total = (ggml_time_us() - g_tm_start) / 1e6;
        if (total < 0.3) {
            for (int b = 0; b < sched->n_backends; b++) {
                tm_acc_copy[b] += tm_copy[b]; tm_acc_comp[b] += tm_comp[b]; tm_acc_split[b] += tm_nsplit[b];
            }
            tm_acc_total += total;
            if (++tm_acc_n == 64) {
                fprintf(stderr, "[sched-timing] %d small graphs: %.2f ms per graph (sync after every split)\n", tm_acc_n, 1e3 * tm_acc_total / tm_acc_n);
                for (int b = 0; b < sched->n_backends; b++) {
                    if (tm_acc_split[b] == 0) {
                        continue;
                    }
                    fprintf(stderr, "[sched-timing]   %-8s splits %5.1f | copy %6.2f ms | compute %6.2f ms per graph\n", ggml_backend_name(sched->backends[b]),
                        (double) tm_acc_split[b] / tm_acc_n, 1e3 * tm_acc_copy[b] / tm_acc_n, 1e3 * tm_acc_comp[b] / tm_acc_n);
                    tm_acc_copy[b] = tm_acc_comp[b] = 0; tm_acc_split[b] = 0;
                }
                tm_acc_total = 0; tm_acc_n = 0;
            }
        }
    }
    if (tm_mode != 2) {
        const double total = (ggml_time_us() - g_tm_start) / 1e6;
        if (total > 0.3) {
            fprintf(stderr, "[sched-timing] graph %.3f s, %d splits\n", total, sched->n_splits);
            for (int b = 0; b < sched->n_backends; b++) {
                if (tm_nsplit[b] == 0) {
                    continue;
                }
                fprintf(stderr, "[sched-timing]   %-8s splits %4d | copy %.3f s: weights %.2f GB (%.1f GB/s), other %.1f MB | compute %.3f s\n",
                    ggml_backend_name(sched->backends[b]), tm_nsplit[b], tm_copy[b], tm_wbytes[b] / 1e9,
                    tm_copy[b] > 0 ? tm_wbytes[b] / 1e9 / tm_copy[b] : 0.0, tm_obytes[b] / 1e6, tm_comp[b]);
            }
        }
    }
}

static enum ggml_status ggml_backend_sched_compute_split_one(ggml_backend_sched_t sched, int split_id, int * p_prev_backend_id) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;
    const bool timing = ggml_sched_timing_on();

    int prev_backend_id = *p_prev_backend_id;

    // MERGE (unified/main): the 27B line's GGML_SCHED_TIMING accumulators (tm_copy, tm_comp, tm_nsplit, ...) are per graph
    // and now live at file scope (g_tm_*, reset in ggml_sched_tm_begin(), reported in ggml_sched_tm_end()), because
    // the GLM line runs one split per call; it is off in lockstep mode (two schedulers share the backend ids)
    const bool tm_on = ggml_sched_timing_on() && !g_sched_lockstep;
    double * const tm_copy   = g_tm_copy;
    double * const tm_comp   = g_tm_comp;
    int * const    tm_nsplit = g_tm_nsplit;

    {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        int64_t tm_t0 = 0;
        if (tm_on) {
            for (int b = 0; b < sched->n_backends; b++) {
                ggml_backend_synchronize(sched->backends[b]);
            }
            tm_t0 = ggml_time_us();
            tm_nsplit[split_backend_id]++;
        }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id &&
            !ggml_sched_ordered(sched->backends[prev_backend_id])) {  // GGML_SCHED_ORDERED: its outputs were snapshotted when queued
            ggml_trace("es0", prev_backend_id, split_backend_id);
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 1 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 2 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        ggml_trace("cp0", split_backend_id, split->n_inputs);
        // arc/boundary: GGML_META_PREPLAN=1 (unset = off): the tensor-split backend plans this split's graph before
        // the input copies (which may wait for the cards), so that the first segment follows the last copy at once
        {
            static const bool preplan = [] { const char * e = getenv("GGML_META_PREPLAN"); return e && atoi(e) != 0; }();
            if (preplan && !sched->callback_eval && ggml_backend_is_meta(split_backend)) {
                ggml_backend_meta_preplan(split_backend, &split->graph);
            }
        }
        const int64_t t_copy0 = timing ? ggml_time_us() : 0;
        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        static const bool inputs_first = [] { const char * e = getenv("GGML_SCHED_INPUTS_FIRST"); return e && atoi(e) != 0; }();
        bool host_read_pending = false; // upstream #30685: async host-input copies (only backends with caps.fast_async_host_input)
        static const bool one_sync = [] { const char * e = getenv("GGML_SCHED_ONE_SYNC"); return e && atoi(e) != 0; }();
        g_sched_split_synced = false;
        if ((one_sync || g_sched_lockstep) && split->n_inputs > 0 && sched->events[split_backend_id][sched->cur_copy] == NULL) {
            // G8 run-ahead: no host wait when every input arrives through a pending GPU-side cross-device copy
            static const int runahead = [] { const char * e = getenv("GGML_SCHED_RUNAHEAD"); return e ? atoi(e) : 0; }();
            bool ahead = runahead > 0 && g_sched_lockstep && g_sched_precopy_fn != NULL && !sched->callback_eval;
            if (ahead && runahead > 1 && split_id % runahead == runahead - 1) {
                ahead = false;
            }
            for (int input_id = 0; ahead && input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * in = split->inputs[input_id];
                if ((in->flags & GGML_TENSOR_FLAG_INPUT) || ggml_backend_sched_is_host_weight(in)) {
                    ahead = false;
                    break;
                }
                ggml_backend_t in_backend = ggml_backend_sched_get_tensor_backend(sched, in);
                if (in_backend == NULL || in_backend == split_backend ||
                    !g_sched_precopy_fn(NULL, split_backend, in, tensor_copy(in, split_backend_id, sched->cur_copy))) {
                    ahead = false;
                }
            }
            if (ahead) {
                ggml_trace("ra0", split_backend_id, split->n_inputs);
                g_sched_ran_ahead = true;
            } else {
                ggml_trace("os0", split_backend_id, split->n_inputs);
                if (!ggml_sched_input_nosync(split_backend)) {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_trace("os1", split_backend_id, split->n_inputs);
            }
            g_sched_split_synced = true;
        }
        if (inputs_first) {
            // G3g: user inputs first (their synchronize then finds nothing of this graph pending on the split backend),
            // then the cross-device intermediates (GPU-side waits only)
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * in = split->inputs[input_id];
                if (!ggml_backend_sched_is_host_weight(in) && (in->flags & GGML_TENSOR_FLAG_INPUT)) {
                    host_read_pending |= ggml_backend_sched_copy_input(sched, split, in);
                }
            }
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * in = split->inputs[input_id];
                if (!ggml_backend_sched_is_host_weight(in) && !(in->flags & GGML_TENSOR_FLAG_INPUT)) {
                    host_read_pending |= ggml_backend_sched_copy_input(sched, split, in);
                }
            }
        } else {
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (!ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input);
            }
        }
        }
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            ggml_backend_synchronize(split_backend);
        }
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                ggml_backend_sched_copy_input(sched, split, input);
            }
        }

        // GGML_SCHED_ASYNC_IO: one wait per producing backend for the queued reads
        for (int b = 0; b < sched->n_backends; b++) {
            if (sched->aio_pending[b]) {
                { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 14 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
                ggml_backend_synchronize(sched->backends[b]);
                sched->aio_pending[b] = false;
            }
        }

        int64_t tm_t1 = 0;
        if (tm_on) {
            ggml_backend_synchronize(split_backend);
            tm_t1 = ggml_time_us();
            tm_copy[split_backend_id] += (tm_t1 - tm_t0) / 1e6;
        }

        g_sched_split_synced = false;
        ggml_trace("cp1", split_backend_id, split->graph.n_nodes);
        const int64_t t_comp0 = timing ? ggml_time_us() : 0;
        if (timing) {
            g_st_copy_us[split_backend_id] += t_comp0 - t_copy0;
            g_st_splits[split_backend_id]++;
        }
        // G9: this split is followed by precopies (same condition as the precopy block below): let the backend keep its
        // last batch open for them
        const bool precopy_follows = g_sched_precopy_ctl_fn != NULL && g_sched_precopy_fn != NULL && ggml_sched_precopy_on() &&
            !sched->callback_eval && split_id + 1 < sched->n_splits && sched->events[split_backend_id][sched->cur_copy] == NULL;
        if (precopy_follows) {
            g_sched_precopy_ctl_fn(split_backend, 1);
        }
        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            ggml_trace("ca1", split_backend_id, split->graph.n_nodes);
            if (timing) {
                g_st_comp_us[split_backend_id] += ggml_time_us() - t_comp0;
            }
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                { static int n_ = 0; if (getenv("GGML_SCHED_WHY") && n_++ < 6) fprintf(stderr, "[sched] sync site 15 split %d of %d (backend %d)\n", split_id, sched->n_splits, split_backend_id); }
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        if (tm_on) {
            ggml_backend_synchronize(split_backend);
            tm_comp[split_backend_id] += (ggml_time_us() - tm_t1) / 1e6;
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        // G8: record the source half of the next split's cross-device inputs now, right behind their producer
        if (g_sched_precopy_fn != NULL && ggml_sched_precopy_on() && !sched->callback_eval && split_id + 1 < sched->n_splits &&
            sched->events[split_backend_id][sched->cur_copy] == NULL) {
            struct ggml_backend_sched_split * nx = &splits[split_id + 1];
            ggml_backend_t nx_backend = sched->backends[nx->backend_id];
            int n_pre = 0;
            for (int input_id = 0; input_id < nx->n_inputs; input_id++) {
                struct ggml_tensor * in = nx->inputs[input_id];
                if ((in->flags & GGML_TENSOR_FLAG_INPUT) || ggml_backend_sched_is_host_weight(in)) {
                    continue;
                }
                ggml_backend_t in_backend = ggml_backend_sched_get_tensor_backend(sched, in);
                if (in_backend == NULL || in_backend == nx_backend) {
                    continue;
                }
                struct ggml_tensor * in_cpy = tensor_copy(in, nx->backend_id, sched->cur_copy);
                if (g_sched_precopy_fn(in_backend, nx_backend, in, in_cpy)) {
                    n_pre++;
                }
            }
            ggml_trace("pc1", split_backend_id, n_pre);
            if (precopy_follows) {
                g_sched_precopy_ctl_fn(split_backend, 2);
            }
        }

        prev_backend_id = split_backend_id;
    }

    *p_prev_backend_id = prev_backend_id;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_sched_compute_splits_impl(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (g_sched_precopy_fn != NULL) {
        g_sched_precopy_fn(NULL, NULL, NULL, NULL); // no halves pending from an aborted graph
    }
    int prev_backend_id = -1;
    ggml_sched_tm_begin();  // 27B line's GGML_SCHED_TIMING (per graph)
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        enum ggml_status st = ggml_backend_sched_compute_split_one(sched, split_id, &prev_backend_id);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    ggml_sched_tm_end(sched);
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_graph_compute_lockstep(ggml_backend_sched_t sched_a, ggml_backend_sched_t sched_b) {
    GGML_ASSERT(sched_a && sched_b);
    GGML_ASSERT(sched_a->is_alloc && sched_b->is_alloc);
    if (g_sched_precopy_fn != NULL) {
        g_sched_precopy_fn(NULL, NULL, NULL, NULL);
    }
    ggml_trace("ls0", sched_a->n_splits, sched_b->n_splits);
    g_sched_lockstep = true;
    enum ggml_status st = GGML_STATUS_SUCCESS;
    int prev_a = -1;
    int prev_b = -1;
    const int n = sched_a->n_splits > sched_b->n_splits ? sched_a->n_splits : sched_b->n_splits;
    for (int split_id = 0; split_id < n && st == GGML_STATUS_SUCCESS; split_id++) {
        if (split_id < sched_a->n_splits) {
            st = ggml_backend_sched_compute_split_one(sched_a, split_id, &prev_a);
        }
        if (st == GGML_STATUS_SUCCESS && split_id < sched_b->n_splits) {
            st = ggml_backend_sched_compute_split_one(sched_b, split_id, &prev_b);
        }
    }
    g_sched_lockstep = false;
    if (g_sched_ran_ahead) {
        // run-ahead: everything is queued; wait for both devices here (also runs the backends' graph cleanup)
        g_sched_ran_ahead = false;
        for (int b = 0; b < sched_a->n_backends; b++) {
            ggml_backend_synchronize(sched_a->backends[b]);
        }
        for (int b = 0; b < sched_b->n_backends; b++) {
            ggml_backend_synchronize(sched_b->backends[b]);
        }
    }
    ggml_trace("ls1", sched_a->n_splits, sched_b->n_splits);
    return st;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;
    // GGML_SCHED_COPIES=2..4: pipeline depth (input copies per split). Each copy costs host and device memory for every
    // split input; with three cards 3 is the useful depth (3 x Arc Pro B70 system: 4 copies needed 11 GB of pinned host memory).
    if (parallel) {
        const char * e = getenv("GGML_SCHED_COPIES");
        if (e != NULL) {
            const int n = atoi(e);
            if (n >= 2 && n <= GGML_SCHED_MAX_COPIES) {
                sched->n_copies = n;
            }
        }
    }

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids   = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies        = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    sched->hv_tensor_requires_copy = (bool *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    {
        // arc/boundary GGML_SCHED_GRAPH_CACHE=<N> (unset / 0 = off)
        const char * e = getenv("GGML_SCHED_GRAPH_CACHE");
        const int n = e ? atoi(e) : 0;
        sched->gc_env = n > 0;
        sched->gc_max = (n > 0 && sched->n_copies == 1) ? n : 0;
        if (sched->gc_max > 0) {
            sched->gc_entries = new std::vector<ggml_sched_gc_entry *>();
        }
        if (n > 0) {
            GGML_LOG_INFO("%s: GGML_SCHED_GRAPH_CACHE=%d: graph cache %s (n_copies %d)\n", __func__, n,
                          sched->gc_max > 0 ? "on" : "off", sched->n_copies);
        }
    }

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    if (sched->gc_entries != NULL) {
        ggml_backend_sched_graph_cache_clear(sched);
        delete sched->gc_entries;
        sched->gc_entries = NULL;
    }
    if (sched->gc_env) {
        ggml_backend_meta_gc_release_tag(sched->gc_tag);
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    if (sched->gc_env) {
        // arc/boundary GGML_SCHED_GRAPH_CACHE: a new tag for this graph's per-card tensors
        ggml_backend_meta_gc_release_tag(sched->gc_tag);   // the previous graph's (kept if an entry pins it)
        sched->gc_tag = g_sched_gc_tag_next.fetch_add(1);
        ggml_backend_meta_gc_set_tag(sched->gc_tag);
    }
    sched->gc_last_gf = NULL;

    ggml_backend_sched_split_graph(sched, graph);
    ggml_trace("sg1", graph->n_nodes, graph->n_leafs);   // arc/boundary: split done; a/b = nodes / leafs of the graph
    ggml_trace("sg2", sched->graph.n_nodes, sched->n_splits);   // (no time) nodes of the scheduler's copy / splits

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    if (sched->gc_entries != NULL) {
        const int gen = ggml_gallocr_get_n_reallocs(sched->galloc);
        if (gen != sched->gc_gen) {
            // the compute buffer moved: the cached graphs' tensor addresses are gone
            if (!sched->gc_entries->empty()) {
                ggml_backend_sched_graph_cache_clear(sched);
            }
            sched->gc_gen = gen;
        }
    }
    sched->gc_last_gf = graph;

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    if (sched->gc_env) {
        ggml_backend_meta_gc_set_tag(sched->gc_tag);   // GGML_SCHED_GRAPH_CACHE: this graph's per-card tensors
    }

    return ggml_backend_sched_compute_splits(sched);
}

// ---------------------------------------------------------------------------------------------------------------------
// arc/boundary GGML_SCHED_GRAPH_CACHE (26 Nov 2026; unset = off): keyed graph cache for decode widths, see ggml-backend.h

static void ggml_sched_gc_report(ggml_backend_sched_t sched) {
    const int64_t n = sched->gc_n[0] + sched->gc_n[1];
    if (n == 0 || (n % 1000) != 0) {
        return;
    }
    int64_t m[3];
    ggml_backend_meta_gc_stats(m);
    GGML_LOG_INFO("sched graph cache: %lld hits, %lld misses, %lld stores, %lld evictions, %lld clears, %lld stale; "
                  "%zu entries; meta plans restored %lld, parked %lld, tags released %lld\n",
                  (long long) sched->gc_n[0], (long long) sched->gc_n[1], (long long) sched->gc_n[2],
                  (long long) sched->gc_n[3], (long long) sched->gc_n[4], (long long) sched->gc_n[5],
                  sched->gc_entries->size(), (long long) m[0], (long long) m[1], (long long) m[2]);
}

static void ggml_sched_gc_free_entry(ggml_backend_sched_t sched, ggml_sched_gc_entry * e) {
    ggml_backend_meta_gc_pin_tag(e->tag, false);
    if (e->tag != sched->gc_tag) {
        ggml_backend_meta_gc_release_tag(e->tag);   // (the graph the scheduler holds is released when it moves on)
    }
    for (auto & mu : e->meta_uids) {
        ggml_backend_meta_gc_keep_plan(mu.first, mu.second, false);
    }
    delete e;
}

int ggml_backend_sched_graph_cache_size(ggml_backend_sched_t sched) {
    return sched->gc_max;
}

void ggml_backend_sched_graph_cache_drop(ggml_backend_sched_t sched, uint64_t key) {
    if (sched->gc_entries == NULL) {
        return;
    }
    auto & ents = *sched->gc_entries;
    for (size_t i = 0; i < ents.size(); i++) {
        if (ents[i]->key == key) {
            ggml_sched_gc_free_entry(sched, ents[i]);
            ents.erase(ents.begin() + i);
            return;
        }
    }
}

void ggml_backend_sched_graph_cache_clear(ggml_backend_sched_t sched) {
    if (sched->gc_entries == NULL) {
        return;
    }
    for (ggml_sched_gc_entry * e : *sched->gc_entries) {
        ggml_sched_gc_free_entry(sched, e);
    }
    if (!sched->gc_entries->empty()) {
        sched->gc_n[4]++;
    }
    sched->gc_entries->clear();
}

void ggml_backend_sched_graph_cache_store(ggml_backend_sched_t sched, struct ggml_cgraph * gf, uint64_t key) {
    if (sched->gc_entries == NULL || !sched->is_alloc || gf == NULL || gf != sched->gc_last_gf) {
        return;
    }
    auto & ents = *sched->gc_entries;

    // the graph the scheduler holds is already an entry (stored before, or just restored by _use): only rename it
    for (size_t i = 0; i < ents.size(); i++) {
        if (ents[i]->tag == sched->gc_tag) {
            if (ents[i]->key != key) {
                ggml_backend_sched_graph_cache_drop(sched, key);
                for (ggml_sched_gc_entry * e : ents) {
                    if (e->tag == sched->gc_tag) {
                        e->key = key;
                    }
                }
            }
            return;
        }
    }

    ggml_backend_sched_graph_cache_drop(sched, key);
    while (!ents.empty() && (int) ents.size() >= sched->gc_max) {
        size_t lru = 0;
        for (size_t i = 1; i < ents.size(); i++) {
            if (ents[i]->last_use < ents[lru]->last_use) {
                lru = i;
            }
        }
        ggml_sched_gc_free_entry(sched, ents[lru]);
        ents.erase(ents.begin() + lru);
        sched->gc_n[3]++;
    }

    ggml_sched_gc_entry * e = new ggml_sched_gc_entry();
    e->key        = key;
    e->gf         = gf;
    e->gf_n_nodes = gf->n_nodes;
    e->gf_n_leafs = gf->n_leafs;
    e->gf_uid     = gf->uid;
    e->tag        = sched->gc_tag;
    e->gen        = sched->gc_gen;
    e->last_use   = ++sched->gc_clock;

    e->splits.assign(sched->splits, sched->splits + sched->n_splits);
    e->split_inputs.resize(sched->n_splits);
    for (int i = 0; i < sched->n_splits; i++) {
        const ggml_backend_sched_split & s = sched->splits[i];
        e->split_inputs[i].assign(s.inputs, s.inputs + s.n_inputs);
        e->splits[i].inputs          = NULL;
        e->splits[i].inputs_capacity = 0;
        if (ggml_backend_is_meta(sched->backends[s.backend_id])) {
            e->meta_uids.emplace_back(sched->backends[s.backend_id], s.graph.uid);
        }
    }
    e->gnodes.assign(sched->graph.nodes, sched->graph.nodes + sched->graph.n_nodes);
    e->gleafs.assign(sched->graph.leafs, sched->graph.leafs + sched->graph.n_leafs);
    e->node_ids.assign(sched->node_backend_ids, sched->node_backend_ids + sched->graph.n_nodes);
    e->leaf_ids.assign(sched->leaf_backend_ids, sched->leaf_backend_ids + sched->graph.n_leafs);
    e->graph_size = sched->graph_size;
    e->graph_inputs.assign(sched->graph_inputs, sched->graph_inputs + sched->n_graph_inputs);

    const size_t used = ggml_used_mem(sched->ctx);
    GGML_ASSERT(used <= sched->context_buffer_size);
    e->ctxbuf.assign(sched->context_buffer, sched->context_buffer + used);

    const int nbc = sched->n_backends * sched->n_copies;
    // used hash slots, 32 at a time
    const size_t nw = (sched->hash_set.size + 31) / 32;
    size_t n_used = 0;
    for (size_t w = 0; w < nw; w++) {
        n_used += (size_t) __builtin_popcount(sched->hash_set.used[w]);
    }
    e->h_idx.reserve(n_used);
    e->h_key.reserve(n_used);
    e->h_bid.reserve(n_used);
    e->h_copies.reserve(n_used * nbc);
    e->h_req.reserve(n_used);
    for (size_t w = 0; w < nw; w++) {
      for (uint32_t m = sched->hash_set.used[w]; m != 0; m &= m - 1) {
        const size_t i = w * 32 + (size_t) __builtin_ctz(m);
        if (i >= sched->hash_set.size) {
            break;
        }
        e->h_idx.push_back(i);
        e->h_key.push_back(sched->hash_set.keys[i]);
        e->h_bid.push_back(sched->hv_tensor_backend_ids[i]);
        e->h_copies.insert(e->h_copies.end(), sched->hv_tensor_copies + i * nbc, sched->hv_tensor_copies + (i + 1) * nbc);
        e->h_req.push_back(sched->hv_tensor_requires_copy[i] ? 1 : 0);
      }
    }

    ents.push_back(e);
    ggml_backend_meta_gc_pin_tag(e->tag, true);
    for (auto & mu : e->meta_uids) {
        ggml_backend_meta_gc_keep_plan(mu.first, mu.second, true);
    }
    sched->gc_n[2]++;
}

bool ggml_backend_sched_graph_cache_use(ggml_backend_sched_t sched, struct ggml_cgraph * gf, uint64_t key) {
    if (sched->gc_entries == NULL) {
        return false;
    }
    auto & ents = *sched->gc_entries;
    ggml_sched_gc_entry * e = NULL;
    size_t ie = 0;
    for (size_t i = 0; i < ents.size(); i++) {
        if (ents[i]->key == key) {
            e  = ents[i];
            ie = i;
            break;
        }
    }
    if (e == NULL) {
        sched->gc_n[1]++;
        ggml_sched_gc_report(sched);
        return false;
    }
    if (e->gf != gf || e->gf_n_nodes != gf->n_nodes || e->gf_n_leafs != gf->n_leafs || e->gf_uid != gf->uid ||
            e->gen != ggml_gallocr_get_n_reallocs(sched->galloc)) {
        ggml_sched_gc_free_entry(sched, e);
        ents.erase(ents.begin() + ie);
        sched->gc_n[5]++;
        sched->gc_n[1]++;
        ggml_sched_gc_report(sched);
        return false;
    }

    // as ggml_backend_sched_reset: clear the hash set and its values (only if a graph was split since the last reset)
    ggml_backend_sched_reset(sched);

    const int nbc = sched->n_backends * sched->n_copies;
    for (size_t k = 0; k < e->h_idx.size(); k++) {
        const size_t i = e->h_idx[k];
        ggml_bitset_set(sched->hash_set.used, i);
        sched->hash_set.keys[i]           = e->h_key[k];
        sched->hv_tensor_backend_ids[i]   = e->h_bid[k];
        memcpy(sched->hv_tensor_copies + i * nbc, e->h_copies.data() + k * nbc, nbc * sizeof(struct ggml_tensor *));
        sched->hv_tensor_requires_copy[i] = e->h_req[k] != 0;
    }

    memcpy(sched->context_buffer, e->ctxbuf.data(), e->ctxbuf.size());

    const int n_splits = (int) e->splits.size();
    if (n_splits > sched->splits_capacity) {
        const int old_cap = sched->splits_capacity;
        int new_cap = old_cap;
        while (new_cap < n_splits) {
            new_cap *= 2;
        }
        sched->splits = (ggml_backend_sched_split *) realloc(sched->splits, new_cap * sizeof(struct ggml_backend_sched_split));
        GGML_ASSERT(sched->splits != NULL);
        for (int k = old_cap; k < new_cap; k++) {
            memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
        }
        sched->splits_capacity = new_cap;
    }
    for (int i = 0; i < n_splits; i++) {
        ggml_backend_sched_split * s = &sched->splits[i];
        struct ggml_tensor ** inputs = s->inputs;
        const int inputs_capacity    = s->inputs_capacity;
        *s = e->splits[i];
        s->inputs          = inputs;
        s->inputs_capacity = inputs_capacity;
        while (s->inputs_capacity < s->n_inputs) {
            ggml_backend_sched_split_inputs_grow(s);
        }
        if (s->n_inputs > 0) {
            memcpy(s->inputs, e->split_inputs[i].data(), s->n_inputs * sizeof(struct ggml_tensor *));
        }
    }
    sched->n_splits = n_splits;

    const int gn = (int) e->gnodes.size();
    const int gl = (int) e->gleafs.size();
    if (sched->graph.size < std::max(gn, gl)) {
        sched->graph.size  = std::max(gn, gl);
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, sched->graph.size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, sched->graph.size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL && sched->graph.leafs != NULL);
    }
    if (gn > 0) {
        memcpy(sched->graph.nodes, e->gnodes.data(), gn * sizeof(struct ggml_tensor *));
        memcpy(sched->node_backend_ids, e->node_ids.data(), gn * sizeof(int));
    }
    if (gl > 0) {
        memcpy(sched->graph.leafs, e->gleafs.data(), gl * sizeof(struct ggml_tensor *));
        memcpy(sched->leaf_backend_ids, e->leaf_ids.data(), gl * sizeof(int));
    }
    sched->graph.n_nodes = gn;
    sched->graph.n_leafs = gl;
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size      = e->graph_size;

    const int ngi = (int) e->graph_inputs.size();
    while (sched->graph_inputs_capacity < ngi) {
        ggml_backend_sched_graph_inputs_grow(sched);
    }
    if (ngi > 0) {
        memcpy(sched->graph_inputs, e->graph_inputs.data(), ngi * sizeof(struct ggml_tensor *));
    }
    sched->n_graph_inputs = ngi;

    sched->n_prefetched = 0;
    sched->cur_copy     = 0;
    sched->next_copy    = 0;
    sched->is_reset     = false;
    sched->is_alloc     = true;
    sched->gc_last_gf   = gf;
    if (sched->gc_tag != e->tag) {
        ggml_backend_meta_gc_release_tag(sched->gc_tag);
    }
    sched->gc_tag       = e->tag;
    ggml_backend_meta_gc_set_tag(e->tag);

    e->last_use = ++sched->gc_clock;
    sched->gc_n[0]++;
    ggml_sched_gc_report(sched);
    return true;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// arc/draft-chain: see ggml-backend.h
void ggml_backend_sched_set_input_nosync(ggml_backend_sched_t sched, bool nosync) {
    GGML_ASSERT(sched);
    sched->input_nosync = nosync;
}

struct ggml_tensor * ggml_backend_sched_get_tensor_copy(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    if (node == NULL || backend == NULL || sched->n_copies != 1 || !sched->is_alloc) {
        return NULL;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->backends[b] == backend) {
            if (tensor_backend_id(node) == b) {
                return NULL; // computed on this backend: there is no copy
            }
            return tensor_copy(node, b, 0);
        }
    }
    return NULL;
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}

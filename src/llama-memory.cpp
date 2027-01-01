#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}

//
// llama_pinned_upload_ring
//

llama_pinned_upload_ring::~llama_pinned_upload_ring() noexcept {
    abort_and_sync();
}

void llama_pinned_upload_ring::reset_batch_stats() {
    batch_sync_count      = 0;
    batch_async_transfers = 0;
    batch_sync_transfers  = 0;
}

llama_pinned_upload_ring::device_ring * llama_pinned_upload_ring::resolve_ring(ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buf || ggml_backend_buffer_is_host(buf)) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev || buft != ggml_backend_dev_buffer_type(dev)) {
        return nullptr;
    }

    auto & entry = rings[dev];
    if (!entry) {
        entry = std::make_unique<device_ring>();
        entry->dev = dev;
    }
    if (entry->probed) {
        return entry->usable ? entry.get() : nullptr;
    }
    entry->probed = true;

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
        return nullptr;
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!host_buft) {
        return nullptr;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return nullptr;
    }

    ring_slot tmp[2];
    for (size_t i = 0; i < 2u; ++i) {
        tmp[i].buf.reset(ggml_backend_buft_alloc_buffer(host_buft, DEFAULT_SLOT_BYTES));
        if (!tmp[i].buf) {
            return nullptr;
        }
        tmp[i].ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(tmp[i].buf.get()));
        if (!tmp[i].ptr) {
            return nullptr;
        }
        tmp[i].cap = DEFAULT_SLOT_BYTES;
        tmp[i].ev.reset(ggml_backend_event_new(dev));
        if (!tmp[i].ev) {
            return nullptr;
        }
    }

    entry->backend = std::move(backend);
    entry->slots[0] = std::move(tmp[0]);
    entry->slots[1] = std::move(tmp[1]);
    entry->usable   = true;
    return entry.get();
}

bool llama_pinned_upload_ring::ensure_slot_capacity(device_ring & ring, size_t needed) {
    if (needed <= ring.slots[0].cap) {
        return true;
    }
    if (needed > MAX_SLOT_BYTES) {
        return false;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ring.dev);
    if (!host_buft) {
        return false;
    }
    const size_t new_cap = std::min(MAX_SLOT_BYTES, ((needed + (1024u * 1024u - 1u)) / (1024u * 1024u)) * (1024u * 1024u));

    // Synchronize before replacing staging buffers so no in-flight DMA reads freed host memory.
    if (ring.touched) {
        ggml_backend_synchronize(ring.backend.get());
        ++batch_sync_count;
        ring.touched = false;
        ring.slots[0].used = 0;
        ring.slots[0].in_flight = false;
        ring.slots[1].used = 0;
        ring.slots[1].in_flight = false;
        ring.cur = 0;
    }

    ggml_backend_buffer_ptr b0(ggml_backend_buft_alloc_buffer(host_buft, new_cap));
    ggml_backend_buffer_ptr b1(ggml_backend_buft_alloc_buffer(host_buft, new_cap));
    if (!b0 || !b1 || !ggml_backend_buffer_get_base(b0.get()) || !ggml_backend_buffer_get_base(b1.get())) {
        return false;
    }

    ring.slots[0].buf = std::move(b0);
    ring.slots[0].ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(ring.slots[0].buf.get()));
    ring.slots[0].cap = new_cap;
    ring.slots[0].used = 0;
    ring.slots[0].in_flight = false;

    ring.slots[1].buf = std::move(b1);
    ring.slots[1].ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(ring.slots[1].buf.get()));
    ring.slots[1].cap = new_cap;
    ring.slots[1].used = 0;
    ring.slots[1].in_flight = false;
    ring.cur = 0;
    return true;
}

uint8_t * llama_pinned_upload_ring::acquire_stage(device_ring & ring, size_t nbytes) {
    auto & cur_slot = ring.slots[ring.cur];
    size_t aligned = (cur_slot.used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned + nbytes > cur_slot.cap) {
        if (cur_slot.used > 0u) {
            ggml_backend_event_record(cur_slot.ev.get(), ring.backend.get());
            cur_slot.in_flight = true;
            ring.cur = (ring.cur + 1u) & 1u;
        }
        auto & next_slot = ring.slots[ring.cur];
        if (next_slot.in_flight) {
            ggml_backend_event_synchronize(next_slot.ev.get());
            next_slot.in_flight = false;
        }
        next_slot.used = 0u;
        aligned = 0u;
    }
    auto & active = ring.slots[ring.cur];
    uint8_t * dst = active.ptr + aligned;
    active.used = aligned + nbytes;
    ring.touched = true;
    return dst;
}

void * llama_pinned_upload_ring::try_begin_stage(ggml_tensor * tensor, size_t nbytes, ggml_backend_t & out_backend) {
    out_backend = nullptr;
    if (nbytes == 0u) {
        return nullptr;
    }
    device_ring * ring = resolve_ring(tensor);
    if (!ring) {
        return nullptr;
    }
    if (!ensure_slot_capacity(*ring, nbytes)) {
        return nullptr;
    }
    out_backend = ring->backend.get();
    return acquire_stage(*ring, nbytes);
}

void llama_pinned_upload_ring::commit_staged_1d(
        ggml_backend_t backend,
        ggml_tensor * tensor,
        const void * staged_ptr,
        size_t dst_offset,
        size_t nbytes) {
    if (nbytes == 0u) {
        return;
    }
    ggml_backend_tensor_set_async(backend, tensor, staged_ptr, dst_offset, nbytes);
    ++batch_async_transfers;
}

void llama_pinned_upload_ring::commit_staged_2d(
        ggml_backend_t backend,
        ggml_tensor * tensor,
        const void * staged_ptr,
        size_t dst_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        size_t stride_data) {
    if (row_bytes == 0u || n_copies == 0u) {
        return;
    }
    ggml_backend_tensor_set_2d_async(backend, tensor, staged_ptr, dst_offset, row_bytes, n_copies, stride_tensor, stride_data);
    ++batch_async_transfers;
}

void llama_pinned_upload_ring::upload_1d(ggml_tensor * tensor, const void * src, size_t dst_offset, size_t nbytes) {
    if (nbytes == 0u) {
        return;
    }
    device_ring * ring = resolve_ring(tensor);
    if (!ring) {
        ggml_backend_tensor_set(tensor, src, dst_offset, nbytes);
        ++batch_sync_transfers;
        return;
    }
    const auto * src_u8 = static_cast<const uint8_t *>(src);
    size_t off = 0u;
    while (off < nbytes) {
        const size_t chunk = std::min(nbytes - off, ring->slots[ring->cur].cap);
        uint8_t * dst = acquire_stage(*ring, chunk);
        std::memcpy(dst, src_u8 + off, chunk);
        ggml_backend_tensor_set_async(ring->backend.get(), tensor, dst, dst_offset + off, chunk);
        ++batch_async_transfers;
        off += chunk;
    }
}

void llama_pinned_upload_ring::upload_2d(
        ggml_tensor * tensor,
        const void * src,
        size_t dst_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        size_t stride_data) {
    if (row_bytes == 0u || n_copies == 0u) {
        return;
    }
    device_ring * ring = resolve_ring(tensor);
    if (!ring || !ensure_slot_capacity(*ring, row_bytes)) {
        ggml_backend_tensor_set_2d(tensor, src, dst_offset, row_bytes, n_copies, stride_tensor, stride_data);
        ++batch_sync_transfers;
        return;
    }
    const auto * src_u8 = static_cast<const uint8_t *>(src);
    const size_t rows_per_chunk = std::max<size_t>(1u, ring->slots[ring->cur].cap / row_bytes);
    size_t r0 = 0u;
    while (r0 < n_copies) {
        const size_t cnt = std::min(n_copies - r0, rows_per_chunk);
        uint8_t * dst = acquire_stage(*ring, cnt * row_bytes);
        if (stride_data == row_bytes) {
            std::memcpy(dst, src_u8 + r0 * stride_data, cnt * row_bytes);
        } else {
            for (size_t r = 0u; r < cnt; ++r) {
                std::memcpy(dst + r * row_bytes, src_u8 + (r0 + r) * stride_data, row_bytes);
            }
        }
        ggml_backend_tensor_set_2d_async(
                ring->backend.get(),
                tensor,
                dst,
                dst_offset + r0 * stride_tensor,
                row_bytes,
                cnt,
                stride_tensor,
                row_bytes);
        ++batch_async_transfers;
        r0 += cnt;
    }
}

void llama_pinned_upload_ring::upload_zeros(ggml_tensor * tensor, size_t dst_offset, size_t nbytes) {
    if (nbytes == 0u) {
        return;
    }
    device_ring * ring = resolve_ring(tensor);
    if (!ring) {
        ggml_backend_tensor_memset(tensor, 0, dst_offset, nbytes);
        ++batch_sync_transfers;
        return;
    }
    size_t off = 0u;
    while (off < nbytes) {
        const size_t chunk = std::min(nbytes - off, ring->slots[ring->cur].cap);
        uint8_t * dst = acquire_stage(*ring, chunk);
        std::memset(dst, 0, chunk);
        ggml_backend_tensor_set_async(ring->backend.get(), tensor, dst, dst_offset + off, chunk);
        ++batch_async_transfers;
        off += chunk;
    }
}

void llama_pinned_upload_ring::finish() {
    for (auto & [dev, ring] : rings) {
        if (ring && ring->usable && ring->touched) {
            ggml_backend_synchronize(ring->backend.get());
            ++batch_sync_count;
            ring->touched = false;
            ring->slots[0].used = 0u;
            ring->slots[0].in_flight = false;
            ring->slots[1].used = 0u;
            ring->slots[1].in_flight = false;
            ring->cur = 0u;
        }
    }
}

void llama_pinned_upload_ring::abort_and_sync() noexcept {
    for (auto & [dev, ring] : rings) {
        if (ring && ring->usable && ring->touched) {
            try {
                ggml_backend_synchronize(ring->backend.get());
            } catch (...) {
            }
            ring->touched = false;
            ring->slots[0].used = 0u;
            ring->slots[0].in_flight = false;
            ring->slots[1].used = 0u;
            ring->slots[1].in_flight = false;
            ring->cur = 0u;
        }
    }
}

//
// llama_pinned_download_ring
//

llama_pinned_download_ring::~llama_pinned_download_ring() noexcept {
    abort_and_sync();
}

void llama_pinned_download_ring::reset_batch_stats() {
    batch_sync_count      = 0;
    batch_async_transfers = 0;
}

llama_pinned_download_ring::device_buf * llama_pinned_download_ring::resolve_buf(const ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buf || ggml_backend_buffer_is_host(buf)) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev || buft != ggml_backend_dev_buffer_type(dev)) {
        return nullptr;
    }

    auto & entry = bufs[dev];
    if (!entry) {
        entry = std::make_unique<device_buf>();
        entry->dev = dev;
    }
    if (entry->probed) {
        return entry->usable ? entry.get() : nullptr;
    }
    entry->probed = true;

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.host_buffer) {
        return nullptr;
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!host_buft) {
        return nullptr;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return nullptr;
    }

    ggml_backend_buffer_ptr hbuf(ggml_backend_buft_alloc_buffer(host_buft, DEFAULT_BUF_BYTES));
    if (!hbuf) {
        return nullptr;
    }
    auto * hptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(hbuf.get()));
    if (!hptr) {
        return nullptr;
    }

    entry->backend = std::move(backend);
    entry->buf     = std::move(hbuf);
    entry->ptr     = hptr;
    entry->cap     = DEFAULT_BUF_BYTES;
    entry->usable  = true;
    return entry.get();
}

bool llama_pinned_download_ring::ensure_capacity(device_buf & db, size_t needed) {
    if (needed <= db.cap) {
        return true;
    }
    if (needed > MAX_BUF_BYTES) {
        return false;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(db.dev);
    if (!host_buft) {
        return false;
    }
    const size_t new_cap = std::min(MAX_BUF_BYTES, ((needed + (1024u * 1024u - 1u)) / (1024u * 1024u)) * (1024u * 1024u));
    if (db.touched) {
        if (!flush_device(db)) {
            return false;
        }
    }
    ggml_backend_buffer_ptr hbuf(ggml_backend_buft_alloc_buffer(host_buft, new_cap));
    if (!hbuf || !ggml_backend_buffer_get_base(hbuf.get())) {
        return false;
    }
    db.buf  = std::move(hbuf);
    db.ptr  = static_cast<uint8_t *>(ggml_backend_buffer_get_base(db.buf.get()));
    db.cap  = new_cap;
    db.used = 0u;
    return true;
}

bool llama_pinned_download_ring::reserve_for_tensor(const ggml_tensor * tensor, size_t total_hint_bytes) {
    device_buf * db = resolve_buf(tensor);
    if (!db) {
        return false;
    }
    return ensure_capacity(*db, std::min(MAX_BUF_BYTES, total_hint_bytes));
}

bool llama_pinned_download_ring::flush_device(device_buf & db) {
    if (!db.touched) {
        return true;
    }
    ggml_backend_synchronize(db.backend.get());
    ++batch_sync_count;

    auto ops = std::move(db.ops);
    db.ops.clear();
    const size_t staged_bytes = db.used;

    bool ok = true;
    const size_t hw = std::max<size_t>(1u, (size_t) std::thread::hardware_concurrency());
    const size_t n_threads = (ops.size() >= 8u && staged_bytes >= 4u * 1024u * 1024u)
            ? std::min({hw, ops.size(), (size_t) 16u})
            : 1u;

    if (n_threads <= 1u) {
        for (auto & op : ops) {
            if (op.fn && !op.fn(op.ptr)) {
                ok = false;
                break;
            }
        }
    } else {
        std::atomic<size_t> next_op{0};
        std::atomic<bool>   failed{false};
        auto worker = [&]() noexcept {
            try {
                while (!failed.load(std::memory_order_acquire)) {
                    const size_t idx = next_op.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= ops.size()) {
                        break;
                    }
                    if (ops[idx].fn && !ops[idx].fn(ops[idx].ptr)) {
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                }
            } catch (...) {
                failed.store(true, std::memory_order_release);
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(n_threads - 1u);
        for (size_t t = 1u; t < n_threads; ++t) {
            try {
                threads.emplace_back(worker);
            } catch (...) {
                break;
            }
        }
        worker();
        for (auto & th : threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        ok = !failed.load(std::memory_order_acquire);
    }

    db.used    = 0u;
    db.touched = false;
    return ok;
}

bool llama_pinned_download_ring::enqueue_1d(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t nbytes,
        std::function<bool(const uint8_t *)> on_complete,
        bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
    if (nbytes == 0u) {
        return true;
    }
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned + nbytes > db->cap) {
        if (db->touched) {
            if (!flush_device(*db)) {
                if (out_callback_error) {
                    *out_callback_error = true;
                }
                return false;
            }
        }
        aligned = 0u;
        if (nbytes > db->cap && !ensure_capacity(*db, nbytes)) {
            return false;
        }
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_async(db->backend.get(), tensor, dst, src_offset, nbytes);
    ++batch_async_transfers;
    db->ops.push_back({ dst, std::move(on_complete) });
    return true;
}

bool llama_pinned_download_ring::enqueue_2d(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        std::function<bool(const uint8_t *)> on_complete,
        bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
    if (row_bytes == 0u || n_copies == 0u) {
        return true;
    }
    if (n_copies > std::numeric_limits<size_t>::max() / row_bytes) {
        return false;
    }
    const size_t nbytes = row_bytes * n_copies;
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned + nbytes > db->cap) {
        if (db->touched) {
            if (!flush_device(*db)) {
                if (out_callback_error) {
                    *out_callback_error = true;
                }
                return false;
            }
        }
        aligned = 0u;
        if (nbytes > db->cap && !ensure_capacity(*db, nbytes)) {
            return false;
        }
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_2d_async(db->backend.get(), tensor, dst, src_offset, row_bytes, n_copies, stride_tensor, row_bytes);
    ++batch_async_transfers;
    db->ops.push_back({ dst, std::move(on_complete) });
    return true;
}

bool llama_pinned_download_ring::finish() {
    bool ok = true;
    for (auto & [dev, db] : bufs) {
        if (db && db->usable && db->touched) {
            if (!flush_device(*db)) {
                ok = false;
            }
        }
    }
    return ok;
}

void llama_pinned_download_ring::abort_and_sync() noexcept {
    for (auto & [dev, db] : bufs) {
        if (db && db->usable && db->touched) {
            try {
                ggml_backend_synchronize(db->backend.get());
            } catch (...) {
            }
            db->ops.clear();
            db->used    = 0u;
            db->touched = false;
        }
    }
}

namespace {

static ggml_backend_buffer_type_t resolve_root_buft(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    const ggml_tensor * base = t;
    while (base->view_src) {
        base = base->view_src;
    }
    return base->buffer ? ggml_backend_buffer_get_type(base->buffer) : nullptr;
}

} // namespace

void llama_memory_copy_tensors_n(
        const ggml_tensor * const * srcs,
        ggml_tensor * const * dsts,
        size_t n_tensors) {
    if (n_tensors == 0u) {
        return;
    }

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    size_t total_bytes = 0u;
    bool all_cpu_contiguous = true;

    for (size_t i = 0u; i < n_tensors; ++i) {
        const ggml_tensor * s = srcs[i];
        const ggml_tensor * d = dsts[i];
        if (!s || !d || !s->data || !d->data ||
            resolve_root_buft(s) != cpu_buft || resolve_root_buft(d) != cpu_buft ||
            s->type != d->type || !ggml_are_same_shape(s, d) || !ggml_are_same_stride(s, d) ||
            !ggml_is_contiguous(s) || !ggml_is_contiguous(d)) {
            all_cpu_contiguous = false;
            break;
        }
        if (s == d) {
            continue;
        }
        const size_t nb = ggml_nbytes(s);
        if (nb > std::numeric_limits<size_t>::max() - total_bytes) {
            all_cpu_contiguous = false;
            break;
        }
        total_bytes += nb;
    }

    constexpr size_t MIN_PARALLEL_BYTES = 4u * 1024u * 1024u;
    constexpr size_t CHUNK_BYTES        = 2u * 1024u * 1024u;
    if (!all_cpu_contiguous || total_bytes < MIN_PARALLEL_BYTES) {
        ggml_backend_tensor_copy_n(srcs, dsts, n_tensors);
        return;
    }

    // Verify all destination ranges are pairwise disjoint and disjoint from every source range.
    struct byte_span {
        uintptr_t lo;
        uintptr_t hi;
        bool      is_dst;
    };
    std::vector<byte_span> spans;
    spans.reserve(n_tensors * 2u);
    for (size_t i = 0u; i < n_tensors; ++i) {
        if (srcs[i] == dsts[i]) {
            continue;
        }
        const size_t nb = ggml_nbytes(srcs[i]);
        if (nb == 0u) {
            continue;
        }
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(srcs[i]->data);
        const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dsts[i]->data);
        if (s_lo > std::numeric_limits<uintptr_t>::max() - nb ||
            d_lo > std::numeric_limits<uintptr_t>::max() - nb) {
            ggml_backend_tensor_copy_n(srcs, dsts, n_tensors);
            return;
        }
        spans.push_back({s_lo, s_lo + nb, false});
        spans.push_back({d_lo, d_lo + nb, true});
    }
    std::sort(spans.begin(), spans.end(), [](const byte_span & a, const byte_span & b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    uintptr_t max_hi_any = 0u;
    uintptr_t max_hi_dst = 0u;
    for (const auto & sp : spans) {
        if ((sp.is_dst && sp.lo < max_hi_any) || (!sp.is_dst && sp.lo < max_hi_dst)) {
            ggml_backend_tensor_copy_n(srcs, dsts, n_tensors);
            return;
        }
        if (sp.hi > max_hi_any) {
            max_hi_any = sp.hi;
        }
        if (sp.is_dst && sp.hi > max_hi_dst) {
            max_hi_dst = sp.hi;
        }
    }

    struct copy_chunk {
        const uint8_t * src;
        uint8_t *       dst;
        size_t          nbytes;
    };
    struct copy_batch {
        size_t first;
        size_t count;
    };

    std::vector<copy_chunk> chunks;
    chunks.reserve(n_tensors + total_bytes / CHUNK_BYTES);
    std::vector<copy_batch> batches;
    size_t batch_start = 0u;
    size_t batch_bytes = 0u;

    for (size_t i = 0u; i < n_tensors; ++i) {
        if (srcs[i] == dsts[i]) {
            continue;
        }
        const size_t nb = ggml_nbytes(srcs[i]);
        if (nb == 0u) {
            continue;
        }
        const auto * sp = static_cast<const uint8_t *>(srcs[i]->data);
        auto *       dp = static_cast<uint8_t *>(dsts[i]->data);
        for (size_t off = 0u; off < nb; off += CHUNK_BYTES) {
            const size_t len = std::min(CHUNK_BYTES, nb - off);
            chunks.push_back({sp + off, dp + off, len});
            batch_bytes += len;
            if (batch_bytes >= CHUNK_BYTES) {
                batches.push_back({batch_start, chunks.size() - batch_start});
                batch_start = chunks.size();
                batch_bytes = 0u;
            }
        }
    }
    if (batch_start < chunks.size()) {
        batches.push_back({batch_start, chunks.size() - batch_start});
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const size_t hw = hw_raw > 0u ? std::min<size_t>(hw_raw, 16u) : 1u;
    const size_t n_threads = std::min(hw, batches.size());
    if (n_threads <= 1u) {
        ggml_backend_tensor_copy_n(srcs, dsts, n_tensors);
        return;
    }

    std::atomic<size_t> next_batch(0u);
    auto worker = [&]() noexcept {
        while (true) {
            const size_t bi = next_batch.fetch_add(1u, std::memory_order_relaxed);
            if (bi >= batches.size()) {
                break;
            }
            const auto & b = batches[bi];
            for (size_t ci = b.first; ci < b.first + b.count; ++ci) {
                std::memcpy(chunks[ci].dst, chunks[ci].src, chunks[ci].nbytes);
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1u);
    struct join_guard {
        std::vector<std::thread> & ts;
        ~join_guard() noexcept {
            for (auto & t : ts) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    } guard{threads};

    for (size_t t = 1u; t < n_threads; ++t) {
        try {
            threads.emplace_back(worker);
        } catch (...) {
            break;
        }
    }
    worker();
}
